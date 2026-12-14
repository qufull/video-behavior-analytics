# =============================================================================
# processors/tracker.py — IoU-трекер с Hungarian algorithm (только NumPy)
# Реализован без scipy, без внешних трекеров
# =============================================================================

import time
import cv2
import numpy as np
from config import IOU_TRACK_THRESHOLD, MAX_TRACK_AGE, TRACK_HISTORY_LEN, ABANDONED_SECONDS


# =============================================================================
# Вспомогательные функции
# =============================================================================

def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """
    Вычисляет матрицу IoU между двумя наборами боксов.

    Args:
        boxes_a: (N, 4) — [x1, y1, x2, y2]
        boxes_b: (M, 4) — [x1, y1, x2, y2]

    Returns:
        iou_matrix: (N, M) — IoU между каждой парой боксов
    """
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    # Площади боксов
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])  # (N,)
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])  # (M,)

    # Координаты пересечения
    inter_x1 = np.maximum(boxes_a[:, 0:1], boxes_b[:, 0])  # (N, M)
    inter_y1 = np.maximum(boxes_a[:, 1:2], boxes_b[:, 1])
    inter_x2 = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2])
    inter_y2 = np.minimum(boxes_a[:, 3:3+1], boxes_b[:, 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h  # (N, M)

    union_area = area_a[:, np.newaxis] + area_b[np.newaxis, :] - inter_area  # (N, M)
    iou = inter_area / (union_area + 1e-6)
    return iou.astype(np.float32)


def _numpy_hungarian(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """
    Чистая NumPy-реализация Венгерского алгоритма (Munkres) без scipy.
    Корректно работает для любых прямоугольных и плотных матриц.
    """
    n_rows, n_cols = cost_matrix.shape
    size = max(n_rows, n_cols)
    padded = np.full((size, size), fill_value=1e9, dtype=np.float64)
    padded[:n_rows, :n_cols] = cost_matrix.astype(np.float64)

    padded -= padded.min(axis=1, keepdims=True)
    padded -= padded.min(axis=0, keepdims=True)

    starred = np.zeros((size, size), dtype=bool)
    primed = np.zeros((size, size), dtype=bool)
    row_covered = np.zeros(size, dtype=bool)
    col_covered = np.zeros(size, dtype=bool)

    for r in range(size):
        for c in range(size):
            if padded[r, c] == 0.0 and not row_covered[r] and not col_covered[c]:
                starred[r, c] = True
                row_covered[r] = True
                col_covered[c] = True

    row_covered[:] = False
    col_covered[:] = False

    max_iter = size * size * 8
    for _ in range(max_iter):
        col_covered = np.any(starred, axis=0).copy()
        if int(col_covered.sum()) >= size:
            break

        while True:
            uncovered = (padded == 0.0) & (~row_covered[:, np.newaxis]) & (~col_covered[np.newaxis, :])
            positions = np.argwhere(uncovered)
            if len(positions) == 0:
                uncovered_mask = (~row_covered[:, np.newaxis]) & (~col_covered[np.newaxis, :])
                if not np.any(uncovered_mask):
                    break
                min_val = float(padded[uncovered_mask].min())
                padded[row_covered, :] += min_val
                padded[:, ~col_covered] -= min_val
                continue

            r0, c0 = int(positions[0, 0]), int(positions[0, 1])
            primed[r0, c0] = True

            star_cols = np.flatnonzero(starred[r0])
            if len(star_cols) == 0:
                path = [(r0, c0)]
                while True:
                    _, last_c = path[-1]
                    star_rows = np.flatnonzero(starred[:, last_c])
                    if len(star_rows) == 0:
                        break
                    r_star = int(star_rows[0])
                    path.append((r_star, last_c))
                    prime_cols = np.flatnonzero(primed[r_star])
                    if len(prime_cols) == 0:
                        break
                    c_prime = int(prime_cols[0])
                    path.append((r_star, c_prime))

                for r, c in path:
                    starred[r, c] = not starred[r, c]
                primed[:] = False
                row_covered[:] = False
                break
            else:
                row_covered[r0] = True
                col_covered[int(star_cols[0])] = False

    return [
        (r, c)
        for r in range(n_rows)
        for c in range(n_cols)
        if starred[r, c]
    ]


def hungarian_assignment(cost_matrix: np.ndarray) -> list[tuple[int, int]]:
    """
    Оптимальное сопоставление треков и детекций (Венгерский алгоритм).
    Использует scipy.optimize.linear_sum_assignment при наличии, либо _numpy_hungarian.
    """
    if cost_matrix.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        return list(zip(row_ind.tolist(), col_ind.tolist()))
    except ImportError:
        return _numpy_hungarian(cost_matrix)


# =============================================================================
# Класс трека
# =============================================================================

class Track:
    """Хранит состояние и сглаженную оконную кинематику отслеживаемого объекта."""

    def __init__(self, track_id: int, bbox: list[float], conf: float):
        now = time.perf_counter()
        self.id = track_id
        self.bbox = bbox                            # текущий bbox [x1,y1,x2,y2]
        self.conf = conf
        self.age = 0                                # кол-во кадров без обновления
        self.hits = 1                               # кол-во успешных ассоциаций
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        self.history: list[list[float]] = [[cx, cy]]
        self._timed_pts: list[tuple[float, float, float]] = [(cx, cy, now)]  # (x, y, t)
        self.vx: float = 0.0                        # сглаженная скорость (px/сек)
        self.vy: float = 0.0
        self.speed: float = 0.0                     # пикс/кадр (эквивалент)
        self.norm_speed: float = 0.0                # высот объекта/сек по скользящему окну
        self.last_time: float = now
        self.anchor_pos: tuple[float, float] = (cx, cy)
        self.dwell_seconds: float = 0.0
        self.aspect_ratio: float = self._calc_aspect(bbox)
        self.prev_aspect_ratio: float = self.aspect_ratio
        self.direction_changes: int = 0
        self._last_window_angle: float | None = None
        self._last_turn_pos: tuple[float, float] = (cx, cy)
        self.appearance: np.ndarray | None = None   # 16-bin Re-ID HSV вектор
        self.keypoints = None

    @staticmethod
    def extract_appearance(frame: np.ndarray | None, bbox: list[float]) -> np.ndarray | None:
        """Извлекает компактную нормированную гистограмму (Re-ID) по центральной области объекта."""
        if frame is None:
            return None
        try:
            h_img, w_img = frame.shape[:2]
            x1 = max(0, int(bbox[0]))
            y1 = max(0, int(bbox[1]))
            x2 = min(w_img, int(bbox[2]))
            y2 = min(h_img, int(bbox[3]))
            if x2 - x1 < 8 or y2 - y1 < 12:
                return None
            # Берём торс (20%..70% высоты)
            ty1 = y1 + int((y2 - y1) * 0.2)
            ty2 = y1 + int((y2 - y1) * 0.7)
            crop = frame[ty1:max(ty1 + 2, ty2), x1:x2]
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            hist_h = cv2.calcHist([hsv], [0], None, [12], [0, 180]).ravel()
            hist_s = cv2.calcHist([hsv], [1], None, [4], [0, 256]).ravel()
            feat = np.concatenate([hist_h, hist_s]).astype(np.float32)
            norm = float(np.linalg.norm(feat))
            return feat / norm if norm > 1e-6 else None
        except Exception:
            return None

    def update_appearance(self, feat: np.ndarray | None):
        if feat is None:
            return
        if self.appearance is None:
            self.appearance = feat
        else:
            blended = 0.25 * feat + 0.75 * self.appearance
            n = float(np.linalg.norm(blended))
            self.appearance = blended / n if n > 1e-6 else blended

    @staticmethod
    def _calc_aspect(bbox: list[float]) -> float:
        w = max(1.0, float(bbox[2] - bbox[0]))
        h = max(1.0, float(bbox[3] - bbox[1]))
        return w / h

    def predicted_bbox(self) -> list[float]:
        """Простое предсказание позиции бокса для устойчивого трекинга."""
        dt = min(0.15, max(0.0, time.perf_counter() - self.last_time))
        dx = self.vx * dt * 0.5
        dy = self.vy * dt * 0.5
        x1, y1, x2, y2 = self.bbox
        return [x1 + dx, y1 + dy, x2 + dx, y2 + dy]

    def update(self, bbox: list[float], conf: float):
        """Обновить трек новым боксом и пересчитать оконную кинематику."""
        now = time.perf_counter()
        dt_step = max(1e-3, min(0.5, now - self.last_time))
        self.last_time = now

        self.prev_aspect_ratio = self.aspect_ratio
        self.aspect_ratio = self._calc_aspect(bbox)

        self.bbox = bbox
        self.conf = conf
        self.age = 0
        self.hits += 1

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        h = max(24.0, float(bbox[3] - bbox[1]))

        self._timed_pts.append((cx, cy, now))
        # Храним окно последних ~0.65 секунд (не более 18 точек)
        while len(self._timed_pts) > 18 or (len(self._timed_pts) > 2 and now - self._timed_pts[0][2] > 0.65):
            self._timed_pts.pop(0)

        # Вычисляем скорость по полному скользящему окну (гасит дрожание bbox!)
        if len(self._timed_pts) >= 3:
            ox, oy, ot = self._timed_pts[0]
            win_dt = max(0.08, now - ot)
            dx_w = cx - ox
            dy_w = cy - oy
            disp_w = float(np.hypot(dx_w, dy_w))

            # Фильтр от скачков ID (если за 1 шаг бокс прыгнул нереально далеко)
            px, py = self.history[-1]
            step_disp = float(np.hypot(cx - px, cy - py))
            if step_disp > h * 0.75 and dt_step < 0.12:
                # Считаем артефактом ассоциации, сглаживаем
                self.norm_speed *= 0.7
            else:
                vx_inst = dx_w / win_dt
                vy_inst = dy_w / win_dt
                self.vx = 0.5 * vx_inst + 0.5 * self.vx
                self.vy = 0.5 * vy_inst + 0.5 * self.vy
                vel_mag = float(np.hypot(self.vx, self.vy))
                self.speed = vel_mag * dt_step
                # Убираем микрошум стоящего человека (< 0.08 h/s)
                raw_norm = (disp_w / win_dt) / h
                self.norm_speed = 0.0 if raw_norm < 0.08 else raw_norm

                # Проверяем смену направления только при реальном сдвиге >= 0.35 высоты
                turn_disp = float(np.hypot(cx - self._last_turn_pos[0], cy - self._last_turn_pos[1]))
                if turn_disp >= h * 0.35:
                    ang = float(np.arctan2(dy_w, dx_w))
                    if self._last_window_angle is not None:
                        diff = abs(np.arctan2(
                            np.sin(ang - self._last_window_angle),
                            np.cos(ang - self._last_window_angle)
                        ))
                        if diff > 1.9:  # резкий разворот > ~109 градусов
                            self.direction_changes += 1
                        else:
                            self.direction_changes = max(0, self.direction_changes - 1)
                    self._last_window_angle = ang
                    self._last_turn_pos = (cx, cy)

        # Подсчёт времени нахождения на месте (loitering)
        dist_anchor = float(np.hypot(cx - self.anchor_pos[0], cy - self.anchor_pos[1]))
        if dist_anchor < h * 0.40:
            self.dwell_seconds += dt_step
        else:
            self.anchor_pos = (cx, cy)
            self.dwell_seconds = 0.0

        self.history.append([cx, cy])
        if len(self.history) > TRACK_HISTORY_LEN:
            self.history.pop(0)

    def mark_missed(self):
        """Отметить кадр без детекции."""
        self.age += 1

    @property
    def center(self) -> tuple[float, float]:
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )


# =============================================================================
# IoU-трекер
# =============================================================================

class IoUTracker:
    """
    Простой IoU-трекер с Венгерским алгоритмом для оптимального назначения.
    Работает целиком на NumPy без внешних зависимостей.
    """

    def __init__(self):
        self._tracks: list[Track] = []
        self._next_id: int = 1

    def update(
        self,
        detections: list[dict],
        frame: np.ndarray | None = None,
        low_detections: list[dict] | None = None,
    ) -> list[dict]:
        """
        Двухэтапное ByteTrack-сопоставление с Re-ID:
        Этап 1: высокопороговые детекции + предсказанный bbox + центр + Re-ID внешность.
        Этап 2: несопоставленные треки проверяются по низкопороговым детекциям (при перекрытиях).
        """
        low_detections = low_detections or []
        if not detections and not low_detections:
            for t in self._tracks:
                t.mark_missed()
            self._remove_old_tracks()
            return []

        det_boxes = np.array([d["bbox"] for d in detections], dtype=np.float32) if detections else np.zeros((0, 4), dtype=np.float32)
        det_feats = [Track.extract_appearance(frame, d["bbox"]) for d in detections]

        if not self._tracks:
            for d, feat in zip(detections, det_feats):
                track = Track(self._next_id, d["bbox"], d["conf"])
                track.update_appearance(feat)
                track.keypoints = d.get("keypoints")
                self._next_id += 1
                self._tracks.append(track)
            return self._build_output(detections, list(range(len(detections))))

        matched_tracks = set()
        matched_dets = set()
        track_to_det: dict[int, int] = {}

        # --- Этап 1: основные детекции (high conf) ---
        if len(detections) > 0:
            track_boxes = np.array([t.predicted_bbox() for t in self._tracks], dtype=np.float32)
            iou_mat = compute_iou_matrix(track_boxes, det_boxes)

            t_cx = (track_boxes[:, 0:1] + track_boxes[:, 2:3]) * 0.5
            t_cy = (track_boxes[:, 1:2] + track_boxes[:, 3:4]) * 0.5
            t_h = np.maximum(24.0, track_boxes[:, 3:4] - track_boxes[:, 1:2])
            d_cx = ((det_boxes[:, 0] + det_boxes[:, 2]) * 0.5)[np.newaxis, :]
            d_cy = ((det_boxes[:, 1] + det_boxes[:, 3]) * 0.5)[np.newaxis, :]
            dist_norm = np.hypot(t_cx - d_cx, t_cy - d_cy) / t_h
            prox_mat = np.clip(1.0 - dist_norm / 0.75, 0.0, 1.0)

            # Re-ID косинусное сходство внешности
            app_mat = np.zeros_like(iou_mat)
            for ti, trk in enumerate(self._tracks):
                if trk.appearance is not None:
                    for di, df in enumerate(det_feats):
                        if df is not None:
                            app_mat[ti, di] = float(np.dot(trk.appearance, df))

            score_mat = 0.65 * iou_mat + 0.20 * prox_mat + 0.15 * app_mat
            cost_mat = 1.0 - score_mat
            assignments = hungarian_assignment(cost_mat)

            for t_idx, d_idx in assignments:
                if t_idx >= len(self._tracks) or d_idx >= len(detections):
                    continue
                if iou_mat[t_idx, d_idx] >= IOU_TRACK_THRESHOLD or dist_norm[t_idx, d_idx] <= 0.45:
                    track_to_det[t_idx] = d_idx
                    matched_tracks.add(t_idx)
                    matched_dets.add(d_idx)

        # Обновляем совпавшие на этапе 1
        for t_idx, d_idx in track_to_det.items():
            self._tracks[t_idx].update(detections[d_idx]["bbox"], detections[d_idx]["conf"])
            self._tracks[t_idx].update_appearance(det_feats[d_idx])
            self._tracks[t_idx].keypoints = detections[d_idx].get("keypoints")

        # --- Этап 2 (ByteTrack): восстановление потерянных треков через low_detections ---
        recovered_outputs: list[dict] = []
        unmatched_t_indices = [ti for ti in range(len(self._tracks)) if ti not in matched_tracks and self._tracks[ti].age <= 10]
        if unmatched_t_indices and low_detections:
            low_boxes = np.array([d["bbox"] for d in low_detections], dtype=np.float32)
            unm_boxes = np.array([self._tracks[ti].predicted_bbox() for ti in unmatched_t_indices], dtype=np.float32)
            low_iou = compute_iou_matrix(unm_boxes, low_boxes)
            low_assign = hungarian_assignment(1.0 - low_iou)
            for ui, li in low_assign:
                if ui < len(unmatched_t_indices) and li < len(low_detections) and low_iou[ui, li] >= 0.30:
                    ti = unmatched_t_indices[ui]
                    ld = low_detections[li]
                    self._tracks[ti].update(ld["bbox"], ld["conf"])
                    self._tracks[ti].keypoints = ld.get("keypoints")
                    matched_tracks.add(ti)
                    recovered_outputs.append(self._pack_detection(ld, self._tracks[ti]))

        # Увеличиваем возраст непопавших треков
        for t_idx in range(len(self._tracks)):
            if t_idx not in matched_tracks:
                self._tracks[t_idx].mark_missed()

        # Создаём новые треки для несопоставленных основных детекций
        new_track_indices = []
        for d_idx in range(len(detections)):
            if d_idx not in matched_dets:
                track = Track(self._next_id, detections[d_idx]["bbox"], detections[d_idx]["conf"])
                track.update_appearance(det_feats[d_idx])
                track.keypoints = detections[d_idx].get("keypoints")
                self._next_id += 1
                self._tracks.append(track)
                new_track_indices.append((len(self._tracks) - 1, d_idx))

        output = []
        for t_idx, d_idx in track_to_det.items():
            output.append(self._pack_detection(detections[d_idx], self._tracks[t_idx]))
        output.extend(recovered_outputs)
        for t_idx, d_idx in new_track_indices:
            output.append(self._pack_detection(detections[d_idx], self._tracks[t_idx]))

        self._remove_old_tracks()
        return output

    def _pack_detection(self, base_det: dict, t: Track) -> dict:
        det = base_det.copy()
        det["id"] = t.id
        det["speed"] = t.speed
        det["norm_speed"] = t.norm_speed
        det["vx"] = t.vx
        det["vy"] = t.vy
        det["hits"] = t.hits
        det["dwell_seconds"] = t.dwell_seconds
        det["aspect_ratio"] = t.aspect_ratio
        det["prev_aspect_ratio"] = t.prev_aspect_ratio
        det["direction_changes"] = t.direction_changes
        det["history"] = list(t.history)
        det["keypoints"] = t.keypoints
        return det

    def _remove_old_tracks(self):
        """Удаляем треки, которые слишком долго не обновлялись."""
        self._tracks = [t for t in self._tracks if t.age <= MAX_TRACK_AGE]

    def _build_output(self, detections: list[dict], track_indices: list[int]) -> list[dict]:
        """Формирует выходной список для случая, когда треки только что созданы."""
        output = []
        for i, d in enumerate(detections):
            if i < len(self._tracks):
                output.append(self._pack_detection(d, self._tracks[i]))
            else:
                output.append(d.copy())
        return output

    @property
    def active_tracks(self) -> list[Track]:
        """Возвращает только активные (не устаревшие) треки."""
        return [t for t in self._tracks if t.age == 0]
