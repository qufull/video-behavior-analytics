# =============================================================================
# processors/behavior_analyzer.py — Скелетный + обученный GRU-классификатор
# + временной гистерезис подтверждения тревог (устранение 1-кадровых всплесков)
# + детекция драк, падений, поднятых рук, паники и оставленных предметов
# =============================================================================

from collections import deque
import os
import time
import numpy as np
import torch
import torch.nn as nn

from config import (
    BEHAVIOR_WALK_NORM_SPEED,
    BEHAVIOR_RUN_NORM_SPEED,
    BEHAVIOR_LOITER_SECONDS,
    BEHAVIOR_FALL_ASPECT,
    BEHAVIOR_INTERACTION_NORM_DIST,
    ABANDONED_SECONDS,
)


BEHAVIOR_CLASSES = ["walking", "standing", "running", "fallen", "fighting", "erratic"]

BEHAVIOR_LABELS_RU = {
    "walking": "Ходьба",
    "standing": "Стоит",
    "loitering": "Ожидание",
    "running": "Бег",
    "fallen": "Падение",
    "erratic": "Хаотичное движение",
    "hands_up": "Поднятые руки",
    "fighting": "Агрессия / Драка",
}


class BehaviorSequenceNet(nn.Module):
    """Обученная 2-слойная GRU-сеть классификации поведения по окну кадров."""

    def __init__(self, input_dim: int = 8, hidden_dim: int = 48, num_classes: int = 6):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.15)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        out, _ = self.gru(x)
        return self.head(out[:, -1, :])


class AlertDebouncer:
    """
    Временной гистерезис: подтверждает тревожное событие только если оно
    наблюдается минимум в `min_hits` из последних `window` кадров.
    """

    def __init__(self, window: int = 10, min_hits: int = 5):
        self.window = window
        self.min_hits = min_hits
        self._history: dict[str, deque] = {}

    def update(self, active_events: dict[str, str]) -> tuple[bool, str, str]:
        """
        active_events: {event_key: alert_message}
        Возвращает: (confirmed, confirmed_key, confirmed_message)
        """
        all_keys = set(self._history.keys()) | set(active_events.keys())
        confirmed_key = ""
        confirmed_msg = ""

        for k in list(all_keys):
            buf = self._history.setdefault(k, deque(maxlen=self.window))
            is_on = k in active_events
            buf.append(1 if is_on else 0)
            if sum(buf) >= self.min_hits and is_on:
                confirmed_key = k
                confirmed_msg = active_events[k]
            if len(buf) == self.window and sum(buf) == 0 and not is_on:
                self._history.pop(k, None)

        return (bool(confirmed_key), confirmed_key, confirmed_msg)


def _pose_metrics(kpts: list | None, bbox: list[float]) -> dict:
    if not kpts or len(kpts) < 17:
        return {"has_pose": False, "torso_tilt_deg": None, "hands_up": False, "arms_extended": False}

    pts = np.array(kpts, dtype=np.float32)
    h = max(20.0, float(bbox[3] - bbox[1]))
    w = max(10.0, float(bbox[2] - bbox[0]))

    sh_valid = pts[[5, 6], 2] > 0.30
    hip_valid = pts[[11, 12], 2] > 0.30

    torso_tilt_deg = None
    sh_y = None
    if sh_valid.any():
        sh_pt = pts[[5, 6]][sh_valid][:, :2].mean(axis=0)
        sh_y = float(sh_pt[1])
        if hip_valid.any():
            hip_pt = pts[[11, 12]][hip_valid][:, :2].mean(axis=0)
            dx = abs(float(sh_pt[0] - hip_pt[0]))
            dy = abs(float(hip_pt[1] - sh_pt[1]))
            torso_tilt_deg = float(np.degrees(np.arctan2(dx, max(dy, 1e-3))))

    hands_up = False
    arms_extended = False
    if sh_y is not None:
        raised = 0
        for wi in (9, 10):
            if pts[wi, 2] > 0.35 and pts[wi, 1] < sh_y - 0.12 * h:
                raised += 1
            if pts[wi, 2] > 0.35 and sh_valid.any():
                sh_x = float(pts[[5, 6]][sh_valid][:, 0].mean())
                if abs(float(pts[wi, 0]) - sh_x) > 0.55 * w:
                    arms_extended = True
        hands_up = (raised >= 1)

    return {
        "has_pose": True,
        "torso_tilt_deg": torso_tilt_deg,
        "hands_up": hands_up,
        "arms_extended": arms_extended,
    }


class BehaviorAnalyzer:
    """
    Анализатор поведения объектов с обученной GRU-сетью (`models/behavior_net.pt`)
    и временным гистерезисом подтверждения тревог.
    """

    def __init__(self, confirm_hits: int = 5):
        self.model = BehaviorSequenceNet()
        self.model_loaded = False
        weights_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "models",
            "behavior_net.pt",
        )
        if os.path.exists(weights_path):
            try:
                ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
                self.model.load_state_dict(ckpt["state_dict"])
                self.model_loaded = True
            except Exception as e:
                print(f"[Behavior] Не удалось загрузить веса {weights_path}: {e}")
        self.model.eval()

        self._seq_buffers: dict[int, list[list[float]]] = {}
        self._prev_speeds: dict[int, float] = {}
        self._prev_dirs: dict[int, int] = {}
        self._bag_memory: list[dict] = []
        self._prev_fire_mask: np.ndarray | None = None
        self._debouncer = AlertDebouncer(window=10, min_hits=max(1, confirm_hits))

    def detect_fire_hazard(self, frame: np.ndarray | None, conditions: dict | None = None) -> bool:
        """
        Уточнённая проверка очага открытого огня:
        1) отключается на монохромной ИК-камере (ir_night);
        2) требует наличие связной области с ярким горячим ядром (V >= 235);
        3) проверяет динамику/мерцание контура между кадрами против статичных баннеров/света.
        """
        if frame is None or (conditions and conditions.get("ir_night")):
            self._prev_fire_mask = None
            return False
        import cv2
        small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        mask = ((hsv[:, :, 0] <= 22) & (hsv[:, :, 1] >= 165) & (hsv[:, :, 2] >= 210)).astype(np.uint8)
        core = (hsv[:, :, 0] <= 25) & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 238)
        ratio = float(np.mean(mask))
        if not (0.008 <= ratio <= 0.35) or float(np.mean(core)) < 0.002:
            self._prev_fire_mask = mask
            return False

        # Проверяем наличие достаточно крупной связной области пламени
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        has_blob = any(int(stats[i, cv2.CC_STAT_AREA]) >= 60 for i in range(1, num_labels))

        # Мерцание контура (разница с предыдущим кадром) — отсекает неподвижные оранжевые вывески
        flickering = True
        if self._prev_fire_mask is not None and self._prev_fire_mask.shape == mask.shape:
            diff_ratio = float(np.mean(np.abs(mask.astype(np.int16) - self._prev_fire_mask.astype(np.int16))))
            flickering = diff_ratio >= 0.0012
        self._prev_fire_mask = mask
        return has_blob and flickering

    def analyze(
        self,
        tracked_objects: list[dict],
        frame_shape: tuple,
        bag_objects: list[dict] | None = None,
        zone_info: dict | None = None,
        frame: np.ndarray | None = None,
        conditions: dict | None = None,
    ) -> dict:
        counts = {
            "walking": 0, "standing": 0, "loitering": 0, "running": 0,
            "fallen": 0, "erratic": 0, "hands_up": 0, "fighting": 0,
        }
        anomalies: list[dict] = []
        interaction_links: list[tuple[tuple[int, int], tuple[int, int]]] = []
        counter_flow_ids: set[int] = set()
        abandoned_items: list[dict] = []

        if bag_objects is not None:
            abandoned_items = self._analyze_abandoned(bag_objects, tracked_objects)
            for item in abandoned_items:
                if item.get("abandoned"):
                    anomalies.append({
                        "type": "abandoned",
                        "track_id": item.get("id"),
                        "severity": "critical",
                        "label": f"Оставленный предмет ({item['dwell_sec']:.0f}с)",
                    })

        if not tracked_objects and not anomalies:
            self._debouncer.update({})
            return {
                "counts": counts, "dominant": "none", "dominant_ru": "—",
                "dominant_angle_deg": None, "anomalies": [],
                "interaction_links": [], "interaction_count": 0,
                "counter_flow_count": 0, "abandoned_items": abandoned_items,
                "neural_active": self.model_loaded,
                "alert": False, "alert_message": "", "alert_severity": "low",
            }

        # Считаем минимальную дистанцию до соседа (в высотах объекта) для GRU-признака proximity_min
        n = len(tracked_objects)
        centers, heights = [], []
        min_prox = [2.0] * n
        for d in tracked_objects:
            x1, y1, x2, y2 = d["bbox"]
            centers.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
            heights.append(max(24.0, y2 - y1))
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.hypot(centers[i][0] - centers[j][0], centers[i][1] - centers[j][1]))
                avg_h = 0.5 * (heights[i] + heights[j])
                norm_d = dist / avg_h
                if norm_d < min_prox[i]:
                    min_prox[i] = norm_d
                if norm_d < min_prox[j]:
                    min_prox[j] = norm_d

        # Собираем последовательности для пакетного GRU-инференса
        pose_cache: dict[int, dict] = {}
        seq_batch = []
        seq_indices = []
        active_ids = set()

        for idx, det in enumerate(tracked_objects):
            tid = det.get("id")
            pinfo = _pose_metrics(det.get("keypoints"), det["bbox"])
            pose_cache[idx] = pinfo

            spd = float(det.get("norm_speed", 0.0))
            prev_spd = self._prev_speeds.get(tid, spd) if tid is not None else spd
            accel = spd - prev_spd
            dch = int(det.get("direction_changes", 0))
            prev_dch = self._prev_dirs.get(tid, dch) if tid is not None else dch
            turned = 1.0 if dch > prev_dch else 0.0

            if tid is not None:
                active_ids.add(tid)
                self._prev_speeds[tid] = spd
                self._prev_dirs[tid] = dch
                tilt_n = (pinfo["torso_tilt_deg"] / 90.0) if pinfo["torso_tilt_deg"] is not None else (0.7 if det.get("aspect_ratio", 0.5) > 1.3 else 0.12)
                feat = [
                    spd,
                    accel,
                    float(det.get("aspect_ratio", 0.5)),
                    tilt_n,
                    1.0 if pinfo["hands_up"] else 0.0,
                    1.0 if pinfo["arms_extended"] else 0.0,
                    turned,
                    min(2.0, min_prox[idx]),
                ]
                buf = self._seq_buffers.setdefault(tid, [])
                buf.append(feat)
                if len(buf) > 12:
                    buf.pop(0)
                if len(buf) >= 5:
                    pad_len = 12 - len(buf)
                    padded = ([buf[0]] * pad_len + buf) if pad_len > 0 else buf
                    seq_batch.append(padded)
                    seq_indices.append(idx)

        # Пакетный прогон обученной GRU-сети по всем активным трекам за 1 вызов
        neural_preds: dict[int, tuple[str, float]] = {}
        if self.model_loaded and seq_batch:
            with torch.no_grad():
                logits = self.model(torch.tensor(seq_batch, dtype=torch.float32))
                probs = torch.softmax(logits, dim=1).numpy()
                for row_i, det_idx in enumerate(seq_indices):
                    cls_i = int(np.argmax(probs[row_i]))
                    conf_v = float(probs[row_i, cls_i])
                    neural_preds[det_idx] = (BEHAVIOR_CLASSES[cls_i], conf_v)

        moving_vectors = []
        for idx, det in enumerate(tracked_objects):
            tid = det.get("id")
            pinfo = pose_cache[idx]
            n_pred = neural_preds.get(idx)
            det["neural_score"] = round(n_pred[1], 3) if n_pred else 0.0

            beh = self._classify_object(det, pinfo, n_pred)
            det["behavior"] = beh
            counts[beh] = counts.get(beh, 0) + 1

            if beh == "fallen":
                anomalies.append({"type": "fallen", "track_id": tid, "severity": "critical", "label": f"Падение человека (ID:{tid})"})
            elif beh == "fighting":
                anomalies.append({"type": "fighting", "track_id": tid, "severity": "critical", "label": f"Агрессия / драка (ID:{tid})"})
            elif beh == "hands_up":
                anomalies.append({"type": "hands_up", "track_id": tid, "severity": "medium", "label": f"Поднятые руки (ID:{tid})"})
            elif beh == "running":
                anomalies.append({"type": "running", "track_id": tid, "severity": "medium", "label": f"Бег (ID:{tid})"})
            elif beh == "loitering":
                dwell = round(float(det.get("dwell_seconds", 0.0)), 1)
                anomalies.append({"type": "loitering", "track_id": tid, "severity": "medium", "label": f"Ожидание в зоне (ID:{tid}, {dwell}с)"})
            elif beh == "erratic":
                anomalies.append({"type": "erratic", "track_id": tid, "severity": "medium", "label": f"Хаотичное движение (ID:{tid})"})

            if det.get("hits", 1) >= 4 and det.get("norm_speed", 0.0) >= BEHAVIOR_WALK_NORM_SPEED:
                moving_vectors.append((det, float(det.get("vx", 0.0)), float(det.get("vy", 0.0))))

        for old_id in list(self._seq_buffers.keys()):
            if old_id not in active_ids:
                self._seq_buffers.pop(old_id, None)
                self._prev_speeds.pop(old_id, None)
                self._prev_dirs.pop(old_id, None)

        # Движение против основного потока
        dominant_angle_deg = None
        if len(moving_vectors) >= 5:
            mean_vx = float(np.mean([v[1] for v in moving_vectors]))
            mean_vy = float(np.mean([v[2] for v in moving_vectors]))
            mean_mag = float(np.hypot(mean_vx, mean_vy))
            avg_spd_mag = float(np.mean([np.hypot(v[1], v[2]) for v in moving_vectors]))
            if mean_mag > max(12.0, avg_spd_mag * 0.55):
                dominant_angle_deg = round(float(np.degrees(np.arctan2(mean_vy, mean_vx))), 1)
                for det, vx, vy in moving_vectors:
                    mag = float(np.hypot(vx, vy))
                    if mag > 15.0:
                        cos_sim = (vx * mean_vx + vy * mean_vy) / (mag * mean_mag)
                        if cos_sim < -0.78:
                            tid = det.get("id")
                            det["counter_flow"] = True
                            if tid is not None:
                                counter_flow_ids.add(tid)
                            anomalies.append({"type": "counter_flow", "track_id": tid, "severity": "medium", "label": f"Движение против потока (ID:{tid})"})
                        else:
                            det["counter_flow"] = False

        # Групповые взаимодействия + подтверждение драки при близком контакте с активными руками
        if 2 <= n <= 60:
            for i in range(n):
                if tracked_objects[i].get("hits", 1) < 5:
                    continue
                cx1, cy1 = centers[i]
                h1 = heights[i]
                spd1 = float(tracked_objects[i].get("norm_speed", 0.0))
                for j in range(i + 1, n):
                    if tracked_objects[j].get("hits", 1) < 5:
                        continue
                    spd2 = float(tracked_objects[j].get("norm_speed", 0.0))
                    if spd1 > 0.65 and spd2 > 0.65:
                        continue
                    cx2, cy2 = centers[j]
                    dist = float(np.hypot(cx1 - cx2, cy1 - cy2))
                    avg_h = 0.5 * (h1 + heights[j])
                    if dist < avg_h * BEHAVIOR_INTERACTION_NORM_DIST:
                        interaction_links.append(((int(cx1), int(cy1)), (int(cx2), int(cy2))))
                        p1, p2 = pose_cache.get(i, {}), pose_cache.get(j, {})
                        active_hands = (p1.get("arms_extended") or p1.get("hands_up")) and (p2.get("arms_extended") or p2.get("hands_up"))
                        dyn_contact = (
                            spd1 >= 0.35 or spd2 >= 0.35
                            or int(tracked_objects[i].get("direction_changes", 0)) >= 2
                            or int(tracked_objects[j].get("direction_changes", 0)) >= 2
                        )
                        if active_hands and dyn_contact:
                            for k_idx in (i, j):
                                if tracked_objects[k_idx]["behavior"] not in ("fallen", "fighting"):
                                    tracked_objects[k_idx]["behavior"] = "fighting"
                                    counts["fighting"] += 1
                            anomalies.append({
                                "type": "fighting",
                                "track_id": tracked_objects[i].get("id"),
                                "severity": "critical",
                                "label": f"Конфликт / драка (ID:{tracked_objects[i].get('id')} и ID:{tracked_objects[j].get('id')})",
                            })

        if zone_info and zone_info.get("alert"):
            anomalies.insert(0, {
                "type": "zone_intrusion",
                "track_id": zone_info["intruder_ids"][0] if zone_info.get("intruder_ids") else None,
                "severity": "critical",
                "label": zone_info.get("alert_message", "Нарушение запретной зоны"),
            })

        # Детекция возможного очага возгорания
        fire_detected = self.detect_fire_hazard(frame, conditions=conditions)
        if fire_detected:
            anomalies.insert(0, {
                "type": "fire",
                "track_id": None,
                "severity": "critical",
                "label": "Возможный очаг возгорания (огонь)",
            })

        # Временной гистерезис подтверждения тревог
        candidate_events: dict[str, str] = {}
        for a in anomalies:
            if a["severity"] == "critical":
                candidate_events[f"{a['type']}_{a.get('track_id')}"] = a["label"]
        if counts["running"] >= 4 and counts["running"] >= max(4, int(n * 0.25)):
            candidate_events["mass_panic"] = f"Массовый бег / паника: {counts['running']} объектов"
        if counts["erratic"] >= 3:
            candidate_events["group_erratic"] = f"Хаотичное движение группы ({counts['erratic']} объектов)"

        confirmed, conf_key, conf_msg = self._debouncer.update(candidate_events)
        dominant = max(counts.items(), key=lambda kv: kv[1])[0] if tracked_objects else "none"

        return {
            "counts": counts,
            "dominant": dominant,
            "dominant_ru": BEHAVIOR_LABELS_RU.get(dominant, "—"),
            "dominant_angle_deg": dominant_angle_deg,
            "anomalies": anomalies[:12],
            "interaction_links": interaction_links[:25],
            "interaction_count": len(interaction_links),
            "counter_flow_count": len(counter_flow_ids),
            "abandoned_items": abandoned_items,
            "neural_active": self.model_loaded,
            "alert": confirmed,
            "alert_message": conf_msg,
            "alert_severity": "critical" if confirmed else "low",
        }

    def _classify_object(self, det: dict, pinfo: dict, neural_pred: tuple[str, float] | None) -> str:
        hits = det.get("hits", 1)
        norm_speed = float(det.get("norm_speed", 0.0))
        dwell = float(det.get("dwell_seconds", 0.0))
        aspect = float(det.get("aspect_ratio", 0.5))
        dir_changes = int(det.get("direction_changes", 0))

        # Падение: скелет (угол > 55°) ИЛИ устойчивый aspect_ratio
        tilt = pinfo.get("torso_tilt_deg")
        if pinfo.get("has_pose") and tilt is not None:
            if hits >= 4 and tilt >= 55.0 and norm_speed < 0.35:
                return "fallen"
        elif hits >= 6 and aspect >= BEHAVIOR_FALL_ASPECT and norm_speed < 0.22:
            return "fallen"

        # Поднятые руки
        if hits >= 4 and pinfo.get("hands_up") and norm_speed < BEHAVIOR_RUN_NORM_SPEED:
            return "hands_up"

        # Если обученная GRU-сеть высоко уверена (>0.82) в агрессии/беге/падении/хаосе
        if neural_pred and neural_pred[1] >= 0.82:
            n_cls = neural_pred[0]
            if n_cls == "fighting" and hits >= 6:
                return "fighting"
            if n_cls == "running" and hits >= 8 and norm_speed >= BEHAVIOR_RUN_NORM_SPEED * 0.85:
                return "running"
            if n_cls == "erratic" and hits >= 10 and dir_changes >= 3:
                return "erratic"

        if hits >= 8 and norm_speed >= BEHAVIOR_RUN_NORM_SPEED:
            return "running"
        if hits >= 12 and dir_changes >= 4:
            return "erratic"
        if dwell >= BEHAVIOR_LOITER_SECONDS and norm_speed < BEHAVIOR_WALK_NORM_SPEED:
            return "loitering"
        if hits >= 3 and norm_speed >= BEHAVIOR_WALK_NORM_SPEED:
            return "walking"
        return "standing"

    def _analyze_abandoned(self, bag_objects: list[dict], tracked_people: list[dict]) -> list[dict]:
        now = time.perf_counter()
        updated = []
        for bag in bag_objects:
            bx1, by1, bx2, by2 = bag["bbox"]
            bcx, bcy = (bx1 + bx2) * 0.5, (by1 + by2) * 0.5

            owner_near = False
            for p in tracked_people:
                px1, py1, px2, py2 = p["bbox"]
                pcx, pcy = (px1 + px2) * 0.5, (py1 + py2) * 0.5
                ph = max(30.0, py2 - py1)
                if np.hypot(bcx - pcx, bcy - pcy) < ph * 1.35:
                    owner_near = True
                    break

            matched_mem = None
            for mem in self._bag_memory:
                if np.hypot(bcx - mem["cx"], bcy - mem["cy"]) < 35.0:
                    matched_mem = mem
                    break

            if matched_mem is None:
                mem = {"id": len(self._bag_memory) + 1, "cx": bcx, "cy": bcy, "unattended_since": None if owner_near else now, "last_seen": now}
            else:
                mem = matched_mem
                mem["cx"], mem["cy"], mem["last_seen"] = bcx, bcy, now
                if owner_near:
                    mem["unattended_since"] = None
                elif mem["unattended_since"] is None:
                    mem["unattended_since"] = now

            dwell = (now - mem["unattended_since"]) if mem["unattended_since"] else 0.0
            is_abandoned = dwell >= ABANDONED_SECONDS
            updated.append(mem)
            bag["abandoned"], bag["dwell_sec"], bag["id"] = is_abandoned, dwell, mem["id"]

        self._bag_memory = [m for m in updated if now - m["last_seen"] < 2.0]
        return bag_objects
