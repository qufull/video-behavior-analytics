# =============================================================================
# processors/zone_analyzer.py — Пространственная аналитика:
# 1. Запретные полигональные зоны (ROI) — детекция проникновения
# 2. Маски игнорирования — исключение дорог, деревьев и бликов до анализа
# 3. Виртуальные линии подсчёта (In / Out)
# 4. 4-точечная калибровка перспективы (Homography -> м/с и чел/м²)
# =============================================================================

import cv2
import numpy as np


def _ccw(A, B, C):
    return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])


def _segments_intersect(A, B, C, D) -> bool:
    return _ccw(A, C, D) != _ccw(B, C, D) and _ccw(A, B, C) != _ccw(A, B, D)


class ZoneAnalyzer:
    """
    Управляет ROI-зонами, маской игнорирования, линией подсчёта и гомографией перспективы.
    Все координаты хранятся в нормированном виде [0.0..1.0].
    """

    def __init__(self):
        self.forbidden_polygon: list[list[float]] = []
        self.ignore_polygon: list[list[float]] = []
        self.counting_line: list[list[float]] = []
        self.homography_points: list[list[float]] = []  # 4 точки пола: TL, TR, BR, BL
        self.real_width_m: float = 6.0
        self.real_height_m: float = 6.0
        self._H_cache: tuple[tuple[int, int], np.ndarray] | None = None

        self.in_count: int = 0
        self.out_count: int = 0
        self._crossed_ids: dict[int, int] = {}
        self._prev_feet: dict[int, tuple[float, float]] = {}
        self._prev_meters: dict[int, tuple[float, float, float]] = {}  # id -> (xm, ym, frame_idx)

    def set_zones(
        self,
        polygon: list | None = None,
        line: list | None = None,
        ignore_polygon: list | None = None,
        homography_points: list | None = None,
        real_width_m: float | None = None,
        real_height_m: float | None = None,
        reset_counts: bool = False,
    ):
        if polygon is not None:
            self.forbidden_polygon = [
                [float(p[0]), float(p[1])] for p in polygon if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
        if ignore_polygon is not None:
            self.ignore_polygon = [
                [float(p[0]), float(p[1])] for p in ignore_polygon if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
        if line is not None:
            self.counting_line = [
                [float(p[0]), float(p[1])] for p in line[:2] if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
            if len(self.counting_line) < 2:
                self.counting_line = []
        if homography_points is not None:
            self.homography_points = [
                [float(p[0]), float(p[1])] for p in homography_points[:4] if isinstance(p, (list, tuple)) and len(p) >= 2
            ]
            if len(self.homography_points) < 4:
                self.homography_points = []
            self._H_cache = None
        if real_width_m is not None:
            self.real_width_m = max(0.5, float(real_width_m))
            self._H_cache = None
        if real_height_m is not None:
            self.real_height_m = max(0.5, float(real_height_m))
            self._H_cache = None
        if reset_counts:
            self.in_count = 0
            self.out_count = 0
            self._crossed_ids.clear()

    def get_config(self) -> dict:
        return {
            "forbidden_polygon": self.forbidden_polygon,
            "ignore_polygon": self.ignore_polygon,
            "counting_line": self.counting_line,
            "homography_points": self.homography_points,
            "real_width_m": self.real_width_m,
            "real_height_m": self.real_height_m,
            "calibrated": len(self.homography_points) == 4,
            "in_count": self.in_count,
            "out_count": self.out_count,
        }

    def filter_ignored(self, detections: list[dict], frame_shape: tuple) -> list[dict]:
        """Исключает детекции, попавшие внутрь маски игнорирования (деревья, дорога и т.д.)."""
        if len(self.ignore_polygon) < 3 or not detections:
            return detections
        h, w = frame_shape[:2]
        ign_px = np.array([[int(p[0] * w), int(p[1] * h)] for p in self.ignore_polygon], dtype=np.int32)
        kept = []
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            fx = float((x1 + x2) * 0.5)
            fy = float(y2)
            if cv2.pointPolygonTest(ign_px, (fx, fy), False) < 0:
                kept.append(d)
        return kept

    def _get_homography(self, w: int, h: int) -> np.ndarray | None:
        if len(self.homography_points) != 4:
            return None
        if self._H_cache is not None and self._H_cache[0] == (w, h):
            return self._H_cache[1]
        src = np.array([[p[0] * w, p[1] * h] for p in self.homography_points], dtype=np.float32)
        dst = np.array([
            [0.0, 0.0],
            [self.real_width_m, 0.0],
            [self.real_width_m, self.real_height_m],
            [0.0, self.real_height_m],
        ], dtype=np.float32)
        H = cv2.getPerspectiveTransform(src, dst)
        self._H_cache = ((w, h), H)
        return H

    def analyze(
        self,
        tracked_objects: list[dict],
        frame_shape: tuple,
        frame_idx: int,
        fps: float = 25.0,
        vehicles: list[dict] | None = None,
    ) -> dict:
        h, w = frame_shape[:2]
        intruder_ids: list[int] = []
        vehicle_intruders: list[dict] = []

        poly_px = None
        if len(self.forbidden_polygon) >= 3:
            poly_px = np.array([[int(p[0] * w), int(p[1] * h)] for p in self.forbidden_polygon], dtype=np.int32)

        # Проверка въезда транспорта в запретную (пешеходную) зону
        if poly_px is not None and vehicles:
            for v in vehicles:
                vx1, vy1, vx2, vy2 = v["bbox"]
                vcx, vcy = (vx1 + vx2) * 0.5, (vy1 + vy2) * 0.5
                if cv2.pointPolygonTest(poly_px, (float(vcx), float(vcy)), False) >= 0:
                    v["in_forbidden_zone"] = True
                    vehicle_intruders.append(v)
                else:
                    v["in_forbidden_zone"] = False

        line_px = None
        if len(self.counting_line) == 2:
            line_px = (
                (self.counting_line[0][0] * w, self.counting_line[0][1] * h),
                (self.counting_line[1][0] * w, self.counting_line[1][1] * h),
            )

        H = self._get_homography(w, h)
        in_calib_count = 0
        seen_ids = set()

        for det in tracked_objects:
            tid = det.get("id")
            x1, y1, x2, y2 = det["bbox"]
            fx = (x1 + x2) * 0.5
            fy = float(y2)

            if poly_px is not None:
                inside = cv2.pointPolygonTest(poly_px, (float(fx), float(fy)), False)
                det["in_forbidden_zone"] = (inside >= 0)
                if inside >= 0 and tid is not None:
                    intruder_ids.append(tid)
            else:
                det["in_forbidden_zone"] = False

            # Проекция в метры через гомографию
            if H is not None:
                pt = np.array([[[fx, fy]]], dtype=np.float32)
                mpt = cv2.perspectiveTransform(pt, H)[0, 0]
                xm, ym = float(mpt[0]), float(mpt[1])
                det["world_pos_m"] = [round(xm, 2), round(ym, 2)]
                if 0.0 <= xm <= self.real_width_m and 0.0 <= ym <= self.real_height_m:
                    in_calib_count += 1
                if tid is not None and tid in self._prev_meters:
                    pxm, pym, pframe = self._prev_meters[tid]
                    df = max(1, frame_idx - pframe)
                    dt = df / max(fps, 5.0)
                    det["speed_mps"] = round(float(np.hypot(xm - pxm, ym - pym) / dt), 2)
                if tid is not None:
                    self._prev_meters[tid] = (xm, ym, frame_idx)

            if tid is not None:
                seen_ids.add(tid)
                if line_px is not None and tid in self._prev_feet:
                    prev = self._prev_feet[tid]
                    curr = (fx, fy)
                    last_cross = self._crossed_ids.get(tid, -999)
                    if frame_idx - last_cross > 15 and _segments_intersect(prev, curr, line_px[0], line_px[1]):
                        ax, ay = line_px[0]
                        bx, by = line_px[1]
                        cross_val = (bx - ax) * (curr[1] - ay) - (by - ay) * (curr[0] - ax)
                        if cross_val >= 0:
                            self.in_count += 1
                        else:
                            self.out_count += 1
                        self._crossed_ids[tid] = frame_idx
                self._prev_feet[tid] = (fx, fy)

        for old_id in list(self._prev_feet.keys()):
            if old_id not in seen_ids:
                self._prev_feet.pop(old_id, None)
                self._prev_meters.pop(old_id, None)

        area_sqm = self.real_width_m * self.real_height_m if H is not None else 0.0
        people_per_sqm = round(in_calib_count / area_sqm, 2) if area_sqm > 0 else None

        alert = len(intruder_ids) > 0 or len(vehicle_intruders) > 0
        msgs = []
        if vehicle_intruders:
            msgs.append(f"Транспорт в запретной пешеходной зоне ({len(vehicle_intruders)} ед.)")
        if intruder_ids:
            msgs.append(f"Нарушение запретной зоны ({len(intruder_ids)} чел.: ID {', '.join(map(str, intruder_ids[:4]))})")
        alert_msg = "; ".join(msgs)

        return {
            "forbidden_polygon": self.forbidden_polygon,
            "ignore_polygon": self.ignore_polygon,
            "counting_line": self.counting_line,
            "homography_points": self.homography_points,
            "calibrated": H is not None,
            "people_per_sqm": people_per_sqm,
            "intruder_ids": intruder_ids,
            "vehicle_intruders": vehicle_intruders,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "alert": alert,
            "alert_message": alert_msg,
        }
