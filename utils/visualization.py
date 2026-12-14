# =============================================================================
# utils/visualization.py — Отрисовка аннотаций на кадре
# Боксы, ID, статистика, тепловая карта, мигающий алерт
# =============================================================================

import cv2
import numpy as np
from config import (
    COLOR_LOW, COLOR_HIGH, COLOR_CRITICAL,
    HEATMAP_ALPHA, STATS_PANEL_ALPHA, ALERT_BLINK_INTERVAL,
)


class Visualizer:
    """
    Рисует на кадре все аннотации:
    - Bounding boxes людей с ID и уровнем уверенности
    - Полупрозрачную панель статистики (левый верхний угол)
    - Тепловую карту плотности (overlay)
    - Мигающую рамку и предупреждение при критической плотности
    """

    def __init__(self, stream_id: str):
        self.stream_id = stream_id
        self._frame_counter = 0  # для эффекта мигания

    def draw(
        self,
        frame: np.ndarray,
        detections: list[dict],
        crowd_info: dict,
        conditions: dict,
        fps: float = 0.0,
        show_heatmap: bool = True,
        show_trails: bool = False,
        behavior_info: dict | None = None,
        zone_info: dict | None = None,
        raw_frame: np.ndarray | None = None,
        compare_mode: bool = False,
    ) -> np.ndarray:
        """
        Компактная и чистая визуализация:
        - Опциональный режим сравнения «До / После» (compare_mode)
        - Запретные зоны (полигоны) и линия подсчёта In/Out
        - Оставленные предметы (рюкзаки/сумки)
        - Тонкие 1px обводки людей с цветовой кодировкой по поведению и мини-метки
        """
        self._frame_counter += 1
        result = frame.copy()

        density = crowd_info.get("density", "low")
        beh_alert = bool(behavior_info and behavior_info.get("alert"))
        zone_alert = bool(zone_info and zone_info.get("alert"))
        alert = bool(crowd_info.get("alert", False) or beh_alert or zone_alert)
        density_map = crowd_info.get("density_map")

        # 1. Тепловая карта (мягкое наложение)
        if show_heatmap and density_map is not None and density_map.shape[:2] == result.shape[:2]:
            result = cv2.addWeighted(result, 1.0 - HEATMAP_ALPHA * 0.75,
                                     density_map, HEATMAP_ALPHA * 0.75, 0)

        # 2. Запретные зоны (полигон) и линия подсчёта
        if zone_info:
            self._draw_zones(result, zone_info)

        # 3. Оставленные предметы и транспорт в запретной зоне
        if zone_info and zone_info.get("vehicle_intruders"):
            for veh in zone_info["vehicle_intruders"]:
                vx1, vy1, vx2, vy2 = [int(v) for v in veh["bbox"]]
                cv2.rectangle(result, (vx1, vy1), (vx2, vy2), (0, 40, 255), 2, cv2.LINE_AA)
                cv2.putText(result, "VEHICLE ZONE!", (vx1, max(12, vy1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 40, 255), 1, cv2.LINE_AA)

        if behavior_info and behavior_info.get("abandoned_items"):
            for bag in behavior_info["abandoned_items"]:
                bx1, by1, bx2, by2 = [int(v) for v in bag["bbox"]]
                is_ab = bool(bag.get("abandoned"))
                bcol = (0, 0, 255) if is_ab else (0, 210, 255)
                cv2.rectangle(result, (bx1, by1), (bx2, by2), bcol, 2 if is_ab else 1, cv2.LINE_AA)
                lbl = f"BAG! {bag.get('dwell_sec', 0):.0f}s" if is_ab else "BAG"
                cv2.putText(result, lbl, (bx1, max(12, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, bcol, 1, cv2.LINE_AA)

        # 4. Тонкие обводки людей и компактные подписи (+ скелет при критической аномалии)
        for det in detections:
            box_color = self._get_behavior_color(det)
            self._draw_detection(result, det, box_color)
            if det.get("behavior") in ("fallen", "fighting") and det.get("keypoints"):
                self._draw_skeleton(result, det["keypoints"], box_color)

        # 5. Режим сравнения «До / После» (левая половина — сырой кадр, правая — с улучшениями и аналитикой)
        if compare_mode and raw_frame is not None and raw_frame.shape[:2] == result.shape[:2]:
            h, w = result.shape[:2]
            mid = w // 2
            result[:, :mid] = raw_frame[:, :mid]
            cv2.line(result, (mid, 0), (mid, h), (255, 255, 255), 2)
            cv2.putText(result, "RAW", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2, cv2.LINE_AA)
            cv2.putText(result, "AI + ENHANCED", (mid + 12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 160), 2, cv2.LINE_AA)

        # 6. Мигающая тонкая рамка по краю кадра при критическом алерте
        if alert:
            blink_on = (self._frame_counter // ALERT_BLINK_INTERVAL) % 2 == 0
            if blink_on:
                h, w = result.shape[:2]
                cv2.rectangle(result, (0, 0), (w - 1, h - 1), (40, 60, 255), 3)

        return result

    def _draw_zones(self, frame: np.ndarray, zone_info: dict) -> None:
        h, w = frame.shape[:2]

        # Маска игнорирования (серый полупрозрачный контур)
        ign = zone_info.get("ignore_polygon") or []
        if len(ign) >= 3:
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in ign], dtype=np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts], (90, 95, 105))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=(180, 185, 195), thickness=1, lineType=cv2.LINE_AA)

        # Калиброванная 4-точечная область гомографии (м²)
        homo = zone_info.get("homography_points") or []
        if len(homo) == 4:
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in homo], dtype=np.int32)
            cv2.polylines(frame, [pts], isClosed=True, color=(230, 200, 60), thickness=1, lineType=cv2.LINE_AA)
            pps = zone_info.get("people_per_sqm")
            if pps is not None:
                cv2.putText(frame, f"{pps:.2f} p/m2", (pts[0][0], max(14, pts[0][1] - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 220, 80), 1, cv2.LINE_AA)

        poly = zone_info.get("forbidden_polygon") or []
        if len(poly) >= 3:
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in poly], dtype=np.int32)
            overlay = frame.copy()
            col = (40, 50, 255) if zone_info.get("alert") else (60, 140, 255)
            cv2.fillPoly(overlay, [pts], col)
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
            cv2.polylines(frame, [pts], isClosed=True, color=col, thickness=2, lineType=cv2.LINE_AA)

        line = zone_info.get("counting_line") or []
        if len(line) == 2:
            p1 = (int(line[0][0] * w), int(line[0][1] * h))
            p2 = (int(line[1][0] * w), int(line[1][1] * h))
            cv2.line(frame, p1, p2, (255, 190, 40), 2, cv2.LINE_AA)
            cv2.circle(frame, p1, 4, (255, 255, 255), -1)
            cv2.circle(frame, p2, 4, (255, 255, 255), -1)
            txt = f"IN:{zone_info.get('in_count', 0)} OUT:{zone_info.get('out_count', 0)}"
            cv2.putText(frame, txt, (p1[0], max(16, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 230, 100), 1, cv2.LINE_AA)

    def _draw_skeleton(self, frame: np.ndarray, kpts: list, color: tuple[int, int, int]) -> None:
        pairs = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
        pts = np.array(kpts, dtype=np.float32)
        for i, j in pairs:
            if i < len(pts) and j < len(pts) and pts[i, 2] > 0.3 and pts[j, 2] > 0.3:
                cv2.line(frame, (int(pts[i, 0]), int(pts[i, 1])), (int(pts[j, 0]), int(pts[j, 1])), color, 1, cv2.LINE_AA)

    def _get_behavior_color(self, det: dict) -> tuple[int, int, int]:
        """Мягкая цветовая кодировка обводок (BGR)."""
        if det.get("in_forbidden_zone"):
            return (40, 40, 255)
        beh = det.get("behavior", "standing")
        if beh in ("fallen", "fighting"):
            return (40, 40, 255)      # красный
        if beh == "running":
            return (0, 150, 255)     # оранжевый
        if beh in ("erratic", "hands_up"):
            return (220, 60, 240)    # пурпурный
        if det.get("counter_flow"):
            return (0, 220, 255)     # жёлтый
        if beh == "loitering":
            return (255, 200, 40)    # голубой
        if beh == "walking":
            return (110, 225, 110)   # мягкий зелёный
        return (210, 200, 140)       # спокойный серо-голубой (стоит)

    def _draw_trail(
        self,
        frame: np.ndarray,
        det: dict,
        color: tuple[int, int, int],
    ) -> None:
        """Рисует траекторию перемещения объекта."""
        history = det.get("history")
        if not history or len(history) < 2:
            return
        try:
            pts = np.array([[int(p[0]), int(p[1])] for p in history if len(p) >= 2], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
        except Exception:
            pass

    # ------------------------------------------------------------------

    def _get_box_color(self, density: str) -> tuple[int, int, int]:
        """Возвращает цвет бокса в зависимости от плотности."""
        if density == "critical":
            return COLOR_CRITICAL
        elif density == "high":
            return COLOR_HIGH
        else:
            return COLOR_LOW

    def _draw_detection(
        self,
        frame: np.ndarray,
        det: dict,
        color: tuple[int, int, int],
    ) -> None:
        """Рисует тонкую аккуратную обводку и компактную мини-метку над объектом."""
        try:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
            track_id = det.get("id")
            beh = det.get("behavior", "")
            is_anom = beh in ("fallen", "fighting", "running", "erratic", "loitering", "hands_up") or bool(det.get("counter_flow")) or bool(det.get("in_forbidden_zone"))

            # Тонкая обводка (2px только при аномалии, 1px в норме)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if is_anom else 1, cv2.LINE_AA)

            # Компактная метка: только #ID, а тег — только при аномалии
            tag_map = {
                "loitering": "WAIT",
                "running": "RUN",
                "fallen": "FALL!",
                "fighting": "FIGHT!",
                "hands_up": "HANDS",
                "erratic": "ERR",
            }
            tag = "ZONE!" if det.get("in_forbidden_zone") else ("ANTI" if det.get("counter_flow") else tag_map.get(beh, ""))
            label = f"#{track_id}" if track_id is not None else "#"
            if tag:
                label += f" {tag}"

            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.36
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            pad = 2
            label_y = max(y1 - 2, th + pad * 2)
            cv2.rectangle(
                frame,
                (x1, label_y - th - pad * 2),
                (x1 + tw + pad * 2, label_y),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                frame, label,
                (x1 + pad, label_y - pad - 1),
                font, font_scale,
                (15, 20, 25),
                thickness, cv2.LINE_AA,
            )
        except Exception:
            pass

    def _draw_stats_panel(
        self,
        frame: np.ndarray,
        count: int,
        density: str,
        fps: float,
        conditions: dict,
        behavior_info: dict | None = None,
    ) -> None:
        """Рисует полупрозрачную панель статистики в левом верхнем углу."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX

        condition_str = " ".join([
            k.upper()
            for k, v in conditions.items()
            if isinstance(v, bool) and v
        ]) or "NORMAL"

        lines = [
            f"Stream: {self.stream_id}",
            f"People: {count} ({density.upper()})",
            f"FPS: {fps:.1f} | {condition_str}",
        ]
        if behavior_info:
            bc = behavior_info.get("counts", {})
            lines.append(
                f"Walk:{bc.get('walking',0)} Stay:{bc.get('standing',0)} "
                f"Run:{bc.get('running',0)} Fall:{bc.get('fallen',0)}"
            )

        # Вычисляем размер панели
        font_scale = 0.55
        thickness = 1
        line_height = 22
        padding = 8
        max_width = max(
            cv2.getTextSize(line, font, font_scale, thickness)[0][0]
            for line in lines
        )
        panel_w = max_width + padding * 2
        panel_h = len(lines) * line_height + padding * 2

        # Рисуем полупрозрачный прямоугольник-фон
        overlay = frame.copy()
        cv2.rectangle(overlay, (5, 5), (5 + panel_w, 5 + panel_h), (0, 0, 0), cv2.FILLED)
        cv2.addWeighted(overlay, STATS_PANEL_ALPHA, frame, 1 - STATS_PANEL_ALPHA, 0, frame)

        # Пишем текст
        for i, line in enumerate(lines):
            y = 5 + padding + (i + 1) * line_height - 5
            # Плотность — выделить цветом
            if "Density" in line:
                if density == "critical":
                    text_color = (0, 0, 255)
                elif density == "high":
                    text_color = (0, 200, 255)
                else:
                    text_color = (0, 255, 0)
            else:
                text_color = (255, 255, 255)

            cv2.putText(
                frame, line,
                (5 + padding, y),
                font, font_scale, text_color, thickness, cv2.LINE_AA,
            )

    def _draw_alert(self, frame: np.ndarray, message: str) -> None:
        """
        Мигающая красная рамка по периметру кадра.
        Текст предупреждения по центру сверху.
        Мигание реализовано через счётчик кадров.
        """
        h, w = frame.shape[:2]
        blink_on = (self._frame_counter // ALERT_BLINK_INTERVAL) % 2 == 0

        if blink_on:
            # Рамка 4 пикселя по периметру кадра
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 255), 4)

        # Текст алерта — всегда виден (не мигает)
        alert_text = f"\u26a0 {message}"
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.7
        thickness = 2
        (tw, th), _ = cv2.getTextSize(alert_text, font, font_scale, thickness)
        tx = max(0, (w - tw) // 2)
        ty = th + 10

        # Фон под текстом
        cv2.rectangle(frame, (tx - 5, 5), (tx + tw + 5, ty + 5), (0, 0, 0), cv2.FILLED)
        cv2.putText(
            frame, alert_text,
            (tx, ty),
            font, font_scale, (0, 0, 255), thickness, cv2.LINE_AA,
        )
