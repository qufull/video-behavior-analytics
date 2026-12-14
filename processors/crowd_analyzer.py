# =============================================================================
# processors/crowd_analyzer.py — Анализ плотности и поведения толпы
# Быстрая тепловая карта (downscale + единый GaussianBlur, NumPy + OpenCV)
# =============================================================================

import numpy as np
import cv2
from config import (
    CROWD_LOW, CROWD_MEDIUM, CROWD_HIGH, CROWD_CRITICAL,
    CLUSTERING_STD_THRESHOLD,
)


class CrowdAnalyzer:
    """
    Анализирует список детекций и определяет:
    - Количество людей в кадре
    - Уровень плотности (low / medium / high / critical) и процент загрузки
    - Среднюю скорость движения (детекция паники / резкого разбегания)
    - Тепловую карту распределения людей (оптимизировано для real-time)
    - Наличие критической ситуации и её описание
    """

    def __init__(self, critical_threshold: int = CROWD_CRITICAL):
        self.critical_threshold = critical_threshold

    def analyze(self, detections: list[dict], frame_shape: tuple, build_heatmap: bool = True) -> dict:
        h, w = frame_shape[:2]
        count = len(detections)

        # 1. Плотность и процент заполненности
        density = self._classify_density(count)
        crit_limit = max(self.critical_threshold, 1)
        density_pct = min(100, int(round((count / crit_limit) * 100)))

        # 2. Анализ скорости движения объектов
        speeds = [d.get("speed", 0.0) for d in detections if d.get("speed") is not None]
        avg_speed = float(np.mean(speeds)) if speeds else 0.0

        # 3. Тепловая карта (быстрая, через downsampled mask + 1 GaussianBlur)
        density_map = self._build_heatmap(detections, h, w) if build_heatmap else None

        # 4. Проверка тревожных ситуаций (плотность, скученность, паника)
        alert, alert_message, alert_type = self._check_alert(
            detections, count, density, avg_speed, h, w
        )

        return {
            "count": count,
            "density": density,
            "density_pct": density_pct,
            "avg_speed": round(avg_speed, 2),
            "density_map": density_map,
            "alert": alert,
            "alert_message": alert_message,
            "alert_type": alert_type,
        }

    # ------------------------------------------------------------------

    def _classify_density(self, count: int) -> str:
        """Классифицирует количество людей по уровню плотности."""
        crit = self.critical_threshold
        low = min(CROWD_LOW, max(1, crit // 5))
        med = min(CROWD_MEDIUM, max(2, crit // 2))
        high = max(med + 1, crit)

        if count < low:
            return "low"
        elif count < med:
            return "medium"
        elif count < high:
            return "high"
        else:
            return "critical"

    # ------------------------------------------------------------------

    def _build_heatmap(self, detections: list[dict], h: int, w: int) -> np.ndarray:
        """
        Быстрое построение тепловой карты в реальном времени:
        - Наносим все центры на уменьшенную карту (1/4 разрешения)
        - Применяем ОДИН cv2.GaussianBlur
        - Масштабируем и раскрашиваем COLORMAP_JET
        """
        scale = 4
        sh, sw = max(1, h // scale), max(1, w // scale)
        heatmap_small = np.zeros((sh, sw), dtype=np.float32)

        if not detections:
            return np.zeros((h, w, 3), dtype=np.uint8)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cx = int(((x1 + x2) * 0.5) / scale)
            cy = int(((y1 + y2) * 0.5) / scale)
            if 0 <= cy < sh and 0 <= cx < sw:
                heatmap_small[cy, cx] += 1.0

        radius = max(int(min(sh, sw) * 0.08), 7)
        ksize = radius * 2 + 1
        blurred = cv2.GaussianBlur(heatmap_small, (ksize, ksize), sigmaX=radius * 0.45)

        max_val = float(blurred.max())
        if max_val > 0:
            blurred = (blurred / max_val) * 255.0

        heatmap_uint8 = cv2.resize(blurred.astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)
        return cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    # ------------------------------------------------------------------

    def _check_alert(
        self,
        detections: list[dict],
        count: int,
        density: str,
        avg_speed: float,
        h: int,
        w: int,
    ) -> tuple[bool, str, str]:
        """
        Проверяет условия критической ситуации:
        1. Критическая плотность (> critical_threshold)
        2. Высокая концентрация на малой площади (скученность / давка)
        3. Резкая динамика / бегство толпы (высокая средняя скорость)
        """
        if count >= self.critical_threshold:
            return True, f"Критическая плотность толпы: {count} чел.", "density"

        if count >= CROWD_LOW and len(detections) >= 3:
            centers = np.array([
                [
                    (d["bbox"][0] + d["bbox"][2]) / 2 / max(w, 1),
                    (d["bbox"][1] + d["bbox"][3]) / 2 / max(h, 1),
                ]
                for d in detections
            ], dtype=np.float32)

            std_x = float(np.std(centers[:, 0]))
            std_y = float(np.std(centers[:, 1]))
            mean_std = (std_x + std_y) / 2.0

            if mean_std < CLUSTERING_STD_THRESHOLD and count >= CROWD_MEDIUM:
                return (
                    True,
                    f"Опасная скученность (давка): {count} чел. в локальной зоне (разброс={mean_std:.3f})",
                    "clustering",
                )

            # Относительная скорость в долях диагонали кадра
            norm_speed = avg_speed / max(np.hypot(w, h), 1.0)
            if norm_speed > 0.025 and count >= CROWD_LOW:
                return (
                    True,
                    f"Резкое движение / бегство группы ({count} чел., скорость={avg_speed:.1f} px/кадр)",
                    "panic",
                )

        return False, "", ""
