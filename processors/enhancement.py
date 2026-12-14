# =============================================================================
# processors/enhancement.py — Предобработка кадров в сложных условиях съёмки
# Алгоритмы: CLAHE (ночь), Dark Channel Prior (туман), медианный фильтр (дождь)
# Зависимости: только OpenCV + NumPy
# =============================================================================

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from config import (
    BRIGHTNESS_THRESHOLD, FOG_CONTRAST_THRESHOLD, RAIN_STREAK_THRESHOLD,
    CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID,
    DCP_PATCH_SIZE, DCP_OMEGA, DCP_T0,
)


class ImageEnhancer:
    """
    Адаптивная предобработка видеокадров под сложные условия съёмки.
    Использует GPU (PyTorch CUDA) для быстрого дефогинга и ночной коррекции,
    с автоматическим fallback на OpenCV CPU.
    """

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self.use_cuda = torch.cuda.is_available()
        else:
            self.use_cuda = (str(device).startswith("cuda") and torch.cuda.is_available())
        self.torch_device = torch.device("cuda" if self.use_cuda else "cpu")

        self.clahe = cv2.createCLAHE(
            clipLimit=CLAHE_CLIP_LIMIT,
            tileGridSize=CLAHE_TILE_GRID
        )
        gamma = 0.6
        inv_gamma = 1.0 / gamma
        self._night_lut = np.array(
            [((i / 255.0) ** inv_gamma) * 255 for i in range(256)],
            dtype=np.uint8
        )

    # ------------------------------------------------------------------
    # Определение условий съёмки
    # ------------------------------------------------------------------

    def detect_conditions(self, frame: np.ndarray) -> dict:
        """
        Быстрый анализ кадра на уменьшенной копии (до 256px) для real-time.
        """
        h, w = frame.shape[:2]
        scale = min(1.0, 256.0 / max(h, w, 1))
        small = cv2.resize(frame, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else frame

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        saturation = float(np.mean(hsv[:, :, 1]))
        brightness = float(np.mean(hsv[:, :, 2]))

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        contrast = float(np.std(gray.astype(np.float32)))

        is_ir_night = saturation < 14.0
        is_night = brightness < BRIGHTNESS_THRESHOLD
        is_fog = (not is_ir_night) and (contrast < FOG_CONTRAST_THRESHOLD) and (brightness >= BRIGHTNESS_THRESHOLD * 0.5)

        sobel_v = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_h = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        ratio = float(np.mean(np.abs(sobel_v))) / (float(np.mean(np.abs(sobel_h))) + 1e-6)
        is_rain = ratio > (1.0 + RAIN_STREAK_THRESHOLD / 100.0) and not is_fog

        return {
            "night": is_night,
            "ir_night": is_ir_night,
            "fog": is_fog,
            "rain": is_rain,
            "brightness": brightness,
            "contrast": contrast,
        }

    # ------------------------------------------------------------------
    # Ночное усиление — CLAHE на L-канале LAB + гамма-коррекция
    # ------------------------------------------------------------------

    def enhance_night(self, frame: np.ndarray) -> np.ndarray:
        """
        Улучшение изображения в условиях низкой освещённости.
        """
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)

        l_eq = self.clahe.apply(l_ch)
        l_gamma = cv2.LUT(l_eq, self._night_lut)

        lab_eq = cv2.merge([l_gamma, a_ch, b_ch])
        return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

    # ------------------------------------------------------------------
    # Дефогинг — упрощённый Dark Channel Prior
    # ------------------------------------------------------------------

    def enhance_fog(self, frame: np.ndarray) -> np.ndarray:
        """
        Удаление тумана методом Dark Channel Prior (He et al., 2009).
        При наличии CUDA выполняет эрозию и восстановление сцены на GPU.
        """
        if self.use_cuda:
            try:
                return self._enhance_fog_cuda(frame)
            except Exception:
                pass
        return self._enhance_fog_cpu(frame)

    def _enhance_fog_cuda(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        t_img = torch.from_numpy(frame).to(self.torch_device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
        max_dim = 320
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            sh, sw = max(16, int(h * scale)), max(16, int(w * scale))
            small = F.interpolate(t_img, size=(sh, sw), mode="bilinear", align_corners=False)
            patch = max(3, int(DCP_PATCH_SIZE * scale) | 1)
        else:
            small = t_img
            patch = DCP_PATCH_SIZE

        pad = patch // 2
        dark = small.min(dim=1, keepdim=True).values
        # min-pool = -max_pool(-x)
        dark_ch = -F.max_pool2d(-dark, kernel_size=patch, stride=1, padding=pad)
        flat_dark = dark_ch.reshape(-1)
        k = max(1, int(flat_dark.numel() * 0.001))
        top_idx = torch.topk(flat_dark, k).indices
        A = small.reshape(3, -1)[:, top_idx].mean(dim=1).clamp(0.1, 1.0).view(1, 3, 1, 1)

        norm_small = small / A
        dark_norm = norm_small.min(dim=1, keepdim=True).values
        dark_norm_min = -F.max_pool2d(-dark_norm, kernel_size=patch, stride=1, padding=pad)
        t_small = (1.0 - DCP_OMEGA * dark_norm_min).clamp(DCP_T0, 1.0)
        t = F.interpolate(t_small, size=(h, w), mode="bilinear", align_corners=False) if scale < 1.0 else t_small

        J = ((t_img - A) / t + A).clamp(0.0, 1.0)
        out = (J.squeeze(0).permute(1, 2, 0) * 255.0).to(torch.uint8).cpu().numpy()
        return out

    def _enhance_fog_cpu(self, frame: np.ndarray) -> np.ndarray:
        img = frame.astype(np.float32) / 255.0
        h, w = img.shape[:2]

        max_dim = 320
        scale = min(1.0, max_dim / max(h, w))
        if scale < 1.0:
            sw, sh = max(16, int(w * scale)), max(16, int(h * scale))
            small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            patch = max(3, int(DCP_PATCH_SIZE * scale) | 1)
        else:
            small = img
            patch = DCP_PATCH_SIZE

        dark = np.min(small, axis=2)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
        dark_channel = cv2.erode(dark, kernel)

        num_pixels = dark_channel.size
        num_brightest = max(1, int(num_pixels * 0.001))
        flat_dark = dark_channel.ravel()
        indices = np.argpartition(flat_dark, -num_brightest)[-num_brightest:]
        flat_img = small.reshape(-1, 3)
        A = np.mean(flat_img[indices], axis=0)
        A = np.clip(A, 0.1, 1.0)

        norm_small = small / A[np.newaxis, np.newaxis, :]
        dark_norm = np.min(norm_small, axis=2)
        dark_norm_min = cv2.erode(dark_norm, kernel)
        t_small = 1.0 - DCP_OMEGA * dark_norm_min
        t_small = np.clip(t_small, DCP_T0, 1.0)

        t = cv2.resize(t_small, (w, h), interpolation=cv2.INTER_LINEAR) if scale < 1.0 else t_small
        t3 = t[:, :, np.newaxis]

        J = (img - A[np.newaxis, np.newaxis, :]) / t3 + A[np.newaxis, np.newaxis, :]
        J = np.clip(J, 0.0, 1.0)
        return (J * 255).astype(np.uint8)

    # ------------------------------------------------------------------
    # Удаление дождевых полос
    # ------------------------------------------------------------------

    def enhance_rain(self, frame: np.ndarray) -> np.ndarray:
        """
        Подавление дождевых артефактов (вертикальных полос).
        1. Медианный фильтр убирает импульсные артефакты (капли)
        2. Bilateral filter сохраняет края при сглаживании
        """
        # Медианный фильтр 5×5 — эффективен против дождевых капель
        derained = cv2.medianBlur(frame, 5)
        # Bilateral filter — сглаживание без размытия границ объектов
        derained = cv2.bilateralFilter(derained, d=7, sigmaColor=50, sigmaSpace=50)
        return derained

    # ------------------------------------------------------------------
    # Главный метод: адаптивная предобработка
    # ------------------------------------------------------------------

    def enhance(self, frame: np.ndarray) -> tuple[np.ndarray, dict]:
        """
        Определяет условия съёмки и последовательно применяет нужные улучшения.

        Возвращает: (enhanced_frame, conditions_dict)
        """
        conditions = self.detect_conditions(frame)
        result = frame.copy()

        try:
            # Порядок важен: сначала убираем дождь, потом туман, потом ночь
            if conditions["rain"]:
                result = self.enhance_rain(result)
            if conditions["fog"]:
                result = self.enhance_fog(result)
            if conditions["night"]:
                result = self.enhance_night(result)
        except Exception as e:
            # При ошибке улучшения возвращаем оригинал
            print(f"[Enhancement] Ошибка предобработки: {e}")
            result = frame.copy()

        return result, conditions
