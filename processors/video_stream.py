# =============================================================================
# processors/video_stream.py — Обработчик одного видеопотока (отдельный поток)
# =============================================================================

import os
import time
import threading
import cv2
import numpy as np

from processors.enhancement import ImageEnhancer
from processors.detector import PersonDetector
from processors.tracker import IoUTracker
from processors.crowd_analyzer import CrowdAnalyzer
from utils.visualization import Visualizer
from utils.logger import EventLogger
from config import VIDEO_CODEC, VIDEO_FPS, ENABLE_ENHANCEMENT


class VideoStreamProcessor(threading.Thread):
    """
    Обрабатывает один видеопоток в отдельном потоке Python.
    Поддерживает: файл, RTSP-URL, индекс веб-камеры.
    """

    def __init__(
        self,
        stream_id: str,
        source,
        enhancer: ImageEnhancer,
        detector: PersonDetector,
        tracker: IoUTracker,
        crowd_analyzer: CrowdAnalyzer,
        event_logger: EventLogger,
        output_dir: str,
        save_video: bool,
        enable_enhancement: bool = True,
    ):
        super().__init__(name=f"Stream-{stream_id}", daemon=True)
        self.stream_id = stream_id
        self.source = source
        self.enhancer = enhancer
        self.detector = detector
        self.tracker = tracker
        self.crowd_analyzer = crowd_analyzer
        self.event_logger = event_logger
        self.output_dir = output_dir
        self.save_video = save_video
        self.enable_enhancement = enable_enhancement

        # Визуализатор — создаётся per-stream для независимого счётчика мигания
        self.visualizer = Visualizer(stream_id)

        self.frame_count = 0
        self.is_running = True

        # Статистика для итогового отчёта
        self.total_frames = 0
        self.total_alerts = 0
        self.max_people = 0
        self._start_time: float = 0.0
        self._fps: float = 0.0

        # Флаг завершения
        self._finished = threading.Event()

    # ------------------------------------------------------------------
    # Главный цикл
    # ------------------------------------------------------------------

    def run(self):
        """Основной цикл обработки видеопотока."""
        # Пытаемся открыть источник (файл / камера / RTSP)
        source = self._parse_source(self.source)
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"[Stream {self.stream_id}] ОШИБКА: не удалось открыть источник: {self.source}")
            self._finished.set()
            return

        # Параметры источника
        src_fps = cap.get(cv2.CAP_PROP_FPS) or VIDEO_FPS
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(
            f"[Stream {self.stream_id}] Открыт: {self.source} | "
            f"{src_w}×{src_h} @ {src_fps:.1f} FPS"
        )

        # Настройка VideoWriter
        writer = None
        if self.save_video:
            writer = self._create_writer(src_w, src_h, src_fps)

        self._start_time = time.time()
        fps_counter = 0
        fps_timer = time.time()
        self._fps = 0.0

        try:
            while self.is_running and cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    # Конец файла или потеря потока
                    print(f"[Stream {self.stream_id}] Поток завершён (кадр {self.frame_count})")
                    break

                self.frame_count += 1
                fps_counter += 1

                # Расчёт FPS каждую секунду
                now = time.time()
                if now - fps_timer >= 1.0:
                    self._fps = fps_counter / (now - fps_timer)
                    fps_counter = 0
                    fps_timer = now

                # ----- Пайплайн обработки -----
                try:
                    # 1. Предобработка
                    if self.enable_enhancement:
                        enhanced, conditions = self.enhancer.enhance(frame)
                    else:
                        enhanced = frame
                        conditions = {"night": False, "fog": False, "rain": False}

                    # 2. Детекция людей
                    detections = self.detector.detect(enhanced)

                    # 3. Трекинг
                    tracked = self.tracker.update(detections, enhanced)

                    # 4. Анализ плотности толпы
                    crowd_info = self.crowd_analyzer.analyze(tracked, frame.shape)

                    # 5. Визуализация
                    output_frame = self.visualizer.draw(
                        enhanced, tracked, crowd_info, conditions, self._fps
                    )

                    # 6. Сохранение кадра
                    if writer is not None:
                        writer.write(output_frame)

                    # 7. Логирование
                    self.event_logger.log_frame(
                        self.stream_id,
                        self.frame_count,
                        crowd_info,
                        tracked,
                        conditions,
                    )

                    # 8. Обновление статистики
                    self.total_frames = self.frame_count
                    if crowd_info.get("alert"):
                        self.total_alerts += 1
                    self.max_people = max(self.max_people, crowd_info.get("count", 0))

                    # 9. Вывод в консоль (каждые 30 кадров)
                    if self.frame_count % 30 == 0:
                        cond_str = ", ".join(
                            k for k, v in conditions.items()
                            if isinstance(v, bool) and v
                        ) or "normal"
                        print(
                            f"[{self.stream_id}] Кадр {self.frame_count:5d} | "
                            f"Люди: {crowd_info['count']:3d} | "
                            f"Плотность: {crowd_info['density']:8s} | "
                            f"Условия: {cond_str:20s} | "
                            f"FPS: {self._fps:.1f}"
                            + (" | ⚠ АЛЕРТ" if crowd_info.get("alert") else "")
                        )

                except Exception as e:
                    print(f"[Stream {self.stream_id}] Ошибка обработки кадра {self.frame_count}: {e}")
                    continue

        finally:
            cap.release()
            if writer:
                writer.release()
            self.event_logger.finalize()
            self._finished.set()

            elapsed = time.time() - self._start_time
            print(
                f"\n[Stream {self.stream_id}] Завершено: "
                f"{self.total_frames} кадров за {elapsed:.1f}с | "
                f"Макс. людей: {self.max_people} | "
                f"Алертов: {self.total_alerts}"
            )

    # ------------------------------------------------------------------
    # Вспомогательные методы
    # ------------------------------------------------------------------

    def stop(self):
        """Запрашивает остановку потока."""
        self.is_running = False

    def wait_until_done(self, timeout: float | None = None) -> bool:
        """Ожидает завершения потока. Возвращает True если завершился."""
        return self._finished.wait(timeout=timeout)

    def _parse_source(self, source: str):
        """Преобразует строку источника: целые числа → int (индекс камеры)."""
        try:
            return int(source)
        except (ValueError, TypeError):
            return source

    def _create_writer(self, width: int, height: int, fps: float):
        """Создаёт VideoWriter для записи выходного видео."""
        os.makedirs(self.output_dir, exist_ok=True)
        out_path = os.path.join(
            self.output_dir, f"stream_{self.stream_id}_output.mp4"
        )
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if writer.isOpened():
            print(f"[Stream {self.stream_id}] Запись видео → {out_path}")
        else:
            print(f"[Stream {self.stream_id}] ПРЕДУПРЕЖДЕНИЕ: не удалось создать VideoWriter")
            writer = None
        return writer

    @property
    def summary(self) -> dict:
        """Итоговая статистика для отчёта."""
        elapsed = time.time() - self._start_time if self._start_time else 0
        return {
            "stream_id": self.stream_id,
            "source": str(self.source),
            "total_frames": self.total_frames,
            "max_people": self.max_people,
            "total_alerts": self.total_alerts,
            "elapsed_seconds": round(elapsed, 1),
            "avg_fps": round(self.total_frames / max(elapsed, 0.001), 1),
        }
