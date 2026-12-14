#!/usr/bin/env python3
# =============================================================================
# main.py — Точка входа системы видеонаблюдения
# Запуск обработки нескольких видеопотоков в параллельных потоках
# =============================================================================

import argparse
import os
import sys
import signal
import time

from processors.enhancement import ImageEnhancer
from processors.detector import PersonDetector
from processors.tracker import IoUTracker
from processors.crowd_analyzer import CrowdAnalyzer
from processors.video_stream import VideoStreamProcessor
from utils.logger import EventLogger
from config import (
    YOLO_MODEL, DEVICE, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    OUTPUT_DIR, SAVE_VIDEO, SAVE_JSON_LOG, ENABLE_ENHANCEMENT,
)


# =============================================================================
# Аргументы командной строки
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Video Surveillance System — Автоматизированный анализ поведения объектов\n"
            "в видеопотоке в сложных условиях видеонаблюдения"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  python main.py --sources video1.mp4 video2.mp4
  python main.py --sources 0 1 --device cpu
  python main.py --sources rtsp://192.168.1.1/stream --model yolov8s.pt
  python main.py --sources crowd.mp4 --no-save-video --conf 0.4
        """,
    )
    parser.add_argument(
        "--sources", nargs="+", required=True,
        help="Источники видео: пути к файлам, RTSP URL или индексы камер (0, 1, ...)",
    )
    parser.add_argument(
        "--model", default=YOLO_MODEL,
        help=f"Путь к YOLO модели (default: {YOLO_MODEL})",
    )
    parser.add_argument(
        "--device", default=DEVICE, choices=["cuda", "cpu"],
        help=f"Вычислительное устройство (default: {DEVICE})",
    )
    parser.add_argument(
        "--conf", type=float, default=CONFIDENCE_THRESHOLD,
        help=f"Порог уверенности детекции (default: {CONFIDENCE_THRESHOLD})",
    )
    parser.add_argument(
        "--iou", type=float, default=IOU_THRESHOLD,
        help=f"Порог IoU для NMS (default: {IOU_THRESHOLD})",
    )
    parser.add_argument(
        "--output-dir", default=OUTPUT_DIR,
        help=f"Директория для сохранения результатов (default: {OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no-save-video", action="store_true",
        help="Не сохранять выходные видео (только JSON-лог)",
    )
    parser.add_argument(
        "--no-enhance", action="store_true",
        help="Отключить предобработку изображения",
    )
    parser.add_argument(
        "--stream-ids", nargs="+", default=None,
        help="Имена потоков (по умолчанию: cam_00, cam_01, ...)",
    )
    return parser.parse_args()


# =============================================================================
# Вспомогательные функции
# =============================================================================

def print_banner():
    banner = """
╔══════════════════════════════════════════════════════════════════╗
║        СИСТЕМА ВИДЕОНАБЛЮДЕНИЯ С АНАЛИЗОМ ТОЛПЫ                 ║
║   Automated Behavior Analysis in Complex Video Surveillance      ║
╚══════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def print_summary(processors: list[VideoStreamProcessor]):
    """Итоговая статистика по всем потокам."""
    print("\n" + "=" * 65)
    print("ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 65)
    print(f"{'Поток':<12} {'Кадры':>8} {'Макс.людей':>12} {'Алертов':>9} {'FPS':>8}")
    print("-" * 65)
    for p in processors:
        s = p.summary
        print(
            f"{s['stream_id']:<12} {s['total_frames']:>8} {s['max_people']:>12} "
            f"{s['total_alerts']:>9} {s['avg_fps']:>8.1f}"
        )
    print("=" * 65)
    print(f"Результаты сохранены в: {processors[0].output_dir if processors else OUTPUT_DIR}")


# =============================================================================
# Точка входа
# =============================================================================

def main():
    print_banner()
    args = parse_args()

    # Директория вывода
    os.makedirs(args.output_dir, exist_ok=True)

    # Формирование ID потоков
    if args.stream_ids and len(args.stream_ids) == len(args.sources):
        stream_ids = args.stream_ids
    else:
        stream_ids = [f"cam_{i:02d}" for i in range(len(args.sources))]

    save_video = not args.no_save_video
    enable_enhancement = not args.no_enhance

    print(f"[Main] Источников видео: {len(args.sources)}")
    print(f"[Main] Устройство: {args.device}")
    print(f"[Main] Модель: {args.model}")
    print(f"[Main] Улучшение изображения: {'ВКЛ' if enable_enhancement else 'ВЫКЛ'}")
    print(f"[Main] Сохранение видео: {'ВКЛ' if save_video else 'ВЫКЛ'}")
    print(f"[Main] Директория вывода: {os.path.abspath(args.output_dir)}")
    print()

    # Инициализируем общие компоненты
    # Детектор один — он потокобезопасен (модель PyTorch допускает параллельный инференс)
    try:
        detector = PersonDetector(args.model, args.device, args.conf, args.iou)
    except Exception as e:
        print(f"[Main] КРИТИЧЕСКАЯ ОШИБКА: не удалось загрузить модель: {e}")
        print("[Main] Убедитесь, что ultralytics и torch установлены корректно.")
        sys.exit(1)

    # Создаём процессоры для каждого потока
    processors: list[VideoStreamProcessor] = []

    for source, stream_id in zip(args.sources, stream_ids):
        enhancer = ImageEnhancer()          # независимый на каждый поток
        tracker = IoUTracker()              # независимый на каждый поток
        crowd_analyzer = CrowdAnalyzer()   # независимый на каждый поток
        event_logger = EventLogger(stream_id, args.output_dir)

        proc = VideoStreamProcessor(
            stream_id=stream_id,
            source=source,
            enhancer=enhancer,
            detector=detector,
            tracker=tracker,
            crowd_analyzer=crowd_analyzer,
            event_logger=event_logger,
            output_dir=args.output_dir,
            save_video=save_video,
            enable_enhancement=enable_enhancement,
        )
        processors.append(proc)

    # Обработчик Ctrl+C — корректное завершение всех потоков
    def signal_handler(sig, frame):
        print("\n[Main] Получен сигнал остановки. Завершение потоков...")
        for p in processors:
            p.stop()

    signal.signal(signal.SIGINT, signal_handler)

    # Запускаем все потоки
    print(f"[Main] Запуск {len(processors)} потоков обработки...")
    for p in processors:
        p.start()

    # Ждём завершения всех потоков
    try:
        while any(p.is_alive() for p in processors):
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[Main] Прерывание пользователем...")
        for p in processors:
            p.stop()
        for p in processors:
            p.join(timeout=5.0)

    for p in processors:
        p.join()

    print_summary(processors)


if __name__ == "__main__":
    main()
