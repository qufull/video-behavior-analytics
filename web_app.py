#!/usr/bin/env python3
# =============================================================================
# web_app.py — Веб-интерфейс реального времени системы видеонаблюдения
# Поддержка: YOLOv8 + YOLOv8-Pose, ByteTrack + Re-ID, GPU предобработка,
# зоны ROI и подсчёт пересечений, оставленные предметы, SQLite + видеоклипы тревог,
# режим сравнения До/После, SSE-стриминг телеметрии и экспорт отчёта CSV.
# =============================================================================

try:
    from flask import Flask, Response, render_template, jsonify, request, send_from_directory
except ImportError:
    raise SystemExit(
        "\n[ERROR] Flask не найден. Установите зависимости:\n"
        "  pip install flask\n"
    )

import argparse
from collections import deque
import json
import os
import shutil
import signal
import sys
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
import torch
from werkzeug.utils import secure_filename

from processors.enhancement import ImageEnhancer
from processors.detector import PersonDetector, BatchInferenceWorker
from processors.tracker import IoUTracker
from processors.crowd_analyzer import CrowdAnalyzer
from processors.behavior_analyzer import BehaviorAnalyzer
from processors.zone_analyzer import ZoneAnalyzer
from processors.video_stream import VideoStreamProcessor
from utils.logger import EventLogger, IncidentDB
from config import (
    YOLO_MODEL, YOLO_POSE_MODEL, CONFIDENCE_THRESHOLD, IOU_THRESHOLD,
    CROWD_CRITICAL, OUTPUT_DIR, VIDEO_FPS, CLIP_COOLDOWN_SECONDS,
    RTSP_RECONNECT_MAX_DELAY,
)


_PLACEHOLDER_FRAME: bytes | None = None
UPLOAD_DIR = "uploads"
ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def _make_placeholder(label: str = "Connecting...") -> bytes:
    img = np.full((360, 640, 3), (242, 236, 230), dtype="uint8")
    cv2.putText(img, label, (195, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (140, 125, 110), 2, cv2.LINE_AA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes()


def _get_placeholder() -> bytes:
    global _PLACEHOLDER_FRAME
    if _PLACEHOLDER_FRAME is None:
        _PLACEHOLDER_FRAME = _make_placeholder("No Signal")
    return _PLACEHOLDER_FRAME


def _simulate_degradation(frame: np.ndarray, mode: str) -> np.ndarray:
    if mode == "night":
        dark = (frame.astype(np.float32) * 0.24).clip(0, 255).astype(np.uint8)
        noise = np.random.normal(0, 6, dark.shape).astype(np.int16)
        return np.clip(dark.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    elif mode == "fog":
        fog_layer = np.full_like(frame, 218)
        return cv2.addWeighted(frame, 0.38, fog_layer, 0.62, 0)
    elif mode == "rain":
        out = frame.copy()
        h, w = out.shape[:2]
        num_drops = max(80, (w * h) // 3500)
        xs = np.random.randint(0, w, num_drops)
        ys = np.random.randint(0, h - 25, num_drops)
        for x, y in zip(xs, ys):
            length = np.random.randint(12, 26)
            cv2.line(out, (int(x), int(y)), (int(x + 2), int(y + length)), (220, 230, 240), 1)
        return cv2.addWeighted(out, 0.85, np.full_like(out, 180), 0.15, 0)
    return frame


def _resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        print("[Web] ПРЕДУПРЕЖДЕНИЕ: CUDA недоступна — переключение на CPU.")
        return "cpu"
    return requested


def _save_clip_async(frames: list[np.ndarray], thumb: np.ndarray, clips_dir: str, clip_name: str, thumb_name: str, fps: float):
    """Асинхронная запись видеоклипа тревоги + ротация архива (макс. 200 файлов)."""
    try:
        os.makedirs(clips_dir, exist_ok=True)
        if thumb is not None:
            cv2.imwrite(os.path.join(clips_dir, thumb_name), thumb, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if frames:
            h, w = frames[0].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(os.path.join(clips_dir, clip_name), fourcc, max(8.0, min(30.0, fps)), (w, h))
            if writer.isOpened():
                for fr in frames:
                    writer.write(fr)
                writer.release()

        # Авто-ротация: оставляем не более 200 последних файлов в output/clips/
        files = sorted(
            [os.path.join(clips_dir, fn) for fn in os.listdir(clips_dir)],
            key=os.path.getmtime,
        )
        if len(files) > 200:
            for old_f in files[:len(files) - 200]:
                try:
                    os.remove(old_f)
                except OSError:
                    pass
    except Exception as e:
        print(f"[Clips] Ошибка сохранения клипа: {e}")


_webhook_stats: dict = {"sent": 0, "failed": 0, "last_error": ""}
_webhook_lock = threading.Lock()


def _dispatch_webhook_async(url: str, payload: dict):
    """Отправка тревоги во внешний Webhook с повторами (1s -> 3s -> 7s) без блокировки потока."""
    if not url:
        return

    def _send():
        import urllib.request
        delays = (1.0, 3.0, 7.0)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_err = ""
        for idx, wait_s in enumerate(delays):
            try:
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    if 200 <= resp.status < 300:
                        with _webhook_lock:
                            _webhook_stats["sent"] += 1
                        return
                    last_err = f"HTTP {resp.status}"
            except Exception as e:
                last_err = str(e)
            if idx < len(delays) - 1:
                time.sleep(wait_s)
        with _webhook_lock:
            _webhook_stats["failed"] += 1
            _webhook_stats["last_error"] = last_err
        print(f"[Webhook] Ошибка доставки после {len(delays)} попыток: {last_err}")

    threading.Thread(target=_send, daemon=True).start()


# =============================================================================
# LatestFrameReader — Отдельный поток чтения RTSP/файла с бесконечным watchdog
# =============================================================================

class LatestFrameReader:
    """
    Читает кадры в отдельном потоке:
    - Для live (RTSP/USB) держит 1 свежайший кадр без накопления буфера и
      бесконечно переподключается при обрыве связи с экспоненциальной паузой.
    - Для видеофайлов удерживает заданный FPS и поддерживает цикл.
    """

    def __init__(self, source, stream_id: str, is_live: bool, loop_file: bool = True):
        self.source = source
        self.stream_id = stream_id
        self.is_live = is_live
        self.loop_file = loop_file

        self._cond = threading.Condition()
        self._running = True
        self._paused = False
        self._frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_read_seq = 0

        self.src_fps = VIDEO_FPS
        self.src_w = 640
        self.src_h = 480
        self.status = "starting"
        self.reconnect_count = 0
        self._ready = threading.Event()
        self._failed_init = False

        self._thread = threading.Thread(target=self._run, name=f"Reader-{stream_id}", daemon=True)
        self._thread.start()

    def _open_capture(self):
        if isinstance(self.source, str) and self.source.lower().startswith("rtsp://"):
            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|stimeout;5000000")
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened() and isinstance(self.source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        if cap.isOpened() and self.is_live:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def wait_ready(self, timeout: float = 8.0) -> bool:
        self._ready.wait(timeout=timeout)
        return not self._failed_init

    def set_paused(self, paused: bool) -> None:
        self._paused = paused

    def read_latest(self, timeout: float = 0.5) -> np.ndarray | None:
        with self._cond:
            if self._frame_seq == self._last_read_seq:
                self._cond.wait(timeout=timeout)
            if self._frame_seq == self._last_read_seq or self._frame is None:
                return None
            self._last_read_seq = self._frame_seq
            return self._frame.copy()

    def stop(self) -> None:
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=2.5)

    def _run(self) -> None:
        cap = self._open_capture()
        if not cap.isOpened():
            if not self.is_live:
                self.status = "error"
                self._failed_init = True
                self._ready.set()
                return
            # Для live-источника не сдаёмся сразу — уходим в бесконечный watchdog
            self.status = "reconnecting"
            self._ready.set()
            cap = None
        else:
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.src_fps = fps if (fps and 1 < fps <= 120) else VIDEO_FPS
            self.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            self.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            self.status = "running"
            self._ready.set()

        frame_dt = (1.0 / self.src_fps) if not self.is_live else 0.0
        try:
            while self._running:
                if self._paused:
                    time.sleep(0.08)
                    continue

                if cap is None or not cap.isOpened():
                    if not self.is_live:
                        break
                    self.status = "reconnecting"
                    delay = min(RTSP_RECONNECT_MAX_DELAY, 2.0 * (2 ** min(4, self.reconnect_count)))
                    self.reconnect_count += 1
                    print(f"[Stream {self.stream_id}] Попытка RTSP-переподключения #{self.reconnect_count} через {delay:.0f}с...")
                    time.sleep(delay)
                    if not self._running:
                        break
                    cap = self._open_capture()
                    if cap.isOpened():
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        self.src_fps = fps if (fps and 1 < fps <= 120) else VIDEO_FPS
                        self.src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
                        self.src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
                        self.status = "running"
                        print(f"[Stream {self.stream_id}] Камера переподключена (#{self.reconnect_count}).")
                    continue

                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if not self.is_live:
                        if self.loop_file and self._frame_seq > 0:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        break
                    cap.release()
                    cap = None
                    continue

                self.status = "running"
                with self._cond:
                    self._frame = frame
                    self._frame_seq += 1
                    self._cond.notify_all()

                if not self.is_live and frame_dt > 0:
                    rem = frame_dt - (time.perf_counter() - t0)
                    if rem > 0.002:
                        time.sleep(min(0.05, rem))
        finally:
            if cap is not None:
                cap.release()


# =============================================================================
# WebVideoStreamProcessor
# =============================================================================

class WebVideoStreamProcessor(VideoStreamProcessor):
    def __init__(
        self,
        loop_file: bool = True,
        save_video: bool = False,
        enable_enhancement: bool = True,
        show_heatmap: bool = True,
        show_trails: bool = False,
        enable_pose: bool = True,
        compare_mode: bool = False,
        clips_dir: str = "output/clips",
        sector: str = "Сектор А • Центр",
        priority: str = "high",
        map_pos: list[float] | None = None,
        batch_worker: BatchInferenceWorker | None = None,
        **kwargs,
    ):
        super().__init__(save_video=save_video, enable_enhancement=enable_enhancement, **kwargs)
        self.batch_worker = batch_worker
        self.behavior_analyzer = BehaviorAnalyzer()
        self.zone_analyzer = ZoneAnalyzer()
        self.sector = sector
        self.priority = priority
        self.map_pos = map_pos or [30, 45]
        self.loop_file = loop_file
        self.show_heatmap = show_heatmap
        self.show_trails = show_trails
        self.enable_pose = enable_pose
        self.compare_mode = compare_mode
        self.paused = False
        self.simulate_condition = "none"
        self.clips_dir = clips_dir
        self._reader: LatestFrameReader | None = None

        self._frame_lock = threading.Lock()
        self.latest_frame: bytes | None = None
        self.history: deque = deque(maxlen=40)
        self._clip_buffer: deque = deque(maxlen=65)  # ~2.5-3 сек pre-event буфера
        self._last_hist_time = 0.0
        self._last_clip_time = 0.0

        self.latest_stats: dict = {
            "stream_id": self.stream_id,
            "source": str(self.source),
            "sector": getattr(self, "sector", "Сектор А • Центр"),
            "priority": getattr(self, "priority", "high"),
            "map_pos": getattr(self, "map_pos", [30, 40]),
            "people_count": 0,
            "density": "low",
            "density_pct": 0,
            "avg_speed": 0.0,
            "alert": False,
            "alert_message": "",
            "fps": 0.0,
            "latency_ms": 0.0,
            "total_frames": 0,
            "total_alerts": 0,
            "max_people": 0,
            "behavior": {"counts": {}, "dominant_ru": "—", "anomalies": [], "interaction_count": 0, "counter_flow_count": 0},
            "zones": self.zone_analyzer.get_config(),
            "conditions": {"night": False, "fog": False, "rain": False},
            "settings": self._build_settings_dict(),
            "status": "starting",
            "history": [],
        }

    def _build_settings_dict(self) -> dict:
        return {
            "enable_enhancement": self.enable_enhancement,
            "show_heatmap": self.show_heatmap,
            "show_trails": self.show_trails,
            "enable_pose": self.enable_pose,
            "compare_mode": self.compare_mode,
            "simulate": self.simulate_condition,
            "paused": self.paused,
            "conf": round(self.detector.conf, 2),
            "crowd_critical": self.crowd_analyzer.critical_threshold,
        }

    def update_settings(self, payload: dict) -> dict:
        with self._frame_lock:
            if "enable_enhancement" in payload:
                self.enable_enhancement = bool(payload["enable_enhancement"])
            if "show_heatmap" in payload:
                self.show_heatmap = bool(payload["show_heatmap"])
            if "show_trails" in payload:
                self.show_trails = bool(payload["show_trails"])
            if "enable_pose" in payload:
                self.enable_pose = bool(payload["enable_pose"])
            if "compare_mode" in payload:
                self.compare_mode = bool(payload["compare_mode"])
            if "paused" in payload:
                self.paused = bool(payload["paused"])
                if self._reader is not None:
                    self._reader.set_paused(self.paused)
            if "simulate" in payload and payload["simulate"] in ("none", "night", "fog", "rain"):
                self.simulate_condition = payload["simulate"]
            if "crowd_critical" in payload:
                try:
                    self.crowd_analyzer.critical_threshold = max(1, int(payload["crowd_critical"]))
                except (ValueError, TypeError):
                    pass
            if "conf" in payload:
                try:
                    self.detector.conf = float(np.clip(float(payload["conf"]), 0.05, 0.95))
                except (ValueError, TypeError):
                    pass
            self.latest_stats["settings"] = self._build_settings_dict()
            return dict(self.latest_stats["settings"])

    def run(self):
        source = self._parse_source(self.source)
        is_live = isinstance(source, int) or (
            isinstance(source, str) and source.lower().startswith(("rtsp://", "http://", "https://"))
        )

        reader = LatestFrameReader(source, self.stream_id, is_live=is_live, loop_file=self.loop_file)
        self._reader = reader
        reader.set_paused(self.paused)
        if not reader.wait_ready(timeout=8.0):
            print(f"[Stream {self.stream_id}] ОШИБКА: не удалось открыть источник: {self.source}")
            with self._frame_lock:
                self.latest_stats["status"] = "error"
            reader.stop()
            self._finished.set()
            return

        src_fps = reader.src_fps
        src_w = reader.src_w
        src_h = reader.src_h

        max_width = 960
        if src_w > max_width:
            proc_w = max_width
            proc_h = int(src_h * (max_width / src_w))
        else:
            proc_w, proc_h = src_w, src_h

        writer = self._create_writer(proc_w, proc_h, src_fps) if self.save_video else None

        self._start_time = time.time()
        fps_counter = 0
        fps_timer = time.time()
        self._fps = 0.0

        try:
            while self.is_running:
                if self.paused:
                    with self._frame_lock:
                        self.latest_stats["status"] = "paused"
                    time.sleep(0.1)
                    continue

                if reader.status == "reconnecting":
                    with self._frame_lock:
                        self.latest_stats["status"] = "reconnecting"
                        self.latest_stats["reconnect_count"] = reader.reconnect_count
                    time.sleep(0.2)
                    continue

                frame = reader.read_latest(timeout=0.5)
                if frame is None:
                    if not reader._thread.is_alive() and not is_live:
                        break
                    continue

                t_frame_start = time.perf_counter()

                if frame.shape[1] != proc_w or frame.shape[0] != proc_h:
                    frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

                self.frame_count += 1
                fps_counter += 1

                now = time.time()
                if now - fps_timer >= 0.8:
                    self._fps = fps_counter / (now - fps_timer)
                    fps_counter = 0
                    fps_timer = now

                try:
                    work_frame = _simulate_degradation(frame, self.simulate_condition) if self.simulate_condition != "none" else frame

                    # 1. Предобработка (CUDA/CPU) + ИК-режим
                    if self.enable_enhancement:
                        enhanced, conditions = self.enhancer.enhance(work_frame)
                    else:
                        enhanced = work_frame
                        conditions = self.enhancer.detect_conditions(work_frame)

                    # 2. Пакетная детекция на GPU через BatchInferenceWorker + фильтрация маской
                    run_pose = self.enable_pose and (self.frame_count % 2 == 1)
                    if self.batch_worker is not None:
                        det_bundle = self.batch_worker.submit(enhanced, detect_pose=run_pose, conf=self.detector.conf)
                    else:
                        with _detector_lock:
                            det_bundle = self.detector.detect_all(enhanced, detect_pose=run_pose)
                    people_filt = self.zone_analyzer.filter_ignored(det_bundle["people"], enhanced.shape)
                    low_filt = self.zone_analyzer.filter_ignored(det_bundle["people_low"], enhanced.shape)

                    # 3. ByteTrack + Re-ID трекинг
                    tracked = self.tracker.update(
                        people_filt,
                        enhanced,
                        low_detections=low_filt,
                    )

                    # 4. Зоны ROI / гомография (включая транспорт), толпа, скелет/GRU поведение и огонь
                    eff_fps = max(10.0, self._fps or src_fps)
                    zone_info = self.zone_analyzer.analyze(
                        tracked, enhanced.shape, self.frame_count, fps=eff_fps, vehicles=det_bundle.get("vehicles")
                    )
                    crowd_info = self.crowd_analyzer.analyze(tracked, enhanced.shape, build_heatmap=self.show_heatmap)
                    behavior_info = self.behavior_analyzer.analyze(
                        tracked, enhanced.shape, bag_objects=det_bundle["objects"],
                        zone_info=zone_info, frame=enhanced, conditions=conditions,
                    )

                    # 5. Визуализация
                    output_frame = self.visualizer.draw(
                        enhanced,
                        tracked,
                        crowd_info,
                        conditions,
                        self._fps,
                        show_heatmap=self.show_heatmap,
                        show_trails=self.show_trails,
                        behavior_info=behavior_info,
                        zone_info=zone_info,
                        raw_frame=work_frame,
                        compare_mode=self.compare_mode,
                    )

                    if writer is not None:
                        writer.write(output_frame)

                    self._clip_buffer.append(output_frame)

                    any_alert = bool(crowd_info.get("alert") or behavior_info.get("alert") or zone_info.get("alert"))
                    clip_file, thumb_file = "", ""
                    if any_alert and (now - self._last_clip_time >= CLIP_COOLDOWN_SECONDS) and len(self._clip_buffer) >= 5:
                        self._last_clip_time = now
                        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        clip_file = f"{self.stream_id}_{stamp}.mp4"
                        thumb_file = f"{self.stream_id}_{stamp}.jpg"
                        frames_copy = list(self._clip_buffer)
                        thumb_copy = output_frame.copy()
                        threading.Thread(
                            target=_save_clip_async,
                            args=(frames_copy, thumb_copy, self.clips_dir, clip_file, thumb_file, max(10.0, self._fps or 15.0)),
                            daemon=True,
                        ).start()
                        if _runtime_cfg.get("webhook_url"):
                            _dispatch_webhook_async(_runtime_cfg["webhook_url"], {
                                "stream_id": self.stream_id,
                                "timestamp": stamp,
                                "people_count": crowd_info.get("count", 0),
                                "alert_message": behavior_info.get("alert_message") or crowd_info.get("alert_message") or zone_info.get("alert_message"),
                            })

                    self.event_logger.log_frame(
                        self.stream_id,
                        self.frame_count,
                        crowd_info,
                        tracked,
                        conditions,
                        behavior_info=behavior_info,
                        zone_info=zone_info,
                        clip_file=clip_file,
                        thumb_file=thumb_file,
                    )

                    self.total_frames = self.frame_count
                    if any_alert:
                        self.total_alerts += 1
                    self.max_people = max(self.max_people, crowd_info.get("count", 0))
                    latency_ms = round((time.perf_counter() - t_frame_start) * 1000.0, 1)

                    _, buf = cv2.imencode(".jpg", output_frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    frame_bytes = buf.tobytes()

                    if now - self._last_hist_time >= 0.5 or len(self.history) == 0:
                        self._last_hist_time = now
                        self.history.append({
                            "t": datetime.now().strftime("%H:%M:%S"),
                            "count": crowd_info.get("count", 0),
                            "density_pct": crowd_info.get("density_pct", 0),
                            "fps": round(self._fps, 1),
                        })

                    msgs = [
                        m for m in (
                            zone_info.get("alert_message") if zone_info.get("alert") else "",
                            behavior_info.get("alert_message") if behavior_info.get("alert") else "",
                            crowd_info.get("alert_message") if crowd_info.get("alert") else "",
                        ) if m
                    ]

                    with self._frame_lock:
                        self.latest_frame = frame_bytes
                        self.latest_stats = {
                            "stream_id": self.stream_id,
                            "source": str(self.source),
                            "sector": self.sector,
                            "priority": self.priority,
                            "map_pos": self.map_pos,
                            "is_live": is_live,
                            "reconnect_count": reader.reconnect_count,
                            "people_count": crowd_info.get("count", 0),
                            "density": crowd_info.get("density", "low"),
                            "density_pct": crowd_info.get("density_pct", 0),
                            "avg_speed": crowd_info.get("avg_speed", 0.0),
                            "alert": any_alert,
                            "alert_message": "; ".join(msgs),
                            "fps": round(self._fps, 1),
                            "latency_ms": latency_ms,
                            "total_frames": self.total_frames,
                            "total_alerts": self.total_alerts,
                            "max_people": self.max_people,
                            "behavior": {
                                "counts": behavior_info.get("counts", {}),
                                "dominant_ru": behavior_info.get("dominant_ru", "—"),
                                "anomalies": behavior_info.get("anomalies", []),
                                "interaction_count": behavior_info.get("interaction_count", 0),
                                "counter_flow_count": behavior_info.get("counter_flow_count", 0),
                                "abandoned_count": sum(1 for b in (behavior_info.get("abandoned_items") or []) if b.get("abandoned")),
                            },
                            "zones": self.zone_analyzer.get_config(),
                            "conditions": {
                                "night": bool(conditions.get("night", False)),
                                "ir_night": bool(conditions.get("ir_night", False)),
                                "fog": bool(conditions.get("fog", False)),
                                "rain": bool(conditions.get("rain", False)),
                            },
                            "settings": self._build_settings_dict(),
                            "status": "running",
                            "history": list(self.history),
                        }

                except Exception as e:
                    print(f"[Stream {self.stream_id}] Ошибка обработки кадра {self.frame_count}: {e}")
                    continue

        finally:
            reader.stop()
            if writer:
                writer.release()
            self.event_logger.finalize()
            self._finished.set()
            with self._frame_lock:
                self.latest_stats["status"] = "stopped" if not self.is_running else "finished"

    def get_latest_frame(self) -> bytes:
        with self._frame_lock:
            if self.latest_frame is not None:
                return self.latest_frame
        return _get_placeholder()

    def get_latest_stats(self) -> dict:
        with self._frame_lock:
            return dict(self.latest_stats)


# =============================================================================
# CLI & Flask App
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Система анализа поведения объектов в видеопотоке")
    parser.add_argument("--sources", nargs="*", default=[])
    parser.add_argument("--model", default=YOLO_MODEL)
    parser.add_argument("--pose-model", default=YOLO_POSE_MODEL)
    parser.add_argument("--no-pose", action="store_true")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--conf", type=float, default=CONFIDENCE_THRESHOLD)
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--no-save-video", action="store_true")
    parser.add_argument("--no-enhance", action="store_true")
    parser.add_argument("--stream-ids", nargs="*", default=None)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--dev", action="store_true", help="Использовать Flask dev-сервер вместо Waitress")
    parser.add_argument("--no-restore", action="store_true", help="Не восстанавливать сохранённые камеры из БД")
    return parser.parse_args()


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

_processors: dict[str, WebVideoStreamProcessor] = {}
_registry_lock = threading.Lock()
_detector_lock = threading.Lock()
_detector: PersonDetector | None = None
_batch_worker: BatchInferenceWorker | None = None
_incident_db: IncidentDB | None = None
_server_start_ts: float = time.time()
_server_mode: str = "waitress"
_output_dir: str = OUTPUT_DIR
_clips_dir: str = os.path.join(OUTPUT_DIR, "clips")
_runtime_cfg: dict = {
    "device": "cpu",
    "model": YOLO_MODEL,
    "save_video": False,
    "enable_enhancement": True,
    "enable_pose": True,
    "next_idx": 0,
}


_DEFAULT_SECTORS = [
    ("Площадь / Центр", [24, 34]),
    ("Станция метро", [56, 26]),
    ("Вокзал / Транспорт", [78, 55]),
    ("Жилой сектор", [34, 72]),
]


def _persist_stream_state(proc: WebVideoStreamProcessor) -> None:
    if _incident_db is None:
        return
    try:
        _incident_db.upsert_stream(
            stream_id=proc.stream_id,
            source=str(proc.source),
            sector=proc.sector,
            priority=proc.priority,
            map_pos=proc.map_pos,
            settings=proc._build_settings_dict(),
            zones=proc.zone_analyzer.get_config(),
            loop_file=proc.loop_file,
        )
    except Exception as e:
        print(f"[DB] Не удалось сохранить состояние потока '{proc.stream_id}': {e}")


def _start_stream(
    source: str,
    stream_id: str | None = None,
    loop_file: bool = True,
    enable_enhancement: bool | None = None,
    sector: str | None = None,
    priority: str | None = None,
    map_pos: list[float] | None = None,
    zones: dict | None = None,
    settings: dict | None = None,
    persist: bool = True,
) -> WebVideoStreamProcessor:
    with _registry_lock:
        idx_slot = len(_processors)
        if not stream_id:
            while True:
                candidate = f"cam_{_runtime_cfg['next_idx']:02d}"
                _runtime_cfg["next_idx"] += 1
                if candidate not in _processors:
                    stream_id = candidate
                    break
        elif stream_id in _processors:
            _processors[stream_id].stop()
            _processors[stream_id].join(timeout=2.0)

        sec_def, pos_def = _DEFAULT_SECTORS[idx_slot % len(_DEFAULT_SECTORS)]
        enh = _runtime_cfg["enable_enhancement"] if enable_enhancement is None else bool(enable_enhancement)
        proc = WebVideoStreamProcessor(
            stream_id=stream_id,
            source=source,
            enhancer=ImageEnhancer(device=_runtime_cfg["device"]),
            detector=_detector,
            tracker=IoUTracker(),
            crowd_analyzer=CrowdAnalyzer(critical_threshold=CROWD_CRITICAL),
            event_logger=EventLogger(stream_id, _output_dir, db=_incident_db),
            output_dir=_output_dir,
            save_video=_runtime_cfg["save_video"],
            enable_enhancement=enh,
            enable_pose=_runtime_cfg["enable_pose"],
            loop_file=loop_file,
            clips_dir=_clips_dir,
            sector=sector or sec_def,
            priority=priority or "high",
            map_pos=map_pos or pos_def,
            batch_worker=_batch_worker,
        )
        if zones:
            proc.zone_analyzer.set_zones(
                polygon=zones.get("forbidden_polygon"),
                line=zones.get("counting_line"),
                ignore_polygon=zones.get("ignore_polygon"),
                homography_points=zones.get("homography_points"),
                real_width_m=zones.get("real_width_m"),
                real_height_m=zones.get("real_height_m"),
            )
        if settings:
            proc.update_settings(settings)
        _processors[stream_id] = proc
        proc.start()
    if persist:
        _persist_stream_state(proc)
    return proc


def _build_stats_payload() -> dict:
    streams = []
    total_alerts = 0
    with _registry_lock:
        procs = list(_processors.values())
    for proc in procs:
        st = proc.get_latest_stats()
        streams.append(st)
        total_alerts += st.get("total_alerts", 0)
    return {
        "streams": streams,
        "total_alerts": total_alerts,
        "device": _runtime_cfg["device"],
        "model": _runtime_cfg["model"],
        "cuda_available": torch.cuda.is_available(),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
    }


@app.route("/")
def index():
    return render_template("index.html")


def _generate_mjpeg(stream_id: str):
    while True:
        with _registry_lock:
            proc = _processors.get(stream_id)
        if proc is None:
            break
        frame_bytes = proc.get_latest_frame()
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        time.sleep(0.030)


@app.route("/video_feed/<stream_id>")
def video_feed(stream_id: str):
    return Response(_generate_mjpeg(stream_id), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/stats")
def api_stats():
    return jsonify(_build_stats_payload())


@app.route("/health")
@app.route("/api/health")
def api_health():
    with _registry_lock:
        procs = list(_processors.values())
    status_counts = {"running": 0, "reconnecting": 0, "paused": 0, "error": 0, "other": 0}
    total_reconnects = 0
    for p in procs:
        st = p.get_latest_stats()
        s = st.get("status", "other")
        status_counts[s if s in status_counts else "other"] += 1
        total_reconnects += int(st.get("reconnect_count", 0))

    gpu_mem = None
    if torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info()
            gpu_mem = {
                "used_mb": round((total_b - free_b) / (1024 * 1024), 1),
                "total_mb": round(total_b / (1024 * 1024), 1),
            }
        except Exception:
            gpu_mem = None

    disk_free_mb = None
    try:
        disk_free_mb = round(shutil.disk_usage(_output_dir).free / (1024 * 1024), 1)
    except Exception:
        pass

    with _webhook_lock:
        wh = dict(_webhook_stats)

    return jsonify({
        "status": "ok" if status_counts["error"] == 0 else "degraded",
        "uptime_s": round(time.time() - _server_start_ts, 1),
        "server": _server_mode,
        "device": _runtime_cfg["device"],
        "cuda_available": torch.cuda.is_available(),
        "gpu_mem": gpu_mem,
        "batch_worker": _batch_worker.get_stats() if _batch_worker is not None else None,
        "streams": {"total": len(procs), **status_counts, "total_reconnects": total_reconnects},
        "disk_free_mb": disk_free_mb,
        "webhook": wh,
        "sqlite_wal": _incident_db is not None,
    })


@app.route("/api/stream_events")
def api_stream_events():
    """Server-Sent Events (SSE) для мгновенной передачи телеметрии без лишнего поллинга."""
    def gen():
        while True:
            payload = json.dumps(_build_stats_payload(), ensure_ascii=False)
            yield f"data: {payload}\n\n"
            time.sleep(0.6)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.route("/api/alerts")
def api_alerts():
    if _incident_db is not None:
        rows = _incident_db.query(limit=50)
        alerts = [
            {
                "id": r["id"],
                "stream_id": r["stream_id"],
                "timestamp": r["timestamp"],
                "frame": r["frame"],
                "people_count": r["people_count"],
                "severity": r["severity"],
                "alert_type": r["alert_type"],
                "alert_message": r["message"],
                "clip_file": r["clip_file"],
                "thumb_file": r["thumb_file"],
                "feedback": r["feedback"],
            }
            for r in rows
        ]
        return jsonify({"alerts": alerts})
    return jsonify({"alerts": []})


@app.route("/api/incidents/report")
def api_shift_report():
    if _incident_db is None:
        return Response("БД пуста", mimetype="text/html")
    return Response(_incident_db.generate_shift_report_html(), mimetype="text/html")


@app.route("/api/streams/<stream_id>/meta", methods=["POST"])
def api_stream_meta(stream_id: str):
    data = request.get_json(silent=True) or {}
    with _registry_lock:
        proc = _processors.get(stream_id)
    if proc is None:
        return jsonify({"error": "Поток не найден"}), 404
    if "sector" in data:
        proc.sector = str(data["sector"]).strip() or proc.sector
    if "priority" in data and data["priority"] in ("critical", "high", "normal"):
        proc.priority = data["priority"]
    if "map_pos" in data and isinstance(data["map_pos"], list) and len(data["map_pos"]) == 2:
        proc.map_pos = [float(data["map_pos"][0]), float(data["map_pos"][1])]
    _persist_stream_state(proc)
    return jsonify({"ok": True, "sector": proc.sector, "priority": proc.priority, "map_pos": proc.map_pos})


@app.route("/api/incidents")
def api_incidents():
    if _incident_db is None:
        return jsonify({"incidents": []})
    stream_id = request.args.get("stream_id") or None
    severity = request.args.get("severity") or None
    return jsonify({"incidents": _incident_db.query(stream_id=stream_id, severity=severity, limit=100)})


@app.route("/api/incidents/export")
def api_export_incidents():
    if _incident_db is None:
        return Response("", mimetype="text/csv")
    csv_text = _incident_db.export_csv()
    return Response(
        csv_text,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=incidents_report.csv"},
    )


@app.route("/api/incidents/<int:inc_id>/feedback", methods=["POST"])
def api_incident_feedback(inc_id: int):
    if _incident_db is None:
        return jsonify({"error": "БД не инициализирована"}), 500
    data = request.get_json(silent=True) or {}
    fb = str(data.get("feedback", "")).strip()
    res = _incident_db.set_feedback(
        inc_id, fb, clips_dir=_clips_dir, feedback_dir=os.path.join(_output_dir, "dataset_feedback")
    )
    if res is None:
        return jsonify({"error": "Инцидент не найден или неверный статус"}), 404
    return jsonify({"ok": True, **res})


@app.route("/api/webhook", methods=["POST"])
def api_set_webhook():
    data = request.get_json(silent=True) or {}
    _runtime_cfg["webhook_url"] = str(data.get("url", "")).strip()
    return jsonify({"ok": True, "webhook_url": _runtime_cfg["webhook_url"]})


@app.route("/api/clips/<path:filename>")
def api_serve_clip(filename: str):
    return send_from_directory(os.path.abspath(_clips_dir), filename)


@app.route("/api/stream/<stream_id>/snapshot")
def api_snapshot(stream_id: str):
    with _registry_lock:
        proc = _processors.get(stream_id)
    frame_bytes = proc.get_latest_frame() if proc is not None else _get_placeholder()
    return Response(frame_bytes, mimetype="image/jpeg")


@app.route("/api/streams/add", methods=["POST"])
def api_add_stream():
    data = request.get_json(silent=True) or {}
    source = str(data.get("source", "")).strip()
    if not source:
        return jsonify({"error": "Не указан источник видео"}), 400
    proc = _start_stream(
        source=source,
        stream_id=(str(data["stream_id"]).strip() if data.get("stream_id") else None),
        loop_file=bool(data.get("loop", True)),
        enable_enhancement=data.get("enable_enhancement"),
        sector=data.get("sector"),
        priority=data.get("priority"),
        map_pos=data.get("map_pos"),
    )
    return jsonify({"ok": True, "stream_id": proc.stream_id, "source": str(proc.source)})


@app.route("/api/streams/upload", methods=["POST"])
def api_upload_stream():
    if "file" not in request.files:
        return jsonify({"error": "Файл не передан"}), 400
    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "Пустое имя файла"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify({"error": f"Неподдерживаемый формат {ext}"}), 400

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    save_path = os.path.join(UPLOAD_DIR, f"{int(time.time())}_{secure_filename(f.filename)}")
    f.save(save_path)
    proc = _start_stream(source=save_path, stream_id=(request.form.get("stream_id") or None), loop_file=True)
    return jsonify({"ok": True, "stream_id": proc.stream_id, "source": save_path})


@app.route("/api/streams/<stream_id>/settings", methods=["POST"])
def api_stream_settings(stream_id: str):
    data = request.get_json(silent=True) or {}
    with _registry_lock:
        proc = _processors.get(stream_id)
    if proc is None:
        return jsonify({"error": "Поток не найден"}), 404
    res = proc.update_settings(data)
    _persist_stream_state(proc)
    return jsonify({"ok": True, "settings": res})


@app.route("/api/streams/<stream_id>/zones", methods=["POST"])
def api_stream_zones(stream_id: str):
    data = request.get_json(silent=True) or {}
    with _registry_lock:
        proc = _processors.get(stream_id)
    if proc is None:
        return jsonify({"error": "Поток не найден"}), 404
    proc.zone_analyzer.set_zones(
        polygon=data.get("forbidden_polygon"),
        line=data.get("counting_line"),
        ignore_polygon=data.get("ignore_polygon"),
        homography_points=data.get("homography_points"),
        real_width_m=data.get("real_width_m"),
        real_height_m=data.get("real_height_m"),
        reset_counts=bool(data.get("reset_counts", False)),
    )
    _persist_stream_state(proc)
    return jsonify({"ok": True, "zones": proc.zone_analyzer.get_config()})


@app.route("/api/global/settings", methods=["POST"])
def api_global_settings():
    data = request.get_json(silent=True) or {}
    with _registry_lock:
        procs = list(_processors.values())
    if "enable_enhancement" in data:
        _runtime_cfg["enable_enhancement"] = bool(data["enable_enhancement"])
    if "enable_pose" in data:
        _runtime_cfg["enable_pose"] = bool(data["enable_pose"])
    for proc in procs:
        proc.update_settings(data)
    if _detector and "conf" in data:
        try:
            _detector.conf = float(np.clip(float(data["conf"]), 0.05, 0.95))
        except (ValueError, TypeError):
            pass
    return jsonify({"ok": True})


@app.route("/api/streams/<stream_id>", methods=["DELETE"])
@app.route("/api/streams/<stream_id>/stop", methods=["POST"])
def api_remove_stream(stream_id: str):
    with _registry_lock:
        proc = _processors.pop(stream_id, None)
    if proc is None:
        return jsonify({"error": "Поток не найден"}), 404
    proc.stop()
    if _incident_db is not None:
        _incident_db.delete_stream_config(stream_id)
    return jsonify({"ok": True, "stream_id": stream_id})


@app.route("/api/cameras/probe")
def api_probe_cameras():
    available = []
    for idx in range(3):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened() and os.name == "nt":
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            available.append({"index": idx, "label": f"Веб-камера #{idx} ({w}x{h})"})
            cap.release()
    return jsonify({"cameras": available})


def _maintenance_loop(stop_event: threading.Event):
    while not stop_event.wait(timeout=600.0):
        if _incident_db is not None:
            try:
                _incident_db.prune_old_records(clips_dir=_clips_dir)
            except Exception as e:
                print(f"[Maintenance] Ошибка ротации БД/клипов: {e}")


def main():
    global _detector, _batch_worker, _incident_db, _output_dir, _clips_dir, _server_mode, _server_start_ts

    _server_start_ts = time.time()
    args = parse_args()
    _output_dir = args.output_dir
    _clips_dir = os.path.join(_output_dir, "clips")
    os.makedirs(_output_dir, exist_ok=True)
    os.makedirs(_clips_dir, exist_ok=True)
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    _incident_db = IncidentDB(_output_dir)
    _incident_db.prune_old_records(clips_dir=_clips_dir)
    device = _resolve_device(args.device)
    save_video = bool(args.save_video) and not args.no_save_video
    enable_enhancement = not args.no_enhance
    enable_pose = not args.no_pose

    _runtime_cfg["device"] = device
    _runtime_cfg["model"] = args.model
    _runtime_cfg["save_video"] = save_video
    _runtime_cfg["enable_enhancement"] = enable_enhancement
    _runtime_cfg["enable_pose"] = enable_pose

    print("=" * 64)
    print("  СИСТЕМА АНАЛИЗА ПОВЕДЕНИЯ ОБЪЕКТОВ В РЕАЛЬНОМ ВРЕМЕНИ")
    print("=" * 64)
    print(f"[Web] Устройство            : {device.upper()}")
    print(f"[Web] Модель детекции       : {args.model} (pose={enable_pose})")
    print(f"[Web] База инцидентов (WAL) : {_incident_db.db_path}")
    print(f"[Web] Сервер                : http://{args.host}:{args.port}\n")

    try:
        _detector = PersonDetector(
            args.model, device, args.conf, args.iou,
            enable_pose=enable_pose, pose_model_path=args.pose_model,
        )
    except Exception as e:
        print(f"[Web] КРИТИЧЕСКАЯ ОШИБКА: не удалось загрузить модель: {e}")
        sys.exit(1)

    _batch_worker = BatchInferenceWorker(_detector)
    _batch_worker.set_stream_count_provider(lambda: max(1, len(_processors)))

    maint_stop = threading.Event()
    threading.Thread(target=_maintenance_loop, args=(maint_stop,), name="DBMaintenance", daemon=True).start()

    if args.sources:
        s_ids = args.stream_ids if (args.stream_ids and len(args.stream_ids) == len(args.sources)) else [f"cam_{i:02d}" for i in range(len(args.sources))]
        _runtime_cfg["next_idx"] = len(args.sources)
        for src, sid in zip(args.sources, s_ids):
            _start_stream(src, stream_id=sid, loop_file=True, enable_enhancement=enable_enhancement)
    elif not args.no_restore:
        saved_streams = _incident_db.load_streams()
        for sc in saved_streams:
            src_val = sc["source"]
            if isinstance(src_val, str) and not src_val.isdigit() and not src_val.lower().startswith(("rtsp://", "http://", "https://")) and not os.path.exists(src_val):
                print(f"[Restore] Пропуск '{sc['stream_id']}': файл не найден ({src_val})")
                continue
            print(f"[Restore] Восстановление потока '{sc['stream_id']}' ({src_val})")
            _start_stream(
                source=src_val,
                stream_id=sc["stream_id"],
                loop_file=sc["loop_file"],
                sector=sc["sector"],
                priority=sc["priority"],
                map_pos=sc["map_pos"],
                zones=sc["zones"],
                settings=sc["settings"],
                persist=False,
            )

    def signal_handler(sig, frame):
        maint_stop.set()
        with _registry_lock:
            for p in _processors.values():
                p.stop()

    signal.signal(signal.SIGINT, signal_handler)

    use_waitress = not args.dev
    if use_waitress:
        try:
            from waitress import serve
            _server_mode = "waitress"
            print("[Web] WSGI-сервер           : Waitress (production, 16 threads)")
            serve(app, host=args.host, port=args.port, threads=24, channel_timeout=60)
        except ImportError:
            use_waitress = False

    if not use_waitress:
        _server_mode = "flask-dev"
        app.run(host=args.host, port=args.port, debug=False, threaded=True, use_reloader=False)

    maint_stop.set()
    with _registry_lock:
        procs = list(_processors.values())
    for p in procs:
        p.stop()
    for p in procs:
        p.join(timeout=3.0)
    if _batch_worker is not None:
        _batch_worker.stop()
    if _incident_db is not None:
        _incident_db.close()


if __name__ == "__main__":
    main()
