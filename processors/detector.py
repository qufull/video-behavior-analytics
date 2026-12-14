# =============================================================================
# processors/detector.py — Детектор людей, багажа и скелетной позы (YOLOv8)
# Поддерживает: низкопороговый ByteTrack пул, багаж (оставленные предметы),
# скелетные точки YOLOv8-pose и экспорт ONNX / TensorRT
# =============================================================================

import os
import queue
import threading
import time
from concurrent.futures import Future
import numpy as np
from ultralytics import YOLO
from config import (
    PERSON_CLASS_ID,
    VEHICLE_CLASS_IDS,
    BAG_CLASS_IDS,
    YOLO_IMGSZ,
    YOLO_POSE_MODEL,
    CONF_LOW_THRESHOLD,
    BATCH_MAX_SIZE,
    BATCH_WAIT_MS,
)


def _iou_box(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


class PersonDetector:
    """
    Обёртка над YOLOv8 для детекции людей (с низкопороговым пулом для ByteTrack),
    багажа (рюкзаки/сумки/чемоданы) и скелетных точек позы (YOLOv8-pose).
    """

    def __init__(
        self,
        model_path: str,
        device: str,
        conf: float,
        iou: float,
        imgsz: int = YOLO_IMGSZ,
        enable_pose: bool = True,
        pose_model_path: str = YOLO_POSE_MODEL,
    ):
        print(f"[Detector] Загрузка модели {model_path} на устройство '{device}'...")
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.enable_pose = enable_pose
        self.pose_model = None

        if enable_pose and os.path.exists(pose_model_path) or enable_pose:
            try:
                self.pose_model = YOLO(pose_model_path)
            except Exception as e:
                print(f"[Detector] Не удалось загрузить pose-модель: {e}")
                self.pose_model = None

        # Прогрев моделей на устройстве
        try:
            dummy = np.zeros((384, 640, 3), dtype=np.uint8)
            self.model(
                dummy,
                device=self.device,
                imgsz=self.imgsz,
                classes=[PERSON_CLASS_ID] + VEHICLE_CLASS_IDS + BAG_CLASS_IDS,
                verbose=False,
            )
            if self.pose_model is not None:
                self.pose_model(dummy, device=self.device, imgsz=640, verbose=False)
        except Exception:
            pass
        print(f"[Detector] Модель загружена успешно ({device}, pose={self.pose_model is not None}).")

    def _parse_single_result(self, r, conf_thr: float) -> dict:
        people: list[dict] = []
        people_low: list[dict] = []
        objects: list[dict] = []
        vehicles: list[dict] = []

        if r is None or r.boxes is None:
            return {"people": people, "people_low": people_low, "objects": objects, "vehicles": vehicles}

        for box in r.boxes:
            try:
                bbox = box.xyxy[0].cpu().numpy()
                if not np.all(np.isfinite(bbox)):
                    continue
                conf = float(box.conf[0].cpu())
                if not np.isfinite(conf):
                    continue
                cls_id = int(box.cls[0].cpu())
                item = {
                    "bbox": [float(v) for v in bbox.tolist()],
                    "conf": conf,
                    "cls": cls_id,
                    "id": None,
                    "keypoints": None,
                }
                if cls_id == PERSON_CLASS_ID:
                    if conf >= conf_thr:
                        people.append(item)
                    else:
                        people_low.append(item)
                elif cls_id in BAG_CLASS_IDS and conf >= max(0.25, conf_thr):
                    objects.append(item)
                elif cls_id in VEHICLE_CLASS_IDS and conf >= max(0.30, conf_thr):
                    vehicles.append(item)
            except Exception:
                continue

        return {"people": people, "people_low": people_low, "objects": objects, "vehicles": vehicles}

    def _attach_poses_from_result(self, pose_res_item, people: list[dict]) -> None:
        if pose_res_item is None or pose_res_item.boxes is None or pose_res_item.keypoints is None:
            return
        p_boxes = pose_res_item.boxes.xyxy.cpu().numpy()
        kpts_all = pose_res_item.keypoints.data.cpu().numpy()  # (N, 17, 3)
        for pb, kpts in zip(p_boxes, kpts_all):
            if not np.all(np.isfinite(pb)):
                continue
            pb_list = pb.tolist()
            best_iou = 0.35
            best_det = None
            for det in people:
                iou_v = _iou_box(det["bbox"], pb_list)
                if iou_v > best_iou:
                    best_iou = iou_v
                    best_det = det
            if best_det is not None:
                best_det["keypoints"] = kpts.tolist()

    def detect_batch(
        self,
        frames: list[np.ndarray],
        detect_pose_flags: list[bool] | None = None,
        confs: list[float] | None = None,
    ) -> list[dict]:
        """Пакетный инференс нескольких кадров за один вызов GPU."""
        if not frames:
            return []
        n = len(frames)
        if detect_pose_flags is None:
            detect_pose_flags = [True] * n
        if confs is None:
            confs = [self.conf] * n

        min_conf = min(CONF_LOW_THRESHOLD, min(confs))
        target_classes = [PERSON_CLASS_ID] + VEHICLE_CLASS_IDS + BAG_CLASS_IDS

        try:
            results = self.model(
                frames,
                device=self.device,
                conf=min_conf,
                iou=self.iou,
                imgsz=self.imgsz,
                classes=target_classes,
                verbose=False,
            )
        except Exception as e:
            print(f"[Detector] Ошибка пакетного инференса: {e}")
            return [{"people": [], "people_low": [], "objects": [], "vehicles": []} for _ in range(n)]

        bundles = [
            self._parse_single_result(results[i] if i < len(results) else None, confs[i])
            for i in range(n)
        ]

        if self.enable_pose and self.pose_model is not None:
            pose_indices = [i for i in range(n) if detect_pose_flags[i] and bundles[i]["people"]]
            if pose_indices:
                try:
                    pose_frames = [frames[i] for i in pose_indices]
                    pose_conf = max(0.20, min(confs[i] for i in pose_indices) * 0.8)
                    pose_res = self.pose_model(
                        pose_frames,
                        device=self.device,
                        conf=pose_conf,
                        imgsz=640,
                        verbose=False,
                    )
                    for idx_p, orig_i in enumerate(pose_indices):
                        if idx_p < len(pose_res):
                            self._attach_poses_from_result(pose_res[idx_p], bundles[orig_i]["people"])
                except Exception:
                    pass

        return bundles

    def detect_all(self, frame: np.ndarray, detect_pose: bool = True, conf: float | None = None) -> dict:
        """
        Возвращает:
            {
                "people": list[dict],
                "people_low": list[dict],
                "objects": list[dict],   # сумки / чемоданы
                "vehicles": list[dict],  # автомобили / мотоциклы / грузовики
            }
        """
        use_conf = self.conf if conf is None else float(conf)
        return self.detect_batch([frame], [detect_pose], [use_conf])[0]

    def _attach_poses(self, frame: np.ndarray, people: list[dict]) -> None:
        try:
            pose_res = self.pose_model(
                frame,
                device=self.device,
                conf=max(0.20, self.conf * 0.8),
                imgsz=640,
                verbose=False,
            )
            for pr in pose_res:
                self._attach_poses_from_result(pr, people)
        except Exception:
            pass

    def detect(self, frame: np.ndarray) -> list[dict]:
        """Совместимый метод: возвращает только список людей с conf >= self.conf."""
        return self.detect_all(frame, detect_pose=False)["people"]

    def export_optimized(self, fmt: str = "onnx") -> str | None:
        """
        Экспорт модели в ускоренный формат ('onnx' или 'engine' для TensorRT).
        Возвращает путь к экспортированному файлу или None при ошибке.
        """
        try:
            out_path = self.model.export(format=fmt, imgsz=self.imgsz, device=self.device)
            return str(out_path)
        except Exception as e:
            print(f"[Detector] Ошибка экспорта в {fmt}: {e}")
            return None


class BatchInferenceWorker:
    """
    Центральный асинхронный батч-инференс для нескольких потоков камер на одном GPU.
    Собирает кадры от всех активных камер и прогоняет их одним batch-вызовом.
    """

    def __init__(
        self,
        detector: PersonDetector,
        max_batch: int = BATCH_MAX_SIZE,
        max_wait_ms: float = BATCH_WAIT_MS,
    ):
        self.detector = detector
        self.max_batch = max(1, int(max_batch))
        self.max_wait_s = max(0.0, float(max_wait_ms) / 1000.0)
        self._queue: queue.Queue = queue.Queue(maxsize=max(16, self.max_batch * 4))
        self._running = True
        self._stats_lock = threading.Lock()
        self._active_streams_fn = None
        self.total_batches = 0
        self.total_frames = 0
        self.last_batch_ms = 0.0
        self.avg_batch_size = 1.0

        self._thread = threading.Thread(target=self._loop, name="BatchInferenceWorker", daemon=True)
        self._thread.start()

    def set_stream_count_provider(self, fn) -> None:
        self._active_streams_fn = fn

    def submit(self, frame: np.ndarray, detect_pose: bool = True, conf: float | None = None) -> dict:
        if not self._running:
            return self.detector.detect_all(frame, detect_pose=detect_pose, conf=conf)
        fut: Future = Future()
        use_conf = self.detector.conf if conf is None else float(conf)
        self._queue.put((frame, detect_pose, use_conf, fut))
        return fut.result(timeout=30.0)

    def _loop(self) -> None:
        while self._running:
            try:
                first = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if first is None:
                break

            batch = [first]
            stream_cnt = 1
            if self._active_streams_fn is not None:
                try:
                    stream_cnt = max(1, int(self._active_streams_fn()))
                except Exception:
                    stream_cnt = 1

            # Если активна >1 камера, коротко собираем пачку кадров для GPU-батчинга
            if stream_cnt > 1 and self.max_wait_s > 0 and len(batch) < min(self.max_batch, stream_cnt):
                deadline = time.perf_counter() + self.max_wait_s
                target_n = min(self.max_batch, stream_cnt)
                while len(batch) < target_n:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        break
                    try:
                        nxt = self._queue.get(timeout=rem)
                        if nxt is None:
                            self._running = False
                            break
                        batch.append(nxt)
                    except queue.Empty:
                        break

            # Забираем всё, что уже успело накопиться до max_batch
            while len(batch) < self.max_batch:
                try:
                    nxt = self._queue.get_nowait()
                    if nxt is None:
                        self._running = False
                        break
                    batch.append(nxt)
                except queue.Empty:
                    break

            frames = [b[0] for b in batch]
            pose_flags = [b[1] for b in batch]
            confs = [b[2] for b in batch]
            futures = [b[3] for b in batch]

            t0 = time.perf_counter()
            try:
                results = self.detector.detect_batch(frames, pose_flags, confs)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                for fut, res in zip(futures, results):
                    if not fut.done():
                        fut.set_result(res)
                with self._stats_lock:
                    self.total_batches += 1
                    self.total_frames += len(batch)
                    self.last_batch_ms = round(dt_ms, 1)
                    self.avg_batch_size = round(self.total_frames / max(1, self.total_batches), 2)
            except Exception as e:
                for fut in futures:
                    if not fut.done():
                        fut.set_exception(e)

    def get_stats(self) -> dict:
        with self._stats_lock:
            return {
                "total_batches": self.total_batches,
                "total_frames": self.total_frames,
                "last_batch_ms": self.last_batch_ms,
                "avg_batch_size": self.avg_batch_size,
                "queue_size": self._queue.qsize(),
            }

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)
