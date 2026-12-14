#!/usr/bin/env python3
# =============================================================================
# tests/run_real_tests.py — Комплексное тестирование на реальном видео и фото
# =============================================================================

import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np
import requests
import ultralytics

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from processors.enhancement import ImageEnhancer
from processors.detector import PersonDetector, BatchInferenceWorker
from processors.tracker import IoUTracker
from processors.crowd_analyzer import CrowdAnalyzer
from processors.behavior_analyzer import BehaviorAnalyzer
from processors.zone_analyzer import ZoneAnalyzer
from utils.visualization import Visualizer
from utils.logger import EventLogger, IncidentDB
from web_app import _simulate_degradation, _resolve_device

TEST_VIDEO = os.path.join(BASE_DIR, "test_data", "people_test.mp4")
ULTRALYTICS_ASSETS = os.path.join(os.path.dirname(ultralytics.__file__), "assets")
BUS_IMG = os.path.join(ULTRALYTICS_ASSETS, "bus.jpg")
ZIDANE_IMG = os.path.join(ULTRALYTICS_ASSETS, "zidane.jpg")


def header(title: str):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def test_real_video_pipeline():
    header("ТЕСТ 1: Реальный видеопоток (people_test.mp4) — Детекция + Трекинг + FPS")
    assert os.path.exists(TEST_VIDEO), f"Тестовое видео не найдено: {TEST_VIDEO}"

    cap = cv2.VideoCapture(TEST_VIDEO)
    assert cap.isOpened(), "Не удалось открыть people_test.mp4"

    device = _resolve_device("auto")
    detector = PersonDetector(os.path.join(BASE_DIR, "yolov8n.pt"), device, conf=0.3, iou=0.45)
    enhancer = ImageEnhancer()
    tracker = IoUTracker()
    analyzer = CrowdAnalyzer(critical_threshold=10)
    visualizer = Visualizer("test_video")

    frames_to_test = 60
    detected_counts = []
    unique_ids = set()
    latencies = []

    for idx in range(frames_to_test):
        ret, frame = cap.read()
        if not ret:
            break
        t0 = time.perf_counter()
        enhanced, cond = enhancer.enhance(frame)
        dets = detector.detect(enhanced)
        tracked = tracker.update(dets, enhanced)
        crowd_info = analyzer.analyze(tracked, enhanced.shape, build_heatmap=True)
        out = visualizer.draw(enhanced, tracked, crowd_info, cond, fps=25.0)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        latencies.append(dt_ms)
        detected_counts.append(len(tracked))
        for t in tracked:
            if t.get("id") is not None:
                unique_ids.add(t["id"])
        assert out.shape == frame.shape

    cap.release()

    avg_ms = float(np.mean(latencies))
    avg_fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    max_ppl = max(detected_counts)
    avg_ppl = float(np.mean(detected_counts))

    print(f"Обработано кадров     : {len(latencies)}")
    print(f"Средняя задержка      : {avg_ms:.1f} ms/кадр (~{avg_fps:.1f} FPS на {device.upper()})")
    print(f"Людей в кадре (ср/макс): {avg_ppl:.1f} / {max_ppl}")
    print(f"Уникальных ID трекера : {len(unique_ids)}")

    assert max_ppl > 0, "На реальном видео не обнаружено ни одного человека!"
    assert len(unique_ids) >= 1, "Трекер не присвоил ID!"
    print("[PASS] Тест 1 пройден.")


def test_complex_conditions_benchmark():
    header("ТЕСТ 2: Сложные условия (Ночь / Туман / Дождь) — до и после предобработки")
    img_bus = cv2.imread(BUS_IMG)
    img_zidane = cv2.imread(ZIDANE_IMG)
    assert img_bus is not None and img_zidane is not None, "Не найдены эталонные фото ultralytics"

    device = _resolve_device("auto")
    detector = PersonDetector(os.path.join(BASE_DIR, "yolov8n.pt"), device, conf=0.25, iou=0.45)
    enhancer = ImageEnhancer()

    samples = [("bus.jpg", img_bus), ("zidane.jpg", img_zidane)]
    modes = ["night", "fog", "rain"]

    for name, img in samples:
        base_dets = len(detector.detect(img))
        print(f"\nЭталон '{name}' (оригинал: {base_dets} чел.):")
        for mode in modes:
            degraded = _simulate_degradation(img, mode)
            raw_count = len(detector.detect(degraded))

            # Принудительно тестируем целевой алгоритм + автоопределение
            cond = enhancer.detect_conditions(degraded)
            if mode == "night":
                restored = enhancer.enhance_night(degraded)
            elif mode == "fog":
                restored = enhancer.enhance_fog(degraded)
            else:
                restored = enhancer.enhance_rain(degraded)

            enh_count = len(detector.detect(restored))
            print(
                f"  - {mode:5s} | detect_cond={cond[mode]!s:5s} "
                f"| без предобр: {raw_count} чел. -> с улучшением: {enh_count} чел."
            )
            assert enh_count >= raw_count or enh_count > 0, f"Деградация при {mode} на {name}"

    print("\n[PASS] Тест 2 пройден.")


def test_crowd_alerts_and_logger():
    header("ТЕСТ 3: Плотность толпы, скученность, паника и запись JSON-лога")
    analyzer = CrowdAnalyzer(critical_threshold=20)
    shape = (720, 1280, 3)

    # 1. Критическая плотность
    many = [{"bbox": [i * 30, 100, i * 30 + 25, 220], "conf": 0.9, "id": i, "speed": 2.0} for i in range(22)]
    res_crit = analyzer.analyze(many, shape)
    assert res_crit["density"] == "critical" and res_crit["alert"] is True
    assert res_crit["alert_type"] == "density"
    print(f"1. Критическая плотность : OK ({res_crit['alert_message']})")

    # 2. Скученность на малой площади (16 человек в одной точке при пороге критичности 20)
    clustered = [{"bbox": [600 + (i % 4) * 10, 300 + (i // 4) * 10, 620, 340], "conf": 0.85, "id": i, "speed": 1.0} for i in range(16)]
    res_clust = analyzer.analyze(clustered, shape)
    assert res_clust["alert"] is True and res_clust["alert_type"] == "clustering", res_clust
    print(f"2. Опасная скученность   : OK ({res_clust['alert_message']})")

    # 3. Паника / резкое движение
    fast_crowd = [{"bbox": [i * 150, 200, i * 150 + 50, 380], "conf": 0.85, "id": i, "speed": 48.0} for i in range(6)]
    res_panic = analyzer.analyze(fast_crowd, shape)
    assert res_panic["alert"] is True and res_panic["alert_type"] == "panic", res_panic
    print(f"3. Детекция паники/бега  : OK ({res_panic['alert_message']})")

    # 4. Логгер
    with tempfile.TemporaryDirectory() as tmpdir:
        logger = EventLogger("unit_cam", tmpdir)
        logger._last_log_time = 0.0
        logger.log_frame("unit_cam", 10, res_crit, many, {"night": True, "fog": False, "rain": False})
        logger.finalize()
        with open(logger.log_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert len(saved["events"]) == 1 and saved["events"][0]["alert"] is True
        print("4. JSON-лог событий      : OK")

    print("[PASS] Тест 3 пройден.")


def test_behavior_analyzer():
    header("ТЕСТ 5: Классификация поведения, GRU-сеть, гистерезис, гомография, маски и Active Learning")
    ba = BehaviorAnalyzer(confirm_hits=3)
    shape = (540, 960, 3)

    objs = [
        {"id": 1, "bbox": [100, 100, 140, 220], "hits": 12, "norm_speed": 0.55, "vx": 22.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 2, "bbox": [145, 100, 185, 220], "hits": 12, "norm_speed": 0.50, "vx": 20.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 3, "bbox": [300, 100, 340, 220], "hits": 12, "norm_speed": 0.52, "vx": 21.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 4, "bbox": [400, 100, 440, 220], "hits": 12, "norm_speed": 0.52, "vx": 21.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 5, "bbox": [500, 100, 540, 220], "hits": 12, "norm_speed": 0.55, "vx": -24.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 6, "bbox": [600, 200, 640, 320], "hits": 10, "norm_speed": 1.85, "vx": 60.0, "vy": 0.0, "dwell_seconds": 0.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 7, "bbox": [700, 200, 740, 320], "hits": 30, "norm_speed": 0.02, "vx": 0.0, "vy": 0.0, "dwell_seconds": 12.0, "aspect_ratio": 0.33, "direction_changes": 0},
        {"id": 8, "bbox": [200, 380, 310, 440], "hits": 10, "norm_speed": 0.05, "vx": 0.0, "vy": 0.0, "dwell_seconds": 1.0, "aspect_ratio": 1.83, "direction_changes": 0},
    ]
    # Гистерезис: на 1-м кадре тревога НЕ должна срабатывать, а на 3-м — подтверждается!
    r1 = ba.analyze(objs, shape)
    assert r1["alert"] is False, "Гистерезис не должен пропускать 1-кадровый всплеск!"
    ba.analyze(objs, shape)
    res = ba.analyze(objs, shape)
    c = res["counts"]
    print(f"GRU загружена={res['neural_active']} | Распределение: {c} | Сближения={res['interaction_count']} | Против потока={res['counter_flow_count']}")
    assert res["neural_active"] is True
    assert c["walking"] == 5 and c["running"] == 1 and c["loitering"] == 1 and c["fallen"] == 1
    assert res["interaction_count"] >= 1 and res["counter_flow_count"] == 1
    assert res["alert"] is True and res["alert_severity"] == "critical"

    # Проверка скелетной позы (наклон торса > 55° = падение)
    kpts_fall = [[0, 0, 0.0] for _ in range(17)]
    kpts_fall[5] = [200, 400, 0.9]; kpts_fall[6] = [210, 405, 0.9]
    kpts_fall[11] = [290, 405, 0.9]; kpts_fall[12] = [295, 410, 0.9]
    pose_fall_obj = [{"id": 9, "bbox": [190, 390, 310, 430], "hits": 6, "norm_speed": 0.05, "vx": 0, "vy": 0, "dwell_seconds": 1.0, "aspect_ratio": 1.2, "direction_changes": 0, "keypoints": kpts_fall}]
    res_pose = ba.analyze(pose_fall_obj, shape)
    assert res_pose["counts"]["fallen"] == 1

    # Проверка ZoneAnalyzer: маска игнорирования, запретная зона, линия, гомография
    za = ZoneAnalyzer()
    za.set_zones(
        polygon=[[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]],
        ignore_polygon=[[0.8, 0.8], [1.0, 0.8], [1.0, 1.0], [0.8, 1.0]],
        line=[[0.6, 0.0], [0.6, 1.0]],
        homography_points=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        real_width_m=8.0,
        real_height_m=8.0,
    )
    filtered = za.filter_ignored([{"id": 1, "bbox": [100, 100, 140, 200]}, {"id": 99, "bbox": [850, 450, 900, 520]}], shape)
    assert len(filtered) == 1 and filtered[0]["id"] == 1
    z1 = za.analyze([{"id": 1, "bbox": [100, 100, 140, 200]}, {"id": 2, "bbox": [520, 200, 560, 300]}], shape, frame_idx=1)
    assert z1["alert"] is True and z1["calibrated"] is True and z1["people_per_sqm"] is not None
    z2 = za.analyze([{"id": 2, "bbox": [610, 200, 650, 300]}], shape, frame_idx=2)
    assert (z2["in_count"] + z2["out_count"]) == 1

    # Проверка IncidentDB (WAL) + Active Learning + Persistence камер + ротация
    with tempfile.TemporaryDirectory() as tmpdb:
        db = IncidentDB(tmpdb)
        try:
            jm = db._conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            assert jm == "wal", f"Ожидался WAL режим SQLite, получено: {jm}"
            inc_id = db.add_incident("cam_test", "2026-11-29T12:00:00", 10, 15, "high", "critical", "zone", "Нарушение зоны", {}, {})
            fb = db.set_feedback(inc_id, "false_positive")
            assert fb["feedback"] == "false_positive"
            assert "false_positive" in db.export_csv()
            assert "СВОДКА ПРОИСШЕСТВИЙ" in db.generate_shift_report_html()

            db.upsert_stream("persist_cam", "0", sector="Центр", priority="critical", map_pos=[25, 35], zones={"forbidden_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]})
            loaded = db.load_streams()
            assert len(loaded) == 1 and loaded[0]["stream_id"] == "persist_cam"
            db.delete_stream_config("persist_cam")
            assert len(db.load_streams()) == 0
            prune_res = db.prune_old_records(retention_days=30, max_incidents=100)
            assert "deleted_rows" in prune_res
        finally:
            db.close()

    # Проверка ИК-режима и отсечения статичного оранжевого фона в детекторе огня
    enh = ImageEnhancer()
    ir_frame = np.full((180, 320, 3), 40, dtype=np.uint8)  # монохромный тёмный кадр (S=0)
    cond_ir = enh.detect_conditions(ir_frame)
    assert cond_ir["ir_night"] is True and cond_ir["fog"] is False
    assert ba.detect_fire_hazard(ir_frame, conditions=cond_ir) is False

    # Проверка BatchInferenceWorker (параллельный батч-инференс 2 кадров)
    det_batch_model = PersonDetector(os.path.join(BASE_DIR, "yolov8n.pt"), _resolve_device("auto"), conf=0.25, iou=0.45, enable_pose=False)
    bw = BatchInferenceWorker(det_batch_model, max_batch=4, max_wait_ms=10.0)
    bw.set_stream_count_provider(lambda: 2)
    try:
        img_a = cv2.imread(BUS_IMG)
        img_b = cv2.imread(ZIDANE_IMG)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(bw.submit, img_a, False)
            fb_fut = pool.submit(bw.submit, img_b, False)
            ra, rb = fa.result(timeout=15), fb_fut.result(timeout=15)
        assert len(ra["people"]) >= 3 and len(rb["people"]) >= 2
        assert bw.get_stats()["total_frames"] == 2
    finally:
        bw.stop()

    # Проверка детекции транспорта в пешеходной зоне
    zv = za.analyze([], shape, frame_idx=3, vehicles=[{"bbox": [100, 100, 220, 200]}])
    assert zv["alert"] is True and len(zv["vehicle_intruders"]) == 1

    print("[PASS] Тест 5 пройден.")


def test_live_web_api():
    header("ТЕСТ 4: Живой End-to-End тест запущенного веб-сервера (http://127.0.0.1:5000)")
    base = "http://127.0.0.1:5000"

    r = requests.get(f"{base}/api/stats", timeout=5)
    assert r.status_code == 200, f"Сервер не отвечает: {r.status_code}"
    rh = requests.get(f"{base}/api/health", timeout=5)
    assert rh.status_code == 200 and rh.json().get("sqlite_wal") is True, rh.text
    print(f"0. /api/health OK: server={rh.json().get('server')}, disk_free={rh.json().get('disk_free_mb')} MB")

    # Добавляем реальный поток people_test.mp4
    r_add = requests.post(
        f"{base}/api/streams/add",
        json={"source": TEST_VIDEO, "stream_id": "real_test_cam", "loop": True, "enable_enhancement": True},
        timeout=5,
    )
    assert r_add.status_code == 200 and r_add.json().get("ok"), r_add.text
    print("1. Поток 'real_test_cam' добавлен через REST API.")

    # Ждём обработки первых кадров и проверяем статистику
    stats_cam = None
    for _ in range(25):
        time.sleep(0.4)
        st = requests.get(f"{base}/api/stats", timeout=5).json()
        found = [s for s in st.get("streams", []) if s["stream_id"] == "real_test_cam"]
        if found and found[0]["total_frames"] >= 5 and found[0]["people_count"] > 0:
            stats_cam = found[0]
            break

    assert stats_cam is not None, "Поток не выдал детекции людей за отведённое время!"
    print(
        f"2. Live-статистика получена: кадры={stats_cam['total_frames']}, "
        f"людей={stats_cam['people_count']}, плотность={stats_cam['density']}, "
        f"FPS={stats_cam['fps']}, latency={stats_cam['latency_ms']} ms"
    )

    # Проверяем снимок JPEG и симуляцию тумана + снижение порога тревоги до 1 чел.
    r_cfg = requests.post(
        f"{base}/api/streams/real_test_cam/settings",
        json={"simulate": "fog", "crowd_critical": 1},
        timeout=5,
    )
    assert r_cfg.status_code == 200, r_cfg.text

    r_snap = requests.get(f"{base}/api/stream/real_test_cam/snapshot", timeout=5)
    assert r_snap.status_code == 200 and r_snap.content[:2] == b"\xff\xd8"
    print(f"3. JPEG-снимок валиден ({len(r_snap.content)} байт).")

    # Проверяем MJPEG стрим (читаем 1 чанк)
    with requests.get(f"{base}/video_feed/real_test_cam", stream=True, timeout=5) as mjpeg:
        assert mjpeg.status_code == 200
        chunk = next(mjpeg.iter_content(chunk_size=4096))
        assert b"--frame" in chunk and b"image/jpeg" in chunk
    print("4. MJPEG видеопоток отдает кадры корректно.")

    # Проверяем установку зоны ROI и режима До/После
    r_z = requests.post(
        f"{base}/api/streams/real_test_cam/zones",
        json={"forbidden_polygon": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]},
        timeout=5,
    )
    assert r_z.status_code == 200 and r_z.json().get("ok")
    r_cmp = requests.post(
        f"{base}/api/streams/real_test_cam/settings",
        json={"compare_mode": True},
        timeout=5,
    )
    assert r_cmp.status_code == 200

    # Ждём появления алерта в /api/alerts и проверяем SQLite /api/incidents + CSV экспорт
    cam_alerts = []
    for _ in range(15):
        time.sleep(0.5)
        r_alerts = requests.get(f"{base}/api/alerts", timeout=5).json()
        cam_alerts = [a for a in r_alerts.get("alerts", []) if a.get("stream_id") == "real_test_cam"]
        if cam_alerts:
            break
    assert len(cam_alerts) > 0, "Алерт не записался в /api/alerts!"
    r_inc = requests.get(f"{base}/api/incidents", timeout=5).json()
    assert len(r_inc.get("incidents", [])) > 0
    r_csv = requests.get(f"{base}/api/incidents/export", timeout=5)
    assert r_csv.status_code == 200 and "Камера" in r_csv.text
    print(f"5. Алерты, SQLite /api/incidents и CSV-экспорт проверены ({len(cam_alerts)} шт.).")

    # Останавливаем и удаляем тестовый поток
    r_del = requests.delete(f"{base}/api/streams/real_test_cam", timeout=5)
    assert r_del.status_code == 200
    print("6. Тестовый поток корректно остановлен и удалён.")
    print("[PASS] Тест 4 пройден.")


if __name__ == "__main__":
    test_real_video_pipeline()
    test_complex_conditions_benchmark()
    test_crowd_alerts_and_logger()
    test_behavior_analyzer()
    test_live_web_api()
    print("\n" + "*" * 70)
    print("  ВСЕ 4 РЕАЛЬНЫХ ТЕСТА УСПЕШНО ПРОЙДЕНЫ!")
    print("*" * 70)
