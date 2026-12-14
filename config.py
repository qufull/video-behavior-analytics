# =============================================================================
# config.py — Централизованная конфигурация системы видеонаблюдения
# =============================================================================

# --- Модель детекции и позы ---
YOLO_MODEL = "yolov8n.pt"          # yolov8n.pt (быстрый) / yolov8s.pt (точнее)
YOLO_POSE_MODEL = "yolov8n-pose.pt"  # скелетные точки позы (17 keypoints)
YOLO_IMGSZ = 960                    # разрешение входа YOLO (лучше для мелких людей вдалеке)
CONFIDENCE_THRESHOLD = 0.25         # Минимальная уверенность детекции
CONF_LOW_THRESHOLD = 0.12           # Низкий порог для 2-го этапа ByteTrack при перекрытиях
IOU_THRESHOLD = 0.45                # Порог IoU для NMS
PERSON_CLASS_ID = 0                 # COCO class 0 = person
VEHICLE_CLASS_IDS = [2, 3, 5, 7]    # car, motorcycle, bus, truck (въезд в пеш. зону)
BAG_CLASS_IDS = [24, 26, 28]        # backpack, handbag, suitcase (оставленные предметы)
ABANDONED_SECONDS = 8.0             # секунд без владельца -> оставленный предмет
CLIP_PRE_SECONDS = 3.0              # длина pre-буфера видеоклипа при алерте
CLIP_COOLDOWN_SECONDS = 15.0        # пауза между записями клипов тревоги на поток
SAFE_CITY_SESSION_SECRET = "surveillance-analytics-2026-secret"

# --- Production / Отказоустойчивость ---
BATCH_MAX_SIZE = 8                  # макс. кадров в одном GPU-батче
BATCH_WAIT_MS = 10.0                # окно сбора батча при >1 активных потоках (мс)
RTSP_RECONNECT_MAX_DELAY = 30.0     # макс. пауза (сек) при авто-переподключении RTSP
DB_RETENTION_DAYS = 30              # срок хранения инцидентов и аудита (дней)
DB_MAX_INCIDENTS = 10000            # макс. строк в таблице incidents
MIN_DISK_FREE_MB = 500              # порог свободного места для ротации клипов (МБ)

# --- Вычислительное устройство ---
DEVICE = "cuda"                     # "cuda" для GPU / "cpu" для процессора

# --- Пороги анализа плотности толпы ---
CROWD_LOW = 5                       # < 5 людей — низкая плотность
CROWD_MEDIUM = 15                   # 5–15 — средняя плотность
CROWD_HIGH = 30                     # 15–30 — высокая плотность
CROWD_CRITICAL = 30                 # > 30 — критическая плотность (алерт)

# Порог скученности: если std координат центров < этого значения (доля кадра),
# считаем толпу опасно сконцентрированной даже при меньшем числе людей
CLUSTERING_STD_THRESHOLD = 0.08     # 8% от размера кадра

# --- Настройки улучшения изображения ---
ENABLE_ENHANCEMENT = True
BRIGHTNESS_THRESHOLD = 60           # если средняя яркость < 60 → ночной режим
FOG_CONTRAST_THRESHOLD = 35         # если std пикселей < 35 → туман
RAIN_STREAK_THRESHOLD = 15          # порог разницы медиан для детекции дождя

# CLAHE для ночного режима
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID = (8, 8)

# Dark Channel Prior (дефогинг)
DCP_PATCH_SIZE = 15                 # размер патча для dark channel
DCP_OMEGA = 0.95                    # сила удаления тумана
DCP_T0 = 0.1                        # минимальная transmission

# --- Трекинг ---
IOU_TRACK_THRESHOLD = 0.2           # IoU для связывания треков
MAX_TRACK_AGE = 30                  # кадров без детекции до удаления трека
TRACK_HISTORY_LEN = 30              # длина истории позиций

# --- Анализ поведения объектов ---
BEHAVIOR_WALK_NORM_SPEED = 0.20     # нормированная скорость (высот тела/сек) для ходьбы
BEHAVIOR_RUN_NORM_SPEED = 1.65      # нормированная скорость (высот тела/сек) для бега
BEHAVIOR_LOITER_SECONDS = 10.0      # время на месте (сек) для детекции долгого ожидания
BEHAVIOR_FALL_ASPECT = 1.40         # отношение width/height > порога -> возможное падение
BEHAVIOR_INTERACTION_NORM_DIST = 0.85  # сближение ближе 0.85 высоты объекта

# --- Визуализация ---
# Цвета боксов (BGR)
COLOR_LOW = (0, 255, 0)             # зелёный — низкая/средняя плотность
COLOR_HIGH = (0, 255, 255)          # жёлтый — высокая плотность
COLOR_CRITICAL = (0, 0, 255)        # красный — критическая плотность
HEATMAP_ALPHA = 0.35                # прозрачность тепловой карты
STATS_PANEL_ALPHA = 0.6             # прозрачность панели статистики
ALERT_BLINK_INTERVAL = 15           # кадров между миганием рамки алерта

# --- Вывод результатов ---
OUTPUT_DIR = "output"
SAVE_VIDEO = True
SAVE_JSON_LOG = True
LOG_INTERVAL_SECONDS = 1            # минимальный интервал записи в JSON-лог (сек)

# --- Формат видео ---
VIDEO_CODEC = "mp4v"
VIDEO_FPS = 25.0                    # FPS выходного видео (если нельзя определить из источника)
