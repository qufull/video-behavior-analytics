# Автоматизированный анализ поведения объектов в видеопотоке в сложных условиях видеонаблюдения

Веб-система и многопоточный конвейер реального времени для адаптивного улучшения видеопотока, пакетной детекции людей, багажа, транспорта и 17 ключевых точек позы (YOLOv8), устойчивого трекинга ByteTrack + Re-ID, контроля зон интереса с перспективной гомографией, оценки плотности толпы и классификации аномального поведения с помощью рекуррентной сети GRU.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c)
![YOLOv8](https://img.shields.io/badge/YOLO-Ultralytics_YOLOv8-ff4b4b)
![Flask](https://img.shields.io/badge/Web-Flask_+_Waitress-000000)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5c3ee8)
![SQLite](https://img.shields.io/badge/DB-SQLite_WAL-003b57)

---

# Возможности

- Одновременная обработка нескольких видеопотоков (IP-камеры `rtsp://`, USB-камеры, локальные файлы MP4/AVI/MOV/MKV)
- Отказоустойчивый захват видео `LatestFrameReader` (RTSP over TCP, таймауты, экспоненциальное автопереподключение от 2 до 30 с, отсутствие лага буфера)
- Адаптивная предобработка сложных условий съёмки (`ImageEnhancer`):
  - усиление ночных сцен в пространстве LAB (CLAHE + предвычисленная гамма-таблица LUT)
  - автоматическое распознавание монохромного инфракрасного (ИК) ночного режима по насыщенности цвета
  - GPU-ускоренный дефогинг по методу Dark Channel Prior (`PyTorch` + fallback на OpenCV CPU)
  - фильтрация полос дождя и мокрого снега (медианный и билатеральный фильтры)
- Пакетная нейросетевая детекция на GPU (`BatchInferenceWorker` до 8 кадров за окно 10 мс):
  - `yolov8n.pt` (960 px, FP32): люди (уверенный и низкопороговый пулы), багаж (рюкзаки/сумки/чемоданы), транспорт
  - `yolov8n-pose.pt`: 17 анатомических ключевых точек скелета стандарта COCO
- Двухэтапный трекер `ByteTrack + Re-ID` (`IoUTracker` + Венгерский алгоритм `SciPy` с резервным Munkres на NumPy + 16-мерные гистограммы HSV области торса)
- Пространственная аналитика сцен (`ZoneAnalyzer`, `CrowdAnalyzer`):
  - полигональные запретные зоны (контроль проникновения людей и въезда транспорта)
  - маски игнорирования шумовых областей
  - направленные линии подсчёта входов/выходов (`IN / OUT`)
  - 4-точечная калибровка перспективы (гомография) для расчёта плотности в `чел./м²` и скорости в `м/с`
  - сглаженная тепловая карта толпы `COLORMAP_JET`, контроль скученности и массового бегства
- Классификация поведения (`BehaviorSequenceNet` — 2-слойная `GRU`, окно 12 кадров, 8 признаков):
  - состояния `walking`, `standing`, `running`, `fallen`, `fighting`, `erratic`
  - выявление движения против потока, оставленного без присмотра багажа (> 8 с) и признаков возгорания (с отключением в ИК-режиме)
  - подавление ложных срабатываний `AlertDebouncer` (подтверждение при ≥ 5 срабатываниях из 10 кадров)
- Журнал инцидентов в `SQLite WAL`, кольцевой буфер предзаписи тревожных видеоклипов MP4 (ротация до 200 клипов), разметка Active Learning, экспорт CSV, печатная HTML-сводка смены и оповещения по webhook
- Интерактивный веб-интерфейс (Soft UI) с рисованием зон на Canvas, сравнением «До/После» и телеметрией в реальном времени через Server-Sent Events (`/api/stream_events`)

---

# Демонстрация

## Веб-интерфейс при одновременном мониторинге двух потоков

![Web Dashboard](assets/web_dashboard.png)

## Структурная схема конвейера обработки видеопотока

![Pipeline Architecture](assets/architecture.png)

## Замеры задержки и скорости обработки на GPU (NVIDIA GeForce GTX 1650 CUDA)

![GPU Benchmark](assets/benchmark.png)

---

# Используемые технологии

- Python 3.10+
- OpenCV (`opencv-python`)
- Ultralytics YOLOv8 (`yolov8n.pt`, `yolov8n-pose.pt`)
- PyTorch + Torchvision (CUDA)
- SciPy + NumPy
- Flask + Waitress (24 рабочих потока WSGI)
- SQLite (режим журналирования WAL)
- HTML5 / Canvas / JavaScript (Server-Sent Events)

---

# Структура проекта

```text
video-behavior-analytics/
│
├── config.py                         # Централизованные параметры детекции, трекинга, зон и БД
├── web_app.py                        # Веб-сервер Flask/Waitress, LatestFrameReader, REST API и SSE
├── main.py                           # Автономный CLI-запуск обработки без веб-интерфейса
├── requirements.txt                  # Список зависимостей проекта
│
├── processors/
│   ├── enhancement.py                # ImageEnhancer: ночной CLAHE, ИК-режим, GPU Dark Channel Prior, дождь
│   ├── detector.py                   # PersonDetector + BatchInferenceWorker (пакетный GPU-инференс)
│   ├── tracker.py                    # IoUTracker: ByteTrack + Re-ID (HSV) + сглаженная кинематика
│   ├── zone_analyzer.py              # Запретные зоны, маски, линии IN/OUT, 4-точечная гомография
│   ├── crowd_analyzer.py             # Оценка плотности толпы, скученности и тепловая карта
│   ├── behavior_analyzer.py          # BehaviorSequenceNet (GRU), эвристики позы/багажа и AlertDebouncer
│   └── video_stream.py               # Потоковый обработчик для CLI-режима
│
├── utils/
│   ├── logger.py                     # IncidentDB (SQLite WAL), автоочистка и сохранение конфигурации камер
│   └── visualization.py              # Аннотации боксов, скелета, зон, тепловой карты и «До/После»
│
├── templates/
│   └── index.html                    # Веб-интерфейс оператора (Soft UI, Canvas-разметка, архив, отчёты)
│
├── models/
│   └── behavior_net.pt               # Обученные веса рекуррентной сети BehaviorSequenceNet
│
├── scripts/
│   ├── train_behavior_model.py       # Генерация сбалансированных траекторий и обучение GRU-классификатора
│   └── start_prod.ps1                # Production-супервизор с автоперезапуском Waitress + CUDA
│
├── tests/
│   └── run_real_tests.py             # Сквозные тесты модулей, предобработки и живого API
│
├── assets/                           # Иллюстрации для документации
└── README.md
```

---

# Установка

## 1. Клонирование репозитория

```bash
git clone https://github.com/qufull/video-behavior-analytics.git
cd video-behavior-analytics
```

## 2. Создание виртуального окружения

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Установка зависимостей

```bash
pip install -r requirements.txt
```

Для ускорения на видеокарте NVIDIA рекомендуется установить PyTorch с поддержкой CUDA:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Предобученные веса `yolov8n.pt` и `yolov8n-pose.pt` загружаются библиотекой Ultralytics автоматически при первом запуске. Обученная модель поведения `models/behavior_net.pt` уже включена в репозиторий.

---

# Запуск приложения

## Веб-приложение (рекомендуемый режим)

```bash
# Запуск на GPU (автоопределение CUDA/CPU)
python web_app.py --device cuda --port 5000

# Запуск с заранее подключёнными источниками
python web_app.py --sources video.mp4 rtsp://user:pass@192.168.1.100/stream1 --device cuda

# Запуск на CPU
python web_app.py --device cpu --port 5000
```

После запуска интерфейс доступен по адресу: `http://localhost:5000`.

Для круглосуточной работы на Windows предусмотрен скрипт с автоматическим перезапуском:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_prod.ps1
```

## CLI-режим без веб-интерфейса

```bash
python main.py --sources video1.mp4 video2.mp4 --device cuda
```

## Обучение модели поведения и запуск тестов

```bash
# Обучение GRU-модели классификации поведения
python scripts/train_behavior_model.py

# Запуск комплексного тестирования на реальных данных и живом сервере
python tests/run_real_tests.py
```

---

# Как пользоваться

1. Откройте `http://localhost:5000` в браузере.
2. Добавьте источник видеопотока (`0` для веб-камеры, URL вида `rtsp://...`, локальный файл или загрузку MP4).
3. При необходимости прямо поверх видеопотока разметьте:
   - **Зона** — полигон контролируемой/запретной области;
   - **Маска** — область исключения ложных срабатываний;
   - **Линия** — линия подсчёта входов и выходов (`IN / OUT`);
   - **Перспектива** — 4 угловые точки площадки для гомографии (`чел./м²` и `м/с`).
4. Отслеживайте в боковой панели статистику поведений, уровень загруженности, режим сравнения «До/После» и журнал подтверждённых инцидентов с просмотром клипов и экспортом в CSV / отчёт смены.

---

# Основные маршруты REST API

| Метод и URL | Назначение |
|-------------|------------|
| `GET /` | Главная страница веб-интерфейса |
| `GET /video_feed/<stream_id>` | Видеопоток MJPEG с наложенной аналитикой |
| `GET /api/stream_events` | Поток телеметрии в реальном времени (Server-Sent Events) |
| `GET /api/health` | Диагностика сервера, VRAM, статуса потоков, батчера и SQLite WAL |
| `GET /api/stats` | Текущая статистика по всем активным потокам |
| `POST /api/streams/add` | Подключение нового видеоисточника |
| `POST /api/streams/<stream_id>/zones` | Сохранение полигонов зон, масок, линий и матрицы перспективы |
| `GET /api/incidents` | Получение журнала зафиксированных инцидентов |
| `POST /api/incidents/<id>/feedback` | Разметка Active Learning (подтверждение / ложная тревога) |
| `GET /api/incidents/export` | Выгрузка журнала инцидентов в CSV |
| `GET /api/incidents/report` | Печатная HTML-сводка за смену |

---

# Автор

Минович Олег Витальевич
