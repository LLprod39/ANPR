# TODO: ANPR/LPR сервис распознавания ГРНЗ РК

Источник задач: `implementation_plan.md` и `Tehnicheskoe_zadanie_ANPR_LPR.pdf`.

Важно: обучение собственной ML-модели с нуля не входит в работы. Используются готовые open-source модели:

- детекция ГРНЗ: YOLOv8 license plate detector (`Koushim/yolov8-license-plate-detection`);
- OCR: EasyOCR English/Latin модели (`CRAFT`, `english_g2`).

Датасет из 100+ KZ-изображений нужен для приемочного benchmark и проверки `accuracy >= 90%`, а не для обучения.

## Статусы

- `[ ]` не начато
- `[~]` в работе
- `[x]` выполнено
- `[!]` заблокировано внешним условием

## Этап 0. Базовая подготовка проекта

- [x] T0.1 Создать `TODO.md` с задачами по плану и ТЗ.
- [x] T0.2 Создать структуру проекта: `app/`, `tests/`, `deployment/`, `app/models/`, `tests/data/images/`.
- [x] T0.3 Добавить `requirements.txt`, `.env.example`, базовую документацию запуска.

## Этап 1. Подготовка моделей и данных

- [x] T1.0 Подключить готовые OSS-модели без обучения с нуля: YOLOv8 detector + EasyOCR OCR.
- [x] T1.1 Добавить конфигурацию путей моделей: `MODEL_PATH`, `EASYOCR_MODEL_DIR`.
- [x] T1.2 Подготовить механизм offline-загрузки моделей в Docker build.
- [x] T1.3 Добавить smoke-проверку наличия YOLO/EasyOCR моделей без runtime-download.
- [x] T1.4 Создать `tests/data/annotations.csv` с колонками `image_path`, `expected_plate`, `formatted_plate`, `plate_type`, `conditions`, `bbox_x`, `bbox_y`, `bbox_w`, `bbox_h`.
- [x] T1.4.1 Скачать несколько открытых Wikimedia seed-изображений для dev-smoke и задокументировать источники.
- [!] T1.5 Собрать и вручную разметить минимум 100 дневных изображений ГРНЗ РК.

## Этап 2. Core Pipeline

- [x] T2.1 Реализовать `app/config.py` через environment-based configuration.
- [x] T2.2 Реализовать `app/detector.py`: загрузка YOLOv8, CPU inference, выбор bbox, crop.
- [x] T2.3 Реализовать `app/ocr.py`: EasyOCR с `download_enabled=False` и allowlist `0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ`.
- [x] T2.3.1 Добавить OCR ensemble с `fast-plate-ocr` для мелких/сложных crop-ов.
- [x] T2.4 Реализовать `app/postprocess.py`: нормализация, шаблоны ГРНЗ РК, масочная autocorrection, formatting, confidence penalty.
- [x] T2.5 Собрать единый pipeline распознавания изображения.

## Этап 3. REST API, безопасность и observability

- [x] T3.1 Реализовать `app/schemas.py` для request/response/error контрактов.
- [x] T3.2 Реализовать `POST /api/v1/recognize` с `multipart/form-data` и JSON base64.
- [x] T3.3 Реализовать `/healthz` и `/readyz`.
- [x] T3.4 Реализовать `AUTH_MODE=api_key|bearer|none`.
- [x] T3.5 Реализовать лимит размера изображения, request id, timeout обработки и structured logging.
- [x] T3.6 Добавить Prometheus-метрики: `requests_total`, `recognition_success_total`, `recognition_failure_total`, `processing_latency_ms`.

## Этап 4. Тестирование и benchmark

- [x] T4.1 Добавить unit-тесты правил постобработки ГРНЗ РК.
- [x] T4.2 Добавить unit-тесты auth, лимитов и request id.
- [x] T4.3 Добавить unit-тесты API для multipart, base64 и ошибок.
- [x] T4.4 Реализовать `tests/benchmark_accuracy.py` для `annotations.csv`.
- [x] T4.4.1 Запустить dev-smoke benchmark на seed-изображениях.
- [!] T4.5 Запустить accuracy benchmark на 100+ размеченных изображениях и подтвердить `exact_plate_accuracy >= 90%`.
- [x] T4.6 Запустить `python -m pytest tests/ -v`.
- [x] T4.7 Запустить HTTP API smoke через `POST /api/v1/recognize`.

## Этап 5. Docker и Kubernetes

- [x] T5.1 Создать Dockerfile на `python:3.10-slim` с non-root UID `10001`.
- [x] T5.2 Встроить загрузку моделей на этапе build и запрет runtime-download.
- [x] T5.3 Добавить Kubernetes `deployment.yaml`, `service.yaml`, `configmap.yaml`, `ingress.yaml`, `hpa.yaml`.
- [x] T5.4 Настроить readiness/liveness probes, resource requests/limits и stdout/stderr logging.
- [!] T5.5 Выполнить Docker runtime smoke-test без доступа к интернету.

## Критерии приемки

- [x] REST API возвращает `plate`, `formatted_plate`, `country`, `confidence`, `processing_ms`, `bbox`.
- [x] Для ненайденного номера возвращается `plate: null`, `confidence: 0`, `reason: "plate_not_found"`.
- [x] Ошибки соответствуют контракту: `400 invalid_image`, `401 unauthorized`, `413 image_too_large`, `408 processing_timeout`, `500 internal_error`.
- [!] CPU-only обработка одного изображения в среднем `<= 500 ms` на целевом железе.
- [x] Все unit-тесты проходят.
- [!] Docker-образ собирается и запускается от non-root пользователя.
- [x] Kubernetes deployment готов к горизонтальному масштабированию.
- [!] Accuracy `>= 90%` подтверждена на размеченном KZ-датасете из 100+ изображений.
