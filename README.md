# ANPR/LPR сервис распознавания ГРНЗ РК

Контейнеризированный FastAPI-сервис для распознавания государственных регистрационных номерных знаков Республики Казахстан на одиночных кадрах с камер КПП.

## Возможности

- `POST /api/v1/recognize` принимает `multipart/form-data` (`file`) или JSON с `image_base64`.
- CPU-only pipeline: YOLOv8 detector, OpenCV preprocessing, OCR ensemble (`fast-plate-ocr` + EasyOCR), postprocessing правил ГРНЗ РК.
- Обучение модели с нуля не выполняется: используются готовые OSS-веса YOLOv8 detector и готовые EasyOCR модели.
- Auth через `AUTH_MODE=api_key|bearer|none`.
- Лимит размера изображения, timeout обработки, request id, structured logging.
- Health/readiness probes и Kubernetes manifests.

## Локальный запуск

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

После запуска откройте UI в браузере: `http://127.0.0.1:8000/`.

Для локального режима с API key:

```powershell
$env:AUTH_MODE="api_key"
$env:API_KEY="test-key"
$env:REQUEST_TIMEOUT_MS="30000"
$env:WARMUP_MODELS_ON_STARTUP="true"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

В UI укажите тот же API key: `test-key`.

OCR backend выбирается переменной `OCR_BACKEND=ensemble|easyocr|fastplate`. По умолчанию используется `ensemble`: EasyOCR лучше на крупных/шаблонных close-up, `fast-plate-ocr` лучше на мелких номерных знаках на фото автомобиля.

Для полноценного runtime нужны локальные модели:

- `app/models/plate_detector.pt`
- `app/models/easyocr/` с распакованными EasyOCR моделями

В Dockerfile модели скачиваются на этапе build и в runtime EasyOCR запускается без download.
Для production/Kubernetes рекомендуется `WARMUP_MODELS_ON_STARTUP=true`, чтобы первый пользовательский запрос не включал загрузку моделей.

Проверка локальных моделей:

```powershell
python scripts/smoke_models.py --files-only
python scripts/smoke_models.py
```

Используемые upstream-веса:

- YOLOv8 detector: `https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt`
- EasyOCR CRAFT: `https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip`
- EasyOCR English: `https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip`
- FastPlateOCR global model: `https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_relu_v1_global.onnx`

## Пример запроса

```powershell
curl.exe -X POST http://localhost:8000/api/v1/recognize `
  -H "x-api-key: change-me" `
  -F "file=@car.jpg"
```

## Тесты

```powershell
python -m pytest tests/ -v
```

Accuracy benchmark требует заполненный `tests/data/annotations.csv` и минимум 100 размеченных KZ-изображений:

```powershell
python tests/benchmark_accuracy.py
```

В `tests/data/images/` добавлены несколько Wikimedia seed-изображений для разработки. Они используются только для smoke-проверки и не заменяют приемочный набор из 100+ вручную размеченных изображений.
