FROM python:3.10-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_PATH=/app/models/plate_detector.pt \
    EASYOCR_MODEL_DIR=/app/models/easyocr

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends curl libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
      torch==2.5.1+cpu torchvision==0.20.1+cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY tests ./tests

RUN mkdir -p /app/models/easyocr \
    && curl -L --fail -o /app/models/plate_detector.pt \
      https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt \
    && curl -L --fail -o /tmp/craft_mlt_25k.zip \
      https://github.com/JaidedAI/EasyOCR/releases/download/pre-v1.1.6/craft_mlt_25k.zip \
    && curl -L --fail -o /tmp/english_g2.zip \
      https://github.com/JaidedAI/EasyOCR/releases/download/v1.3/english_g2.zip \
    && python -m zipfile -e /tmp/craft_mlt_25k.zip /app/models/easyocr \
    && python -m zipfile -e /tmp/english_g2.zip /app/models/easyocr \
    && mkdir -p /app/models/fast_plate_ocr \
    && curl -L --fail -o /app/models/fast_plate_ocr/cct_s_relu_v1_global.onnx \
      https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_relu_v1_global.onnx \
    && curl -L --fail -o /app/models/fast_plate_ocr/cct_s_relu_v1_global_plate_config.yaml \
      https://github.com/ankandrew/cnn-ocr-lp/releases/download/arg-plates/cct_s_relu_v1_global_plate_config.yaml \
    && rm -f /tmp/craft_mlt_25k.zip /tmp/english_g2.zip

RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin anpr \
    && chown -R 10001:10001 /app

USER 10001
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
