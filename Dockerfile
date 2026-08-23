# --- Stage 1: builder — install Python deps into an isolated location ---
FROM python:3.11-slim AS builder

WORKDIR /build

COPY app/requirements-docker.txt .
RUN pip install --no-cache-dir --user -r requirements-docker.txt


# --- Stage 2: runtime — copy only what's needed to actually serve the model ---
FROM python:3.11-slim

WORKDIR /app

# Bring in the installed packages from the builder stage (no compilers/build
# tools end up in the final image this way — keeps it smaller and safer)
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# App code
COPY app/main.py app/inference.py app/routing.py app/__init__.py ./app/

# Model artifacts — copied explicitly, NOT the whole models/ folder, so
# training checkpoints (.pt files, hundreds of MB each) and the rejected
# quantized model never end up in the image.
COPY models/ticket_classifier.onnx models/label_encoders.pkl ./models/
COPY results/calibration.json ./results/calibration.json

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]