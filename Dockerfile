FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_TRACKING_URI=sqlite:///mlflow.db \
    MLFLOW_MODEL_URI=models:/pg-rent-g187@champion

WORKDIR /app

RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY mlflow.db .
COPY mlruns ./mlruns
COPY app ./app
COPY src ./src
COPY scripts/start_api.py ./scripts/start_api.py

ENV PYTHONPATH=/app/src

RUN mkdir -p /app/.mlflow && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

CMD ["python", "scripts/start_api.py"]
