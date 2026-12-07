FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app.py .

EXPOSE 8000
# El modelo se descarga del MLflow Registry al arrancar (MLFLOW_TRACKING_URI, MODEL_NAME, MODEL_ALIAS)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
