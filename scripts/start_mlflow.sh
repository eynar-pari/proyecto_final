#!/usr/bin/env bash
# MLflow Tracking + Registry local. --serve-artifacts (por defecto en 2.x): los pods
# de k8s descargan el modelo por HTTP, sin montar rutas del host.
cd "$(dirname "$0")/.."
if [ -d .venv/Scripts ]; then PY=./.venv/Scripts/python; else PY=./.venv/bin/python; fi   # Windows | Linux/macOS
exec "$PY" -m mlflow server --host 0.0.0.0 --port 5000 \
  --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts
