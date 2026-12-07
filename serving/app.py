"""Servicio de inferencia. Consume el modelo del Model Registry por ALIAS
(models:/<nombre>@<alias>), nunca por una ruta de archivo."""
from __future__ import annotations

import os
import socket
from typing import List

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from mlflow import MlflowClient
from pydantic import BaseModel

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "churn-classifier")
MODEL_ALIAS = os.getenv("MODEL_ALIAS", "production")
POD_NAME = os.getenv("POD_NAME", socket.gethostname())

app = FastAPI(title="Churn inference service")
state: dict = {}


class Customer(BaseModel):
    tenure: int
    monthly_charges: float
    total_charges: float
    contract: str
    payment_method: str
    internet_service: str
    tech_support: str
    paperless_billing: str


class PredictRequest(BaseModel):
    instances: List[Customer]


@app.on_event("startup")
def load_model() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mv = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS)
    state["model"] = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")  # pipeline sklearn: permite predict_proba
    state["info"] = {"model_name": MODEL_NAME, "alias": MODEL_ALIAS, "model_version": mv.version, "run_id": mv.run_id}


@app.get("/health")
def health() -> dict:
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    return {"status": "ok", "pod": POD_NAME}


@app.get("/info")
def info() -> dict:
    return {"pod": POD_NAME, **state.get("info", {})}


@app.post("/predict")
def predict(req: PredictRequest) -> dict:
    if "model" not in state:
        raise HTTPException(503, "model not loaded")
    df = pd.DataFrame([c.dict() for c in req.instances])
    model = state["model"]
    preds = model.predict(df)
    proba = model.predict_proba(df)[:, 1]
    return {"predictions": [int(p) for p in preds], "churn_probability": [round(float(p), 4) for p in proba],
            "pod": POD_NAME, **state["info"]}
