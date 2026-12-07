"""Entrenamiento: >=5 runs comparables en MLflow + registro versionado + alias.

Uso:  python -m src.train        (requiere MLflow server en MLFLOW_TRACKING_URI)
"""
from __future__ import annotations

import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.data import FEATURES, SEED, TARGET, load_splits
from src.model import build_pipeline

TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT = "churn-classification"
MODEL_NAME = "churn-classifier"
PROD_ALIAS = "production"

CONFIGS = [
    ("logreg", LogisticRegression, {"C": 0.1, "max_iter": 500}),
    ("logreg", LogisticRegression, {"C": 1.0, "max_iter": 500}),
    ("random_forest", RandomForestClassifier, {"n_estimators": 50, "max_depth": 4}),
    ("random_forest", RandomForestClassifier, {"n_estimators": 200, "max_depth": 8}),
    ("gradient_boosting", GradientBoostingClassifier, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2}),
    ("gradient_boosting", GradientBoostingClassifier, {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 3}),
]


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    train, test = load_splits()
    X_tr, y_tr, X_te, y_te = train[FEATURES], train[TARGET], test[FEATURES], test[TARGET]

    results = []
    for name, cls, params in CONFIGS:
        kwargs = dict(params) if cls is LogisticRegression else dict(params, random_state=SEED)
        pipe = build_pipeline(cls(**kwargs)).fit(X_tr, y_tr)
        pred, proba = pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1]
        metrics = {
            "f1": f1_score(y_te, pred),
            "accuracy": accuracy_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, proba),
        }
        with mlflow.start_run(run_name=f"{name}-{len(results) + 1}") as run:
            mlflow.set_tags({"model_family": name, "split": "80/20 stratified"})
            mlflow.log_params({"model": name, "seed": SEED, "n_train": len(train), **params})
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                pipe,
                artifact_path="model",
                signature=infer_signature(X_tr, pipe.predict(X_tr)),
                input_example=X_tr.head(3),
            )
            # resumen del baseline de referencia para drift, trazable al run
            mlflow.log_text(train[FEATURES].describe(include="all").to_csv(), "reference/feature_summary.csv")
        results.append((metrics["f1"], run.info.run_id, name, params))
        print(f"{name:18s} {params} f1={metrics['f1']:.4f} auc={metrics['roc_auc']:.4f}")

    # Registro: mejores 3 modelos -> 3 versiones; alias 'production' al mejor.
    # El mejor se registra primero (v1) para evidenciar que el servicio consume
    # el alias y NO la ultima version.
    results.sort(reverse=True)
    client = MlflowClient()
    versions = [mlflow.register_model(f"runs:/{rid}/model", MODEL_NAME) for _, rid, _, _ in results[:3]]
    client.set_registered_model_alias(MODEL_NAME, PROD_ALIAS, versions[0].version)
    client.set_registered_model_alias(MODEL_NAME, "challenger", versions[1].version)
    print(f"\n{MODEL_NAME}@{PROD_ALIAS} -> v{versions[0].version} (run {results[0][1]}, f1={results[0][0]:.4f})")


if __name__ == "__main__":
    main()
