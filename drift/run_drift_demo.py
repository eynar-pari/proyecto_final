"""Ejecuta ambos escenarios contra el modelo @production del Registry y deja evidencia
(tabla + grafica) en evidencia/, ademas de registrar el resultado en MLflow.

Uso:  python -m drift.run_drift_demo
"""
from __future__ import annotations

import mlflow
import mlflow.pyfunc
import pandas as pd
from sklearn.metrics import f1_score

from drift.detectors import data_drift_report, has_data_drift, retrain_alarm
from drift.simulate import concept_drift_series, plot_series
from src.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, inject_data_drift, load_splits, sample_batch
from src.train import MODEL_NAME, PROD_ALIAS, TRACKING_URI

DROP, PATIENCE = 0.10, 3


def show(title: str, report) -> str:
    rows = [
        {"variable": r.feature, "prueba": r.test, "estadistico": round(r.statistic, 4),
         "umbral": round(r.threshold, 5), "p_value": f"{r.p_value:.2e}", "drift": "SI" if r.drifted else "no"}
        for r in report
    ]
    state = "ROJO (alerta)" if has_data_drift(report) else "VERDE"
    text = f"--- {title}: {state} ---\n{pd.DataFrame(rows).to_string(index=False)}\n"
    print(text)
    return text


class _PyfuncAdapter:
    """Da a un modelo pyfunc el .predict que espera drift.simulate."""

    def __init__(self, m):
        self.m = m

    def predict(self, X):
        return self.m.predict(X)


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("drift-monitoring")
    model = _PyfuncAdapter(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@{PROD_ALIAS}"))
    train, test = load_splits()
    baseline = f1_score(test[TARGET], model.predict(test[FEATURES]))

    with mlflow.start_run(run_name="drift-demo"):
        # ---- data drift
        ok = sample_batch(test, 500, seed=123)
        bad = inject_data_drift(sample_batch(test, 500, seed=123))
        text = show("Data drift - lote del mismo origen", data_drift_report(train[FEATURES], ok[FEATURES], NUMERIC, CATEGORICAL))
        text += show("Data drift - lote con deriva inyectada", data_drift_report(train[FEATURES], bad[FEATURES], NUMERIC, CATEGORICAL))
        mlflow.log_text(text, "data_drift_report.txt")

        # ---- concept drift
        series = concept_drift_series(model, test, n_batches=20, onset=8)
        alarm = retrain_alarm(series.f1, baseline, DROP, PATIENCE)
        print(series.round(3).to_string(index=False))
        print(f"\nbaseline F1={baseline:.3f}; alarma de reentrenamiento en lote: {alarm}")
        plot_series(series, baseline, DROP, alarm, "evidencia/concept_drift.png")
        mlflow.log_artifact("evidencia/concept_drift.png")
        mlflow.log_metrics({"baseline_f1": baseline, "alarm_batch": -1 if alarm is None else alarm})
        open("evidencia/drift_report.txt", "w", encoding="utf-8").write(
            text + f"\nConcept drift: baseline F1={baseline:.3f}, alarma en lote {alarm}\n" + series.round(3).to_string(index=False)
        )


if __name__ == "__main__":
    main()
