"""Simulacion de lotes sucesivos de produccion para medir concept drift."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import f1_score

from src.data import FEATURES, TARGET, sample_batch


def concept_drift_series(model, pool, n_batches: int = 20, onset: int = 8, ramp: float = 0.25,
                         batch_size: int = 400, seed: int = 1000) -> pd.DataFrame:
    """Lotes tomados de `pool` (datos reservados): mismas distribuciones de entrada; a partir
    de `onset` se invierte la etiqueta de una fraccion creciente de clientes con contrato
    mensual (concept += ramp por lote).
    Si onset >= n_batches no hay drift (serie estable)."""
    rows = []
    for i in range(n_batches):
        concept = min(1.0, max(0, i - onset + 1) * ramp)
        b = sample_batch(pool, batch_size, seed + i, concept=concept)
        rows.append({"batch": i, "concept": concept, "f1": f1_score(b[TARGET], model.predict(b[FEATURES]))})
    return pd.DataFrame(rows)


def plot_series(df: pd.DataFrame, baseline: float, drop: float, alarm_batch, path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(df.batch, df.f1, "o-", label="F1 por lote")
    ax.axhline(baseline, color="green", ls="--", label=f"baseline ({baseline:.3f})")
    ax.axhline(baseline - drop, color="red", ls=":", label=f"umbral (baseline - {drop})")
    if alarm_batch is not None:
        ax.axvline(alarm_batch, color="red", alpha=0.4, label=f"alarma de reentrenamiento (lote {alarm_batch})")
    ax.set_xlabel("lote de produccion")
    ax.set_ylabel("F1")
    ax.set_title("Concept drift: degradacion de F1 sobre lotes sucesivos")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
