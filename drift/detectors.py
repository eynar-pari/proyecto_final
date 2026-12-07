"""Detectores de data drift y concept drift (sin dependencias de MLflow ni red).

DATA DRIFT (comparar cada variable del lote contra el baseline de entrenamiento)
  * Numericas  -> Kolmogorov-Smirnov de 2 muestras. Es no parametrico (no asume
    normalidad: tenure y total_charges son asimetricas) y sensible a
    cambios de localizacion y de forma. Umbral: p < ALPHA/k (Bonferroni, k = n.o
    de variables) para que, con datos del mismo origen, la probabilidad de una
    falsa alarma en el lote completo siga siendo ~ALPHA (1 %).
  * Categoricas -> PSI (Population Stability Index) con umbral 0.2. PSI compara
    proporciones por categoria, funciona con cualquier cardinalidad y su umbral
    0.1 / 0.2 viene de la practica de scoring crediticio (<0.1 estable,
    0.1-0.2 vigilar, >0.2 cambio significativo). Se reporta ademas chi-cuadrado
    como evidencia complementaria (no decide la alarma).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.01
PSI_THRESHOLD = 0.2
EPS = 1e-4  # evita log(0) en categorias ausentes


def psi(reference: pd.Series, current: pd.Series) -> float:
    cats = sorted(set(reference.unique()) | set(current.unique()))
    p = reference.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    q = current.value_counts(normalize=True).reindex(cats).fillna(0).clip(lower=EPS)
    return float(((q - p) * np.log(q / p)).sum())


@dataclass
class FeatureResult:
    feature: str
    test: str
    statistic: float
    threshold: float
    p_value: float
    drifted: bool


def data_drift_report(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    numeric: Sequence[str],
    categorical: Sequence[str],
    alpha: float = ALPHA,
    psi_threshold: float = PSI_THRESHOLD,
) -> List[FeatureResult]:
    k = len(numeric)
    alpha_adj = alpha / k
    out: List[FeatureResult] = []
    for col in numeric:
        res = stats.ks_2samp(reference[col], batch[col])
        out.append(FeatureResult(col, "KS", float(res.statistic), alpha_adj, float(res.pvalue), bool(res.pvalue < alpha_adj)))
    for col in categorical:
        value = psi(reference[col], batch[col])
        cats = sorted(set(reference[col]) | set(batch[col]))
        table = np.array(
            [reference[col].value_counts().reindex(cats).fillna(0), batch[col].value_counts().reindex(cats).fillna(0)]
        )
        p_chi = float(stats.chi2_contingency(table)[1])
        out.append(FeatureResult(col, "PSI", value, psi_threshold, p_chi, bool(value > psi_threshold)))
    return out


def has_data_drift(report: Sequence[FeatureResult]) -> bool:
    """Estado rojo si al menos una variable supera su umbral."""
    return any(r.drifted for r in report)


# ----------------------------- concept drift -------------------------------

def retrain_alarm(metric_series: Sequence[float], baseline: float, drop: float = 0.10, patience: int = 3):
    """Criterio de reentrenamiento: la metrica cae mas de `drop` (absoluto) respecto
    al baseline durante `patience` lotes CONSECUTIVOS. Devuelve el indice del lote
    que dispara la alarma, o None.

    Por que 0.10 y 3: medido con 40 lotes estables de 400 registros
    (test_measure_batch_f1_noise), el F1 por lote tiene std = 0.035 y su peor
    lote queda ~0.08 bajo el baseline. Una caida de 0.10 son ~2.9 sigma, por
    encima de cualquier lote estable observado; como un solo lote puede caer
    por azar, se exigen 3 consecutivos (probabilidad de falsa alarma ~ 0.002^3).
    """
    streak = 0
    for i, m in enumerate(metric_series):
        streak = streak + 1 if (baseline - m) > drop else 0
        if streak >= patience:
            return i
    return None
