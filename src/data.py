"""Dataset publico: Telco Customer Churn (IBM sample data, publicado en Kaggle).

Fuente: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
Copia usada (CSV identico, sin autenticacion):
  https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv
Guardada en data/Telco-Customer-Churn.csv para que el entrenamiento sea reproducible sin red.

7043 clientes de una telco, etiqueta `Churn` (26.5 % abandona). Se usan 8 de las
20 columnas (3 numericas + 5 categoricas). Como la regla real que genera el
abandono es desconocida, los escenarios de deriva se SIMULAN sobre estos datos:
  * data drift   -> inject_data_drift(): se alteran distribuciones de entrada.
  * concept drift -> sample_batch(concept=c): se invierte la etiqueta de una
    fraccion c de los clientes con contrato mensual (cambia la relacion X -> y).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "Telco-Customer-Churn.csv"

NUMERIC = ["tenure", "monthly_charges", "total_charges"]
CATEGORICAL = ["contract", "payment_method", "internet_service", "tech_support", "paperless_billing"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn"

_RENAME = {
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "Contract": "contract",
    "PaymentMethod": "payment_method",
    "InternetService": "internet_service",
    "TechSupport": "tech_support",
    "PaperlessBilling": "paperless_billing",
}


def load_raw() -> pd.DataFrame:
    """Lee el CSV, selecciona las 8 variables y limpia. 11 filas tienen TotalCharges
    en blanco: son clientes con tenure = 0 (aun no facturados), se imputan con 0."""
    raw = pd.read_csv(CSV_PATH)
    df = raw.rename(columns=_RENAME)[list(_RENAME.values())].copy()
    df["total_charges"] = pd.to_numeric(df["total_charges"], errors="coerce").fillna(0.0)
    df["tenure"] = df["tenure"].astype("int64")
    df["monthly_charges"] = df["monthly_charges"].astype("float64")
    df[TARGET] = (raw["Churn"] == "Yes").astype("int64")
    return df


def load_splits():
    """Split train/test documentado: 80/20 estratificado, semilla fija 42."""
    df = load_raw()
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df[TARGET])
    return train.reset_index(drop=True), test.reset_index(drop=True)


def sample_batch(pool: pd.DataFrame, n: int, seed: int, concept: float = 0.0) -> pd.DataFrame:
    """Lote de `n` clientes tomado SIN reemplazo de `pool` (datos reservados, no vistos
    en entrenamiento). Con concept in [0,1], cada cliente de contrato mensual
    (el segmento mas grande y con mas abandono) ve su etiqueta INVERTIDA con
    probabilidad `concept`: las entradas no cambian, la relacion X -> y si."""
    rng = np.random.default_rng(seed)
    out = pool.sample(n=n, replace=False, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    if concept > 0:
        flip = (out["contract"] == "Month-to-month") & (rng.random(len(out)) < concept)
        out.loc[flip, TARGET] = 1 - out.loc[flip, TARGET]
    return out


def inject_data_drift(df: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Deriva de covariables (la etiqueta no se toca): clientes mas nuevos, mas caros,
    con contrato mensual y fibra optica (p. ej. una campana de captacion)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    n = len(out)
    out["tenure"] = np.floor(out["tenure"] * 0.5).astype("int64")
    out["monthly_charges"] = np.clip(out["monthly_charges"] + 25, 18, 150).round(2)
    out["total_charges"] = (out["tenure"] * out["monthly_charges"]).round(2)  # coherente con los cambios
    out["contract"] = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.85, 0.10, 0.05])
    out["internet_service"] = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.15, 0.80, 0.05])
    return out
