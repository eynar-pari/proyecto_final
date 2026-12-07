import numpy as np
import pytest

from drift.detectors import data_drift_report, has_data_drift, retrain_alarm
from drift.simulate import concept_drift_series
from src.data import CATEGORICAL, FEATURES, NUMERIC, sample_batch


@pytest.fixture(scope="module")
def baseline(splits, model):
    from sklearn.metrics import f1_score
    from src.data import TARGET
    _, test = splits
    return f1_score(test[TARGET], model.predict(test[FEATURES]))


def test_stable_series_never_triggers_alarm(model, baseline, splits):
    _, test = splits
    stable = concept_drift_series(model, test, n_batches=20, onset=999)
    assert retrain_alarm(stable.f1, baseline) is None


def test_concept_drift_degrades_f1_and_triggers_alarm(model, baseline, splits):
    _, test = splits
    series = concept_drift_series(model, test, n_batches=20, onset=8)
    assert series.f1[:8].mean() > series.f1[-3:].mean() + 0.15   # degradacion clara
    alarm = retrain_alarm(series.f1, baseline)
    assert alarm is not None and alarm >= 8                       # nunca antes del drift


def test_inputs_look_identical_under_concept_drift(splits):
    """Rasgo definitorio: data drift en VERDE aunque el concepto ya cambio."""
    train, test = splits
    drifted_labels = sample_batch(test, 500, seed=321, concept=1.0)
    assert not has_data_drift(data_drift_report(train[FEATURES], drifted_labels[FEATURES], NUMERIC, CATEGORICAL))


def test_alarm_requires_sustained_drop():
    assert retrain_alarm([0.7, 0.5, 0.7, 0.5, 0.7, 0.5], baseline=0.7) is None   # picos aislados
    assert retrain_alarm([0.7, 0.5, 0.5, 0.5], baseline=0.7) == 3


def test_measure_batch_f1_noise(model, baseline, splits, capsys):
    _, test = splits
    """Calibra el umbral: desviacion del F1 por lote cuando NO hay drift."""
    stable = concept_drift_series(model, test, n_batches=40, onset=999)
    std = float(np.std(stable.f1))
    print(f"\nF1 estable: media={stable.f1.mean():.3f} std={std:.4f} min={stable.f1.min():.3f}")
    assert std < 0.05
