import pytest

from drift.detectors import data_drift_report, has_data_drift
from src.data import CATEGORICAL, FEATURES, NUMERIC, inject_data_drift, sample_batch


def _report(train, batch):
    return data_drift_report(train[FEATURES], batch[FEATURES], NUMERIC, CATEGORICAL)


def test_same_origin_is_green(splits):
    train, test = splits
    report = _report(train, sample_batch(test, 500, seed=123))
    assert not has_data_drift(report), [r for r in report if r.drifted]


@pytest.mark.parametrize("seed", range(200, 230))
def test_false_alarm_rate_is_low(splits, seed):
    """30 lotes del mismo origen (datos reservados): ninguno debe disparar alarma."""
    train, test = splits
    assert not has_data_drift(_report(train, sample_batch(test, 500, seed=seed)))


def test_injected_drift_is_red_and_flags_the_right_features(splits):
    train, test = splits
    batch = inject_data_drift(sample_batch(test, 500, seed=123))
    report = _report(train, batch)
    assert has_data_drift(report)
    drifted = {r.feature for r in report if r.drifted}
    assert {"tenure", "monthly_charges", "total_charges", "contract", "internet_service"} <= drifted
    # variables intactas no deben marcarse
    assert not ({"payment_method", "tech_support", "paperless_billing"} & drifted)
