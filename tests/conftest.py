import pytest
from sklearn.ensemble import RandomForestClassifier

from src.data import FEATURES, SEED, TARGET, load_splits
from src.model import build_pipeline


@pytest.fixture(scope="session")
def splits():
    return load_splits()


@pytest.fixture(scope="session")
def model(splits):
    """Mismo tipo de modelo que el desplegado en produccion (random forest, 200 arboles, prof. 8)."""
    train, _ = splits
    return build_pipeline(RandomForestClassifier(n_estimators=200, max_depth=8, random_state=SEED)).fit(train[FEATURES], train[TARGET])
