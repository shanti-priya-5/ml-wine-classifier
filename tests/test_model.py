import pytest
from sklearn.datasets import load_wine

import predict as predict_mod
import train as train_mod


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("artifacts")
    metrics = train_mod.train(out)
    import joblib
    return metrics, joblib.load(out / "model.joblib")


def test_accuracy_is_reasonable(trained):
    metrics, _ = trained
    assert metrics["test_accuracy"] >= 0.90
    assert metrics["n_train"] + metrics["n_test"] == 178


def test_predict_known_sample(trained):
    _, bundle = trained
    data = load_wine()
    label, conf = predict_mod.predict(bundle, data.data[0])
    assert label in data.target_names
    assert 0.0 <= conf <= 1.0


def test_wrong_number_of_values(trained):
    _, bundle = trained
    with pytest.raises(ValueError):
        predict_mod.predict(bundle, [1, 2, 3])
