"""Smoke tests for every model: train on a tiny problem, predict, save, load, predict again."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qiskit_machine_learning")

from sklearn.datasets import make_classification, make_regression  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, StandardScaler  # noqa: E402


@pytest.fixture(scope="module")
def clf_data():
    X, y = make_classification(n_samples=40, n_features=2, n_informative=2, n_redundant=0,
                               n_clusters_per_class=1, class_sep=2.0, random_state=1)
    X = MinMaxScaler((0, np.pi)).fit_transform(X)
    return X, np.where(y == 1, "yes", "no")  # string labels on purpose


@pytest.fixture(scope="module")
def reg_data():
    X, y = make_regression(n_samples=30, n_features=2, noise=1.0, random_state=1)
    X = StandardScaler().fit_transform(X)
    y = StandardScaler().fit_transform(y.reshape(-1, 1)).ravel()
    return X, y


def _roundtrip(model, X, tmp_path, cls):
    before = model.predict(X)
    path = tmp_path / f"{cls.__name__}.pkl"
    model.save_model(str(path))
    loaded = cls.load_model(str(path))
    np.testing.assert_array_equal(loaded.predict(X), before)
    return before


def test_qsvc(clf_data, tmp_path):
    from GQNN.models import QSVC_CPU
    X, y = clf_data
    model = QSVC_CPU(num_qubits=2).fit(X, y, verbose=False)
    assert model.score(X, y) > 0.8
    assert set(_roundtrip(model, X, tmp_path, QSVC_CPU)) <= {"yes", "no"}


def test_qsvr(reg_data, tmp_path):
    from GQNN.models import QSVR_CPU
    X, y = reg_data
    model = QSVR_CPU(num_qubits=2).fit(X, y, verbose=False)
    assert model.score(X, y) > 0.0
    _roundtrip(model, X, tmp_path, QSVR_CPU)


def test_vqc_multiclass(tmp_path):
    from GQNN.models import VariationalQuantumClassifier_CPU
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, size=(24, 2))
    y = np.array(["a", "b", "c"] * 8)
    model = VariationalQuantumClassifier_CPU(num_inputs=2, maxiter=5)
    model.fit(X, y, verbose=False)
    assert set(_roundtrip(model, X, tmp_path, VariationalQuantumClassifier_CPU)) <= {"a", "b", "c"}


def test_sampler_qnn(clf_data, tmp_path):
    from GQNN.models import QuantumClassifier_SamplerQNN_CPU
    X, y = clf_data
    model = QuantumClassifier_SamplerQNN_CPU(num_inputs=2, maxiter=10)
    model.fit(X, y, verbose=False)
    assert 0.0 <= model.score(X, y) <= 1.0
    assert set(_roundtrip(model, X, tmp_path, QuantumClassifier_SamplerQNN_CPU)) <= {"yes", "no"}


def test_estimator_qnn_classifier(clf_data, tmp_path):
    pytest.importorskip("torch")
    from GQNN.models import QuantumClassifier_EstimatorQNN_CPU
    X, y = clf_data
    model = QuantumClassifier_EstimatorQNN_CPU(num_qubits=2, batch_size=8, lr=0.05)
    model.fit(X, y, epochs=2, verbose=False)
    labels, proba = model.predict(X, return_probabilities=True)
    assert set(labels) <= {"yes", "no"} and np.all((proba >= 0) & (proba <= 1))
    _roundtrip(model, X, tmp_path, QuantumClassifier_EstimatorQNN_CPU)


@pytest.mark.parametrize("name", ["QuantumRegressor_VQR_CPU", "QuantumRegressor_EstimatorQNN_CPU"])
def test_regressors(name, reg_data, tmp_path):
    import GQNN.models as models
    cls = getattr(models, name)
    X, y = reg_data
    model = cls(num_qubits=2, maxiter=5)
    model.fit(X, y, verbose=False)
    assert np.isfinite(model.score(X, y))
    _roundtrip(model, X, tmp_path, cls)


def test_wrong_feature_count_gives_clear_error(clf_data):
    from GQNN.models import QSVC_CPU
    X, y = clf_data
    with pytest.raises(ValueError, match="features"):
        QSVC_CPU(num_qubits=3).fit(X, y, verbose=False)


def test_layer_qnn(clf_data, tmp_path):
    from GQNN.models.qnn import (EarlyStopping, EncodingLayer, MeasurementLayer,
                                 QuantumNeuralNetwork_Basic_CPU, VariationalLayer)
    X, y = clf_data
    qnn = QuantumNeuralNetwork_Basic_CPU(n_qubits=2, shots=None)
    qnn.add(EncodingLayer(2))
    qnn.add(VariationalLayer(2, n_layers=1))
    qnn.add(VariationalLayer(2, n_layers=1))  # duplicate name is renamed automatically
    qnn.add(MeasurementLayer(2))
    qnn.compile(loss="cross_entropy")
    history = qnn.fit(X, y, epochs=3, verbose=False, callbacks=[EarlyStopping(patience=2)])
    assert len(history["loss"]) >= 1
    assert set(qnn.predict(X)) <= {"yes", "no"}
    path = tmp_path / "qnn_model"  # no .pkl extension: metadata must not overwrite the model
    qnn.save_model(str(path))
    loaded = QuantumNeuralNetwork_Basic_CPU.load_model(str(path))
    np.testing.assert_array_equal(loaded.predict(X), qnn.predict(X))


def test_quantum_model_classification(tmp_path):
    from GQNN import QuantumModel
    X, y = make_classification(n_samples=40, n_features=6, n_informative=3, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["color"] = np.where(y == 1, "red", "blue")  # a text column is encoded automatically
    model = QuantumModel(max_qubits=3, verbose=False).fit(df, y)
    assert model.summary()["n_qubits"] == 3 and model.summary()["algorithm"] == "qsvc"
    metrics = model.evaluate(df, y)
    assert metrics["accuracy"] > 0.7
    path = model.save(str(tmp_path / "qm.pkl"))
    np.testing.assert_array_equal(QuantumModel.load(path).predict(df), model.predict(df))


def test_quantum_model_regression_returns_original_units():
    from GQNN import QuantumModel
    X, y = make_regression(n_samples=30, n_features=2, noise=1.0, random_state=0)
    y = y * 100 + 5000
    model = QuantumModel(verbose=False).fit(X, y)
    assert model.task_ == "regression"
    predictions = model.predict(X)
    assert abs(predictions.mean() - y.mean()) < y.std()
    assert "rmse" in model.evaluate(X, y)


def test_same_seed_gives_same_model():
    """Iterative training must not depend on what ran earlier in the process."""
    from GQNN import QuantumModel
    from GQNN.models import QSVC_CPU
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(24, 2))
    y = (X[:, 0] > X[:, 1]).astype(int)

    def train():
        return QuantumModel(algorithm="vqc", iterations=8, restarts=2, verbose=False).fit(X, y).predict(X)

    first = train()
    QSVC_CPU(num_qubits=2).fit(X, y, verbose=False)  # touches global RNG state in between
    np.testing.assert_array_equal(train(), first)


def test_train_from_csv(tmp_path):
    from GQNN import train_from_csv
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(20, 60, 40), "years": rng.integers(0, 30, 40)})
    df["label"] = np.where(df["age"] + df["years"] > 55, "senior", "junior")
    path = tmp_path / "people.csv"
    df.to_csv(path, index=False)
    df.insert(0, "id", range(len(df)))
    df.to_csv(path, index=False)
    model, metrics = train_from_csv(str(path), target="label", drop_columns=["id"], verbose=False)
    assert "accuracy" in metrics and model.summary()["n_features_in"] == 2
    with pytest.raises(ValueError, match="not found"):
        train_from_csv(str(path), target="label", drop_columns=["nope"], verbose=False)


def test_import_is_lazy():
    import subprocess
    import sys
    code = "import GQNN, sys; print('torch' in sys.modules or 'qiskit' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
