"""
GQNN — Quantum Machine Learning made simple
===========================================

GQNN (Generalized Quantum Neural Networks) builds quantum and hybrid quantum-classical
machine-learning models on top of Qiskit, with a scikit-learn-style API.

Quick start (3 steps)::

    from GQNN import QuantumModel

    model = QuantumModel()                    # 1. create (task + algorithm chosen for you)
    model.fit(X_train, y_train)               # 2. train
    print(model.evaluate(X_test, y_test))     # 3. evaluate, then model.predict(...) / model.save(...)

Straight from a CSV file::

    from GQNN import train_from_csv
    model, metrics = train_from_csv("data.csv", target="label")

Building blocks, for full control:

    GQNN.models          QSVC_CPU, QSVR_CPU, VariationalQuantumClassifier_CPU,
                         QuantumClassifier_SamplerQNN_CPU, QuantumClassifier_EstimatorQNN_CPU,
                         QuantumRegressor_VQR_CPU, QuantumRegressor_EstimatorQNN_CPU,
                         QuantumNeuralNetwork_Basic_CPU (+ layers), DataSplitter
    GQNN.data            dataset.Data_Read (read/clean/encode/scale), pca.PCA, rfe.FeatureSelector
    GQNN.validation      evaluate_model, Validation

Submodules are imported lazily, so ``import GQNN`` is fast and only loads Qiskit/PyTorch
when a model is actually used.

Documentation: https://www.gokulraj.tech/GQNN/docs
"""

import importlib

__author__ = "GokulRaj S"
__version__ = "1.7.0"
__license__ = "GPL-3.0"
__maintainer__ = "GokulRaj S"
__email__ = "gokulsenthil0906@gmail.com"
__status__ = "Beta"
__description__ = "Quantum machine learning models (QNN, VQC, QSVM) with a simple scikit-learn-style API"
__keywords__ = "Quantum Neural Networks, Quantum Computing, Machine Learning, Neural Networks"
__url__ = "https://www.gokulraj.tech/GQNN"
__github_url__ = "https://github.com/gokulraj0906/GQNN"
__documentation_url__ = "https://www.gokulraj.tech/GQNN/docs"
__bug_report_url__ = "https://www.gokulraj.tech/GQNN/report"
__funding_url__ = "https://www.gokulraj.tech/GQNN/support"
__tutorial_url__ = "https://www.gokulraj.tech/GQNN/tutorials"

# name -> (module, attribute or None for the module itself)
_LAZY = {
    "QuantumModel": ("GQNN.quantum_model", "QuantumModel"),
    "train_from_csv": ("GQNN.quantum_model", "train_from_csv"),
    "evaluate_model": ("GQNN.validation.validation", "evaluate_model"),
    "models": ("GQNN.models", None),
    "data": ("GQNN.data", None),
    "dataset": ("GQNN.data.dataset", None),
    "pca": ("GQNN.data.pca", None),
    "rfe": ("GQNN.data.rfe", None),
    "validation": ("GQNN.validation.validation", None),
    "classification_model": ("GQNN.models.classification_model", None),
    "regression_model": ("GQNN.models.regression_model", None),
    "data_split": ("GQNN.models.data_split", None),
    "qsvm": ("GQNN.models.qsvm", None),
    "qnn": ("GQNN.models.qnn", None),
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        module_name, attr = _LAZY[name]
        module = importlib.import_module(module_name)
        value = module if attr is None else getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'GQNN' has no attribute '{name}'")


def __dir__():
    return sorted(list(globals()) + __all__)
