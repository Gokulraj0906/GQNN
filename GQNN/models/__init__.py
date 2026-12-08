"""
GQNN models. Every model follows: create -> fit(X, y) -> score/predict -> save_model/load_model.

Imports are lazy: ``from GQNN.models import QSVC_CPU`` loads only what QSVC needs.
"""

import importlib

_LAZY = {
    "DataSplitter": "GQNN.models.data_split",
    "QuantumClassifier_EstimatorQNN_CPU": "GQNN.models.classification_model",
    "QuantumClassifier_SamplerQNN_CPU": "GQNN.models.classification_model",
    "VariationalQuantumClassifier_CPU": "GQNN.models.classification_model",
    "QuantumRegressor_EstimatorQNN_CPU": "GQNN.models.regression_model",
    "QuantumRegressor_VQR_CPU": "GQNN.models.regression_model",
    "QSVC_CPU": "GQNN.models.qsvm",
    "QSVR_CPU": "GQNN.models.qsvm",
    "QuantumNeuralNetwork_Basic_CPU": "GQNN.models.qnn",
    "EncodingLayer": "GQNN.models.qnn",
    "VariationalLayer": "GQNN.models.qnn",
    "MeasurementLayer": "GQNN.models.qnn",
    "EarlyStopping": "GQNN.models.qnn",
    "ModelCheckpoint": "GQNN.models.qnn",
}

__all__ = list(_LAZY)


def __getattr__(name):
    if name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'GQNN.models' has no attribute '{name}'")


def __dir__():
    return sorted(list(globals()) + __all__)
