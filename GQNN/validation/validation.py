"""
Model evaluation helpers that work with every GQNN model (and any scikit-learn model).

Example::

    from GQNN.validation import evaluate_model
    report = evaluate_model(model, X_test, y_test)          # task detected automatically
    print(report)
"""

from typing import Dict, Optional

import numpy as np


def _infer_task(model, y) -> str:
    task = getattr(model, "task", None)
    if task in ("classification", "regression"):
        return task
    name = type(model).__name__.lower()
    if any(k in name for k in ("regress", "qsvr", "vqr")):
        return "regression"
    if any(k in name for k in ("classif", "qsvc", "vqc", "neuralnetwork")):
        return "classification"
    y = np.asarray(y)
    if y.dtype.kind in "OUSb" or len(np.unique(y)) <= max(2, int(0.05 * len(y))):
        return "classification"
    return "regression"


def evaluate_model(model, X, y, task: Optional[str] = None) -> Dict[str, float]:
    """
    Compute standard metrics for a trained model.

    Args:
        model: Any object with a ``predict(X)`` method.
        X: Test features.
        y: True targets.
        task: ``'classification'`` or ``'regression'``; detected automatically when omitted.

    Returns:
        dict: classification -> accuracy, precision, recall, f1;
              regression -> r2, mse, rmse, mae.
    """
    from sklearn import metrics

    if hasattr(y, "to_numpy"):
        y = y.to_numpy()
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    task = task or _infer_task(model, y)
    predictions = np.asarray(model.predict(X)).ravel()

    if task == "classification":
        average = "binary" if len(np.unique(y)) == 2 else "weighted"
        kwargs = {"average": average, "zero_division": 0}
        if average == "binary":
            kwargs["pos_label"] = np.unique(y)[1]
        return {
            "accuracy": float(metrics.accuracy_score(y, predictions)),
            "precision": float(metrics.precision_score(y, predictions, **kwargs)),
            "recall": float(metrics.recall_score(y, predictions, **kwargs)),
            "f1": float(metrics.f1_score(y, predictions, **kwargs)),
        }
    if task == "regression":
        mse = float(metrics.mean_squared_error(y, predictions))
        return {
            "r2": float(metrics.r2_score(y, predictions)),
            "mse": mse,
            "rmse": float(np.sqrt(mse)),
            "mae": float(metrics.mean_absolute_error(y, predictions)),
        }
    raise ValueError("task must be 'classification' or 'regression'")


class Validation:
    """
    Small object wrapper around :func:`evaluate_model`.

    Example::

        Validation(model).evaluate(X_test, y_test)

    The extra arguments (``data_loader``, ``criterion``, ``device``) are accepted for
    backwards compatibility and are not used.
    """

    def __init__(self, model, data_loader=None, criterion=None, device=None, task: Optional[str] = None):
        self.model = model
        self.data_loader = data_loader
        self.criterion = criterion
        self.device = device
        self.task = task

    def evaluate(self, X, y) -> Dict[str, float]:
        return evaluate_model(self.model, X, y, task=self.task)

    def report(self, X, y) -> Dict[str, float]:
        """Evaluate and print the metrics."""
        results = self.evaluate(X, y)
        width = max(len(k) for k in results)
        for k, v in results.items():
            print(f"{k:<{width}} : {v:.4f}")
        return results
