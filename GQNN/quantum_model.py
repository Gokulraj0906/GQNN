"""
QuantumModel — the simplest way to build a quantum ML model with GQNN.
======================================================================

Three lines from data to a trained quantum model::

    from GQNN import QuantumModel

    model = QuantumModel()                 # picks task + algorithm for you
    model.fit(X_train, y_train)            # scaling, qubit sizing and labels handled
    model.evaluate(X_test, y_test)         # {'accuracy': ..., 'f1': ...} or {'r2': ..., 'rmse': ...}

What it does for you, automatically:
    * detects classification vs. regression from ``y``,
    * one-hot encodes text columns in a DataFrame,
    * scales features into the range the quantum encoding works best with,
    * compresses features with PCA when there are more features than ``max_qubits``,
    * maps any label values (``"spam"/"ham"``, ``-1/1`` …) and returns predictions in them,
    * scales regression targets and converts predictions back to the original units,
    * saves everything (preprocessing + model) into one file.

Available algorithms (``QuantumModel.algorithms()``):

    classification: qsvc (default), vqc, sampler_qnn, estimator_qnn, qnn
    regression:     qsvr (default), vqr, estimator_qnn
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from GQNN.models._base import load_payload, save_object, to_1d_array

_ALGORITHMS = {
    "classification": {
        "qsvc": "Quantum kernel SVM. One-shot training, most reliable. Best for < ~500 samples.",
        "vqc": "Variational quantum classifier (multi-class). Iterative training.",
        "sampler_qnn": "SamplerQNN classifier (multi-class). Iterative training.",
        "estimator_qnn": "EstimatorQNN + PyTorch, binary only. Mini-batch training.",
        "qnn": "GQNN layer-based QNN (angle encoding + variational layers), binary only.",
    },
    "regression": {
        "qsvr": "Quantum kernel SVR. One-shot training, most reliable. Best for < ~500 samples.",
        "vqr": "Variational quantum regressor. Iterative training.",
        "estimator_qnn": "EstimatorQNN regressor. Iterative training.",
    },
}

_BINARY_ONLY = {"estimator_qnn", "qnn"}


def _final_training_loss(model) -> float:
    """Last training loss of an iterative model (inf if unknown)."""
    values = getattr(model, "objective_func_vals", None)
    if not values:
        history = getattr(model, "training_history", {}) or {}
        values = history.get("loss") or history.get("losses")
    return float(values[-1]) if values else float("inf")


def _infer_task(y: np.ndarray) -> str:
    if y.dtype.kind in "OUSb":
        return "classification"
    values = np.unique(y)
    if np.issubdtype(y.dtype, np.integer) and len(values) <= 20:
        return "classification"
    if np.all(np.mod(values, 1) == 0) and len(values) <= min(20, max(2, len(y) // 5)):
        return "classification"
    return "regression"


class QuantumModel:
    """
    One estimator for every GQNN algorithm, with preprocessing built in.

    Args:
        task: ``'classification'``, ``'regression'`` or ``'auto'`` (detect from y).
        algorithm: Algorithm name (see :meth:`algorithms`) or ``'auto'``.
        max_qubits: Upper bound on qubits; extra features are compressed with PCA.
            Simulation cost doubles with every qubit, so 2–6 is a good range.
        iterations: Training iterations/epochs for iterative algorithms (ignored by QSVC/QSVR).
        seed: Random seed for reproducible results.
        restarts: How many times iterative algorithms are trained from different random starts;
            the run with the lowest *training* loss is kept. Variational circuits can get stuck in
            poor local minima, so this makes results much more reliable. Defaults to 3 for
            iterative algorithms and 1 for QSVC/QSVR (which train deterministically in one step).
        verbose: Print training progress.
        **model_kwargs: Extra arguments passed to the underlying model's constructor.

    Attributes (after ``fit``):
        model_: The underlying GQNN model.
        n_qubits_: Number of qubits used.
        classes_: Class labels (classification).
    """

    def __init__(self, task: str = "auto", algorithm: str = "auto", max_qubits: int = 4,
                 iterations: Optional[int] = None, seed: int = 42, verbose: bool = True,
                 restarts: Optional[int] = None, **model_kwargs):
        if task not in ("auto", "classification", "regression"):
            raise ValueError("task must be 'auto', 'classification' or 'regression'")
        if max_qubits < 1:
            raise ValueError("max_qubits must be at least 1")
        self.task = task
        self.algorithm = algorithm
        self.max_qubits = int(max_qubits)
        self.iterations = iterations
        if restarts is not None and restarts < 1:
            raise ValueError("restarts must be at least 1")
        self.seed = seed
        self.restarts = restarts
        self.verbose = verbose
        self.model_kwargs = model_kwargs
        self.model_ = None

    # ------------------------------------------------------------------ discovery

    @staticmethod
    def algorithms(task: Optional[str] = None) -> Dict[str, Dict[str, str]]:
        """Available algorithms with a one-line description each."""
        if task is None:
            return {t: dict(a) for t, a in _ALGORITHMS.items()}
        return {task: dict(_ALGORITHMS[task])}

    # ------------------------------------------------------------------ preprocessing

    def _to_frame(self, X, fitting: bool) -> pd.DataFrame:
        if isinstance(X, pd.Series):
            X = X.to_frame()
        if not isinstance(X, pd.DataFrame):
            arr = np.asarray(X)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if not fitting and arr.shape[1] == len(self._raw_columns_):
                columns = self._raw_columns_  # same layout as the training DataFrame
            else:
                columns = [f"x{i}" for i in range(arr.shape[1])]
            X = pd.DataFrame(arr, columns=columns)
        if fitting:
            self._raw_columns_ = list(X.columns)
        X = pd.get_dummies(X, dtype=float)
        if fitting:
            self.feature_columns_ = list(X.columns)
        else:
            missing = [c for c in self.feature_columns_ if c not in X.columns]
            if missing and not any(c in X.columns for c in self.feature_columns_):
                raise ValueError(f"X does not have the columns the model was trained on: {self.feature_columns_}")
            X = X.reindex(columns=self.feature_columns_, fill_value=0.0)
        try:
            X = X.astype(float)
        except (TypeError, ValueError) as e:
            raise ValueError("X must contain only numbers or text categories") from e
        if X.isna().any().any():
            raise ValueError("X contains missing values. Fill or drop them first "
                             "(Data_Read.clean_data does this for you).")
        return X

    def _fit_transform_X(self, X) -> np.ndarray:
        from sklearn.preprocessing import MinMaxScaler, StandardScaler

        Xf = self._to_frame(X, fitting=True).to_numpy()
        self.n_features_in_ = Xf.shape[1]
        self._standardizer = StandardScaler().fit(Xf)
        Z = self._standardizer.transform(Xf)
        self._pca = None
        if Z.shape[1] > self.max_qubits:
            from GQNN.data.pca import PCA
            self._pca = PCA(self.max_qubits).fit(Z)
            Z = self._pca.transform(Z)
            if self.verbose:
                kept = self._pca.explained_variance_ratio().sum()
                print(f"Compressed {Xf.shape[1]} features to {self.max_qubits} with PCA "
                      f"({kept:.0%} of the variance kept).")
        self._angle_scaler = MinMaxScaler(feature_range=getattr(self, "_feature_range", (0.0, 1.0))).fit(Z)
        return self._angle_scaler.transform(Z)

    def _transform_X(self, X) -> np.ndarray:
        self._check_fitted()
        Z = self._standardizer.transform(self._to_frame(X, fitting=False).to_numpy())
        if self._pca is not None:
            Z = self._pca.transform(Z)
        return self._angle_scaler.transform(Z)

    # ------------------------------------------------------------------ model factory

    def _choose_algorithm(self, n_samples: int, n_classes: int) -> str:
        algo = (self.algorithm or "auto").lower()
        if algo == "auto":
            algo = "qsvc" if self.task_ == "classification" else "qsvr"
            if n_samples > 1000 and self.task_ == "classification":
                algo = "vqc"
            elif n_samples > 1000:
                algo = "vqr"
        if algo not in _ALGORITHMS[self.task_]:
            raise ValueError(f"Unknown {self.task_} algorithm '{algo}'. "
                             f"Choose from {list(_ALGORITHMS[self.task_])}.")
        if self.task_ == "classification" and algo in _BINARY_ONLY and n_classes != 2:
            raise ValueError(f"'{algo}' supports only 2 classes; y has {n_classes}. "
                             "Use 'qsvc', 'vqc' or 'sampler_qnn'.")
        if algo in ("qsvc", "qsvr") and n_samples > 1000 and self.verbose:
            print(f"Note: {algo} builds an {n_samples}x{n_samples} quantum kernel; this may be slow. "
                  "Consider algorithm='vqc'/'vqr' or a smaller training set.")
        return algo

    def _build(self, algo: str, n_qubits: int, n_classes: int, seed: int):
        from GQNN.models import classification_model as cm
        from GQNN.models import qsvm, regression_model as rm

        kw = dict(self.model_kwargs)
        it = self.iterations
        if self.task_ == "classification":
            if algo == "qsvc":
                return qsvm.QSVC_CPU(num_qubits=n_qubits, seed=seed, **{"feature_map_reps": 1, **kw})
            if algo == "vqc":
                return cm.VariationalQuantumClassifier_CPU(num_inputs=n_qubits, maxiter=it or 100,
                                                           seed=seed, **kw)
            if algo == "sampler_qnn":
                return cm.QuantumClassifier_SamplerQNN_CPU(num_inputs=n_qubits, output_shape=max(n_classes, 2),
                                                           maxiter=it or 100, seed=seed, **kw)
            if algo == "estimator_qnn":
                return cm.QuantumClassifier_EstimatorQNN_CPU(num_qubits=n_qubits, seed=seed, **kw)
            if algo == "qnn":
                from GQNN.models import qnn
                net = qnn.QuantumNeuralNetwork_Basic_CPU(n_qubits=n_qubits, shots=kw.pop("shots", None),
                                                         seed=seed, name=kw.pop("name", "QNN"))
                net.add(qnn.EncodingLayer(n_qubits, encoding_type=kw.pop("encoding_type", "angle")))
                net.add(qnn.VariationalLayer(n_qubits, n_layers=kw.pop("n_layers", 2),
                                             entanglement=kw.pop("entanglement", "linear")))
                net.add(qnn.MeasurementLayer(n_qubits))
                net.compile(loss=kw.pop("loss", "mse"))
                return net
        else:
            if algo == "qsvr":
                return qsvm.QSVR_CPU(num_qubits=n_qubits, seed=seed, **{"feature_map_reps": 1, **kw})
            if algo == "vqr":
                return rm.QuantumRegressor_VQR_CPU(num_qubits=n_qubits, maxiter=it or 100, seed=seed, **kw)
            if algo == "estimator_qnn":
                return rm.QuantumRegressor_EstimatorQNN_CPU(num_qubits=n_qubits, maxiter=it or 100,
                                                            seed=seed, **kw)
        raise ValueError(f"Unknown algorithm '{algo}'")  # pragma: no cover

    # ------------------------------------------------------------------ public API

    def fit(self, X, y) -> "QuantumModel":
        """Preprocess the data and train the quantum model. Returns ``self``."""
        y = to_1d_array(y)
        if len(y) < 4:
            raise ValueError("Need at least 4 training samples")
        if pd.isna(pd.Series(y)).any():
            raise ValueError("y contains missing values")
        self.task_ = _infer_task(y) if self.task == "auto" else self.task
        n_classes = len(np.unique(y)) if self.task_ == "classification" else 0
        self.algorithm_ = self._choose_algorithm(len(y), n_classes)

        # The ZZ feature map works best on inputs in [0, 1]: wider ranges make all encoded
        # states nearly orthogonal and the model loses information (measured on iris, wine,
        # breast-cancer and diabetes). The angle-encoded 'qnn' needs the full [0, pi] range.
        self._feature_range = (0.0, np.pi) if self.algorithm_ == "qnn" else (0.0, 1.0)
        Xq = self._fit_transform_X(X)
        if len(Xq) != len(y):
            raise ValueError(f"X and y must have the same number of samples ({len(Xq)} != {len(y)})")
        self.n_qubits_ = Xq.shape[1]

        if self.task_ == "classification":
            self.classes_ = np.unique(y)
            n_classes = len(self.classes_)
            if n_classes < 2:
                raise ValueError("y must contain at least 2 classes")
            y_fit = np.searchsorted(self.classes_, y)  # 0..k-1 integer codes
        else:
            y = y.astype(float)
            self._y_mean, self._y_std = float(y.mean()), float(y.std()) or 1.0
            y_fit = (y - self._y_mean) / self._y_std

        if self.verbose:
            print(f"GQNN QuantumModel: {self.task_} with '{self.algorithm_}' on {self.n_qubits_} qubits, "
                  f"{len(y)} samples.")
        one_shot = self.algorithm_ in ("qsvc", "qsvr")
        restarts = 1 if one_shot else (self.restarts or 3)
        best, best_loss = None, np.inf
        for attempt in range(restarts):
            seed = self.seed + attempt
            if self.verbose and restarts > 1:
                print(f"Training run {attempt + 1}/{restarts} (seed {seed})")
            model = self._build(self.algorithm_, self.n_qubits_, n_classes, seed)
            if self.algorithm_ == "qnn":
                model.fit(Xq, y_fit, epochs=self.iterations or 15, verbose=self.verbose)
            elif self.algorithm_ == "estimator_qnn" and self.task_ == "classification":
                model.fit(Xq, y_fit, epochs=self.iterations or 20, verbose=self.verbose)
            else:
                model.fit(Xq, y_fit, verbose=self.verbose)
            loss = _final_training_loss(model)
            if best is None or loss < best_loss:
                best, best_loss = model, loss
        if self.verbose and restarts > 1:
            print(f"Kept the run with the lowest training loss ({best_loss:.4f}).")
        self.model_ = best
        return self

    def _check_fitted(self):
        if self.model_ is None:
            raise RuntimeError("This QuantumModel is not trained yet. Call fit(X, y) first.")

    def predict(self, X) -> np.ndarray:
        """Predict labels (classification) or values in the original units (regression)."""
        self._check_fitted()
        raw = np.asarray(self.model_.predict(self._transform_X(X))).ravel()
        if self.task_ == "classification":
            codes = np.clip(np.rint(raw.astype(float)).astype(int), 0, len(self.classes_) - 1)
            return self.classes_[codes]
        return raw * self._y_std + self._y_mean

    def predict_proba(self, X) -> np.ndarray:
        """Class probabilities (only for algorithms that provide them: estimator_qnn, qnn)."""
        self._check_fitted()
        if self.task_ != "classification" or not hasattr(self.model_, "predict_proba"):
            raise AttributeError(f"Algorithm '{self.algorithm_}' does not provide probabilities")
        return self.model_.predict_proba(self._transform_X(X))

    def score(self, X, y) -> float:
        """Accuracy (classification) or R² (regression)."""
        metrics = self.evaluate(X, y)
        return metrics["accuracy"] if self.task_ == "classification" else metrics["r2"]

    def evaluate(self, X, y) -> Dict[str, float]:
        """Standard metrics: accuracy/precision/recall/f1 or r2/mse/rmse/mae."""
        from GQNN.validation.validation import evaluate_model
        return evaluate_model(self, X, to_1d_array(y), task=self.task_)

    def save(self, path: str = "gqnn_model.pkl") -> str:
        """Save preprocessing + model to one file."""
        self._check_fitted()
        save_object(self, path)
        if self.verbose:
            print(f"Model saved to {path}")
        return path

    @classmethod
    def load(cls, path: str) -> "QuantumModel":
        """Load a model saved with :meth:`save`. Only load files you trust."""
        payload = load_payload(path)
        if not (isinstance(payload, dict) and isinstance(payload.get("object"), cls)):
            raise TypeError(f"{path} was not saved by QuantumModel.save()")
        return payload["object"]

    def summary(self) -> Dict:
        """Short description of the trained model."""
        self._check_fitted()
        info = {
            "task": self.task_,
            "algorithm": self.algorithm_,
            "description": _ALGORITHMS[self.task_][self.algorithm_],
            "n_features_in": self.n_features_in_,
            "n_qubits": self.n_qubits_,
            "pca": self._pca is not None,
        }
        if self.task_ == "classification":
            info["classes"] = self.classes_.tolist()
        return info

    def __repr__(self):
        if self.model_ is None:
            return f"QuantumModel(task='{self.task}', algorithm='{self.algorithm}', max_qubits={self.max_qubits})"
        return (f"QuantumModel(task='{self.task_}', algorithm='{self.algorithm_}', "
                f"n_qubits={self.n_qubits_}, trained=True)")


def train_from_csv(path: str, target: str, task: str = "auto", algorithm: str = "auto",
                   test_size: float = 0.2, max_qubits: int = 4, seed: int = 42,
                   verbose: bool = True, drop_columns=None, **kwargs):
    """
    Train a quantum model straight from a CSV file.

    Example::

        from GQNN import train_from_csv
        model, metrics = train_from_csv("Employee_Salary_Dataset.csv", target="Salary", drop_columns=["ID"])

    Args:
        path: CSV file path.
        target: Name of the column to predict.
        task, algorithm, max_qubits, seed, verbose, **kwargs: passed to :class:`QuantumModel`.
        test_size: Fraction of rows held out for evaluation.
        drop_columns: Columns to ignore, such as row IDs (IDs are noise to a model).

    Returns:
        tuple: (trained QuantumModel, metrics dict on the held-out rows)
    """
    from sklearn.model_selection import train_test_split

    from GQNN.data.dataset import Data_Read

    df = Data_Read.Read_csv(path)
    if target not in df.columns:
        raise ValueError(f"Column '{target}' not found. Available columns: {list(df.columns)}")
    missing = [c for c in (drop_columns or []) if c not in df.columns]
    if missing:
        raise ValueError(f"drop_columns {missing} not found. Available columns: {list(df.columns)}")
    X, y = df.drop(columns=[target, *(drop_columns or [])]), df[target].to_numpy()
    model = QuantumModel(task=task, algorithm=algorithm, max_qubits=max_qubits, seed=seed,
                         verbose=verbose, **kwargs)
    stratify = None
    if (task == "classification" or (task == "auto" and _infer_task(y) == "classification")) \
            and pd.Series(y).value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=seed,
                                                        stratify=stratify)
    model.fit(X_train, y_train)
    metrics = model.evaluate(X_test, y_test)
    if verbose:
        print("Test metrics:", {k: round(v, 4) for k, v in metrics.items()})
    return model, metrics
