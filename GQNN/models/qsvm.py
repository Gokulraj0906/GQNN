"""
Quantum Support Vector Machine (QSVM) Models
============================================

A quantum feature map (ZZFeatureMap) turns each sample into a quantum state; the
overlap between states is used as the kernel of a classical SVM. QSVMs train in
one step (no iterative optimizer), which makes them the most predictable quantum
models in GQNN and a good first choice. Kernel cost grows with n_samples², so keep
training sets to a few hundred samples.

Classes:
    - QSVC_CPU: Quantum Support Vector Classifier (binary or multi-class)
    - QSVR_CPU: Quantum Support Vector Regressor
"""

import time

import numpy as np

from GQNN.models._base import (
    PersistableModel,
    check_n_features,
    check_same_length,
    draw_circuit,
    load_object,
    load_payload,
    save_object,
    to_1d_array,
    to_2d_array,
    zz_feature_map,
)


def _build_kernel(num_qubits: int, feature_map_reps: int, seed: int):
    try:
        from qiskit_machine_learning.kernels import FidelityStatevectorKernel
        from qiskit_machine_learning.utils import algorithm_globals
    except ImportError as e:
        raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

    if num_qubits <= 0:
        raise ValueError("num_qubits must be positive")
    if feature_map_reps <= 0:
        raise ValueError("feature_map_reps must be positive")

    algorithm_globals.random_seed = seed
    feature_map = zz_feature_map(num_qubits, reps=feature_map_reps, entanglement="linear")
    # Exact statevector fidelities: deterministic predictions (a shot-based kernel gives
    # slightly different answers on every call) and much faster on a simulator.
    kernel = FidelityStatevectorKernel(feature_map=feature_map)
    return feature_map, kernel


class _QSVMBase(PersistableModel):
    _estimator_attr = ""
    _title = ""

    def _estimator(self):
        return getattr(self, self._estimator_attr)

    def _prepare_y(self, y):
        return y

    def fit(self, X, y, verbose: bool = True):
        """
        Train the model (computes the quantum kernel matrix, then fits the SVM).

        Args:
            X: Features, shape (n_samples, num_qubits).
            y: Targets.
            verbose: Print progress information.

        Returns:
            self
        """
        X = to_2d_array(X)
        y = self._prepare_y(to_1d_array(y))
        check_same_length(X, y)
        check_n_features(X, self.num_qubits, "num_qubits")
        if verbose:
            print(f"Training {self._title} on {len(X)} samples with {self.num_qubits} qubits "
                  f"(computing a {len(X)}x{len(X)} quantum kernel)...")
        start = time.time()
        self._estimator().fit(X, y)
        self.training_time = time.time() - start
        self._is_fitted = True
        if verbose:
            print(f"Training completed in {self.training_time:.2f} seconds")
        return self

    def _check_trained(self):
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError("Model must be trained before use. Call fit() first.")

    def predict(self, X) -> np.ndarray:
        self._check_trained()
        X = to_2d_array(X)
        check_n_features(X, self.num_qubits, "num_qubits")
        return self._estimator().predict(X)

    def save_model(self, file_path: str):
        self._check_trained()
        save_object(self, file_path)
        print(f"Model saved to {file_path}")

    def print_model(self, file_name: str):
        path = draw_circuit(self.feature_map, file_name, f"{self._title} feature map (ZZFeatureMap)")
        print(f"Circuit diagram saved as {path}")
        print(f"Qubits: {self.num_qubits} | Feature map reps: {self.feature_map_reps}"
              + (f" | Training time: {self.training_time:.2f}s" if self.training_time else ""))
        return path


class QSVC_CPU(_QSVMBase):
    """
    Quantum Support Vector Classifier.

    Args:
        num_qubits: Number of qubits; must equal the number of input features.
        feature_map_reps: Repetitions of the ZZFeatureMap.
        C: SVM regularisation strength.
        seed: Random seed.
    """

    _estimator_attr = "qsvc"
    _title = "QSVC"

    def __init__(self, num_qubits: int, feature_map_reps: int = 2, C: float = 1.0, seed: int = 42):
        from qiskit_machine_learning.algorithms import QSVC

        self.num_qubits = num_qubits
        self.feature_map_reps = feature_map_reps
        self.C = C
        self.seed = seed
        self.training_time = 0.0
        self._is_fitted = False
        self.feature_map, self.quantum_kernel = _build_kernel(num_qubits, feature_map_reps, seed)
        self.qsvc = QSVC(quantum_kernel=self.quantum_kernel, C=C)

    def score(self, X, y) -> float:
        """Mean accuracy on (X, y)."""
        y = to_1d_array(y)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        return float(np.mean(predictions == y))

    def save_model(self, file_path: str = "qsvc_model.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "qsvc_model.pkl"):
        model = load_object(file_path, cls)
        if model is None:  # legacy (<= 1.6) file
            data = load_payload(file_path)
            model = cls(num_qubits=data["num_qubits"], feature_map_reps=data["feature_map_reps"])
            model.qsvc = data["qsvc"]
            model.training_time = data.get("training_time", 0.0)
            model._is_fitted = True
        print(f"Model loaded from {file_path}")
        return model

    def print_model(self, file_name: str = "qsvc_feature_map.png"):
        return super().print_model(file_name)


class QSVR_CPU(_QSVMBase):
    """
    Quantum Support Vector Regressor.

    Args:
        num_qubits: Number of qubits; must equal the number of input features.
        feature_map_reps: Repetitions of the ZZFeatureMap.
        epsilon: Width of the epsilon-insensitive tube.
        C: SVM regularisation strength.
        seed: Random seed.
    """

    _estimator_attr = "qsvr"
    _title = "QSVR"

    def __init__(self, num_qubits: int, feature_map_reps: int = 2, epsilon: float = 0.1,
                 C: float = 1.0, seed: int = 42):
        from qiskit_machine_learning.algorithms import QSVR

        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        self.num_qubits = num_qubits
        self.feature_map_reps = feature_map_reps
        self.epsilon = epsilon
        self.C = C
        self.seed = seed
        self.training_time = 0.0
        self._is_fitted = False
        self.feature_map, self.quantum_kernel = _build_kernel(num_qubits, feature_map_reps, seed)
        self.qsvr = QSVR(quantum_kernel=self.quantum_kernel, epsilon=epsilon, C=C)

    def _prepare_y(self, y):
        return y.astype(float)

    def predict(self, X) -> np.ndarray:
        return np.asarray(super().predict(X)).ravel()

    def score(self, X, y) -> float:
        """Coefficient of determination R² on (X, y)."""
        from sklearn.metrics import r2_score

        y = to_1d_array(y).astype(float)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        return float(r2_score(y, predictions))

    def save_model(self, file_path: str = "qsvr_model.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "qsvr_model.pkl"):
        model = load_object(file_path, cls)
        if model is None:  # legacy (<= 1.6) file
            data = load_payload(file_path)
            model = cls(num_qubits=data["num_qubits"], feature_map_reps=data["feature_map_reps"],
                        epsilon=data["epsilon"])
            model.qsvr = data["qsvr"]
            model.training_time = data.get("training_time", 0.0)
            model._is_fitted = True
        print(f"Model loaded from {file_path}")
        return model

    def print_model(self, file_name: str = "qsvr_feature_map.png"):
        return super().print_model(file_name)
