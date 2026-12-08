"""
Quantum Machine Learning Regression Models
==========================================

Same recipe as every GQNN model::

    model = QuantumRegressor_VQR_CPU(num_qubits=3)
    model.fit(X_train, y_train)
    model.score(X_test, y_test)      # R²
    model.predict(X_new)
    model.save_model("reg.pkl"); QuantumRegressor_VQR_CPU.load_model("reg.pkl")

Quantum circuits output values in roughly [-1, 1], so scale your target
(e.g. ``StandardScaler`` or ``MinMaxScaler``) — or use :class:`GQNN.QuantumModel`,
which scales X and y and converts predictions back automatically.

Classes:
    - QuantumRegressor_EstimatorQNN_CPU: EstimatorQNN regressor (COBYLA)
    - QuantumRegressor_VQR_CPU:          Variational Quantum Regressor (COBYLA)
"""

import numpy as np
from tqdm.auto import tqdm

from GQNN.models._base import (
    PersistableModel,
    check_n_features,
    check_same_length,
    draw_circuit,
    load_object,
    load_payload,
    make_exact,
    reseed,
    plot_curve,
    qnn_circuit,
    real_amplitudes,
    save_object,
    to_1d_array,
    to_2d_array,
    zz_feature_map,
)
from GQNN.models.classification_model import _set_trained_weights


class _QiskitTrainableRegressor(PersistableModel):
    """Shared fit/predict/score/save/load for regressors built on qiskit-ml."""

    _title = "Quantum regressor"
    _curve_file = "regressor_training_curve.png"

    def _callback_graph(self, weights, obj_func_eval: float):
        self._iteration_count += 1
        self.objective_func_vals.append(float(obj_func_eval))
        bar = getattr(self, "_progress_bar", None)
        if bar is not None:
            bar.set_postfix(objective=f"{obj_func_eval:.5f}")
            bar.update(1)

    def fit(self, X, y, verbose: bool = True, plot: bool = False):
        """
        Train the regressor.

        Args:
            X: Features, shape (n_samples, num_qubits).
            y: Targets, shape (n_samples,) or (n_samples, 1). Scale them to about [-1, 1].
            verbose: Show a progress bar.
            plot: Save the objective curve as a PNG.

        Returns:
            np.ndarray: Trained weights.
        """
        X = to_2d_array(X)
        y = to_1d_array(y).astype(float)
        check_same_length(X, y)
        check_n_features(X, self.num_qubits, "num_qubits")

        self.objective_func_vals = []
        self._iteration_count = 0
        self._progress_bar = None
        if verbose:
            print(f"Training {self._title} on {len(X)} samples, {X.shape[1]} features "
                  f"(COBYLA, max {self.maxiter} iterations)...")
            self._progress_bar = tqdm(total=self.maxiter, desc="Training", unit="iter")
        try:
            reseed(getattr(self, "seed", None))
            self.regressor.fit(X, y)
        finally:
            if self._progress_bar is not None:
                self._progress_bar.close()
            self._progress_bar = None

        self.weights = self.regressor.weights
        if verbose and self.objective_func_vals:
            print(f"Training completed! Objective: {self.objective_func_vals[0]:.6f} -> "
                  f"{self.objective_func_vals[-1]:.6f}")
        if plot:
            self.plot_training_curve()
        return self.weights

    def _check_trained(self):
        if self.weights is None:
            raise RuntimeError("Model must be trained before use. Call fit() first.")

    def predict(self, X) -> np.ndarray:
        """Predict target values, shape (n_samples,)."""
        self._check_trained()
        X = to_2d_array(X)
        check_n_features(X, self.num_qubits, "num_qubits")
        return np.asarray(self.regressor.predict(X)).ravel()

    def score(self, X, y) -> float:
        """Coefficient of determination R² on (X, y)."""
        from sklearn.metrics import r2_score

        y = to_1d_array(y).astype(float)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        return float(r2_score(y, predictions))

    def save_model(self, file_path: str):
        self._check_trained()
        save_object(self, file_path)
        print(f"Model saved to {file_path}")

    @classmethod
    def _load_legacy(cls, data):  # pragma: no cover - overridden
        raise NotImplementedError

    @classmethod
    def load_model(cls, file_path: str):
        model = load_object(file_path, cls)
        if model is None:  # legacy (<= 1.6) file
            model = cls._load_legacy(load_payload(file_path))
            model.weights = np.asarray(model.weights)
            _set_trained_weights(model.regressor, model.weights)
        print(f"Model loaded from {file_path}")
        return model

    def plot_training_curve(self, save_path: str = None):
        if not self.objective_func_vals:
            print("Nothing to plot yet: train the model first.")
            return None
        path = plot_curve(self.objective_func_vals, save_path or self._curve_file,
                          f"{self._title} training progress")
        print(f"Training curve saved to {path}")
        return path

    _plot_training_curve = plot_training_curve


class QuantumRegressor_EstimatorQNN_CPU(_QiskitTrainableRegressor):
    """
    Quantum regressor based on EstimatorQNN (ZZ feature map + RealAmplitudes ansatz).

    Args:
        num_qubits: Number of qubits; must equal the number of input features.
        maxiter: Maximum COBYLA iterations.
        learning_rate: Kept for backwards compatibility (COBYLA has no learning rate).
        seed: Random seed for reproducible training.
    """

    _title = "EstimatorQNN regressor"
    _curve_file = "estimator_regressor_training_curve.png"

    def __init__(self, num_qubits: int, maxiter: int = 30, learning_rate: float = 0.1, seed: int = 42):
        try:
            from qiskit.primitives import StatevectorEstimator as Estimator
            from qiskit_machine_learning.algorithms.regressors import NeuralNetworkRegressor
            from qiskit_machine_learning.neural_networks import EstimatorQNN
            from qiskit_machine_learning.optimizers import COBYLA
            from qiskit_machine_learning.utils import algorithm_globals
        except ImportError as e:
            raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        if maxiter <= 0:
            raise ValueError("maxiter must be positive")

        algorithm_globals.random_seed = seed
        self.num_qubits = num_qubits
        self.maxiter = maxiter
        self.learning_rate = learning_rate
        self.seed = seed
        self.weights = None
        self.objective_func_vals = []
        self._iteration_count = 0
        self._progress_bar = None

        self.qc, inputs, weights = qnn_circuit(num_qubits)
        self.estimator = Estimator(seed=seed)
        self.estimator_qnn = make_exact(EstimatorQNN(circuit=self.qc, estimator=self.estimator,
                                                     input_params=inputs, weight_params=weights))
        self.optimizer = COBYLA(maxiter=maxiter)
        self.regressor = NeuralNetworkRegressor(
            neural_network=self.estimator_qnn,
            loss="squared_error",
            optimizer=self.optimizer,
            callback=self._callback_graph,
        )

    @classmethod
    def _load_legacy(cls, data):
        model = cls(num_qubits=data["num_qubits"], maxiter=data["maxiter"],
                    learning_rate=data.get("learning_rate", 0.1))
        model.weights = data["weights"]
        model.objective_func_vals = data.get("objective_func_vals", [])
        return model

    def save_model(self, file_path: str = "quantum_regressor_estimator.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "quantum_regressor_estimator.pkl"):
        return super().load_model(file_path)

    def print_model(self, file_name: str = "quantum_regressor_circuit_estimator.png"):
        path = draw_circuit(self.qc, file_name, "EstimatorQNN regressor circuit")
        print(f"Circuit image saved as {path}")
        print(f"Qubits: {self.num_qubits} | Parameters: {self.qc.num_parameters} | "
              f"Max iterations: {self.maxiter}")
        return path


class QuantumRegressor_VQR_CPU(_QiskitTrainableRegressor):
    """
    Variational Quantum Regressor (ZZFeatureMap reps=2 + RealAmplitudes reps=3, COBYLA).

    Args:
        num_qubits: Number of qubits; must equal the number of input features.
        maxiter: Maximum COBYLA iterations.
        seed: Random seed for reproducible training.
    """

    _title = "Variational quantum regressor"
    _curve_file = "vqr_training_curve.png"

    def __init__(self, num_qubits: int, maxiter: int = 50, seed: int = 42):
        try:
            from qiskit.primitives import StatevectorEstimator as Estimator
            from qiskit_machine_learning.algorithms.regressors import VQR
            from qiskit_machine_learning.optimizers import COBYLA
            from qiskit_machine_learning.utils import algorithm_globals
        except ImportError as e:
            raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        if maxiter <= 0:
            raise ValueError("maxiter must be positive")

        algorithm_globals.random_seed = seed
        self.num_qubits = num_qubits
        self.maxiter = maxiter
        self.seed = seed
        self.objective_func_vals = []
        self.weights = None
        self._iteration_count = 0
        self._progress_bar = None

        self.estimator = Estimator(seed=seed)
        self.feature_map = zz_feature_map(num_qubits, reps=2)
        self.ansatz = real_amplitudes(num_qubits, reps=3)
        self.optimizer = COBYLA(maxiter=maxiter)
        self.regressor = VQR(
            feature_map=self.feature_map,
            ansatz=self.ansatz,
            optimizer=self.optimizer,
            callback=self._callback_graph,
            estimator=self.estimator,
        )
        make_exact(self.regressor.neural_network)

    @classmethod
    def _load_legacy(cls, data):
        model = cls(num_qubits=data["num_qubits"], maxiter=data["maxiter"])
        model.weights = data["weights"]
        model.objective_func_vals = data.get("objective_func_vals", [])
        return model

    def save_model(self, file_path: str = "variational_quantum_regressor.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "variational_quantum_regressor.pkl"):
        return super().load_model(file_path)

    def print_model(self, file_name: str = "variational_quantum_regressor_circuit.png"):
        path = draw_circuit(self.feature_map.compose(self.ansatz), file_name,
                            "VQR circuit (feature map + ansatz)")
        print(f"Circuit diagram saved as {path}")
        print(f"Qubits: {self.num_qubits} | Trainable parameters: {self.ansatz.num_parameters} | "
              f"Max iterations: {self.maxiter}")
        return path
