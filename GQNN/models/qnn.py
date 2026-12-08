"""
Layer-by-layer Quantum Neural Network
=====================================

Build a QNN the way you would build a Keras model::

    from GQNN.models.qnn import (QuantumNeuralNetwork_Basic_CPU, EncodingLayer,
                                 VariationalLayer, MeasurementLayer)

    qnn = QuantumNeuralNetwork_Basic_CPU(n_qubits=2)
    qnn.add(EncodingLayer(2, encoding_type="angle"))
    qnn.add(VariationalLayer(2, n_layers=2, entanglement="linear"))
    qnn.add(MeasurementLayer(2, observable="Z"))
    qnn.compile(loss="mse")
    qnn.fit(X_train, y_train, epochs=20)
    qnn.evaluate(X_test, y_test)
    qnn.save_model("my_qnn.pkl")
    qnn = QuantumNeuralNetwork_Basic_CPU.load_model("my_qnn.pkl")

The network is a binary classifier: the prediction is the parity expectation value
of the measured qubits (positive -> second class, negative -> first class).

Tips:
    * Scale features to roughly [0, pi] (angle encoding) before training.
    * ``shots=None`` computes exact expectation values (deterministic, faster on
      a simulator); an integer simulates finite measurement shots.

Classes:
    - EncodingLayer, VariationalLayer, MeasurementLayer: circuit building blocks
    - MSELoss, CrossEntropyLoss, HingeLoss: loss functions
    - EarlyStopping, ModelCheckpoint: training callbacks
    - QuantumNeuralNetwork_Basic_CPU: the network
"""

import json
import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from GQNN.models._base import (
    PersistableModel,
    check_same_length,
    load_payload,
    new_figure,
    save_figure,
    save_object,
    to_1d_array,
    to_2d_array,
)

# Library code must not configure logging for the application; users can enable it with
# logging.basicConfig(level=logging.INFO).
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


# ==================== QUANTUM LAYER CLASSES ====================

class QuantumLayer(ABC):
    """Abstract base class for all quantum layers."""

    def __init__(self, n_qubits: int, name: str = None):
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        self.n_qubits = n_qubits
        self.name = name or self.__class__.__name__
        self.trainable = True
        self.parameters = []
        self._built = False

    @abstractmethod
    def build_circuit(self, qc, qubits: List[int]):
        pass

    @abstractmethod
    def get_num_parameters(self) -> int:
        pass

    def set_trainable(self, trainable: bool):
        """Freeze (``False``) or unfreeze (``True``) this layer's parameters."""
        self.trainable = trainable

    def _rename(self, name: str):
        self.name = name

    def get_config(self) -> Dict:
        """Layer configuration, used to rebuild the layer when loading a model."""
        return {
            "type": self.__class__.__name__,
            "n_qubits": self.n_qubits,
            "name": self.name,
            "trainable": self.trainable,
        }


class EncodingLayer(QuantumLayer):
    """
    Encodes classical features into qubit rotations.

    Args:
        n_qubits: Number of qubits (one feature per qubit).
        encoding_type: ``'angle'`` (RY), ``'amplitude'`` (RY+RZ), ``'basis'`` (RX·π) or
            ``'iqp'`` (H + RZ with ZZ interactions).
        name: Optional layer name.
        normalize: Kept for backwards compatibility; scale your data before training.
    """

    def __init__(self, n_qubits: int, encoding_type: str = "angle",
                 name: str = None, normalize: bool = True):
        super().__init__(n_qubits, name)
        valid_encodings = ["angle", "amplitude", "basis", "iqp"]
        if encoding_type not in valid_encodings:
            raise ValueError(f"encoding_type must be one of {valid_encodings}")
        self.encoding_type = encoding_type
        self.normalize = normalize
        self.trainable = False
        from qiskit.circuit import ParameterVector
        self.input_params = ParameterVector("input", n_qubits)

    def build_circuit(self, qc, qubits: List[int]):
        if self.encoding_type == "angle":
            for i, q in enumerate(qubits):
                qc.ry(self.input_params[i], q)
        elif self.encoding_type == "amplitude":
            for i, q in enumerate(qubits):
                qc.ry(self.input_params[i], q)
                qc.rz(self.input_params[i], q)
        elif self.encoding_type == "basis":
            for i, q in enumerate(qubits):
                qc.rx(self.input_params[i] * np.pi, q)
        elif self.encoding_type == "iqp":
            for i, q in enumerate(qubits):
                qc.h(q)
                qc.rz(self.input_params[i], q)
            for i in range(len(qubits) - 1):
                qc.cx(qubits[i], qubits[i + 1])
                qc.rz(self.input_params[i] * self.input_params[i + 1], qubits[i + 1])
                qc.cx(qubits[i], qubits[i + 1])
        return qc

    def get_num_parameters(self) -> int:
        return 0

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({"encoding_type": self.encoding_type, "normalize": self.normalize})
        return config


class VariationalLayer(QuantumLayer):
    """
    Trainable layer: RX-RY-RZ rotations on every qubit followed by entangling CNOTs.

    Args:
        n_qubits: Number of qubits.
        n_layers: How many rotation+entanglement blocks to stack.
        entanglement: ``'linear'``, ``'full'``, ``'circular'``, ``'sca'`` or ``'none'``.
        name: Optional layer name (must be unique inside a network; duplicates are renamed).
        use_dropout, dropout_rate: Kept for backwards compatibility (not applied).
    """

    def __init__(self, n_qubits: int, n_layers: int = 1,
                 entanglement: str = "linear", name: str = None,
                 use_dropout: bool = False, dropout_rate: float = 0.1):
        super().__init__(n_qubits, name)
        if n_layers <= 0:
            raise ValueError("n_layers must be positive")
        valid_entanglements = ["linear", "full", "circular", "none", "sca"]
        if entanglement not in valid_entanglements:
            raise ValueError(f"entanglement must be one of {valid_entanglements}")
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.use_dropout = use_dropout
        self.dropout_rate = dropout_rate
        self.n_params = self._calculate_params()
        self._make_parameters()

    def _make_parameters(self):
        from qiskit.circuit import ParameterVector
        self.parameters = ParameterVector(f"{self.name}_params", self.n_params)

    def _rename(self, name: str):
        super()._rename(name)
        self._make_parameters()

    def _calculate_params(self) -> int:
        return self.n_qubits * 3 * self.n_layers

    def build_circuit(self, qc, qubits: List[int]):
        idx = 0
        n = len(qubits)
        for _ in range(self.n_layers):
            for q in qubits:
                qc.rx(self.parameters[idx], q)
                qc.ry(self.parameters[idx + 1], q)
                qc.rz(self.parameters[idx + 2], q)
                idx += 3
            if self.entanglement == "linear" and n > 1:
                for i in range(n - 1):
                    qc.cx(qubits[i], qubits[i + 1])
            elif self.entanglement == "full":
                for i in range(n):
                    for j in range(i + 1, n):
                        qc.cx(qubits[i], qubits[j])
            elif self.entanglement == "circular" and n > 1:
                for i in range(n):
                    qc.cx(qubits[i], qubits[(i + 1) % n])
            elif self.entanglement == "sca":
                for i in range(n - 1):
                    qc.cx(qubits[i], qubits[i + 1])
                for i in range(n - 1, 0, -1):
                    qc.cx(qubits[i], qubits[i - 1])
        return qc

    def get_num_parameters(self) -> int:
        return self.n_params

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({
            "n_layers": self.n_layers,
            "entanglement": self.entanglement,
            "use_dropout": self.use_dropout,
            "dropout_rate": self.dropout_rate,
        })
        return config


class MeasurementLayer(QuantumLayer):
    """
    Chooses the measurement basis: ``'Z'`` (default), ``'X'``, ``'Y'``, ``'ZZ'`` (Bell-pair
    basis) or ``'multi'`` (same as Z).
    """

    def __init__(self, n_qubits: int, observable: str = "Z",
                 name: str = None, measure_all: bool = True):
        super().__init__(n_qubits, name)
        valid_observables = ["Z", "X", "Y", "ZZ", "multi"]
        if observable not in valid_observables:
            raise ValueError(f"observable must be one of {valid_observables}")
        self.observable = observable
        self.measure_all = measure_all
        self.trainable = False

    def build_circuit(self, qc, qubits: List[int]):
        if self.observable == "X":
            for q in qubits:
                qc.h(q)
        elif self.observable == "Y":
            for q in qubits:
                qc.sdg(q)
                qc.h(q)
        elif self.observable == "ZZ":
            for i in range(0, len(qubits) - 1, 2):
                qc.cx(qubits[i], qubits[i + 1])
                qc.h(qubits[i])
        return qc

    def get_num_parameters(self) -> int:
        return 0

    def get_config(self) -> Dict:
        config = super().get_config()
        config.update({"observable": self.observable, "measure_all": self.measure_all})
        return config


_LAYER_TYPES = {cls.__name__: cls for cls in (EncodingLayer, VariationalLayer, MeasurementLayer)}


def _layer_from_config(config: Dict) -> QuantumLayer:
    """Rebuild a layer from :meth:`QuantumLayer.get_config` output (also handles 1.6 files)."""
    config = dict(config)
    layer_type = config.pop("type", None)
    if layer_type is None:  # files saved by GQNN <= 1.6 had no type field
        if "encoding_type" in config:
            layer_type = "EncodingLayer"
        elif "n_layers" in config:
            layer_type = "VariationalLayer"
        else:
            layer_type = "MeasurementLayer"
    trainable = config.pop("trainable", True)
    layer = _LAYER_TYPES[layer_type](**config)
    if layer.get_num_parameters() > 0:
        layer.set_trainable(trainable)
    return layer


# ==================== LOSS FUNCTIONS ====================

class LossFunction(ABC):
    """Abstract base class for loss functions."""

    #: Targets this loss expects: "pm1" (-1/+1) or "01" (0/1 with predictions as probabilities)
    target_format = "pm1"

    @abstractmethod
    def compute(self, predictions: np.ndarray, targets: np.ndarray) -> float:
        pass

    @abstractmethod
    def gradient(self, predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
        pass


class MSELoss(LossFunction):
    """Mean squared error between the expectation value and the ±1 target."""

    def compute(self, predictions, targets) -> float:
        return float(np.mean((predictions - targets) ** 2))

    def gradient(self, predictions, targets):
        return 2 * (predictions - targets) / len(predictions)


class CrossEntropyLoss(LossFunction):
    """Binary cross-entropy. The expectation value e is mapped to a probability (1 + e) / 2."""

    target_format = "01"

    def compute(self, predictions, targets) -> float:
        eps = 1e-12
        p = np.clip(predictions, eps, 1 - eps)
        return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)))

    def gradient(self, predictions, targets):
        eps = 1e-12
        p = np.clip(predictions, eps, 1 - eps)
        return (p - targets) / (p * (1 - p)) / len(predictions)


class HingeLoss(LossFunction):
    """Hinge loss on the ±1 target."""

    def compute(self, predictions, targets) -> float:
        return float(np.mean(np.maximum(0, 1 - targets * predictions)))

    def gradient(self, predictions, targets):
        grad = np.zeros_like(predictions)
        mask = (targets * predictions) < 1
        grad[mask] = -targets[mask]
        return grad / len(predictions)


_LOSSES = {"mse": MSELoss, "cross_entropy": CrossEntropyLoss, "hinge": HingeLoss}


# ==================== CALLBACKS ====================

class Callback(ABC):
    """Base class for training callbacks."""

    model = None  # set by the network before training starts

    def on_train_begin(self, logs: Dict = None):
        pass

    def on_train_end(self, logs: Dict = None):
        pass

    def on_epoch_begin(self, epoch: int, logs: Dict = None):
        pass

    def on_epoch_end(self, epoch: int, logs: Dict = None):
        pass


class EarlyStopping(Callback):
    """Stop training when ``monitor`` stops improving; optionally restore the best weights."""

    def __init__(self, monitor: str = "val_loss", patience: int = 10,
                 min_delta: float = 0.0001, restore_best_weights: bool = True):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self._reset()

    def _reset(self):
        self.best_value = float("inf")
        self.best_weights = None
        self.wait = 0
        self.stopped_epoch = 0

    def on_train_begin(self, logs: Dict = None):
        self._reset()

    def on_epoch_end(self, epoch: int, logs: Dict = None):
        current = (logs or {}).get(self.monitor)
        if current is None:
            return
        if current < self.best_value - self.min_delta:
            self.best_value = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = np.array(logs["params"], copy=True)
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                logs["stop_training"] = True


class ModelCheckpoint(Callback):
    """Save the model to ``filepath`` whenever ``monitor`` improves (or every epoch)."""

    def __init__(self, filepath: str, monitor: str = "val_loss",
                 save_best_only: bool = True, verbose: bool = True):
        self.filepath = filepath
        self.monitor = monitor
        self.save_best_only = save_best_only
        self.verbose = verbose
        self.best_value = float("inf")

    def on_train_begin(self, logs: Dict = None):
        self.best_value = float("inf")

    def on_epoch_end(self, epoch: int, logs: Dict = None):
        current = (logs or {}).get(self.monitor)
        if current is None:
            return
        if not self.save_best_only or current < self.best_value:
            self.best_value = min(self.best_value, current)
            if self.model is not None:
                previous = self.model.parameters
                self.model.parameters = np.array(logs["params"], copy=True)
                self.model.save_model(self.filepath, verbose=False)
                self.model.parameters = previous
            if self.verbose:
                print(f"Epoch {epoch + 1}: {self.monitor}={current:.4f}, model saved to {self.filepath}")


# ==================== MAIN QNN CLASS ====================

class QuantumNeuralNetwork_Basic_CPU(PersistableModel):
    """
    Layer-based quantum neural network for binary classification.

    Args:
        n_qubits: Number of qubits (= number of input features).
        name: Model name used in summaries and plots.
        shots: Measurement shots per circuit, or ``None`` for exact expectation values.
        seed: Random seed for parameter initialisation and the shot simulator.
    """

    def __init__(self, n_qubits: int, name: str = "QNN", shots: Optional[int] = 1024, seed: int = 42):
        if n_qubits <= 0:
            raise ValueError("n_qubits must be positive")
        if shots is not None and shots <= 0:
            raise ValueError("shots must be positive or None")
        self.n_qubits = n_qubits
        self.name = name
        self.shots = shots
        self.seed = seed
        self.layers: List[QuantumLayer] = []
        self.circuit = None
        self._circuit_no_measure = None
        self._backend = None
        self.is_built = False
        self.parameters = None
        self.classes_ = None
        self.training_history = self._empty_history()
        self.loss_function = MSELoss()
        self.regularization = {"l1": 0.0, "l2": 0.0}
        self.callbacks = []
        logger.info(f"Initialized {self.name} with {n_qubits} qubits")

    @staticmethod
    def _empty_history():
        return {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": [], "epochs": [], "lr": []}

    @property
    def backend(self):
        if self._backend is None:
            from qiskit_aer import AerSimulator
            self._backend = AerSimulator(method="statevector", seed_simulator=self.seed)
        return self._backend

    def __getstate__(self):
        state = super().__getstate__()
        state["_backend"] = None  # simulators are recreated on demand
        return state

    # ------------------------------------------------------------------ building

    def add(self, layer: QuantumLayer):
        """Append a layer. Layer qubit counts must match the network."""
        if not isinstance(layer, QuantumLayer):
            raise TypeError("Layer must be an instance of QuantumLayer")
        if layer.n_qubits != self.n_qubits:
            raise ValueError(f"Layer qubits ({layer.n_qubits}) must match network qubits ({self.n_qubits})")

        if isinstance(layer, EncodingLayer):
            # Re-uploading the same data twice must reuse the same input parameters.
            for existing in self.layers:
                if isinstance(existing, EncodingLayer):
                    layer.input_params = existing.input_params
                    break
        names = {l.name for l in self.layers}
        if layer.name in names:
            i = 2
            while f"{layer.name}_{i}" in names:
                i += 1
            layer._rename(f"{layer.name}_{i}")
        self.layers.append(layer)
        self.is_built = False
        if self.parameters is not None and self._n_params() != len(self.parameters):
            self.parameters = None  # architecture changed; previous weights no longer fit
        return self

    def build(self):
        """Assemble the circuit from the layers (called automatically when needed)."""
        import qiskit_aer  # noqa: F401  (registers QuantumCircuit.save_probabilities)
        from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

        if not self.layers:
            raise RuntimeError("Add at least one layer before building the network")
        if not any(isinstance(l, EncodingLayer) for l in self.layers):
            raise RuntimeError("The network needs an EncodingLayer so the input data reaches the circuit")
        qr = QuantumRegister(self.n_qubits, "q")
        qubits = list(range(self.n_qubits))
        body = QuantumCircuit(qr)
        for layer in self.layers:
            layer.build_circuit(body, qubits)
        self._circuit_no_measure = body
        self._prob_circuit = body.copy()
        self._prob_circuit.save_probabilities()  # Aer instruction: exact outcome probabilities
        cr = ClassicalRegister(self.n_qubits, "c")
        self.circuit = QuantumCircuit(qr, cr)
        self.circuit.compose(body, inplace=True)
        self.circuit.measure(qr, cr)
        self.is_built = True
        self._parity_signs = np.array([(-1) ** bin(i).count("1") for i in range(2 ** self.n_qubits)])
        logger.info(f"Circuit built - depth {self.circuit.depth()}, {self.circuit.size()} gates")
        return self

    def compile(self, loss: str = "mse", regularization: Dict = None):
        """
        Choose the loss function and regularisation.

        Args:
            loss: ``'mse'``, ``'cross_entropy'`` or ``'hinge'``.
            regularization: e.g. ``{'l1': 0.0, 'l2': 0.01}``.
        """
        if loss not in _LOSSES:
            raise ValueError(f"loss must be one of {list(_LOSSES)}")
        self.loss_function = _LOSSES[loss]()
        if regularization:
            unknown = set(regularization) - {"l1", "l2"}
            if unknown:
                raise ValueError(f"Unknown regularization keys {unknown}; use 'l1' and/or 'l2'")
            self.regularization.update(regularization)
        return self

    def summary(self):
        """Print the architecture."""
        print(f"\n{'=' * 80}")
        print(f"Quantum Neural Network: {self.name}")
        print(f"{'=' * 80}")
        print(f"Qubits: {self.n_qubits} | Shots: {self.shots if self.shots else 'exact'} | Layers: {len(self.layers)}")
        print(f"\n{'Layer Name':<25} {'Type':<25} {'Parameters':<12}")
        print("-" * 80)
        for layer in self.layers:
            n_params = layer.get_num_parameters()
            frozen = "" if layer.trainable or n_params == 0 else " (frozen)"
            print(f"{layer.name:<25} {layer.__class__.__name__:<25} {n_params:<12}{frozen}")
        print("-" * 80)
        print(f"Total parameters: {self._n_params()} (trainable: {int(self._trainable_mask().sum())})")
        print(f"Loss: {self.loss_function.__class__.__name__} | "
              f"Regularization: L1={self.regularization['l1']}, L2={self.regularization['l2']}")
        if self.is_built:
            print(f"Circuit depth: {self.circuit.depth()} | Gates: {self.circuit.size()}")
        print(f"{'=' * 80}\n")

    # ------------------------------------------------------------------ parameters

    def _param_layers(self) -> List[QuantumLayer]:
        return [l for l in self.layers if l.get_num_parameters() > 0]

    def _n_params(self) -> int:
        return sum(l.get_num_parameters() for l in self._param_layers())

    def _trainable_mask(self) -> np.ndarray:
        return np.concatenate([np.full(l.get_num_parameters(), l.trainable) for l in self._param_layers()]
                              or [np.zeros(0, dtype=bool)]).astype(bool)

    def initialize_parameters(self, method: str = "random", seed: int = None) -> np.ndarray:
        """Create an initial parameter vector (``'random'``, ``'zeros'``, ``'xavier'`` or ``'he'``)."""
        rng = np.random.default_rng(self.seed if seed is None else seed)
        n = self._n_params()
        if method == "random":
            return rng.uniform(-np.pi, np.pi, n)
        if method == "zeros":
            return np.zeros(n)
        if method == "xavier":
            return rng.standard_normal(n) * np.sqrt(2.0 / max(n, 1))
        if method == "he":
            return rng.standard_normal(n) * np.sqrt(4.0 / max(n, 1))
        raise ValueError(f"Unknown initialization method: {method}")

    def _bind(self, circuit, params: np.ndarray, x: np.ndarray):
        values = {}
        for layer in self.layers:
            if isinstance(layer, EncodingLayer):
                for i, p in enumerate(layer.input_params):
                    values[p] = float(x[i]) if i < len(x) else 0.0
        idx = 0
        for layer in self._param_layers():
            for p in layer.parameters:
                values[p] = float(params[idx])
                idx += 1
        return circuit.assign_parameters(values)

    def _execute_circuit(self, params: np.ndarray, x: np.ndarray) -> float:
        return float(self._execute_batch(params, np.asarray(x).reshape(1, -1))[0])

    def _execute_batch(self, params: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Parity expectation value in [-1, 1] for every row of X."""
        if not self.is_built or getattr(self, "_prob_circuit", None) is None:
            self.build()
        X = np.asarray(X, dtype=float)
        n = len(X)
        # One simulator call for the whole batch: Aer binds every sample's parameters in C++.
        binds = {}
        for layer in self.layers:
            if isinstance(layer, EncodingLayer):
                for i, p in enumerate(layer.input_params):
                    binds[p] = list(X[:, i]) if i < X.shape[1] else [0.0] * n
        idx = 0
        for layer in self._param_layers():
            for p in layer.parameters:
                binds[p] = [float(params[idx])] * n
                idx += 1
        result = self.backend.run(self._prob_circuit, parameter_binds=[binds]).result()
        probs = np.array([result.data(i)["probabilities"] for i in range(n)])
        if self.shots is not None:
            # Simulate finite measurement shots by sampling from the exact distribution.
            # A fixed seed per call keeps the objective deterministic for the optimizer.
            rng = np.random.default_rng(self.seed)
            probs = rng.multinomial(self.shots, np.clip(probs, 0, None) / probs.sum(axis=1, keepdims=True)) \
                / self.shots
        return probs @ self._parity_signs

    # ------------------------------------------------------------------ prediction

    def _check_X(self, X) -> np.ndarray:
        X = to_2d_array(X)
        if X.shape[1] > self.n_qubits:
            raise ValueError(
                f"X has {X.shape[1]} features but the network has only {self.n_qubits} qubits. "
                "Reduce the features (e.g. GQNN.data.pca.PCA) or use more qubits."
            )
        return X

    def predict(self, X, params: np.ndarray = None, return_raw: bool = False,
                batch_size: int = None) -> np.ndarray:
        """
        Predict class labels (or raw expectation values in [-1, 1] with ``return_raw=True``).
        """
        if params is None:
            if self.parameters is None:
                raise RuntimeError("Model must be trained before making predictions. Call fit() first.")
            params = self.parameters
        X = self._check_X(X)
        if batch_size:
            raw = np.concatenate([self._execute_batch(params, X[i:i + batch_size])
                                  for i in range(0, len(X), batch_size)])
        else:
            raw = self._execute_batch(params, X)
        if return_raw:
            return raw
        labels = (raw > 0).astype(int)
        return self.classes_[labels] if self.classes_ is not None else labels

    def predict_proba(self, X) -> np.ndarray:
        """Probabilities of shape (n_samples, 2), columns ordered as ``classes_``."""
        p1 = (1 + self.predict(X, return_raw=True)) / 2
        return np.column_stack([1 - p1, p1])

    # ------------------------------------------------------------------ training

    def _encode_y(self, y: np.ndarray) -> np.ndarray:
        return (y == self.classes_[1]).astype(float)

    def _compute_loss(self, params: np.ndarray, X: np.ndarray, y01: np.ndarray) -> float:
        raw = self._execute_batch(params, X)
        if self.loss_function.target_format == "01":
            loss = self.loss_function.compute((1 + raw) / 2, y01)
        else:
            loss = self.loss_function.compute(raw, 2 * y01 - 1)
        if self.regularization["l1"] > 0:
            loss += self.regularization["l1"] * np.sum(np.abs(params))
        if self.regularization["l2"] > 0:
            loss += self.regularization["l2"] * np.sum(params ** 2)
        return float(loss)

    def _accuracy(self, params, X, y01) -> float:
        return float(np.mean((self._execute_batch(params, X) > 0).astype(float) == y01))

    def fit(self, X, y,
            validation_split: float = 0.2,
            epochs: int = 50,
            method: str = "COBYLA",
            learning_rate: float = 0.5,
            lr_schedule: Optional[Callable] = None,
            batch_size: Optional[int] = None,
            verbose: bool = True,
            callbacks: List[Callback] = None,
            steps_per_epoch: Optional[int] = None,
            plot: bool = False):
        """
        Train the network.

        Args:
            X: Features (n_samples, <= n_qubits). Scale them to about [0, pi].
            y: Labels with exactly two distinct values (any type).
            validation_split: Fraction of data held out for validation (0 disables it).
            epochs: Number of epochs.
            method: SciPy optimizer: ``'COBYLA'`` (recommended), ``'Powell'``, ``'Nelder-Mead'``,
                ``'L-BFGS-B'``, ``'BFGS'``, ``'SLSQP'``.
            learning_rate: Initial step size for COBYLA (``rhobeg``).
            lr_schedule: ``f(epoch) -> learning_rate`` to change the step size per epoch.
            batch_size: Train each epoch on a random mini-batch of this size (None = all data).
            verbose: Print progress.
            callbacks: e.g. ``[EarlyStopping(patience=5)]``.
            steps_per_epoch: Optimizer iterations per epoch (default: enough for COBYLA to move).
            plot: Save training curves to ``training_history.png``.

        Returns:
            dict: Training history.
        """
        from scipy.optimize import minimize

        X = self._check_X(X)
        y = to_1d_array(y)
        check_same_length(X, y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(f"This is a binary classifier; y must contain exactly 2 classes, found {len(classes)}")
        if not 0 <= validation_split < 1:
            raise ValueError("validation_split must be in [0, 1)")
        self.classes_ = classes
        y01 = self._encode_y(y)
        if not self.is_built:
            self.build()

        if validation_split > 0:
            from sklearn.model_selection import train_test_split
            try:
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y01, test_size=validation_split, random_state=self.seed, stratify=y01)
            except ValueError:  # too few samples per class to stratify
                X_train, X_val, y_train, y_val = train_test_split(
                    X, y01, test_size=validation_split, random_state=self.seed)
        else:
            X_train, y_train, X_val, y_val = X, y01, None, None

        rng = np.random.default_rng(self.seed)
        params = self.initialize_parameters(method="xavier")
        mask = self._trainable_mask()
        if not mask.any():
            raise RuntimeError("The network has no trainable parameters. Add a VariationalLayer.")
        if steps_per_epoch is None:
            steps_per_epoch = int(mask.sum()) + 2 if method.upper() == "COBYLA" else 1

        self.callbacks = callbacks or []
        for cb in self.callbacks:
            cb.model = self
            cb.on_train_begin()

        self.training_history = self._empty_history()
        if verbose:
            print(f"Training {self.name}: {len(X_train)} train / {0 if X_val is None else len(X_val)} "
                  f"validation samples, {int(mask.sum())} trainable parameters, {epochs} epochs")

        for epoch in range(epochs):
            current_lr = lr_schedule(epoch) if lr_schedule else learning_rate
            for cb in self.callbacks:
                cb.on_epoch_begin(epoch)

            if batch_size and batch_size < len(X_train):
                idx = rng.choice(len(X_train), batch_size, replace=False)
                Xb, yb = X_train[idx], y_train[idx]
            else:
                Xb, yb = X_train, y_train

            def objective(p_sub, Xb=Xb, yb=yb):
                full = params.copy()
                full[mask] = p_sub
                return self._compute_loss(full, Xb, yb)

            options = {"maxiter": steps_per_epoch}
            if method.upper() == "COBYLA":
                options["rhobeg"] = float(current_lr)
            result = minimize(objective, params[mask], method=method, options=options)
            params = params.copy()
            params[mask] = result.x

            train_loss = self._compute_loss(params, X_train, y_train)
            train_acc = self._accuracy(params, X_train, y_train)
            if X_val is not None:
                val_loss = self._compute_loss(params, X_val, y_val)
                val_acc = self._accuracy(params, X_val, y_val)
            else:
                val_loss, val_acc = train_loss, train_acc

            h = self.training_history
            h["epochs"].append(epoch + 1)
            h["loss"].append(train_loss)
            h["val_loss"].append(val_loss)
            h["accuracy"].append(train_acc)
            h["val_accuracy"].append(val_acc)
            h["lr"].append(current_lr)

            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} - val_loss: {val_loss:.4f} "
                      f"- acc: {train_acc:.4f} - val_acc: {val_acc:.4f}")

            logs = {"loss": train_loss, "train_loss": train_loss, "val_loss": val_loss,
                    "accuracy": train_acc, "val_accuracy": val_acc, "params": params,
                    "stop_training": False}
            for cb in self.callbacks:
                cb.on_epoch_end(epoch, logs)
            if logs.get("stop_training"):
                if verbose:
                    print(f"Early stopping at epoch {epoch + 1}")
                break

        for cb in self.callbacks:
            if isinstance(cb, EarlyStopping) and cb.restore_best_weights and cb.best_weights is not None:
                params = cb.best_weights
                if verbose:
                    print(f"Restored best weights ({cb.monitor}={cb.best_value:.4f})")
        self.parameters = params
        for cb in self.callbacks:
            cb.on_train_end()

        if plot:
            self._plot_training_history()
        return self.training_history

    def evaluate(self, X, y, return_predictions: bool = False) -> Union[float, Tuple[float, np.ndarray]]:
        """Accuracy on (X, y); optionally also return the predictions."""
        y = to_1d_array(y)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        accuracy = float(np.mean(predictions == y))
        return (accuracy, predictions) if return_predictions else accuracy

    def score(self, X, y) -> float:
        """Accuracy on (X, y)."""
        return self.evaluate(X, y)

    def cross_validate(self, X, y, cv: int = 5, verbose: bool = True, maxiter: int = 100) -> Dict:
        """Stratified k-fold cross-validation. Does not change the model's trained parameters."""
        from scipy.optimize import minimize
        from sklearn.model_selection import StratifiedKFold

        X = self._check_X(X)
        y = to_1d_array(y)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("This is a binary classifier; y must contain exactly 2 classes")
        y01 = (y == classes[1]).astype(float)
        if not self.is_built:
            self.build()

        scores = []
        skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=self.seed)
        for fold, (tr, va) in enumerate(skf.split(X, y01)):
            params = self.initialize_parameters(method="xavier", seed=self.seed + fold)
            result = minimize(lambda p: self._compute_loss(p, X[tr], y01[tr]), params,
                              method="COBYLA", options={"maxiter": maxiter})
            acc = self._accuracy(result.x, X[va], y01[va])
            scores.append(acc)
            if verbose:
                print(f"Fold {fold + 1}/{cv} accuracy: {acc:.4f}")
        results = {"scores": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores))}
        if verbose:
            print(f"Cross-validation accuracy: {results['mean']:.4f} (+/- {results['std']:.4f})")
        return results

    # ------------------------------------------------------------------ persistence

    def save_model(self, file_path: str = "quantum_neural_network.pkl", save_history: bool = True,
                   verbose: bool = True):
        """Save the trained network (and a readable ``*_metadata.json`` next to it)."""
        if self.parameters is None:
            raise RuntimeError("Cannot save an untrained model. Call fit() first.")
        history = self.training_history
        if not save_history:
            self.training_history = self._empty_history()
        try:
            save_object(self, file_path)
        finally:
            self.training_history = history

        metadata_path = os.path.splitext(file_path)[0] + "_metadata.json"
        metadata = {
            "n_qubits": self.n_qubits,
            "name": self.name,
            "shots": self.shots,
            "classes": [c.item() if hasattr(c, "item") else c for c in (self.classes_ if self.classes_ is not None else [])],
            "layers_config": [layer.get_config() for layer in self.layers],
            "loss_function": self.loss_function.__class__.__name__,
            "regularization": self.regularization,
            "timestamp": datetime.now().isoformat(),
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=str)
        if verbose:
            print(f"Model saved to {file_path} (metadata: {metadata_path})")

    @classmethod
    def load_model(cls, file_path: str):
        """Load a network saved with :meth:`save_model`; it is ready to ``predict`` immediately."""
        payload = load_payload(file_path)
        if isinstance(payload, dict) and payload.get("__gqnn__"):
            model = payload["object"]
            if not isinstance(model, cls):
                raise TypeError(f"{file_path} does not contain a {cls.__name__}")
        else:  # GQNN <= 1.6 stored a plain dict; rebuild the network from it
            model = cls(n_qubits=payload["n_qubits"], name=payload.get("name", "QNN"),
                        shots=payload.get("shots", 1024))
            for config in payload["layers_config"]:
                model.add(_layer_from_config(config))
            loss_name = {v.__name__: k for k, v in _LOSSES.items()}.get(payload.get("loss_function"), "mse")
            model.compile(loss=loss_name, regularization=payload.get("regularization"))
            model.parameters = np.asarray(payload["parameters"])
            model.training_history = payload.get("training_history", model._empty_history())
            model.classes_ = np.array([0, 1])
            model.build()
        print(f"Model loaded from {file_path}")
        return model

    def __getitem__(self, key):
        """Deprecated: GQNN <= 1.6 ``load_model`` returned a dict; keep ``model['parameters']`` working."""
        import warnings
        legacy = {"n_qubits", "name", "shots", "parameters", "regularization", "training_history"}
        if key not in legacy:
            raise KeyError(key)
        warnings.warn("load_model() now returns a ready-to-use network; use attributes "
                      f"(model.{key}) instead of model['{key}'].", DeprecationWarning, stacklevel=2)
        return getattr(self, key)

    # ------------------------------------------------------------------ visualisation

    def _plot_training_history(self, save_path: str = "training_history.png"):
        h = self.training_history
        if not h["epochs"]:
            print("Nothing to plot yet: train the model first.")
            return None
        fig = new_figure(figsize=(14, 5))
        ax1 = fig.add_subplot(1, 2, 1)
        ax1.plot(h["epochs"], h["loss"], label="Train loss", linewidth=2)
        ax1.plot(h["epochs"], h["val_loss"], "--", label="Val loss", linewidth=2)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss")
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        ax2 = fig.add_subplot(1, 2, 2)
        ax2.plot(h["epochs"], h["accuracy"], label="Train accuracy", linewidth=2)
        ax2.plot(h["epochs"], h["val_accuracy"], "--", label="Val accuracy", linewidth=2)
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy")
        ax2.set_title("Accuracy")
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        fig.suptitle(f"{self.name} - training history", fontweight="bold")
        path = save_figure(fig, save_path)
        print(f"Training history saved to {path}")
        return path

    plot_training_history = _plot_training_history

    def print_model(self, file_path: str = "quantum_circuit.png"):
        """Save the circuit diagram and print basic information."""
        from GQNN.models._base import draw_circuit

        if not self.is_built:
            self.build()
        path = draw_circuit(self.circuit, file_path, f"{self.name} circuit")
        print(f"Quantum circuit saved to {path}")
        print(f"Qubits: {self.n_qubits} | Depth: {self.circuit.depth()} | Gates: {self.circuit.size()} | "
              f"Parameters: {self._n_params()}")
        return path

    def get_model_size(self) -> Dict:
        """Size and complexity metrics."""
        if not self.is_built:
            self.build()
        return {
            "n_qubits": self.n_qubits,
            "n_layers": len(self.layers),
            "n_parameters": self._n_params(),
            "circuit_depth": self.circuit.depth(),
            "circuit_gates": self.circuit.size(),
            "trainable_layers": sum(1 for l in self._param_layers() if l.trainable),
        }
