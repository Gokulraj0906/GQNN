"""
Shared helpers used by every GQNN model.

Keeping these in one place means every model:
    * accepts NumPy arrays, Python lists, pandas DataFrames and Series alike,
    * validates shapes with the same clear error messages,
    * saves plots without changing the user's matplotlib backend,
    * saves and loads itself the same way.
"""

from __future__ import annotations

import os
import pickle
from typing import Any

import numpy as np

#: Bumped whenever the on-disk format of a saved model changes.
SAVE_FORMAT_VERSION = 2


# --------------------------------------------------------------------------- #
# Input conversion / validation
# --------------------------------------------------------------------------- #

def to_2d_array(X: Any, name: str = "X") -> np.ndarray:
    """Convert ``X`` (array, list, DataFrame) into a 2D float NumPy array."""
    if hasattr(X, "to_numpy"):  # pandas DataFrame / Series
        X = X.to_numpy()
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"{name} must contain only numbers. Convert text columns first, e.g. "
            "with Data_Read.convert_strings_to_numeric()."
        ) from e
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"{name} must be a 2D array of shape (n_samples, n_features), got shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError(f"{name} is empty")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} contains NaN or infinite values. Clean or impute them before training.")
    return X


def to_1d_array(y: Any, name: str = "y") -> np.ndarray:
    """Convert ``y`` (array, list, Series, single-column DataFrame) into a 1D NumPy array."""
    if hasattr(y, "to_numpy"):
        y = y.to_numpy()
    y = np.asarray(y)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.ravel()
    if y.ndim != 1:
        raise ValueError(f"{name} must be 1D (one target per sample), got shape {y.shape}")
    return y


def check_n_features(X: np.ndarray, expected: int, what: str = "qubits") -> None:
    """Raise a helpful error when the number of features does not match the circuit width."""
    if X.shape[1] != expected:
        raise ValueError(
            f"X has {X.shape[1]} features but the model was built for {expected} {what}. "
            f"Create the model with {what}={X.shape[1]}, or reduce your features "
            "(e.g. with GQNN.data.pca.PCA) — or simply use GQNN.QuantumModel, which does this for you."
        )


def check_same_length(X: np.ndarray, y: np.ndarray) -> None:
    if len(X) != len(y):
        raise ValueError(f"X and y must have the same number of samples ({len(X)} != {len(y)})")


# --------------------------------------------------------------------------- #
# Circuit builders (work on Qiskit 1.x and 2.x without deprecation warnings)
# --------------------------------------------------------------------------- #

def zz_feature_map(num_qubits: int, reps: int = 2, entanglement: str = "full"):
    try:
        from qiskit.circuit.library import zz_feature_map as _zz
        return _zz(num_qubits, reps=reps, entanglement=entanglement)
    except ImportError:  # Qiskit < 2.1
        from qiskit.circuit.library import ZZFeatureMap
        return ZZFeatureMap(num_qubits, reps=reps, entanglement=entanglement)


def real_amplitudes(num_qubits: int, reps: int = 3):
    try:
        from qiskit.circuit.library import real_amplitudes as _ra
        return _ra(num_qubits, reps=reps)
    except ImportError:  # Qiskit < 2.1
        from qiskit.circuit.library import RealAmplitudes
        return RealAmplitudes(num_qubits, reps=reps)


def qnn_circuit(num_qubits: int, ansatz=None):
    """Feature map + ansatz circuit for SamplerQNN/EstimatorQNN.

    Returns ``(circuit, input_parameters, weight_parameters)`` on every supported
    qiskit-machine-learning version (``QNNCircuit`` was removed in 0.9).
    """
    feature_map = zz_feature_map(num_qubits, reps=2) if num_qubits > 1 else None
    if ansatz is None:
        ansatz = real_amplitudes(num_qubits, reps=3)
    try:
        from qiskit_machine_learning.circuit.library import qnn_circuit as _qnn_circuit
        # num_qubits is deprecated when the circuits are given explicitly
        qc, inputs, weights = _qnn_circuit(num_qubits=None if feature_map is not None else num_qubits,
                                           feature_map=feature_map, ansatz=ansatz)
        return qc, list(inputs), list(weights)
    except ImportError:  # qiskit-machine-learning < 0.9
        from qiskit_machine_learning.circuit.library import QNNCircuit
        qc = QNNCircuit(num_qubits=num_qubits, feature_map=feature_map, ansatz=ansatz)
        return qc, list(qc.input_parameters), list(qc.weight_parameters)


def reseed(seed) -> None:
    """Reset qiskit-machine-learning's global RNG, which picks initial weights.

    Without this, a model's result depends on whatever other models ran earlier in the
    same process. Called right before every fit, so the same seed gives the same model.
    """
    if seed is None:
        return
    from qiskit_machine_learning.utils import algorithm_globals
    algorithm_globals.random_seed = seed


def make_exact(qnn):
    """Turn off the artificial shot-noise EstimatorQNN adds by default (precision 1/64),
    so training and predictions are exact and reproducible on a simulator."""
    if hasattr(qnn, "_default_precision"):
        qnn._default_precision = 0.0
    return qnn


# --------------------------------------------------------------------------- #
# Plotting (never touches the global matplotlib backend)
# --------------------------------------------------------------------------- #

def new_figure(figsize=(10, 6), dpi: int = 100):
    """Create a figure that is independent of pyplot (safe in scripts, servers and notebooks)."""
    from matplotlib.figure import Figure
    return Figure(figsize=figsize, dpi=dpi)


def save_figure(fig, path: str, dpi: int = 150) -> str:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def plot_curve(values, path: str, title: str, xlabel: str = "Iteration",
               ylabel: str = "Objective value", x=None) -> str:
    """Save a simple line plot of ``values`` to ``path`` and return the path."""
    fig = new_figure()
    ax = fig.add_subplot(111)
    ax.plot(x if x is not None else range(1, len(values) + 1), values, linewidth=2, label=ylabel)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    return save_figure(fig, path)


def draw_circuit(circuit, path: str, title: str | None = None) -> str:
    """Save a circuit diagram. Falls back to a text diagram if ``pylatexenc`` is missing."""
    fig = new_figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    try:
        circuit.decompose().draw(output="mpl", ax=ax, style="iqp")
    except Exception:  # pragma: no cover - depends on optional pylatexenc
        text_path = os.path.splitext(path)[0] + ".txt"
        with open(text_path, "w", encoding="utf-8") as f:
            f.write(str(circuit.decompose().draw(output="text")))
        return text_path
    if title:
        ax.set_title(title, fontsize=14, fontweight="bold")
    return save_figure(fig, path)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #

def save_object(obj: Any, file_path: str) -> str:
    """Pickle ``obj`` together with a small header so it can be validated on load."""
    directory = os.path.dirname(os.path.abspath(file_path))
    os.makedirs(directory, exist_ok=True)
    payload = {
        "__gqnn__": SAVE_FORMAT_VERSION,
        "class": type(obj).__name__,
        "object": obj,
    }
    with open(file_path, "wb") as f:
        pickle.dump(payload, f)
    return file_path


def load_payload(file_path: str) -> Any:
    """Load a file written by :func:`save_object` (or a legacy GQNN pickle).

    Only load files you trust: pickle files can execute code when loaded.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Model file not found: {file_path}")
    with open(file_path, "rb") as f:
        return pickle.load(f)


def load_object(file_path: str, expected_cls: type) -> Any | None:
    """Return the saved object if the file is in the current format, else ``None`` (legacy)."""
    payload = load_payload(file_path)
    if isinstance(payload, dict) and payload.get("__gqnn__"):
        obj = payload["object"]
        if not isinstance(obj, expected_cls):
            raise TypeError(
                f"{file_path} contains a {payload.get('class')} model, "
                f"not a {expected_cls.__name__}. Use {payload.get('class')}.load_model() instead."
            )
        return obj
    return None


class PersistableModel:
    """Mixin: drop live, unpicklable helpers (progress bars) when pickling."""

    _transient_attrs = ("_progress_bar",)

    def __getstate__(self):
        state = self.__dict__.copy()
        for attr in self._transient_attrs:
            if attr in state:
                state[attr] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
