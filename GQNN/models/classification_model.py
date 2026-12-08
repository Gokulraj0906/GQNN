"""
Quantum Machine Learning Classification Models
==============================================

Every classifier in this module follows the same, scikit-learn-like recipe::

    model = SomeClassifier(num_qubits_or_inputs)   # 1. create
    model.fit(X_train, y_train)                    # 2. train
    model.score(X_test, y_test)                    # 3. evaluate (accuracy)
    model.predict(X_new)                           # 4. use
    model.save_model("model.pkl")                  # 5. save
    SomeClassifier.load_model("model.pkl")         # 6. load later

Inputs may be NumPy arrays, lists or pandas objects. Labels may be any values
(``0/1``, ``-1/1``, ``"yes"/"no"`` …); predictions are returned in the same labels.

Classes:
    - QuantumClassifier_EstimatorQNN_CPU: binary classifier, EstimatorQNN + PyTorch training
    - QuantumClassifier_SamplerQNN_CPU:   SamplerQNN classifier (binary or multi-class)
    - VariationalQuantumClassifier_CPU:   Variational Quantum Classifier (VQC), binary or multi-class

Tip: the quickest way to use any of these is :class:`GQNN.QuantumModel`, which
also scales your data and fits the feature count to the number of qubits.
"""

import functools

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


def _set_trained_weights(trainable_model, weights) -> None:
    """Restore trained weights into a qiskit-machine-learning TrainableModel (legacy files)."""
    from scipy.optimize import OptimizeResult

    weights = np.asarray(weights, dtype=float)
    try:
        trainable_model.weights = weights  # older qiskit-machine-learning
    except AttributeError:
        pass
    # ``predict`` reads the weights from the fit result.
    trainable_model._fit_result = OptimizeResult(x=weights)


def _modulo_interpret(x: int, num_classes: int) -> int:
    """Map a measured bitstring (as int) to one of ``num_classes`` classes."""
    return int(x) % num_classes


# --------------------------------------------------------------------------- #
# EstimatorQNN + PyTorch
# --------------------------------------------------------------------------- #

class QuantumClassifier_EstimatorQNN_CPU(PersistableModel):
    """
    Binary quantum classifier: EstimatorQNN wrapped in a PyTorch module and trained
    with AdamW + early stopping.

    Args:
        num_qubits: Number of qubits; must equal the number of input features.
        maxiter: Kept for backwards compatibility (use ``epochs`` in :meth:`fit`).
        batch_size: Mini-batch size.
        lr: Learning rate.
        seed: Random seed for reproducible training.

    Attributes:
        classes_ (np.ndarray): The two labels seen during training.
        training_history (dict): ``{'losses': [...], 'epochs': [...]}``.
    """

    def __init__(self, num_qubits: int, maxiter: int = 50, batch_size: int = 32,
                 lr: float = 0.01, seed: int = 42):
        try:
            import torch
            from qiskit.primitives import StatevectorEstimator as Estimator
            from qiskit_machine_learning.connectors import TorchConnector
            from qiskit_machine_learning.neural_networks import EstimatorQNN
            from sklearn.preprocessing import MinMaxScaler
        except ImportError as e:
            raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

        if num_qubits <= 0:
            raise ValueError("num_qubits must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if lr <= 0:
            raise ValueError("lr must be positive")

        self.num_qubits = num_qubits
        self.maxiter = maxiter
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.classes_ = None
        self.training_history = {"losses": [], "epochs": []}

        torch.manual_seed(seed)
        self.qc, inputs, weights = qnn_circuit(num_qubits)
        self.estimator = Estimator(seed=seed)
        self.estimator_qnn = make_exact(EstimatorQNN(circuit=self.qc, estimator=self.estimator,
                                                     input_params=inputs, weight_params=weights))
        self.model = TorchConnector(self.estimator_qnn)
        # Quantum simulation runs on the CPU; keeping torch on the CPU avoids device mismatches.
        self.device = torch.device("cpu")
        self.model.to(self.device)
        # The ZZ feature map loses information on wide input ranges; [0, 1] works best.
        self.scaler = MinMaxScaler()
        self._initialize_parameters()
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.loss_fn = torch.nn.BCEWithLogitsLoss()

    def _initialize_parameters(self):
        import torch
        with torch.no_grad():
            for param in self.model.parameters():
                torch.nn.init.uniform_(param, -0.1, 0.1)

    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        return (y == self.classes_[1]).astype(np.float32)

    def fit(self, X, y, epochs: int = 20, patience: int = 5, verbose: bool = True,
            plot: bool = False):
        """
        Train the classifier.

        Args:
            X: Features, shape (n_samples, num_qubits).
            y: Labels with exactly two distinct values.
            epochs: Maximum number of passes over the data.
            patience: Stop after this many epochs without improvement.
            verbose: Show progress.
            plot: Save a loss curve to ``quantum_training_loss.png``.

        Returns:
            dict: Training history.
        """
        import torch
        from torch.utils.data import DataLoader, TensorDataset

        X = to_2d_array(X)
        y = to_1d_array(y)
        check_same_length(X, y)
        check_n_features(X, self.num_qubits, "num_qubits")
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError(
                f"This is a binary classifier; y must contain exactly 2 classes, found {len(classes)}. "
                "For more classes use VariationalQuantumClassifier_CPU or QSVC_CPU."
            )
        self.classes_ = classes

        X_scaled = self.scaler.fit_transform(X)
        dataset = TensorDataset(
            torch.tensor(X_scaled, dtype=torch.float32),
            torch.tensor(self._encode_labels(y)).view(-1, 1),
        )
        generator = torch.Generator().manual_seed(self.seed)
        dataloader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, generator=generator)

        if verbose:
            print(f"Training EstimatorQNN classifier on {len(X)} samples ({self.num_qubits} qubits)...")

        self.training_history = {"losses": [], "epochs": []}
        self.model.train()
        best_loss, wait = float("inf"), 0
        for epoch in range(epochs):
            epoch_loss = 0.0
            batches = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False) if verbose else dataloader
            for batch_X, batch_y in batches:
                self.optimizer.zero_grad()
                loss = self.loss_fn(self.model(batch_X), batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(dataloader)
            self.training_history["losses"].append(avg_loss)
            self.training_history["epochs"].append(epoch + 1)
            if verbose:
                print(f"Epoch {epoch + 1}/{epochs} - loss: {avg_loss:.6f}")

            if avg_loss < best_loss - 1e-6:
                best_loss, wait = avg_loss, 0
            else:
                wait += 1
                if wait >= patience:
                    if verbose:
                        print(f"Early stopping at epoch {epoch + 1}")
                    break

        if plot:
            self.plot_training_graph()
        return self.training_history

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities of shape (n_samples, 2), columns ordered as ``classes_``."""
        import torch

        if self.classes_ is None:
            raise RuntimeError("Model must be trained before making predictions. Call fit() first.")
        X = to_2d_array(X)
        check_n_features(X, self.num_qubits, "num_qubits")
        X_tensor = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        self.model.eval()
        with torch.no_grad():
            p1 = torch.sigmoid(self.model(X_tensor)).numpy().ravel()
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, return_probabilities: bool = False):
        """
        Predict labels.

        Returns:
            Predicted labels, or ``(labels, probability_of_second_class)`` when
            ``return_probabilities=True``.
        """
        proba = self.predict_proba(X)
        labels = self.classes_[(proba[:, 1] > 0.5).astype(int)]
        if return_probabilities:
            return labels, proba[:, 1]
        return labels

    def score(self, X, y) -> float:
        """Accuracy on (X, y)."""
        y = to_1d_array(y)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        return float(np.mean(predictions == y))

    def save_model(self, file_path: str = "quantum_classifier_estimator.pkl"):
        save_object(self, file_path)
        print(f"Model saved to {file_path}")

    @classmethod
    def load_model(cls, file_path: str = "quantum_classifier_estimator.pkl"):
        model = load_object(file_path, cls)
        if model is None:  # legacy (<= 1.6) file
            data = load_payload(file_path)
            model = cls(num_qubits=data["num_qubits"], batch_size=data["batch_size"], lr=data["lr"])
            model.model.load_state_dict(data["model_state_dict"])
            model.optimizer.load_state_dict(data["optimizer_state_dict"])
            model.scaler = data["scaler"]
            model.training_history = data.get("training_history", {"losses": [], "epochs": []})
            model.classes_ = np.array([0, 1])  # legacy models were trained on 0/1 labels
        print(f"Model loaded from {file_path}")
        return model

    def plot_training_graph(self, save_path: str = "quantum_training_loss.png"):
        if not self.training_history["losses"]:
            print("Nothing to plot yet: train the model first.")
            return None
        path = plot_curve(self.training_history["losses"], save_path,
                          "Quantum Classifier Training Progress", "Epoch", "Loss",
                          x=self.training_history["epochs"])
        print(f"Training graph saved to {path}")
        return path

    def print_model(self, file_path: str = "quantum_circuit_estimator.png"):
        path = draw_circuit(self.qc, file_path, "EstimatorQNN classifier circuit")
        print(f"Quantum circuit saved to {path}")
        print(f"Qubits: {self.num_qubits} | Depth: {self.qc.decompose().depth()} | "
              f"Parameters: {self.qc.num_parameters}")
        return path


# --------------------------------------------------------------------------- #
# qiskit-machine-learning based classifiers (shared logic)
# --------------------------------------------------------------------------- #

class _QiskitTrainableClassifier(PersistableModel):
    """Shared fit/predict/score/save/load for classifiers built on qiskit-ml TrainableModel."""

    _title = "Quantum classifier"
    _curve_file = "training_curve.png"

    def _trainable(self):  # pragma: no cover - overridden
        raise NotImplementedError

    def _callback_graph(self, weights, obj_func_eval: float):
        self.objective_func_vals.append(float(obj_func_eval))
        bar = getattr(self, "_progress_bar", None)
        if bar is not None:
            bar.set_postfix(objective=f"{obj_func_eval:.5f}")
            bar.update(1)

    def _prepare_labels(self, y: np.ndarray) -> np.ndarray:
        return y

    def _after_fit(self):
        pass

    def fit(self, X, y, verbose: bool = True, plot: bool = False):
        """
        Train the classifier.

        Args:
            X: Features, shape (n_samples, num_inputs).
            y: Class labels.
            verbose: Show a progress bar.
            plot: Save the objective curve as a PNG.

        Returns:
            np.ndarray: Trained weights.
        """
        X = to_2d_array(X)
        y = to_1d_array(y)
        check_same_length(X, y)
        check_n_features(X, self.num_inputs, "num_inputs")
        if len(np.unique(y)) < 2:
            raise ValueError("y must contain at least 2 different classes")
        y_fit = self._prepare_labels(y)

        self.objective_func_vals = []
        self._progress_bar = None
        if verbose:
            print(f"Training {self._title} on {len(X)} samples, {X.shape[1]} features, "
                  f"{len(np.unique(y))} classes...")
            self._progress_bar = tqdm(total=self.maxiter, desc="Training", unit="iter")
        try:
            reseed(getattr(self, "seed", None))
            self._trainable().fit(X, y_fit)
        finally:
            if self._progress_bar is not None:
                self._progress_bar.close()
            self._progress_bar = None

        self.weights = self._trainable().weights
        self._after_fit()
        if verbose and self.objective_func_vals:
            print(f"Training completed! Final objective: {self.objective_func_vals[-1]:.6f}")
        if plot:
            self.plot_training_curve()
        return self.weights

    def _check_trained(self):
        if self.weights is None:
            raise RuntimeError("Model must be trained before use. Call fit() first.")

    def predict(self, X) -> np.ndarray:
        """Predict class labels."""
        self._check_trained()
        X = to_2d_array(X)
        check_n_features(X, self.num_inputs, "num_inputs")
        return self._decode_predictions(self._trainable().predict(X))

    def _decode_predictions(self, predictions):
        return np.asarray(predictions)

    def score(self, X, y) -> float:
        """Accuracy on (X, y)."""
        y = to_1d_array(y)
        predictions = self.predict(X)
        check_same_length(predictions, y)
        return float(np.mean(predictions == y))

    def save_model(self, file_path: str):
        self._check_trained()
        save_object(self, file_path)
        print(f"Model saved to {file_path}")

    def plot_training_curve(self, save_path: str = None):
        if not self.objective_func_vals:
            print("Nothing to plot yet: train the model first.")
            return None
        path = plot_curve(self.objective_func_vals, save_path or self._curve_file,
                          f"{self._title} training progress")
        print(f"Training curve saved to {path}")
        return path

    # Backwards-compatible private name
    _plot_training_curve = plot_training_curve


class QuantumClassifier_SamplerQNN_CPU(_QiskitTrainableClassifier):
    """
    Quantum classifier using SamplerQNN, trained with COBYLA.

    For two classes the measured bitstring is interpreted by its parity; for more
    classes it is mapped with ``bitstring % output_shape``.

    Args:
        num_inputs: Number of input features (= qubits).
        output_shape: Number of classes. Defaults to 2.
        ansatz_reps: Repetitions of the RealAmplitudes ansatz.
        maxiter: Maximum optimizer iterations.
    """

    _title = "SamplerQNN classifier"
    _curve_file = "sampler_training_curve.png"

    def __init__(self, num_inputs: int, output_shape: int = 2, ansatz_reps: int = 1, maxiter: int = 30,
                 seed: int = 42):
        try:
            from qiskit.primitives import StatevectorSampler
            from qiskit_machine_learning.algorithms.classifiers import NeuralNetworkClassifier
            from qiskit_machine_learning.neural_networks import SamplerQNN
            from qiskit_machine_learning.optimizers import COBYLA
        except ImportError as e:
            raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

        if num_inputs <= 0:
            raise ValueError("num_inputs must be positive")
        if output_shape < 2:
            raise ValueError("output_shape (number of classes) must be at least 2")
        if output_shape > 2 ** num_inputs:
            raise ValueError(f"{num_inputs} qubits can distinguish at most {2 ** num_inputs} classes")
        if ansatz_reps <= 0:
            raise ValueError("ansatz_reps must be positive")
        if maxiter <= 0:
            raise ValueError("maxiter must be positive")

        self.num_inputs = num_inputs
        self.output_shape = output_shape
        self.ansatz_reps = ansatz_reps
        self.maxiter = maxiter
        self.objective_func_vals = []
        self.weights = None
        self._progress_bar = None

        interpret = self.parity if output_shape == 2 else functools.partial(
            _modulo_interpret, num_classes=output_shape)
        self.seed = seed
        self.sampler = StatevectorSampler(seed=seed)  # seeded: reproducible results
        self.qnn_circuit, inputs, weights = qnn_circuit(num_inputs, real_amplitudes(num_inputs, reps=ansatz_reps))
        self.qnn = SamplerQNN(
            circuit=self.qnn_circuit,
            input_params=inputs,
            weight_params=weights,
            interpret=interpret,
            output_shape=output_shape,
            sampler=self.sampler,
        )
        self.classifier = NeuralNetworkClassifier(
            neural_network=self.qnn,
            optimizer=COBYLA(maxiter=maxiter),
            one_hot=False,
            callback=self._callback_graph,
        )
        self.classes_ = None

    def _trainable(self):
        return self.classifier

    @staticmethod
    def parity(x: int) -> int:
        """Parity of the number of 1-bits in ``x`` (0 = even, 1 = odd)."""
        return "{:b}".format(int(x)).count("1") % 2

    def _prepare_labels(self, y):
        classes = np.unique(y)
        if len(classes) > self.output_shape:
            raise ValueError(
                f"y has {len(classes)} classes but the model was created with output_shape={self.output_shape}"
            )
        self.classes_ = classes
        return np.searchsorted(classes, y)

    def _decode_predictions(self, predictions):
        predictions = np.asarray(predictions).astype(int).ravel()
        if self.classes_ is None:
            return predictions
        predictions = np.clip(predictions, 0, len(self.classes_) - 1)
        return self.classes_[predictions]

    def save_model(self, file_path: str = "quantum_classifier_sampler.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "quantum_classifier_sampler.pkl"):
        model = load_object(file_path, cls)
        if model is None:  # legacy (<= 1.6) file
            data = load_payload(file_path)
            model = cls(num_inputs=data["num_inputs"], output_shape=data["output_shape"],
                        ansatz_reps=data["ansatz_reps"], maxiter=data["maxiter"])
            model.weights = np.asarray(data["weights"])
            model.objective_func_vals = data.get("objective_func_vals", [])
            _set_trained_weights(model.classifier, model.weights)
        print(f"Model loaded from {file_path}")
        return model

    def print_model(self, file_name: str = "quantum_circuit_sampler.png"):
        path = draw_circuit(self.qnn_circuit, file_name, "SamplerQNN classifier circuit")
        print(f"Circuit image saved as {path}")
        print(f"Qubits: {self.num_inputs} | Parameters: {self.qnn_circuit.num_parameters} | "
              f"Ansatz reps: {self.ansatz_reps}")
        return path


class VariationalQuantumClassifier_CPU(_QiskitTrainableClassifier):
    """
    Variational Quantum Classifier (ZZFeatureMap + RealAmplitudes, COBYLA).
    Supports binary and multi-class problems with any label values.

    Args:
        num_inputs: Number of input features (= qubits).
        maxiter: Maximum optimizer iterations.
        ansatz_reps: Repetitions of the RealAmplitudes ansatz.
    """

    _title = "Variational quantum classifier"
    _curve_file = "vqc_training_curve.png"

    def __init__(self, num_inputs: int = 2, maxiter: int = 30, ansatz_reps: int = 1, seed: int = 42):
        try:
            from qiskit.primitives import StatevectorSampler
            import qiskit_machine_learning.algorithms.classifiers  # noqa: F401  (fail early if missing)
        except ImportError as e:
            raise ImportError(f"Required package not found: {e}. Run: pip install --upgrade GQNN") from e

        if num_inputs <= 0:
            raise ValueError("num_inputs must be positive")
        if maxiter <= 0:
            raise ValueError("maxiter must be positive")

        self.num_inputs = num_inputs
        self.maxiter = maxiter
        self.ansatz_reps = ansatz_reps
        self.objective_func_vals = []
        self.weights = None
        self._progress_bar = None

        self.feature_map = zz_feature_map(num_inputs, reps=2)
        self.ansatz = real_amplitudes(num_inputs, reps=ansatz_reps)
        self.seed = seed
        self.sampler = StatevectorSampler(seed=seed)  # seeded: reproducible results
        self._build_vqc(num_classes=2)

    def _build_vqc(self, num_classes: int):
        """(Re)create the VQC for ``num_classes`` classes.

        qiskit-machine-learning's VQC keeps a 2-class ``x % 2`` mapping when it is created
        without ``output_shape``, so a third class could never be predicted. Building it with
        the real class count (and a picklable mapping, so the model can be saved) fixes both.
        """
        from qiskit_machine_learning.algorithms.classifiers import VQC
        from qiskit_machine_learning.optimizers import COBYLA

        if num_classes > 2 ** self.num_inputs:
            raise ValueError(f"{self.num_inputs} qubits can distinguish at most {2 ** self.num_inputs} classes")
        self._num_classes_built = num_classes
        self.vqc = VQC(
            feature_map=self.feature_map,
            ansatz=self.ansatz,
            loss="cross_entropy",
            optimizer=COBYLA(maxiter=self.maxiter),
            callback=self._callback_graph,
            sampler=self.sampler,
            output_shape=num_classes,
            interpret=functools.partial(_modulo_interpret, num_classes=num_classes),
        )

    def _prepare_labels(self, y):
        num_classes = len(np.unique(y))
        if num_classes != self._num_classes_built:
            self._build_vqc(num_classes)
        return y

    def _trainable(self):
        return self.vqc

    def save_model(self, file_path: str = "variational_quantum_classifier.pkl"):
        super().save_model(file_path)

    @classmethod
    def load_model(cls, file_path: str = "variational_quantum_classifier.pkl"):
        model = load_object(file_path, cls)
        if model is None:
            raise RuntimeError(
                f"{file_path} was saved by GQNN <= 1.6, which did not store everything a VQC needs "
                "to predict. Please retrain the model and save it again."
            )
        print(f"Model loaded from {file_path}")
        return model

    def print_model(self, file_name: str = "variational_quantum_circuit.png"):
        path = draw_circuit(self.feature_map.compose(self.ansatz), file_name,
                            "VQC circuit (feature map + ansatz)")
        print(f"Circuit diagram saved as {path}")
        print(f"Qubits: {self.num_inputs} | Trainable parameters: {self.ansatz.num_parameters}")
        return path
