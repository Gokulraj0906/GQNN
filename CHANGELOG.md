# 🧠 GQNN – Changelog  
_All notable changes to this project will be documented in this file._

## [1.7.0] - Unreleased
A stability release: every model now installs, trains, saves and loads reliably on current
Qiskit (1.x and 2.x), gives the same result for the same seed, and is easier to use.

### Added
- **`QuantumModel`**: one estimator for every algorithm (`qsvc`, `vqc`, `sampler_qnn`, `estimator_qnn`, `qnn`,
  `qsvr`, `vqr`). It detects the task, one-hot encodes text columns, scales features, compresses extra
  features with PCA to fit `max_qubits`, maps any label type, rescales regression targets, and saves
  everything to one file (`save` / `load`).
- **Automatic restarts** for variational algorithms (`restarts`, default 3): the run with the lowest
  training loss is kept. VQC on iris improved from 0.38 to 0.82 accuracy.
- **`train_from_csv(path, target, drop_columns=...)`**: train and evaluate straight from a CSV file.
- **`evaluate_model` / `Validation`**: standard metrics for any model (the old `Validation` class was an empty stub).
- `predict_proba` for the EstimatorQNN classifier and the layer-based QNN; `seed` on every model.
- Multi-class support for `QuantumClassifier_SamplerQNN_CPU` (`output_shape > 2`).
- `GQNN/examples/quickstart.py`, a real pytest suite (`pip install -e ".[test]"`, then `pytest`), and optional extras
  `GQNN[ibm]`, `GQNN[excel]`, `GQNN[test]`.

### Fixed
- **Installation:** removed the dependency `qiskit-quantum-kernel`, which does not exist on PyPI and made
  `pip install` from source fail. Also removed the unused `qiskit-algorithms`. `python_requires` is now
  `>=3.9` (the old `<=3.13` excluded 3.13.1 and later).
- **Qiskit-machine-learning 0.9:** `QNNCircuit` was removed upstream, so the EstimatorQNN and SamplerQNN models
  could not be created. They now use a version-safe circuit builder.
- **Loading models:** `load_model` crashed for SamplerQNN, VQC and both regressors (`weights` is read-only
  in qiskit-machine-learning). Models are now saved whole and load ready to predict. Files from 1.6 still
  load where they contain enough information.
- **Multi-class VQC never predicted a third class** (qiskit-ml kept a 2-class mapping). It is rebuilt with the
  real class count.
- **Reproducibility:** QSVC/QSVR used a shot-sampled kernel, so predictions changed from call to call; they now
  use an exact statevector kernel (deterministic and much faster). EstimatorQNN models use exact
  expectation values, samplers are seeded, and initial weights no longer depend on whatever ran earlier
  in the process.
- **Layer-based QNN** (`QuantumNeuralNetwork_Basic_CPU`):
  - Training barely moved, because COBYLA ran 1 step per epoch; it now takes real optimisation steps,
    and `learning_rate` / `lr_schedule` control the step size.
  - Cross-entropy loss received values in [-1, 1]; they are now mapped to probabilities.
  - `EarlyStopping(restore_best_weights=True)` never restored weights; it does now.
  - `ModelCheckpoint` never saved anything; it does now.
  - `load_model` returned a dict; it now returns a ready-to-use network.
  - `save_model("name")` without `.pkl` overwrote the model with its JSON metadata.
  - Two layers with the same name, or two encoding layers, crashed the circuit build.
  - All samples are now simulated in one batched call (about 11x faster); `shots=None` gives exact results.
    The full `qnn_testing.py` example now runs in 90 s instead of more than 15 minutes.
- **Data:** `Data_Read` crashed on pandas ≥ 2.2 (`fillna(method=...)`); helpers crashed before a file was
  read; integer and bool columns were rejected by `Scale_data`; `PCA.explained_variance_ratio` always summed
  to 1; `DataSplitter` crashed on Linux without `fireducks` and on Python < 3.10; `FeatureSelector`
  required a DataFrame.
- Importing GQNN no longer prints platform banners, configures the root logger, silences all `UserWarning`s,
  or switches the matplotlib backend.

### Changed
- `import GQNN` is lazy and instant; Qiskit and PyTorch load only when a model is used.
- Every model accepts NumPy arrays, lists or pandas objects and labels of any type, and checks that the number
  of features matches the number of qubits, with an actionable error message.
- Training plots are now opt-in (`fit(..., plot=True)`) instead of always writing PNG files to the working directory.
- `QuantumClassifier_EstimatorQNN_CPU` runs on the CPU (quantum simulation is CPU-only), its default `lr` is 0.01,
  and it scales inputs to [0, 1] internally instead of standardising them. On the example data, accuracy rose from 0.50 to 0.78.
- Examples use the recommended preprocessing: features in [0, 1], `feature_map_reps=1` for QSVC/QSVR, and scaled
  regression targets. QSVC example accuracy went from 0.42 to 0.96, and QSVR R² from -0.01 to 0.94.
- Package metadata: SPDX license `GPL-3.0-only` (it matches `LICENSE`; the old metadata said MIT), dependency version ranges.

### Upgrade notes
- `QuantumNeuralNetwork_Basic_CPU.load_model()` returns the network. `model['parameters']`-style access still
  works but is deprecated.
- VQC models saved with 1.6 cannot be loaded (that format did not contain enough information); retrain and save again.

---

## [1.6.0] - 2025-10-13
### Added
- `QuantumNeuralNetwork_Basic_CPU` (`GQNN/models/qnn.py`): a Keras-style network built from layers
  (`EncodingLayer`, `VariationalLayer`, `MeasurementLayer`), with `MSELoss`, `CrossEntropyLoss`, `HingeLoss`
  and the `EarlyStopping` and `ModelCheckpoint` callbacks.
- `GQNN/examples/qnn_testing.py`, with examples for the layer-based network.
- Python 3.13 support (`python_requires='>=3.7, <=3.13'`).

### Changed
- README rewritten to cover QSVC, QSVR and the layer-based QNN.
- New dependencies: `qiskit_aer`, and `qiskit-quantum-kernel`. The second package does not exist on PyPI,
  which broke installation from source (fixed in 1.7.0).

---

## [1.5.6] - 2025-10-01
### Changed
- Package metadata: `license='GPL-3.0 license'`. The version number in `setup.py` stayed at 1.5.5.

---

## [1.5.5] - 2025-10-01
### Added
- Quantum kernel SVMs: `QSVC_CPU` (classification) and `QSVR_CPU` (regression) in `GQNN/models/qsvm.py`,
  with the example `GQNN/examples/svm_testing.py`.

### Changed
- License changed from MIT to GPL-3.0 (`LICENSE`).
- Reworked the regression models `QuantumRegressor_EstimatorQNN_CPU` and `QuantumRegressor_VQR_CPU`.
- New dependency `qiskit-algorithms`.
- Removed old examples (`sample.py`, `save&load.py`). The PyPI publishing workflow was updated.

### Fixed
- Classification bugs (commit f7a8c3a).
- Deployment to PyPI.

---

## [1.5.0] - 2025-06-11
No release tag. This is the version in `setup.py` from commit c5f2e8e.

### Changed
- Rewrote the classification models, mainly `VariationalQuantumClassifier_CPU`, and started reworking
  the regression models.
- New examples: `classification_testing.py` and `regresssion_testing.py`.

---

## [1.4.4] - 2025-03-24
### Changed
- `QuantumClassifier_EstimatorQNN_CPU`:
  - Trains in mini-batches with the AdamW optimizer.
  - Clips gradients and stops early (`patience`).
  - Shows a tqdm progress bar.
  - New options `batch_size` and `lr`.
- More save and load examples (`save&load.py`).
- `python_requires` set to `>=3.7, <=3.11`. A later commit (e0d8f0d), still at version 1.4.4, raised the limit to `<=3.12`.

### Fixed
- Assorted bugs in the classification models.

---

## [1.1.1] - 2025-03-14
### Fixed
- Data cleaning in `Data_Read`. It now:
  - removes duplicate rows,
  - drops rows where every value is missing,
  - forward-fills and back-fills the remaining gaps.

### Changed
- `Read_csv` and `Read_excel` take `convert_strings`.
- Simplified the classification and regression models and `DataSplitter`.
- New dependency `torch`.
- New example `new_exp.py`.

---

## [1.0.1] - 2025-03-01
### Added
- GitHub Actions workflow that publishes to PyPI.
- `save&load.py` example.
- Download count and badges in the README.

### Fixed
- Packaging problems that blocked the PyPI deployment.

---

## [1.0.0] - 2025-02-27
First version in this repository.

### Added
- Classifiers:
  - `QuantumClassifier_EstimatorQNN_CPU`
  - `QuantumClassifier_SamplerQNN_CPU`
  - `VariationalQuantumClassifier_CPU`
- Regressors:
  - `QuantumRegressor_EstimatorQNN_CPU`
  - `QuantumRegressor_VQR_CPU`
- Data tools:
  - `Data_Read` (loading and cleaning data)
  - `PCA`
  - `FeatureSelector` (RFE)
  - `DataSplitter`
- Examples, and tests for data loading.

---

## [0.1.1] - 2025-01-13
Released before this repository's history begins. Taken from the original changelog.

### Fixed
- Bugs in the `predict` method.
- Missing `@staticmethod` on `_callback_graph`.

### Improved
- `fit()` handles missing weights gracefully.
- Updated the `utils` module.

---

## [0.1.0] - 2025-01-10
Released before this repository's history begins. Taken from the original changelog.

- Initial release with core functionality.

---

🔮 *Upcoming (v1.8.0)* — Retrieval-Augmented Generation (RAG) support and Quantum-Context hybrid reasoning.
