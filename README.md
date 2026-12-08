# GQNN: A Python Package for Quantum Neural Networks
[![Publish Python Package](https://github.com/Gokulraj0906/GQNN/actions/workflows/pypi-publish.yml/badge.svg)](https://github.com/Gokulraj0906/GQNN/actions/workflows/pypi-publish.yml)
![Status](https://img.shields.io/badge/GQNN-Under%20Development-orange?style=for-the-badge&logo=github)
[![PyPI Downloads](https://static.pepy.tech/badge/gqnn/week)](https://pepy.tech/projects/gqnn)
[![PyPI Downloads](https://static.pepy.tech/badge/gqnn/month)](https://pepy.tech/projects/gqnn)
[![PyPI Downloads](https://static.pepy.tech/badge/gqnn)](https://pepy.tech/projects/gqnn)
![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![Contributions welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)
![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)
![GitHub last commit](https://img.shields.io/github/last-commit/Gokulraj0906/GQNN)
![GitHub Repo stars](https://img.shields.io/github/stars/Gokulraj0906/GQNN?style=social)

GQNN is a pioneering Python library designed for research and experimentation with Quantum Neural Networks (QNNs). By integrating principles of quantum computing with classical neural network architectures, GQNN enables researchers to explore hybrid models that leverage the computational advantages of quantum systems. This library was developed by **GokulRaj S** as part of his research on Customized Quantum Neural Networks.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Quick Start: a quantum model in 3 steps](#quick-start-a-quantum-model-in-3-steps)
4. [Which algorithm should I use?](#which-algorithm-should-i-use)
5. [Build an application in 5 steps](#build-an-application-in-5-steps)
6. [Full control: the individual models](#full-control-the-individual-models)
7. [Build your own QNN layer by layer](#build-your-own-qnn-layer-by-layer)
8. [Data tools](#data-tools)
9. [Tips for good results](#tips-for-good-results)
10. [Documentation](#documentation)
11. [Contribution](#contribution)
12. [License](#license)
13. [Contact](#contact)

---

## Introduction

Quantum Neural Networks (QNNs) combine quantum circuits with machine learning. **GQNN** lets you
train them with the same few calls you already know from scikit-learn:

- `QuantumModel`: one class for every algorithm. It scales your data, fits the number of features
  to the number of qubits, handles any label type and saves everything to one file.
- Quantum SVMs, variational classifiers and regressors, and SamplerQNN/EstimatorQNN models, all built on Qiskit.
- A Keras-style, layer-by-layer QNN builder with callbacks, early stopping and cross-validation.
- Data helpers to read, clean, encode, scale, split and reduce (PCA, RFE) your datasets.

Every model follows the same recipe: **create, `fit`, `score`/`predict`, then save and load**.

---

## Installation

Requires **Python 3.9 – 3.13**.

```bash
pip install --upgrade pip
pip install GQNN
```

Optional extras:

```bash
pip install "GQNN[excel]"   # read .xlsx files
pip install "GQNN[ibm]"     # run on IBM Quantum hardware (qiskit-ibm-runtime)
pip install "GQNN[test]"    # run the test-suite
```

From source:

```bash
git clone https://github.com/gokulraj0906/GQNN.git
cd GQNN
pip install -e ".[test]"
pytest
```

---

## Quick Start: a quantum model in 3 steps

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from GQNN import QuantumModel

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

model = QuantumModel(max_qubits=4)        # 1. create: task and algorithm are chosen for you
model.fit(X_train, y_train)               # 2. train
print(model.evaluate(X_test, y_test))     # 3. evaluate -> {'accuracy': ..., 'precision': ..., ...}
```

Then use it:

```python
model.predict(X_test[:5])                 # predictions in your original labels
model.save("iris_model.pkl")              # preprocessing + model in one file
model = QuantumModel.load("iris_model.pkl")
```

**Straight from a CSV file**, in one line:

```python
from GQNN import train_from_csv

model, metrics = train_from_csv("flowers.csv", target="species", drop_columns=["id"])
model.predict(new_rows_dataframe)
```

Put the column to predict in `target`, and list columns that carry no information (such as row IDs) in `drop_columns`.

`QuantumModel` takes care of the fiddly parts:

| You give it | It does |
|---|---|
| A NumPy array, list or pandas DataFrame (text columns allowed) | One-hot encodes text and scales features to the range the quantum encoding works best with |
| More features than `max_qubits` | Compresses them with PCA and reports how much variance is kept |
| Labels such as `"spam"/"ham"` or `-1/1` | Maps them internally and returns predictions in the same labels |
| Regression targets in any units | Scales them for the circuit and converts predictions back |

---

## Which algorithm should I use?

```python
from GQNN import QuantumModel
QuantumModel.algorithms()      # lists every algorithm with a one-line description
```

| Task | `algorithm=` | When to use it |
|---|---|---|
| classification | `"qsvc"` *(default)* | Quantum-kernel SVM. Trains in one step and gives the most reliable results. Best for up to a few hundred samples. |
| classification | `"vqc"` | Variational quantum classifier. Handles multiple classes and larger datasets. |
| classification | `"sampler_qnn"` | SamplerQNN classifier, multi-class. |
| classification | `"estimator_qnn"` | EstimatorQNN trained with PyTorch, 2 classes only. |
| classification | `"qnn"` | GQNN's own layer-based QNN, 2 classes only. |
| regression | `"qsvr"` *(default)* | Quantum-kernel SVR. Trains in one step, most reliable. |
| regression | `"vqr"` | Variational quantum regressor. |
| regression | `"estimator_qnn"` | EstimatorQNN regressor. |

```python
model = QuantumModel(task="classification", algorithm="vqc", max_qubits=4, iterations=100)
```

With `algorithm="auto"`, datasets of more than 1,000 samples switch to `vqc`/`vqr`, because a
kernel's cost grows with the square of the number of samples.

Variational circuits (every algorithm except `qsvc`/`qsvr`) can get stuck in a poor local minimum
depending on their random starting point. `QuantumModel` therefore trains them `restarts=3` times from
different seeds and keeps the run with the lowest training loss. This makes results much more reliable
(VQC on iris: 0.38 → 0.82 accuracy) at roughly 3x the training time. Pass `restarts=1` for speed.
The same `seed` always gives the same model.

---

## Build an application in 5 steps

**1. Load and clean your data**

```python
from GQNN.data.dataset import Data_Read
df = Data_Read.Read_csv("customers.csv")            # removes duplicate rows, fills gaps
```

**2. Choose the target column and split**

```python
from GQNN.models import DataSplitter
X, y = df.drop(columns=["churn"]), df["churn"]
X_train, X_test, y_train, y_test = DataSplitter(X, y, train_size=0.8, random_state=42, stratify=True).split()
```

**3. Train and check**

```python
from GQNN import QuantumModel
model = QuantumModel(max_qubits=4).fit(X_train, y_train)
print(model.evaluate(X_test, y_test))
print(model.summary())
```

**4. Save**

```python
model.save("churn_model.pkl")
```

**5. Use it in your app** (a script, notebook, Flask/FastAPI endpoint and so on)

```python
import pandas as pd
from GQNN import QuantumModel

model = QuantumModel.load("churn_model.pkl")       # load once at startup

def predict_churn(customer: dict):
    return model.predict(pd.DataFrame([customer]))[0]
```

> Only load model files you trust: they are Python pickles.

---

## Full control: the individual models

All models share the same methods: `fit`, `predict`, `score`, `save_model`, `load_model`,
`print_model` (saves a circuit diagram). They accept NumPy arrays, lists or pandas objects and labels of any type.
The number of features must equal the number of qubits.

```python
from GQNN.models import QSVC_CPU, VariationalQuantumClassifier_CPU, QuantumRegressor_VQR_CPU

clf = QSVC_CPU(num_qubits=2).fit(X_train, y_train)
print("accuracy:", clf.score(X_test, y_test))
clf.save_model("qsvc.pkl")
clf = QSVC_CPU.load_model("qsvc.pkl")

vqc = VariationalQuantumClassifier_CPU(num_inputs=2, maxiter=50)
vqc.fit(X_train, y_train, plot=True)        # plot=True saves the training curve as a PNG

reg = QuantumRegressor_VQR_CPU(num_qubits=2, maxiter=50)
reg.fit(X_train_scaled, y_train_scaled)     # scale y to about [-1, 1] for raw regressors
print("R2:", reg.score(X_test_scaled, y_test_scaled))
```

| Module | Classes |
|---|---|
| `GQNN.models.qsvm` | `QSVC_CPU`, `QSVR_CPU` |
| `GQNN.models.classification_model` | `VariationalQuantumClassifier_CPU`, `QuantumClassifier_SamplerQNN_CPU`, `QuantumClassifier_EstimatorQNN_CPU` |
| `GQNN.models.regression_model` | `QuantumRegressor_VQR_CPU`, `QuantumRegressor_EstimatorQNN_CPU` |
| `GQNN.models.qnn` | `QuantumNeuralNetwork_Basic_CPU`, `EncodingLayer`, `VariationalLayer`, `MeasurementLayer`, `EarlyStopping`, `ModelCheckpoint` |

Runnable examples: [`GQNN/examples`](GQNN/examples). Start with `quickstart.py`.

---

## Build your own QNN layer by layer

```python
from GQNN.models.qnn import (QuantumNeuralNetwork_Basic_CPU, EncodingLayer,
                             VariationalLayer, MeasurementLayer, EarlyStopping)

qnn = QuantumNeuralNetwork_Basic_CPU(n_qubits=2, shots=None)     # shots=None -> exact, deterministic
qnn.add(EncodingLayer(2, encoding_type="angle"))                 # angle | amplitude | basis | iqp
qnn.add(VariationalLayer(2, n_layers=2, entanglement="linear"))  # linear | full | circular | sca | none
qnn.add(MeasurementLayer(2, observable="Z"))
qnn.compile(loss="mse", regularization={"l2": 0.001})           # mse | cross_entropy | hinge
qnn.summary()

qnn.fit(X_train, y_train, epochs=30, callbacks=[EarlyStopping(patience=5)], plot=True)
print("accuracy:", qnn.evaluate(X_test, y_test))
qnn.save_model("my_qnn.pkl")
qnn = QuantumNeuralNetwork_Basic_CPU.load_model("my_qnn.pkl")   # ready to predict
```

---

## Data tools

```python
from GQNN.data.dataset import Data_Read
from GQNN.data.pca import PCA
from GQNN.data.rfe import FeatureSelector
from GQNN.validation import evaluate_model

df = Data_Read.Read_csv("data.csv")                    # also Read_excel, Read_json, Read_sql
df = Data_Read.convert_strings_to_numeric()            # one-hot encode text columns
df = Data_Read.Scale_data(method="minmax")             # minmax | zscale | robust
X_small = PCA(n_components=4).fit_transform(X)         # fewer features -> fewer qubits

from sklearn.ensemble import RandomForestClassifier
X_best = FeatureSelector(RandomForestClassifier(), task="classification").fit_transform(X_df, y)

evaluate_model(any_trained_model, X_test, y_test)      # accuracy/precision/recall/f1 or r2/mse/rmse/mae
```

---

## Tips for good results

- **Start with `QuantumModel()`.** It picks sensible defaults. Switch algorithms only when you need to.
- **Keep the qubit count small (2–6).** Simulation cost doubles with every extra qubit; use `max_qubits` or PCA.
- **Keep kernel models (QSVC/QSVR) to at most a few hundred training samples.** Their cost grows with n².
- **Scale your data** when you use the individual models directly: features to [0, 1] for QSVC/QSVR/VQC/VQR (wider ranges make the quantum kernel lose information), [0, π] for the layer-based QNN's angle encoding, and regression targets to about [-1, 1]. For QSVC/QSVR, `feature_map_reps=1` usually scores best.
- **Use a fixed `seed`** (all models accept one) for reproducible experiments.
- To see training details, pass `verbose=True` (the default), or `plot=True` to save training curves.

---

## Documentation

- **Documentation**: [GQNN Documentation](https://www.gokulraj.tech/GQNN/docs)
- **Examples**: [`GQNN/examples`](GQNN/examples)
- **Changelog**: [CHANGELOG.md](CHANGELOG.md)

---

## Contribution

We welcome contributions to make GQNN better! Here's how you can contribute:

1. **Fork the Repository**: Click the "Fork" button on the GitHub page.
2. **Clone Your Fork**:
    ```bash
    git clone https://github.com/gokulraj0906/GQNN.git
    ```
3. **Create a New Branch**:
    ```bash
    git checkout -b feature-name
    ```
4. **Make Your Changes**: Implement your feature or bug fix.
5. **Push Changes**:
    ```bash
    git push origin feature-name
    ```
6. **Submit a Pull Request**: Open a pull request with a detailed description of your changes.

---

## License

GQNN is licensed under the  GPL-3.0 License. See the [LICENSE](LICENSE) file for full details.

---

## Acknowledgements

- This package is a result of research work by **GokulRaj S**.
- Special thanks to the open-source community and the developers of foundational quantum computing tools.
- Inspired by emerging trends in Quantum Machine Learning.

---

## Contact

For queries, feedback, or collaboration opportunities, please reach out:

**Author**: GokulRaj S  
**Email**: gokulsenthil0906@gmail.com  
**GitHub**: [gokulraj0906](https://github.com/gokulraj0906)  
**LinkedIn**: [Gokul Raj](https://www.linkedin.com/in/gokulraj0906)

---

Happy Quantum Computing! 🚀
