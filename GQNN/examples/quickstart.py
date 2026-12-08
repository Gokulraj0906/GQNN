"""
GQNN quick start: train, evaluate, save and reuse quantum models in a few lines.

Run:  python GQNN/examples/quickstart.py
"""

import pandas as pd

from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split

from GQNN import QuantumModel, train_from_csv

# --------------------------------------------------------------------------- #
# 1. Classification: 4 features, 3 classes -> quantum kernel SVM on 4 qubits
# --------------------------------------------------------------------------- #
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)

clf = QuantumModel(max_qubits=4)
clf.fit(X_train, y_train)
print("Iris metrics:", clf.evaluate(X_test, y_test))
print("Model:", clf.summary())

clf.save("iris_quantum_model.pkl")
reloaded = QuantumModel.load("iris_quantum_model.pkl")
print("Predictions from the reloaded model:", reloaded.predict(X_test[:5]))

# --------------------------------------------------------------------------- #
# 2. Regression: 10 features compressed to 3 qubits with PCA, predictions in original units
# --------------------------------------------------------------------------- #
X, y = load_diabetes(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X[:200], y[:200], test_size=0.25, random_state=0)

reg = QuantumModel(task="regression", max_qubits=3)
reg.fit(X_train, y_train)
print("Diabetes metrics:", reg.evaluate(X_test, y_test))

# --------------------------------------------------------------------------- #
# 3. Straight from a CSV file (text columns are encoded automatically)
# --------------------------------------------------------------------------- #
#    Write a CSV with text labels and a row-ID column, then train on it in one call.
iris = load_iris(as_frame=True)
flowers = iris.frame.drop(columns="target")
flowers["species"] = iris.target_names[iris.target]
flowers.insert(0, "id", range(len(flowers)))
flowers.to_csv("flowers.csv", index=False)

model, metrics = train_from_csv("flowers.csv", target="species", drop_columns=["id"], max_qubits=4)
new_flower = pd.DataFrame([{"sepal length (cm)": 6.3, "sepal width (cm)": 3.3,
                            "petal length (cm)": 6.0, "petal width (cm)": 2.5}])
print("Predicted species:", model.predict(new_flower)[0])

# --------------------------------------------------------------------------- #
# 4. Try another algorithm: just change one argument
# --------------------------------------------------------------------------- #
print(QuantumModel.algorithms("classification"))
X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
vqc = QuantumModel(algorithm="vqc", max_qubits=2, iterations=80).fit(X_train, y_train)
print("VQC accuracy on iris:", vqc.score(X_test, y_test))
