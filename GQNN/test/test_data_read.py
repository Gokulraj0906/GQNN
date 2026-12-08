import sqlite3

import numpy as np
import pandas as pd
import pytest

from GQNN.data.dataset import Data_Read
from GQNN.data.pca import PCA
from GQNN.models.data_split import DataSplitter

FRAME = pd.DataFrame({"A": [1, 4, 7], "B": [2, 5, 8], "C": [3, 6, 9], "D": ["cat", "dog", "cat"]})


@pytest.fixture
def files(tmp_path):
    csv = tmp_path / "data.csv"
    FRAME.to_csv(csv, index=False)
    js = tmp_path / "data.json"
    FRAME.iloc[:2].to_json(js, orient="records")
    db = tmp_path / "data.db"
    with sqlite3.connect(db) as conn:
        FRAME.to_sql("t", conn, index=False)
    conn.close()
    return {"csv": str(csv), "json": str(js), "db": str(db), "dir": str(tmp_path)}


def test_read_csv_and_encode(files):
    df = Data_Read.Read_csv(files["csv"])
    assert len(df) == 3 and "D" in df.columns
    df = Data_Read.Read_csv(files["csv"], convert_strings=True)
    assert "D_dog" in df.columns and "D" not in df.columns


def test_read_csv_from_directory(files):
    assert len(Data_Read.Read_csv(files["dir"])) == 3


def test_read_json(files):
    assert len(Data_Read.Read_json(files["json"])) == 2


def test_read_sql(files):
    df = Data_Read.Read_sql("SELECT * FROM t", files["db"], convert_strings=True)
    assert len(df) == 3 and "D_dog" in df.columns


def test_read_excel(tmp_path):
    pytest.importorskip("openpyxl")
    path = tmp_path / "data.xlsx"
    FRAME.to_excel(path, index=False)
    assert len(Data_Read.Read_excel(str(path))) == 3


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        Data_Read.Read_csv("does/not/exist.csv")


def test_clean_data_removes_duplicates_and_fills_gaps():
    dirty = pd.DataFrame({"A": [1, 1, 2, None], "B": [2, 2, None, None]})
    cleaned = Data_Read.clean_data(dirty)
    assert len(cleaned) == 2  # one duplicate and one fully empty row removed
    assert not cleaned.isna().any().any()


def test_scale_data_with_explicit_frame():
    scaled = Data_Read.Scale_data(method="minmax", columns=["A", "B"], df=FRAME)
    assert scaled["A"].min() == pytest.approx(0.0) and scaled["A"].max() == pytest.approx(1.0)
    assert FRAME["A"].max() == 7  # input not modified
    with pytest.raises(ValueError):
        Data_Read.Scale_data(method="nope", df=FRAME)
    with pytest.raises(ValueError):
        Data_Read.Scale_data(columns=["D"], df=FRAME)


def test_convert_strings_with_explicit_frame():
    encoded = Data_Read.convert_strings_to_numeric(columns=["D"], df=FRAME)
    assert "D_dog" in encoded.columns
    with pytest.raises(ValueError):
        Data_Read.convert_strings_to_numeric(columns=["A"], df=FRAME)


def test_data_splitter():
    X, y = np.arange(20).reshape(10, 2), np.arange(10)
    X_train, X_test, y_train, y_test = DataSplitter(X, y, train_size=0.8, random_state=0).split()
    assert len(X_train) == 8 and len(X_test) == 2 and len(y_train) == 8
    with pytest.raises(ValueError):
        DataSplitter(X, y, train_size=1.0)


def test_pca_matches_variance():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 4)) * [5, 2, 1, 0.1]
    pca = PCA(2)
    Z = pca.fit_transform(X)
    assert Z.shape == (50, 2)
    ratio = pca.explained_variance_ratio()
    assert 0.9 < ratio.sum() < 1.0  # share of the *total* variance, not of the kept part
    with pytest.raises(ValueError):
        PCA(5).fit(X)
