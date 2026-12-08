"""
Dataset loading and preprocessing.

Typical use::

    from GQNN.data.dataset import Data_Read

    df = Data_Read.Read_csv("data.csv")              # read + clean
    df = Data_Read.convert_strings_to_numeric()      # one-hot encode text columns
    df = Data_Read.Scale_data(method="minmax")       # scale numeric columns

Every helper also accepts an explicit DataFrame (``df=...``), so you can use them on
any data without reading a file first.
"""

from __future__ import annotations

import os
from typing import List, Optional

import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def _text_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if not is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


class Data_Read:
    """
    Read, clean, encode and scale tabular datasets (CSV, Excel, JSON, SQL).

    The most recently read DataFrame is kept in ``Data_Read.df`` so the helpers can be
    chained without passing it around.
    """

    df: Optional[pd.DataFrame] = None
    data_path: Optional[str] = None
    pd = pd  # kept for backwards compatibility

    def __init__(self):
        self.data_path = None
        self.df = None

    # ----------------------------------------------------------------- cleaning

    @staticmethod
    def clean_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Return a cleaned copy of ``df``:
        removes duplicate rows and fully-empty rows, then fills remaining gaps by
        carrying the previous value forward (and the next value backward for leading gaps).
        """
        df = df.drop_duplicates().dropna(how="all")
        df = df.ffill().bfill()
        return df.reset_index(drop=True)

    # Backwards-compatible private alias
    _Data_Read__clean_data = clean_data

    @staticmethod
    def _get_file_path(data_path: str, file_extension) -> str:
        """Resolve ``data_path`` (a file, or a directory containing a matching file)."""
        extensions = (file_extension,) if isinstance(file_extension, str) else tuple(file_extension)
        if os.path.isdir(data_path):
            files = sorted(f for f in os.listdir(data_path) if f.lower().endswith(extensions))
            if not files:
                raise FileNotFoundError(f"No {'/'.join(extensions)} file found in the directory: {data_path}")
            path = os.path.join(data_path, files[0])
            print(f"Using the file: {path}")
            return path
        if os.path.exists(data_path):
            return data_path
        raise FileNotFoundError(f"File not found: '{data_path}'. Check the path.")

    # ----------------------------------------------------------------- encoding / scaling

    @classmethod
    def convert_strings_to_numeric(cls, columns: list = None, df: pd.DataFrame = None,
                                   drop_first: bool = True) -> pd.DataFrame:
        """
        One-hot encode text (categorical) columns.

        Args:
            columns: Columns to encode. Defaults to every non-numeric column.
            df: DataFrame to use. Defaults to the last dataset read.
            drop_first: Drop the first category of each column (avoids redundant columns).

        Returns:
            The encoded DataFrame (also stored in ``Data_Read.df`` when ``df`` is not given).
        """
        use_stored = df is None
        data = cls.df if use_stored else df
        if data is None:
            raise ValueError("No data available to convert. Read a dataset first or pass df=...")
        text_cols = _text_columns(data)
        if columns is None:
            columns = text_cols
        else:
            missing = [c for c in columns if c not in data.columns]
            if missing:
                raise ValueError(f"Columns {missing} are not in the data")
            not_text = [c for c in columns if c not in text_cols]
            if not_text:
                raise ValueError(f"Columns {not_text} are not text columns")
        encoded = pd.get_dummies(data, columns=columns, drop_first=drop_first, dtype=int) if columns else data
        if use_stored:
            cls.df = encoded
        return encoded

    @classmethod
    def Scale_data(cls, method: str = "minmax", columns: list = None,
                   df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Scale numeric columns and return a new DataFrame.

        Args:
            method: ``'minmax'`` (0..1), ``'zscale'`` (mean 0, std 1) or ``'robust'`` (outlier-robust).
            columns: Columns to scale. Defaults to all numeric columns.
            df: DataFrame to use. Defaults to the last dataset read.
        """
        from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

        scalers = {"minmax": MinMaxScaler, "zscale": StandardScaler, "robust": RobustScaler}
        if method not in scalers:
            raise ValueError(f"Unsupported scaling method '{method}'. Choose from {list(scalers)}.")
        data = cls.df if df is None else df
        if data is None:
            raise ValueError("No data available to scale. Read a dataset first or pass df=...")
        if columns is None:
            columns = [c for c in data.columns if is_numeric_dtype(data[c]) and not is_bool_dtype(data[c])]
        non_numeric = [c for c in columns if c not in data.columns or not is_numeric_dtype(data[c])]
        if non_numeric:
            raise ValueError(f"Columns {non_numeric} are missing or non-numeric and cannot be scaled.")
        scaled = data.copy()
        if columns:
            scaled[columns] = scalers[method]().fit_transform(data[columns].astype(float))
        return scaled

    # ----------------------------------------------------------------- readers

    @classmethod
    def _finish(cls, df: pd.DataFrame, path: Optional[str], convert_strings: bool) -> pd.DataFrame:
        cls.data_path = path
        cls.df = cls.clean_data(df)
        if convert_strings:
            cls.convert_strings_to_numeric()
        return cls.df

    @classmethod
    def Read_csv(cls, data_path: str, convert_strings: bool = False, **read_kwargs) -> pd.DataFrame:
        """Read a CSV file (or the first CSV in a directory) and clean it."""
        path = cls._get_file_path(data_path, ".csv")
        return cls._finish(pd.read_csv(path, **read_kwargs), path, convert_strings)

    @classmethod
    def Read_excel(cls, data_path: str, convert_strings: bool = False, **read_kwargs) -> pd.DataFrame:
        """Read an Excel file (.xlsx/.xls) and clean it. Requires ``openpyxl`` for .xlsx."""
        path = cls._get_file_path(data_path, (".xlsx", ".xls"))
        return cls._finish(pd.read_excel(path, **read_kwargs), path, convert_strings)

    @classmethod
    def Read_json(cls, data_path: str, convert_strings: bool = False, **read_kwargs) -> pd.DataFrame:
        """Read a JSON file and clean it."""
        path = cls._get_file_path(data_path, ".json")
        return cls._finish(pd.read_json(path, **read_kwargs), path, convert_strings)

    @classmethod
    def Read_sql(cls, query: str, connection, convert_strings: bool = False) -> pd.DataFrame:
        """
        Run ``query`` and load the result.

        Args:
            query: SQL query.
            connection: Path to a SQLite file, or any DB-API / SQLAlchemy connection.
        """
        import sqlite3

        if isinstance(connection, str):
            with sqlite3.connect(connection) as conn:
                df = pd.read_sql_query(query, conn)
            conn.close()
        else:
            df = pd.read_sql_query(query, connection)
        return cls._finish(df, None, convert_strings)
