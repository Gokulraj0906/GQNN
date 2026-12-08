from typing import Optional

import numpy as np
import pandas as pd


class DataSplitter:
    """
    Split features and targets into training and test sets.

    Example::

        X_train, X_test, y_train, y_test = DataSplitter(X, y, train_size=0.8, random_state=42).split()

    Args:
        X: Features (DataFrame or array-like).
        y: Targets (Series, DataFrame or array-like).
        train_size: Fraction of samples used for training, strictly between 0 and 1.
        shuffle: Shuffle before splitting.
        random_state: Seed for reproducible shuffling.
        stratify: Keep the class balance of ``y`` in both sets (classification only).
    """

    def __init__(self, X, y, train_size: float = 0.8, shuffle: bool = True,
                 random_state: Optional[int] = None, stratify: bool = False):
        if isinstance(train_size, bool) or not isinstance(train_size, (int, float)) or not 0 < train_size < 1:
            raise ValueError("train_size must be a float strictly between 0 and 1 (e.g. 0.8).")
        if not isinstance(shuffle, bool):
            raise ValueError("shuffle must be a boolean.")

        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(np.asarray(X))
        if isinstance(y, pd.Series):
            y = y.to_frame(name=y.name if y.name is not None else "Target")
        elif not isinstance(y, pd.DataFrame):
            y = pd.DataFrame(np.asarray(y))
        if len(X) != len(y):
            raise ValueError(f"X and y must have the same number of samples ({len(X)} != {len(y)}).")
        if len(X) < 2:
            raise ValueError("Need at least 2 samples to split.")

        self.X = X
        self.y = y
        self.train_size = train_size
        self.shuffle = shuffle
        self.random_state = random_state
        self.stratify = stratify
        self.n_samples = len(X)

    def split(self):
        """
        Returns:
            tuple: (X_train, X_test, y_train, y_test) as DataFrames.
        """
        if self.stratify:
            from sklearn.model_selection import train_test_split
            return train_test_split(self.X, self.y, train_size=self.train_size, shuffle=True,
                                    random_state=self.random_state, stratify=self.y.iloc[:, 0])

        indices = np.arange(self.n_samples)
        if self.shuffle:
            indices = np.random.default_rng(self.random_state).permutation(indices)
        n_train = min(max(int(round(self.train_size * self.n_samples)), 1), self.n_samples - 1)
        train_idx, test_idx = indices[:n_train], indices[n_train:]
        return (self.X.iloc[train_idx], self.X.iloc[test_idx],
                self.y.iloc[train_idx], self.y.iloc[test_idx])

    def __repr__(self):
        return f"DataSplitter(n_samples={self.n_samples}, train_size={self.train_size}, shuffle={self.shuffle})"
