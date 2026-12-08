import pandas as pd
from sklearn.feature_selection import RFECV


class FeatureSelector:
    """
    Recursive Feature Elimination with cross-validation (RFECV).

    Use it to keep only the most useful features before training a quantum model
    (fewer features = fewer qubits = faster training).

    The ``estimator`` must be a *classical* scikit-learn model that exposes
    ``coef_`` or ``feature_importances_`` (e.g. ``RandomForestClassifier``,
    ``LogisticRegression``, ``RandomForestRegressor``).

    Example::

        from sklearn.ensemble import RandomForestClassifier
        selector = FeatureSelector(RandomForestClassifier(), task="classification")
        X_small = selector.fit_transform(X, y)
        selector.get_selected_features()

    Args:
        estimator: scikit-learn estimator used to rank features.
        task: ``'classification'`` or ``'regression'`` (picks the default scoring).
        step: Features removed per iteration.
        cv: Number of cross-validation folds.
        scoring: scikit-learn scoring name; defaults to accuracy / negative MSE.
        min_features_to_select: Never select fewer than this many features.
    """

    def __init__(self, estimator, task: str = "classification", step=1, cv: int = 5,
                 scoring=None, min_features_to_select: int = 1):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        self.estimator = estimator
        self.task = task
        self.step = step
        self.cv = cv
        self.scoring = scoring or ("accuracy" if task == "classification" else "neg_mean_squared_error")
        self.min_features_to_select = min_features_to_select
        self.selector = None
        self.selected_features = None

    @staticmethod
    def _as_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        X = pd.DataFrame(X)
        X.columns = [f"feature_{i}" for i in range(X.shape[1])]
        return X

    def fit(self, X, y):
        """Rank features and select the best subset."""
        X = self._as_frame(X)
        self.selector = RFECV(estimator=self.estimator, step=self.step, cv=self.cv,
                              scoring=self.scoring, min_features_to_select=self.min_features_to_select)
        self.selector.fit(X, y)
        self.selected_features = X.columns[self.selector.support_]
        return self

    def transform(self, X):
        """Keep only the selected features (works for DataFrames and arrays)."""
        if self.selector is None:
            raise ValueError("The selector has not been fitted yet. Call `fit` first.")
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features]
        return self._as_frame(X).loc[:, self.selector.support_].to_numpy()

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)

    def get_selected_features(self) -> list:
        """Names of the selected features."""
        if self.selected_features is None:
            raise ValueError("No features selected. Call `fit` first.")
        return self.selected_features.tolist()

    def get_ranking(self):
        """Feature ranking (1 = selected)."""
        if self.selector is None:
            raise ValueError("The selector has not been fitted yet. Call `fit` first.")
        return self.selector.ranking_
