import numpy as np


class PCA:
    """
    Principal Component Analysis — handy for shrinking many features down to the
    number of qubits a quantum model can use.

    Example::

        pca = PCA(n_components=4)
        X_small = pca.fit_transform(X)
        pca.explained_variance_ratio()

    Args:
        n_components: Number of principal components to keep.
    """

    def __init__(self, n_components: int):
        if not isinstance(n_components, (int, np.integer)) or n_components <= 0:
            raise ValueError("n_components must be a positive integer")
        self.n_components = int(n_components)
        self.mean = None
        self.components = None
        self.explained_variance = None
        self.total_variance = None

    @staticmethod
    def _as_array(X) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            X = X.to_numpy()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features)")
        return X

    def fit(self, X):
        """Learn the principal components of X."""
        X = self._as_array(X)
        if self.n_components > X.shape[1]:
            raise ValueError(f"n_components ({self.n_components}) cannot exceed the number of features ({X.shape[1]})")
        if X.shape[0] < 2:
            raise ValueError("PCA needs at least 2 samples")
        self.mean = X.mean(axis=0)
        covariance = np.atleast_2d(np.cov(X - self.mean, rowvar=False))
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
        # Deterministic sign: largest absolute loading of every component is positive.
        signs = np.sign(eigenvectors[np.argmax(np.abs(eigenvectors), axis=0), range(eigenvectors.shape[1])])
        eigenvectors = eigenvectors * np.where(signs == 0, 1, signs)
        self.total_variance = float(np.clip(eigenvalues, 0, None).sum())
        self.components = eigenvectors[:, :self.n_components]
        self.explained_variance = np.clip(eigenvalues[:self.n_components], 0, None)
        return self

    def transform(self, X) -> np.ndarray:
        """Project X onto the learned components."""
        if self.components is None:
            raise RuntimeError("The PCA model must be fitted before transforming data.")
        X = self._as_array(X)
        if X.shape[1] != self.mean.shape[0]:
            raise ValueError(f"X has {X.shape[1]} features, but PCA was fitted with {self.mean.shape[0]}")
        return (X - self.mean) @ self.components

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def explained_variance_ratio(self) -> np.ndarray:
        """Fraction of the *total* variance captured by each kept component."""
        if self.explained_variance is None:
            raise RuntimeError("The PCA model must be fitted before getting explained variance ratio.")
        if self.total_variance == 0:
            return np.zeros_like(self.explained_variance)
        return self.explained_variance / self.total_variance
