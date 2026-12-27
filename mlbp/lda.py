"""From-scratch multi-class Linear Discriminant Analysis (LDA) in NumPy."""

import numpy as np
from numpy.typing import NDArray

_STD_EPS = 1e-12


class LDA:
    """Multi-class Linear Discriminant Analysis via SVD (or regularized covariance)."""

    def __init__(
        self,
        priors: str = "equal",
        reg: float = 0.0,
        tol: float = 1e-4,
    ) -> None:
        if priors not in ("equal", "empirical"):
            raise ValueError(
                f"priors must be 'equal' or 'empirical', got {priors!r}"
            )
        if not 0.0 <= reg <= 1.0:
            raise ValueError(f"reg must be in [0.0, 1.0], got {reg}")
        if tol <= 0.0:
            raise ValueError(f"tol must be > 0, got {tol}")
        self.priors = priors
        self.reg = float(reg)
        self.tol = float(tol)

    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> "LDA":
        """Fit class means, priors, and within-class whitening transform."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y)
        if X_arr.ndim != 2:
            raise ValueError(f"X must be 2D, got shape {X_arr.shape}")
        if y_arr.ndim != 1 or len(y_arr) != len(X_arr):
            raise ValueError(
                f"y must be 1D with length {len(X_arr)}, got shape {y_arr.shape}"
            )
        if len(X_arr) == 0:
            raise ValueError("Cannot fit LDA on empty data")

        n_samples, n_features = X_arr.shape
        classes, inverse_idx, counts = np.unique(
            y_arr, return_inverse=True, return_counts=True
        )
        n_classes = len(classes)

        self.classes_ = classes
        if self.priors == "equal":
            self.priors_ = np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64)
        else:
            self.priors_ = counts.astype(np.float64) / float(n_samples)
        self.means_ = np.zeros((n_classes, n_features), dtype=np.float64)
        np.add.at(self.means_, inverse_idx, X_arr)
        self.means_ /= counts[:, None]

        if n_classes == 1:
            self._whitening = np.zeros((n_features, 0), dtype=np.float64)
            self._whitened_means = np.zeros((1, 0), dtype=np.float64)
            self._intercepts = np.zeros(1, dtype=np.float64)
            return self

        if n_samples <= n_classes:
            self._whitening = np.eye(n_features, dtype=np.float64)
        else:
            Xc = X_arr - self.means_[inverse_idx]
            std = np.sqrt(np.mean(Xc ** 2, axis=0))
            const_mask = std <= _STD_EPS
            scale = np.where(const_mask, 1.0, 1.0 / np.where(const_mask, 1.0, std))

            Xc_scaled = Xc * scale
            if self.reg == 0.0 and np.any(const_mask):
                Xc_scaled[:, const_mask] = 0.0
            Xc_scaled /= np.sqrt(float(n_samples - n_classes))

            if self.reg == 0.0:
                _, s, vt = np.linalg.svd(Xc_scaled, full_matrices=False)
                rank = int(np.sum(s > self.tol))
                if rank == 0:
                    self._whitening = np.zeros((n_features, 0), dtype=np.float64)
                else:
                    self._whitening = scale[:, None] * (vt[:rank].T / s[:rank])
            else:
                cov_std = Xc_scaled.T @ Xc_scaled
                cov_reg = (1.0 - self.reg) * cov_std + self.reg * np.eye(
                    n_features, dtype=np.float64
                )
                eigvals, eigvecs = np.linalg.eigh(cov_reg)
                mask = eigvals > self.tol ** 2
                if not np.any(mask):
                    self._whitening = np.zeros((n_features, 0), dtype=np.float64)
                else:
                    self._whitening = scale[:, None] * (
                        eigvecs[:, mask] / np.sqrt(eigvals[mask])
                    )

        self._whitened_means = self.means_ @ self._whitening
        self._intercepts = -0.5 * np.sum(
            self._whitened_means ** 2, axis=1
        ) + np.log(self.priors_)
        return self

    def decision_function(self, X: NDArray[np.float64]) -> NDArray[np.float64]:
        """Compute linear discriminant scores of shape (n_samples, n_classes)."""
        if not hasattr(self, "_whitening"):
            raise RuntimeError("LDA instance is not fitted yet; call fit() first.")
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.means_.shape[1]:
            raise ValueError(
                f"Expected 2D array with {self.means_.shape[1]} features, "
                f"got shape {X_arr.shape}"
            )
        X_white = X_arr @ self._whitening
        return X_white @ self._whitened_means.T + self._intercepts

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        """Predict class labels for samples in X."""
        if not hasattr(self, "_whitening"):
            raise RuntimeError("LDA instance is not fitted yet; call fit() first.")
        if len(self.classes_) == 1:
            X_arr = np.asarray(X, dtype=np.float64)
            if X_arr.ndim != 2 or X_arr.shape[1] != self.means_.shape[1]:
                raise ValueError(
                    f"Expected 2D array with {self.means_.shape[1]} features, "
                    f"got shape {X_arr.shape}"
                )
            return np.full(len(X_arr), self.classes_[0], dtype=np.int64)
        scores = self.decision_function(X)
        return self.classes_[np.argmax(scores, axis=1)].astype(np.int64)
