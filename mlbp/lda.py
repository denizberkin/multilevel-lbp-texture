import numpy as np
from numpy.typing import NDArray


class LDA:
    def fit(self, X: NDArray[np.float64], y: NDArray[np.int64]) -> "LDA":
        raise NotImplementedError

    def predict(self, X: NDArray[np.float64]) -> NDArray[np.int64]:
        raise NotImplementedError
