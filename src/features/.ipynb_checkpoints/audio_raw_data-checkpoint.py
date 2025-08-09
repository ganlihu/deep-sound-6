"""
Feature: Raw audio windows
Simply returns the input windows as NumPy arrays.

Each recording is expected to arrive as a list of windows,
where every window has shape (window_len, 1).

The transform makes no further changes—just ensures dtype/shape.
"""

from typing import List
import numpy as np
from features.base import BaseFeature


class AudioRawData(BaseFeature):
    """Pass-through feature for raw audio samples."""

    def fit(self, X, y=None):
        # Nothing to learn
        return self

    def transform(self, X: List[np.ndarray], y=None) -> List[np.ndarray]:
        """
        Parameters
        ----------
        X : list[np.ndarray]
            Recording segmented into windows. Each window should be a 1-D or 2-D array.
        y : ignored

        Returns
        -------
        list[np.ndarray]
            Same structure as input, but every element is a NumPy array with
            shape (window_len, 1). Squeezed/scalar inputs are reshaped.
        """
        processed = []
        for window in X:
            arr = np.asarray(window, dtype=np.float32)
            # Ensure 2-D shape (len, 1)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            processed.append(arr)
        return processed

    # fit_transform inherits default implementation from BaseFeature