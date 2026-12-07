"""Channel-wise standardization fitted strictly on training epochs (zero leakage)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any
import numpy as np


class ChannelStandardizer:
    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    def fit(self, X_train: np.ndarray) -> "ChannelStandardizer":
        """X_train shape: (N, C, T). Fit per-channel mean & std on training data only."""
        if X_train.ndim != 3 or X_train.shape[0] == 0:
            raise ValueError(f"Expected (N, C, T) non-empty array, got {X_train.shape}")
        self.mean = np.mean(X_train, axis=(0, 2), keepdims=True).astype(np.float32)
        self.std = (np.std(X_train, axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("ChannelStandardizer must be fitted before transform()")
        return ((X - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        return self.fit(X_train).transform(X_train)

    def to_dict(self) -> Dict[str, Any]:
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer not fitted")
        return {
            "mean": self.mean.ravel().tolist(),
            "std": self.std.ravel().tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ChannelStandardizer":
        inst = cls()
        mean_arr = np.asarray(data["mean"], dtype=np.float32)
        std_arr = np.asarray(data["std"], dtype=np.float32)
        inst.mean = mean_arr.reshape(1, -1, 1)
        inst.std = std_arr.reshape(1, -1, 1)
        return inst

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ChannelStandardizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
