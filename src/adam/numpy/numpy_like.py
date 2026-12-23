# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from adam.core.array_ops import ArrayOps, normalize_shape
from adam.core.spatial_math import SpatialMath as _SpatialMath


class NumpyOps(ArrayOps[np.ndarray]):
    """Native NumPy backend operations (no wrapper objects)."""

    eager: bool = True

    def __init__(self, dtype: npt.DTypeLike = np.float64):
        self.dtype = dtype

    def asarray(self, x: Any) -> np.ndarray:
        if isinstance(x, np.ndarray) and x.dtype == self.dtype:
            return x
        return np.asarray(x, dtype=self.dtype)

    def zeros(self, *shape: Any) -> np.ndarray:
        return np.zeros(normalize_shape(shape), dtype=self.dtype)

    def eye(self, *shape: Any) -> np.ndarray:
        shp = normalize_shape(shape)
        batch, n = shp[:-1], shp[-1]
        base = np.eye(n, dtype=self.dtype)
        return base if not batch else np.broadcast_to(base, batch + (n, n))

    def zeros_like(self, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def ones_like(self, x: np.ndarray) -> np.ndarray:
        return np.ones_like(x)

    def sin(self, x: np.ndarray) -> np.ndarray:
        return np.sin(x)

    def cos(self, x: np.ndarray) -> np.ndarray:
        return np.cos(x)

    def stack(self, xs: Sequence[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.stack(xs, axis=axis)

    def concatenate(self, xs: Sequence[np.ndarray], axis: int = 0) -> np.ndarray:
        return np.concatenate(self._align_batch_dims(xs), axis=axis)

    def swapaxes(self, x: np.ndarray, axis1: int, axis2: int) -> np.ndarray:
        return np.swapaxes(x, axis1, axis2)

    def expand_dims(self, x: np.ndarray, axis: int) -> np.ndarray:
        return np.expand_dims(x, axis=axis)

    def broadcast_to(self, x: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        return np.broadcast_to(x, shape)

    def inv(self, x: np.ndarray) -> np.ndarray:
        return np.linalg.inv(x)

    def solve(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.solve(self._align_solve_lhs(a, b), b)


class SpatialMath(_SpatialMath[np.ndarray]):
    """NumPy SpatialMath."""

    def __init__(self, dtype: npt.DTypeLike = np.float64):
        super().__init__(NumpyOps(dtype=dtype))
