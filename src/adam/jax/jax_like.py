# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp

from adam.core.array_ops import ArrayOps, normalize_shape
from adam.core.spatial_math import SpatialMath as _SpatialMath


class JaxOps(ArrayOps[jax.Array]):
    """Native JAX backend operations (no wrapper objects)."""

    def __init__(self, dtype: Any = jnp.float64):
        self.dtype = dtype

    def asarray(self, x: Any) -> jax.Array:
        if isinstance(x, jax.Array) and x.dtype == self.dtype:
            return x
        return jnp.asarray(x, dtype=self.dtype)

    def zeros(self, *shape: Any) -> jnp.ndarray:
        return jnp.zeros(normalize_shape(shape), dtype=self.dtype)

    def eye(self, *shape: Any) -> jnp.ndarray:
        shp = normalize_shape(shape)
        batch, n = shp[:-1], shp[-1]
        base = jnp.eye(n, dtype=self.dtype)
        return base if not batch else jnp.broadcast_to(base, batch + (n, n))

    def zeros_like(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(x)

    def ones_like(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.ones_like(x)

    def sin(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.sin(x)

    def cos(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.cos(x)

    def stack(self, xs: Sequence[jnp.ndarray], axis: int = 0) -> jnp.ndarray:
        return jnp.stack(xs, axis=axis)

    def concatenate(self, xs: Sequence[jnp.ndarray], axis: int = 0) -> jnp.ndarray:
        return jnp.concatenate(self._align_batch_dims(xs), axis=axis)

    def swapaxes(self, x: jnp.ndarray, axis1: int, axis2: int) -> jnp.ndarray:
        return jnp.swapaxes(x, axis1, axis2)

    def expand_dims(self, x: jnp.ndarray, axis: int) -> jnp.ndarray:
        return jnp.expand_dims(x, axis=axis)

    def broadcast_to(self, x: jnp.ndarray, shape: tuple[int, ...]) -> jnp.ndarray:
        return jnp.broadcast_to(x, shape)

    def inv(self, x: jnp.ndarray) -> jnp.ndarray:
        return jnp.linalg.inv(x)

    def solve(self, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        a = self._align_solve_lhs(a, b)
        # JAX batched solve expects b to have shape (..., N, M)
        if b.ndim > 1 and a.ndim == b.ndim + 1:
            return jnp.linalg.solve(a, b[..., None]).squeeze(-1)
        return jnp.linalg.solve(a, b)

    def cross(self, a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        return jnp.cross(a, b, axis=-1)


class SpatialMath(_SpatialMath[jax.Array]):
    """JAX SpatialMath."""

    def __init__(self, dtype: Any = jnp.float64):
        super().__init__(JaxOps(dtype=dtype))
