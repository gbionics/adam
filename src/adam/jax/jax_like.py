# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from adam.core.backends import _Ops, _contains_any
from adam.core.spatial_math import SpatialMath as _SpatialMath


class JaxOps(_Ops):
    """JAX array ops bound once to a dtype and optional device."""

    eager = False

    def __init__(self, dtype=None, device=None):
        self.dtype = jnp.float64 if dtype is None else dtype
        self.device = device
        self._highest = jax.lax.Precision.HIGHEST

    def asarray(self, x):
        # Arrays and tracers keep their placement: forwarding `device=` to jnp.asarray
        # breaks under vmap/jvp (the tracer sharding has no `spec`).
        if isinstance(x, jax.Array):
            return x.astype(self.dtype)
        if isinstance(x, (list, tuple)) and _contains_any(
            x, lambda v: isinstance(v, jax.Array)
        ):
            return jnp.asarray(x, dtype=self.dtype)
        return jnp.asarray(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return jnp.asarray(x, dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return jnp.asarray(x, dtype=jnp.int32, device=self.device)

    def cat(self, xs, axis=-1):
        return jnp.concatenate(xs, axis=axis)

    def stack(self, xs, axis=0):
        return jnp.stack(xs, axis=axis)

    def zeros(self, shape):
        return jnp.zeros(shape, dtype=self.dtype, device=self.device)

    def expand(self, x, shape):
        return jnp.broadcast_to(x, shape)

    def matmul(self, a, b):
        # float32 matmuls default to reduced precision on GPU/TPU.
        return jnp.matmul(a, b, precision=self._highest)

    def swap(self, x):
        return jnp.swapaxes(x, -1, -2)

    def solve(self, A, b):
        return jnp.linalg.solve(A, b)

    def sin(self, x):
        return jnp.sin(x)

    def cos(self, x):
        return jnp.cos(x)

    def any(self, x) -> bool:
        return bool(jnp.any(x))

    def precision(self):
        """Context ensuring full matmul precision on GPU/TPU."""
        return jax.default_matmul_precision("highest")


class SpatialMath(_SpatialMath):
    """JAX backend for :class:`~adam.core.spatial_math.SpatialMath`."""

    def __init__(self, dtype=jnp.float64, device=None):
        super().__init__(JaxOps(dtype=dtype, device=device))
