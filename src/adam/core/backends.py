"""Array ops used by the tensorized dynamics engine, one thin class per backend.

Each instance is bound to a dtype and a device once, so the engine never calls
``array_namespace`` or converts constants inside the hot path. Nothing here
synchronizes with the host, which keeps the engine usable with CUDA graphs,
``torch.compile`` and ``jax.jit``.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np


class NumpyOps:
    eager = True  # values are concrete, so data-dependent checks are free

    def __init__(self, dtype=np.float64, device=None):
        self.dtype = np.dtype(dtype)
        self.xp = np

    def asarray(self, x):
        return np.asarray(x, dtype=self.dtype)

    def const(self, x: np.ndarray):
        return np.asarray(x, dtype=self.dtype)

    def index(self, x: np.ndarray):
        return np.asarray(x, dtype=np.int64)

    def cat(self, xs, axis=-1):
        return np.concatenate(xs, axis=axis)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.dtype)

    def expand(self, x, shape):
        return np.broadcast_to(x, shape)

    def matmul(self, a, b):
        return a @ b

    def swap(self, x):
        return np.swapaxes(x, -1, -2)

    def solve(self, A, b):
        return np.linalg.solve(A, b)

    def sin(self, x):
        return np.sin(x)

    def cos(self, x):
        return np.cos(x)

    def any(self, x) -> bool:
        return bool(np.any(x))

    def precision(self):
        return nullcontext()


class TorchOps:
    eager = False

    def __init__(self, dtype=None, device=None):
        import torch

        self.xp = torch
        self.dtype = torch.float32 if dtype is None else dtype
        self.device = device

    def asarray(self, x):
        # `.to` keeps the autograd graph; it is a no-op when dtype and device already match.
        if self.xp.is_tensor(x):
            return x.to(device=self.device, dtype=self.dtype)
        return self.xp.as_tensor(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.xp.int64, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.cat(xs, dim=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype, device=self.device)

    def expand(self, x, shape):
        return x.expand(shape)

    def matmul(self, a, b):
        # cuBLAS is slow on huge batches of tiny matrices; the broadcast product below is
        # fused into a single kernel by the compiler instead.
        if self.xp.compiler.is_compiling() and a.ndim >= 2 and b.ndim >= 2 and a.shape[-1] <= 6:
            return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)
        return a @ b

    def swap(self, x):
        return x.transpose(-1, -2)

    def solve(self, A, b):
        # `inv_ex` skips the host-side error check that `linalg.solve` triggers; unlike
        # `linalg.solve`, its forward-mode derivative is also correct under `vmap`.
        return self.xp.linalg.inv_ex(A).inverse @ b

    def sin(self, x):
        return self.xp.sin(x)

    def cos(self, x):
        return self.xp.cos(x)

    def any(self, x) -> bool:
        return bool(self.xp.any(x))

    def precision(self):
        return nullcontext()


class JaxOps:
    eager = False

    def __init__(self, dtype=None, device=None):
        import jax
        import jax.numpy as jnp

        self.xp = jnp
        self.dtype = jnp.float64 if dtype is None else dtype
        self.device = device
        self._highest = jax.lax.Precision.HIGHEST
        self._jax = jax

    def asarray(self, x):
        # Arrays and tracers keep their placement: forwarding `device=` to jnp.asarray
        # breaks under vmap/jvp (the tracer sharding has no `spec`).
        if isinstance(x, self._jax.Array):
            return x.astype(self.dtype)
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.xp.int32, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.concatenate(xs, axis=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype)

    def expand(self, x, shape):
        return self.xp.broadcast_to(x, shape)

    def matmul(self, a, b):
        # float32 matmuls default to reduced precision on GPU/TPU.
        return self.xp.matmul(a, b, precision=self._highest)

    def swap(self, x):
        return self.xp.swapaxes(x, -1, -2)

    def solve(self, A, b):
        return self.xp.linalg.solve(A, b)

    def sin(self, x):
        return self.xp.sin(x)

    def cos(self, x):
        return self.xp.cos(x)

    def any(self, x) -> bool:
        return bool(self.xp.any(x))

    def precision(self):
        """Context that makes code outside the engine (the reference algorithms) use full matmul precision."""
        return self._jax.default_matmul_precision("highest")


def to_numpy(x) -> np.ndarray:
    """Host float64 copy of a wrapped/torch/jax/numpy array (used for static tables only)."""
    x = getattr(x, "array", x)
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)
