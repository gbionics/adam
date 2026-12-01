"""Array ops used by :class:`~adam.core.rbd_algorithms.RBDAlgorithms`, one thin class per backend.

Each instance is bound to a dtype and a device once, so the algorithms never call
``array_namespace`` or convert constants inside the hot path. Nothing here
synchronizes with the host, which keeps the algorithms usable with CUDA graphs,
``torch.compile`` and ``jax.jit``.
"""

from __future__ import annotations

import abc
import sys
from contextlib import nullcontext

import numpy as np


def _contains_any(x, predicate) -> bool:
    if predicate(x):
        return True
    if isinstance(x, (list, tuple)):
        return any(_contains_any(e, predicate) for e in x)
    return False


class _Ops(abc.ABC):
    """Array-operation contract implemented once per backend for dynamics and geometry."""

    eager: bool = False  # concrete host values where data-dependent checks are free

    @abc.abstractmethod
    def asarray(self, x): ...

    @abc.abstractmethod
    def const(self, x: np.ndarray): ...

    @abc.abstractmethod
    def index(self, x: np.ndarray): ...

    @abc.abstractmethod
    def cat(self, xs, axis: int = -1): ...

    @abc.abstractmethod
    def stack(self, xs, axis: int = 0): ...

    @abc.abstractmethod
    def zeros(self, shape): ...

    @abc.abstractmethod
    def expand(self, x, shape): ...

    @abc.abstractmethod
    def matmul(self, a, b): ...

    @abc.abstractmethod
    def swap(self, x): ...

    @abc.abstractmethod
    def solve(self, A, b): ...

    @abc.abstractmethod
    def sin(self, x): ...

    @abc.abstractmethod
    def cos(self, x): ...

    @abc.abstractmethod
    def any(self, x) -> bool: ...

    def output(self, x):
        """Array returned to the user."""
        return x

    def precision(self):
        return nullcontext()


class NumpyOps(_Ops):
    eager = True  # values are concrete, so data-dependent checks are free

    def __init__(self, dtype=np.float64, device=None):
        self.dtype = np.dtype(np.float64 if dtype is None else dtype)
        self.xp = np

    def asarray(self, x):
        return np.asarray(x, dtype=self.dtype)

    def const(self, x: np.ndarray):
        return np.asarray(x, dtype=self.dtype)

    def index(self, x: np.ndarray):
        return np.asarray(x, dtype=np.int64)

    def cat(self, xs, axis=-1):
        return np.concatenate(xs, axis=axis)

    def stack(self, xs, axis=0):
        return np.stack(xs, axis=axis)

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


class CasadiOps(NumpyOps):
    """CasADi ``SX``/``MX`` ops backed by :class:`~adam.casadi.casadi_tensor.CasadiTensor`.

    Numeric inputs stay plain NumPy float arrays and build no graph. Symbolic inputs enter
    as :class:`CasadiTensor` (a flat C-order ``SX``/``MX`` vector with shape metadata) and
    dispatch through NumPy's ``__array_ufunc__`` / ``__array_function__`` protocols, so all
    :class:`NumpyOps` operations work directly on both ``cs.SX`` and ``cs.MX``.
    CasADi vectors are columns: they enter as 1-D arrays and leave as ``(n, 1)``.
    """

    eager = False

    def __init__(self, output_type=None):
        import casadi as cs
        from adam.casadi.casadi_tensor import CasadiTensor

        super().__init__(np.float64)
        self._cs = cs
        self._tensor = CasadiTensor
        self._casadi_types = (CasadiTensor, cs.SX, cs.MX, cs.DM)
        self._output_type = cs.SX if output_type is None else output_type

    def _asarray_elem(self, e):
        if isinstance(e, (self._cs.SX, self._cs.MX)) and e.shape == (1, 1):
            return self._tensor(e, ())
        if isinstance(e, self._cs.DM) and e.shape == (1, 1):
            return np.asarray(float(e), dtype=self.dtype)
        return self.asarray(e)

    def asarray(self, x):
        if isinstance(x, self._tensor):
            return x
        if isinstance(x, (self._cs.SX, self._cs.MX)):
            shape = (x.shape[0],) if x.shape[1] == 1 else x.shape
            return self._tensor(x, shape)
        if isinstance(x, self._cs.DM):
            arr = x.full()
            return arr[:, 0] if arr.shape[1] == 1 else arr
        if (
            isinstance(x, (list, tuple))
            and x
            and _contains_any(x, lambda v: isinstance(v, self._casadi_types))
        ):
            return self.stack([self._asarray_elem(e) for e in x])
        return np.asarray(x, dtype=self.dtype)

    def output(self, x):
        if isinstance(x, self._tensor):
            return x.to_casadi()
        if np.ndim(x) == 0:
            return self._output_type(float(x))
        x = x[:, None] if x.ndim == 1 else x
        return self._output_type(x)


class TorchOps(_Ops):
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
        # Preserve autograd when a Python list/tuple mixes scalars and tensors (e.g. parametric poses/inertias).
        if isinstance(x, (list, tuple)) and _contains_any(x, self.xp.is_tensor):
            return self.xp.stack([self.asarray(e) for e in x])
        return self.xp.as_tensor(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.xp.int64, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.cat(xs, dim=axis)

    def stack(self, xs, axis=0):
        return self.xp.stack(xs, dim=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype, device=self.device)

    def expand(self, x, shape):
        return x.expand(shape)

    def matmul(self, a, b):
        # cuBLAS is slow on huge batches of tiny matrices; the broadcast product below is
        # fused into a single kernel by the compiler instead.
        if (
            self.xp.compiler.is_compiling()
            and a.ndim >= 2
            and b.ndim >= 2
            and a.shape[-1] <= 6
        ):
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


class JaxOps(_Ops):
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
        if isinstance(x, (list, tuple)) and _contains_any(
            x, lambda v: isinstance(v, self._jax.Array)
        ):
            return self.xp.asarray(x, dtype=self.dtype)
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.xp.int32, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.concatenate(xs, axis=axis)

    def stack(self, xs, axis=0):
        return self.xp.stack(xs, axis=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype, device=self.device)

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
        """Context ensuring full matmul precision on GPU/TPU."""
        return self._jax.default_matmul_precision("highest")


def _to_host_array(x):
    if isinstance(x, (list, tuple)):
        return [_to_host_array(v) for v in x]
    casadi_tensor = sys.modules.get("adam.casadi.casadi_tensor")
    if casadi_tensor is not None and isinstance(x, casadi_tensor.CasadiTensor):
        x = x.to_casadi()
    torch = sys.modules.get("torch")
    if torch is not None and torch.is_tensor(x):
        return x.detach().cpu().numpy()
    cs = sys.modules.get("casadi")
    if cs is not None and isinstance(x, (cs.DM, cs.SX, cs.MX)):
        return cs.DM(x).full()
    return x


def to_numpy(x) -> np.ndarray:
    """Host float64 copy of a numeric array (NumPy, JAX, PyTorch, CasADi)."""
    return np.asarray(_to_host_array(x), dtype=np.float64)
