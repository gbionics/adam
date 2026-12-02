"""Array-ops contract used by :class:`~adam.core.rbd_algorithms.RBDAlgorithms` and its NumPy implementation.

The JAX, PyTorch and CasADi implementations live in their backend packages.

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

    def broadcast(self, arrays: list, core_dims: list[int]) -> list:
        """Expand ``arrays`` to a common batch shape; ``core_dims`` are their trailing dims.

        Concatenation does not broadcast, so blocks with different batch shapes (e.g. a
        static rotation and a batched translation) must be expanded before :meth:`cat`.
        """
        batches = [tuple(a.shape[: a.ndim - k]) for a, k in zip(arrays, core_dims)]
        if batches.count(batches[0]) == len(batches):
            return (
                arrays  # np.broadcast_shapes costs microseconds; skip it when aligned
            )
        batch = np.broadcast_shapes(*batches)
        return [
            a if b == batch else self.expand(a, batch + tuple(a.shape[a.ndim - k :]))
            for a, b, k in zip(arrays, batches, core_dims)
        ]

    def precision(self):
        return nullcontext()


class _NumpyProtocolOps(_Ops):
    """Ops written with NumPy functions.

    They also run on any array type that implements NumPy's ``__array_ufunc__`` and
    ``__array_function__`` protocols (e.g. :class:`~adam.casadi.casadi_tensor.CasadiTensor`).
    """

    def __init__(self, dtype=np.float64):
        self.dtype = np.dtype(np.float64 if dtype is None else dtype)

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


class NumpyOps(_NumpyProtocolOps):
    eager = True  # values are concrete, so data-dependent checks are free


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
