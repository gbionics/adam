# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import abc
import functools
import sys
from collections.abc import Callable, Sequence
from typing import Any, Generic, Protocol, TypeVar

import numpy as np


class ArrayProtocol(Protocol):
    """Minimal array contract satisfied by NumPy, JAX, PyTorch, and CasADi ArrayInterface."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def ndim(self) -> int: ...

    def __add__(self, other: Any) -> Any: ...
    def __sub__(self, other: Any) -> Any: ...
    def __mul__(self, other: Any) -> Any: ...
    def __truediv__(self, other: Any) -> Any: ...
    def __rtruediv__(self, other: Any) -> Any: ...
    def __matmul__(self, other: Any) -> Any: ...
    def __neg__(self) -> Any: ...
    def __getitem__(self, key: Any) -> Any: ...


ArrayT = TypeVar("ArrayT", bound=ArrayProtocol)


def normalize_shape(shape: tuple[Any, ...]) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(int(d) for d in shape[0])
    return tuple(int(d) for d in shape)


@functools.singledispatch
def _to_host_array(value: Any) -> Any:
    if hasattr(value, "to_casadi"):
        shape = getattr(value, "shape", None)
        raw = _to_host_array(value.to_casadi())
        return np.asarray(raw).reshape(shape) if shape is not None else raw
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy") and callable(value.numpy):
        return value.numpy()
    if hasattr(value, "full") and callable(value.full):
        return value.full()
    cs = sys.modules.get("casadi")
    if cs is not None and isinstance(value, (cs.SX, cs.MX)):
        return cs.evalf(value).full()
    return value


@_to_host_array.register(list)
@_to_host_array.register(tuple)
def _to_host_sequence(value: list[Any] | tuple[Any, ...]) -> list[Any]:
    return [_to_host_array(v) for v in value]


def register_to_numpy(array_type: type, converter: Callable[[Any], Any]) -> None:
    """Register a host-array converter used by :func:`to_numpy` for ``array_type``."""
    _to_host_array.register(array_type, converter)


def to_numpy(value: Any) -> np.ndarray:
    """Convert any supported backend array (NumPy, JAX, PyTorch, CasADi) to a NumPy float64 array."""
    return np.asarray(_to_host_array(value), dtype=np.float64)


def to_scalar(value: Any) -> float:
    """Convert a scalar backend value to a Python float."""
    arr = to_numpy(value)
    return float(arr.reshape(-1)[0])


class ArrayOps(abc.ABC, Generic[ArrayT]):
    """Minimal backend operations interface over native arrays (no wrapper classes)."""

    supports_batching: bool = True
    eager: bool = False  # True only when values are concrete host arrays (no tracing)

    @abc.abstractmethod
    def asarray(self, x: Any) -> ArrayT:
        pass

    def as_matrix(self, x: Any) -> ArrayT:
        return self.asarray(x)

    def as_vector(self, x: Any) -> ArrayT:
        return self.asarray(x)

    @abc.abstractmethod
    def zeros(self, *shape: Any) -> ArrayT:
        pass

    @abc.abstractmethod
    def eye(self, *shape: Any) -> ArrayT:
        pass

    @abc.abstractmethod
    def zeros_like(self, x: ArrayT) -> ArrayT:
        pass

    @abc.abstractmethod
    def ones_like(self, x: ArrayT) -> ArrayT:
        pass

    @abc.abstractmethod
    def sin(self, x: ArrayT) -> ArrayT:
        pass

    @abc.abstractmethod
    def cos(self, x: ArrayT) -> ArrayT:
        pass

    @abc.abstractmethod
    def stack(self, xs: Sequence[ArrayT], axis: int = 0) -> ArrayT:
        pass

    @abc.abstractmethod
    def concatenate(self, xs: Sequence[ArrayT], axis: int = 0) -> ArrayT:
        pass

    @abc.abstractmethod
    def swapaxes(self, x: ArrayT, axis1: int, axis2: int) -> ArrayT:
        pass

    def mT(self, x: ArrayT) -> ArrayT:
        """Matrix transpose swapping the last two axes."""
        return self.swapaxes(x, -2, -1)

    @abc.abstractmethod
    def expand_dims(self, x: ArrayT, axis: int) -> ArrayT:
        pass

    @abc.abstractmethod
    def broadcast_to(self, x: ArrayT, shape: tuple[int, ...]) -> ArrayT:
        pass

    @abc.abstractmethod
    def inv(self, x: ArrayT) -> ArrayT:
        pass

    @abc.abstractmethod
    def solve(self, a: ArrayT, b: ArrayT) -> ArrayT:
        pass

    # --- Batch-agnostic trailing-axis helpers ---

    def take_last(self, x: ArrayT, idx: int) -> ArrayT:
        return x[..., idx]

    def slice_last(self, x: ArrayT, start: int | None, stop: int | None) -> ArrayT:
        return x[..., start:stop]

    def slice_2d(self, x: ArrayT, row_key: Any, col_key: Any) -> ArrayT:
        return x[..., row_key, col_key]

    def scalar_mul_matrix(self, s: ArrayT, m: ArrayT) -> ArrayT:
        if getattr(s, "ndim", 0) == 0:
            return s * m
        return s[..., None, None] * m

    def matvec(self, m: ArrayT, v: ArrayT) -> ArrayT:
        return (m @ v[..., None])[..., 0]

    def vec_mul_scalar(self, v: ArrayT, s: ArrayT) -> ArrayT:
        if v.ndim >= 2 and v.shape[-1] == 1:
            v = v[..., 0]
        if getattr(s, "ndim", 0) == 0:
            return v * s
        return v * s[..., None]

    def cross(self, a: ArrayT, b: ArrayT) -> ArrayT:
        a0, a1, a2 = self.take_last(a, 0), self.take_last(a, 1), self.take_last(a, 2)
        b0, b1, b2 = self.take_last(b, 0), self.take_last(b, 1), self.take_last(b, 2)
        return self.stack(
            [a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0],
            axis=-1,
        )

    def _align_batch_dims(self, xs: Sequence[ArrayT]) -> Sequence[ArrayT]:
        """Broadcast unbatched static arrays to match leading batch dimensions in ``xs``."""
        if not self.supports_batching or len(xs) <= 1:
            return xs
        max_ndim = max(x.ndim for x in xs)
        if all(x.ndim == max_ndim for x in xs):
            return xs
        ref = next(x for x in xs if x.ndim == max_ndim)
        return [
            (
                self.broadcast_to(x, ref.shape[: max_ndim - x.ndim] + tuple(x.shape))
                if x.ndim < max_ndim
                else x
            )
            for x in xs
        ]

    def _align_solve_lhs(self, a: ArrayT, b: ArrayT) -> ArrayT:
        """Broadcast a static 2D coefficient matrix ``a`` to match a batched RHS ``b``."""
        if self.supports_batching and b.ndim >= 2 and a.ndim == 2:
            return self.broadcast_to(a, b.shape[:-1] + tuple(a.shape))
        return a
