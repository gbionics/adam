# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import contextlib
import functools
from collections.abc import Sequence
from types import ModuleType
from typing import Any, Generic, TypeVar

import numpy as np

ArrayT = TypeVar("ArrayT")


@functools.singledispatch
def to_numpy(value: Any) -> np.ndarray:
    """Convert any supported backend array to a NumPy float64 array.

    Backends that NumPy cannot convert natively register their own converter.
    """
    if hasattr(value, "detach"):  # torch-like: may require grad or live on a GPU
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def to_scalar(value: Any) -> float:
    """Convert a scalar backend value to a Python float."""
    return to_numpy(value).item()


class ArrayOps(Generic[ArrayT]):
    """Array primitives shared by all backends, operating directly on native arrays.

    The default implementation targets the NumPy-style namespace ``xp`` and accepts
    arbitrary leading batch dimensions. Vectors have shape ``(..., n)`` and matrices
    ``(..., m, n)``.
    """

    xp: ModuleType

    def __init__(self, dtype: Any = None) -> None:
        self.dtype = dtype

    def preserve_dtype(self) -> contextlib.AbstractContextManager:
        """Context in which the operations preserve ``dtype``."""
        return contextlib.nullcontext()

    # --- Creation ---

    def asarray(self, x: Any) -> ArrayT:
        """Convert ``x`` to a native array."""
        return self.xp.asarray(x, dtype=self.dtype)

    def as_vector(self, x: Any) -> ArrayT:
        """Convert ``x`` to a native ``(..., n)`` vector."""
        return self.asarray(x)

    def zeros(self, *shape: int) -> ArrayT:
        return self.xp.zeros(shape, dtype=self.dtype)

    def eye(self, n: int) -> ArrayT:
        return self.xp.eye(n, dtype=self.dtype)

    # --- Elementwise and linear algebra ---

    def sin(self, x: ArrayT) -> ArrayT:
        return self.xp.sin(x)

    def cos(self, x: ArrayT) -> ArrayT:
        return self.xp.cos(x)

    def cross(self, a: ArrayT, b: ArrayT) -> ArrayT:
        """Cross product of 3-vectors."""
        return self.xp.linalg.cross(a, b)

    def mT(self, x: ArrayT) -> ArrayT:
        """Matrix transpose."""
        return x.mT

    def solve_spd(self, a: ArrayT, b: ArrayT) -> ArrayT:
        """Solve ``a @ x = b`` for a vector ``b`` and a symmetric positive definite ``a``.

        Gauss-Jordan elimination, that does not need pivoting for these matrices. Unlike the
        solvers of the backends it does not check ``a``, which would prevent PyTorch from
        recording CUDA graphs.
        """
        x = self.column(b)
        n = a.shape[-1]
        eye = self.eye(n)
        for i in range(n):
            # The columns before i are already the ones of the identity, and are dropped.
            row, others = slice(i, i + 1), slice(1, None)
            pivot = self.submatrix(a, row, slice(0, 1))
            column = self.submatrix(a, slice(None), slice(0, 1))
            gain = (column - self.submatrix(eye, slice(None), row)) / pivot
            x = x - gain @ self.submatrix(x, row, slice(None))
            a = self.submatrix(a, slice(None), others)
            a = a - gain @ self.submatrix(a, row, slice(None))
        return self.submatrix(x, slice(None), 0)

    def mxv(self, m: ArrayT, v: ArrayT) -> ArrayT:
        """Matrix-vector product."""
        return (m @ v[..., None])[..., 0]

    def sxm(self, s: ArrayT, m: ArrayT) -> ArrayT:
        """Scalar-matrix product."""
        return s[..., None, None] * m

    # --- Assembly ---

    def stack(self, xs: Sequence[ArrayT], axis: int = -1) -> ArrayT:
        return self.xp.stack(xs, axis=axis)

    def concatenate(self, xs: Sequence[ArrayT], axis: int = -1) -> ArrayT:
        """Concatenate along a trailing ``axis``, broadcasting unbatched operands."""
        batched = max(xs, key=lambda x: x.ndim)
        return self.xp.concatenate(
            [
                (
                    x
                    if x.ndim == batched.ndim
                    else self.broadcast_to(x, batched.shape[: -x.ndim] + x.shape)
                )
                for x in xs
            ],
            axis=axis,
        )

    def block(self, rows: Sequence[Sequence[ArrayT]]) -> ArrayT:
        """Assemble a matrix from rows of matrix blocks."""
        return self.concatenate([self.concatenate(row) for row in rows], axis=-2)

    def broadcast_to(self, x: ArrayT, shape: tuple[int, ...]) -> ArrayT:
        return self.xp.broadcast_to(x, shape)

    # --- Trailing-axes indexing ---

    def item(self, v: ArrayT, i: int) -> ArrayT:
        """Entry ``i`` of a vector, as a (possibly batched) scalar."""
        return v[..., i]

    def segment(self, v: ArrayT, start: int, stop: int) -> ArrayT:
        """Entries ``start:stop`` of a vector."""
        return v[..., start:stop]

    def submatrix(self, m: ArrayT, rows: slice, cols: slice | int) -> ArrayT:
        """Block of a matrix (or a segment of one column when ``cols`` is an int)."""
        return m[..., rows, cols]

    def column(self, v: ArrayT) -> ArrayT:
        """Turn an ``(..., n)`` vector into an ``(..., n, 1)`` matrix."""
        return v[..., None]
