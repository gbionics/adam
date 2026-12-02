# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

"""N-dimensional symbolic CasADi tensor over NumPy's dispatch protocols.

CasADi's ``SX``, ``MX`` and ``DM`` types are strictly 2-D matrices. :class:`CasadiTensor`
stores any N-D tensor as a single C-order flattened CasADi column vector paired with a
``.shape`` tuple, and implements ``__array_ufunc__`` and ``__array_function__`` so
``NumpyOps`` and standard NumPy calls operate directly on both ``SX`` and ``MX`` graphs
without breaking arrays into Python objects.
"""

from __future__ import annotations

import math
import operator

import casadi as cs
import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin


def _shape(x) -> tuple[int, ...]:
    return x.shape if isinstance(x, CasadiTensor) else np.shape(x)


def _flat_c_order(x) -> cs.SX | cs.MX | cs.DM:
    """Flatten a 2-D CasADi matrix into a C-order (row-major) column vector."""
    if x.numel() == 0:
        return type(x).zeros(0, 1)
    if x.shape[1] == 1 or x.shape[0] == 1:
        return cs.vec(x)
    return cs.vec(x.T)


def _c_to_matrix(vec, rows: int, cols: int) -> cs.SX | cs.MX | cs.DM:
    """View a C-order flat vector as a 2-D CasADi ``(rows, cols)`` matrix."""
    if rows == 0 or cols == 0:
        return type(vec).zeros(rows, cols)
    if cols == 1:
        return vec
    if rows == 1:
        return vec.T
    # CasADi reshapes in column-major order, so reshaping C-order data to (cols, rows)
    # yields the transpose of the (rows, cols) matrix.
    return cs.reshape(vec, cols, rows).T


def _to_vec(x, target_shape: tuple[int, ...] | None = None):
    """Convert a ``CasadiTensor`` or numeric array to a C-order CasADi column vector."""
    if isinstance(x, CasadiTensor):
        if target_shape is None or x.shape == target_shape:
            return x.data
        return x._broadcast_data(target_shape)
    arr = np.asarray(x, dtype=np.float64)
    if target_shape is not None and arr.shape != target_shape:
        arr = np.broadcast_to(arr, target_shape)
    return cs.DM(arr.ravel(order="C"))


def _index_grid(shape: tuple[int, ...]) -> np.ndarray:
    return np.arange(math.prod(shape), dtype=np.int64).reshape(shape)


def _gather(vec, idx: np.ndarray):
    """Gather elements from a column vector by flat C-order indices, always returning (n, 1)."""
    n = idx.size
    if n == 0:
        return type(vec).zeros(0, 1)
    if vec.numel() == 1:
        # CasADi indexing a 1x1 matrix with a list returns a row (1, n), not (n, 1).
        return cs.repmat(vec, n, 1)
    return vec[idx.ravel().tolist()]


def _result_ctor(*xs):
    """Pick the strongest CasADi matrix class (``MX`` > ``SX`` > ``DM``) among operands."""
    ctor = cs.DM
    for x in xs:
        if isinstance(x, CasadiTensor):
            t = type(x.data)
            if t is cs.MX:
                return cs.MX
            if t is cs.SX:
                ctor = cs.SX
    return ctor


def _zeros(ctor, shape: tuple[int, ...]) -> CasadiTensor:
    return CasadiTensor._from_raw(ctor.zeros(math.prod(shape), 1), shape)


def _reshape_any(x, shape: tuple[int, ...]):
    if isinstance(x, CasadiTensor):
        return x.reshape(shape)
    return np.asarray(x, dtype=np.float64).reshape(shape)


def _lift(x):
    """View raw CasADi matrices as tensors: 1x1 as scalars, columns as vectors."""
    if isinstance(x, (cs.SX, cs.MX, cs.DM)):
        rows, cols = x.shape
        shape = () if rows == cols == 1 else (rows,) if cols == 1 else (rows, cols)
        return CasadiTensor(x, shape)
    if isinstance(x, (list, tuple)):
        return type(x)(_lift(e) for e in x)
    return x


def _is_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


class CasadiTensor(NDArrayOperatorsMixin):
    """Shape-tracked N-D view over a flat C-order CasADi column vector (``SX``/``MX``/``DM``)."""

    __slots__ = ("data", "shape")

    _UFUNCS = {
        np.add: operator.add,
        np.subtract: operator.sub,
        np.multiply: operator.mul,
        np.true_divide: operator.truediv,
        np.negative: operator.neg,
        np.positive: lambda x: x,
        np.sin: cs.sin,
        np.cos: cs.cos,
    }

    def __init__(self, data, shape: tuple[int, ...] | None = None):
        if isinstance(data, CasadiTensor):
            vec, default_shape = data.data, data.shape
        elif isinstance(data, (cs.SX, cs.MX, cs.DM)):
            vec, default_shape = _flat_c_order(data), data.shape
        else:
            arr = np.asarray(data, dtype=np.float64)
            vec, default_shape = cs.DM(arr.ravel(order="C")), arr.shape
        resolved = default_shape if shape is None else tuple(int(d) for d in shape)
        if any(d < 0 for d in resolved) or math.prod(resolved) != vec.numel():
            raise ValueError(
                f"Cannot shape CasADi data of size {vec.numel()} as {resolved}."
            )
        self.data = vec
        self.shape = resolved

    @classmethod
    def _from_raw(cls, data, shape: tuple[int, ...]) -> CasadiTensor:
        obj = object.__new__(cls)
        obj.data = data
        obj.shape = shape
        return obj

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return math.prod(self.shape)

    @property
    def T(self) -> CasadiTensor:
        return _transpose(self)

    def reshape(self, *new_shape) -> CasadiTensor:
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = new_shape[0]
        dims = tuple(int(d) for d in new_shape)
        if -1 in dims:
            if dims.count(-1) > 1:
                raise ValueError("Can only specify one unknown dimension.")
            known = math.prod(d for d in dims if d != -1)
            inferred = self.size // known if known else 0
            dims = tuple(inferred if d == -1 else d for d in dims)
        if any(d < 0 for d in dims) or math.prod(dims) != self.size:
            raise ValueError(f"Cannot reshape size {self.size} into {dims}.")
        return self._from_raw(self.data, dims)

    def sum(self, axis: int | None = None, keepdims: bool = False) -> CasadiTensor:
        return _sum(self, axis=axis, keepdims=keepdims)

    def to_casadi(self) -> cs.SX | cs.MX | cs.DM:
        """Return a 2-D CasADi matrix (scalars as 1x1, 1-D vectors as column (n, 1))."""
        if self.ndim <= 1:
            return self.data
        if self.ndim == 2:
            return _c_to_matrix(self.data, *self.shape)
        raise ValueError(
            f"Cannot convert {self.ndim}-D CasadiTensor of shape {self.shape} to 2-D CasADi."
        )

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        if copy is False:
            raise ValueError(
                "Cannot view CasadiTensor as a NumPy array without copying."
            )
        raw = (
            self.data.full()
            if isinstance(self.data, cs.DM)
            else cs.evalf(self.data).full()
        )
        arr = raw.reshape(self.shape)
        return arr if dtype is None else arr.astype(dtype, copy=False)

    def _broadcast_data(self, target_shape: tuple[int, ...]):
        if self.shape == target_shape:
            return self.data
        target_size = math.prod(target_shape)
        if target_size == 0:
            return type(self.data).zeros(0, 1)
        if self.size == 1:
            return cs.repmat(self.data, target_size, 1)

        nd = len(target_shape)
        padded = (1,) * (nd - self.ndim) + self.shape
        diffs = [i for i in range(nd) if padded[i] != target_shape[i]]
        if not diffs:
            return self.data

        # Leading-only broadcast: (1, ..., 1, *suffix) -> (*prefix, *suffix)
        last_diff = diffs[-1] + 1
        if all(d == 1 for d in padded[:last_diff]):
            return cs.repmat(self.data, math.prod(target_shape[:last_diff]), 1)

        # Trailing-only broadcast: (*prefix, 1, ..., 1) -> (*prefix, *suffix)
        first_diff = diffs[0]
        if all(d == 1 for d in padded[first_diff:]):
            return cs.vec(
                cs.repmat(self.data.T, math.prod(target_shape[first_diff:]), 1)
            )

        return _gather(
            self.data, np.broadcast_to(_index_grid(self.shape), target_shape)
        )

    def __getitem__(self, idx) -> CasadiTensor:
        if idx is Ellipsis:
            return self
        grid = _index_grid(self.shape)[idx]
        if grid.ndim == 0:
            return self._from_raw(self.data[int(grid)], ())
        if grid.size == 0:
            return _zeros(type(self.data), grid.shape)
        # Any C-contiguous view of arange(size) is a contiguous slice [start : start + n].
        if grid.base is not None and grid.flags.c_contiguous:
            start = int(grid.flat[0])
            if start == 0 and grid.size == self.size:
                return self._from_raw(self.data, grid.shape)
            return self._from_raw(self.data[start : start + grid.size], grid.shape)
        return self._from_raw(_gather(self.data, grid), grid.shape)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = _lift(inputs)
        if method != "__call__" or kwargs:
            return NotImplemented
        if ufunc is np.matmul:
            return _matmul(inputs[0], inputs[1])
        op = self._UFUNCS.get(ufunc)
        if op is None:
            return NotImplemented
        if len(inputs) == 1:
            return self._from_raw(op(inputs[0].data), inputs[0].shape)
        a, b = inputs
        sa, sb = _shape(a), _shape(b)
        out_shape = np.broadcast_shapes(sa, sb)
        if math.prod(out_shape) == 0:
            return _zeros(_result_ctor(a, b), out_shape)
        fa = _ufunc_operand(a, sa, out_shape)
        fb = _ufunc_operand(b, sb, out_shape)
        return self._from_raw(op(fa, fb), out_shape)

    def __array_function__(self, func, types, args, kwargs):
        args = _lift(args)
        handler = _ARRAY_FUNCTIONS.get(func)
        if handler is None:
            return NotImplemented
        return handler(*args, **kwargs)

    def __repr__(self) -> str:
        return f"CasadiTensor(shape={self.shape}, type={type(self.data).__name__})"


_wrap = CasadiTensor._from_raw


def _ufunc_operand(x, shape: tuple[int, ...], out_shape: tuple[int, ...]):
    if isinstance(x, CasadiTensor):
        # CasADi broadcasts (1, 1) scalars natively against any column vector.
        return (
            x.data
            if (shape == out_shape or x.size == 1)
            else x._broadcast_data(out_shape)
        )
    if np.ndim(x) == 0:
        return float(x)
    return _to_vec(x, out_shape)


def _concatenate(xs, axis: int = 0) -> CasadiTensor:
    shapes = [_shape(x) for x in xs]
    axis = axis % len(shapes[0])
    outer = math.prod(shapes[0][:axis])
    trail = math.prod(shapes[0][axis + 1 :])
    out_shape = (
        shapes[0][:axis] + (sum(s[axis] for s in shapes),) + shapes[0][axis + 1 :]
    )
    if math.prod(out_shape) == 0:
        return _zeros(_result_ctor(*xs), out_shape)
    if outer == 1:
        return _wrap(cs.vertcat(*(_to_vec(x) for x in xs)), out_shape)
    # Column-major (inner, outer) stores each outer slice as one column, so vertcat joins
    # blocks along `axis` for every outer slice in a single op.
    blocks = [
        cs.reshape(_to_vec(x), s[axis] * trail, outer) for x, s in zip(xs, shapes)
    ]
    return _wrap(cs.vec(cs.vertcat(*blocks)), out_shape)


def _stack(xs, axis: int = 0) -> CasadiTensor:
    shapes = [_shape(x) for x in xs]
    axis = axis % (len(shapes[0]) + 1)
    return _concatenate(
        [_reshape_any(x, s[:axis] + (1,) + s[axis:]) for x, s in zip(xs, shapes)],
        axis=axis,
    )


def _broadcast_to(x: CasadiTensor, shape) -> CasadiTensor:
    shape = (int(shape),) if _is_int(shape) else tuple(int(d) for d in shape)
    if len(shape) < x.ndim or np.broadcast_shapes(x.shape, shape) != shape:
        raise ValueError(
            f"Cannot broadcast CasadiTensor of shape {x.shape} to {shape}."
        )
    return _wrap(x._broadcast_data(shape), shape)


def _transpose(x: CasadiTensor, axes=None) -> CasadiTensor:
    perm = (
        tuple(range(x.ndim - 1, -1, -1))
        if axes is None
        else tuple(a % x.ndim for a in axes)
    )
    out_shape = tuple(x.shape[i] for i in perm)
    if x.size == 0:
        return _zeros(type(x.data), out_shape)
    if x.size == 1 or perm == tuple(range(x.ndim)):
        return _wrap(x.data, out_shape)
    if x.ndim == 2:
        return _wrap(cs.vec(_c_to_matrix(x.data, *x.shape)), out_shape)
    return _wrap(_gather(x.data, np.transpose(_index_grid(x.shape), perm)), out_shape)


def _swapaxes(x: CasadiTensor, axis1: int, axis2: int) -> CasadiTensor:
    a1, a2 = axis1 % x.ndim, axis2 % x.ndim
    if a1 == a2:
        return x
    perm = list(range(x.ndim))
    perm[a1], perm[a2] = perm[a2], perm[a1]
    return _transpose(x, perm)


def _reshape(x: CasadiTensor, newshape, order: str = "C") -> CasadiTensor:
    return x.reshape(newshape) if order == "C" else NotImplemented


def _sum(
    x: CasadiTensor, axis: int | None = None, keepdims: bool = False
) -> CasadiTensor:
    if axis is None:
        out_shape = (1,) * x.ndim if keepdims else ()
        return (
            _zeros(type(x.data), out_shape)
            if x.size == 0
            else _wrap(cs.sum1(x.data), out_shape)
        )
    if not _is_int(axis):
        return NotImplemented
    ax = int(axis) % x.ndim
    outer, k, inner = math.prod(x.shape[:ax]), x.shape[ax], math.prod(x.shape[ax + 1 :])
    out_shape = x.shape[:ax] + ((1,) if keepdims else ()) + x.shape[ax + 1 :]
    if math.prod(out_shape) == 0 or k == 0:
        return _zeros(type(x.data), out_shape)
    if inner == 1:
        return _wrap(cs.sum1(cs.reshape(x.data, k, outer)).T, out_shape)
    if outer == 1:
        return _wrap(cs.sum2(cs.reshape(x.data, inner, k)), out_shape)
    gathered = _gather(x.data, np.moveaxis(_index_grid(x.shape), ax, -1))
    return _wrap(cs.sum1(cs.reshape(gathered, k, outer * inner)).T, out_shape)


def _matmul(a, b) -> CasadiTensor:
    sa, sb = _shape(a), _shape(b)
    a_1d, b_1d = len(sa) == 1, len(sb) == 1
    if a_1d:
        sa = (1,) + sa
        a = _reshape_any(a, sa)
    if b_1d:
        sb = sb + (1,)
        b = _reshape_any(b, sb)

    m, k = sa[-2], sa[-1]
    if sb[-2] != k:
        raise ValueError(f"matmul shape mismatch: {sa} @ {sb}")
    n = sb[-1]
    batch = np.broadcast_shapes(sa[:-2], sb[:-2])
    out_shape = batch + (m, n)
    if a_1d:
        out_shape = out_shape[:-2] + (out_shape[-1],)
    if b_1d:
        out_shape = out_shape[:-1]

    B = math.prod(batch)
    if B * m * n == 0 or k == 0:
        return _zeros(_result_ctor(a, b), out_shape)

    # C-order (m, k) reshaped column-major as (k, m) is A^T, so C^T = B^T @ A^T gives
    # C-order C directly via cs.vec(cs.mtimes(B_T, A_T)) with zero transposes.
    if B == 1 or (len(sb) == 2 and sa[:-2] == batch):
        return _wrap(
            cs.vec(
                cs.mtimes(
                    cs.reshape(_to_vec(b), n, k), cs.reshape(_to_vec(a), k, B * m)
                )
            ),
            out_shape,
        )

    a_full = _to_vec(a, batch + (m, k))
    if n == 1:
        b_full = _to_vec(b, batch + (k, 1))
        a_rep = cs.reshape(a_full, k, B * m)
        b_rep = cs.reshape(cs.repmat(cs.reshape(b_full, k, B), m, 1), k, B * m)
        return _wrap(cs.sum1(a_rep * b_rep).T, out_shape)

    a_rep = cs.reshape(cs.repmat(cs.reshape(a_full, k, B * m), n, 1), k, B * m * n)
    if isinstance(b, CasadiTensor):
        idx_b = np.broadcast_to(
            np.swapaxes(_index_grid((B, k, n)), -1, -2)[:, None, :, :], (B, m, n, k)
        )
        b_rep = cs.reshape(
            _gather(b._broadcast_data(batch + (k, n)), idx_b), k, B * m * n
        )
    else:
        b_arr = np.broadcast_to(np.asarray(b, dtype=np.float64), batch + (k, n))
        b_arr = np.broadcast_to(
            np.swapaxes(b_arr, -1, -2).reshape(B, 1, n, k), (B, m, n, k)
        )
        b_rep = cs.reshape(cs.DM(b_arr.ravel(order="C")), k, B * m * n)
    return _wrap(cs.sum1(a_rep * b_rep).T, out_shape)


def _solve(A, b) -> CasadiTensor:
    sa, sb = _shape(A), _shape(b)
    b_1d = len(sb) == 1
    if b_1d:
        sb = sb + (1,)
        b = _reshape_any(b, sb)
    n, k = sa[-1], sb[-1]
    batch = np.broadcast_shapes(sa[:-2], sb[:-2])
    out_shape = batch + (n,) if b_1d else batch + (n, k)
    B = math.prod(batch)
    if B * n * k == 0:
        return _zeros(_result_ctor(A, b), out_shape)
    a_blocks = (
        [_to_vec(A)] if B == 1 else cs.vertsplit(_to_vec(A, batch + (n, n)), n * n)
    )
    b_blocks = (
        [_to_vec(b)] if B == 1 else cs.vertsplit(_to_vec(b, batch + (n, k)), n * k)
    )
    solved = [
        _flat_c_order(cs.solve(_c_to_matrix(ai, n, n), _c_to_matrix(bi, n, k)))
        for ai, bi in zip(a_blocks, b_blocks)
    ]
    return _wrap(solved[0] if B == 1 else cs.vertcat(*solved), out_shape)


_ARRAY_FUNCTIONS = {
    np.concatenate: _concatenate,
    np.stack: _stack,
    np.broadcast_to: _broadcast_to,
    np.swapaxes: _swapaxes,
    np.transpose: _transpose,
    np.reshape: _reshape,
    np.sum: _sum,
    np.matmul: _matmul,
    np.linalg.solve: _solve,
}
