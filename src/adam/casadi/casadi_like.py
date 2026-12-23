# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, TypeAlias

import casadi as cs
import numpy as np

from adam.core.array_ops import ArrayOps, normalize_shape, register_to_numpy
from adam.core.spatial_math import SpatialMath as _SpatialMath


def _casadi_array_interface_to_numpy(x: cs.ArrayInterface) -> np.ndarray:
    raw = x.to_casadi()
    arr = raw.full() if isinstance(raw, cs.DM) else cs.evalf(raw).full()
    return arr.reshape(x.shape)


register_to_numpy(cs.DM, lambda x: x.full())
register_to_numpy(cs.SX, lambda x: cs.evalf(x).full())
register_to_numpy(cs.MX, lambda x: cs.evalf(x).full())
register_to_numpy(cs.ArrayInterface, _casadi_array_interface_to_numpy)

CasadiArray: TypeAlias = cs.DM | cs.SX | cs.MX
CasadiSymbolicType: TypeAlias = type[cs.SX] | type[cs.MX]
TransformSpec: TypeAlias = bool | list[Any] | None

_CASADI_TYPES: Final[tuple[type, ...]] = (cs.DM, cs.SX, cs.MX)
_SYMBOLIC_TYPES: Final[tuple[type, ...]] = (cs.SX, cs.MX)

DEFAULT_F_OPTS: Final[dict[str, Any]] = {
    "jit": False,
    "jit_options": {"flags": "-Ofast"},
    "cse": True,
}
DEFAULT_TRANSFORM_PIPELINE: Final[list[list[str]]] = [
    ["simplify", "const_folding", "ref_count", "cse"]
]


def validate_symbolic_type(symbolic_type: type) -> CasadiSymbolicType:
    """Validate that ``symbolic_type`` is either ``casadi.SX`` or ``casadi.MX``."""
    if symbolic_type not in _SYMBOLIC_TYPES:
        raise ValueError(
            f"symbolic_type must be casadi.SX or casadi.MX, got {symbolic_type!r}"
        )
    return symbolic_type


def build_casadi_function(
    name: str,
    inputs: Sequence[Any],
    outputs: Sequence[Any],
    *,
    f_opts: Mapping[str, Any],
    symbolic_type: CasadiSymbolicType,
    transform: TransformSpec = None,
) -> cs.Function:
    """Construct a ``casadi.Function`` and apply CasADi 3.8.2 ``Function.transform`` when requested."""
    unwrapped_outputs = [CasadiOps.to_casadi(o) for o in outputs]
    fn = cs.Function(name, list(inputs), unwrapped_outputs, dict(f_opts))
    if transform is False:
        return fn
    if isinstance(transform, list):
        return fn.transform(transform)
    if transform is True or (transform is None and symbolic_type is cs.MX):
        return fn.transform(DEFAULT_TRANSFORM_PIPELINE)
    return fn


def _wrap(v: CasadiArray, ndim: int) -> cs.ArrayInterface:
    """Copy-free construction of a ``casadi.ArrayInterface`` from a canonical 2D CasADi value."""
    return cs.ArrayInterface._wrap(v, ndim)


def _contains_casadi(x: Any) -> bool:
    if isinstance(x, (cs.ArrayInterface, *_CASADI_TYPES)):
        return True
    if isinstance(x, (list, tuple)):
        return any(_contains_casadi(item) for item in x)
    return False


class CasadiOps(ArrayOps[cs.ArrayInterface]):
    """CasADi 3.8.2 backend operations built directly on ``casadi.ArrayInterface``.

    Supports ``DM``, ``SX``, and ``MX`` uniformly without mutating CasADi global state.
    """

    supports_batching: bool = False

    def __init__(self, symbolic_type: type = cs.SX):
        self.symbolic_type = symbolic_type

    def asarray(self, x: Any) -> cs.ArrayInterface:
        if isinstance(x, cs.ArrayInterface):
            return x
        if isinstance(x, _CASADI_TYPES):
            r, c = x.shape
            if r == 1 and c == 1:
                return _wrap(x, 0)
            if c == 1:
                return _wrap(x.T, 1)
            return _wrap(x, 2)
        if isinstance(x, (list, tuple)):
            if not x:
                return _wrap(cs.DM.zeros(1, 0), 1)
            if _contains_casadi(x):
                elems = [self.asarray(item) for item in x]
                if any(e.ndim == 0 for e in elems):
                    elems = [
                        e.reshape(()) if e.size == 1 and e.ndim > 0 else e
                        for e in elems
                    ]
                return self.stack(elems, axis=0)
            arr = np.asarray(x, dtype=float)
            return self._from_numpy(arr)
        if isinstance(x, np.ndarray):
            return self._from_numpy(x.astype(float, copy=False))
        return _wrap(cs.DM(float(x)), 0)

    @staticmethod
    def _from_numpy(arr: np.ndarray) -> cs.ArrayInterface:
        if arr.ndim == 0:
            return _wrap(cs.DM(float(arr)), 0)
        if arr.ndim == 1:
            if arr.size == 0:
                return _wrap(cs.DM.zeros(1, 0), 1)
            return _wrap(cs.DM(arr.reshape(1, -1)), 1)
        if arr.ndim == 2:
            return _wrap(cs.DM(arr), 2)
        return cs.array(arr)

    def as_matrix(self, x: Any) -> cs.ArrayInterface:
        if isinstance(x, cs.ArrayInterface):
            return x if x.ndim == 2 else _wrap(x.to_casadi(), 2)
        if isinstance(x, _CASADI_TYPES):
            return _wrap(x, 2)
        if _contains_casadi(x):
            arr_cs = self.asarray(x)
            return arr_cs if arr_cs.ndim == 2 else _wrap(arr_cs.to_casadi(), 2)
        arr = np.asarray(x, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return _wrap(cs.DM(arr), 2)

    def as_vector(self, x: Any) -> cs.ArrayInterface:
        if isinstance(x, cs.ArrayInterface):
            return x if x.ndim == 1 else x.reshape((x.size,))
        if isinstance(x, _CASADI_TYPES):
            n = x.numel()
            if n == 0:
                return _wrap(type(x)(1, 0), 1)
            if x.size1() == 1:
                return _wrap(x, 1)
            if x.size2() == 1:
                return _wrap(x.T, 1)
            return _wrap(cs.reshape(x, 1, n), 1)
        if _contains_casadi(x):
            arr_cs = self.asarray(x)
            return arr_cs if arr_cs.ndim == 1 else arr_cs.reshape((arr_cs.size,))
        arr = np.asarray(x, dtype=float).reshape(-1)
        if arr.size == 0:
            return _wrap(cs.DM.zeros(1, 0), 1)
        return _wrap(cs.DM(arr.reshape(1, -1)), 1)

    @staticmethod
    def to_casadi(x: Any) -> CasadiArray:
        return x.to_casadi() if isinstance(x, cs.ArrayInterface) else x

    def zeros(self, *shape: Any) -> cs.ArrayInterface:
        shp = normalize_shape(shape)
        if len(shp) > 2:
            shp = shp[-2:]
        if len(shp) == 0:
            return _wrap(cs.DM.zeros(1, 1), 0)
        if len(shp) == 1:
            return _wrap(cs.DM.zeros(1, shp[0]), 1)
        return _wrap(cs.DM.zeros(shp[0], shp[1]), 2)

    def eye(self, *shape: Any) -> cs.ArrayInterface:
        shp = normalize_shape(shape)
        n = shp[-1]
        return _wrap(cs.DM.eye(n), 2)

    def zeros_like(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.zeros_like(x)

    def ones_like(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.ones_like(x)

    def sin(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.sin(x)

    def cos(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.cos(x)

    def stack(
        self, xs: Sequence[cs.ArrayInterface], axis: int = 0
    ) -> cs.ArrayInterface:
        return np.stack(xs, axis=axis)

    def concatenate(
        self, xs: Sequence[cs.ArrayInterface], axis: int = 0
    ) -> cs.ArrayInterface:
        # CasADi 3.8.2 _nf_concatenate only checks axis in {0, 1, -1} for 2-D arrays;
        # normalize negative axes to [0, nd) so axis=-2 works uniformly.
        nd = max(a.ndim for a in xs)
        norm_axis = axis + nd if axis < 0 else axis
        return np.concatenate(xs, axis=norm_axis)

    def swapaxes(
        self, x: cs.ArrayInterface, axis1: int, axis2: int
    ) -> cs.ArrayInterface:
        return np.swapaxes(x, axis1, axis2)

    def expand_dims(self, x: cs.ArrayInterface, axis: int) -> cs.ArrayInterface:
        # CasADi 3.8.2 ArrayInterface does not dispatch np.expand_dims yet.
        nd = x.ndim + 1
        norm_axis = axis + nd if axis < 0 else axis
        new_shape = x.shape[:norm_axis] + (1,) + x.shape[norm_axis:]
        return x.reshape(new_shape)

    def broadcast_to(
        self, x: cs.ArrayInterface, shape: tuple[int, ...]
    ) -> cs.ArrayInterface:
        return x

    def inv(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.linalg.inv(x)

    def solve(self, a: cs.ArrayInterface, b: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.linalg.solve(a, b)

    # --- Trailing-axis helpers (ArrayInterface does not support Ellipsis/None) ---

    def take_last(self, x: cs.ArrayInterface, idx: int) -> cs.ArrayInterface:
        return x[idx] if x.ndim == 1 else x[:, idx]

    def slice_last(
        self, x: cs.ArrayInterface, start: int | None, stop: int | None
    ) -> cs.ArrayInterface:
        sl = slice(start, stop)
        return x[sl] if x.ndim == 1 else x[:, sl]

    def slice_2d(
        self, x: cs.ArrayInterface, row_key: Any, col_key: Any
    ) -> cs.ArrayInterface:
        return x[row_key, col_key]

    def scalar_mul_matrix(
        self, s: cs.ArrayInterface, m: cs.ArrayInterface
    ) -> cs.ArrayInterface:
        return s * m

    def matvec(self, m: cs.ArrayInterface, v: cs.ArrayInterface) -> cs.ArrayInterface:
        if v.ndim == 2 and v.shape[1] == 1:
            v = v[:, 0]
        return m @ v

    def vec_mul_scalar(
        self, v: cs.ArrayInterface, s: cs.ArrayInterface
    ) -> cs.ArrayInterface:
        if v.ndim == 2 and v.shape[1] == 1:
            v = v[:, 0]
        return v * s


class SpatialMath(_SpatialMath[cs.ArrayInterface]):
    """CasADi SpatialMath."""

    def __init__(self, symbolic_type: CasadiSymbolicType = cs.SX):
        super().__init__(CasadiOps(symbolic_type=symbolic_type))
