# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import casadi as cs
import numpy as np

from adam.casadi.casadi_tensor import CasadiTensor
from adam.core.backends import _NumpyProtocolOps, _contains_any, register_to_numpy
from adam.core.spatial_math import SpatialMath as _SpatialMath

_CASADI_TYPES = (CasadiTensor, cs.SX, cs.MX, cs.DM)

register_to_numpy(cs.DM, lambda x: x.full())
register_to_numpy(cs.SX, lambda x: cs.evalf(x).full())
register_to_numpy(cs.MX, lambda x: cs.evalf(x).full())


class CasadiOps(_NumpyProtocolOps):
    """CasADi ``SX``/``MX`` ops backed by :class:`~adam.casadi.casadi_tensor.CasadiTensor`.

    Numeric inputs stay plain NumPy float arrays and build no graph. Symbolic inputs enter
    as :class:`CasadiTensor` (a flat C-order ``SX``/``MX`` vector with shape metadata) and
    dispatch through NumPy's ``__array_ufunc__`` / ``__array_function__`` protocols, so all
    NumPy-based operations work directly on both ``cs.SX`` and ``cs.MX``.
    CasADi vectors are columns: they enter as 1-D arrays and leave as ``(n, 1)``.
    """

    eager = False

    def __init__(self, output_type=None):
        super().__init__()
        self._output_type = cs.SX if output_type is None else output_type

    def _asarray_elem(self, e):
        if isinstance(e, (cs.SX, cs.MX)) and e.shape == (1, 1):
            return CasadiTensor(e, ())
        if isinstance(e, cs.DM) and e.shape == (1, 1):
            return np.asarray(float(e), dtype=self.dtype)
        return self.asarray(e)

    def asarray(self, x):
        if isinstance(x, CasadiTensor):
            return x
        if isinstance(x, (cs.SX, cs.MX)):
            shape = (x.shape[0],) if x.shape[1] == 1 else x.shape
            return CasadiTensor(x, shape)
        if isinstance(x, cs.DM):
            arr = x.full()
            return arr[:, 0] if arr.shape[1] == 1 else arr
        if (
            isinstance(x, (list, tuple))
            and x
            and _contains_any(x, lambda v: isinstance(v, _CASADI_TYPES))
        ):
            return self.stack([self._asarray_elem(e) for e in x])
        return np.asarray(x, dtype=self.dtype)

    def output(self, x):
        if isinstance(x, CasadiTensor):
            return x.to_casadi()
        if np.ndim(x) == 0:
            return self._output_type(float(x))
        x = x[:, None] if x.ndim == 1 else x
        return self._output_type(x)


class SpatialMath(_SpatialMath):
    """CasADi binding of the spatial objects (2-D matrices)."""

    def __init__(self, spec=None):
        super().__init__(CasadiOps(output_type=spec))

    def scalar(self, x):
        # CasADi has no 0-D matrices: a 1x1 matrix is a scalar here.
        a = self.asarray(x)
        return a.reshape(()) if a.size == 1 else a
