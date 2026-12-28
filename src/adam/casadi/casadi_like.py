# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import casadi as cs
import numpy as np

from adam.core.array_ops import to_numpy
from adam.core.spatial_math import SpatialMath as _SpatialMath

CasadiArray = cs.DM | cs.SX | cs.MX


@to_numpy.register(cs.DM)
@to_numpy.register(cs.SX)
@to_numpy.register(cs.MX)
def _casadi_to_numpy(x: CasadiArray) -> np.ndarray:
    return cs.evalf(x).full()


@to_numpy.register(cs.ArrayInterface)
def _array_interface_to_numpy(x: cs.ArrayInterface) -> np.ndarray:
    return _casadi_to_numpy(x.to_casadi()).reshape(x.shape)


class SpatialMath(_SpatialMath[cs.ArrayInterface]):
    """Spatial algebra on ``casadi.ArrayInterface``, uniformly over DM, SX and MX.

    ``ArrayInterface`` implements the NumPy protocols but, being limited to two
    dimensions, supports neither batching nor ellipsis indexing.
    """

    xp = np

    def asarray(self, x: Any) -> cs.ArrayInterface:
        if isinstance(x, (list, tuple)) and len(x) > 0:
            return np.stack([self.asarray(item) for item in x])
        if isinstance(x, cs.ArrayInterface):
            return x
        array = cs.array(x)
        return array.reshape(()) if array.size == 1 else array

    def as_vector(self, x: Any) -> cs.ArrayInterface:
        return self.asarray(x).reshape(-1)

    def zeros(self, *shape: int) -> cs.ArrayInterface:
        return cs.array(np.zeros(shape))

    def eye(self, n: int) -> cs.ArrayInterface:
        return cs.array(cs.DM.eye(n))

    def cross(self, a: cs.ArrayInterface, b: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.cross(a, b)

    def mT(self, x: cs.ArrayInterface) -> cs.ArrayInterface:
        return x.T

    def solve(self, a: cs.ArrayInterface, b: cs.ArrayInterface) -> cs.ArrayInterface:
        return np.linalg.solve(a, b)

    def mxv(self, m: cs.ArrayInterface, v: cs.ArrayInterface) -> cs.ArrayInterface:
        return m @ v

    def sxm(self, s: cs.ArrayInterface, m: cs.ArrayInterface) -> cs.ArrayInterface:
        return s * m

    def concatenate(
        self, xs: Sequence[cs.ArrayInterface], axis: int = -1
    ) -> cs.ArrayInterface:
        return np.concatenate(xs, axis=axis)

    def block(self, rows: Sequence[Sequence[cs.ArrayInterface]]) -> cs.ArrayInterface:
        return np.block([list(row) for row in rows])

    def broadcast_to(
        self, x: cs.ArrayInterface, shape: tuple[int, ...]
    ) -> cs.ArrayInterface:
        return x

    def item(self, v: cs.ArrayInterface, i: int) -> cs.ArrayInterface:
        return v[i]

    def segment(self, v: cs.ArrayInterface, start: int, stop: int) -> cs.ArrayInterface:
        return v[start:stop]

    def submatrix(
        self, m: cs.ArrayInterface, rows: slice, cols: slice | int
    ) -> cs.ArrayInterface:
        return m[rows, cols]

    def column(self, v: cs.ArrayInterface) -> cs.ArrayInterface:
        return v.reshape((v.size, 1))
