# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from typing import Sequence, Union

import casadi as cs

from adam.core.backends import CasadiOps
from adam.core.spatial_math import SpatialMath as _SpatialMath


def _concat_2d(arrs: Sequence[Union[cs.SX, cs.DM]], axis: int):
    if axis in {-2, 0}:
        return cs.vertcat(*arrs)
    if axis in {-1, 1}:
        return cs.horzcat(*arrs)
    raise NotImplementedError(f"CasADi concatenation not implemented for axis={axis}")


class SpatialMath(_SpatialMath):
    """CasADi backend for :class:`~adam.core.spatial_math.SpatialMath` (2-D matrices)."""

    def __init__(self, spec=None):
        super().__init__(CasadiOps(output_type=spec))

    def _as_vec(self, x):
        a = super()._as_vec(x)
        return a[0] if a.ndim == 2 and a.shape[0] == 1 else a

    def _as_scalar(self, x):
        a = self._as_ops(x)
        return a.reshape(()) if a.size == 1 else a

    def vertcat(self, *x):
        return cs.vertcat(*[self.asarray(xi) for xi in x])

    def stack(self, x, axis: int = 0):
        return _concat_2d([self.asarray(xi) for xi in x], axis)

    def concatenate(self, x, axis: int = 0):
        return _concat_2d([self.asarray(xi) for xi in x], axis)
