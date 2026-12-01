# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import numpy as np

from adam.core.backends import NumpyOps
from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath):
    """NumPy backend for :class:`~adam.core.spatial_math.SpatialMath`."""

    def __init__(self, dtype=np.float64):
        super().__init__(NumpyOps(dtype=dtype))
