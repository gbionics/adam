# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import jax.numpy as jnp

from adam.core.backends import JaxOps
from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath):
    """JAX backend for :class:`~adam.core.spatial_math.SpatialMath`."""

    def __init__(self, dtype=jnp.float64, device=None):
        super().__init__(JaxOps(dtype=dtype, device=device))
