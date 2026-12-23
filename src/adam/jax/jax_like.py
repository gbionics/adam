# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from typing import Any

import jax
import jax.numpy as jnp

from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath[jax.Array]):
    """Spatial algebra on JAX arrays."""

    xp = jnp

    def __init__(self, dtype: Any = jnp.float64) -> None:
        super().__init__(dtype)
