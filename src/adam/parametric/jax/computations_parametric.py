# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from adam.core.kindyn_base import DEFAULT_GRAVITY
from adam.jax.spatial_math import SpatialMath
from adam.parametric.computations_base import KinDynParametricBase


class KinDynComputationsParametric(KinDynParametricBase[jax.Array]):
    """Parametric floating-base kinematics and dynamics computations using JAX."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
        dtype: Any = jnp.float64,
    ) -> None:
        super().__init__(
            urdfstring,
            joints_name_list,
            links_name_list,
            SpatialMath(dtype),
            root_link,
            gravity,
        )
