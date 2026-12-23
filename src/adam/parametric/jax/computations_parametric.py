# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from adam.jax.jax_like import SpatialMath
from adam.parametric.computations_base import KinDynParametricBase


class KinDynComputationsParametric(KinDynParametricBase[jax.Array]):
    """Parametric floating-base kinematics and dynamics computations using JAX."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Any = None,
        dtype: Any = jnp.float64,
    ) -> None:
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(dtype=dtype),
            root_link=root_link,
            gravity=gravity,
        )
