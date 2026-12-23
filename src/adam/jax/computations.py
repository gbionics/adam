# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from adam.core.kindyn_base import KinDynBase
from adam.jax.jax_like import SpatialMath


class KinDynComputations(KinDynBase[jax.Array]):
    """Floating-base kinematics and dynamics computations using JAX."""

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        dtype: Any = jnp.float64,
        root_link: str | None = None,
        gravity: Any = None,
    ) -> None:
        """Initialize JAX kinematics and dynamics computations.

        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): List of actuated joint names.
            dtype (Any, optional): Floating-point dtype. Defaults to ``jnp.float64``.
            root_link (str | None, optional): Link to use as floating base.
            gravity (Any, optional): 6D gravity vector. Defaults to standard Earth gravity.
        """
        super().__init__(
            urdfstring=urdfstring,
            math=SpatialMath(dtype=dtype),
            joints_name_list=joints_name_list,
            root_link=root_link,
            gravity=gravity,
        )
