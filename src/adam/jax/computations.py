# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from adam.core.kindyn_base import DEFAULT_GRAVITY, KinDynBase
from adam.jax.spatial_math import SpatialMath
from adam.model import build_model_factory


class KinDynComputations(KinDynBase[jax.Array]):
    """Floating-base kinematics and dynamics computations using JAX."""

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        dtype: Any = jnp.float64,
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): Actuated joints. Defaults to all
                the non-fixed joints.
            dtype (Any, optional): Floating-point dtype.
            root_link (str | None, optional): Link to use as floating base. Defaults to the
                link without a parent.
            gravity (Any, optional): 6D gravity vector.
        """
        factory = build_model_factory(urdfstring, SpatialMath(dtype))
        super().__init__(factory, joints_name_list, root_link, gravity)
