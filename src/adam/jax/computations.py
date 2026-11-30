# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import jax.numpy as jnp
import numpy as np

from adam.core.array_api_math import spec_from_reference
from adam.core.backends import JaxOps
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase
from adam.jax.jax_like import SpatialMath


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using Jax for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list = None,
        dtype: jnp.dtype = jnp.float64,
        root_link: str = None,
        gravity: np.array = np.array(DEFAULT_GRAVITY),
    ) -> None:
        """
        Args:
            urdfstring (str): path/string of a URDF or a MuJoCo MjModel.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list): list of the actuated joints
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the URDF is used.
        """
        math = SpatialMath(spec_from_reference(jnp.array(0.0, dtype=dtype)))
        super().__init__(
            urdfstring, joints_name_list, root_link, gravity, math, JaxOps(dtype)
        )
