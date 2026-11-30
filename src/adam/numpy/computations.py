# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import numpy as np

from adam.core.array_api_math import spec_from_reference
from adam.core.backends import NumpyOps
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase
from adam.numpy.numpy_like import SpatialMath


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using NumPy for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list = None,
        dtype: np.dtype = np.float64,
        root_link: str = None,
        gravity: np.array = np.array(DEFAULT_GRAVITY),
    ) -> None:
        """
        Args:
            urdfstring (str): path/string of a URDF or a MuJoCo MjModel
            joints_name_list (list): list of the actuated joints
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the URDF is used.
        """
        math = SpatialMath(spec_from_reference(np.array(0.0, dtype=dtype)))
        super().__init__(
            urdfstring, joints_name_list, root_link, gravity, math, NumpyOps(dtype)
        )
