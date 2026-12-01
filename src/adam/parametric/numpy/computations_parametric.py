# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from adam.core.kindyn import DEFAULT_GRAVITY
from adam.numpy.numpy_like import SpatialMath
from adam.parametric.computations_base import KinDynParametricBase


class KinDynComputationsParametric(KinDynParametricBase):
    """Parametric kinematics and dynamics using NumPy for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Sequence[float] | Any = DEFAULT_GRAVITY,
        dtype: np.dtype = np.float64,
    ) -> None:
        """
        Args:
            urdfstring (str): either path or string of the urdf
            joints_name_list (list[str]): list of the actuated joints
            links_name_list (list[str]): list of parametric links
            root_link (str, optional): Deprecated. The root link is automatically chosen as the link with no parent in the URDF. Defaults to None.
            gravity (optional): gravity as a spatial acceleration.
            dtype (np.dtype, optional): floating point type of the returned arrays. Defaults to np.float64.
        """
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(dtype=dtype),
            root_link=root_link,
            gravity=gravity,
        )
