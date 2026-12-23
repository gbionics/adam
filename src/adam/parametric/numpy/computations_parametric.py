# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from adam.numpy.numpy_like import SpatialMath
from adam.parametric.computations_base import KinDynParametricBase


class KinDynComputationsParametric(KinDynParametricBase[np.ndarray]):
    """Parametric floating-base kinematics and dynamics computations using NumPy."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Any = None,
        dtype: npt.DTypeLike = np.float64,
    ) -> None:
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(dtype=dtype),
            root_link=root_link,
            gravity=gravity,
        )
