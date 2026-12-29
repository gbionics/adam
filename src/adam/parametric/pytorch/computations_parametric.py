# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import torch

from adam.core.kindyn_base import DEFAULT_GRAVITY
from adam.parametric.computations_base import KinDynParametricBase
from adam.pytorch.computations import default_device
from adam.pytorch.spatial_math import SpatialMath


class KinDynComputationsParametric(KinDynParametricBase[torch.Tensor]):
    """Parametric floating-base kinematics and dynamics computations using PyTorch."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
    ) -> None:
        super().__init__(
            urdfstring,
            joints_name_list,
            links_name_list,
            SpatialMath(dtype, device or default_device()),
            root_link,
            gravity,
        )
