# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import torch

from adam.parametric.computations_base import KinDynParametricBase
from adam.pytorch.torch_like import SpatialMath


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
        gravity: Any = None,
    ) -> None:
        resolved_device = (
            (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            if device is None
            else torch.device(device)
        )
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(dtype=dtype, device=resolved_device),
            root_link=root_link,
            gravity=gravity,
        )
