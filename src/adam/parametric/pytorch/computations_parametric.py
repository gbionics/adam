# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from adam.core.kindyn import DEFAULT_GRAVITY
from adam.parametric.computations_base import KinDynParametricBase
from adam.pytorch.torch_like import SpatialMath


class KinDynComputationsParametric(KinDynParametricBase):
    """Parametric kinematics and dynamics using PyTorch for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float64,
        root_link: str | None = None,
        gravity: Sequence[float] | Any = DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring (str): either path or string of the urdf
            joints_name_list (list[str]): list of the actuated joints
            links_name_list (list[str]): list of parametric links
            device (torch.device, optional): device of the returned tensors. Defaults to CUDA if available, else CPU.
            dtype (torch.dtype, optional): floating point type of the returned tensors. Defaults to torch.float64.
            root_link (str, optional): Deprecated. The root link is automatically chosen as the link with no parent in the URDF. Defaults to None.
            gravity (optional): gravity as a spatial acceleration.
        """
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(dtype=dtype, device=device),
            root_link=root_link,
            gravity=gravity,
        )
