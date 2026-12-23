# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import torch

from adam.core.kindyn_base import KinDynBase
from adam.pytorch.torch_like import SpatialMath


class KinDynComputations(KinDynBase[torch.Tensor]):
    """Floating-base kinematics and dynamics computations using PyTorch.

    Operates directly on native ``torch.Tensor`` values and is fully compatible
    with ``torch.compile(..., fullgraph=True)`` and autograd.
    """

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        root_link: str | None = None,
        gravity: Any = None,
    ) -> None:
        """Initialize PyTorch kinematics and dynamics computations.

        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): List of actuated joint names.
            device (torch.device | str | None, optional): Target PyTorch device.
                Defaults to CUDA when available, otherwise CPU.
            dtype (torch.dtype, optional): Floating-point dtype. Defaults to ``torch.float32``.
            root_link (str | None, optional): Link to use as floating base.
            gravity (Any, optional): 6D gravity vector. Defaults to standard Earth gravity.
        """
        resolved_device = (
            (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
            if device is None
            else torch.device(device)
        )
        super().__init__(
            urdfstring=urdfstring,
            math=SpatialMath(dtype=dtype, device=resolved_device),
            joints_name_list=joints_name_list,
            root_link=root_link,
            gravity=gravity,
        )
