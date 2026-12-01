# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase
from adam.pytorch.torch_like import TorchOps, default_device


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using PyTorch for Floating Base systems."""

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        root_link: str | None = None,
        gravity: Sequence[float] | Any = DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring: path/string of a URDF, a MuJoCo MjModel, or a USD stage/dict.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list[str], optional): list of the actuated joints.
            device (torch.device, optional): device of the returned tensors. Defaults to CUDA if available, else CPU.
            dtype (torch.dtype): floating point type of the returned tensors.
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the model is used.
            gravity (optional): gravity as a spatial acceleration.
        """
        super().__init__(
            urdfstring,
            joints_name_list,
            root_link,
            gravity,
            TorchOps(dtype, default_device(device)),
        )
