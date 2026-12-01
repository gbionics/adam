# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import torch

from adam.core.backends import TorchOps
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using Pytorch for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list = None,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
        root_link: str = None,
        gravity=DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring (str): path/string of a URDF or a MuJoCo MjModel.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list): list of the actuated joints
            device (torch.device, optional): device of the returned tensors. Defaults to CUDA if available, else CPU.
            dtype (torch.dtype): floating point type of the returned tensors
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the URDF is used.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        super().__init__(
            urdfstring,
            joints_name_list,
            root_link,
            gravity,
            TorchOps(dtype, device),
        )
