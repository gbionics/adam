# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import numpy as np
import torch

from adam.core.array_api_math import spec_from_reference
from adam.core.backends import TorchOps
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase
from adam.pytorch.torch_like import SpatialMath


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using Pytorch for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list = None,
        device: torch.device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        ),
        dtype: torch.dtype = torch.float32,
        root_link: str = None,
        gravity: torch.Tensor | np.ndarray = np.array(DEFAULT_GRAVITY),
    ) -> None:
        """
        Args:
            urdfstring (str): path/string of a URDF or a MuJoCo MjModel.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list): list of the actuated joints
            device (torch.device): device of the returned tensors
            dtype (torch.dtype): floating point type of the returned tensors
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the URDF is used.
        """
        ref = torch.tensor(0.0, dtype=dtype, device=device)
        math = SpatialMath(spec=spec_from_reference(ref))
        super().__init__(
            urdfstring,
            joints_name_list,
            root_link,
            gravity,
            math,
            TorchOps(dtype, device),
        )
