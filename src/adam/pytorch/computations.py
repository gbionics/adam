# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import torch

from adam.core.kindyn_base import DEFAULT_GRAVITY, KinDynBase
from adam.model import build_model_factory
from adam.pytorch.spatial_math import SpatialMath


def default_device() -> torch.device:
    """CUDA when available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class KinDynComputations(KinDynBase[torch.Tensor]):
    """Floating-base kinematics and dynamics computations using PyTorch.

    Compatible with autograd and ``torch.compile(..., fullgraph=True)``.
    """

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): Actuated joints. Defaults to all
                the non-fixed joints.
            device (torch.device | str | None, optional): Defaults to CUDA when available,
                otherwise CPU.
            dtype (torch.dtype, optional): Floating-point dtype.
            root_link (str | None, optional): Link to use as floating base. Defaults to the
                link without a parent.
            gravity (Any, optional): 6D gravity vector.
        """
        math = SpatialMath(dtype, device or default_device())
        factory = build_model_factory(urdfstring, math)
        super().__init__(factory, joints_name_list, root_link, gravity)
