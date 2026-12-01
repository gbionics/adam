# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import torch

from adam.core.backends import TorchOps
from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath):
    """PyTorch backend for :class:`~adam.core.spatial_math.SpatialMath`."""

    def __init__(self, dtype=torch.float32, device=None):
        super().__init__(
            TorchOps(
                dtype=dtype,
                device=torch.device("cpu") if device is None else device,
            )
        )
