# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import torch

from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath[torch.Tensor]):
    """Spatial algebra on PyTorch tensors, compatible with ``torch.compile``."""

    xp = torch

    def __init__(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        super().__init__(dtype)

    def preserve_dtype(self) -> torch.autocast:
        # Autocast would run the matrix products in 16 bits.
        return torch.autocast(self.device.type, enabled=False)

    def asarray(self, x: Any) -> torch.Tensor:
        # Sequences are stacked so that tensor entries keep their autograd history.
        if isinstance(x, (list, tuple)) and len(x) > 0:
            return torch.stack([self.asarray(item) for item in x])
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def zeros(self, *shape: int) -> torch.Tensor:
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def eye(self, n: int) -> torch.Tensor:
        return torch.eye(n, dtype=self.dtype, device=self.device)

    def cross(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Unlike NumPy, torch.linalg.cross does not broadcast the number of dimensions.
        return torch.linalg.cross(*torch.broadcast_tensors(a, b))
