# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from dataclasses import dataclass

import torch

from adam.core.array_api_math import (
    ArrayAPISpatialMath,
    ArrayAPIFactory,
    ArrayAPILike,
    ArraySpec,
)


@dataclass
class TorchLike(ArrayAPILike):
    """Class wrapping pyTorch types"""

    array: torch.Tensor


class TorchLikeFactory(ArrayAPIFactory):

    def __init__(self, spec: ArraySpec | None = None):
        if spec is None:
            super().__init__(
                TorchLike, torch, dtype=torch.float32, device=torch.device("cpu")
            )
        else:
            super().__init__(TorchLike, spec.xp, dtype=spec.dtype, device=spec.device)
        self.xp = torch

    def asarray(self, x) -> TorchLike:
        if torch.is_tensor(x):
            return self._like(x.to(device=self._device, dtype=self._dtype))
        return self._like(torch.as_tensor(x, dtype=self._dtype, device=self._device))


class SpatialMath(ArrayAPISpatialMath):
    def __init__(self, spec: ArraySpec | None = None):
        super().__init__(TorchLikeFactory(spec=spec))

    def solve(self, A: ArrayAPILike, B: ArrayAPILike) -> ArrayAPILike:
        """Override solve to use torch.linalg.solve directly to avoid array_api_compat bug"""
        return self.factory.asarray(torch.linalg.solve(A.array, B.array))
