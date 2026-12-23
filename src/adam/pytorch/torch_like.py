# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch

from adam.core.array_ops import ArrayOps, normalize_shape, register_to_numpy
from adam.core.spatial_math import SpatialMath as _SpatialMath

register_to_numpy(torch.Tensor, lambda x: x.detach().cpu().numpy())


def _contains_tensor(x: Any) -> bool:
    if isinstance(x, torch.Tensor):
        return True
    if isinstance(x, (list, tuple)):
        return any(_contains_tensor(item) for item in x)
    return False


class TorchOps(ArrayOps[torch.Tensor]):
    """Native PyTorch backend operations (zero wrappers, torch.compile-friendly)."""

    def __init__(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = torch.device("cpu"),
    ):
        self.dtype = dtype
        self.device = torch.device(device)

    def asarray(self, x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            if x.dtype == self.dtype and x.device == self.device:
                return x
            return x.to(dtype=self.dtype, device=self.device)
        if isinstance(x, (list, tuple)) and _contains_tensor(x):
            elems = [self.asarray(item) for item in x]
            # Normalize 1-element 1D tensors to 0D when mixed with scalar tensors
            if any(e.ndim == 0 for e in elems):
                elems = [e.reshape(()) if e.numel() == 1 else e for e in elems]
            return torch.stack(elems)
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def zeros(self, *shape: Any) -> torch.Tensor:
        return torch.zeros(normalize_shape(shape), dtype=self.dtype, device=self.device)

    def eye(self, *shape: Any) -> torch.Tensor:
        shp = normalize_shape(shape)
        batch, n = shp[:-1], shp[-1]
        base = torch.eye(n, dtype=self.dtype, device=self.device)
        return base if not batch else base.expand(batch + (n, n))

    def zeros_like(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def ones_like(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(x)

    def sin(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x)

    def cos(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cos(x)

    def stack(self, xs: Sequence[torch.Tensor], axis: int = 0) -> torch.Tensor:
        return torch.stack(list(xs), dim=axis)

    def concatenate(self, xs: Sequence[torch.Tensor], axis: int = 0) -> torch.Tensor:
        return torch.cat(list(self._align_batch_dims(xs)), dim=axis)

    def swapaxes(self, x: torch.Tensor, axis1: int, axis2: int) -> torch.Tensor:
        return torch.swapaxes(x, axis1, axis2)

    def expand_dims(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        return torch.unsqueeze(x, dim=axis)

    def broadcast_to(self, x: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.broadcast_to(x, shape)

    def inv(self, x: torch.Tensor) -> torch.Tensor:
        return torch.linalg.inv(x)

    def solve(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(self._align_solve_lhs(a, b), b)

    def cross(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.shape != b.shape:
            a, b = torch.broadcast_tensors(a, b)
        return torch.linalg.cross(a, b, dim=-1)


class SpatialMath(_SpatialMath[torch.Tensor]):
    """PyTorch SpatialMath."""

    def __init__(
        self,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = torch.device("cpu"),
    ):
        super().__init__(TorchOps(dtype=dtype, device=device))
