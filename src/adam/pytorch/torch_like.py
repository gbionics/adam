# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import numpy as np
import torch

from adam.core.backends import _Ops, _contains_any, register_to_numpy
from adam.core.spatial_math import SpatialMath as _SpatialMath

register_to_numpy(torch.Tensor, lambda x: x.detach().cpu().numpy())


def default_device(device: torch.device | str | None = None) -> torch.device:
    """Return ``device`` as a :class:`torch.device`, defaulting to CUDA if available."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class TorchOps(_Ops):
    """PyTorch array ops bound once to a dtype and device."""

    eager = False

    def __init__(self, dtype=None, device=None):
        self.dtype = torch.float32 if dtype is None else dtype
        self.device = device

    def asarray(self, x):
        # `.to` keeps the autograd graph; it is a no-op when dtype and device already match.
        if torch.is_tensor(x):
            return x.to(device=self.device, dtype=self.dtype)
        # Preserve autograd when a Python list/tuple mixes scalars and tensors (e.g. parametric poses/inertias).
        if isinstance(x, (list, tuple)) and _contains_any(x, torch.is_tensor):
            return torch.stack([self.asarray(e) for e in x])
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return torch.as_tensor(np.array(x), dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return torch.as_tensor(np.array(x), dtype=torch.int64, device=self.device)

    def cat(self, xs, axis=-1):
        return torch.cat(xs, dim=axis)

    def stack(self, xs, axis=0):
        return torch.stack(xs, dim=axis)

    def zeros(self, shape):
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def expand(self, x, shape):
        return x.expand(shape)

    def matmul(self, a, b):
        # cuBLAS is slow on huge batches of tiny matrices; the broadcast product below is
        # fused into a single kernel by the compiler instead.
        if (
            torch.compiler.is_compiling()
            and a.ndim >= 2
            and b.ndim >= 2
            and a.shape[-1] <= 6
        ):
            return (a.unsqueeze(-1) * b.unsqueeze(-3)).sum(-2)
        return a @ b

    def swap(self, x):
        return x.transpose(-1, -2)

    def solve(self, A, b):
        # `inv_ex` skips the host-side error check that `linalg.solve` triggers; unlike
        # `linalg.solve`, its forward-mode derivative is also correct under `vmap`.
        return torch.linalg.inv_ex(A).inverse @ b

    def sin(self, x):
        return torch.sin(x)

    def cos(self, x):
        return torch.cos(x)

    def any(self, x) -> bool:
        return bool(torch.any(x))


class SpatialMath(_SpatialMath):
    """PyTorch backend for :class:`~adam.core.spatial_math.SpatialMath`."""

    def __init__(self, dtype=torch.float32, device=None):
        super().__init__(TorchOps(dtype=dtype, device=default_device(device)))
