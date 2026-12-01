"""Array ops used by :class:`~adam.core.rbd_algorithms.RBDAlgorithms`, one thin class per backend.

Each instance is bound to a dtype and a device once, so the algorithms never call
``array_namespace`` or convert constants inside the hot path. Nothing here
synchronizes with the host, which keeps the algorithms usable with CUDA graphs,
``torch.compile`` and ``jax.jit``.
"""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np


class _Ops:
    """Defaults for backends whose engine arrays are already the user's arrays."""

    def output(self, x):
        """Array returned to the user."""
        return x

    def precision(self):
        return nullcontext()


class NumpyOps(_Ops):
    eager = True  # values are concrete, so data-dependent checks are free

    def __init__(self, dtype=np.float64, device=None):
        self.dtype = np.dtype(dtype)
        self.xp = np

    def asarray(self, x):
        return np.asarray(x, dtype=self.dtype)

    def const(self, x: np.ndarray):
        return np.asarray(x, dtype=self.dtype)

    def index(self, x: np.ndarray):
        return np.asarray(x, dtype=np.int64)

    def cat(self, xs, axis=-1):
        return np.concatenate(xs, axis=axis)

    def stack(self, xs, axis=0):
        return np.stack(xs, axis=axis)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.dtype)

    def expand(self, x, shape):
        return np.broadcast_to(x, shape)

    def matmul(self, a, b):
        return a @ b

    def swap(self, x):
        return np.swapaxes(x, -1, -2)

    def solve(self, A, b):
        return np.linalg.solve(A, b)

    def sin(self, x):
        return np.sin(x)

    def cos(self, x):
        return np.cos(x)

    def any(self, x) -> bool:
        return bool(np.any(x))


class CasadiOps(NumpyOps):
    """CasADi SX expressions laid out as NumPy object arrays.

    CasADi matrices are 2-D, so the engine works on arrays of scalar SX expressions and
    NumPy provides the N-D layout. Numeric inputs stay float arrays and build no graph.
    CasADi vectors are columns: they enter as 1-D arrays and leave as ``(n, 1)``.
    """

    eager = False

    def __init__(self):
        import casadi as cs

        super().__init__(np.float64)
        self._cs = cs
        self._sin = np.frompyfunc(cs.sin, 1, 1)
        self._cos = np.frompyfunc(cs.cos, 1, 1)
        self._mtimes = self._batched(cs.mtimes, "(m,k),(k,n)->(m,n)")
        self._solve = self._batched(cs.solve, "(n,n),(n,k)->(n,k)")

    def asarray(self, x):
        if isinstance(x, self._cs.MX):
            raise ValueError(
                "CasADi MX is not supported here: call the matching *_fun() function with MX."
            )
        if isinstance(x, (self._cs.SX, self._cs.DM)):
            x = self._entries(x)
            x = x[:, 0] if x.shape[1] == 1 else x
        x = np.asarray(x)
        return x if x.dtype == object else np.asarray(x, dtype=self.dtype)

    def output(self, x):
        x = x[:, None] if x.ndim == 1 else x
        return self._cs.SX(self._cs.blockcat(x.tolist()))

    def matmul(self, a, b):
        # One CasADi product per matrix: far fewer Python calls than per-entry products.
        if a.dtype != object and b.dtype != object:
            return a @ b
        if a.ndim == 1:
            return self.matmul(a[None], b)[..., 0, :]
        if b.ndim == 1:
            return self.matmul(a, b[:, None])[..., 0]
        return self._mtimes(a, b)

    def solve(self, A, b):
        if A.dtype != object and b.dtype != object:
            return super().solve(A, b)
        return self._solve(A, b)

    def sin(self, x):
        return self._sin(x) if x.dtype == object else np.sin(x)

    def cos(self, x):
        return self._cos(x) if x.dtype == object else np.cos(x)

    def _batched(self, f, signature: str):
        """``f`` (a CasADi function of two matrices) over stacks of matrices."""

        def apply(a, b):
            return self._entries(f(self.output(a), self.output(b)))

        return np.vectorize(apply, otypes=[object], signature=signature)

    def _entries(self, x):
        """2-D array with the entries of an SX (object) or DM (float) matrix."""
        if isinstance(x, self._cs.DM):
            return x.full()
        entries = np.fromiter(x.elements(), dtype=object, count=x.numel())
        return entries.reshape(x.shape, order="F")


class TorchOps(_Ops):
    eager = False

    def __init__(self, dtype=None, device=None):
        import torch

        self.xp = torch
        self.dtype = torch.float32 if dtype is None else dtype
        self.device = device

    def asarray(self, x):
        # `.to` keeps the autograd graph; it is a no-op when dtype and device already match.
        if self.xp.is_tensor(x):
            return x.to(device=self.device, dtype=self.dtype)
        return self.xp.as_tensor(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.as_tensor(np.array(x), dtype=self.xp.int64, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.cat(xs, dim=axis)

    def stack(self, xs, axis=0):
        return self.xp.stack(xs, dim=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype, device=self.device)

    def expand(self, x, shape):
        return x.expand(shape)

    def matmul(self, a, b):
        # cuBLAS is slow on huge batches of tiny matrices; the broadcast product below is
        # fused into a single kernel by the compiler instead.
        if (
            self.xp.compiler.is_compiling()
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
        return self.xp.linalg.inv_ex(A).inverse @ b

    def sin(self, x):
        return self.xp.sin(x)

    def cos(self, x):
        return self.xp.cos(x)

    def any(self, x) -> bool:
        return bool(self.xp.any(x))


class JaxOps(_Ops):
    eager = False

    def __init__(self, dtype=None, device=None):
        import jax
        import jax.numpy as jnp

        self.xp = jnp
        self.dtype = jnp.float64 if dtype is None else dtype
        self.device = device
        self._highest = jax.lax.Precision.HIGHEST
        self._jax = jax

    def asarray(self, x):
        # Arrays and tracers keep their placement: forwarding `device=` to jnp.asarray
        # breaks under vmap/jvp (the tracer sharding has no `spec`).
        if isinstance(x, self._jax.Array):
            return x.astype(self.dtype)
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def const(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.dtype, device=self.device)

    def index(self, x: np.ndarray):
        return self.xp.asarray(x, dtype=self.xp.int32, device=self.device)

    def cat(self, xs, axis=-1):
        return self.xp.concatenate(xs, axis=axis)

    def stack(self, xs, axis=0):
        return self.xp.stack(xs, axis=axis)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype)

    def expand(self, x, shape):
        return self.xp.broadcast_to(x, shape)

    def matmul(self, a, b):
        # float32 matmuls default to reduced precision on GPU/TPU.
        return self.xp.matmul(a, b, precision=self._highest)

    def swap(self, x):
        return self.xp.swapaxes(x, -1, -2)

    def solve(self, A, b):
        return self.xp.linalg.solve(A, b)

    def sin(self, x):
        return self.xp.sin(x)

    def cos(self, x):
        return self.xp.cos(x)

    def any(self, x) -> bool:
        return bool(self.xp.any(x))

    def precision(self):
        """Context ensuring full matmul precision on GPU/TPU."""
        return self._jax.default_matmul_precision("highest")


def ops_from_math(math) -> _Ops:
    """Resolve an ``_Ops`` instance from a ``SpatialMath`` or return an existing ``_Ops``."""
    if isinstance(math, _Ops):
        return math
    factory = getattr(math, "factory", None)
    xp = getattr(factory, "_xp", None)
    if xp is not None:
        dtype = getattr(factory, "_dtype", None)
        device = getattr(factory, "_device", None)
        module = getattr(xp, "__name__", "")
        if module.startswith("jax"):
            return JaxOps(dtype=dtype, device=device)
        if module == "torch" or module.endswith(".torch"):
            return TorchOps(dtype=dtype, device=device)
        if xp is np or module == "numpy" or module.endswith(".numpy"):
            return NumpyOps(dtype=np.float64 if dtype is None else dtype)
    if type(math).__module__.startswith("adam.casadi"):
        return CasadiOps()
    raise TypeError(f"Unsupported backend math object: {type(math)!r}")


def to_numpy(x) -> np.ndarray:
    """Host float64 copy of a numeric array (used for static model data only)."""
    x = getattr(x, "array", x)
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    elif type(x).__module__.startswith("casadi"):
        import casadi as cs

        x = cs.DM(x).full()
    return np.asarray(x, dtype=np.float64)
