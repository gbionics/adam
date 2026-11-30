"""Backend-bound spatial algebra for the tensorized dynamics engine."""

from __future__ import annotations

import numpy as np


def _skew3(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _skew_bases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear maps from spatial vectors to skew and spatial cross-product matrices."""
    e = np.eye(3)
    skew = np.stack([_skew3(e[k]).reshape(9) for k in range(3)])
    motion = np.zeros((6, 6, 6))
    for k in range(3):
        motion[k, :3, 3:] = _skew3(e[k])
        motion[3 + k, :3, :3] = motion[3 + k, 3:, 3:] = _skew3(e[k])
    force = -np.swapaxes(motion, -1, -2)
    return skew, motion.reshape(6, 36), force.reshape(6, 36)


class TensorSpatialMath:
    """Spatial-vector operations implemented using a backend's raw array operations."""

    def __init__(self, ops):
        self.ops = ops
        skew, motion, force = _skew_bases()
        self._skew_basis = ops.const(skew)
        self._motion_basis = ops.const(motion)
        self._force_basis = ops.const(force)

    def skew(self, w):
        return self.ops.matmul(w, self._skew_basis).reshape(
            w.shape[:-1] + (3, 3)
        )

    def cross(self, a, b):
        return self.ops.matmul(self.skew(a), b[..., None])[..., 0]

    def motion_cross_matrix(self, v):
        return self.ops.matmul(v, self._motion_basis).reshape(v.shape[:-1] + (6, 6))

    def force_cross_matrix(self, v):
        return self.ops.matmul(v, self._force_basis).reshape(v.shape[:-1] + (6, 6))

    def block_diagonal_rotation(self, R):
        """Return ``diag(R, R)`` for a rotation matrix ``R``."""
        zeros = self.ops.zeros(R.shape)
        return self.ops.cat(
            [self.ops.cat([R, zeros], -1), self.ops.cat([zeros, R], -1)], -2
        )

    def motion_transform(self, R, p):
        """Return ``[[R, skew(p) R], [0, R]]`` for pose ``(R, p)``."""
        cross_term = self.ops.matmul(self.skew(p), R)
        top = self.ops.cat([R, cross_term], -1)
        bottom = self.ops.cat([self.ops.zeros(R.shape), R], -1)
        return self.ops.cat([top, bottom], -2)

    def motion_transform_inverse(self, R, p):
        R_transpose = self.ops.swap(R)
        p_inverse = -self.ops.matmul(R_transpose, p[..., None])[..., 0]
        return self.motion_transform(R_transpose, p_inverse)

    def adjoint(self, H):
        return self.motion_transform(H[..., :3, :3], H[..., :3, 3])

    def adjoint_inverse(self, H):
        return self.motion_transform_inverse(H[..., :3, :3], H[..., :3, 3])
