from __future__ import annotations

import math
from typing import Generic

import numpy.typing as npt
import urdf_parser_py.urdf

from adam.core.array_ops import ArrayT
from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Limits, Pose


class StdJoint(Joint, Generic[ArrayT]):
    """Standard Joint class."""

    def __init__(
        self,
        joint: urdf_parser_py.urdf.Joint,
        math: SpatialMath[ArrayT],
        idx: int | None = None,
        *,
        origin: Pose | None = None,
        parent: str | None = None,
    ) -> None:
        self.math = math
        self.name = joint.name
        self.parent = joint.parent if parent is None else parent
        self.child = joint.child
        self.type = joint.joint_type
        self.axis = self._set_axis(joint.axis)
        self.origin = self._set_origin(joint.origin if origin is None else origin)
        self.limit = self._set_limits(joint.limit)
        self.idx = idx
        # Pre-compute static joint geometry constants so per-call H(q)/X(q) avoid redundant trig & skew.
        self._R_rpy = self.math.R_from_RPY(self.origin.rpy)
        self._H_origin = self.math.homogeneous(self._R_rpy, self.origin.xyz)
        self._X_origin = self.math.adjoint_inverse(self._H_origin)
        if self.type in ("revolute", "continuous") and self.axis is not None:
            K = self.math.skew(self.axis)
            K_sq = K @ K
            self._K = K
            self._K_sq = K_sq
            self._R_rpy_K = self._R_rpy @ K
            self._R_rpy_K_sq = self._R_rpy @ K_sq
            self._X_orig_top = self.math.ops.slice_2d(
                self._X_origin, slice(None, 3), slice(None)
            )
            self._X_orig_bot = self.math.ops.slice_2d(
                self._X_origin, slice(3, None), slice(None)
            )
        elif self.type == "prismatic" and self.axis is not None:
            ops = self.math.ops
            R_T = self.math.mT(self._R_rpy)
            self._parent_axis = self.math.mxv(self._R_rpy, self.axis)
            d_top = ops.concatenate(
                [self.math.zeros3x3, -self.math.skew(self.axis) @ R_T], axis=-1
            )
            d_bot = ops.concatenate([self.math.zeros3x3, self.math.zeros3x3], axis=-1)
            self._dX_prism = ops.concatenate([d_top, d_bot], axis=-2)

    def _set_axis(self, axis: npt.ArrayLike | None) -> ArrayT | None:
        """Convert the joint axis to a backend array.

        Args:
            axis (npt.ArrayLike | None): Joint axis vector, or ``None`` for fixed joints.

        Returns:
            ArrayT | None: Backend array representation of the axis, or ``None``.
        """
        return None if axis is None else self.math.asarray(axis)

    def _set_origin(self, origin: Pose | None) -> Pose:
        """Build the joint origin pose in backend array representation.

        Args:
            origin (Pose | None): Joint origin pose from the model description.

        Returns:
            Pose: Joint origin pose (zero pose if ``origin`` is ``None``).
        """
        if origin is None:
            return Pose.zero(self.math)
        return Pose.build(xyz=origin.xyz, rpy=origin.rpy, math=self.math)

    def _set_limits(self, limit: Limits | None) -> Limits:
        """Build joint position, effort, and velocity limits with safe defaults.

        Args:
            limit (Limits | None): Joint limits from the model description.

        Returns:
            Limits: Populated joint limits.
        """
        joint_lim = math.inf if self.type == "prismatic" else 2 * math.pi
        return Limits(
            lower=-joint_lim if limit is None else limit.lower,
            upper=joint_lim if limit is None else limit.upper,
            effort=math.inf if limit is None else limit.effort,
            velocity=math.inf if limit is None else limit.velocity,
        )

    def origin_transform(self) -> ArrayT:
        """Return the precomputed 4x4 homogeneous transform of the joint at ``q = 0``.

        Returns:
            ArrayT: Static 4x4 homogeneous transform from parent to child frame.
        """
        return self._H_origin

    def origin_spatial_transform(self) -> ArrayT:
        """Return the precomputed 6x6 spatial transform of the joint at ``q = 0``.

        Returns:
            ArrayT: Static 6x6 spatial transform from parent to child frame.
        """
        return self._X_origin

    def homogeneous(self, q: ArrayT) -> ArrayT:
        """Compute the homogeneous transformation matrix of the joint.

        Args:
            q (ArrayT): Joint position (scalar or batched array).

        Returns:
            ArrayT: 4x4 homogeneous transform from parent to child frame.

        Raises:
            ValueError: If the joint type is not supported.
        """
        match self.type:
            case "fixed":
                return self._H_origin
            case "revolute" | "continuous":
                ops = self.math.ops
                c = ops.cos(q)
                s = ops.sin(q)
                one_minus_c = ops.ones_like(c) - c
                R = (
                    self._R_rpy
                    + ops.scalar_mul_matrix(s, self._R_rpy_K)
                    + ops.scalar_mul_matrix(one_minus_c, self._R_rpy_K_sq)
                )
                return self.math.homogeneous(R, self.origin.xyz)
            case "prismatic":
                ops = self.math.ops
                p = self.origin.xyz + ops.vec_mul_scalar(self._parent_axis, q)
                R = (
                    ops.broadcast_to(self._R_rpy, p.shape[:-1] + (3, 3))
                    if ops.supports_batching and p.ndim > 1
                    else self._R_rpy
                )
                return self.math.homogeneous(R, p)
            case _:
                raise ValueError(
                    f"Unsupported joint type {self.type!r} for joint {self.name!r}"
                )

    def spatial_transform(self, q: ArrayT) -> ArrayT:
        """Compute the 6x6 spatial transform of the joint.

        Args:
            q (ArrayT): Joint position (scalar or batched array).

        Returns:
            ArrayT: 6x6 spatial transform from parent to child frame.

        Raises:
            ValueError: If the joint type is not supported.
        """
        match self.type:
            case "fixed":
                return self._X_origin
            case "revolute" | "continuous":
                ops = self.math.ops
                c = ops.cos(q)
                s = ops.sin(q)
                one_minus_c = ops.ones_like(c) - c
                # R_axis(q)^T = I - sin(q) K + (1 - cos(q)) K^2; X(q) = diag(R_T, R_T) @ X_orig
                R_T = (
                    self.math.eye3
                    - ops.scalar_mul_matrix(s, self._K)
                    + ops.scalar_mul_matrix(one_minus_c, self._K_sq)
                )
                return ops.concatenate(
                    [R_T @ self._X_orig_top, R_T @ self._X_orig_bot], axis=-2
                )
            case "prismatic":
                return self._X_origin + self.math.ops.scalar_mul_matrix(
                    q, self._dX_prism
                )
            case _:
                raise ValueError(
                    f"Unsupported joint type {self.type!r} for joint {self.name!r}"
                )

    def motion_subspace(self) -> ArrayT:
        """Compute the 6x1 motion subspace vector of the joint.

        Returns:
            ArrayT: 6x1 motion subspace matrix of the joint.

        Raises:
            ValueError: If the joint type is not supported.
        """
        ops = self.math.ops
        match self.type:
            case "fixed":
                return self.math.zeros(6, 1)
            case "revolute" | "continuous":
                return ops.expand_dims(
                    ops.concatenate([self.math.zeros3, self.axis], axis=-1), -1
                )
            case "prismatic":
                return ops.expand_dims(
                    ops.concatenate([self.axis, self.math.zeros3], axis=-1), -1
                )
            case _:
                raise ValueError(
                    f"Unsupported joint type {self.type!r} for joint {self.name!r}"
                )
