# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any, Generic

from adam.core.array_ops import ArrayOps, ArrayT


class SpatialMath(Generic[ArrayT]):
    """Spatial algebra and geometry operations over native backend arrays via ``ArrayOps``."""

    def __init__(self, ops: ArrayOps[ArrayT]):
        """Initialize ``SpatialMath`` with a backend ``ArrayOps`` strategy.

        Args:
            ops (ArrayOps[ArrayT]): Backend array operations implementation.
        """
        self.ops: ArrayOps[ArrayT] = ops
        # Pre-cached static backend constants on the configured dtype/device.
        self._eye3: ArrayT = ops.eye(3)
        self._eye4: ArrayT = ops.eye(4)
        self._eye6: ArrayT = ops.eye(6)
        self._zeros3: ArrayT = ops.zeros(3)
        self._zeros3x3: ArrayT = ops.zeros(3, 3)
        self._bottom_row: ArrayT = ops.asarray([[0.0, 0.0, 0.0, 1.0]])

    @property
    def eye3(self) -> ArrayT:
        """Cached 3x3 identity matrix on the backend dtype and device."""
        return self._eye3

    @property
    def eye4(self) -> ArrayT:
        """Cached 4x4 identity matrix on the backend dtype and device."""
        return self._eye4

    @property
    def eye6(self) -> ArrayT:
        """Cached 6x6 identity matrix on the backend dtype and device."""
        return self._eye6

    @property
    def zeros3(self) -> ArrayT:
        """Cached 3D zero vector on the backend dtype and device."""
        return self._zeros3

    @property
    def zeros3x3(self) -> ArrayT:
        """Cached 3x3 zero matrix on the backend dtype and device."""
        return self._zeros3x3

    # --- Array conveniences ---

    def zeros(self, *shape: Any) -> ArrayT:
        """Return a zero-filled backend array of the given shape."""
        return self.ops.zeros(*shape)

    def asarray(self, x: Any) -> ArrayT:
        """Convert ``x`` to a native array for this backend."""
        return self.ops.asarray(x)

    def mT(self, x: ArrayT) -> ArrayT:
        """Matrix transpose swapping the last two axes ``(-2, -1)``."""
        return self.ops.mT(x)

    def mxv(self, m: ArrayT, v: ArrayT) -> ArrayT:
        """Compute a matrix-vector product returning shape ``(..., M)``."""
        return self.ops.matvec(m, v)

    def vxs(self, v: ArrayT, s: ArrayT) -> ArrayT:
        """Multiply a vector ``v`` by a (possibly batched) scalar ``s``."""
        return self.ops.vec_mul_scalar(v, s)

    # --- Rotations and homogeneous transforms ---

    def skew(self, x: ArrayT) -> ArrayT:
        """Build the 3x3 skew-symmetric matrix ``[x]_x`` from a 3-vector.

        Args:
            x (ArrayT): 3D vector of shape ``(..., 3)`` or ``(..., 3, 1)``.

        Returns:
            ArrayT: Skew-symmetric matrix of shape ``(..., 3, 3)``.
        """
        if x.ndim >= 2 and x.shape[-1] == 1:
            x = self.ops.take_last(x, 0)
        x0 = self.ops.take_last(x, 0)
        x1 = self.ops.take_last(x, 1)
        x2 = self.ops.take_last(x, 2)
        z = self.ops.zeros_like(x0)
        row0 = self.ops.stack([z, -x2, x1], axis=-1)
        row1 = self.ops.stack([x2, z, -x0], axis=-1)
        row2 = self.ops.stack([-x1, x0, z], axis=-1)
        return self.ops.stack([row0, row1, row2], axis=-2)

    def R_from_axis_angle(self, axis: ArrayT, q: ArrayT) -> ArrayT:
        """Compute a 3x3 rotation matrix using Rodrigues' axis-angle formula.

        Args:
            axis (ArrayT): Unit rotation axis of shape ``(..., 3)`` or ``(3,)``.
            q (ArrayT): Rotation angle in radians of shape ``(...)``.

        Returns:
            ArrayT: Rotation matrix of shape ``(..., 3, 3)``.
        """
        c = self.ops.cos(q)
        s = self.ops.sin(q)
        K = self.skew(axis)
        K_sq = K @ K
        one_minus_c = self.ops.ones_like(c) - c
        return (
            self._eye3
            + self.ops.scalar_mul_matrix(s, K)
            + self.ops.scalar_mul_matrix(one_minus_c, K_sq)
        )

    def Rx(self, q: ArrayT) -> ArrayT:
        """Compute the 3x3 elementary rotation matrix around the X axis.

        Args:
            q (ArrayT): Rotation angle in radians of shape ``(...)``.

        Returns:
            ArrayT: Rotation matrix of shape ``(..., 3, 3)``.
        """
        c, s = self.ops.cos(q), self.ops.sin(q)
        one = self.ops.ones_like(c)
        zero = self.ops.zeros_like(c)
        row0 = self.ops.stack([one, zero, zero], axis=-1)
        row1 = self.ops.stack([zero, c, -s], axis=-1)
        row2 = self.ops.stack([zero, s, c], axis=-1)
        return self.ops.stack([row0, row1, row2], axis=-2)

    def Ry(self, q: ArrayT) -> ArrayT:
        """Compute the 3x3 elementary rotation matrix around the Y axis.

        Args:
            q (ArrayT): Rotation angle in radians of shape ``(...)``.

        Returns:
            ArrayT: Rotation matrix of shape ``(..., 3, 3)``.
        """
        c, s = self.ops.cos(q), self.ops.sin(q)
        one = self.ops.ones_like(c)
        zero = self.ops.zeros_like(c)
        row0 = self.ops.stack([c, zero, s], axis=-1)
        row1 = self.ops.stack([zero, one, zero], axis=-1)
        row2 = self.ops.stack([-s, zero, c], axis=-1)
        return self.ops.stack([row0, row1, row2], axis=-2)

    def Rz(self, q: ArrayT) -> ArrayT:
        """Compute the 3x3 elementary rotation matrix around the Z axis.

        Args:
            q (ArrayT): Rotation angle in radians of shape ``(...)``.

        Returns:
            ArrayT: Rotation matrix of shape ``(..., 3, 3)``.
        """
        c, s = self.ops.cos(q), self.ops.sin(q)
        one = self.ops.ones_like(c)
        zero = self.ops.zeros_like(c)
        row0 = self.ops.stack([c, -s, zero], axis=-1)
        row1 = self.ops.stack([s, c, zero], axis=-1)
        row2 = self.ops.stack([zero, zero, one], axis=-1)
        return self.ops.stack([row0, row1, row2], axis=-2)

    def R_from_RPY(self, rpy: ArrayT) -> ArrayT:
        """Compute a 3x3 rotation matrix from roll-pitch-yaw Euler angles (XYZ).

        Args:
            rpy: Roll, pitch, yaw angles of shape ``(..., 3)``.

        Returns:
            Rotation matrix of shape ``(..., 3, 3)``.
        """
        return (
            self.Rz(self.ops.take_last(rpy, 2))
            @ self.Ry(self.ops.take_last(rpy, 1))
            @ self.Rx(self.ops.take_last(rpy, 0))
        )

    def homogeneous(self, R: ArrayT, p: ArrayT) -> ArrayT:
        """Build a 4x4 homogeneous transform from rotation ``R`` and translation ``p``.

        Args:
            R: Rotation matrix of shape ``(..., 3, 3)``.
            p: Translation vector of shape ``(..., 3)`` or ``(..., 3, 1)``.

        Returns:
            Homogeneous transformation matrix of shape ``(..., 4, 4)``.
        """
        if p.ndim == 1 or p.shape[-1] == 3:
            p = self.ops.expand_dims(p, -1)
        if self.ops.supports_batching and R.ndim > 2:
            batch = R.shape[:-2]
            if p.ndim < R.ndim or p.shape[:-2] != batch:
                p = self.ops.broadcast_to(p, batch + (3, 1))
            bot = self.ops.broadcast_to(self._bottom_row, batch + (1, 4))
        else:
            bot = self._bottom_row
        top = self.ops.concatenate([R, p], axis=-1)
        return self.ops.concatenate([top, bot], axis=-2)

    def homogeneous_inverse(self, H: ArrayT) -> ArrayT:
        """Compute the analytical inverse of a 4x4 homogeneous transform.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.

        Returns:
            Inverse homogeneous transformation matrix of shape ``(..., 4, 4)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        p = self.ops.slice_2d(H, slice(None, 3), 3)
        R_T = self.mT(R)
        Rp = -self.ops.matvec(R_T, p)
        return self.homogeneous(R_T, Rp)

    def H_from_Pos_RPY(self, xyz: ArrayT, rpy: ArrayT) -> ArrayT:
        """Build a 4x4 homogeneous transform from position and RPY orientation.

        Args:
            xyz: Translation vector of shape ``(..., 3)``.
            rpy: Roll-pitch-yaw angles of shape ``(..., 3)``.

        Returns:
            Homogeneous transformation matrix of shape ``(..., 4, 4)``.
        """
        return self.homogeneous(self.R_from_RPY(rpy), xyz)

    def H_revolute_joint(
        self, xyz: ArrayT, rpy: ArrayT, axis: ArrayT, q: ArrayT
    ) -> ArrayT:
        """Compute the 4x4 homogeneous transform of a revolute joint.

        Args:
            xyz: Joint origin translation.
            rpy: Joint origin orientation (roll-pitch-yaw).
            axis: Unit joint rotation axis.
            q: Joint angle.

        Returns:
            Homogeneous transformation matrix of shape ``(..., 4, 4)``.
        """
        R_rpy = self.R_from_RPY(rpy)
        R_axis = self.R_from_axis_angle(axis, q)
        return self.homogeneous(R_rpy @ R_axis, xyz)

    def H_prismatic_joint(
        self, xyz: ArrayT, rpy: ArrayT, axis: ArrayT, q: ArrayT
    ) -> ArrayT:
        """Compute the 4x4 homogeneous transform of a prismatic joint.

        Args:
            xyz: Joint origin translation.
            rpy: Joint origin orientation (roll-pitch-yaw).
            axis: Unit joint translation axis.
            q: Joint displacement.

        Returns:
            Homogeneous transformation matrix of shape ``(..., 4, 4)``.
        """
        R = self.R_from_RPY(rpy)
        p = xyz + self.ops.vec_mul_scalar(self.ops.matvec(R, axis), q)
        if self.ops.supports_batching and p.ndim > 1 and R.ndim == 2:
            R = self.ops.broadcast_to(R, p.shape[:-1] + (3, 3))
        return self.homogeneous(R, p)

    # --- Spatial transforms, inertias, adjoints ---

    def spatial_transform(self, R: ArrayT, p: ArrayT) -> ArrayT:
        """Build a 6x6 spatial motion transform from rotation ``R`` and translation ``p``.

        Args:
            R: Rotation matrix of shape ``(..., 3, 3)``.
            p: Translation vector of shape ``(..., 3)``.

        Returns:
            Spatial transformation matrix of shape ``(..., 6, 6)``.
        """
        Sp = self.skew(p)
        zeros = self.ops.zeros_like(R)
        top = self.ops.concatenate([R, Sp @ R], axis=-1)
        bottom = self.ops.concatenate([zeros, R], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def X_revolute_joint(
        self, xyz: ArrayT, rpy: ArrayT, axis: ArrayT, q: ArrayT
    ) -> ArrayT:
        """Compute the 6x6 spatial transform of a revolute joint.

        Args:
            xyz: Joint origin translation.
            rpy: Joint origin orientation (roll-pitch-yaw).
            axis: Unit joint rotation axis.
            q: Joint angle.

        Returns:
            Spatial transformation matrix of shape ``(..., 6, 6)``.
        """
        return self.adjoint_inverse(self.H_revolute_joint(xyz, rpy, axis, q))

    def X_prismatic_joint(
        self, xyz: ArrayT, rpy: ArrayT, axis: ArrayT, q: ArrayT
    ) -> ArrayT:
        """Compute the 6x6 spatial transform of a prismatic joint.

        Args:
            xyz: Joint origin translation.
            rpy: Joint origin orientation (roll-pitch-yaw).
            axis: Unit joint translation axis.
            q: Joint displacement.

        Returns:
            Spatial transformation matrix of shape ``(..., 6, 6)``.
        """
        return self.adjoint_inverse(self.H_prismatic_joint(xyz, rpy, axis, q))

    def X_fixed_joint(self, xyz: ArrayT, rpy: ArrayT) -> ArrayT:
        """Compute the 6x6 spatial transform of a fixed joint.

        Args:
            xyz: Joint origin translation.
            rpy: Joint origin orientation (roll-pitch-yaw).

        Returns:
            Spatial transformation matrix of shape ``(..., 6, 6)``.
        """
        return self.adjoint_inverse(self.H_from_Pos_RPY(xyz, rpy))

    def spatial_inertia(
        self, inertia_matrix: ArrayT, mass: ArrayT, c: ArrayT, rpy: ArrayT
    ) -> ArrayT:
        """Compute the 6x6 spatial inertia matrix expressed at the link origin.

        Args:
            inertia_matrix: 3x3 rotational inertia tensor at the link CoM.
            mass: Link mass.
            c: CoM position relative to the link origin.
            rpy: Orientation of the inertial frame relative to the link origin.

        Returns:
            6x6 spatial inertia matrix.
        """
        Sc = self.skew(c)
        R = self.R_from_RPY(rpy)
        mass_I3 = self.ops.scalar_mul_matrix(mass, self._eye3)
        mass_Sc = self.ops.scalar_mul_matrix(mass, Sc)
        mass_Sc_T = self.mT(mass_Sc)

        rotated_inertia = R @ inertia_matrix @ self.mT(R)
        Sc_squared = Sc @ self.mT(Sc)
        bottom_right = rotated_inertia + self.ops.scalar_mul_matrix(mass, Sc_squared)

        top = self.ops.concatenate([mass_I3, mass_Sc_T], axis=-1)
        bottom = self.ops.concatenate([mass_Sc, bottom_right], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def cross(self, a: ArrayT, b: ArrayT) -> ArrayT:
        """Compute the 3D cross product ``a x b`` supporting leading batch dimensions.

        Args:
            a (ArrayT): Left 3D vector of shape ``(..., 3)``.
            b (ArrayT): Right 3D vector of shape ``(..., 3)``.

        Returns:
            ArrayT: Cross product vector of shape ``(..., 3)``.
        """
        return self.ops.cross(a, b)

    def spatial_cross(self, v: ArrayT, u: ArrayT) -> ArrayT:
        """Compute the spatial motion cross product ``v x u`` without building a 6x6 matrix.

        Args:
            v (ArrayT): 6D spatial velocity vector of shape ``(..., 6)``.
            u (ArrayT): 6D spatial motion vector of shape ``(..., 6)``.

        Returns:
            ArrayT: Spatial cross product of shape ``(..., 6)``.
        """
        v_lin = self.ops.slice_last(v, None, 3)
        w = self.ops.slice_last(v, 3, None)
        u_lin = self.ops.slice_last(u, None, 3)
        u_ang = self.ops.slice_last(u, 3, None)
        top = self.cross(w, u_lin) + self.cross(v_lin, u_ang)
        bot = self.cross(w, u_ang)
        return self.ops.concatenate([top, bot], axis=-1)

    def spatial_cross_star(self, v: ArrayT, f: ArrayT) -> ArrayT:
        """Compute the dual spatial force cross product ``v x* f`` without building a 6x6 matrix.

        Args:
            v (ArrayT): 6D spatial velocity vector of shape ``(..., 6)``.
            f (ArrayT): 6D spatial wrench vector of shape ``(..., 6)``.

        Returns:
            ArrayT: Dual spatial cross product of shape ``(..., 6)``.
        """
        v_lin = self.ops.slice_last(v, None, 3)
        w = self.ops.slice_last(v, 3, None)
        f_lin = self.ops.slice_last(f, None, 3)
        f_ang = self.ops.slice_last(f, 3, None)
        top = self.cross(w, f_lin)
        bot = self.cross(v_lin, f_lin) + self.cross(w, f_ang)
        return self.ops.concatenate([top, bot], axis=-1)

    def spatial_skew(self, v: ArrayT) -> ArrayT:
        """Compute the 6x6 spatial cross-product matrix ``v x`` for motion vectors.

        Args:
            v: 6D spatial velocity vector of shape ``(..., 6)``.

        Returns:
            Spatial skew matrix of shape ``(..., 6, 6)``.
        """
        vel = self.ops.slice_last(v, None, 3)
        omega = self.ops.slice_last(v, 3, None)
        skew_omega = self.skew(omega)
        skew_vel = self.skew(vel)
        zeros = self.ops.zeros_like(skew_omega)
        top = self.ops.concatenate([skew_omega, skew_vel], axis=-1)
        bottom = self.ops.concatenate([zeros, skew_omega], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def spatial_skew_star(self, v: ArrayT) -> ArrayT:
        """Compute the 6x6 dual spatial cross-product matrix ``v x* = -(v x)^T``.

        Args:
            v: 6D spatial velocity vector of shape ``(..., 6)``.

        Returns:
            Dual spatial skew matrix of shape ``(..., 6, 6)``.
        """
        return -self.mT(self.spatial_skew(v))

    def adjoint(self, H: ArrayT) -> ArrayT:
        """Compute the 6x6 adjoint matrix associated with homogeneous transform ``H``.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.

        Returns:
            Adjoint matrix of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        p = self.ops.slice_2d(H, slice(None, 3), 3)
        return self.spatial_transform(R, p)

    def adjoint_inverse(self, H: ArrayT) -> ArrayT:
        """Compute the inverse 6x6 adjoint matrix associated with ``H``.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.

        Returns:
            Inverse adjoint matrix of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        p = self.ops.slice_2d(H, slice(None, 3), 3)
        RT = self.mT(R)
        return self.spatial_transform(RT, -self.ops.matvec(RT, p))

    def adjoint_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        """Compute the time derivative of the adjoint matrix.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.
            v: 6D spatial twist of shape ``(..., 6)``.

        Returns:
            Adjoint matrix derivative of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        p = self.ops.slice_2d(H, slice(None, 3), 3)
        v_linear = self.ops.slice_last(v, None, 3)
        v_angular = self.ops.slice_last(v, 3, None)

        Rdot = self.skew(v_angular) @ R
        pdot = v_linear - self.ops.matvec(self.skew(p), v_angular)
        Z = self.ops.zeros_like(R)
        S = self.skew(pdot) @ R + self.skew(p) @ Rdot

        top = self.ops.concatenate([Rdot, S], axis=-1)
        bottom = self.ops.concatenate([Z, Rdot], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def adjoint_inverse_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        """Compute the time derivative of the inverse adjoint matrix.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.
            v: 6D spatial twist of shape ``(..., 6)``.

        Returns:
            Inverse adjoint matrix derivative of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        p = self.ops.slice_2d(H, slice(None, 3), 3)
        v_linear = self.ops.slice_last(v, None, 3)
        v_angular = self.ops.slice_last(v, 3, None)

        R_dot = self.skew(v_angular) @ R
        p_dot = v_linear - self.ops.matvec(self.skew(p), v_angular)
        R_T = self.mT(R)
        R_dot_T = self.mT(R_dot)
        Z = self.ops.zeros_like(R)
        TR = -R_dot_T @ self.skew(p) - R_T @ self.skew(p_dot)

        top = self.ops.concatenate([R_dot_T, TR], axis=-1)
        bottom = self.ops.concatenate([Z, R_dot_T], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def adjoint_mixed(self, H: ArrayT) -> ArrayT:
        """Compute the mixed-representation 6x6 block-diagonal rotation adjoint ``diag(R, R)``.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.

        Returns:
            Mixed adjoint matrix of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        Z = self.ops.zeros_like(R)
        top = self.ops.concatenate([R, Z], axis=-1)
        bottom = self.ops.concatenate([Z, R], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def adjoint_mixed_inverse(self, H: ArrayT) -> ArrayT:
        """Compute the inverse mixed-representation adjoint ``diag(R^T, R^T)``.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.

        Returns:
            Inverse mixed adjoint matrix of shape ``(..., 6, 6)``.
        """
        RT = self.mT(self.ops.slice_2d(H, slice(None, 3), slice(None, 3)))
        Z = self.ops.zeros_like(RT)
        top = self.ops.concatenate([RT, Z], axis=-1)
        bottom = self.ops.concatenate([Z, RT], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def adjoint_mixed_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        """Compute the time derivative of the mixed adjoint matrix.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.
            v: 6D spatial twist of shape ``(..., 6)``.

        Returns:
            Mixed adjoint matrix derivative of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        omega = self.ops.slice_last(v, 3, None)
        R_dot = self.skew(omega) @ R
        Z = self.ops.zeros_like(R_dot)
        top = self.ops.concatenate([R_dot, Z], axis=-1)
        bottom = self.ops.concatenate([Z, R_dot], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)

    def adjoint_mixed_inverse_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        """Compute the time derivative of the inverse mixed adjoint matrix.

        Args:
            H: Homogeneous transformation matrix of shape ``(..., 4, 4)``.
            v: 6D spatial twist of shape ``(..., 6)``.

        Returns:
            Inverse mixed adjoint matrix derivative of shape ``(..., 6, 6)``.
        """
        R = self.ops.slice_2d(H, slice(None, 3), slice(None, 3))
        omega = self.ops.slice_last(v, 3, None)
        R_dot_T = self.mT(self.skew(omega) @ R)
        Z = self.ops.zeros_like(R_dot_T)
        top = self.ops.concatenate([R_dot_T, Z], axis=-1)
        bottom = self.ops.concatenate([Z, R_dot_T], axis=-1)
        return self.ops.concatenate([top, bottom], axis=-2)
