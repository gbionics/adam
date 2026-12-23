# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from adam.core.array_ops import ArrayOps, ArrayT

_LIN, _ANG = slice(0, 3), slice(3, 6)


class SpatialMath(ArrayOps[ArrayT]):
    r"""Spatial algebra on native backend arrays.

    Spatial vectors are ordered ``[linear; angular]``. ``H`` denotes a homogeneous
    transform of shape ``(..., 4, 4)`` and ``v`` a twist of shape ``(..., 6)``.

    In the formulas :math:`x^\wedge` is the skew-symmetric matrix of :math:`x`, twists are
    :math:`(v, \omega)`, wrenches :math:`(f, \mu)`, and :math:`(R, p)` are the rotation and
    translation of ``H``.
    """

    def __init__(self, dtype: Any = None) -> None:
        super().__init__(dtype)
        # Constants cached on the configured dtype/device.
        self.eye3 = self.eye(3)
        self.eye4 = self.eye(4)
        self.eye6 = self.eye(6)
        self.zeros3 = self.zeros(3)
        self.zeros3x3 = self.zeros(3, 3)
        self.zeros6x6 = self.zeros(6, 6)
        self._bottom_row = self.asarray([[0.0, 0.0, 0.0, 1.0]])

    def matrix(self, rows: Sequence[Sequence[ArrayT]]) -> ArrayT:
        """Assemble a matrix from rows of (possibly batched) scalars."""
        return self.stack([self.stack(row) for row in rows], axis=-2)

    def linear(self, v: ArrayT) -> ArrayT:
        """Linear part of a spatial vector."""
        return self.segment(v, 0, 3)

    def angular(self, v: ArrayT) -> ArrayT:
        """Angular part of a spatial vector."""
        return self.segment(v, 3, 6)

    # --- Rotations and homogeneous transforms ---

    def skew(self, x: ArrayT) -> ArrayT:
        r"""Skew-symmetric matrix of a 3-vector.

        .. math::

            x^\wedge = \begin{bmatrix}
                0 & -x_3 & x_2 \\ x_3 & 0 & -x_1 \\ -x_2 & x_1 & 0
            \end{bmatrix}
        """
        x0, x1, x2 = (self.item(x, i) for i in range(3))
        zero = 0.0 * x0
        return self.matrix([[zero, -x2, x1], [x2, zero, -x0], [-x1, x0, zero]])

    def R_from_RPY(self, rpy: ArrayT) -> ArrayT:
        """Rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
        (sr, cr), (sp, cp), (sy, cy) = (
            (self.sin(angle), self.cos(angle))
            for angle in (self.item(rpy, i) for i in range(3))
        )
        return self.matrix(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ]
        )

    def rotation(self, H: ArrayT) -> ArrayT:
        """Rotation block of a homogeneous transform."""
        return self.submatrix(H, _LIN, _LIN)

    def translation(self, H: ArrayT) -> ArrayT:
        """Translation vector of a homogeneous transform."""
        return self.submatrix(H, _LIN, 3)

    def homogeneous(self, R: ArrayT, p: ArrayT) -> ArrayT:
        r"""Homogeneous transform from a rotation and a translation.

        .. math::

            H = \begin{bmatrix} R & p \\ 0 & 1 \end{bmatrix}
        """
        return self.block([[R, self.column(p)], [self._bottom_row]])

    def homogeneous_inverse(self, H: ArrayT) -> ArrayT:
        r"""Analytical inverse of a homogeneous transform.

        .. math::

            H^{-1} = \begin{bmatrix} R^\top & -R^\top p \\ 0 & 1 \end{bmatrix}
        """
        R_T = self.mT(self.rotation(H))
        return self.homogeneous(R_T, -self.mxv(R_T, self.translation(H)))

    def H_from_Pos_RPY(self, xyz: ArrayT, rpy: ArrayT) -> ArrayT:
        """Homogeneous transform from a position and roll-pitch-yaw angles."""
        return self.homogeneous(self.R_from_RPY(rpy), xyz)

    def twist_matrix(self, v: ArrayT) -> ArrayT:
        r"""4x4 matrix form of a twist, whose exponential is a homogeneous transform.

        .. math::

            \begin{bmatrix} \omega^\wedge & v \\ 0 & 0 \end{bmatrix}
        """
        bottom_row = self.zeros(1, 4)
        return self.block(
            [[self.skew(self.angular(v)), self.column(self.linear(v))], [bottom_row]]
        )

    # --- Spatial inertia and cross products ---

    def spatial_inertia(
        self, inertia_matrix: ArrayT, mass: ArrayT, c: ArrayT, rpy: ArrayT
    ) -> ArrayT:
        r"""6x6 inertia at the link origin.

        .. math::

            \begin{bmatrix}
                m 1_3 & -m c^\wedge \\
                m c^\wedge & R I R^\top - m c^\wedge c^\wedge
            \end{bmatrix}

        Args:
            inertia_matrix: 3x3 rotational inertia at the CoM, in the inertial frame.
            mass: Link mass.
            c: CoM position relative to the link origin.
            rpy: Orientation of the inertial frame relative to the link origin.
        """
        R = self.R_from_RPY(rpy)
        m_Sc = self.sxm(mass, self.skew(c))
        m_Sc_T = self.mT(m_Sc)
        rotational = R @ inertia_matrix @ self.mT(R) + self.skew(c) @ m_Sc_T
        return self.block([[self.sxm(mass, self.eye3), m_Sc_T], [m_Sc, rotational]])

    def spatial_cross(self, v: ArrayT, u: ArrayT) -> ArrayT:
        r"""Motion cross product ``v x u``.

        .. math::

            \begin{bmatrix} v_1 \\ \omega_1 \end{bmatrix} \times
            \begin{bmatrix} v_2 \\ \omega_2 \end{bmatrix} = \begin{bmatrix}
                \omega_1 \times v_2 + v_1 \times \omega_2 \\ \omega_1 \times \omega_2
            \end{bmatrix}
        """
        w = self.angular(v)
        linear = self.cross(w, self.linear(u)) + self.cross(
            self.linear(v), self.angular(u)
        )
        return self.concatenate([linear, self.cross(w, self.angular(u))])

    def spatial_cross_star(self, v: ArrayT, f: ArrayT) -> ArrayT:
        r"""Force cross product ``v x* f``.

        .. math::

            \begin{bmatrix} v \\ \omega \end{bmatrix} \times^*
            \begin{bmatrix} f \\ \mu \end{bmatrix} = \begin{bmatrix}
                \omega \times f \\ v \times f + \omega \times \mu
            \end{bmatrix}
        """
        w = self.angular(v)
        angular = self.cross(self.linear(v), self.linear(f)) + self.cross(
            w, self.angular(f)
        )
        return self.concatenate([self.cross(w, self.linear(f)), angular])

    def spatial_skew(self, v: ArrayT) -> ArrayT:
        r"""6x6 matrix form of the motion cross product ``v x``.

        .. math::

            \begin{bmatrix} \omega^\wedge & v^\wedge \\ 0 & \omega^\wedge \end{bmatrix}
        """
        W = self.skew(self.angular(v))
        return self.block([[W, self.skew(self.linear(v))], [self.zeros3x3, W]])

    # --- Adjoints, one triplet per velocity representation ---

    def _block_diagonal(self, R: ArrayT) -> ArrayT:
        return self.block([[R, self.zeros3x3], [self.zeros3x3, R]])

    def spatial_transform(self, R: ArrayT, p: ArrayT) -> ArrayT:
        r"""6x6 motion transform from a rotation and a translation.

        .. math::

            X = \begin{bmatrix} R & p^\wedge R \\ 0 & R \end{bmatrix}
        """
        return self.block([[R, self.skew(p) @ R], [self.zeros3x3, R]])

    def adjoint(self, H: ArrayT) -> ArrayT:
        r"""Motion transform associated with ``H`` (inertial-fixed representation).

        .. math::

            X(H) = \begin{bmatrix} R & p^\wedge R \\ 0 & R \end{bmatrix}
        """
        return self.spatial_transform(self.rotation(H), self.translation(H))

    def adjoint_inverse(self, H: ArrayT) -> ArrayT:
        r"""Inverse of :meth:`adjoint`.

        .. math::

            X(H)^{-1} = X(H^{-1})
                = \begin{bmatrix} R^\top & -R^\top p^\wedge \\ 0 & R^\top \end{bmatrix}
        """
        R_T = self.mT(self.rotation(H))
        return self.spatial_transform(R_T, -self.mxv(R_T, self.translation(H)))

    def adjoint_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        r"""Time derivative of :meth:`adjoint` for the inertial-fixed twist ``v``.

        .. math::

            \dot{X} = \begin{bmatrix} \omega^\wedge & v^\wedge \\ 0 & \omega^\wedge \end{bmatrix} X
        """
        return self.spatial_skew(v) @ self.adjoint(H)

    def adjoint_mixed(self, H: ArrayT) -> ArrayT:
        """Motion transform ``diag(R, R)`` of the mixed representation."""
        return self._block_diagonal(self.rotation(H))

    def adjoint_mixed_inverse(self, H: ArrayT) -> ArrayT:
        """Inverse of :meth:`adjoint_mixed`."""
        return self._block_diagonal(self.mT(self.rotation(H)))

    def adjoint_mixed_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        r"""Time derivative of :meth:`adjoint_mixed` for the mixed twist ``v``.

        .. math::

            \dot{X} = \begin{bmatrix} \omega^\wedge R & 0 \\ 0 & \omega^\wedge R \end{bmatrix}
        """
        return self._block_diagonal(self.skew(self.angular(v)) @ self.rotation(H))

    def adjoint_body(self, H: ArrayT) -> ArrayT:
        """Motion transform of the body-fixed representation: the identity."""
        return self.broadcast_to(self.eye6, H.shape[:-2] + (6, 6))

    def adjoint_body_derivative(self, H: ArrayT, v: ArrayT) -> ArrayT:
        """Time derivative of :meth:`adjoint_body`: zero."""
        return self.broadcast_to(self.zeros6x6, H.shape[:-2] + (6, 6))
