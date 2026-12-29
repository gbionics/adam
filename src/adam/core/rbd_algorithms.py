# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any, Generic

from adam.core.array_ops import ArrayT
from adam.core.constants import Representations
from adam.core.spatial_math import SpatialMath
from adam.model import Model


class RBDAlgorithms(Generic[ArrayT]):
    r"""Rigid-body algorithms for floating-base systems (Featherstone, 2008).

    The algorithms run on ``model.bodies``: body 0 is the floating base and every other
    body is moved by exactly one actuated joint. Frame quantities are expressed in the
    active velocity representation ``C``; ``B`` denotes the base and ``L`` the target
    frame. All inputs accept leading batch dimensions on the backends supporting them.

    The generalized velocity is :math:`\nu = (v_B, \dot{s})` and the equations of motion are

    .. math::

        M(q) \dot{\nu} + C(q, \nu) \nu + g(q)
            = \begin{bmatrix} 0 \\ \tau \end{bmatrix} + \sum_k J_k^\top f_k

    In the formulas :math:`p(i)` is the parent of body :math:`i`, :math:`S_i` the motion subspace
    of its joint, :math:`{}^A X_B` the motion transform from :math:`B` to :math:`A` coordinates,
    :math:`X_i = {}^i X_{p(i)}` and :math:`I_i` the spatial inertia.
    """

    def __init__(self, model: Model, math: SpatialMath[ArrayT]) -> None:
        """Initialize the algorithms for a robot model and a math backend.

        Args:
            model (Model): Kinematic and dynamic model of the robot.
            math (SpatialMath[ArrayT]): Spatial algebra of the backend.
        """
        self.model = model
        self.math = math
        self.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)

    @property
    def NDoF(self) -> int:
        """Number of actuated joints."""
        return self.model.NDoF

    @property
    def frame_velocity_representation(self) -> Representations:
        """Active velocity representation (body-fixed, mixed or inertial-fixed)."""
        return Representations(self._representation)

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Set the velocity representation used by the subsequent calls.

        Args:
            representation (Representations): Velocity representation to use.

        Raises:
            ValueError: If ``representation`` is not a valid :class:`Representations` value.
        """
        # A plain int makes TorchDynamo recompile when the representation changes.
        self._representation = Representations(representation).value

    def _adjoints(self) -> tuple[Callable, Callable, Callable]:
        """``(X, X_dot, X_inverse)`` mapping body-fixed twists to the representation."""
        math = self.math
        match self.frame_velocity_representation:
            case Representations.BODY_FIXED_REPRESENTATION:
                return (
                    math.adjoint_body,
                    math.adjoint_body_derivative,
                    math.adjoint_body,
                )
            case Representations.MIXED_REPRESENTATION:
                return (
                    math.adjoint_mixed,
                    math.adjoint_mixed_derivative,
                    math.adjoint_mixed_inverse,
                )
            case Representations.INERTIAL_FIXED_REPRESENTATION:
                return math.adjoint, math.adjoint_derivative, math.adjoint_inverse

    def _joint_transforms(self, q: ArrayT) -> list[ArrayT]:
        """Motion transforms from the parent of each body to the body (identity for the base)."""
        return [self.math.eye6] + [
            body.joint.spatial_transform(self.math.item(q, body.joint.idx))
            for body in self.model.bodies[1:]
        ]

    # --- Kinematics ---

    def forward_kinematics(
        self, frame: str, base_transform: Any, joint_positions: Any
    ) -> ArrayT:
        r"""Compute the homogeneous transform from ``frame`` to world.

        .. math::

            {}^W H_F = {}^W H_B \Big( \prod_i {}^{p(i)} H_i(s_i) \Big) \, {}^b H_F

        where :math:`i` runs over the bodies from the base to :math:`b`, the body holding the frame.

        Args:
            frame (str): Name of the target link or frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Homogeneous transform(s) of shape ``(..., 4, 4)``.

        Raises:
            ValueError: If ``frame`` is not in the robot model.
        """
        q = self.math.as_vector(joint_positions)
        body_index, H = self.model.attachment(frame)
        # The batch comes from q, also when no joint moves the frame.
        H = self.math.broadcast_to(H, q.shape[:-1] + (4, 4))
        for body in self.model.path_to_base(body_index):
            H = body.joint.homogeneous(self.math.item(q, body.joint.idx)) @ H
        return self.math.asarray(base_transform) @ H

    def link_poses(
        self, base_transform: Any, joint_positions: Any
    ) -> dict[str, ArrayT]:
        """Compute the homogeneous transforms from every link to world.

        Frames are not included: see :meth:`forward_kinematics`.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            dict[str, ArrayT]: Pose(s) of shape ``(..., 4, 4)``, keyed by link name.
        """
        q = self.math.as_vector(joint_positions)
        poses = [self.math.asarray(base_transform)]
        for body in self.model.bodies[1:]:
            H = body.joint.homogeneous(self.math.item(q, body.joint.idx))
            poses.append(poses[body.parent] @ H)
        attachments = {link: self.model.attachment(link) for link in self.model.links}
        shape = q.shape[:-1] + (4, 4)
        return {
            link: poses[body] @ self.math.broadcast_to(H, shape)
            for link, (body, H) in attachments.items()
        }

    def _body_jacobian(
        self, frame: str, q: ArrayT
    ) -> tuple[ArrayT, list[tuple[int, ArrayT]]]:
        """Body-fixed Jacobian of ``frame``: its base block and its ``(dof, column)`` pairs."""
        body_index, H = self.model.attachment(frame)
        # The batch comes from q, also when no joint moves the frame.
        H = self.math.broadcast_to(H, q.shape[:-1] + (4, 4))
        X = self.math.adjoint_inverse(H)
        columns = []
        for body in self.model.path_to_base(body_index):
            joint = body.joint
            columns.append((joint.idx, X @ joint.motion_subspace()))
            X = X @ joint.spatial_transform(self.math.item(q, joint.idx))
        return X, columns

    def _assemble_columns(
        self, base_block: ArrayT, columns: list[tuple[int, ArrayT]]
    ) -> ArrayT:
        """Concatenate the base block with the joint columns, zero where not given."""
        dense = [self.math.zeros(6, 1)] * self.NDoF
        for dof, column in columns:
            dense[dof] = column
        return self.math.concatenate([base_block, *dense])

    def jacobian(self, frame: str, base_transform: Any, joint_positions: Any) -> ArrayT:
        r"""Compute the floating-base Jacobian of ``frame``.

        Expressed in :attr:`frame_velocity_representation`.

        .. math::

            {}^C v_F = J \nu, \qquad
            J = {}^C X_F \begin{bmatrix} {}^F X_B \, {}^B X_C & \cdots & {}^F X_i S_i & \cdots \end{bmatrix}

        where the column of joint :math:`i` is zero if the joint does not move the frame.

        Args:
            frame (str): Name of the target link or frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Floating-base Jacobian of shape ``(..., 6, 6 + NDoF)``.

        Raises:
            ValueError: If ``frame`` is not in the robot model.
        """
        H = self.math.asarray(base_transform)
        q = self.math.as_vector(joint_positions)
        adjoint, _, adjoint_inverse = self._adjoints()
        L_X_B, columns = self._body_jacobian(frame, q)
        W_H_L = self.forward_kinematics(frame, H, q)
        return adjoint(W_H_L) @ self._assemble_columns(
            L_X_B @ adjoint_inverse(H), columns
        )

    def relative_jacobian(self, frame: str, joint_positions: Any) -> ArrayT:
        r"""Compute the Jacobian of ``frame`` relative to the root link.

        These are the joint columns of :meth:`jacobian` with the base at the identity,
        expressed in :attr:`frame_velocity_representation`.

        .. math::

            {}^C v_{B,F} = J \dot{s}

        Args:
            frame (str): Name of the target link or frame.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Relative Jacobian of shape ``(..., 6, NDoF)``.

        Raises:
            ValueError: If ``frame`` is not in the robot model.
        """
        J = self.jacobian(frame, self.math.eye4, joint_positions)
        return self.math.submatrix(J, slice(None), slice(6, None))

    def jacobian_dot(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
    ) -> ArrayT:
        r"""Compute the time derivative of the floating-base Jacobian of ``frame``.

        Expressed in :attr:`frame_velocity_representation`.

        .. math::

            {}^C \dot{v}_F = J \dot{\nu} + \dot{J} \nu, \qquad
            \dot{J} = {}^C \dot{X}_F \, {}^F J + {}^C X_F \, {}^F \dot{J}

        where :math:`{}^F J` is the body-fixed Jacobian, whose joint columns vary as

        .. math::

            \frac{d}{dt} \left( {}^F X_i S_i \right) = {}^F v_{F,i} \times \left( {}^F X_i S_i \right)

        with :math:`{}^F v_{F,i}` the velocity of body :math:`i` relative to the frame.

        Args:
            frame (str): Name of the target link or frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base velocity vector(s) of shape ``(..., 6)`` in
                :attr:`frame_velocity_representation`.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Jacobian time derivative of shape ``(..., 6, 6 + NDoF)``.

        Raises:
            ValueError: If ``frame`` is not in the robot model.
        """
        math = self.math
        H = math.asarray(base_transform)
        q = math.as_vector(joint_positions)
        nu_base = math.as_vector(base_velocity)
        q_dot = math.as_vector(joint_velocities)
        adjoint, adjoint_derivative, adjoint_inverse = self._adjoints()

        L_X_B, columns = self._body_jacobian(frame, q)
        # Walking from the frame to the base, v_rel is the velocity of the current body
        # relative to the frame, so that d/dt (L_X_i S_i) = v_rel x (L_X_i S_i).
        v_rel = math.zeros(6)
        columns_dot = []
        for dof, column in columns:
            twist = math.submatrix(column, slice(None), 0)
            columns_dot.append((dof, math.column(math.spatial_cross(v_rel, twist))))
            v_rel = v_rel - math.mxv(column, math.segment(q_dot, dof, dof + 1))
        L_X_B_dot = math.spatial_skew(v_rel) @ L_X_B

        B_X_C = adjoint_inverse(H)
        v_base = math.mxv(B_X_C, nu_base)
        B_X_C_dot = adjoint_derivative(math.homogeneous_inverse(H), -v_base)
        J = self._assemble_columns(L_X_B @ B_X_C, columns)
        J_dot = self._assemble_columns(
            L_X_B_dot @ B_X_C + L_X_B @ B_X_C_dot, columns_dot
        )

        W_H_L = self.forward_kinematics(frame, H, q)
        C_X_L = adjoint(W_H_L)
        nu_frame = math.mxv(C_X_L, math.mxv(L_X_B, v_base) - v_rel)
        return adjoint_derivative(W_H_L, nu_frame) @ J + C_X_L @ J_dot

    # --- Composite rigid bodies: mass matrix, momentum and center of mass ---

    def _composite_inertias(self, X: list[ArrayT]) -> list[ArrayT]:
        r"""Inertia of the subtree rooted at each body.

        .. math::

            I^c_i = I_i + \sum_{j \,:\, p(j) = i} X_j^\top I^c_j X_j
        """
        bodies = self.model.bodies
        inertias = [body.inertia for body in bodies]
        for i in range(len(bodies) - 1, 0, -1):
            parent = bodies[i].parent
            inertias[parent] = (
                inertias[parent] + self.math.mT(X[i]) @ inertias[i] @ X[i]
            )
        return inertias

    def mass_matrix(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        r"""Compute the floating-base mass matrix.

        Implements Featherstone's Composite Rigid Body Algorithm (CRBA), with the base
        treated as a 6-DoF joint.

        .. math::

            M_{ij} = M_{ji}^\top = S_i^\top \, {}^j X_i^\top I^c_j S_j

        for :math:`j` in the subtree of :math:`i`, and zero if the two are on different branches.
        :math:`I^c_j` is the inertia of the subtree of :math:`j`, and :math:`S_0 = {}^B X_C`.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Mass matrix of shape ``(..., 6 + NDoF, 6 + NDoF)``.
        """
        math = self.math
        bodies = self.model.bodies
        _, _, adjoint_inverse = self._adjoints()
        X = self._joint_transforms(math.as_vector(joint_positions))
        inertias = self._composite_inertias(X)

        # The base is treated as a 6-DoF joint with motion subspace B_X_C.
        S = [adjoint_inverse(math.asarray(base_transform))]
        S += [body.joint.motion_subspace() for body in bodies[1:]]
        position = [0] + [body.joint.idx + 1 for body in bodies[1:]]
        sizes = [6] + [1] * self.NDoF
        zeros = {(m, n): math.zeros(m, n) for m in (1, 6) for n in (1, 6)}
        M = [[zeros[rows, cols] for cols in sizes] for rows in sizes]
        for i in range(len(bodies)):
            F = inertias[i] @ S[i]
            M[position[i]][position[i]] = math.mT(S[i]) @ F
            j = i
            while j > 0:
                F = math.mT(X[j]) @ F
                j = bodies[j].parent
                block = math.mT(S[j]) @ F
                M[position[j]][position[i]] = block
                M[position[i]][position[j]] = math.mT(block)
        return math.block(M)

    def _base_momentum(self, H: ArrayT, q: ArrayT) -> tuple[ArrayT, ArrayT]:
        r"""Composite inertia, and momentum matrix about the base origin in base coordinates.

        .. math::

            I^c_0, \qquad P = \begin{bmatrix}
                I^c_0 \, {}^B X_C & \cdots & {}^i X_B^\top I^c_i S_i & \cdots
            \end{bmatrix}
        """
        math = self.math
        _, _, adjoint_inverse = self._adjoints()
        X = self._joint_transforms(q)
        inertias = self._composite_inertias(X)
        X_base = [math.eye6]
        columns = []
        for i, body in enumerate(self.model.bodies[1:], start=1):
            X_base.append(X[i] @ X_base[body.parent])
            momentum = inertias[i] @ body.joint.motion_subspace()
            columns.append((body.joint.idx, math.mT(X_base[i]) @ momentum))
        return inertias[0], self._assemble_columns(
            inertias[0] @ adjoint_inverse(H), columns
        )

    def centroidal_momentum_matrix(
        self, base_transform: Any, joint_positions: Any
    ) -> ArrayT:
        r"""Compute the Centroidal Momentum Matrix (Orin et al., 2013).

        Maps the generalized velocity to the momentum about the center of mass, without
        assembling the mass matrix.

        .. math::

            h_G = J_{cm} \nu, \qquad
            J_{cm} = \begin{bmatrix} R & 0 \\ 0 & R \end{bmatrix}
                \begin{bmatrix} 1 & 0 \\ -c^\wedge & 1 \end{bmatrix} P

        where :math:`P \nu` is the momentum about the base origin and :math:`c` the center of mass,
        both in base coordinates. :math:`R = {}^W R_B`, or the identity in the body-fixed
        representation.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Centroidal momentum matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        math = self.math
        H = math.asarray(base_transform)
        inertia, momentum = self._base_momentum(H, math.as_vector(joint_positions))
        linear = math.submatrix(momentum, slice(0, 3), slice(None))
        angular = math.submatrix(momentum, slice(3, 6), slice(None))
        minus_skew_com = (
            math.submatrix(inertia, slice(0, 3), slice(3, 6)) / self.get_total_mass()
        )
        Jcm = math.block([[linear], [angular + minus_skew_com @ linear]])
        if (
            self.frame_velocity_representation
            == Representations.BODY_FIXED_REPRESENTATION
        ):
            return Jcm
        return math.adjoint_mixed(H) @ Jcm

    def CoM_position(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        r"""Compute the center of mass position in world coordinates.

        .. math::

            p_G = \frac{1}{m} \sum_i m_i \, {}^W H_i \, c_i

        where :math:`c_i` is the center of mass of link :math:`i` in homogeneous link coordinates.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Center of mass position(s) of shape ``(..., 3)``.
        """
        poses = self.link_poses(base_transform, joint_positions)
        moments = [
            self.math.mxv(poses[name], link.first_moment())
            for name, link in self.model.links.items()
        ]
        return self.math.segment(sum(moments), 0, 3) / self.get_total_mass()

    def CoM_jacobian(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        r"""Compute the Jacobian of the center of mass position.

        Maps the generalized velocity, in :attr:`frame_velocity_representation`, to the
        linear velocity of the center of mass in world coordinates.

        .. math::

            \dot{p}_G = J_G \nu, \qquad J_G = \frac{1}{m} \, {}^W R_B \, P_{lin}

        where :math:`P_{lin}` are the linear rows of the momentum matrix in base coordinates.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Center of mass Jacobian of shape ``(..., 3, 6 + NDoF)``.
        """
        math = self.math
        H = math.asarray(base_transform)
        _, momentum = self._base_momentum(H, math.as_vector(joint_positions))
        linear = math.submatrix(momentum, slice(0, 3), slice(None))
        return math.rotation(H) @ linear / self.get_total_mass()

    def get_total_mass(self) -> ArrayT:
        """Compute the total mass of the robot.

        Returns:
            ArrayT: Sum of the masses of all the links.
        """
        return self.model.get_total_mass()

    # --- Dynamics ---

    def _external_wrenches(
        self, external_wrenches: dict[str, Any] | None, H: ArrayT, q: ArrayT
    ) -> Iterator[tuple[int, ArrayT]]:
        """Index of the loaded bodies, and wrenches in body coordinates."""
        math = self.math
        adjoint, _, _ = self._adjoints()
        for frame, wrench in (external_wrenches or {}).items():
            i, body_H_frame = self.model.attachment(frame)
            C_X_L = adjoint(self.forward_kinematics(frame, H, q))
            C_X_body = C_X_L @ math.adjoint_inverse(body_H_frame)
            yield i, math.mxv(math.mT(C_X_body), math.as_vector(wrench))

    def rnea(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        base_acceleration: Any,
        joint_accelerations: Any,
        g: Any,
        external_wrenches: dict[str, Any] | None = None,
    ) -> ArrayT:
        r"""Compute the floating-base inverse dynamics.

        Implements the Recursive Newton-Euler Algorithm (RNEA), in
        :attr:`frame_velocity_representation`. It returns the generalized forces producing the
        given accelerations

        .. math::

            \begin{bmatrix} f_B \\ \tau \end{bmatrix} =
                M(q) \dot{\nu} + C(q, \nu) \nu + g(q) - \sum_k J_k^\top f_k

        Zero accelerations yield the bias forces, with a zero ``g`` the Coriolis term, and zero
        velocities too the gravity term.

        The outward pass computes velocities, accelerations and forces of the bodies

        .. math::

            v_i &= X_i v_{p(i)} + S_i \dot{s}_i \\
            a_i &= X_i a_{p(i)} + v_i \times S_i \dot{s}_i + S_i \ddot{s}_i \\
            f_i &= I_i a_i + v_i \times^* I_i v_i - f^{ext}_i

        starting from the base, where gravity enters as a fictitious acceleration

        .. math::

            v_0 = {}^B X_C \, v_B, \qquad
            a_0 = {}^B X_C \, (\dot{v}_B - {}^C \dot{X}_B \, v_0) - {}^B g

        The inward pass projects the forces accumulated from the leaves

        .. math::

            f_{p(i)} \mathrel{+}= X_i^\top f_i, \qquad
            \tau_i = S_i^\top f_i, \qquad f_B = {}^B X_C^\top f_0

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base velocity vector(s) of shape ``(..., 6)`` in
                :attr:`frame_velocity_representation`.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.
            base_acceleration: Derivative of ``base_velocity``, of shape ``(..., 6)``.
            joint_accelerations: Joint acceleration vector(s) of shape ``(..., NDoF)``.
            g: 6D gravity acceleration in world coordinates of shape ``(..., 6)``, e.g.
                ``[0, 0, -9.80665, 0, 0, 0]``.
            external_wrenches (dict[str, Any] | None, optional): 6D wrench(es) of shape
                ``(..., 6)`` keyed by link or frame name, dual to the frame velocity in
                :attr:`frame_velocity_representation`.

        Returns:
            ArrayT: Generalized forces ``[base, joints]`` of shape ``(..., 6 + NDoF)``.
        """
        math = self.math
        bodies = self.model.bodies
        H = math.asarray(base_transform)
        q = math.as_vector(joint_positions)
        nu_base = math.as_vector(base_velocity)
        q_dot = math.as_vector(joint_velocities)
        nu_dot_base = math.as_vector(base_acceleration)
        q_ddot = math.as_vector(joint_accelerations)
        _, adjoint_derivative, adjoint_inverse = self._adjoints()
        B_X_C = adjoint_inverse(H)

        X = self._joint_transforms(q)
        v = [math.mxv(B_X_C, nu_base)]
        bias = math.mxv(adjoint_derivative(H, nu_base), v[0])
        gravity = math.mxv(math.adjoint_mixed_inverse(H), math.as_vector(g))
        a = [math.mxv(B_X_C, nu_dot_base - bias) - gravity]
        for i, body in enumerate(bodies[1:], start=1):
            dof = body.joint.idx
            S = body.joint.motion_subspace()
            v_joint = math.mxv(S, math.segment(q_dot, dof, dof + 1))
            a_joint = math.mxv(S, math.segment(q_ddot, dof, dof + 1))
            v.append(math.mxv(X[i], v[body.parent]) + v_joint)
            a.append(
                math.mxv(X[i], a[body.parent])
                + math.spatial_cross(v[i], v_joint)
                + a_joint
            )

        f = [
            math.mxv(body.inertia, a_i)
            + math.spatial_cross_star(v_i, math.mxv(body.inertia, v_i))
            for body, v_i, a_i in zip(bodies, v, a)
        ]
        for i, wrench in self._external_wrenches(external_wrenches, H, q):
            f[i] = f[i] - wrench
        tau = [math.zeros(1)] * self.NDoF
        for i in range(len(bodies) - 1, 0, -1):
            joint, parent = bodies[i].joint, bodies[i].parent
            tau[joint.idx] = math.mxv(math.mT(joint.motion_subspace()), f[i])
            f[parent] = f[parent] + math.mxv(math.mT(X[i]), f[i])
        return math.concatenate([math.mxv(math.mT(B_X_C), f[0]), *tau])

    def aba(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        joint_torques: Any,
        g: Any,
        external_wrenches: dict[str, Any] | None = None,
    ) -> ArrayT:
        r"""Compute the floating-base forward dynamics.

        Implements Featherstone's O(N) Articulated Body Algorithm (ABA). Uniform gravity only
        shifts the base acceleration, hence it is added at the end.

        Solves the equations of motion for the accelerations

        .. math::

            \dot{\nu} = M^{-1} \left( \begin{bmatrix} 0 \\ \tau \end{bmatrix}
                + \sum_k J_k^\top f_k - h(q, \nu) \right)

        The outward pass computes the velocities :math:`v_i` as in :meth:`rnea`, and

        .. math::

            c_i = v_i \times S_i \dot{s}_i, \qquad
            p^A_i = v_i \times^* I_i v_i - f^{ext}_i, \qquad I^A_i = I_i

        The inward pass accumulates the articulated inertias and bias forces

        .. math::

            U_i &= I^A_i S_i, \qquad D_i = S_i^\top U_i, \qquad u_i = \tau_i - S_i^\top p^A_i \\
            I^a_i &= I^A_i - U_i D_i^{-1} U_i^\top, \qquad
            p^a_i = p^A_i + I^a_i c_i + U_i D_i^{-1} u_i \\
            I^A_{p(i)} &\mathrel{+}= X_i^\top I^a_i X_i, \qquad p^A_{p(i)} \mathrel{+}= X_i^\top p^a_i

        The last outward pass computes the accelerations, from the one of the base

        .. math::

            a_0 &= - (I^A_0)^{-1} p^A_0, \qquad a'_i = X_i a_{p(i)} + c_i \\
            \ddot{s}_i &= D_i^{-1} (u_i - U_i^\top a'_i), \qquad a_i = a'_i + S_i \ddot{s}_i

        Gravity and the change of representation affect only the base

        .. math::

            \dot{v}_B = {}^C X_B (a_0 + {}^B g) + {}^C \dot{X}_B \, v_0

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base velocity vector(s) of shape ``(..., 6)`` in
                :attr:`frame_velocity_representation`.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.
            joint_torques: Joint torque/force vector(s) of shape ``(..., NDoF)``.
            g: 6D gravity acceleration in world coordinates of shape ``(..., 6)``, e.g.
                ``[0, 0, -9.80665, 0, 0, 0]``.
            external_wrenches (dict[str, Any] | None, optional): 6D wrench(es) of shape
                ``(..., 6)`` keyed by link or frame name, dual to the frame velocity in
                :attr:`frame_velocity_representation`.

        Returns:
            ArrayT: Generalized accelerations ``[base, joints]`` of shape ``(..., 6 + NDoF)``
            in :attr:`frame_velocity_representation`.
        """
        math = self.math
        bodies = self.model.bodies
        H = math.asarray(base_transform)
        q = math.as_vector(joint_positions)
        nu_base = math.as_vector(base_velocity)
        q_dot = math.as_vector(joint_velocities)
        torques = math.as_vector(joint_torques)
        adjoint, adjoint_derivative, adjoint_inverse = self._adjoints()

        # Outward pass: velocities and velocity-product accelerations.
        X = self._joint_transforms(q)
        v = [math.mxv(adjoint_inverse(H), nu_base)]
        c = [math.zeros(6)]
        for i, body in enumerate(bodies[1:], start=1):
            dof = body.joint.idx
            v_joint = math.mxv(
                body.joint.motion_subspace(), math.segment(q_dot, dof, dof + 1)
            )
            v.append(math.mxv(X[i], v[body.parent]) + v_joint)
            c.append(math.spatial_cross(v[i], v_joint))

        inertia = [body.inertia for body in bodies]
        bias = [
            math.spatial_cross_star(v_i, math.mxv(I_i, v_i))
            for I_i, v_i in zip(inertia, v)
        ]
        for i, wrench in self._external_wrenches(external_wrenches, H, q):
            bias[i] = bias[i] - wrench

        # Inward pass: articulated inertias and bias forces.
        gains: list[Any] = [None] * len(bodies)
        drives: list[Any] = [None] * len(bodies)
        for i in range(len(bodies) - 1, 0, -1):
            joint, parent = bodies[i].joint, bodies[i].parent
            S, dof = joint.motion_subspace(), joint.idx
            U = inertia[i] @ S
            D = math.mT(S) @ U
            u = math.segment(torques, dof, dof + 1) - math.mxv(math.mT(S), bias[i])
            gains[i] = U / D
            drives[i] = u / math.item(D, 0)
            I_a = inertia[i] - gains[i] @ math.mT(U)
            p_a = bias[i] + math.mxv(I_a, c[i]) + math.mxv(gains[i], u)
            inertia[parent] = inertia[parent] + math.mT(X[i]) @ I_a @ X[i]
            bias[parent] = bias[parent] + math.mxv(math.mT(X[i]), p_a)

        # Outward pass: accelerations.
        a = [math.solve_spd(inertia[0], -bias[0])]
        q_ddot = [math.zeros(1)] * self.NDoF
        for i, body in enumerate(bodies[1:], start=1):
            a_i = math.mxv(X[i], a[body.parent]) + c[i]
            q_ddot_i = drives[i] - math.mxv(math.mT(gains[i]), a_i)
            q_ddot[body.joint.idx] = q_ddot_i
            a.append(a_i + math.mxv(body.joint.motion_subspace(), q_ddot_i))

        a_base = a[0] + math.mxv(math.adjoint_mixed_inverse(H), math.as_vector(g))
        nu_dot_base = math.mxv(adjoint(H), a_base) + math.mxv(
            adjoint_derivative(H, nu_base), v[0]
        )
        return math.concatenate([nu_dot_base, *q_ddot])
