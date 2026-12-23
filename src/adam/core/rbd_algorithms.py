# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic

from adam.core.array_ops import ArrayT
from adam.core.constants import Representations
from adam.core.spatial_math import SpatialMath
from adam.model import Model


class RBDAlgorithms(Generic[ArrayT]):
    """Rigid-body algorithms for floating-base systems (Featherstone, 2008).

    The algorithms run on ``model.bodies``: body 0 is the floating base and every other
    body is moved by exactly one actuated joint. Frame quantities are expressed in the
    active velocity representation ``C``; ``B`` denotes the base and ``L`` the target
    frame. All inputs accept leading batch dimensions on the backends supporting them.
    """

    def __init__(self, model: Model, math: SpatialMath[ArrayT]) -> None:
        self.model = model
        self.math = math
        self.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)

    @property
    def NDoF(self) -> int:
        return self.model.NDoF

    @property
    def frame_velocity_representation(self) -> Representations:
        """Active velocity representation."""
        return Representations(self._representation)

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Set the velocity representation used by the subsequent calls."""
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
        """Homogeneous transform from ``frame`` to world."""
        q = self.math.as_vector(joint_positions)
        body_index, H = self.model.attachment(frame)
        for body in self.model.path_to_base(body_index):
            H = body.joint.homogeneous(self.math.item(q, body.joint.idx)) @ H
        return self.math.asarray(base_transform) @ H

    def link_poses(
        self, base_transform: Any, joint_positions: Any
    ) -> dict[str, ArrayT]:
        """Homogeneous transforms from every link to world, keyed by link name."""
        q = self.math.as_vector(joint_positions)
        poses = [self.math.asarray(base_transform)]
        for body in self.model.bodies[1:]:
            H = body.joint.homogeneous(self.math.item(q, body.joint.idx))
            poses.append(poses[body.parent] @ H)
        attachments = {link: self.model.attachment(link) for link in self.model.links}
        return {link: poses[body] @ H for link, (body, H) in attachments.items()}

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
        """Floating-base Jacobian of ``frame``."""
        H = self.math.asarray(base_transform)
        q = self.math.as_vector(joint_positions)
        adjoint, _, adjoint_inverse = self._adjoints()
        L_X_B, columns = self._body_jacobian(frame, q)
        W_H_L = self.forward_kinematics(frame, H, q)
        return adjoint(W_H_L) @ self._assemble_columns(
            L_X_B @ adjoint_inverse(H), columns
        )

    def relative_jacobian(self, frame: str, joint_positions: Any) -> ArrayT:
        """Joint columns of the Jacobian of ``frame`` with the base at the identity."""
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
        """Time derivative of the floating-base Jacobian of ``frame``."""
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
        """Inertia of the subtree rooted at each body."""
        bodies = self.model.bodies
        inertias = [body.inertia for body in bodies]
        for i in range(len(bodies) - 1, 0, -1):
            parent = bodies[i].parent
            inertias[parent] = (
                inertias[parent] + self.math.mT(X[i]) @ inertias[i] @ X[i]
            )
        return inertias

    def mass_matrix(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        """Floating-base mass matrix, via the Composite Rigid Body Algorithm."""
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
        M = [[math.zeros(rows, cols) for cols in sizes] for rows in sizes]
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
        """Composite inertia, and momentum matrix about the base origin in base coordinates."""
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
        """Centroidal Momentum Matrix (Orin et al., 2013)."""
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
        """Center of mass position in world coordinates."""
        poses = self.link_poses(base_transform, joint_positions)
        moments = [
            self.math.mxv(poses[name], link.first_moment())
            for name, link in self.model.links.items()
        ]
        return self.math.segment(sum(moments), 0, 3) / self.get_total_mass()

    def CoM_jacobian(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        """Jacobian of the center of mass position."""
        math = self.math
        H = math.asarray(base_transform)
        _, momentum = self._base_momentum(H, math.as_vector(joint_positions))
        linear = math.submatrix(momentum, slice(0, 3), slice(None))
        return math.rotation(H) @ linear / self.get_total_mass()

    def get_total_mass(self) -> ArrayT:
        """Total mass of the robot."""
        return self.model.get_total_mass()

    # --- Dynamics ---

    def rnea(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        g: Any,
    ) -> ArrayT:
        """Generalized bias forces, via the Recursive Newton-Euler Algorithm.

        Accelerations are zero in the active representation. A zero ``g`` yields the
        Coriolis term, zero velocities yield the gravity term.
        """
        math = self.math
        bodies = self.model.bodies
        H = math.asarray(base_transform)
        nu_base = math.as_vector(base_velocity)
        q_dot = math.as_vector(joint_velocities)
        _, adjoint_derivative, adjoint_inverse = self._adjoints()
        B_X_C = adjoint_inverse(H)

        X = self._joint_transforms(math.as_vector(joint_positions))
        v = [math.mxv(B_X_C, nu_base)]
        bias = math.mxv(adjoint_derivative(H, nu_base), v[0])
        gravity = math.mxv(math.adjoint_mixed_inverse(H), math.as_vector(g))
        a = [-gravity - math.mxv(B_X_C, bias)]
        for i, body in enumerate(bodies[1:], start=1):
            dof = body.joint.idx
            v_joint = math.mxv(
                body.joint.motion_subspace(), math.segment(q_dot, dof, dof + 1)
            )
            v.append(math.mxv(X[i], v[body.parent]) + v_joint)
            a.append(math.mxv(X[i], a[body.parent]) + math.spatial_cross(v[i], v_joint))

        f = [
            math.mxv(body.inertia, a_i)
            + math.spatial_cross_star(v_i, math.mxv(body.inertia, v_i))
            for body, v_i, a_i in zip(bodies, v, a)
        ]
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
        """Generalized accelerations, via the Articulated Body Algorithm.

        ``external_wrenches`` maps frame names to wrenches dual to the frame velocity in
        the active representation. Uniform gravity only shifts the base acceleration.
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
        for frame, wrench in (external_wrenches or {}).items():
            i, body_H_frame = self.model.attachment(frame)
            C_X_L = adjoint(self.forward_kinematics(frame, H, q))
            C_X_body = C_X_L @ math.adjoint_inverse(body_H_frame)
            bias[i] = bias[i] - math.mxv(math.mT(C_X_body), math.as_vector(wrench))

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
        a = [math.solve(inertia[0], -bias[0])]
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
