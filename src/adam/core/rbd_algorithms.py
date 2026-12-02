# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

"""Level-batched rigid-body kinematics and dynamics algorithms for floating-base robots.

Static model quantities (tree topology, joint screws, spatial inertias) are packed once
by :meth:`~adam.model.Model.to_model_data`. Each algorithm then runs one batched
operation per tree *level* instead of one per body, so sequential depth equals tree depth
and all array inputs accept arbitrary leading batch dimensions (except CasADi, whose
matrices are 2-D). No host synchronization or data-dependent Python control flow occurs
in the hot path, keeping the algorithms compatible with ``jax.jit``, ``torch.compile``
and CUDA graphs.

Spatial vectors are ordered ``[linear; angular]``. Every quantity is computed with
body-fixed base velocities and converted to the requested
:class:`~adam.core.constants.Representations` at the boundary.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

import numpy as np

from adam.core.backends import _Ops
from adam.core.constants import Representations
from adam.core.spatial_math import (
    SE3,
    Adjoint,
    SpatialInertia,
    SpatialMath,
    Twist,
    Wrench,
)
from adam.core.tree_components import (
    ABAPivot,
    FrameChain,
    JointTransforms,
    LevelTransforms,
)
from adam.model.model import NO_DOF, ModelData


class RBDAlgorithms:
    """Rigid-body kinematics and dynamics algorithms for a floating-base kinematic tree."""

    def __init__(
        self,
        data: ModelData,
        ops: _Ops,
        frame_velocity_representation: Representations = Representations.MIXED_REPRESENTATION,
    ) -> None:
        """
        Args:
            data (ModelData): model arrays from :meth:`~adam.model.Model.to_model_data`,
                built with the same ``ops``.
            ops (_Ops): backend array ops the algorithms run on.
            frame_velocity_representation (Representations): default representation of the
                frame velocities, used when a call passes ``representation=None``.
        """
        self.ops = ops
        self.math = SpatialMath(ops)
        self.frame_velocity_representation = frame_velocity_representation
        self.NDoF = data.num_dofs
        self._data = data
        self._joints = JointTransforms(data, self.math)

        const, index = ops.const, ops.index
        chain = data.dof_chain[data.node_of_dof]  # (n, n): DoF j moves joint i
        self._eye6 = const(np.eye(6))
        self._S = const(data.S)
        self._inertia = data.inertia
        self._com = data.com
        self._total_mass = data.mass.sum()
        self._com_weight = self._compute_com_weight(data.mass, self._total_mass)
        self._dof_mask = const(data.dof_of_node != NO_DOF)
        self._node_of_dof = index(data.node_of_dof)
        self._parent_in_level = [index(p) for p in data.parent_in_level]
        self._children_to_parent = [const(m) for m in data.children_to_parent]
        self._chain = const(chain)
        self._strict_chain = const(chain & ~np.eye(data.num_dofs, dtype=bool))
        self._eye_dofs = const(np.eye(data.num_dofs))
        self._frames = {
            name: FrameChain.from_attachment(attachment, data, self.math)
            for name, attachment in data.frames.items()
        }

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the default frame velocity representation."""
        self.frame_velocity_representation = representation

    def _compute_com_weight(self, mass, total_mass):
        if self.ops.eager and float(total_mass) == 0.0:
            return self.ops.zeros(mass.shape)
        return mass / self.ops.asarray(total_mass).reshape(())

    def with_parameters(
        self,
        *,
        origin,
        inertia,
        mass,
        com,
        frame_offsets: dict[str, Any] | None = None,
    ) -> RBDAlgorithms:
        """Return a shallow view rebound to updated link/joint parameter arrays."""
        cloned = copy.copy(self)
        cloned._joints = self._joints.with_origin(origin)
        cloned._inertia = inertia
        cloned._com = com
        cloned._total_mass = mass.sum()
        cloned._com_weight = self._compute_com_weight(mass, cloned._total_mass)
        if frame_offsets:
            cloned._frames = {
                name: (
                    frame.with_offset(frame_offsets[name])
                    if name in frame_offsets
                    else frame
                )
                for name, frame in self._frames.items()
            }
        return cloned

    @property
    def model_data(self) -> ModelData:
        """Nominal level-ordered model arrays (not affected by :meth:`with_parameters`)."""
        return self._data

    def _rep(self, representation: Representations | None) -> Representations:
        return (
            self.frame_velocity_representation
            if representation is None
            else representation
        )

    # ------------------------------------------------------------------ public
    def forward_kinematics(self, frame: str, base_transform, joint_positions):
        H, q = self._prepare(base_transform, joint_positions)
        f = self._frame(frame)
        frame_pose = self._pose(H) @ f.end_pose(self._joints, q)
        return self.ops.output(frame_pose.as_matrix())

    def link_poses(self, base_transform, joint_positions) -> dict[str, Any]:
        H, q = self._prepare(base_transform, joint_positions)
        world = self.mm(H[..., None, :, :], self._base_poses(q))
        return {
            name: self.ops.output(world[..., i, :, :])
            for i, name in enumerate(self._data.names)
        }

    def jacobian(
        self,
        frame: str,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        H, q = self._prepare(base_transform, joint_positions)
        return self.ops.output(
            self._jacobian(frame, self._pose(H), q, self._rep(representation))
        )

    def relative_jacobian(
        self,
        frame: str,
        joint_positions,
        representation: Representations | None = None,
    ):
        q = self.ops.asarray(joint_positions)
        rep = self._rep(representation)
        f = self._frame(frame)
        poses = f.path_poses(self._joints, q)
        T = f.pose(poses)
        J = f.joint_jacobian(poses, T.adjoint().inverse())
        return self.ops.output(self.mm(self._from_body(T, rep), J))

    def jacobian_dot(
        self,
        frame: str,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        representation: Representations | None = None,
    ):
        H, q, nu, qd = self._prepare(
            base_transform, joint_positions, base_velocity, joint_velocities
        )
        rep = self._rep(representation)
        base = self._pose(H)
        f = self._frame(frame)
        path_poses = f.path_poses(self._joints, q)
        B_H_L = f.pose(path_poses)
        B_v_C = Twist(self.mv(self._to_body(base, rep), nu), self.math)
        J, J_dot, v = self._frame_jacobian_and_derivative(
            f, path_poses, B_H_L, B_v_C, qd
        )
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return self.ops.output(J_dot)

        # d/dt (C_X_L J X) with C_X_L mapping the frame velocity to rep and X the base one
        C_X_L = self._representation_adjoint(base @ B_H_L, rep)
        C_X_L_dot = C_X_L.derivative(C_X_L.apply(v))
        X, X_dot = self._base_velocity_map(base, B_v_C, rep, tuple(H.shape[:-2]))
        C_X_L = C_X_L.as_matrix()
        result = (
            self.mm(C_X_L_dot, self.mm(J, X))
            + self.mm(C_X_L, self.mm(J_dot, X))
            + self.mm(C_X_L, self.mm(J, X_dot))
        )
        return self.ops.output(result)

    def _frame_jacobian_and_derivative(
        self, f: FrameChain, path_poses: SE3, B_H_L: SE3, B_v_C: Twist, qd
    ):
        """Body-fixed Jacobian of the frame, its derivative and the frame velocity.

        The base columns take the body-fixed base velocity ``B_v_C``.
        """
        math = self.math
        L_H_B = B_H_L.inverse()
        v = L_H_B.adjoint().apply(B_v_C)
        base_jacobian = B_H_L.adjoint().inverse().as_matrix()
        base_jacobian_dot = L_H_B.adjoint().derivative(v)
        joint_jacobians = [None] * self._data.num_dofs
        joint_jacobian_dots = [None] * self._data.num_dofs
        for path_index, dof, S in f.actuated_path():
            L_X_j = (L_H_B @ path_poses.take(path_index)).adjoint()
            J_j = L_X_j.apply(Twist(S, math))
            v = v + J_j * qd[..., dof, None]
            joint_jacobians[dof] = J_j.vector
            joint_jacobian_dots[dof] = self.mv(L_X_j.derivative(v), S)

        batch_shape = tuple(base_jacobian.shape[:-2])
        zero_column = self.ops.zeros(batch_shape + (6,))
        J = self.ops.cat(
            [base_jacobian, self._columns(joint_jacobians, zero_column, batch_shape)],
            -1,
        )
        J_dot = self.ops.cat(
            [
                base_jacobian_dot,
                self._columns(joint_jacobian_dots, zero_column, batch_shape),
            ],
            -1,
        )
        return J, J_dot, v

    def _base_velocity_map(
        self, base: SE3, B_v_C: Twist, rep: Representations, batch_shape
    ):
        """``X = diag(B_X_C, I)`` mapping generalized velocities in ``rep`` to body-fixed, and ``dX/dt``."""
        n, ops = self._data.num_dofs, self.ops
        zeros_6n = ops.zeros(batch_shape + (6, n))
        identity = ops.expand(self._eye_dofs, batch_shape + (n, n))
        base_to_body = self._representation_adjoint(base, rep).inverse().as_matrix()
        X = ops.cat(
            [
                ops.cat([base_to_body, zeros_6n], -1),
                ops.cat([ops.zeros(batch_shape + (n, 6)), identity], -1),
            ],
            -2,
        )
        base_to_body_dot = self._representation_adjoint(base.inverse(), rep).derivative(
            -B_v_C
        )
        X_dot = ops.cat(
            [
                ops.cat([base_to_body_dot, zeros_6n], -1),
                ops.zeros(batch_shape + (n, 6 + n)),
            ],
            -2,
        )
        return X, X_dot

    def CoM_position(self, base_transform, joint_positions):
        H, q = self._prepare(base_transform, joint_positions)
        coms = SE3.from_matrix(self._base_poses(q), self.math).act(self._com)
        com = (coms * self._com_weight[:, None]).sum(-2)
        return self.ops.output(self._pose(H).act(com))

    def CoM_jacobian(
        self,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        H, q = self._prepare(base_transform, joint_positions)
        rep = self._rep(representation)
        base = self._pose(H)
        Ic, F, _ = self._composite_rigid_bodies(q)
        linear = self._base_rows(Ic, F, self._to_body(base, rep))[..., :3, :]
        return self.ops.output(self.mm(base.R, linear) / self._total_mass)

    def crba(
        self,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        """Composite Rigid Body Algorithm: returns ``(mass_matrix, centroidal_momentum_matrix)``."""
        H, q = self._prepare(base_transform, joint_positions)
        rep = self._rep(representation)
        Ic, F, poses = self._composite_rigid_bodies(q)
        Q = self._to_body(self._pose(H), rep)
        rows = self._base_rows(Ic, F, Q)
        M = self._mass_matrix_from_crba(rows, Q, F, poses)
        Jcm = self._cmm_from_crba(H, Ic, rows, rep)
        return self.ops.output(M), self.ops.output(Jcm)

    def mass_matrix(
        self,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        H, q = self._prepare(base_transform, joint_positions)
        rep = self._rep(representation)
        Ic, F, poses = self._composite_rigid_bodies(q)
        Q = self._to_body(self._pose(H), rep)
        rows = self._base_rows(Ic, F, Q)
        return self.ops.output(self._mass_matrix_from_crba(rows, Q, F, poses))

    def centroidal_momentum_matrix(
        self,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        H, q = self._prepare(base_transform, joint_positions)
        rep = self._rep(representation)
        Ic, F, _ = self._composite_rigid_bodies(q)
        rows = self._base_rows(Ic, F, self._to_body(self._pose(H), rep))
        return self.ops.output(self._cmm_from_crba(H, Ic, rows, rep))

    def rnea(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        g,
        representation: Representations | None = None,
    ):
        """Inverse dynamics with zero joint and base accelerations (bias force)."""
        H, q, nu, qd, g = self._prepare(
            base_transform, joint_positions, base_velocity, joint_velocities, g
        )
        rep, math = self._rep(representation), self.math
        base = self._pose(H)
        B_X_C = self._to_body(base, rep)
        X = self._parent_to_child(q)
        v, c = self._velocities(X, self.mv(B_X_C, nu), qd)
        base_acc = self._bias_base_acceleration(base, nu, g, B_X_C, rep)
        a = Twist(self._sweep(X, base_acc, c.vector), math)
        f = SpatialInertia(self._inertia, math).apply(a) + self._velocity_product_force(
            v
        )
        F = self._accumulate(
            f.vector,
            1,
            X.apply_transpose,
        )
        tau_base = self.mv(self.ops.swap(B_X_C), F[..., 0, :])
        tau_joints = (self._S * F).sum(-1)[..., self._node_of_dof]
        return self.ops.output(self.ops.cat([tau_base, tau_joints], -1))

    def coriolis_term(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        representation: Representations | None = None,
    ):
        """Velocity-dependent part of the bias force: RNEA without gravity."""
        no_gravity = self.ops.zeros((6,))
        return self.rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            no_gravity,
            representation,
        )

    def gravity_term(
        self,
        base_transform,
        joint_positions,
        g,
        representation: Representations | None = None,
    ):
        """Gravity part of the bias force: RNEA at zero base and joint velocities."""
        base_at_rest = self.ops.zeros((6,))
        joints_at_rest = self.ops.zeros((self.NDoF,))
        return self.rnea(
            base_transform,
            joint_positions,
            base_at_rest,
            joints_at_rest,
            g,
            representation,
        )

    def aba(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        joint_torques,
        g,
        external_wrenches: dict | None = None,
        representation: Representations | None = None,
        check_singular: bool | None = None,
    ):
        """Featherstone articulated-body algorithm; returns ``[base_acc, joint_acc]``.

        A zero pivot ``S^T IA S`` (massless link with no rotor inertia) gives inf/NaN, which
        keeps the call free of host syncs. ``check_singular=True`` raises instead (this needs
        concrete values, so it cannot be traced); the default only checks on NumPy.
        """
        if check_singular is None:
            check_singular = self.ops.eager
        H, q, nu, qd, tau, g = self._prepare(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            joint_torques,
            g,
        )
        rep = self._rep(representation)
        base = self._pose(H)
        B_X_C, C_X_B = self._to_body(base, rep), self._from_body(base, rep)
        nu_b = self.mv(B_X_C, nu)

        X = self._parent_to_child(q)
        v, c = self._velocities(X, nu_b, qd)
        tau_nodes = self._joints.node_values(tau)
        # Initial bias force: velocity product minus the external force on each body.
        bias = self._velocity_product_force(v)
        if external_wrenches:
            bias = bias - self._external_body_forces(external_wrenches, base, q, rep)
        IA, pA, pivots = self._articulated_bodies(
            X, c.vector, bias.vector, tau_nodes, check_singular
        )

        free_base_acc = self.ops.solve(IA, -pA[..., None])[..., 0]
        joint_acc = self._joint_accelerations(X, c.vector, free_base_acc, pivots)
        # Joint accelerations are gravity-free: gravity only shifts the base acceleration.
        base_acc = free_base_acc + self.mv(
            self._to_body(base, Representations.MIXED_REPRESENTATION), g
        )
        base_acc = self._base_acceleration(base, C_X_B, nu_b, base_acc, rep)
        return self.ops.output(self.ops.cat([base_acc, joint_acc], -1))

    def get_total_mass(self):
        """Returns the total mass of the robot."""
        return self.ops.output(self._total_mass)

    # ---------------------------------------------------------------- boundary
    def mm(self, a, b):
        return self.ops.matmul(a, b)

    def mv(self, A, x):
        return self.math.mv(A, x)

    def _pose(self, H) -> SE3:
        return SE3.from_matrix(H, self.math)

    def _parent_to_child(self, q) -> LevelTransforms:
        """Motion transforms from every parent node to its child, split by level."""
        transforms = self._joints.poses(q).adjoint().inverse()
        return LevelTransforms(transforms, self._data.levels, self.math)

    def _prepare(self, H, *vectors):
        """Backend arrays sharing one batch shape: ``H`` (..., 4, 4) and vectors (..., k)."""
        H, vectors = self.ops.asarray(H), [self.ops.asarray(x) for x in vectors]
        shapes = [tuple(x.shape[:-1]) for x in vectors]
        batch = np.broadcast_shapes(tuple(H.shape[:-2]), *shapes)
        H = self.ops.expand(H, batch + tuple(H.shape[-2:]))
        return (H, *(self.ops.expand(x, batch + tuple(x.shape[-1:])) for x in vectors))

    def _representation_adjoint(self, pose: SE3, rep: Representations) -> Adjoint:
        """Maps body-fixed velocities of the frame at ``pose`` to ``rep`` (not body-fixed)."""
        if rep == Representations.MIXED_REPRESENTATION:
            return pose.rotation.adjoint()
        if rep == Representations.INERTIAL_FIXED_REPRESENTATION:
            return pose.adjoint()
        raise NotImplementedError(f"Unknown frame velocity representation: {rep}")

    def _to_body(self, pose: SE3, rep: Representations):
        """Map a velocity of the frame at ``pose`` from ``rep`` to body-fixed, (..., 6, 6)."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return self._eye6
        return self._representation_adjoint(pose, rep).inverse().as_matrix()

    def _from_body(self, pose: SE3, rep: Representations):
        """Map a body-fixed velocity of the frame at ``pose`` to ``rep``, (..., 6, 6)."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return self._eye6
        return self._representation_adjoint(pose, rep).as_matrix()

    def _frame(self, name: str) -> FrameChain:
        if name in self._frames:
            return self._frames[name]
        raise ValueError(f"{name} is not in the robot model.")

    def _columns(self, columns: list, zero_column, batch_shape):
        if not columns:
            return self.ops.zeros(batch_shape + (6, 0))
        return self.ops.cat(
            [
                (zero_column if column is None else column)[..., None]
                for column in columns
            ],
            -1,
        )

    # ------------------------------------------------------------ level sweeps
    def _propagate(self, root, k: int, step: Callable) -> list:
        """Root-to-leaves recursion ``x_d = step(d, x_parents)``; values are (..., L, *k dims)."""
        values = [root]
        for d, parent in enumerate(self._parent_in_level, start=1):
            values.append(step(d, values[-1][(..., parent) + (slice(None),) * k]))
        return values

    def _sum_into_parents(self, d: int, x, k: int):
        """Sum the level-``d`` values (..., L_d, *k dims) onto their parents in level d - 1."""
        lead, tail = tuple(x.shape[: x.ndim - k]), tuple(x.shape[x.ndim - k :])
        summed = self.mm(self._children_to_parent[d - 1], x.reshape(lead + (-1,)))
        return summed.reshape(tuple(summed.shape[:-1]) + tail)

    def _accumulate(self, x, k: int, transfer: Callable):
        """Leaves-to-root sum of ``x`` (..., N, *k dims): each node adds ``transfer(d, x)``."""
        levels = self._data.levels
        values = [x[(..., level) + (slice(None),) * k] for level in levels]
        for d in range(len(levels) - 1, 0, -1):
            up = transfer(d, values[d])
            values[d - 1] = values[d - 1] + self._sum_into_parents(d, up, k)
        return self.ops.cat(values, -1 - k)

    def _sweep(self, X: LevelTransforms, root, drive):
        """``x_i = X_i x_parent(i) + drive_i`` with ``x_root = root``, (..., N, 6)."""
        levels = self._data.levels

        def step(d, parent):
            return X.apply(d, parent) + drive[..., levels[d], :]

        return self.ops.cat(self._propagate(root[..., None, :], 1, step), -2)

    # -------------------------------------------------------------- kinematics
    def _jacobian(self, frame: str, base: SE3, q, rep: Representations):
        f = self._frame(frame)
        poses = f.path_poses(self._joints, q)
        T = f.pose(poses)
        L_X_B = T.adjoint().inverse()
        base_columns = self.mm(L_X_B.as_matrix(), self._to_body(base, rep))
        J = self.ops.cat([base_columns, f.joint_jacobian(poses, L_X_B)], -1)
        return self.mm(self._from_body(base @ T, rep), J)

    def _base_poses(self, q):
        """Pose of every node in the base frame, (..., N, 4, 4)."""
        return self._compose_joint_poses(self._joints.poses(q))

    def _compose_joint_poses(self, joint_poses: SE3):
        local, levels = joint_poses.as_matrix(), self._data.levels

        def step(d, parent):
            return self.mm(parent, local[..., levels[d], :, :])

        # the root has no joint, so its local pose is the identity
        return self.ops.cat(self._propagate(local[..., :1, :, :], 2, step), -3)

    def _joint_axes(self, poses):
        """Joint motion axes in the base frame, (..., 6, n)."""
        axes = (
            SE3.from_matrix(poses, self.math).adjoint().apply(Twist(self._S, self.math))
        )
        return self.ops.swap(axes.vector[..., self._node_of_dof, :])

    # ----------------------------------------------------------------- inertia
    def _composite_rigid_bodies(self, q):
        """CRBA: root composite inertia, composite joint forces (..., n, 6) and node poses.

        The composite forces ``F_i = Ic_i S_i`` are expressed in the base frame.
        """
        math = self.math
        joint_poses = self._joints.poses(q)
        X = LevelTransforms(joint_poses.adjoint().inverse(), self._data.levels, math)
        inertia = self.ops.expand(self._inertia, X.shape + (6, 6))
        Ic = self._accumulate(inertia, 2, X.congruence)
        poses = self._compose_joint_poses(joint_poses)
        joint_forces = SpatialInertia(Ic, math).apply(Twist(self._S, math))
        F = SE3.from_matrix(poses, math).adjoint().apply_dual(joint_forces).vector
        return Ic[..., 0, :, :], F[..., self._node_of_dof, :], poses

    def _base_rows(self, Ic, F, Q):
        """First six mass-matrix rows: body-fixed rows, base columns mapped by ``Q``."""
        return self.ops.cat([self.mm(Ic, Q), self.ops.swap(F)], -1)

    def _mass_matrix_from_crba(self, rows, Q, F, poses):
        top = self.mm(self.ops.swap(Q), rows)
        # F_i . axis_j is the coupling of joints i and j when DoF j moves joint i
        G = self.mm(F, self._joint_axes(poses))
        joint = G * self._chain + self.ops.swap(G * self._strict_chain)
        bottom = self.ops.cat([self.ops.swap(top[..., 6:]), joint], -1)
        return self.ops.cat([top, bottom], -2)

    def _cmm_from_crba(self, H, Ic, rows, rep: Representations):
        linear, angular = rows[..., :3, :], rows[..., 3:, :]
        com_coupling = Ic[..., :3, 3:] / Ic[..., :1, :1]
        J = self.ops.cat([linear, self.mm(com_coupling, linear) + angular], -2)
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return J
        return self.mm(self._pose(H).rotation.adjoint().as_matrix(), J)

    # ---------------------------------------------------------------- dynamics
    def _velocities(self, X: LevelTransforms, base_velocity, qd) -> tuple[Twist, Twist]:
        """Body velocities ``v`` (..., N, 6) and velocity-product accelerations ``v x vJ``."""
        math = self.math
        vJ = Twist(self._S * self._joints.node_values(qd)[..., None], math)
        v = Twist(self._sweep(X, base_velocity, vJ.vector), math)
        return v, v.cross(vJ)

    def _velocity_product_force(self, v: Twist) -> Wrench:
        return v.cross_force(SpatialInertia(self._inertia, self.math).apply(v))

    def _bias_base_acceleration(self, base: SE3, nu, g, B_X_C, rep: Representations):
        """Body-fixed base acceleration due to gravity and to the representation change."""
        world_to_body = (
            self._to_body(base, Representations.MIXED_REPRESENTATION)
            if rep == Representations.BODY_FIXED_REPRESENTATION
            else B_X_C
        )
        acceleration = -self.mv(world_to_body, g)
        if rep != Representations.MIXED_REPRESENTATION:
            return acceleration
        # a zero mixed acceleration means a body-fixed linear one of -R^T (w x v)
        linear = -self.mv(B_X_C[..., :3, :3], self.math.cross(nu[..., 3:], nu[..., :3]))
        return acceleration + self.ops.cat([linear, self.ops.zeros(linear.shape)], -1)

    def _external_body_forces(self, wrenches: dict, base: SE3, q, rep: Representations):
        """External wrenches as spatial forces on their tree nodes, in node coordinates, (..., N, 6).

        A wrench is the dual of its frame velocity in ``rep``, so ``C_X_L^T w`` is the force in
        frame coordinates; the transpose of the node-to-frame motion transform then moves it
        onto the node the frame is rigidly attached to.
        """
        math = self.math
        total = self.ops.zeros(tuple(q.shape[:-1]) + (len(self._data.names), 6))
        for name, wrench in wrenches.items():
            frame = self._frame(name)
            frame_force = Wrench(self.ops.asarray(wrench), math)
            if rep != Representations.BODY_FIXED_REPRESENTATION:
                T = frame.end_pose(self._joints, q)
                C_X_L = self._representation_adjoint(base @ T, rep)
                frame_force = C_X_L.apply_transpose(frame_force)
            total = total + frame.force_on_node(frame_force)
        return Wrench(total, math)

    def _articulated_bodies(
        self, X: LevelTransforms, c, bias, tau_nodes, check_singular: bool
    ):
        """ABA backward pass; returns the root articulated inertia and bias, and the pivots."""
        levels, math = self._data.levels, self.math
        inertia = self.ops.expand(self._inertia, tuple(bias.shape[:-1]) + (6, 6))
        IA = [inertia[..., level, :, :] for level in levels]
        pA = [bias[..., level, :] for level in levels]
        pivots = {}
        for d in range(len(levels) - 1, 0, -1):
            level = levels[d]
            mask = self._dof_mask[level]
            pivot = ABAPivot.from_level(
                IA[d], pA[d], self._S[level], mask, tau_nodes[..., level], math
            )
            if check_singular and self.ops.any((pivot.D == 0) & (mask > 0)):
                raise np.linalg.LinAlgError(
                    "Singular matrix: zero articulated-body inertia along a joint axis."
                )
            Ia = pivot.articulated_inertia(IA[d])
            pa = pivot.articulated_bias(pA[d], Ia, c[..., level, :], math)
            IA[d - 1] = IA[d - 1] + self._sum_into_parents(d, X.congruence(d, Ia), 2)
            pA[d - 1] = pA[d - 1] + self._sum_into_parents(
                d, X.apply_transpose(d, pa), 1
            )
            pivots[d] = pivot
        return IA[0][..., 0, :, :], pA[0][..., 0, :], pivots

    def _joint_accelerations(self, X: LevelTransforms, c, base_acc, pivots: dict):
        """ABA forward pass from the body-fixed base acceleration, (..., n)."""
        levels = self._data.levels
        qdd = [self.ops.zeros(tuple(base_acc.shape[:-1]) + (1,))]

        def step(d, parent):
            level, pivot = levels[d], pivots[d]
            a = X.apply(d, parent) + c[..., level, :]
            qdd.append(pivot.joint_acceleration(a))
            return a + self._S[level] * qdd[-1][..., None]

        self._propagate(base_acc[..., None, :], 1, step)
        return self.ops.cat(qdd, -1)[..., self._node_of_dof]

    def _base_acceleration(self, base: SE3, C_X_B, nu_b, acc_b, rep: Representations):
        """Differentiate ``nu = C_X_B nu_b``: ``C_X_B acc_b + d/dt(C_X_B) nu_b``."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return acc_b
        nu = Twist(self.mv(C_X_B, nu_b), self.math)
        X_dot = self._representation_adjoint(base, rep).derivative(nu)
        return self.mv(C_X_B, acc_b) + self.mv(X_dot, nu_b)
