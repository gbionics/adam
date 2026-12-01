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

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from adam.core.backends import _Ops, ops_from_math
from adam.core.constants import Representations
from adam.model.model import NO_DOF, FrameAttachment, Model, ModelData


@dataclass(frozen=True)
class _Frame:
    path: Any  # (d,) nodes from the root to the node the frame is rigidly attached to
    offset: Any  # (4, 4) node-to-frame transform
    S: Any  # (d, 6) motion subspaces of the path nodes
    dof_columns: Any  # (d, n) one where path node k carries DoF j
    joint_dofs: tuple[int, ...]


@dataclass(frozen=True)
class _Pivot:
    """Joint-space terms of one ABA level: ``U = IA S``, ``1 / (S^T U)`` and ``u``."""

    U: Any
    inv_D: Any
    u: Any


class RBDAlgorithms:
    """Rigid-body kinematics and dynamics algorithms for a floating-base kinematic tree."""

    def __init__(self, model: Model, math) -> None:
        """
        Args:
            model (Model): kinematic and inertial model of the robot.
            math: backend array ops (``_Ops``) or ``SpatialMath`` instance.
        """
        self.ops = ops_from_math(math)
        self.math = math if not isinstance(math, _Ops) else None
        self.spatial = _SpatialAlgebra(self.ops)
        self._eye6 = self.ops.const(np.eye(6))
        self.frame_velocity_representation = Representations.MIXED_REPRESENTATION
        self.set_root_link(model)

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the default frame velocity representation."""
        self.frame_velocity_representation = representation

    def set_root_link(self, model: Model) -> None:
        """Rebinds the algorithms to a re-rooted (or updated) :class:`Model`."""
        data = model.to_model_data(self.ops)
        _check_joint_model(model, data)

        self.model = model
        self.NDoF = model.NDoF
        self.root_link = model.tree.root
        self._data = data
        self._joints = _JointTransforms(data, self.ops)

        const, index = self.ops.const, self.ops.index
        chain = data.dof_chain[data.node_of_dof]  # (n, n): DoF j moves joint i
        self._S = const(data.S)
        self._inertia = data.inertia
        self._com = data.com
        self._total_mass = data.mass.sum()
        self._com_weight = data.mass / self.ops.asarray(self._total_mass).reshape(())
        self._dof_mask = const(data.dof_of_node != NO_DOF)
        self._node_of_dof = index(data.node_of_dof)
        self._parent_in_level = [index(p) for p in data.parent_in_level]
        self._children_to_parent = [const(m) for m in data.children_to_parent]
        self._chain = const(chain)
        self._strict_chain = const(chain & ~np.eye(data.num_dofs, dtype=bool))
        self._eye_dofs = const(np.eye(data.num_dofs))
        self._frames = {
            name: self._frame_on_path(attachment)
            for name, attachment in data.frames.items()
        }

    def _frame_on_path(self, attachment: FrameAttachment) -> _Frame:
        path = self._data.root_path(attachment.node)
        dofs = self._data.dof_of_node[path]
        return _Frame(
            path=self.ops.index(path),
            offset=attachment.offset,
            S=self.ops.const(self._data.S[path]),
            dof_columns=self.ops.const(
                dofs[:, None] == np.arange(self._data.num_dofs)
            ),
            joint_dofs=tuple(int(dof) for dof in dofs),
        )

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
        return self.ops.output(self.mm(H, self._frame_pose(f, self._path_poses(f, q))))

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
        return self.ops.output(self._jacobian(frame, H, q, self._rep(representation)))

    def relative_jacobian(
        self,
        frame: str,
        joint_positions,
        representation: Representations | None = None,
    ):
        q = self.ops.asarray(joint_positions)
        rep = self._rep(representation)
        f = self._frame(frame)
        poses = self._path_poses(f, q)
        T = self._frame_pose(f, poses)
        J = self._joint_jacobian(f, poses, self.spatial.adjoint_inverse(T))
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
        with self.ops.precision():
            H, q, nu, qd = self._prepare(
                base_transform, joint_positions, base_velocity, joint_velocities
            )
            rep = self._rep(representation)
            f = self._frame(frame)
            path_poses = self._path_poses(f, q)
            B_H_L = self._frame_pose(f, path_poses)
            L_H_B = self.spatial.homogeneous_inverse(B_H_L)
            B_v_C = self.mv(self._to_body(H, rep), nu)
            v = self.mv(self.spatial.adjoint(L_H_B), B_v_C)

            base_jacobian = self.spatial.adjoint_inverse(B_H_L)
            base_jacobian_dot = self.spatial.adjoint_derivative(L_H_B, v)
            batch_shape = tuple(H.shape[:-2])
            joint_jacobians = [None] * self._data.num_dofs
            joint_jacobian_dots = [None] * self._data.num_dofs

            for path_index, dof in enumerate(f.joint_dofs):
                if dof == NO_DOF:
                    continue
                L_H_j = self.mm(L_H_B, path_poses[path_index])
                S = f.S[path_index]
                J_j = self.mv(self.spatial.adjoint(L_H_j), S)
                v = v + J_j * qd[..., dof, None]
                J_dot_j = self.mv(self.spatial.adjoint_derivative(L_H_j, v), S)
                joint_jacobians[dof] = J_j
                joint_jacobian_dots[dof] = J_dot_j

            zero_column = self.ops.zeros(batch_shape + (6,))
            joint_jacobian = self._columns(joint_jacobians, zero_column, batch_shape)
            joint_jacobian_dot = self._columns(
                joint_jacobian_dots, zero_column, batch_shape
            )
            J = self.ops.cat([base_jacobian, joint_jacobian], -1)
            J_dot = self.ops.cat([base_jacobian_dot, joint_jacobian_dot], -1)
            if rep == Representations.BODY_FIXED_REPRESENTATION:
                return self.ops.output(J_dot)

            if rep == Representations.MIXED_REPRESENTATION:
                adjoint = self.spatial.adjoint_mixed
                adjoint_derivative = self.spatial.adjoint_mixed_derivative
                adjoint_inverse = self.spatial.adjoint_mixed_inverse
            elif rep == Representations.INERTIAL_FIXED_REPRESENTATION:
                adjoint = self.spatial.adjoint
                adjoint_derivative = self.spatial.adjoint_derivative
                adjoint_inverse = self.spatial.adjoint_inverse
            else:
                raise NotImplementedError(
                    f"Unknown frame velocity representation: {rep}"
                )

            I_H_L = self.mm(H, B_H_L)
            I_X_L = adjoint(I_H_L)
            I_X_L_dot = adjoint_derivative(I_H_L, self.mv(I_X_L, v))
            n = self._data.num_dofs
            zeros_6n = self.ops.zeros(batch_shape + (6, n))
            zeros_n6 = self.ops.zeros(batch_shape + (n, 6))
            identity = self.ops.expand(self._eye_dofs, batch_shape + (n, n))
            X = self.ops.cat(
                [
                    self.ops.cat([adjoint_inverse(H), zeros_6n], -1),
                    self.ops.cat([zeros_n6, identity], -1),
                ],
                -2,
            )
            B_H_I = self.spatial.homogeneous_inverse(H)
            B_H_I_dot = adjoint_derivative(B_H_I, -B_v_C)
            X_dot = self.ops.cat(
                [
                    self.ops.cat([B_H_I_dot, zeros_6n], -1),
                    self.ops.zeros(batch_shape + (n, 6 + n)),
                ],
                -2,
            )
            result = (
                self.mm(I_X_L_dot, self.mm(J, X))
                + self.mm(I_X_L, self.mm(J_dot, X))
                + self.mm(I_X_L, self.mm(J, X_dot))
            )
            return self.ops.output(result)

    def CoM_position(self, base_transform, joint_positions):
        H, q = self._prepare(base_transform, joint_positions)
        coms = self._transform_point(self._base_poses(q), self._com)
        return self.ops.output(
            self._transform_point(H, (coms * self._com_weight[:, None]).sum(-2))
        )

    def CoM_jacobian(
        self,
        base_transform,
        joint_positions,
        representation: Representations | None = None,
    ):
        H, q = self._prepare(base_transform, joint_positions)
        rep = self._rep(representation)
        Ic, F, _ = self._composite_rigid_bodies(q)
        linear = self._base_rows(Ic, F, self._to_body(H, rep))[..., :3, :]
        return self.ops.output(self.mm(H[..., :3, :3], linear) / self._total_mass)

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
        Q = self._to_body(H, rep)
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
        Q = self._to_body(H, rep)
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
        rows = self._base_rows(Ic, F, self._to_body(H, rep))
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
        rep = self._rep(representation)
        B_X_C = self._to_body(H, rep)
        X = self.spatial.motion_transform_inverse(*self._joints.poses(q))
        v, c = self._velocities(X, self.mv(B_X_C, nu), qd)
        a = self._sweep(X, self._bias_base_acceleration(H, nu, g, B_X_C, rep), c)
        f = self.mv(self._inertia, a) + self._velocity_product_force(v)
        XT = self.ops.swap(X)
        F = self._accumulate(f, 1, lambda level, f: self.mv(XT[..., level, :, :], f))
        tau_base = self.mv(self.ops.swap(B_X_C), F[..., 0, :])
        tau_joints = (self._S * F).sum(-1)[..., self._node_of_dof]
        return self.ops.output(self.ops.cat([tau_base, tau_joints], -1))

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
        external = self._external_generalized_force(external_wrenches or {}, H, q, rep)
        B_X_C, C_X_B = self._to_body(H, rep), self._from_body(H, rep)
        nu_b = self.mv(B_X_C, nu)

        X = self.spatial.motion_transform_inverse(*self._joints.poses(q))
        v, c = self._velocities(X, nu_b, qd)
        tau_nodes = self._joints.node_values(tau + external[..., 6:])
        bias = self._velocity_product_force(v)
        IA, pA, pivots = self._articulated_bodies(X, c, bias, tau_nodes, check_singular)

        base_wrench = self.mv(self.ops.swap(C_X_B), external[..., :6])
        free_base_acc = self.ops.solve(IA, (base_wrench - pA)[..., None])[..., 0]
        joint_acc = self._joint_accelerations(X, c, free_base_acc, pivots)
        # Joint accelerations are gravity-free: gravity only shifts the base acceleration.
        base_acc = free_base_acc + self.mv(
            self._to_body(H, Representations.MIXED_REPRESENTATION), g
        )
        base_acc = self._base_acceleration(H, C_X_B, nu_b, base_acc, rep)
        return self.ops.output(self.ops.cat([base_acc, joint_acc], -1))

    def get_total_mass(self):
        """Returns the total mass of the robot."""
        return self._total_mass

    # ---------------------------------------------------------------- boundary
    def mm(self, a, b):
        return self.ops.matmul(a, b)

    def mv(self, A, x):
        return self.spatial.mv(A, x)

    def _prepare(self, H, *vectors):
        """Backend arrays sharing one batch shape: ``H`` (..., 4, 4) and vectors (..., k)."""
        H, vectors = self.ops.asarray(H), [self.ops.asarray(x) for x in vectors]
        shapes = [tuple(x.shape[:-1]) for x in vectors]
        batch = np.broadcast_shapes(tuple(H.shape[:-2]), *shapes)
        H = self.ops.expand(H, batch + tuple(H.shape[-2:]))
        return (H, *(self.ops.expand(x, batch + tuple(x.shape[-1:])) for x in vectors))

    def _to_body(self, H, rep: Representations):
        """Map a velocity of the frame at pose ``H`` from ``rep`` to body-fixed."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return self._eye6
        if rep == Representations.MIXED_REPRESENTATION:
            return self.spatial.block_diagonal_rotation(self.ops.swap(H[..., :3, :3]))
        if rep == Representations.INERTIAL_FIXED_REPRESENTATION:
            return self.spatial.adjoint_inverse(H)
        raise NotImplementedError(f"Unknown frame velocity representation: {rep}")

    def _from_body(self, H, rep: Representations):
        """Map a body-fixed velocity of the frame at pose ``H`` to ``rep``."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return self._eye6
        if rep == Representations.MIXED_REPRESENTATION:
            return self.spatial.block_diagonal_rotation(H[..., :3, :3])
        if rep == Representations.INERTIAL_FIXED_REPRESENTATION:
            return self.spatial.adjoint(H)
        raise NotImplementedError(f"Unknown frame velocity representation: {rep}")

    def _frame(self, name: str) -> _Frame:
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
        """Leaves-to-root sum of ``x`` (..., N, *k dims): each node adds ``transfer(level, x)``."""
        levels = self._data.levels
        values = [x[(..., level) + (slice(None),) * k] for level in levels]
        for d in range(len(levels) - 1, 0, -1):
            up = transfer(levels[d], values[d])
            values[d - 1] = values[d - 1] + self._sum_into_parents(d, up, k)
        return self.ops.cat(values, -1 - k)

    def _sweep(self, X, root, drive):
        """``x_i = X_i x_parent(i) + drive_i`` with ``x_root = root``, (..., N, 6)."""
        levels = self._data.levels

        def step(d, parent):
            return self.mv(X[..., levels[d], :, :], parent) + drive[..., levels[d], :]

        return self.ops.cat(self._propagate(root[..., None, :], 1, step), -2)

    # -------------------------------------------------------------- kinematics
    def _jacobian(self, frame: str, H, q, rep: Representations):
        f = self._frame(frame)
        poses = self._path_poses(f, q)
        T = self._frame_pose(f, poses)
        L_X_B = self.spatial.adjoint_inverse(T)
        base = self.mm(L_X_B, self._to_body(H, rep))
        J = self.ops.cat([base, self._joint_jacobian(f, poses, L_X_B)], -1)
        return self.mm(self._from_body(self.mm(H, T), rep), J)

    def _base_poses(self, q):
        """Pose of every node in the base frame, (..., N, 4, 4)."""
        return self._compose_joint_poses(*self._joints.poses(q))

    def _compose_joint_poses(self, R, p):
        local, levels = self.spatial.homogeneous(R, p), self._data.levels

        def step(d, parent):
            return self.mm(parent, local[..., levels[d], :, :])

        # the root has no joint, so its local pose is the identity
        return self.ops.cat(self._propagate(local[..., :1, :, :], 2, step), -3)

    def _path_poses(self, frame: _Frame, q) -> list:
        """Base-frame poses of the nodes on the root path of ``frame``, root first."""
        local = self.spatial.homogeneous(*self._joints.poses(q, frame.path))
        poses = [local[..., 0, :, :]]
        for k in range(1, local.shape[-3]):
            poses.append(self.mm(poses[-1], local[..., k, :, :]))
        return poses

    def _frame_pose(self, frame: _Frame, path_poses: list):
        return self.mm(path_poses[-1], frame.offset)

    def _transform_point(self, T, x):
        return self.mv(T[..., :3, :3], x) + T[..., :3, 3]

    def _joint_axes(self, poses):
        """Joint motion axes in the base frame, (..., 6, n)."""
        R, p = poses[..., :3, :3], poses[..., :3, 3]
        axes = self.spatial.transform_motion(R, p, self._S)
        return self.ops.swap(axes[..., self._node_of_dof, :])

    def _joint_jacobian(self, frame: _Frame, path_poses: list, L_X_B):
        """Joint columns of the body-fixed Jacobian of ``frame``."""
        poses = self.ops.cat([pose[..., None, :, :] for pose in path_poses], -3)
        R, p = poses[..., :3, :3], poses[..., :3, 3]
        axes = self.spatial.transform_motion(R, p, frame.S)
        return self.mm(L_X_B, self.mm(self.ops.swap(axes), frame.dof_columns))

    # ----------------------------------------------------------------- inertia
    def _composite_rigid_bodies(self, q):
        """CRBA: root composite inertia, composite joint forces (..., n, 6) and node poses.

        The composite forces ``F_i = Ic_i S_i`` are expressed in the base frame.
        """
        R, p = self._joints.poses(q)
        X = self.spatial.motion_transform_inverse(R, p)
        XT = self.ops.swap(X)
        inertia = self.ops.expand(self._inertia, tuple(X.shape[:-2]) + (6, 6))
        Ic = self._accumulate(
            inertia,
            2,
            lambda level, I: self.mm(
                XT[..., level, :, :], self.mm(I, X[..., level, :, :])
            ),
        )
        poses = self._compose_joint_poses(R, p)
        F = self.spatial.transform_force(
            poses[..., :3, :3], poses[..., :3, 3], self.mv(Ic, self._S)
        )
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
        return self.mm(self.spatial.block_diagonal_rotation(H[..., :3, :3]), J)

    # ---------------------------------------------------------------- dynamics
    def _velocities(self, X, base_velocity, qd):
        """Body velocities ``v`` (..., N, 6) and velocity-product accelerations ``v x vJ``."""
        vJ = self._S * self._joints.node_values(qd)[..., None]
        v = self._sweep(X, base_velocity, vJ)
        return v, self.mv(self.spatial.motion_cross_matrix(v), vJ)

    def _velocity_product_force(self, v):
        return self.mv(self.spatial.force_cross_matrix(v), self.mv(self._inertia, v))

    def _bias_base_acceleration(self, H, nu, g, B_X_C, rep: Representations):
        """Body-fixed base acceleration due to gravity and to the representation change."""
        world_to_body = (
            self._to_body(H, Representations.MIXED_REPRESENTATION)
            if rep == Representations.BODY_FIXED_REPRESENTATION
            else B_X_C
        )
        acceleration = -self.mv(world_to_body, g)
        if rep != Representations.MIXED_REPRESENTATION:
            return acceleration
        # a zero mixed acceleration means a body-fixed linear one of -R^T (w x v)
        linear = -self.mv(
            B_X_C[..., :3, :3], self.spatial.cross(nu[..., 3:], nu[..., :3])
        )
        return acceleration + self.ops.cat([linear, self.ops.zeros(linear.shape)], -1)

    def _external_generalized_force(self, wrenches: dict, H, q, rep: Representations):
        """``sum J^T w`` over the external wrenches, (..., 6 + n)."""
        total = self.ops.zeros(tuple(q.shape[:-1]) + (6 + self._data.num_dofs,))
        for frame, wrench in wrenches.items():
            J = self._jacobian(frame, H, q, rep)
            total = total + self.mv(self.ops.swap(J), self.ops.asarray(wrench))
        return total

    def _articulated_bodies(self, X, c, bias, tau_nodes, check_singular: bool):
        """ABA backward pass; returns the root articulated inertia and bias, and the pivots."""
        levels = self._data.levels
        inertia = self.ops.expand(self._inertia, tuple(X.shape[:-2]) + (6, 6))
        IA = [inertia[..., level, :, :] for level in levels]
        pA = [bias[..., level, :] for level in levels]
        pivots = {}
        for d in range(len(levels) - 1, 0, -1):
            level = levels[d]
            S, mask = self._S[level], self._dof_mask[level]
            U = self.mv(IA[d], S)
            D = (S * U).sum(-1)
            if check_singular and self.ops.any((D == 0) & (mask > 0)):
                raise np.linalg.LinAlgError(
                    "Singular matrix: zero articulated-body inertia along a joint axis."
                )
            # nodes without a DoF get U = 0 and inv_D = 0, so they only propagate inertia
            inv_D = mask / (D + 1 - mask)
            u = tau_nodes[..., level] - (S * pA[d]).sum(-1)
            Ia = IA[d] - inv_D[..., None, None] * U[..., :, None] * U[..., None, :]
            pa = pA[d] + self.mv(Ia, c[..., level, :]) + U * (inv_D * u)[..., None]
            Xd = X[..., level, :, :]
            XTd = self.ops.swap(Xd)
            IA[d - 1] = IA[d - 1] + self._sum_into_parents(
                d, self.mm(XTd, self.mm(Ia, Xd)), 2
            )
            pA[d - 1] = pA[d - 1] + self._sum_into_parents(d, self.mv(XTd, pa), 1)
            pivots[d] = _Pivot(U, inv_D, u)
        return IA[0][..., 0, :, :], pA[0][..., 0, :], pivots

    def _joint_accelerations(self, X, c, base_acc, pivots: dict):
        """ABA forward pass from the body-fixed base acceleration, (..., n)."""
        levels = self._data.levels
        qdd = [self.ops.zeros(tuple(base_acc.shape[:-1]) + (1,))]

        def step(d, parent):
            level, pivot = levels[d], pivots[d]
            a = self.mv(X[..., level, :, :], parent) + c[..., level, :]
            qdd.append(pivot.inv_D * (pivot.u - (pivot.U * a).sum(-1)))
            return a + self._S[level] * qdd[-1][..., None]

        self._propagate(base_acc[..., None, :], 1, step)
        return self.ops.cat(qdd, -1)[..., self._node_of_dof]

    def _base_acceleration(self, H, C_X_B, nu_b, acc_b, rep: Representations):
        """Differentiate ``nu = C_X_B nu_b``: ``C_X_B acc_b + d/dt(C_X_B) nu_b``."""
        if rep == Representations.BODY_FIXED_REPRESENTATION:
            return acc_b
        nu = self.mv(C_X_B, nu_b)
        X_dot = (
            self.spatial.adjoint_mixed_derivative(H, nu)
            if rep == Representations.MIXED_REPRESENTATION
            else self.spatial.adjoint_derivative(H, nu)
        )
        return self.mv(C_X_B, acc_b) + self.mv(X_dot, nu_b)


def _skew_matrix(w: np.ndarray) -> np.ndarray:
    """NumPy ``skew(w)`` for vectors ``w`` of shape (..., 3)."""
    x, y, z = np.moveaxis(w, -1, 0)
    zero = np.zeros_like(x)
    rows = [zero, -z, y, z, zero, -x, -y, x, zero]
    return np.stack(rows, -1).reshape(w.shape[:-1] + (3, 3))


def _cross_product_bases() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linear maps from vectors to their skew and spatial cross-product matrices."""
    skew = _skew_matrix(np.eye(3))
    motion = np.zeros((6, 6, 6))
    for k in range(3):
        motion[k, :3, 3:] = skew[k]
        motion[3 + k, :3, :3] = motion[3 + k, 3:, 3:] = skew[k]
    force = -np.swapaxes(motion, -1, -2)
    return skew.reshape(3, 9), motion.reshape(6, 36), force.reshape(6, 36)


class _SpatialAlgebra:
    """Spatial-vector operations implemented over a backend's raw array ops.

    Spatial vectors are ordered ``[linear; angular]`` and all operations broadcast over
    leading batch dimensions.
    """

    def __init__(self, ops):
        self.ops = ops
        skew, motion, force = (ops.const(b) for b in _cross_product_bases())
        self._skew_basis, self._motion_basis, self._force_basis = skew, motion, force
        self._bottom_row = ops.const(np.array([[0.0, 0.0, 0.0, 1.0]]))

    def mv(self, A, x):
        return self.ops.matmul(A, x[..., None])[..., 0]

    def skew(self, w):
        return self.ops.matmul(w, self._skew_basis).reshape(w.shape[:-1] + (3, 3))

    def cross(self, a, b):
        return self.mv(self.skew(a), b)

    def motion_cross_matrix(self, v):
        return self.ops.matmul(v, self._motion_basis).reshape(v.shape[:-1] + (6, 6))

    def force_cross_matrix(self, v):
        return self.ops.matmul(v, self._force_basis).reshape(v.shape[:-1] + (6, 6))

    def upper_block_triangular(self, A, B):
        """Return ``[[A, B], [0, A]]``."""
        cat = self.ops.cat
        return cat([cat([A, B], -1), cat([self.ops.zeros(A.shape), A], -1)], -2)

    def block_diagonal_rotation(self, R):
        """Return ``diag(R, R)``."""
        return self.upper_block_triangular(R, self.ops.zeros(R.shape))

    def homogeneous(self, R, p):
        """Return the 4x4 transform of pose ``(R, p)``."""
        bottom = self.ops.expand(self._bottom_row, R.shape[:-2] + (1, 4))
        return self.ops.cat([self.ops.cat([R, p[..., None]], -1), bottom], -2)

    def motion_transform(self, R, p):
        """Return ``[[R, skew(p) R], [0, R]]`` for pose ``(R, p)``."""
        return self.upper_block_triangular(R, self.ops.matmul(self.skew(p), R))

    def motion_transform_inverse(self, R, p):
        R_transpose = self.ops.swap(R)
        return self.motion_transform(R_transpose, -self.mv(R_transpose, p))

    def adjoint(self, H):
        return self.motion_transform(H[..., :3, :3], H[..., :3, 3])

    def adjoint_inverse(self, H):
        return self.motion_transform_inverse(H[..., :3, :3], H[..., :3, 3])

    def adjoint_derivative(self, H, v):
        R, p = H[..., :3, :3], H[..., :3, 3]
        omega = v[..., 3:]
        R_dot = self.ops.matmul(self.skew(omega), R)
        p_dot = v[..., :3] - self.cross(p, omega)
        upper_right = self.ops.matmul(self.skew(p_dot), R) + self.ops.matmul(
            self.skew(p), R_dot
        )
        return self.upper_block_triangular(R_dot, upper_right)

    def adjoint_mixed(self, H):
        return self.block_diagonal_rotation(H[..., :3, :3])

    def adjoint_mixed_inverse(self, H):
        return self.block_diagonal_rotation(self.ops.swap(H[..., :3, :3]))

    def adjoint_mixed_derivative(self, H, v):
        R = H[..., :3, :3]
        R_dot = self.ops.matmul(self.skew(v[..., 3:]), R)
        return self.block_diagonal_rotation(R_dot)

    def homogeneous_inverse(self, H):
        R_T = self.ops.swap(H[..., :3, :3])
        p = -self.mv(R_T, H[..., :3, 3])
        return self.homogeneous(R_T, p)

    def transform_motion(self, R, p, m):
        """Apply ``motion_transform(R, p)`` to the motion vector ``m`` without building it."""
        angular = self.mv(R, m[..., 3:])
        linear = self.mv(R, m[..., :3]) + self.cross(p, angular)
        return self.ops.cat([linear, angular], -1)

    def transform_force(self, R, p, f):
        """Apply the force transform of pose ``(R, p)`` to the force vector ``f``."""
        linear = self.mv(R, f[..., :3])
        angular = self.mv(R, f[..., 3:]) + self.cross(p, linear)
        return self.ops.cat([linear, angular], -1)


class _JointTransforms:
    """Parent-to-child joint poses ``H0 exp(q S^)`` of every tree node.

    With ``S = (v, w)``, ``K = skew(w)`` and a unit ``w`` (or ``w = 0`` for prismatic
    joints), the screw exponential is ``R = I + sin(q) K + (1 - cos(q)) K^2`` and
    ``p = (I - R) (w x v) + q c``, where ``c`` is the translation along the screw axis.
    """

    def __init__(self, data: ModelData, ops):
        self.ops = ops
        v, w = data.S[:, :3], data.S[:, 3:]
        K = _skew_matrix(w)
        prismatic = ~w.any(-1, keepdims=True)
        axial = np.where(prismatic, v, (w * v).sum(-1, keepdims=True) * w)
        dof = np.where(data.dof_of_node == NO_DOF, data.num_dofs, data.dof_of_node)

        const = ops.const
        self._R0 = data.origin[:, :3, :3]
        self._p0 = data.origin[:, :3, 3]
        self._K, self._K2 = const(K), const(K @ K)
        self._w_cross_v, self._axial = const(np.cross(w, v)), const(axial)
        self._eye3 = const(np.eye(3))
        self._node_dof = ops.index(dof)  # the extra index num_dofs reads a zero

    def node_values(self, values):
        """Gather DoF values (..., n) into node order (..., N); non-actuated nodes get zero."""
        padding = self.ops.zeros(values.shape[:-1] + (1,))
        return self.ops.cat([values, padding], -1)[..., self._node_dof]

    def poses(self, q, nodes=slice(None)):
        """Joint poses ``(R, p)`` of ``nodes`` (default all), (..., k, 3, 3) and (..., k, 3)."""
        theta = self.node_values(q)[..., nodes]
        sine = self.ops.sin(theta)[..., None, None]
        cosine = self.ops.cos(theta)[..., None, None]
        R = self._eye3 + sine * self._K[nodes] + (1 - cosine) * self._K2[nodes]
        w_cross_v, R0 = self._w_cross_v[nodes], self._R0[nodes]
        rotated = self.ops.matmul(R, w_cross_v[..., None])[..., 0]
        p = w_cross_v - rotated + theta[..., None] * self._axial[nodes]
        p = self.ops.matmul(R0, p[..., None])[..., 0] + self._p0[nodes]
        return self.ops.matmul(R0, R), p


def _check_joint_model(
    model: Model, data: ModelData, *, axis_tol: float = 1e-6
) -> None:
    """Validate that every actuated joint is in the tree and has a unit axis."""
    missing = np.flatnonzero(data.node_of_dof == NO_DOF)
    if missing.size:
        raise ValueError(
            "Some joints of `joints_name_list` are not part of the kinematic tree: "
            f"DoF indices {missing.tolist()}"
        )
    graph = model.tree.graph
    for i, name in enumerate(data.names):
        if data.dof_of_node[i] == NO_DOF:
            continue
        v, w = data.S[i, :3], data.S[i, 3:]
        norm = np.linalg.norm(w if w.any() else v)
        if abs(norm - 1.0) > axis_tol:
            joint = graph[name].parent_arc
            raise ValueError(
                f"Joint '{joint.name}' axis must be a unit vector (norm is {norm:.6g})."
            )
