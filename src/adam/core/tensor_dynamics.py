"""Tensorized rigid-body dynamics for NumPy, PyTorch and JAX.

Everything that does not depend on the configuration (tree topology, joint screws,
spatial inertias) is precomputed once in :class:`~adam.core.tables.Tables`. The
algorithms then run one batched operation per tree *level* instead of one per body, so
the number of sequential steps is the tree depth and the arrays carry arbitrary leading
batch dimensions. There is no host synchronization and no data-dependent Python control
flow, so the functions can be traced by ``jax.jit``/``torch.compile`` and captured in
CUDA graphs.

Spatial vectors are ordered ``[linear; angular]``. The joint-space part of every
quantity is expressed with the base frame ``B`` and converted to the requested
:class:`~adam.core.constants.Representations` only at the boundary.
"""

from __future__ import annotations

import numpy as np

from adam.core.constants import Representations
from adam.core.tables import (
    Tables,
    build_tables,
    resolve_frames,
)
from adam.core.tensor_kinematics import JointTransforms
from adam.core.tensor_spatial_math import TensorSpatialMath
from adam.model import Model

BODY = Representations.BODY_FIXED_REPRESENTATION
MIXED = Representations.MIXED_REPRESENTATION
INERTIAL = Representations.INERTIAL_FIXED_REPRESENTATION


class TensorDynamics:
    """Level-batched kinematics and dynamics of a floating-base kinematic tree."""

    def __init__(self, model: Model, ops, tables: Tables | None = None):
        self.model = model
        self.ops = ops
        self.tables = tables = tables if tables is not None else build_tables(model)
        self.n = tables.n
        self.num_nodes = tables.num_nodes
        self.levels = tables.levels
        self.total_mass = tables.total_mass
        self.spatial = TensorSpatialMath(ops)
        self.joints = JointTransforms(tables, ops)

        c, idx = ops.const, ops.index
        self._S = c(tables.S)
        self._S_lin, self._S_ang = c(tables.S[:, :3]), c(tables.S[:, 3:])
        self._inertia = c(tables.inertia)
        self._com = c(tables.com)
        self._com_weight = c(tables.mass / tables.total_mass)
        self._dof_mask = c((tables.dof_of_node >= 0).astype(np.float64))
        self._node_of_dof = idx(tables.node_of_dof)
        self._parent_local = [idx(a) for a in tables.parent_local]
        self._agg = [c(a) for a in tables.aggregator]
        # (n, n): entry (i, j) is set when DoF j lies on the path from the root to joint i
        self._chain = c(tables.dof_chain[tables.node_of_dof])
        strict_chain = tables.dof_chain[tables.node_of_dof] & ~np.eye(
            tables.n, dtype=bool
        )
        self._chain_strict = c(strict_chain)
        self._bottom_row = c(np.array([0.0, 0.0, 0.0, 1.0]))
        self._identity4 = c(np.eye(4))
        self._frames = {
            name: (
                info,
                None if info.H_static is None else c(info.H_static),
                c(info.chain_mask),
            )
            for name, info in resolve_frames(model, tables).items()
        }

    # ----------------------------------------------------------------- helpers
    def mm(self, a, b):
        return self.ops.matmul(a, b)

    def mv(self, A, x):
        return self.ops.matmul(A, x[..., None])[..., 0]

    def base_to_body(self, H, rep: Representations):
        """Map from the base velocity in ``rep`` to the body-fixed one; ``None`` is the identity."""
        if rep == BODY:
            return None
        if rep == MIXED:
            return self.spatial.block_diagonal_rotation(self.ops.swap(H[..., :3, :3]))
        if rep == INERTIAL:
            return self.spatial.adjoint_inverse(H)
        raise NotImplementedError(f"Unknown frame velocity representation: {rep}")

    def _batch(self, *pairs):
        """Common leading batch shape of ``(array, trailing_dims)`` pairs."""
        shapes = [tuple(x.shape[: x.ndim - k]) for x, k in pairs]
        return tuple(np.broadcast_shapes(*shapes))

    def _expand(self, x, batch, trailing):
        return self.ops.expand(x, batch + tuple(x.shape[x.ndim - trailing :]))

    def _sweep_forward(self, root, X, drive):
        """``x_i = X_i x_parent(i) + drive_i`` for every level; ``root`` is (..., 1, 6)."""
        out = [root]
        for d in range(1, len(self.levels)):
            a, b = self.levels[d]
            parent = out[-1][..., self._parent_local[d - 1], :]
            out.append(self.mv(X[..., a:b, :, :], parent) + drive[..., a:b, :])
        return self.ops.cat(out, -2)

    # -------------------------------------------------------------- kinematics
    def _base_poses(self, q, local=None):
        """Pose of every node in the base frame, (..., N, 4, 4)."""
        R, p = self.joints.local(q) if local is None else local
        batch = tuple(q.shape[:-1])
        N = self.num_nodes
        bottom = self.ops.expand(self._bottom_row, batch + (N, 1, 4))
        H_loc = self.ops.cat([self.ops.cat([R, p[..., None]], -1), bottom], -2)
        root = self._identity4
        out = [self.ops.expand(root, batch + (1, 4, 4))]
        for d in range(1, len(self.levels)):
            a, b = self.levels[d]
            parent = out[-1][..., self._parent_local[d - 1], :, :]
            out.append(self.mm(parent, H_loc[..., a:b, :, :]))
        return self.ops.cat(out, -3)

    def _frame(self, name: str):
        if name not in self._frames:
            if name in self.model.links or name in self.model.frames:
                raise ValueError(f"Unable to attach {name} to the kinematic tree.")
            raise ValueError(f"{name} is not in the robot model.")
        return self._frames[name]

    def _frame_pose(self, name: str, poses):
        info, H_static, mask = self._frame(name)
        T = poses[..., info.node, :, :]
        return T if H_static is None else self.mm(T, H_static), mask

    def forward_kinematics(self, frame: str, H, q):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        T, _ = self._frame_pose(frame, self._base_poses(q))
        return self.mm(H, T)

    def link_poses(self, H, q) -> dict[str, object]:
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        world = self.mm(H[..., None, :, :], self._base_poses(q))
        return {name: world[..., i, :, :] for i, name in enumerate(self.tables.names)}

    def _joint_columns(self, poses):
        """Joint motion axes expressed in the base frame, (..., 6, n)."""
        R, p = poses[..., :3, :3], poses[..., :3, 3]
        w = self.mv(R, self._S_ang)
        v = self.mv(R, self._S_lin) + self.spatial.cross(p, w)
        cols = self.ops.cat([v, w], -1)[..., self._node_of_dof, :]
        return self.ops.swap(cols)

    def _jacobian_parts(self, frame: str, poses):
        """``(B_H_L, L_X_B, J_joints)`` with the joint Jacobian in the frame ``L``."""
        T, mask = self._frame_pose(frame, poses)
        L_X_B = self.spatial.adjoint_inverse(T)
        return T, L_X_B, self.mm(L_X_B, self._joint_columns(poses) * mask)

    def jacobian(self, frame: str, H, q, rep: Representations):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        T, L_X_B, J = self._jacobian_parts(frame, self._base_poses(q))
        Q = self.base_to_body(H, rep)
        base = L_X_B if Q is None else self.mm(L_X_B, Q)
        J_tot = self.ops.cat([base, J], -1)
        if rep == BODY:
            return J_tot
        w_H_L = self.mm(H, T)
        left = (
            self.spatial.block_diagonal_rotation(w_H_L[..., :3, :3])
            if rep == MIXED
            else self.spatial.adjoint(w_H_L)
        )
        return self.mm(left, J_tot)

    def relative_jacobian(self, frame: str, q, rep: Representations):
        q = self.ops.asarray(q)
        T, _, J = self._jacobian_parts(frame, self._base_poses(q))
        if rep == BODY:
            return J
        left = (
            self.spatial.block_diagonal_rotation(T[..., :3, :3])
            if rep == MIXED
            else self.spatial.adjoint(T)
        )
        return self.mm(left, J)

    def CoM_position(self, H, q):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        poses = self._base_poses(q)
        com = self.mv(poses[..., :3, :3], self._com) + poses[..., :3, 3]
        com_base = (com * self._com_weight[:, None]).sum(-2)
        return self.mv(H[..., :3, :3], com_base) + H[..., :3, 3]

    # ------------------------------------------------------------- mass matrix
    def _crba(self, q, joint_block: bool):
        """Body-fixed CRBA blocks: root composite inertia, root-frame coupling, joint block."""
        ops = self.ops
        local = self.joints.local(q)
        X = self.spatial.motion_transform_inverse(*local)
        XT = ops.swap(X)
        batch = tuple(q.shape[:-1])

        Ic = [
            ops.expand(self._inertia[a:b], batch + (b - a, 6, 6)) for a, b in self.levels
        ]
        for d in range(len(self.levels) - 1, 0, -1):
            a, b = self.levels[d]
            contrib = self.mm(XT[..., a:b, :, :], self.mm(Ic[d], X[..., a:b, :, :]))
            L = b - a
            summed = self.mm(self._agg[d - 1], contrib.reshape(batch + (L, 36)))
            Ic[d - 1] = Ic[d - 1] + summed.reshape(batch + (summed.shape[-2], 6, 6))
        Ic_all = ops.cat(Ic, -3)

        # Composite force of every joint, expressed in the base frame
        poses = self._base_poses(q, local)
        R, p = poses[..., :3, :3], poses[..., :3, 3]
        P = self.mv(Ic_all, self._S)
        force = self.mv(R, P[..., :3])
        F = ops.cat(
            [force, self.mv(R, P[..., 3:]) + self.spatial.cross(p, force)], -1
        )
        F = F[..., self._node_of_dof, :]  # (..., n, 6)

        joint = None
        if joint_block:
            # F_i . axis_j is the joint-joint coupling when j is on the path to i
            G = self.mm(F, self._joint_columns(poses))
            joint = G * self._chain + ops.swap(G * self._chain_strict)
        return Ic[0][..., 0, :, :], ops.swap(F), joint

    def mass_matrix(self, H, q, rep: Representations):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        Ic, coupling, joint = self._crba(q, joint_block=True)
        Q = self.base_to_body(H, rep)
        if Q is not None:
            QT = self.ops.swap(Q)
            Ic, coupling = self.mm(QT, self.mm(Ic, Q)), self.mm(QT, coupling)
        top = self.ops.cat([Ic, coupling], -1)
        bottom = self.ops.cat([self.ops.swap(coupling), joint], -1)
        return self.ops.cat([top, bottom], -2)

    def centroidal_momentum_matrix(self, H, q, rep: Representations):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        Ic, coupling, _ = self._crba(q, joint_block=False)
        mass = Ic[..., 0, 0][..., None, None]
        A_T = Ic[..., :3, 3:6] / mass
        M_rows = self.ops.cat([Ic, coupling], -1)
        top, bottom = M_rows[..., :3, :], M_rows[..., 3:, :]
        J = self.ops.cat([top, self.mm(A_T, top) + bottom], -2)  # O_X_G^T M[:6, :]
        if rep == BODY:
            return J
        Q = self.base_to_body(H, rep)
        base = J[..., :6] if Q is None else self.mm(J[..., :6], Q)
        return self.mm(
            self.spatial.block_diagonal_rotation(H[..., :3, :3]),
            self.ops.cat([base, J[..., 6:]], -1),
        )

    def CoM_jacobian(self, H, q, rep: Representations):
        H, q = self.ops.asarray(H), self.ops.asarray(q)
        batch = self._batch((H, 2), (q, 1))
        H, q = self._expand(H, batch, 2), self._expand(q, batch, 1)
        Ic, coupling, _ = self._crba(q, joint_block=False)
        Q = self.base_to_body(H, rep)
        base = Ic[..., :3, :] if Q is None else self.mm(Ic[..., :3, :], Q)
        rows = self.ops.cat([base, coupling[..., :3, :]], -1)
        return self.mm(H[..., :3, :3], rows) / self.total_mass

    # -------------------------------------------------------------------- RNEA
    def rnea(self, H, q, nu, qd, g, rep: Representations):
        """Inverse dynamics with zero joint and base accelerations (bias force)."""
        ops = self.ops
        H, q, nu, qd, g = (ops.asarray(x) for x in (H, q, nu, qd, g))
        batch = self._batch((H, 2), (q, 1), (nu, 1), (qd, 1), (g, 1))
        H, q, nu, qd, g = (
            self._expand(x, batch, k)
            for x, k in ((H, 2), (q, 1), (nu, 1), (qd, 1), (g, 1))
        )
        R_B = H[..., :3, :3]
        gravity_X = (
            self.spatial.adjoint_inverse(H)
            if rep == INERTIAL
            else self.spatial.block_diagonal_rotation(ops.swap(R_B))
        )
        B_X_C = self.base_to_body(H, rep)
        v0 = nu if B_X_C is None else self.mv(B_X_C, nu)
        a0 = -self.mv(gravity_X, g)
        if rep == MIXED:
            correction = -self.mv(
                B_X_C[..., :3, :3],
                self.spatial.cross(nu[..., 3:], nu[..., :3]),
            )
            a0 = a0 + ops.cat([correction, ops.zeros(batch + (3,))], -1)

        R, p = self.joints.local(q)
        X = self.spatial.motion_transform_inverse(R, p)
        vJ = self._S * self.joints.node_values(qd)[..., None]
        v = self._sweep_forward(v0[..., None, :], X, vJ)
        c = self.mv(self.spatial.motion_cross_matrix(v), vJ)
        a = self._sweep_forward(a0[..., None, :], X, c)
        f = self.mv(self._inertia, a) + self.mv(
            self.spatial.force_cross_matrix(v), self.mv(self._inertia, v)
        )

        XT = ops.swap(X)
        F = [f[..., a_:b_, :] for a_, b_ in self.levels]
        for d in range(len(self.levels) - 1, 0, -1):
            a_, b_ = self.levels[d]
            contrib = self.mv(XT[..., a_:b_, :, :], F[d])
            F[d - 1] = F[d - 1] + self.mm(self._agg[d - 1], contrib)
        F_all = ops.cat(F, -2)

        tau_joints = (self._S * F_all).sum(-1)[..., self._node_of_dof]
        F_base = F_all[..., 0, :]
        tau_base = F_base if B_X_C is None else self.mv(ops.swap(B_X_C), F_base)
        return ops.cat([tau_base, tau_joints], -1)

    # --------------------------------------------------------------------- ABA
    def aba(
        self,
        H,
        q,
        nu,
        qd,
        tau,
        g,
        rep: Representations,
        external_wrenches: dict | None = None,
        check_singular: bool | None = None,
    ):
        """Featherstone articulated-body algorithm; returns ``[base_acc, joint_acc]``.

        A zero pivot ``S^T IA S`` (massless link with no rotor inertia) gives inf/NaN, which
        keeps the call free of host syncs. ``check_singular=True`` raises instead (this needs
        concrete values, so it cannot be traced); the default only checks on NumPy.
        """
        if check_singular is None:
            check_singular = self.ops.eager
        ops = self.ops
        H, q, nu, qd, tau, g = (ops.asarray(x) for x in (H, q, nu, qd, tau, g))
        batch = self._batch((H, 2), (q, 1), (nu, 1), (qd, 1), (tau, 1), (g, 1))
        H, q, nu, qd, tau, g = (
            self._expand(x, batch, k)
            for x, k in ((H, 2), (q, 1), (nu, 1), (qd, 1), (tau, 1), (g, 1))
        )

        base_ext = ops.zeros(batch + (6,))
        if external_wrenches:
            ext = ops.zeros(batch + (6 + self.n,))
            for frame, wrench in external_wrenches.items():
                J = self.jacobian(frame, H, q, rep)
                ext = ext + self.mv(ops.swap(J), ops.asarray(wrench))
            base_ext, tau = ext[..., :6], tau + ext[..., 6:]

        R_B = H[..., :3, :3]
        B_X_I = self.base_to_body(H, rep)
        nu_b = nu if B_X_I is None else self.mv(B_X_I, nu)
        if rep == MIXED:
            I_X_B = self.spatial.block_diagonal_rotation(R_B)
        elif rep == INERTIAL:
            I_X_B = self.spatial.adjoint(H)
        else:
            I_X_B = None
        base_ext_b = base_ext if I_X_B is None else self.mv(ops.swap(I_X_B), base_ext)
        a0 = self.mv(self.spatial.block_diagonal_rotation(ops.swap(R_B)), g)

        R, p = self.joints.local(q)
        X = self.spatial.motion_transform_inverse(R, p)
        XT = ops.swap(X)
        vJ = self._S * self.joints.node_values(qd)[..., None]
        v = self._sweep_forward(nu_b[..., None, :], X, vJ)
        c = self.mv(self.spatial.motion_cross_matrix(v), vJ)
        tau_node = self.joints.node_values(tau)

        pA0 = self.mv(
            self.spatial.force_cross_matrix(v), self.mv(self._inertia, v)
        )
        IA = [ops.expand(self._inertia[a_:b_], batch + (b_ - a_, 6, 6)) for a_, b_ in self.levels]
        pA = [pA0[..., a_:b_, :] for a_, b_ in self.levels]
        U, inv_d, u = {}, {}, {}
        for d in range(len(self.levels) - 1, 0, -1):
            a_, b_ = self.levels[d]
            S_d, mask = self._S[a_:b_], self._dof_mask[a_:b_]
            U_d = self.mv(IA[d], S_d)
            pivot = (S_d * U_d).sum(-1)
            if check_singular and ops.any((pivot == 0) & (mask > 0)):
                raise np.linalg.LinAlgError(
                    "Singular matrix: zero articulated-body inertia along a joint axis."
                )
            # nodes without a DoF get U = 0 and inv_d = 0, so they only propagate inertia
            inv_d_d = mask / (pivot + 1 - mask)
            u_d = tau_node[..., a_:b_] - (S_d * pA[d]).sum(-1)
            Ia = IA[d] - (inv_d_d[..., None, None] * U_d[..., :, None]) * U_d[..., None, :]
            pa = pA[d] + self.mv(Ia, c[..., a_:b_, :]) + U_d * (inv_d_d * u_d)[..., None]
            Xd, XTd = X[..., a_:b_, :, :], XT[..., a_:b_, :, :]
            L = b_ - a_
            inertia_up = self.mm(XTd, self.mm(Ia, Xd)).reshape(batch + (L, 36))
            summed = self.mm(self._agg[d - 1], inertia_up)
            IA[d - 1] = IA[d - 1] + summed.reshape(batch + (summed.shape[-2], 6, 6))
            pA[d - 1] = pA[d - 1] + self.mm(self._agg[d - 1], self.mv(XTd, pa))
            U[d], inv_d[d], u[d] = U_d, inv_d_d, u_d

        # The articulated gravity term cancels: joint accelerations are gravity-free
        # and the base acceleration is shifted by a0 afterwards.
        b_root = ops.solve(IA[0][..., 0, :, :], (base_ext_b - pA[0][..., 0, :])[..., None])[..., 0]
        rel = [b_root[..., None, :]]
        qdd = [ops.zeros(batch + (1,))]
        for d in range(1, len(self.levels)):
            a_, b_ = self.levels[d]
            parent = rel[-1][..., self._parent_local[d - 1], :]
            a_pre = self.mv(X[..., a_:b_, :, :], parent) + c[..., a_:b_, :]
            qdd_d = inv_d[d] * (u[d] - (U[d] * a_pre).sum(-1))
            rel.append(a_pre + self._S[a_:b_] * qdd_d[..., None])
            qdd.append(qdd_d)
        joint_acc = ops.cat(qdd, -1)[..., self._node_of_dof]
        a_base = b_root + a0

        if rep == MIXED:
            X_m = self.spatial.block_diagonal_rotation(R_B)
            omega = self.mv(X_m, nu_b)[..., 3:]
            R_dot = self.mm(self.spatial.skew(omega), R_B)
            base_acc = self.mv(
                X_m, a_base
            ) + self.mv(self.spatial.block_diagonal_rotation(R_dot), nu_b)
        elif rep == INERTIAL:
            X_i = self.spatial.adjoint(H)
            nu_i = self.mv(X_i, nu_b)
            p_B = H[..., :3, 3]
            R_dot = self.mm(self.spatial.skew(nu_i[..., 3:]), R_B)
            p_dot = nu_i[..., :3] - self.spatial.cross(p_B, nu_i[..., 3:])
            S_dot = self.mm(self.spatial.skew(p_dot), R_B) + self.mm(
                self.spatial.skew(p_B), R_dot
            )
            X_dot = ops.cat(
                [ops.cat([R_dot, S_dot], -1), ops.cat([ops.zeros(R_dot.shape), R_dot], -1)],
                -2,
            )
            base_acc = self.mv(X_i, a_base) + self.mv(X_dot, nu_b)
        else:
            base_acc = a_base
        return ops.cat([base_acc, joint_acc], -1)
