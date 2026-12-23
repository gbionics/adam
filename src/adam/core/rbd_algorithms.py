# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Generic

from adam.core.array_ops import ArrayT
from adam.core.constants import Representations
from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Model


@dataclass(frozen=True, slots=True)
class ChainTraversal:
    """Homogeneous transforms accumulated along a root->frame chain."""

    joints: tuple[Joint, ...]
    root_to_joint: tuple[Any, ...]
    root_to_target: Any


class RBDAlgorithms(Generic[ArrayT]):
    """Rigid-body kinematics and dynamics algorithms for floating-base systems.

    Operates directly on native backend arrays (NumPy, JAX, PyTorch, CasADi) via an
    injected :class:`~adam.core.spatial_math.SpatialMath` instance. Spatial vectors use
    the ``[linear; angular]`` convention and accept optional leading batch dimensions on
    backends that support batching.
    """

    def __init__(self, model: Model, math: SpatialMath[ArrayT]) -> None:
        """Initialize the algorithms for a robot model and backend math engine.

        Args:
            model (Model): Kinematic and dynamic model of the robot.
            math (SpatialMath[ArrayT]): Backend spatial-algebra operations provider.
        """
        self.model = model
        self.NDoF = model.NDoF
        self.root_link = model.tree.root
        self.math = math
        # Store the plain int value so TorchDynamo emits an EQUALS_MATCH guard when it changes.
        self._rep_value: int = Representations.MIXED_REPRESENTATION.value
        self._root_spatial_transform = math.spatial_transform(math.eye3, math.zeros3)
        self._root_motion_subspace = math.eye6

    @property
    def frame_velocity_representation(self) -> Representations:
        """Active velocity representation (body-fixed, mixed, or inertial-fixed)."""
        return Representations(self._rep_value)

    @frame_velocity_representation.setter
    def frame_velocity_representation(self, representation: Representations) -> None:
        self._rep_value = Representations(representation).value

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Set the default frame velocity representation for subsequent calls.

        Args:
            representation (Representations): Velocity representation to use.

        Raises:
            ValueError: If ``representation`` is not a valid :class:`Representations` value.
        """
        self.frame_velocity_representation = representation

    def set_root_link(self, model: Model) -> None:
        """Rebind the algorithms to a re-rooted robot model.

        Args:
            model (Model): Rebuilt model rooted at the desired floating-base link.
        """
        self.model = model
        self.NDoF = model.NDoF
        self.root_link = model.tree.root

    # --- Batch & representation helpers ---

    def _batch_shape(
        self,
        *,
        base_transform: Any = None,
        joint_positions: Any = None,
    ) -> tuple[int, ...]:
        if not self.math.ops.supports_batching:
            return ()
        if joint_positions is not None and joint_positions.ndim >= 2:
            return tuple(joint_positions.shape[:-1])
        if base_transform is not None and base_transform.ndim > 2:
            return tuple(base_transform.shape[:-2])
        return ()

    def _batch(self, arr: Any, batch_shape: tuple[int, ...]) -> Any:
        if batch_shape and arr.ndim == 2:
            return self.math.ops.broadcast_to(arr, batch_shape + tuple(arr.shape))
        return arr

    def _identity_base(
        self, *, base_transform: Any = None, joint_positions: Any = None
    ) -> Any:
        """Return an identity 4x4 base transform carrying the active batch shape."""
        batch_shape = self._batch_shape(
            base_transform=base_transform, joint_positions=joint_positions
        )
        return self._batch(self.math.eye4, batch_shape)

    def _base_velocity_transform(self, rep_value: int, base_transform: Any) -> Any:
        """Return ``B_X_C`` mapping base velocity in ``rep_value`` to body frame."""
        match rep_value:
            case Representations.BODY_FIXED_REPRESENTATION.value:
                return self.math.eye6
            case Representations.MIXED_REPRESENTATION.value:
                return self.math.adjoint_mixed_inverse(base_transform)
            case Representations.INERTIAL_FIXED_REPRESENTATION.value:
                return self.math.adjoint_inverse(base_transform)
            case _:
                raise ValueError(
                    f"Unsupported frame velocity representation: {rep_value!r}"
                )

    def _representation_adjoint_ops(
        self, rep_value: int
    ) -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
        """Return ``(adjoint, adjoint_derivative, adjoint_inverse)`` for mixed/inertial frames."""
        match rep_value:
            case Representations.MIXED_REPRESENTATION.value:
                return (
                    self.math.adjoint_mixed,
                    self.math.adjoint_mixed_derivative,
                    self.math.adjoint_mixed_inverse,
                )
            case Representations.INERTIAL_FIXED_REPRESENTATION.value:
                return (
                    self.math.adjoint,
                    self.math.adjoint_derivative,
                    self.math.adjoint_inverse,
                )
            case _:
                raise ValueError(
                    f"Unsupported frame velocity representation: {rep_value!r}"
                )

    # --- CRBA & Centroidal Momentum Matrix ---

    def _resolve_rep_value(self, representation: Representations | None) -> int:
        return (
            self._rep_value
            if representation is None
            else Representations(representation).value
        )

    def crba(
        self,
        base_transform: Any,
        joint_positions: Any,
        *,
        representation: Representations | None = None,
    ) -> tuple[ArrayT, ArrayT]:
        """Compute the mass matrix and Centroidal Momentum Matrix via CRBA.

        Implements Featherstone's Composite Rigid Body Algorithm together with Orin's
        Centroidal Momentum Matrix, sharing the composite-inertia pass and reusing the
        base rows of ``M`` to form ``Jcm``.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            representation (Representations | None, optional): Velocity representation
                override for this call. Defaults to :attr:`frame_velocity_representation`.

        Returns:
            tuple[ArrayT, ArrayT]: ``(M, Jcm)`` where ``M`` is the floating-base mass
            matrix of shape ``(..., 6 + NDoF, 6 + NDoF)`` and ``Jcm`` is the centroidal
            momentum matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        ops = self.math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        rep_value = self._resolve_rep_value(representation)

        _, Xup_T, Phi, Ic_comp = self._crba_composite_inertias(joint_positions)
        M_bb, M_bj, M_jj = self._crba_body_blocks(Xup_T, Phi, Ic_comp)
        base_rows = M_bb if M_bj is None else ops.concatenate([M_bb, M_bj], axis=-1)
        M = self._crba_apply_mass_representation(
            M_bb, M_bj, M_jj, base_transform, rep_value
        )
        Jcm = self._crba_cmm_from_base_rows(M_bb, base_rows, base_transform, rep_value)
        batch_shape = self._batch_shape(
            base_transform=base_transform, joint_positions=joint_positions
        )
        return self._batch(M, batch_shape), self._batch(Jcm, batch_shape)

    def mass_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        *,
        representation: Representations | None = None,
    ) -> ArrayT:
        """Compute only the floating-base mass matrix ``M`` via CRBA.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            representation (Representations | None, optional): Velocity representation
                override for this call. Defaults to :attr:`frame_velocity_representation`.

        Returns:
            ArrayT: Floating-base mass matrix of shape ``(..., 6 + NDoF, 6 + NDoF)``.
        """
        ops = self.math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        rep_value = self._resolve_rep_value(representation)

        _, Xup_T, Phi, Ic_comp = self._crba_composite_inertias(joint_positions)
        M_bb, M_bj, M_jj = self._crba_body_blocks(Xup_T, Phi, Ic_comp)
        M = self._crba_apply_mass_representation(
            M_bb, M_bj, M_jj, base_transform, rep_value
        )
        batch_shape = self._batch_shape(
            base_transform=base_transform, joint_positions=joint_positions
        )
        return self._batch(M, batch_shape)

    def centroidal_momentum_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        *,
        representation: Representations | None = None,
    ) -> ArrayT:
        """Compute only Orin's Centroidal Momentum Matrix without assembling ``M``.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            representation (Representations | None, optional): Velocity representation
                override for this call. Defaults to :attr:`frame_velocity_representation`.

        Returns:
            ArrayT: Centroidal momentum matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        ops = self.math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        rep_value = self._resolve_rep_value(representation)

        Xup, _, Phi, Ic_comp = self._crba_composite_inertias(joint_positions)
        base_rows = self._crba_base_rows(Xup, Phi, Ic_comp)
        Jcm = self._crba_cmm_from_base_rows(
            Ic_comp[self.model.tree.data.root_index],
            base_rows,
            base_transform,
            rep_value,
        )
        batch_shape = self._batch_shape(
            base_transform=base_transform, joint_positions=joint_positions
        )
        return self._batch(Jcm, batch_shape)

    def _crba_composite_inertias(
        self, joint_positions: Any
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        """Accumulate composite rigid-body inertias from leaves to root."""
        ops = self.math.ops
        data = self.model.tree.data
        node_count = data.node_count
        root_idx = data.root_index

        Xup: list[Any] = [None] * node_count
        Phi: list[Any] = [None] * node_count
        Ic_comp: list[Any] = list(data.spatial_inertias)

        for idx in data.node_indices:
            if idx == root_idx:
                Xup[idx] = self._root_spatial_transform
                Phi[idx] = self._root_motion_subspace
            else:
                joint = data.joints[idx]
                joint_idx = data.joint_indices[idx]
                if joint_idx is not None:
                    q_i = ops.take_last(joint_positions, joint_idx)
                    Xup[idx] = joint.spatial_transform(q=q_i)
                else:
                    Xup[idx] = joint.origin_spatial_transform()
                Phi[idx] = data.motion_subspaces[idx]

        Xup_T = [ops.mT(Xup[i]) for i in range(node_count)]
        for idx in data.rev_node_indices:
            parent = data.parent_indices[idx]
            if parent >= 0:
                Ic_comp[parent] = Ic_comp[parent] + (
                    Xup_T[idx] @ Ic_comp[idx] @ Xup[idx]
                )
        return Xup, Xup_T, Phi, Ic_comp

    def _crba_body_blocks(
        self,
        Xup_T: list[Any],
        Phi: list[Any],
        Ic_comp: list[Any],
    ) -> tuple[Any, Any | None, Any | None]:
        """Compute ``(M_bb, M_bj, M_jj)`` blocks of the body-fixed mass matrix."""
        ops = self.math.ops
        mT = ops.mT
        data = self.model.tree.data
        n = self.NDoF
        root_idx = data.root_index
        M_bb = Ic_comp[root_idx]
        if n == 0:
            return M_bb, None, None

        base_joint_cols: list[Any] = [None] * n
        joint_blocks: list[list[Any]] = [[None] * n for _ in range(n)]

        for idx in data.rev_node_indices:
            if idx == root_idx:
                continue
            ji = data.joint_indices[idx]
            if ji is None:
                continue

            Phi_i = Phi[idx]
            F = Ic_comp[idx] @ Phi_i
            joint_blocks[ji][ji] = mT(Phi_i) @ F

            current = idx
            F_path = F
            while current != root_idx:
                parent = data.parent_indices[current]
                F_path = Xup_T[current] @ F_path
                if parent == root_idx:
                    base_joint_cols[ji] = F_path
                    break
                jj = data.joint_indices[parent]
                if jj is not None:
                    Bij = mT(F_path) @ Phi[parent]
                    joint_blocks[ji][jj] = Bij
                    joint_blocks[jj][ji] = Bij if Bij.shape[-2:] == (1, 1) else mT(Bij)
                current = parent

        zero_6x1 = ops.zeros(6, 1)
        zero_1x1 = ops.zeros(1, 1)
        M_bj = ops.concatenate(
            [zero_6x1 if col is None else col for col in base_joint_cols], axis=-1
        )
        M_jj_rows = [
            ops.concatenate([zero_1x1 if blk is None else blk for blk in row], axis=-1)
            for row in joint_blocks
        ]
        M_jj = ops.concatenate(M_jj_rows, axis=-2)
        return M_bb, M_bj, M_jj

    def _crba_base_rows(
        self,
        Xup: list[Any],
        Phi: list[Any],
        Ic_comp: list[Any],
    ) -> Any:
        """First 6 rows of the body-fixed mass matrix ``[Ic_root, X_{0->i}^T Ic_i Phi_i, ...]``."""
        ops = self.math.ops
        mT = ops.mT
        data = self.model.tree.data
        root_idx = data.root_index
        n = self.NDoF

        J_base = Ic_comp[root_idx]
        if n == 0:
            return J_base

        X_from_root: list[Any] = [None] * data.node_count
        X_from_root[root_idx] = self._root_spatial_transform
        for idx in data.node_indices:
            if idx != root_idx:
                X_from_root[idx] = Xup[idx] @ X_from_root[data.parent_indices[idx]]

        zero_col = ops.zeros(6, 1)
        joint_cols = []
        for jidx in range(n):
            node_idx = data.joint_index_to_node.get(jidx)
            col = (
                mT(X_from_root[node_idx]) @ Ic_comp[node_idx] @ Phi[node_idx]
                if node_idx is not None
                else zero_col
            )
            joint_cols.append(col)
        return ops.concatenate([J_base, *joint_cols], axis=-1)

    def _transform_base_columns(self, matrix: Any, X_base: Any) -> Any:
        """Right-multiply the first 6 columns of ``matrix`` by ``X_base`` without a full block-diag matmul."""
        ops = self.math.ops
        base_cols = ops.slice_2d(matrix, slice(None), slice(None, 6)) @ X_base
        if self.NDoF == 0:
            return base_cols
        joint_cols = ops.slice_2d(matrix, slice(None), slice(6, None))
        return ops.concatenate([base_cols, joint_cols], axis=-1)

    def _crba_cmm_from_base_rows(
        self,
        Ic_root: Any,
        base_rows: Any,
        base_transform: Any,
        rep_value: int,
    ) -> Any:
        ops = self.math.ops
        mT = ops.mT
        linear = ops.slice_2d(base_rows, slice(None, 3), slice(None))
        angular = ops.slice_2d(base_rows, slice(3, None), slice(None))
        M_00 = ops.slice_2d(Ic_root, slice(0, 1), slice(0, 1))
        M_lin_ang = ops.slice_2d(Ic_root, slice(None, 3), slice(3, 6))
        com_coupling = M_lin_ang / M_00
        Jcm = ops.concatenate([linear, com_coupling @ linear + angular], axis=-2)

        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            return Jcm
        X_base = self._base_velocity_transform(rep_value, base_transform)
        Xm = self.math.adjoint_mixed_inverse(base_transform)
        return mT(Xm) @ self._transform_base_columns(Jcm, X_base)

    def _crba_apply_mass_representation(
        self,
        M_bb: Any,
        M_bj: Any | None,
        M_jj: Any | None,
        base_transform: Any,
        rep_value: int,
    ) -> Any:
        ops = self.math.ops
        mT = ops.mT
        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            if M_bj is None or M_jj is None:
                return M_bb
            top = ops.concatenate([M_bb, M_bj], axis=-1)
            bottom = ops.concatenate([mT(M_bj), M_jj], axis=-1)
            return ops.concatenate([top, bottom], axis=-2)

        X_base = self._base_velocity_transform(rep_value, base_transform)
        X_base_T = mT(X_base)
        M_bb_rep = X_base_T @ M_bb @ X_base
        if M_bj is None or M_jj is None:
            return M_bb_rep
        M_bj_rep = X_base_T @ M_bj
        top = ops.concatenate([M_bb_rep, M_bj_rep], axis=-1)
        bottom = ops.concatenate([mT(M_bj_rep), M_jj], axis=-1)
        return ops.concatenate([top, bottom], axis=-2)

    # --- Forward kinematics & Jacobians ---

    def forward_kinematics(
        self, frame: str, base_transform: Any, joint_positions: Any
    ) -> ArrayT:
        """Compute the world-to-frame homogeneous transform.

        Args:
            frame (str): Name of the target link or fixed frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Homogeneous transform(s) from ``frame`` to world frame of shape
            ``(..., 4, 4)``.

        Raises:
            ValueError: If ``frame`` is not in the robot model.
        """
        ops = self.math.ops
        return self._compute_chain_homogeneous_traversal(
            frame=frame,
            base_transform=ops.as_matrix(base_transform),
            joint_positions=ops.as_vector(joint_positions),
        ).root_to_target

    def link_poses(
        self, base_transform: Any, joint_positions: Any
    ) -> dict[str, ArrayT]:
        """Compute world-to-link homogeneous transforms for every link in the tree.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            dict[str, ArrayT]: Mapping from link name to its ``(..., 4, 4)`` world pose.
        """
        ops = self.math.ops
        root_to_link = self._compute_tree_homogeneous_traversal(
            base_transform=ops.as_matrix(base_transform),
            joint_positions=ops.as_vector(joint_positions),
        )
        data = self.model.tree.data
        return {data.node_names[idx]: root_to_link[idx] for idx in data.node_indices}

    def joints_jacobian(self, frame: str, joint_positions: Any) -> ArrayT:
        """Compute the body-fixed joint-space columns of the Jacobian for ``frame``.

        Args:
            frame (str): Name of the target link or fixed frame.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Body-fixed joint Jacobian of shape ``(..., 6, NDoF)``.
        """
        joint_positions = self.math.ops.as_vector(joint_positions)
        traversal = self._compute_chain_homogeneous_traversal(
            frame=frame,
            base_transform=self._identity_base(joint_positions=joint_positions),
            joint_positions=joint_positions,
        )
        return self._joints_jacobian_from_traversal(traversal)

    def jacobian(self, frame: str, base_transform: Any, joint_positions: Any) -> ArrayT:
        """Compute the full floating-base geometric Jacobian for ``frame``.

        Expressed in :attr:`frame_velocity_representation`.

        Args:
            frame (str): Name of the target link or fixed frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Floating-base Jacobian of shape ``(..., 6, 6 + NDoF)``.
        """
        math = self.math
        ops = math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)

        traversal = self._compute_chain_homogeneous_traversal(
            frame=frame,
            base_transform=self._identity_base(
                base_transform=base_transform, joint_positions=joint_positions
            ),
            joint_positions=joint_positions,
        )
        J = self._joints_jacobian_from_traversal(traversal)
        B_H_L = traversal.root_to_target
        L_X_B = math.adjoint_inverse(B_H_L)

        rep_value = self._rep_value
        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            return ops.concatenate([L_X_B, J], axis=-1) if self.NDoF > 0 else L_X_B

        adj, _, adj_inv = self._representation_adjoint_ops(rep_value)
        base_cols = L_X_B @ adj_inv(base_transform)
        J_in_rep = (
            ops.concatenate([base_cols, J], axis=-1) if self.NDoF > 0 else base_cols
        )
        return adj(base_transform @ B_H_L) @ J_in_rep

    def relative_jacobian(self, frame: str, joint_positions: Any) -> ArrayT:
        """Compute the relative Jacobian between the root link and ``frame``.

        Expressed in :attr:`frame_velocity_representation`.

        Args:
            frame (str): Name of the target link or fixed frame.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Relative Jacobian of shape ``(..., 6, NDoF)``.
        """
        joint_positions = self.math.ops.as_vector(joint_positions)
        traversal = self._compute_chain_homogeneous_traversal(
            frame=frame,
            base_transform=self._identity_base(joint_positions=joint_positions),
            joint_positions=joint_positions,
        )
        J = self._joints_jacobian_from_traversal(traversal)
        rep_value = self._rep_value
        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            return J
        adj, _, _ = self._representation_adjoint_ops(rep_value)
        return adj(traversal.root_to_target) @ J

    def jacobian_dot(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
    ) -> ArrayT:
        """Compute the time derivative of the floating-base Jacobian for ``frame``.

        Expressed in :attr:`frame_velocity_representation`.

        Args:
            frame (str): Name of the target link or fixed frame.
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base spatial velocity vector(s) of shape ``(..., 6)`` in
                :attr:`frame_velocity_representation`.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Jacobian time derivative of shape ``(..., 6, 6 + NDoF)``.
        """
        math = self.math
        ops = math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        base_velocity = ops.as_vector(base_velocity)
        joint_velocities = ops.as_vector(joint_velocities)

        traversal = self._compute_chain_homogeneous_traversal(
            frame=frame,
            base_transform=self._identity_base(
                base_transform=base_transform, joint_positions=joint_positions
            ),
            joint_positions=joint_positions,
        )
        B_H_L = traversal.root_to_target
        L_H_B = math.homogeneous_inverse(B_H_L)

        rep_value = self._rep_value
        B_v_C = (
            base_velocity
            if rep_value == Representations.BODY_FIXED_REPRESENTATION.value
            else math.mxv(
                self._base_velocity_transform(rep_value, base_transform),
                base_velocity,
            )
        )
        v = math.mxv(math.adjoint(L_H_B), B_v_C)

        J_base_full = math.adjoint_inverse(B_H_L)
        J_dot_base_full = math.adjoint_derivative(L_H_B, v)

        cols: list[Any] = [None] * self.NDoF
        cols_dot: list[Any] = [None] * self.NDoF

        for joint, B_H_j in zip(traversal.joints, traversal.root_to_joint):
            if joint.idx is None:
                continue
            q_dot = ops.take_last(joint_velocities, joint.idx)
            L_H_j = L_H_B @ B_H_j
            S = joint.motion_subspace()
            J_j = math.adjoint(L_H_j) @ S
            v = v + math.vxs(J_j, q_dot)
            J_dot_j = math.adjoint_derivative(L_H_j, v) @ S
            cols[joint.idx] = J_j
            cols_dot[joint.idx] = J_dot_j

        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            if self.NDoF == 0:
                return J_dot_base_full
            zero_col = ops.zeros(6, 1)
            cols_dot = [zero_col if c is None else c for c in cols_dot]
            return ops.concatenate([J_dot_base_full, *cols_dot], axis=-1)

        adj, adj_derivative, adj_inverse = self._representation_adjoint_ops(rep_value)
        I_H_L = base_transform @ B_H_L
        I_X_L = adj(I_H_L)
        I_v_L = math.mxv(I_X_L, v)
        I_X_L_dot = adj_derivative(I_H_L, I_v_L)

        X_base = adj_inverse(base_transform)
        B_H_I = math.homogeneous_inverse(base_transform)
        B_H_I_deriv = adj_derivative(B_H_I, -B_v_C)

        J_base_rep = J_base_full @ X_base
        J_dot_base_rep = J_dot_base_full @ X_base + J_base_full @ B_H_I_deriv

        if self.NDoF > 0:
            zero_col = ops.zeros(6, 1)
            cols = [zero_col if c is None else c for c in cols]
            cols_dot = [zero_col if c is None else c for c in cols_dot]
            J_rep = ops.concatenate([J_base_rep, *cols], axis=-1)
            J_dot_rep = ops.concatenate([J_dot_base_rep, *cols_dot], axis=-1)
        else:
            J_rep = J_base_rep
            J_dot_rep = J_dot_base_rep

        return (I_X_L_dot @ J_rep) + (I_X_L @ J_dot_rep)

    # --- Center of Mass ---

    def _divide_by_total_mass(self, value: Any) -> Any:
        """Divide ``value`` by total mass, returning zeros on eager massless models."""
        ops = self.math.ops
        total_mass = self.model.tree.data.total_mass
        if ops.eager and float(total_mass) == 0.0:
            return ops.zeros_like(value)
        return value / total_mass

    def CoM_position(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        """Compute the 3D Center of Mass position in world coordinates.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Center of Mass position(s) of shape ``(..., 3)``.
        """
        math = self.math
        ops = math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)

        root_to_link = self._compute_tree_homogeneous_traversal(
            base_transform=base_transform, joint_positions=joint_positions
        )
        data = self.model.tree.data
        com_pos = math.zeros3
        for idx in data.node_indices:
            I_H_com = root_to_link[idx] @ data.link_homogeneous[idx]
            link_pos = ops.slice_2d(I_H_com, slice(None, 3), 3)
            com_pos = com_pos + math.vxs(link_pos, data.link_masses[idx])
        return self._divide_by_total_mass(com_pos)

    def CoM_jacobian(self, base_transform: Any, joint_positions: Any) -> ArrayT:
        """Compute the Center of Mass linear velocity Jacobian.

        Maps generalized velocities in :attr:`frame_velocity_representation` to world
        linear CoM velocity without assembling the full mass matrix.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.

        Returns:
            ArrayT: Center of Mass Jacobian of shape ``(..., 3, 6 + NDoF)``.
        """
        ops = self.math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)

        Xup, _, Phi, Ic_comp = self._crba_composite_inertias(joint_positions)
        base_rows = self._crba_base_rows(Xup, Phi, Ic_comp)
        linear = ops.slice_2d(base_rows, slice(None, 3), slice(None))
        rep_value = self._rep_value
        if rep_value != Representations.BODY_FIXED_REPRESENTATION.value:
            X_base = self._base_velocity_transform(rep_value, base_transform)
            linear = self._transform_base_columns(linear, X_base)

        R_base = ops.slice_2d(base_transform, slice(None, 3), slice(None, 3))
        J_com = self._divide_by_total_mass(R_base @ linear)
        batch_shape = self._batch_shape(
            base_transform=base_transform, joint_positions=joint_positions
        )
        return self._batch(J_com, batch_shape)

    def get_total_mass(self) -> Any:
        """Return the total mass of the robot model.

        Returns:
            Scalar total mass of all links in the model.
        """
        return self.model.get_total_mass()

    # --- RNEA (Inverse Dynamics — Bias, Coriolis, Gravity) ---

    def _rnea_root_kinematics(
        self,
        rep_value: int,
        base_transform: Any,
        base_velocity: Any,
        g: Any,
    ) -> tuple[Any, Any]:
        """Compute ``(B_X_C, a0)`` for the root link in RNEA."""
        math = self.math
        ops = math.ops
        gravity_X = (
            math.adjoint_inverse(base_transform)
            if rep_value == Representations.INERTIAL_FIXED_REPRESENTATION.value
            else math.adjoint_mixed_inverse(base_transform)
        )
        B_X_C = self._base_velocity_transform(rep_value, base_transform)

        if rep_value == Representations.MIXED_REPRESENTATION.value:
            omega = ops.slice_last(base_velocity, 3, None)
            vlin = ops.slice_last(base_velocity, None, 3)
            skew_omega_times_vlin = math.mxv(math.skew(omega), vlin)
            top3 = -math.mxv(
                ops.slice_2d(B_X_C, slice(None, 3), slice(None, 3)),
                skew_omega_times_vlin,
            )
            transformed_acc = ops.concatenate([top3, math.zeros3], axis=-1)
        else:
            transformed_acc = ops.zeros(6)

        return B_X_C, -math.mxv(gravity_X, g) + transformed_acc

    def rnea(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        g: Any,
    ) -> ArrayT:
        """Compute generalized bias forces via reduced Recursive Newton-Euler (RNEA).

        Evaluates ``h(q, qdot) = C(q, qdot) qdot + g(q)`` with zero generalized
        accelerations and no external wrenches, expressed in
        :attr:`frame_velocity_representation`. Passing zero ``g`` yields the Coriolis
        term; passing zero velocities yields the gravity term.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base spatial velocity vector(s) of shape ``(..., 6)``.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.
            g: 6D spatial gravity acceleration vector in world coordinates of shape
                ``(..., 6)`` (e.g. ``[0, 0, -9.80665, 0, 0, 0]``).

        Returns:
            ArrayT: Generalized bias force vector(s) of shape ``(..., 6 + NDoF)``.
        """
        math = self.math
        ops = math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        base_velocity = ops.as_vector(base_velocity)
        joint_velocities = ops.as_vector(joint_velocities)
        g = ops.as_vector(g)

        data = self.model.tree.data
        n = self.NDoF
        node_count = data.node_count
        root_idx = data.root_index

        B_X_C, a0 = self._rnea_root_kinematics(
            self._rep_value, base_transform, base_velocity, g
        )

        Xup: list[Any] = [None] * node_count
        v: list[Any] = [None] * node_count
        a: list[Any] = [None] * node_count
        f: list[Any] = [None] * node_count

        for idx in data.node_indices:
            Ic_i = data.spatial_inertias[idx]
            if idx == root_idx:
                Xup[idx] = self._root_spatial_transform
                v[idx] = math.mxv(B_X_C, base_velocity)
                a[idx] = math.mxv(Xup[idx], a0)
            else:
                parent = data.parent_indices[idx]
                joint = data.joints[idx]
                joint_idx = data.joint_indices[idx]
                if joint_idx is not None:
                    q = ops.take_last(joint_positions, joint_idx)
                    qd = ops.take_last(joint_velocities, joint_idx)
                    X = joint.spatial_transform(q=q)
                    phi_qd = math.vxs(data.motion_subspaces_1d[idx], qd)
                    v[idx] = math.mxv(X, v[parent]) + phi_qd
                    a[idx] = math.mxv(X, a[parent]) + math.spatial_cross(v[idx], phi_qd)
                else:
                    X = joint.origin_spatial_transform()
                    v[idx] = math.mxv(X, v[parent])
                    a[idx] = math.mxv(X, a[parent])
                Xup[idx] = X

            f[idx] = math.mxv(Ic_i, a[idx]) + math.spatial_cross_star(
                v[idx], math.mxv(Ic_i, v[idx])
            )

        tau_base = None
        tau_joint_cols: list[Any] = [None] * n if n > 0 else []

        for idx in data.rev_node_indices:
            Fi = f[idx]
            Phi_T = ops.mT(data.motion_subspaces[idx])
            if idx == root_idx:
                tau_base = math.mxv(Phi_T, Fi)
                continue
            joint_idx = data.joint_indices[idx]
            if joint_idx is not None:
                tau_joint_cols[joint_idx] = math.mxv(Phi_T, Fi)
            parent = data.parent_indices[idx]
            if parent >= 0:
                f[parent] = f[parent] + math.mxv(ops.mT(Xup[idx]), Fi)

        tau_base = math.mxv(ops.mT(B_X_C), tau_base)
        if n == 0:
            return tau_base

        zero_tau = ops.zeros(1)
        tau_joints = [col if col is not None else zero_tau for col in tau_joint_cols]
        tau_joints_vec = ops.concatenate(tau_joints, axis=-1)
        return ops.concatenate([tau_base, tau_joints_vec], axis=-1)

    # --- ABA (Forward Dynamics) ---

    def _aba_external_body_forces(
        self,
        rep_value: int,
        base_transform: Any,
        joint_positions: Any,
        external_wrenches: dict[str, Any] | None,
    ) -> list[Any]:
        """Map external wrenches to per-node body-frame spatial forces (Featherstone ch. 7).

        Each wrench is dual to the frame velocity in ``rep_value``, so ``C_X_L^T @ w``
        converts it to frame-L coordinates; if ``frame`` is a massless fixed frame outside
        the tree, ``L_X_node^T`` transfers it onto its rigid host tree node.
        """
        node_forces: list[Any] = [None] * self.model.tree.data.node_count
        if not external_wrenches:
            return node_forces

        math = self.math
        ops = math.ops
        adj = (
            None
            if rep_value == Representations.BODY_FIXED_REPRESENTATION.value
            else self._representation_adjoint_ops(rep_value)[0]
        )

        node_index_by_name = self.model.tree.data.node_index_by_name
        for frame, wrench in external_wrenches.items():
            host_link, fixed_chain = self.model.get_frame_attachment(frame)
            host_idx = node_index_by_name[host_link]
            w = ops.as_vector(wrench)
            if adj is None:
                frame_force = w
            else:
                I_H_L = self._compute_chain_homogeneous_traversal(
                    frame=frame,
                    base_transform=base_transform,
                    joint_positions=joint_positions,
                ).root_to_target
                C_X_L = adj(I_H_L)
                frame_force = math.mxv(ops.mT(C_X_L), w)

            if fixed_chain:
                H_node_to_frame = fixed_chain[0].origin_transform()
                for joint in fixed_chain[1:]:
                    H_node_to_frame = H_node_to_frame @ joint.origin_transform()
                L_X_node_T = ops.mT(math.adjoint_inverse(H_node_to_frame))
                node_force = math.mxv(L_X_node_T, frame_force)
            else:
                node_force = frame_force

            node_forces[host_idx] = (
                node_force
                if node_forces[host_idx] is None
                else node_forces[host_idx] + node_force
            )
        return node_forces

    def _aba_base_acceleration(
        self,
        rep_value: int,
        base_transform: Any,
        a_base_body: Any,
        base_velocity_body: Any,
    ) -> Any:
        if rep_value == Representations.BODY_FIXED_REPRESENTATION.value:
            return a_base_body
        adj, adj_derivative, _ = self._representation_adjoint_ops(rep_value)
        X = adj(base_transform)
        base_vel = self.math.mxv(X, base_velocity_body)
        X_dot = adj_derivative(base_transform, base_vel)
        return self.math.mxv(X, a_base_body) + self.math.mxv(X_dot, base_velocity_body)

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
        """Compute floating-base forward dynamics via the Articulated-Body Algorithm (ABA).

        Implements Featherstone's O(N) Articulated-Body Algorithm (ch. 7): external
        wrenches are mapped to body-frame spatial forces on their host links, and uniform
        gravity is added once to the gravity-free base acceleration at the end.

        Args:
            base_transform: Homogeneous transform(s) from base to world frame of shape
                ``(..., 4, 4)``.
            joint_positions: Joint position vector(s) of shape ``(..., NDoF)``.
            base_velocity: 6D base spatial velocity vector(s) of shape ``(..., 6)`` in
                :attr:`frame_velocity_representation`.
            joint_velocities: Joint velocity vector(s) of shape ``(..., NDoF)``.
            joint_torques: Generalized joint torque/force vector(s) of shape
                ``(..., NDoF)``.
            g: 6D spatial gravity acceleration vector in world coordinates of shape
                ``(..., 6)``.
            external_wrenches (dict[str, Any] | None, optional): Optional mapping from
                link or frame name to 6D external wrench(es) of shape ``(..., 6)``
                expressed as the dual of :attr:`frame_velocity_representation`.

        Returns:
            ArrayT: Generalized accelerations ``[base_acc, joint_qdd]`` of shape
            ``(..., 6 + NDoF)`` in :attr:`frame_velocity_representation`.
        """
        math = self.math
        ops = math.ops
        base_transform = ops.as_matrix(base_transform)
        joint_positions = ops.as_vector(joint_positions)
        base_velocity = ops.as_vector(base_velocity)
        joint_velocities = ops.as_vector(joint_velocities)
        joint_torques = ops.as_vector(joint_torques)
        g = ops.as_vector(g)

        data = self.model.tree.data
        n = self.NDoF
        node_count = data.node_count
        root_idx = data.root_index

        rep_value = self._rep_value
        B_X_I = self._base_velocity_transform(rep_value, base_transform)
        base_velocity_body = math.mxv(B_X_I, base_velocity)
        a0_input = math.mxv(math.adjoint_mixed_inverse(base_transform), g)
        zeros6 = ops.zeros(6)
        ext_body_forces = self._aba_external_body_forces(
            rep_value, base_transform, joint_positions, external_wrenches
        )

        # Pass 1: outward kinematics & bias forces (with external body forces subtracted)
        Xup: list[Any] = [None] * node_count
        Scols: list[Any] = [None] * node_count
        v: list[Any] = [None] * node_count
        c: list[Any] = [None] * node_count
        IA: list[Any] = list(data.spatial_inertias)
        pA: list[Any] = [None] * node_count

        for idx in data.node_indices:
            if idx == root_idx:
                Xup[idx] = math.eye6
                v[idx] = base_velocity_body
                c[idx] = zeros6
            else:
                parent = data.parent_indices[idx]
                joint = data.joints[idx]
                joint_idx = data.joint_indices[idx]
                if joint_idx is not None:
                    q_i = ops.take_last(joint_positions, joint_idx)
                    qd_i = ops.take_last(joint_velocities, joint_idx)
                    X_current = joint.spatial_transform(q=q_i)
                    Scols[idx] = data.motion_subspaces[idx]
                    vJ = math.vxs(data.motion_subspaces_1d[idx], qd_i)
                    v[idx] = math.mxv(X_current, v[parent]) + vJ
                    c[idx] = math.spatial_cross(v[idx], vJ)
                else:
                    X_current = joint.origin_spatial_transform()
                    Scols[idx] = None
                    v[idx] = math.mxv(X_current, v[parent])
                    c[idx] = zeros6

                Xup[idx] = X_current

            bias_i = math.spatial_cross_star(v[idx], math.mxv(IA[idx], v[idx]))
            f_ext = ext_body_forces[idx]
            pA[idx] = bias_i if f_ext is None else bias_i - f_ext

        # Pass 2: inward articulated-body inertias & bias forces
        inv_d_list: list[Any] = [None] * node_count
        u_list: list[Any] = [None] * node_count
        U_list: list[Any] = [None] * node_count

        mT = ops.mT
        for idx in data.rev_node_indices:
            if idx == root_idx:
                continue

            parent = data.parent_indices[idx]
            Xpt = mT(Xup[idx])
            Si = Scols[idx]
            if Si is not None:
                Si_T = mT(Si)
                U_i = IA[idx] @ Si
                d_i = Si_T @ U_i
                tau_vec = ops.take_last(joint_torques, data.joint_indices[idx])
                Si_T_pA = ops.take_last(math.mxv(Si_T, pA[idx]), 0)
                u_i = tau_vec - Si_T_pA

                u_list[idx] = u_i
                U_list[idx] = U_i
                inv_d = 1.0 / d_i if d_i.shape[-1] == 1 else ops.inv(d_i)
                inv_d_list[idx] = inv_d
                Ia = IA[idx] - (U_i @ (inv_d @ mT(U_i)))
                u_expanded = ops.expand_dims(ops.expand_dims(u_i, -1), -1)
                gain_vec = ops.take_last(inv_d @ u_expanded, 0)
                pa = pA[idx] + math.mxv(Ia, c[idx]) + math.mxv(U_i, gain_vec)
            else:
                Ia = IA[idx]
                pa = pA[idx] + math.mxv(Ia, c[idx])

            IA[parent] = IA[parent] + (Xpt @ Ia @ Xup[idx])
            pA[parent] = pA[parent] + math.mxv(Xpt, pa)

        # Pass 3: solve gravity-free root & joint accelerations; uniform gravity shifts only the base.
        free_base_acc = ops.solve(IA[root_idx], -pA[root_idx])

        a: list[Any] = [None] * node_count
        a[root_idx] = free_base_acc
        qdd_entries: list[Any] = [None] * n if n > 0 else []

        for idx in data.node_indices:
            if idx == root_idx:
                continue

            parent = data.parent_indices[idx]
            a_pre = math.mxv(Xup[idx], a[parent]) + c[idx]

            Si = Scols[idx]
            joint_idx = data.joint_indices[idx]
            if Si is not None and joint_idx is not None:
                U_i = U_list[idx]
                U_T_a_pre = ops.take_last(math.mxv(mT(U_i), a_pre), 0)
                num = u_list[idx] - U_T_a_pre
                num_expanded = ops.expand_dims(ops.expand_dims(num, -1), -1)
                qdd_col = ops.take_last(inv_d_list[idx] @ num_expanded, 0)
                if joint_idx < n:
                    qdd_entries[joint_idx] = qdd_col
                a[idx] = a_pre + math.mxv(Si, qdd_col)
            else:
                a[idx] = a_pre

        a_base_body = free_base_acc + a0_input
        base_acc = self._aba_base_acceleration(
            rep_value, base_transform, a_base_body, base_velocity_body
        )
        if n == 0:
            return base_acc

        zero_col = ops.zeros(1)
        qdd_cols = [entry if entry is not None else zero_col for entry in qdd_entries]
        joint_qdd = ops.concatenate(qdd_cols, axis=-1)
        return ops.concatenate([base_acc, joint_qdd], axis=-1)

    # --- Kinematic tree traversals ---

    def _compute_chain_homogeneous_traversal(
        self, frame: str, base_transform: Any, joint_positions: Any
    ) -> ChainTraversal:
        chain = tuple(self.model.get_joints_chain(self.root_link, frame))
        if not chain:
            return ChainTraversal(
                joints=chain, root_to_joint=(), root_to_target=base_transform
            )

        ops = self.math.ops
        current = base_transform
        root_to_joint: list[Any] = [None] * len(chain)
        for idx, joint in enumerate(chain):
            H_j = (
                joint.homogeneous(q=ops.take_last(joint_positions, joint.idx))
                if joint.idx is not None
                else joint.origin_transform()
            )
            current = current @ H_j
            root_to_joint[idx] = current

        return ChainTraversal(
            joints=chain, root_to_joint=tuple(root_to_joint), root_to_target=current
        )

    def _compute_tree_homogeneous_traversal(
        self, base_transform: Any, joint_positions: Any
    ) -> tuple[Any, ...]:
        ops = self.math.ops
        data = self.model.tree.data
        root_to_link: list[Any] = [None] * data.node_count
        root_to_link[data.root_index] = base_transform

        for idx in data.node_indices:
            if idx == data.root_index:
                continue

            parent_idx = data.parent_indices[idx]
            joint = data.joints[idx]
            if joint is None:
                root_to_link[idx] = root_to_link[parent_idx]
                continue

            joint_idx = data.joint_indices[idx]
            H_j = (
                joint.homogeneous(q=ops.take_last(joint_positions, joint_idx))
                if joint_idx is not None
                else joint.origin_transform()
            )
            root_to_link[idx] = root_to_link[parent_idx] @ H_j

        return tuple(root_to_link)

    def _joints_jacobian_from_traversal(self, traversal: ChainTraversal) -> Any:
        ops = self.math.ops
        batch_shape = (
            traversal.root_to_target.shape[:-2]
            if ops.supports_batching and traversal.root_to_target.ndim > 2
            else ()
        )
        if self.NDoF == 0:
            return ops.zeros(batch_shape + (6, 0))

        L_H_B = self.math.homogeneous_inverse(traversal.root_to_target)
        cols: list[Any] = [None] * self.NDoF
        for joint, B_H_j in zip(traversal.joints, traversal.root_to_joint):
            if joint.idx is None:
                continue
            L_H_j = L_H_B @ B_H_j
            S = joint.motion_subspace()
            cols[joint.idx] = self.math.adjoint(L_H_j) @ S

        zero_col = ops.zeros(batch_shape + (6, 1))
        cols = [zero_col if col is None else col for col in cols]
        return ops.concatenate(cols, axis=-1)
