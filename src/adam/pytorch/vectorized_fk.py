# SPDX-FileCopyrightText: Generative Bionics S.R.L.
# SPDX-License-Identifier: LicenseRef-GenerativeBionics-AllRightsReserved

from __future__ import annotations

import torch

from adam.model import Model
from adam.model.tree import ReversedJoint

_SUPPORTED_JOINT_TYPES = frozenset({"fixed", "revolute", "continuous", "prismatic"})


def _skew(v: torch.Tensor) -> torch.Tensor:
    """Return the 3x3 skew-symmetric matrix [v]_x for a 3-vector ``v``."""
    zero = v.new_zeros(())
    vx, vy, vz = v[0], v[1], v[2]
    return torch.stack(
        [
            torch.stack([zero, -vz, vy]),
            torch.stack([vz, zero, -vx]),
            torch.stack([-vy, vx, zero]),
        ]
    )


class _VectorizedFKFunction(torch.autograd.Function):
    """Depth-level batched SE(3) forward kinematics with analytical subtree backward."""

    @staticmethod
    def forward(
        ctx,
        fk: "VectorizedTreeFK",
        base_transform: torch.Tensor,
        joint_positions: torch.Tensor,
    ) -> torch.Tensor:
        rel_H = fk._compute_relative_transforms(joint_positions)
        world_H = torch.matmul(base_transform.unsqueeze(-3), rel_H)
        ctx.fk = fk
        ctx.save_for_backward(base_transform, rel_H)
        return world_H

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_world_H: torch.Tensor):
        fk: VectorizedTreeFK = ctx.fk
        base_transform, rel_H = ctx.saved_tensors

        grad_base = None
        if ctx.needs_input_grad[1]:
            grad_base = torch.matmul(grad_world_H, rel_H.transpose(-1, -2)).sum(dim=-3)

        grad_q = None
        if ctx.needs_input_grad[2]:
            if fk.n_dof == 0:
                grad_q = grad_world_H.new_empty(grad_world_H.shape[:-3] + (0,))
            else:
                # Gradient w.r.t. root-relative transforms rel_H (true SE(3) frames).
                grad_rel = torch.matmul(
                    base_transform.transpose(-1, -2).unsqueeze(-3), grad_world_H
                )
                grad_R = grad_rel[..., :3, :3]
                grad_p = grad_rel[..., :3, 3]
                rel_R = rel_H[..., :3, :3]
                rel_p = rel_H[..., :3, 3]

                # Angular torque per body: <G_R, [w]_x R> = w . vee(G_R R^T - R G_R^T).
                M = torch.matmul(grad_R, rel_R.transpose(-1, -2))
                tau = torch.stack(
                    [
                        M[..., 2, 1] - M[..., 1, 2],
                        M[..., 0, 2] - M[..., 2, 0],
                        M[..., 1, 0] - M[..., 0, 1],
                    ],
                    dim=-1,
                )
                moment = tau + torch.cross(rel_p, grad_p, dim=-1)
                wrench = torch.cat([moment, grad_p], dim=-1)

                # Single batched matmul sums wrenches over each actuated joint's subtree.
                sums = torch.matmul(fk._subtree_act, wrench)
                sum_force = sums[..., 3:]
                act_R = rel_R.index_select(-3, fk._actuated_slots)
                act_p = rel_p.index_select(-2, fk._actuated_slots)
                sum_torque = sums[..., :3] - torch.cross(act_p, sum_force, dim=-1)

                w_root = torch.matmul(act_R, fk._actuated_w.unsqueeze(-1)).squeeze(-1)
                grad_q = torch.sum(w_root * sum_torque, dim=-1)
                if fk._has_linear_twist:
                    v_root = torch.matmul(act_R, fk._actuated_v.unsqueeze(-1)).squeeze(
                        -1
                    )
                    grad_q = grad_q + torch.sum(v_root * sum_force, dim=-1)

        return None, grad_base, grad_q


class VectorizedTreeFK:
    """Depth-level batched forward kinematics for a PyTorch ``adam`` tree.

    Precomputes static per-joint homogeneous transform coefficients so all
    ``N - 1`` local 4x4 transforms are built in one vectorized pass, then
    propagates transforms one tree depth level at a time instead of looping
    serially over every body.
    """

    def __init__(
        self,
        model: Model,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self._device = torch.device(device)
        self._dtype = dtype
        self.n_dof = model.NDoF

        nodes = list(model.tree)
        self._orig_node_names = tuple(node.name for node in nodes)
        self._node_count = len(nodes)
        orig_index = {node.name: i for i, node in enumerate(nodes)}

        # Compute tree depth of every node (root = 0).
        depths = [-1] * self._node_count
        parent_orig = [-1] * self._node_count
        for i, node in enumerate(nodes):
            _, _, parent_link = node.get_elements()
            if parent_link is not None:
                parent_orig[i] = orig_index[parent_link.name]

        def _depth(i: int) -> int:
            if depths[i] < 0:
                p = parent_orig[i]
                depths[i] = 0 if p < 0 else _depth(p) + 1
            return depths[i]

        for i in range(self._node_count):
            _depth(i)

        max_depth = max(depths) if depths else 0

        # Assign contiguous slot indices level by level (slot 0 is the root).
        slot_to_orig: list[int] = []
        orig_to_slot = [-1] * self._node_count
        level_ranges: list[tuple[int, int]] = []
        for d in range(max_depth + 1):
            start = len(slot_to_orig)
            for i in range(self._node_count):
                if depths[i] == d:
                    orig_to_slot[i] = len(slot_to_orig)
                    slot_to_orig.append(i)
            end = len(slot_to_orig)
            if d > 0:
                level_ranges.append((start, end))

        self._orig_to_slot = tuple(orig_to_slot)
        self._slot_names = tuple(nodes[i].name for i in slot_to_orig)

        # Depth >= 2 propagation metadata: (loc_start, loc_end, parent_slots).
        self._level1_count = (
            level_ranges[0][1] - level_ranges[0][0] if level_ranges else 0
        )
        self._levels: list[tuple[int, int, torch.Tensor]] = []
        for start, end in level_ranges[1:]:
            p_slots = [
                orig_to_slot[parent_orig[slot_to_orig[s]]] for s in range(start, end)
            ]
            self._levels.append(
                (
                    start - 1,
                    end - 1,
                    torch.tensor(p_slots, dtype=torch.long, device=self._device),
                )
            )

        # Precompute 4x4 local transform coefficients for all non-root slots:
        #   H_loc(q) = H_0 + sin(q) * H_s + (1 - cos(q)) * H_c + q * H_l
        n_nonroot = self._node_count - 1
        H_0 = torch.zeros((n_nonroot, 4, 4), dtype=self._dtype, device=self._device)
        H_s = torch.zeros((n_nonroot, 4, 4), dtype=self._dtype, device=self._device)
        H_c = torch.zeros((n_nonroot, 4, 4), dtype=self._dtype, device=self._device)
        H_l = torch.zeros((n_nonroot, 4, 4), dtype=self._dtype, device=self._device)
        H_0[:, 3, 3] = 1.0

        # Active (actuated) non-root indices -> joint index in q.
        q_gather_src: list[int] = []
        q_gather_dst: list[int] = []
        rotational_axes: list[torch.Tensor] = []
        has_revolute = False
        has_prismatic = False

        actuated_slots = [0] * self.n_dof
        actuated_v = torch.zeros(
            (self.n_dof, 3), dtype=self._dtype, device=self._device
        )
        actuated_w = torch.zeros(
            (self.n_dof, 3), dtype=self._dtype, device=self._device
        )
        has_linear_twist = False

        for slot in range(1, self._node_count):
            k = slot - 1
            node = nodes[slot_to_orig[slot]]
            _, joint, _ = node.get_elements()
            if joint is None:
                H_0[k, :3, :3] = torch.eye(3, dtype=self._dtype, device=self._device)
                continue

            is_reversed = isinstance(joint, ReversedJoint)
            orig = joint.original if is_reversed else joint
            jtype = orig.type
            if jtype not in _SUPPORTED_JOINT_TYPES:
                raise ValueError(f"Unsupported joint type for vectorized FK: {jtype}")

            R0 = (
                orig.math.R_from_RPY(orig.origin.rpy)
                .array.detach()
                .to(device=self._device, dtype=self._dtype)
            )
            p0 = (
                orig.origin.xyz.array.detach()
                .to(device=self._device, dtype=self._dtype)
                .reshape(3)
            )

            is_actuated = joint.idx is not None and jtype != "fixed"
            if not is_actuated:
                if is_reversed:
                    R0_T = R0.T
                    H_0[k, :3, :3] = R0_T
                    H_0[k, :3, 3] = -(R0_T @ p0)
                else:
                    H_0[k, :3, :3] = R0
                    H_0[k, :3, 3] = p0
                continue

            j_idx = int(joint.idx)
            q_gather_src.append(j_idx)
            q_gather_dst.append(k)
            actuated_slots[j_idx] = slot

            axis = (
                orig.axis.array.detach()
                .to(device=self._device, dtype=self._dtype)
                .reshape(3)
            )
            if jtype in ("revolute", "continuous"):
                rotational_axes.append(axis)
                has_revolute = True
                K = _skew(axis)
                K2 = K @ K
                if is_reversed:
                    R0_T = R0.T
                    u = -(R0_T @ p0)
                    H_0[k, :3, :3] = R0_T
                    H_s[k, :3, :3] = -(K @ R0_T)
                    H_c[k, :3, :3] = K2 @ R0_T
                    H_0[k, :3, 3] = u
                    H_s[k, :3, 3] = -(K @ u)
                    H_c[k, :3, 3] = K2 @ u
                    # Body-frame twist in new child (= original parent) frame:
                    # w = -R0 @ a, v = (R0 @ a) x p0
                    w_body = -(R0 @ axis)
                    v_body = torch.cross(-w_body, p0, dim=0)
                    actuated_w[j_idx] = w_body
                    actuated_v[j_idx] = v_body
                    if torch.any(v_body != 0):
                        has_linear_twist = True
                else:
                    H_0[k, :3, :3] = R0
                    H_s[k, :3, :3] = R0 @ K
                    H_c[k, :3, :3] = R0 @ K2
                    H_0[k, :3, 3] = p0
                    actuated_w[j_idx] = axis
            else:  # prismatic
                has_prismatic = True
                has_linear_twist = True
                if is_reversed:
                    R0_T = R0.T
                    H_0[k, :3, :3] = R0_T
                    H_0[k, :3, 3] = -(R0_T @ p0)
                    H_l[k, :3, 3] = -(R0_T @ axis)
                    actuated_v[j_idx] = -axis
                else:
                    H_0[k, :3, :3] = R0
                    H_0[k, :3, 3] = p0
                    # Matches SpatialMath.H_prismatic_joint: p = xyz + q * axis.
                    H_l[k, :3, 3] = axis
                    actuated_v[j_idx] = R0.T @ axis

        # The analytical derivative assumes the rotation matrices are orthogonal.
        # URDF axes are often rounded (e.g. "-1 4.2e-8 2.5e-8"); the gradient error
        # scales with the norm error, so a 1e-6 tolerance keeps such models eligible.
        self._supports_analytical_backward = True
        if rotational_axes:
            axis_norms = torch.linalg.vector_norm(
                torch.stack(rotational_axes),
                dim=-1,
                dtype=torch.promote_types(self._dtype, torch.float32),
            )
            self._supports_analytical_backward = torch.allclose(
                axis_norms,
                torch.ones_like(axis_norms),
                rtol=0,
                atol=1e-6,
            )

        self._H_0 = H_0
        self._H_s = H_s
        self._H_c = H_c
        self._H_l = H_l
        self._has_revolute = has_revolute
        self._has_prismatic = has_prismatic
        self._eye4 = torch.eye(4, dtype=self._dtype, device=self._device)

        # Fast-path indexing when every non-root slot is actuated (common case).
        self._all_nonroot_actuated = len(q_gather_dst) == n_nonroot and n_nonroot > 0
        self._q_src = torch.tensor(q_gather_src, dtype=torch.long, device=self._device)
        self._q_dst = torch.tensor(q_gather_dst, dtype=torch.long, device=self._device)

        # Subtree incidence matrix restricted to actuated joints: (NDoF, N).
        subtree = torch.eye(self._node_count, dtype=self._dtype, device=self._device)
        for slot in range(1, self._node_count):
            p = orig_to_slot[parent_orig[slot_to_orig[slot]]]
            while p >= 0:
                subtree[p, slot] = 1.0
                p_orig = parent_orig[slot_to_orig[p]]
                p = -1 if p_orig < 0 else orig_to_slot[p_orig]

        self._actuated_slots = torch.tensor(
            actuated_slots, dtype=torch.long, device=self._device
        )
        self._subtree_act = subtree.index_select(0, self._actuated_slots)
        self._actuated_v = actuated_v
        self._actuated_w = actuated_w
        self._has_linear_twist = has_linear_twist

    def _gather_node_q(
        self, joint_positions: torch.Tensor, batch_shape: tuple[int, ...]
    ) -> torch.Tensor:
        """Map ``(*batch, NDoF)`` joint values to ``(*batch, N - 1)`` non-root slots."""
        n_nonroot = self._node_count - 1
        if self._all_nonroot_actuated:
            return joint_positions.index_select(-1, self._q_src)
        q_node = joint_positions.new_zeros(batch_shape + (n_nonroot,))
        if self._q_src.numel() > 0:
            q_vals = joint_positions.index_select(-1, self._q_src)
            q_node = q_node.index_copy(-1, self._q_dst, q_vals)
        return q_node

    def _compute_relative_transforms(
        self, joint_positions: torch.Tensor
    ) -> torch.Tensor:
        """Compute root-to-link 4x4 transforms ``(*batch, N, 4, 4)`` in slot order."""
        batch_shape = joint_positions.shape[:-1]
        root_eye = self._eye4.expand(batch_shape + (1, 4, 4))
        if self._node_count == 1:
            return root_eye

        q_node = self._gather_node_q(joint_positions, batch_shape)
        if self._has_revolute:
            sin_q = torch.sin(q_node).unsqueeze(-1).unsqueeze(-1)
            omc_q = (1.0 - torch.cos(q_node)).unsqueeze(-1).unsqueeze(-1)
            loc_H = self._H_0 + sin_q * self._H_s + omc_q * self._H_c
        else:
            loc_H = self._H_0.expand(batch_shape + (self._node_count - 1, 4, 4))
        if self._has_prismatic:
            loc_H = loc_H + q_node.unsqueeze(-1).unsqueeze(-1) * self._H_l

        # Depth-1 nodes have root (I) as parent, so their relative transform is loc_H.
        rel_H = torch.cat([root_eye, loc_H[..., : self._level1_count, :, :]], dim=-3)
        for loc_start, loc_end, parent_slots in self._levels:
            parent_H = rel_H.index_select(-3, parent_slots)
            child_H = torch.matmul(parent_H, loc_H[..., loc_start:loc_end, :, :])
            rel_H = torch.cat([rel_H, child_H], dim=-3)
        return rel_H

    def link_poses_tensor(
        self,
        base_transform: torch.Tensor,
        joint_positions: torch.Tensor,
        *,
        analytical_backward: bool = False,
    ) -> torch.Tensor:
        """Return world poses ``(*batch, N, 4, 4)`` ordered by slot."""
        if not isinstance(base_transform, torch.Tensor):
            base_transform = torch.as_tensor(
                base_transform, dtype=self._dtype, device=self._device
            )
        elif (
            base_transform.device != self._device or base_transform.dtype != self._dtype
        ):
            base_transform = base_transform.to(device=self._device, dtype=self._dtype)

        if not isinstance(joint_positions, torch.Tensor):
            joint_positions = torch.as_tensor(
                joint_positions, dtype=self._dtype, device=self._device
            )
        elif (
            joint_positions.device != self._device
            or joint_positions.dtype != self._dtype
        ):
            joint_positions = joint_positions.to(device=self._device, dtype=self._dtype)

        # Support optional trailing singleton dimension (..., NDoF, 1).
        if (
            joint_positions.ndim >= 2
            and joint_positions.shape[-1] == 1
            and joint_positions.shape[-2] == self.n_dof
            and joint_positions.ndim == base_transform.ndim
        ):
            joint_positions = joint_positions.squeeze(-1)

        batch_shape = torch.broadcast_shapes(
            base_transform.shape[:-2], joint_positions.shape[:-1]
        )
        if base_transform.shape[:-2] != batch_shape:
            base_transform = base_transform.expand(batch_shape + (4, 4))
        if joint_positions.shape[:-1] != batch_shape:
            joint_positions = joint_positions.expand(batch_shape + (self.n_dof,))

        use_analytical_bwd = (
            analytical_backward
            and self._supports_analytical_backward
            and torch.is_grad_enabled()
            and not torch.onnx.is_in_onnx_export()
            and not torch.is_autocast_enabled(self._device.type)
            and (base_transform.requires_grad or joint_positions.requires_grad)
        )
        if use_analytical_bwd:
            return _VectorizedFKFunction.apply(self, base_transform, joint_positions)

        rel_H = self._compute_relative_transforms(joint_positions)
        return torch.matmul(base_transform.unsqueeze(-3), rel_H)

    def link_poses(
        self,
        base_transform: torch.Tensor,
        joint_positions: torch.Tensor,
        *,
        analytical_backward: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Return ``{link_name: (*batch, 4, 4)}`` in ``model.tree`` order."""
        world_H = self.link_poses_tensor(
            base_transform, joint_positions, analytical_backward=analytical_backward
        )
        # Return the supplied base as the root (as RBDAlgorithms does) so autocast
        # cannot round it, and use select() rather than unbind(): unbind views
        # cannot be modified in place under autograd.
        root = torch.as_tensor(base_transform, dtype=self._dtype, device=self._device)
        return {
            name: root if slot == 0 else world_H.select(-3, slot)
            for name, slot in zip(self._orig_node_names, self._orig_to_slot)
        }
