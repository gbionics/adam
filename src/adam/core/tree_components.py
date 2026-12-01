# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

"""Backend-bound components of the kinematic tree used by
:class:`~adam.core.rbd_algorithms.RBDAlgorithms`: joint transforms, frame chains and
articulated-body pivots.

Spatial vectors are ordered ``[linear; angular]`` and every array accepts leading batch
dimensions.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from adam.core.spatial_math import ScrewMotion, SpatialAlgebra
from adam.model.model import NO_DOF, FrameAttachment, ModelData


class JointTransforms:
    """Parent-to-child joint poses ``H0 exp(q S^)`` of every tree node (see :class:`ScrewMotion`)."""

    def __init__(self, data: ModelData, ops):
        self.ops = ops
        self._screws = ScrewMotion(data.S, ops)
        self._R0 = data.origin[:, :3, :3]
        self._p0 = data.origin[:, :3, 3]
        dof = np.where(data.dof_of_node == NO_DOF, data.num_dofs, data.dof_of_node)
        self._node_dof = ops.index(dof)  # the extra index num_dofs reads a zero

    def with_origin(self, origin) -> JointTransforms:
        """Return a shallow view with updated static joint origin transforms."""
        cloned = copy.copy(self)
        cloned._R0 = origin[:, :3, :3]
        cloned._p0 = origin[:, :3, 3]
        return cloned

    def node_values(self, values):
        """Gather DoF values (..., n) into node order (..., N); non-actuated nodes get zero."""
        padding = self.ops.zeros(values.shape[:-1] + (1,))
        return self.ops.cat([values, padding], -1)[..., self._node_dof]

    def poses(self, q, nodes=slice(None)):
        """Joint poses ``(R, p)`` of ``nodes`` (default all), (..., k, 3, 3) and (..., k, 3)."""
        theta = self.node_values(q)[..., nodes]
        return self._screws.transform(theta, self._R0[nodes], self._p0[nodes], nodes)


@dataclass(frozen=True)
class FrameChain:
    """A link or frame seen from the root: its path of tree nodes and rigid offset."""

    path: Any  # (d,) nodes from the root to the node the frame is rigidly attached to
    offset: Any  # (4, 4) node-to-frame transform
    S: Any  # (d, 6) motion subspaces of the path nodes
    dof_columns: Any  # (d, n) one where path node k carries DoF j
    joint_dofs: tuple[int, ...]  # DoF of every path node, or NO_DOF
    node_selector: Any  # (N, 1) one at the node the frame is attached to
    spatial: SpatialAlgebra = field(repr=False, compare=False)

    @classmethod
    def from_attachment(
        cls, attachment: FrameAttachment, data: ModelData, spatial: SpatialAlgebra
    ) -> FrameChain:
        ops = spatial.ops
        path = data.root_path(attachment.node)
        dofs = data.dof_of_node[path]
        return cls(
            path=ops.index(path),
            offset=attachment.offset,
            S=ops.const(data.S[path]),
            dof_columns=ops.const(dofs[:, None] == np.arange(data.num_dofs)),
            joint_dofs=tuple(int(dof) for dof in dofs),
            node_selector=ops.const(
                np.arange(len(data.names))[:, None] == attachment.node
            ),
            spatial=spatial,
        )

    def with_offset(self, offset) -> FrameChain:
        """Return the same chain with a new node-to-frame offset (e.g. parametric links)."""
        return replace(self, offset=offset)

    def path_poses(self, joints: JointTransforms, q) -> list:
        """Base-frame poses of the path nodes, root first."""
        local = self.spatial.homogeneous(*joints.poses(q, self.path))
        poses = [local[..., 0, :, :]]
        for k in range(1, local.shape[-3]):
            poses.append(self.spatial.ops.matmul(poses[-1], local[..., k, :, :]))
        return poses

    def pose(self, path_poses: list):
        """Base-to-frame transform from the poses returned by :meth:`path_poses`."""
        return self.spatial.ops.matmul(path_poses[-1], self.offset)

    def joint_jacobian(self, path_poses: list, L_X_B):
        """Joint columns (..., 6, n) of the body-fixed Jacobian; ``L_X_B`` maps base to frame."""
        ops = self.spatial.ops
        poses = ops.cat([pose[..., None, :, :] for pose in path_poses], -3)
        R, p = poses[..., :3, :3], poses[..., :3, 3]
        axes = self.spatial.transform_motion(R, p, self.S)
        return ops.matmul(L_X_B, ops.matmul(ops.swap(axes), self.dof_columns))

    def actuated_path(self) -> Iterator[tuple[int, int, Any]]:
        """``(path_index, dof, S)`` of every actuated joint on the path, root first."""
        for path_index, dof in enumerate(self.joint_dofs):
            if dof != NO_DOF:
                yield path_index, dof, self.S[path_index]

    def force_on_node(self, frame_force):
        """Move a force (..., 6) in frame coordinates onto its tree node, (..., N, 6)."""
        ops = self.spatial.ops
        L_X_node = self.spatial.adjoint_inverse(self.offset)
        node_force = self.spatial.mv(ops.swap(L_X_node), frame_force)
        return self.node_selector * node_force[..., None, :]


@dataclass(frozen=True)
class ABAPivot:
    """Joint-space terms of one articulated-body level, (..., L, ...).

    ``U = IA S``, ``D = S^T IA S`` and ``u = tau - S^T pA``. Nodes without a DoF have
    ``S = 0``, hence ``U = 0`` and ``inv_D = 0``: they only propagate inertia and bias.
    """

    U: Any
    D: Any
    inv_D: Any
    u: Any

    @classmethod
    def from_level(cls, IA, pA, S, dof_mask, tau, spatial: SpatialAlgebra) -> ABAPivot:
        U = spatial.mv(IA, S)
        D = (S * U).sum(-1)
        inv_D = dof_mask / (D + 1 - dof_mask)
        return cls(U=U, D=D, inv_D=inv_D, u=tau - (S * pA).sum(-1))

    def articulated_inertia(self, IA):
        """Inertia ``IA - U D^-1 U^T`` the level transmits to its parents."""
        return (
            IA
            - self.inv_D[..., None, None] * self.U[..., :, None] * self.U[..., None, :]
        )

    def articulated_bias(self, pA, Ia, c, spatial: SpatialAlgebra):
        """Bias force ``pA + Ia c + U D^-1 u`` the level transmits to its parents."""
        return pA + spatial.mv(Ia, c) + self.U * (self.inv_D * self.u)[..., None]

    def joint_acceleration(self, a):
        """Joint accelerations ``D^-1 (u - U^T a)`` from the level's accelerations ``a``."""
        return self.inv_D * (self.u - (self.U * a).sum(-1))
