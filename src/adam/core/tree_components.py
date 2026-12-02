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

from adam.core.spatial_math import SE3, Adjoint, ScrewMotion, SpatialMath, Twist, Wrench
from adam.model.model import NO_DOF, FrameAttachment, ModelData


class JointTransforms:
    """Parent-to-child joint poses ``H0 exp(q S^)`` of every tree node (see :class:`ScrewMotion`)."""

    def __init__(self, data: ModelData, math: SpatialMath):
        self.math = math
        self._screws = ScrewMotion(data.S, math)
        self._R0 = data.origin[:, :3, :3]
        self._p0 = data.origin[:, :3, 3]
        dof = np.where(data.dof_of_node == NO_DOF, data.num_dofs, data.dof_of_node)
        self._node_dof = math.ops.index(dof)  # the extra index num_dofs reads a zero

    def with_origin(self, origin) -> JointTransforms:
        """Return a shallow view with updated static joint origin transforms."""
        cloned = copy.copy(self)
        cloned._R0 = origin[:, :3, :3]
        cloned._p0 = origin[:, :3, 3]
        return cloned

    def node_values(self, values):
        """Gather DoF values (..., n) into node order (..., N); non-actuated nodes get zero."""
        ops = self.math.ops
        padding = ops.zeros(values.shape[:-1] + (1,))
        return ops.cat([values, padding], -1)[..., self._node_dof]

    def poses(self, q, nodes=slice(None)) -> SE3:
        """Joint poses of ``nodes`` (default all), batched as (..., k)."""
        theta = self.node_values(q)[..., nodes]
        origin = SE3(self._R0[nodes], self._p0[nodes], self.math)
        return self._screws.transform(theta, origin, nodes)


class LevelTransforms:
    """Parent-to-child motion transforms of the tree nodes, split by level for the sweeps.

    The 6x6 matrices and their transposes are sliced once per call, so the sweeps apply them
    level by level on raw arrays without allocating per-step objects.
    """

    __slots__ = ("X", "XT", "shape", "math")

    def __init__(self, transforms: Adjoint, levels, math: SpatialMath):
        X = transforms.as_matrix()
        XT = math.ops.swap(X)
        # the root (level 0) has no parent, so its transform is never applied
        self.X = [None] + [X[..., level, :, :] for level in levels[1:]]
        self.XT = [None] + [XT[..., level, :, :] for level in levels[1:]]
        self.shape = tuple(X.shape[:-2])  # (..., N)
        self.math = math

    def apply(self, d: int, m):
        """``X m`` for the motion vectors (..., L_d, 6) of level ``d``."""
        return self.math.mv(self.X[d], m)

    def apply_transpose(self, d: int, f):
        """``X^T f`` for the force vectors (..., L_d, 6) of level ``d``."""
        return self.math.mv(self.XT[d], f)

    def congruence(self, d: int, inertia):
        """``X^T I X`` for the inertias (..., L_d, 6, 6) of level ``d``."""
        matmul = self.math.ops.matmul
        return matmul(self.XT[d], matmul(inertia, self.X[d]))


@dataclass(frozen=True)
class FrameChain:
    """A link or frame seen from the root: its path of tree nodes and rigid offset."""

    path: Any  # (d,) nodes from the root to the node the frame is rigidly attached to
    offset: Any  # (4, 4) node-to-frame transform
    S: Any  # (d, 6) motion subspaces of the path nodes
    dof_columns: Any  # (d, n) one where path node k carries DoF j
    joint_dofs: tuple[int, ...]  # DoF of every path node, or NO_DOF
    node_selector: Any  # (N, 1) one at the node the frame is attached to
    math: SpatialMath = field(repr=False, compare=False)

    @classmethod
    def from_attachment(
        cls, attachment: FrameAttachment, data: ModelData, math: SpatialMath
    ) -> FrameChain:
        ops = math.ops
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
            math=math,
        )

    def with_offset(self, offset) -> FrameChain:
        """Return the same chain with a new node-to-frame offset (e.g. parametric links)."""
        return replace(self, offset=offset)

    def _chain(self, joints: JointTransforms, q) -> list:
        """Base-frame 4x4 poses of the path nodes, root first."""
        ops = self.math.ops
        local = joints.poses(q, self.path).as_matrix()
        poses = [local[..., 0, :, :]]
        for k in range(1, local.shape[-3]):
            poses.append(ops.matmul(poses[-1], local[..., k, :, :]))
        return poses

    def path_poses(self, joints: JointTransforms, q) -> SE3:
        """Base-frame poses of the path nodes, root first, batched as (..., d)."""
        return SE3.from_matrix(
            self.math.ops.stack(self._chain(joints, q), -3), self.math
        )

    def pose(self, path_poses: SE3) -> SE3:
        """Base-to-frame transform from the poses returned by :meth:`path_poses`."""
        return path_poses.take(-1) @ SE3.from_matrix(self.offset, self.math)

    def end_pose(self, joints: JointTransforms, q) -> SE3:
        """Base-to-frame transform, without building the intermediate path poses."""
        node_pose = SE3.from_matrix(self._chain(joints, q)[-1], self.math)
        return node_pose @ SE3.from_matrix(self.offset, self.math)

    def joint_jacobian(self, path_poses: SE3, L_X_B):
        """Joint columns (..., 6, n) of the body-fixed Jacobian; ``L_X_B`` maps base to frame."""
        ops = self.math.ops
        axes = path_poses.adjoint().apply(Twist(self.S, self.math)).vector
        columns = ops.matmul(ops.swap(axes), self.dof_columns)
        return ops.matmul(L_X_B.as_matrix(), columns)

    def actuated_path(self) -> Iterator[tuple[int, int, Any]]:
        """``(path_index, dof, S)`` of every actuated joint on the path, root first."""
        for path_index, dof in enumerate(self.joint_dofs):
            if dof != NO_DOF:
                yield path_index, dof, self.S[path_index]

    def force_on_node(self, frame_force: Wrench):
        """Move a wrench in frame coordinates onto its tree node, (..., N, 6)."""
        offset = SE3.from_matrix(self.offset, self.math)
        node_force = offset.adjoint().apply_dual(frame_force).vector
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
    def from_level(cls, IA, pA, S, dof_mask, tau, math: SpatialMath) -> ABAPivot:
        U = math.mv(IA, S)
        D = (S * U).sum(-1)
        inv_D = dof_mask / (D + 1 - dof_mask)
        return cls(U=U, D=D, inv_D=inv_D, u=tau - (S * pA).sum(-1))

    def articulated_inertia(self, IA):
        """Inertia ``IA - U D^-1 U^T`` the level transmits to its parents."""
        return (
            IA
            - self.inv_D[..., None, None] * self.U[..., :, None] * self.U[..., None, :]
        )

    def articulated_bias(self, pA, Ia, c, math: SpatialMath):
        """Bias force ``pA + Ia c + U D^-1 u`` the level transmits to its parents."""
        return pA + math.mv(Ia, c) + self.U * (self.inv_D * self.u)[..., None]

    def joint_acceleration(self, a):
        """Joint accelerations ``D^-1 (u - U^T a)`` from the level's accelerations ``a``."""
        return self.inv_D * (self.u - (self.U * a).sum(-1))
