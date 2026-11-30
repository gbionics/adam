"""Validation of model support assumptions made by the tensorized engine."""

from __future__ import annotations

import numpy as np

from adam.core.backends import NumpyOps
from adam.core.tables import (
    Tables,
    joint_homogeneous,
    joint_spatial_transform,
)
from adam.core.tensor_kinematics import JointTransforms
from adam.core.tensor_spatial_math import TensorSpatialMath
from adam.model import Model


def validate_joint_model(model: Model, tables: Tables, atol: float = 5e-5) -> None:
    """Verify that each joint follows ``H(q) = H0 exp(q S^)``.

    Raises ``ValueError`` for joints that the tensorized algorithms cannot represent.
    """
    ops = NumpyOps(np.float64)
    transforms = JointTransforms(tables, ops)
    spatial = TensorSpatialMath(ops)
    q = np.random.default_rng(0).uniform(-1.5, 1.5, (3, tables.n))
    R, p = transforms.local(q)
    X = spatial.motion_transform_inverse(R, p)

    graph = model.tree.graph
    for i, name in enumerate(tables.names[1:], start=1):
        joint = graph[name].parent_arc
        dof = tables.dof_of_node[i]
        qi = q[:, dof] if dof >= 0 else np.zeros(3)
        H_ref = joint_homogeneous(joint, qi)
        X_ref = joint_spatial_transform(joint, qi)
        H = np.zeros((3, 4, 4))
        H[:, :3, :3] = R[:, i]
        H[:, :3, 3] = p[:, i]
        H[:, 3, 3] = 1.0
        pose_error = np.abs(H - H_ref).max()
        spatial_error = np.abs(X[:, i] - X_ref).max()
        if pose_error > atol or spatial_error > atol:
            raise ValueError(
                f"Joint '{joint.name}' is not supported by the "
                "tensorized dynamics: its "
                "transform is not H0 exp(q S)."
            )
