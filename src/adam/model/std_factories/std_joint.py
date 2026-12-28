from __future__ import annotations

import math as pymath

import numpy as np
import numpy.typing as npt
import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Joint, Limits, Pose


class StdJoint(Joint):
    """Joint built from a URDF element."""

    def __init__(
        self,
        joint: urdf_parser_py.urdf.Joint,
        math: SpatialMath,
        origin: Pose | None = None,
    ) -> None:
        self.math = math
        self.name = joint.name
        self.parent = joint.parent
        self.child = joint.child
        self.type = joint.joint_type
        self.axis = None if self.type == "fixed" else _unit_axis(joint, math)
        self.origin = origin or _pose(joint.origin, math)
        self.limit = _limits(joint)
        self.idx = None

        if self.axis is None:
            linear, angular = math.zeros3, math.zeros3
        elif self.type == "prismatic":
            linear, angular = self.axis, math.zeros3
        else:
            linear, angular = math.zeros3, self.axis
        self._set_kinematics(
            math.H_from_Pos_RPY(self.origin.xyz, self.origin.rpy),
            math.concatenate([linear, angular]),
        )


def _unit_axis(joint: urdf_parser_py.urdf.Joint, math: SpatialMath) -> npt.ArrayLike:
    axis = np.array((1.0, 0.0, 0.0) if joint.axis is None else joint.axis, dtype=float)
    return math.asarray(axis / np.linalg.norm(axis))


def _pose(origin: urdf_parser_py.urdf.Pose | None, math: SpatialMath) -> Pose:
    return (
        Pose.zero(math) if origin is None else Pose.build(origin.xyz, origin.rpy, math)
    )


def _limits(joint: urdf_parser_py.urdf.Joint) -> Limits:
    limit = joint.limit
    bound = pymath.inf if joint.joint_type == "prismatic" else 2 * pymath.pi
    if limit is None:
        return Limits(-bound, bound, pymath.inf, pymath.inf)
    if joint.joint_type == "continuous":
        # Only effort and velocity are meaningful: the parser sets the bounds to zero.
        return Limits(-bound, bound, limit.effort, limit.velocity)
    return Limits(limit.lower, limit.upper, limit.effort, limit.velocity)
