from typing import Union

import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import FixedJoint, Joint, Limits, Pose, PrismaticJoint, RevoluteJoint


def build_urdf_joint(
    joint: urdf_parser_py.urdf.Joint,
    math: SpatialMath,
    *,
    parent: str | None = None,
    origin: Pose | None = None,
    idx: Union[int, None] = None,
) -> Joint:
    """Build a :class:`~adam.model.Joint` subclass from a URDF joint description."""
    resolved_origin = (
        origin
        if origin is not None
        else (
            Pose.zero(math)
            if joint.origin is None
            else Pose.build(xyz=joint.origin.xyz, rpy=joint.origin.rpy, math=math)
        )
    )
    common = dict(
        math=math,
        name=joint.name,
        parent=joint.parent if parent is None else parent,
        child=joint.child,
        origin=resolved_origin,
        limit=Limits.resolve(joint.limit, joint.joint_type),
        idx=idx,
    )
    if joint.joint_type == "fixed":
        return FixedJoint(**common)
    if joint.joint_type == "revolute":
        return RevoluteJoint(**common, axis=joint.axis)
    if joint.joint_type == "continuous":
        return RevoluteJoint(**common, axis=joint.axis, continuous=True)
    if joint.joint_type == "prismatic":
        return PrismaticJoint(**common, axis=joint.axis)
    raise ValueError(f"Unsupported joint type: {joint.joint_type!r}")


def StdJoint(
    joint: urdf_parser_py.urdf.Joint,
    math: SpatialMath,
    idx: Union[int, None] = None,
) -> Joint:
    """URDF-backed joint builder."""
    return build_urdf_joint(joint, math, idx=idx)
