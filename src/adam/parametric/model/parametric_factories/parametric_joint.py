from typing import Union

import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Pose
from adam.model.std_factories.std_joint import build_urdf_joint
from adam.parametric.model.parametric_factories.parametric_link import ParametricLink


def _parametric_origin(
    joint: urdf_parser_py.urdf.Joint,
    math: SpatialMath,
    parent_link: ParametricLink,
) -> Pose:
    """Return the joint origin parametrized w.r.t. the parent link dimensions."""
    offset = parent_link.compute_joint_offset(joint, parent_link.link_offset)
    length = parent_link.get_principal_length_parametric()
    xyz = list(joint.origin.xyz)

    if xyz[2] < 0:
        xyz[2] = -length + parent_link.link_offset - offset
    else:
        vo = parent_link.inertial.origin.xyz[2]
        xyz[2] = vo + length / 2 - offset
    return Pose.build(xyz, joint.origin.rpy, math)


def ParametricJoint(
    joint: urdf_parser_py.urdf.Joint,
    math: SpatialMath,
    parent_link: ParametricLink,
    idx: Union[int, None] = None,
) -> Joint:
    """Parametric URDF-backed joint builder."""
    return build_urdf_joint(
        joint,
        math,
        parent=parent_link.name,
        origin=_parametric_origin(joint, math, parent_link),
        idx=idx,
    )
