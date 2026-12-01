from typing import Union

import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Limits, Pose


class StdJoint(Joint):
    """URDF-backed joint adapter."""

    def __init__(
        self,
        joint: urdf_parser_py.urdf.Joint,
        math: SpatialMath,
        idx: Union[int, None] = None,
    ) -> None:
        super().__init__(
            math=math,
            name=joint.name,
            parent=joint.parent,
            child=joint.child,
            type=joint.joint_type,
            axis=None if joint.axis is None else math.asarray(joint.axis),
            origin=(
                Pose.zero(math)
                if joint.origin is None
                else Pose.build(xyz=joint.origin.xyz, rpy=joint.origin.rpy, math=math)
            ),
            limit=Limits.resolve(joint.limit, joint.joint_type),
            idx=idx,
        )
