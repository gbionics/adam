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
        self.math = math
        self.name = joint.name
        self.parent = joint.parent
        self.child = joint.child
        self.type = joint.joint_type
        self.axis = None if joint.axis is None else self.math.asarray(joint.axis)
        self.origin = (
            Pose.zero(self.math)
            if joint.origin is None
            else Pose.build(xyz=joint.origin.xyz, rpy=joint.origin.rpy, math=self.math)
        )
        self.limit = Limits.resolve(joint.limit, self.type)
        self.idx = idx
