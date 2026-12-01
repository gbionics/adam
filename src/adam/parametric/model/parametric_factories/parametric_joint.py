from typing import Union

import numpy.typing as npt
import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Limits, Pose
from adam.parametric.model.parametric_factories.parametric_link import ParametricLink


class ParametricJoint(Joint):
    """Parametric Joint class"""

    def __init__(
        self,
        joint: urdf_parser_py.urdf.Joint,
        math: SpatialMath,
        parent_link: ParametricLink,
        idx: Union[int, None] = None,
    ) -> None:
        self.math = math
        self.name = joint.name
        self.parent = parent_link.name
        self.parent_parametric = parent_link
        self.child = joint.child
        self.type = joint.joint_type
        self.axis = None if joint.axis is None else self.math.asarray(joint.axis)
        self.limit = Limits.resolve(joint.limit, self.type)
        self.idx = idx
        self.joint = joint
        self.offset = self.parent_parametric.compute_joint_offset(
            joint, self.parent_parametric.link_offset
        )
        self.origin = self.modify(self.parent_parametric.link_offset)

    def modify(self, parent_joint_offset: npt.ArrayLike) -> Pose:
        """Return the joint origin parametrized w.r.t. the parent link dimensions."""
        length = self.parent_parametric.get_principal_length_parametric()
        xyz = list(self.joint.origin.xyz)

        if xyz[2] < 0:
            xyz[2] = -length + parent_joint_offset - self.offset
        else:
            vo = self.parent_parametric.inertial.origin.xyz[2]
            xyz[2] = vo + length / 2 - self.offset
        return Pose.build(xyz, self.joint.origin.rpy, self.math)
