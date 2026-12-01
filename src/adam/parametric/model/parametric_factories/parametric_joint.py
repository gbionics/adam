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
        # modify() builds the origin before the dataclass fields are set
        self.math = math
        self.parent_parametric = parent_link
        self.joint = joint
        self.offset = parent_link.compute_joint_offset(joint, parent_link.link_offset)
        super().__init__(
            math=math,
            name=joint.name,
            parent=parent_link.name,
            child=joint.child,
            type=joint.joint_type,
            axis=None if joint.axis is None else math.asarray(joint.axis),
            origin=self.modify(parent_link.link_offset),
            limit=Limits.resolve(joint.limit, joint.joint_type),
            idx=idx,
        )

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
