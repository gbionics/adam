from __future__ import annotations

import numpy.typing as npt
import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Pose, StdJoint
from adam.parametric.model.parametric_factories.parametric_link import ParametricLink


class ParametricJoint(StdJoint):
    """Joint whose origin offset scales parametrically with its parent link length."""

    def __init__(
        self,
        joint: urdf_parser_py.urdf.Joint,
        math: SpatialMath,
        parent_link: ParametricLink,
        idx: int | None = None,
    ) -> None:
        self.math = math
        self.parent_parametric = parent_link
        self.joint = joint
        self.offset = self.parent_parametric.compute_joint_offset(
            joint, self.parent_parametric.link_offset
        )
        origin = self.modify(self.parent_parametric.link_offset)
        super().__init__(
            joint,
            math,
            idx=idx,
            origin=origin,
            parent=parent_link.name,
        )

    def modify(self, parent_joint_offset: npt.ArrayLike) -> Pose:
        """Compute the joint origin parametric w.r.t. the parent link dimensions."""
        length = self.parent_parametric.get_principal_length_parametric()
        xyz = list(self.joint.origin.xyz)

        if xyz[2] < 0:
            xyz[2] = -length + parent_joint_offset - self.offset
        else:
            vo = self.parent_parametric.inertial.origin.xyz[2]
            xyz[2] = vo + length / 2 - self.offset
        return Pose.build(xyz, self.joint.origin.rpy, self.math)
