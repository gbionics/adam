from typing import Any

from adam.core.spatial_math import SpatialMath
from adam.model import Inertia, Inertial, Link, Pose
from adam.model.visuals import Visual


class StdLink(Link):
    """URDF-backed link adapter."""

    def __init__(
        self,
        link: Any,
        math: SpatialMath,
        *,
        visuals: list[Visual] | None = None,
    ):
        self.math = math
        self.name = link.name
        self.visuals = list(visuals if visuals is not None else link.visuals)
        self.inertial = self._set_inertia(link)
        self.collisions = link.collisions

    def _set_inertia(self, link: Any) -> Inertial:
        inertial = link.inertial
        if inertial is None:
            return Inertial.zero(self.math)

        inertia = Inertia.build(
            ixx=inertial.inertia.ixx,
            ixy=inertial.inertia.ixy,
            ixz=inertial.inertia.ixz,
            iyy=inertial.inertia.iyy,
            iyz=inertial.inertia.iyz,
            izz=inertial.inertia.izz,
            math=self.math,
        )
        mass = self.math.asarray(inertial.mass)
        pose = Pose.build(inertial.origin.xyz, inertial.origin.rpy, self.math)
        return Inertial(mass=mass, inertia=inertia, origin=pose)
