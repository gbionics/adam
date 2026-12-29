import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Inertial, Link, Pose
from adam.model.visuals import Visual


class StdLink(Link):
    """Link built from a URDF element."""

    def __init__(
        self,
        link: urdf_parser_py.urdf.Link,
        math: SpatialMath,
        visuals: list[Visual],
    ) -> None:
        self.math = math
        self.name = link.name
        self.visuals = visuals
        self.collisions = link.collisions
        self.inertial = _inertial(link.inertial, math)


def _inertial(
    inertial: urdf_parser_py.urdf.Inertial | None, math: SpatialMath
) -> Inertial:
    if inertial is None:
        return Inertial.zero(math)
    origin = inertial.origin
    return Inertial(
        mass=math.asarray(inertial.mass),
        inertia=math.asarray(inertial.inertia.to_matrix()),
        origin=(
            Pose.zero(math)
            if origin is None
            else Pose.build(origin.xyz, origin.rpy, math)
        ),
    )
