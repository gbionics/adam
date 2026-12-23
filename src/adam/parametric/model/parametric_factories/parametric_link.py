from __future__ import annotations

from math import pi

import numpy.typing as npt
import urdf_parser_py.urdf as urdf

from adam.core.array_ops import to_scalar
from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Inertial, Link, Pose
from adam.model.std_factories.urdf_visual import normalize_urdf_visual
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    SphereVisualGeometry,
    Visual,
    VisualGeometry,
)


def _scale(geometry: VisualGeometry, multiplier: npt.ArrayLike) -> VisualGeometry:
    """Scale the length of a geometry (the height of a box, the radius of a sphere)."""
    match geometry:
        case BoxVisualGeometry((x, y, z)):
            return BoxVisualGeometry((x, y, z * multiplier))
        case CylinderVisualGeometry(radius, length):
            return CylinderVisualGeometry(radius, length * multiplier)
        case SphereVisualGeometry(radius):
            return SphereVisualGeometry(radius * multiplier)
    raise NotImplementedError(f"{type(geometry).__name__} cannot be parametrized")


def _volume(geometry: VisualGeometry) -> npt.ArrayLike:
    match geometry:
        case BoxVisualGeometry((x, y, z)):
            return x * y * z
        case CylinderVisualGeometry(radius, length):
            return pi * radius**2 * length
        case SphereVisualGeometry(radius):
            return 4 / 3 * pi * radius**3


def _principal_length(geometry: VisualGeometry, rpy: list[float]) -> npt.ArrayLike:
    """Dimension along which the kinematic chain grows."""
    match geometry:
        case BoxVisualGeometry((_, _, z)):
            return z
        case CylinderVisualGeometry(radius, length):
            lies_down = rpy[0] < 0 or rpy[1] > 0
            return 2 * radius if lies_down else length
        case SphereVisualGeometry(radius):
            return radius


def _unit_mass_inertia(
    geometry: VisualGeometry, rpy: list[float]
) -> tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]:
    """Principal moments of inertia of a solid of unit mass."""
    match geometry:
        case BoxVisualGeometry((x, y, z)):
            return (y**2 + z**2) / 12, (x**2 + z**2) / 12, (x**2 + y**2) / 12
        case CylinderVisualGeometry(radius, length):
            radial, axial = (3 * radius**2 + length**2) / 12, radius**2 / 2
            roll, pitch, yaw = rpy
            if pitch > 0:
                return axial, radial, radial
            if roll > 0 and pitch == yaw == 0:
                return radial, axial, radial
            return radial, radial, axial
        case SphereVisualGeometry(radius):
            return (2 / 5 * radius**2,) * 3


class ParametricLink(Link):
    """Link made of one primitive solid, given its length multiplier and density."""

    def __init__(
        self,
        link: urdf.Link,
        math: SpatialMath,
        length_multiplier: npt.ArrayLike,
        density: npt.ArrayLike,
    ) -> None:
        self.math = math
        self.name = link.name
        self.collisions = link.collisions
        visual = normalize_urdf_visual(link.visual, math)
        self._material = visual.material

        nominal = visual.geometry
        self._geometry = _scale(nominal, length_multiplier)
        self.original_density = link.inertial.mass / _volume(nominal)

        # The solid grows along z, keeping fixed the end that is closer to the link origin.
        x, y, z = link.visual.origin.xyz
        rpy = link.visual.origin.rpy
        self._nominal_length = _principal_length(nominal, rpy)
        self._length = _principal_length(self._geometry, rpy)
        side = -1 if z < 0 else 1
        self._fixed_end = z - side * self._nominal_length / 2
        if not isinstance(nominal, SphereVisualGeometry):
            z = self._fixed_end + side * self._length / 2
        self._center_z = z

        mass = density * _volume(self._geometry)
        ixx, iyy, izz = (
            math.asarray(mass * moment)
            for moment in _unit_mass_inertia(self._geometry, rpy)
        )
        zero = math.asarray(0.0)
        self.inertial = Inertial(
            mass=math.asarray(mass),
            inertia=math.matrix(
                [[ixx, zero, zero], [zero, iyy, zero], [zero, zero, izz]]
            ),
            origin=Pose.build([x, y, z], rpy, math),
        )

    def child_joint_origin(self, joint: urdf.Joint) -> Pose:
        """Origin of a joint attached to this link, following the end it is close to."""
        x, y, z = joint.origin.xyz
        if z < 0:
            z = z + self._nominal_length - self._length
        else:
            nominal_end = self._fixed_end + self._nominal_length
            z = z - nominal_end + self._center_z + self._length / 2
        return Pose.build([x, y, z], joint.origin.rpy, self.math)

    @property
    def visuals(self) -> list[Visual]:
        """Visual of the solid. Requires numeric parameters."""
        match self._geometry:
            case BoxVisualGeometry(size):
                geometry = BoxVisualGeometry(tuple(to_scalar(side) for side in size))
            case CylinderVisualGeometry(radius, length):
                geometry = CylinderVisualGeometry(radius, to_scalar(length))
            case SphereVisualGeometry(radius):
                geometry = SphereVisualGeometry(to_scalar(radius))
        return [Visual(self.inertial.origin, geometry, self._material)]
