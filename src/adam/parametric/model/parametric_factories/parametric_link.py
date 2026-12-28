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


def _xyz_rpy(origin: urdf.Pose | None) -> list[float]:
    return [0.0] * 6 if origin is None else [*origin.xyz, *origin.rpy]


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
    geometry: VisualGeometry,
) -> tuple[npt.ArrayLike, npt.ArrayLike, npt.ArrayLike]:
    """Principal moments of inertia of a solid of unit mass, in the solid frame."""
    match geometry:
        case BoxVisualGeometry((x, y, z)):
            return (y**2 + z**2) / 12, (x**2 + z**2) / 12, (x**2 + y**2) / 12
        case CylinderVisualGeometry(radius, length):
            radial, axial = (3 * radius**2 + length**2) / 12, radius**2 / 2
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
        x, y, z, *rpy = _xyz_rpy(link.visual.origin)
        growth = _principal_length(self._geometry, rpy) - _principal_length(
            nominal, rpy
        )
        if isinstance(nominal, SphereVisualGeometry):
            # A sphere grows in every direction, about a fixed center.
            self._lower_shift, self._upper_shift = -growth, growth
        elif z < 0:
            self._lower_shift, self._upper_shift = -growth, 0.0
            z = z - growth / 2
        else:
            self._lower_shift, self._upper_shift = 0.0, growth
            z = z + growth / 2

        mass = density * _volume(self._geometry)
        ixx, iyy, izz = (
            math.asarray(mass * moment) for moment in _unit_mass_inertia(self._geometry)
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
        """Origin of a joint attached to this link, following the end on its side."""
        x, y, z, *rpy = _xyz_rpy(joint.origin)
        z = z + (self._lower_shift if z < 0 else self._upper_shift)
        return Pose.build([x, y, z], rpy, self.math)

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
