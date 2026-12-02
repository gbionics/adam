# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

"""Backend-agnostic description of a robot: poses, inertias, limits, joints and links.

Factories (:class:`~adam.model.abc_factories.ModelFactory`) build these from URDF, MuJoCo or
USD; :class:`~adam.model.Model` assembles them into a kinematic tree.
"""

import abc
import dataclasses
import math
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import numpy.typing as npt

from adam.core.backends import to_numpy
from adam.core.spatial_math import SE3, ScrewMotion, SpatialInertia, SpatialMath

if TYPE_CHECKING:
    from adam.model.visuals import Visual


@dataclasses.dataclass(frozen=True, slots=True)
class Pose:
    """Pose class"""

    xyz: npt.ArrayLike
    rpy: npt.ArrayLike

    @staticmethod
    def build(xyz: npt.ArrayLike, rpy: npt.ArrayLike, math: SpatialMath) -> "Pose":
        xyz = math.asarray(xyz)
        rpy = math.asarray(rpy)
        return Pose(xyz, rpy)

    @staticmethod
    def zero(math: SpatialMath) -> "Pose":
        return Pose.build([0, 0, 0], [0, 0, 0], math)

    def as_se3(self, math: SpatialMath) -> SE3:
        """The transform of this pose: translation ``xyz``, fixed-axis orientation ``rpy``."""
        return SE3.from_pos_rpy(math.asarray(self.xyz), math.asarray(self.rpy), math)


@dataclasses.dataclass(frozen=True, slots=True)
class Inertia:
    matrix: npt.ArrayLike
    ixx: npt.ArrayLike
    ixy: npt.ArrayLike
    ixz: npt.ArrayLike
    iyy: npt.ArrayLike
    iyz: npt.ArrayLike
    izz: npt.ArrayLike

    @staticmethod
    def build(
        ixx: npt.ArrayLike,
        ixy: npt.ArrayLike,
        ixz: npt.ArrayLike,
        iyy: npt.ArrayLike,
        iyz: npt.ArrayLike,
        izz: npt.ArrayLike,
        math: SpatialMath,
    ) -> "Inertia":
        matrix = math.asarray(
            [
                [ixx, ixy, ixz],
                [ixy, iyy, iyz],
                [ixz, iyz, izz],
            ]
        )
        return Inertia(matrix, ixx, ixy, ixz, iyy, iyz, izz)

    @staticmethod
    def zero(math: SpatialMath) -> "Inertia":
        return Inertia.build(
            ixx=0.0, ixy=0.0, ixz=0.0, iyy=0.0, iyz=0.0, izz=0.0, math=math
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """Limits class"""

    lower: npt.ArrayLike
    upper: npt.ArrayLike
    effort: npt.ArrayLike
    velocity: npt.ArrayLike

    @staticmethod
    def resolve(limit: "Limits | None", joint_type: "str | type[Joint]") -> "Limits":
        """Normalize joint limits, filling defaults when unspecified."""
        is_prismatic = joint_type is PrismaticJoint or joint_type == "prismatic"
        default_limit = math.inf if is_prismatic else 2 * math.pi
        if limit is None:
            return Limits(
                lower=-default_limit,
                upper=default_limit,
                effort=math.inf,
                velocity=math.inf,
            )
        return Limits(
            lower=limit.lower,
            upper=limit.upper,
            effort=limit.effort,
            velocity=limit.velocity,
        )


AXIS_TOLERANCE = 1e-6  # accepted deviation of a joint axis from unit length


def _unit_axis(axis: npt.ArrayLike | None, joint_name: str = "") -> np.ndarray:
    if axis is None:
        raise ValueError(f"Joint '{joint_name}' requires a 3D unit vector axis.")
    vec = to_numpy(axis).reshape(3)
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > AXIS_TOLERANCE:
        raise ValueError(
            f"Joint '{joint_name}' axis must be a unit vector (norm is {norm:.6g})."
        )
    # Model files round axes (e.g. 0.965926 for cos 15 deg), but the joint rotation
    # is orthogonal only for a unit axis, and the algorithms invert it by transposing.
    return vec / norm


@dataclasses.dataclass
class Joint(abc.ABC):
    """Base kinematic joint connecting a parent link to a child link."""

    math: SpatialMath
    name: str
    parent: str
    child: str
    origin: Pose
    limit: Limits
    idx: int | None = dataclasses.field(default=None, kw_only=True)

    nq: ClassVar[int]
    nv: ClassVar[int]

    @property
    @abc.abstractmethod
    def type(self) -> str:
        """Joint type name (e.g. ``'fixed'``, ``'revolute'``, ``'continuous'``, ``'prismatic'``)."""

    def origin_transform(self) -> npt.ArrayLike:
        """Return the parent-to-child homogeneous transform at ``q = 0``."""
        return self.origin.as_se3(self.math).as_matrix()

    @abc.abstractmethod
    def motion_subspace(self) -> npt.ArrayLike:
        """Return the ``(6, nv)`` (or ``(6, 1)`` for fixed) motion subspace of the joint."""

    @abc.abstractmethod
    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """Return the parent-to-child homogeneous transform at joint value ``q``."""


@dataclasses.dataclass
class FixedJoint(Joint):
    """Zero-DoF rigid connection."""

    nq: ClassVar[int] = 0
    nv: ClassVar[int] = 0

    @property
    def type(self) -> str:
        return "fixed"

    def motion_subspace(self) -> npt.ArrayLike:
        return self.math.asarray(np.zeros((6, 1)))

    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        return self.origin_transform()


@dataclasses.dataclass
class _AxisJoint(Joint):
    """Single-axis 1-DoF joint driven by a constant 6-D screw."""

    axis: np.ndarray
    nq: ClassVar[int] = 1
    nv: ClassVar[int] = 1

    def __post_init__(self) -> None:
        self.axis = _unit_axis(self.axis, self.name)

    @abc.abstractmethod
    def _screw(self) -> np.ndarray: ...

    def motion_subspace(self) -> npt.ArrayLike:
        return self.math.asarray(self._screw()[:, None])

    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        return (
            ScrewMotion(self._screw(), self.math)
            .transform(self.math.scalar(q), self.origin.as_se3(self.math))
            .as_matrix()
        )


@dataclasses.dataclass
class RevoluteJoint(_AxisJoint):
    """Single-axis rotational joint (bounded revolute or unbounded continuous)."""

    continuous: bool = False

    @property
    def type(self) -> str:
        return "continuous" if self.continuous else "revolute"

    def _screw(self) -> np.ndarray:
        return np.concatenate([np.zeros(3), self.axis])


@dataclasses.dataclass
class PrismaticJoint(_AxisJoint):
    """Single-axis translational joint."""

    @property
    def type(self) -> str:
        return "prismatic"

    def _screw(self) -> np.ndarray:
        return np.concatenate([self.axis, np.zeros(3)])


@dataclasses.dataclass(frozen=True, slots=True)
class Inertial:
    """Inertial description"""

    mass: npt.ArrayLike
    inertia: Inertia
    origin: Pose

    @staticmethod
    def zero(math: SpatialMath) -> "Inertial":
        """Returns an Inertial object with zero mass and inertia"""
        return Inertial(
            mass=math.asarray(0.0),
            inertia=Inertia.zero(math),
            origin=Pose.zero(math),
        )

    def as_spatial_inertia(self, math: SpatialMath) -> SpatialInertia:
        """Spatial inertia about the link origin; ``origin`` locates and orients the CoM frame."""
        return SpatialInertia.from_mass_com_inertia(
            mass=math.scalar(self.mass),
            com=math.asarray(self.origin.xyz),
            rotational_inertia=math.asarray(self.inertia.matrix),
            rpy=math.asarray(self.origin.rpy),
            math=math,
        )


@dataclasses.dataclass
class Link:
    """Rigid link with inertial, visual, and collision descriptions."""

    math: SpatialMath
    name: str
    visuals: list["Visual"]
    inertial: Inertial
    collisions: list

    def spatial_inertia(self) -> npt.ArrayLike:
        """Return the 6x6 spatial inertia matrix expressed at the link origin."""
        return self.inertial.as_spatial_inertia(self.math).as_matrix()

    def homogeneous(self) -> npt.ArrayLike:
        """Return the homogeneous transform of the link's inertial frame."""
        return self.inertial.origin.as_se3(self.math).as_matrix()
