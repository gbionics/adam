import abc
import dataclasses
import math
from typing import TYPE_CHECKING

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
    def resolve(limit: "Limits | None", joint_type: str) -> "Limits":
        """Normalize joint limits, filling defaults when unspecified."""
        default_limit = math.inf if joint_type == "prismatic" else 2 * math.pi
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


ACTUATED_JOINT_TYPES = ("revolute", "continuous", "prismatic")
AXIS_TOLERANCE = 1e-6  # accepted deviation of a joint axis from unit length


@dataclasses.dataclass
class Joint:
    """Kinematic joint connecting a parent link to a child link."""

    math: SpatialMath
    name: str
    parent: str
    child: str
    type: str
    axis: np.ndarray | None  # (3,) static unit axis on the host, None for fixed joints
    origin: Pose
    limit: Limits
    idx: int | None = None

    def __post_init__(self) -> None:
        if self.axis is None:
            return
        axis = np.asarray(to_numpy(self.axis), dtype=np.float64).reshape(3)
        self.axis = self._unit_axis(axis) if self.type in ACTUATED_JOINT_TYPES else axis

    def _unit_axis(self, axis: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(axis))
        if abs(norm - 1.0) > AXIS_TOLERANCE:
            raise ValueError(
                f"Joint '{self.name}' axis must be a unit vector (norm is {norm:.6g})."
            )
        # Model files round axes (e.g. 0.965926 for cos 15 deg), but the joint rotation
        # is orthogonal only for a unit axis, and the algorithms invert it by transposing.
        return axis / norm

    def _screw(self) -> np.ndarray:
        """Host motion subspace (6,) ``[linear; angular]`` of the joint."""
        if self.type == "fixed":
            return np.zeros(6)
        if self.type in ("revolute", "continuous"):
            return np.concatenate([np.zeros(3), self.axis])
        if self.type == "prismatic":
            return np.concatenate([self.axis, np.zeros(3)])
        raise ValueError(f"Unsupported joint type: {self.type!r}")

    def motion_subspace(self) -> npt.ArrayLike:
        """Return the 6x1 motion subspace of the joint."""
        return self.math.asarray(self._screw()[:, None])

    def origin_transform(self) -> npt.ArrayLike:
        """Return the parent-to-child homogeneous transform at ``q = 0``."""
        return self.origin.as_se3(self.math).as_matrix()

    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """Return the parent-to-child homogeneous transform at joint value ``q``."""
        screw = ScrewMotion(self._screw(), self.math)
        origin = self.origin.as_se3(self.math)
        return screw.transform(self.math.scalar(q), origin).as_matrix()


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


def partition_links_and_frames(
    links: list[Link], joints: list[Joint]
) -> tuple[list[Link], list[Link]]:
    """Split bodies into real links and massless fixed-joint leaf frames."""
    parents = {j.parent for j in joints}
    non_fixed_children = {j.child for j in joints if j.type != "fixed"}
    real_links: list[Link] = []
    frames: list[Link] = []
    for link in links:
        is_real = (
            float(link.inertial.mass) != 0.0
            or link.name in parents
            or link.name in non_fixed_children
        )
        (real_links if is_real else frames).append(link)
    return real_links, frames


@dataclasses.dataclass
class ModelFactory(abc.ABC):
    """Abstract factory producing links, frames, and joints for a robot model."""

    math: SpatialMath
    name: str

    @abc.abstractmethod
    def get_links(self) -> list[Link]:
        """Return the list of links in the model."""

    @abc.abstractmethod
    def get_frames(self) -> list[Link]:
        """Return the list of massless leaf frames in the model."""

    @abc.abstractmethod
    def get_joints(self) -> list[Joint]:
        """Return the list of joints in the model."""
