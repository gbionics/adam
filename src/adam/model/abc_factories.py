from __future__ import annotations

import abc
import copy
import dataclasses
import warnings
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath

if TYPE_CHECKING:
    from adam.model.visuals import Visual


def rotation_to_rpy(rotation: Rotation) -> np.ndarray:
    """Roll-pitch-yaw angles of a rotation."""
    with warnings.catch_warnings():
        # In gimbal lock scipy picks one of the equivalent solutions: any is fine.
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        return rotation.as_euler("xyz")


@dataclasses.dataclass(frozen=True, slots=True)
class Pose:
    """Position and roll-pitch-yaw orientation."""

    xyz: npt.ArrayLike
    rpy: npt.ArrayLike

    @staticmethod
    def build(xyz: npt.ArrayLike, rpy: npt.ArrayLike, math: SpatialMath) -> Pose:
        return Pose(math.asarray(xyz), math.asarray(rpy))

    @staticmethod
    def from_rotation(
        xyz: npt.ArrayLike, rotation: Rotation, math: SpatialMath
    ) -> Pose:
        return Pose.build(xyz, rotation_to_rpy(rotation), math)

    @staticmethod
    def zero(math: SpatialMath) -> Pose:
        return Pose(math.zeros3, math.zeros3)


@dataclasses.dataclass(frozen=True, slots=True)
class Limits:
    """Joint limits."""

    lower: float
    upper: float
    effort: float
    velocity: float


@dataclasses.dataclass(frozen=True, slots=True)
class Inertial:
    """Mass, 3x3 rotational inertia at the CoM and pose of the inertial frame."""

    mass: npt.ArrayLike
    inertia: npt.ArrayLike
    origin: Pose

    @staticmethod
    def zero(math: SpatialMath) -> Inertial:
        return Inertial(math.asarray(0.0), math.zeros3x3, Pose.zero(math))


class Joint:
    """One degree-of-freedom joint, with kinematics ``H(q) = H(0) exp(S q)``.

    ``S`` is the motion subspace in the child frame. ``idx`` is the position in the
    joint vector, or ``None`` for joints locked at zero.
    """

    math: SpatialMath
    name: str
    parent: str
    child: str
    type: str
    axis: npt.ArrayLike | None
    origin: Pose
    limit: Limits
    idx: int | None

    def _set_kinematics(self, H0: npt.ArrayLike, S: npt.ArrayLike) -> None:
        r"""Precompute the constant terms of ``H(q)`` and of the motion transform ``X(q)``.

        With :math:`\hat{S}` the 4x4 matrix form of the twist and :math:`S \times` the 6x6 one

        .. math::

            H(q) = H_0 \, e^{\hat{S} q}, \qquad X(q) = e^{-(S \times) q} \, X(H_0)^{-1}
        """
        math = self.math
        twist, ad = math.twist_matrix(S), math.spatial_skew(S)
        X0 = math.adjoint_inverse(H0)
        self._twist = S
        self._motion_subspace = math.column(S)
        self._H_terms = (H0, H0 @ twist, H0 @ twist @ twist)
        self._X_terms = (X0, -ad @ X0, ad @ ad @ X0)

    def _exponential(
        self, terms: tuple[npt.ArrayLike, ...], q: npt.ArrayLike
    ) -> npt.ArrayLike:
        r"""Closed-form exponential: Rodrigues' formula, or its linear prismatic limit.

        Since :math:`A^3 = -A` for revolute joints with a unit axis, and :math:`A^2 = 0` for
        prismatic ones

        .. math::

            e^{A q} = 1 + \sin(q) A + (1 - \cos(q)) A^2, \qquad e^{A q} = 1 + q A
        """
        constant, first, second = terms
        match self.type:
            case "fixed":
                return constant
            case "prismatic":
                return constant + self.math.sxm(q, first)
            case "revolute" | "continuous":
                return (
                    constant
                    + self.math.sxm(self.math.sin(q), first)
                    + self.math.sxm(1.0 - self.math.cos(q), second)
                )
        raise ValueError(f"Unsupported joint type {self.type!r} for joint {self.name}")

    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """Homogeneous transform from the child to the parent frame."""
        return self._exponential(self._H_terms, q)

    def spatial_transform(self, q: npt.ArrayLike) -> npt.ArrayLike:
        r"""Motion transform from the parent to the child frame.

        .. math::

            X(q) = {}^{child} X_{parent} = \mathrm{Ad}_{H(q)}^{-1}
        """
        return self._exponential(self._X_terms, q)

    def origin_transform(self) -> npt.ArrayLike:
        """Homogeneous transform at ``q = 0``."""
        return self._H_terms[0]

    def motion_subspace(self) -> npt.ArrayLike:
        """6x1 motion subspace, in the child frame."""
        return self._motion_subspace

    def moved(self, parent_transform: npt.ArrayLike) -> Joint:
        r"""Copy of the joint seen from a frame rigidly attached to its parent.

        .. math::

            H'(q) = {}^{A} H_{parent} \, H(q)
        """
        joint = copy.copy(self)
        joint._set_kinematics(parent_transform @ self.origin_transform(), self._twist)
        return joint

    def reversed(self) -> Joint:
        r"""Copy of the joint with parent and child swapped, used to re-root trees.

        ``axis`` and ``origin`` still describe the original joint.

        .. math::

            H(q)^{-1} = H_0^{-1} \, e^{\hat{S}' q}, \qquad S' = -\mathrm{Ad}_{H_0} S
        """
        joint = copy.copy(self)
        joint.parent, joint.child = self.child, self.parent
        H0 = self.origin_transform()
        joint._set_kinematics(
            self.math.homogeneous_inverse(H0),
            -self.math.mxv(self.math.adjoint(H0), self._twist),
        )
        return joint


class Link:
    """Rigid link, with its inertial properties and visuals."""

    math: SpatialMath
    name: str
    visuals: list[Visual]
    inertial: Inertial
    collisions: list

    def spatial_inertia(self) -> npt.ArrayLike:
        """6x6 inertia at the link origin."""
        inertial = self.inertial
        return self.math.spatial_inertia(
            inertial.inertia,
            inertial.mass,
            inertial.origin.xyz,
            inertial.origin.rpy,
        )

    def first_moment(self) -> npt.ArrayLike:
        """Homogeneous 4-vector ``[mass * com; mass]``, in the link frame."""
        mass, com = self.inertial.mass, self.inertial.origin.xyz
        return self.math.stack(
            [*(mass * self.math.item(com, i) for i in range(3)), mass]
        )


class ModelFactory(abc.ABC):
    """Creates the elements of a robot model from a description."""

    math: SpatialMath
    name: str

    @abc.abstractmethod
    def get_links(self) -> list[Link]:
        """Links forming the kinematic tree."""

    @abc.abstractmethod
    def get_frames(self) -> list[Link]:
        """Massless links rigidly attached to the tree."""

    @abc.abstractmethod
    def get_joints(self) -> list[Joint]:
        """All the joints, including those attaching the frames."""
