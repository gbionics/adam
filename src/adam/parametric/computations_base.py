# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import warnings
from typing import Any, Generic

from adam.core.array_ops import ArrayT
from adam.core.constants import Representations
from adam.core.kindyn_base import KinDynBase
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.core.spatial_math import SpatialMath
from adam.parametric.model import URDFParametricModelFactory


def warn_unused_root_link(root_link: str | None) -> None:
    if root_link is not None:
        warnings.warn(
            "The root_link argument is not used. The root link is automatically chosen as "
            "the link with no parent in the URDF",
            DeprecationWarning,
            stacklevel=4,
        )


class KinDynParametricBase(Generic[ArrayT]):
    """Kinematics and dynamics as functions of the parameters of some links.

    The methods mirror the ones of :class:`~adam.core.KinDynBase`, with two more arguments
    ordered as ``links_name_list``: ``length_multiplier``, scaling the nominal lengths, and
    ``densities``.
    """

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        math: SpatialMath[ArrayT],
        root_link: str | None,
        gravity: Any,
    ) -> None:
        warn_unused_root_link(root_link)
        self.links_name_list = links_name_list
        self.joints_name_list = joints_name_list
        self.g = gravity
        nominal = [1.0] * len(links_name_list)
        self._factory = URDFParametricModelFactory(
            urdfstring, math, links_name_list, nominal, nominal
        )
        self.representation = Representations.MIXED_REPRESENTATION
        self.rbdalgos: RBDAlgorithms[ArrayT] = self._at(nominal, nominal).rbdalgos
        self.NDoF = self.rbdalgos.NDoF

    def _at(self, length_multiplier: Any, densities: Any) -> KinDynBase[ArrayT]:
        """Kinematics and dynamics of the robot with the given parameters."""
        with self._factory.math.preserve_dtype():
            factory = self._factory.with_parameters(length_multiplier, densities)
        kindyn = KinDynBase(factory, self.joints_name_list, gravity=self.g)
        kindyn.set_frame_velocity_representation(self.representation)
        return kindyn

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames."""
        self.representation = representation

    def mass_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Mass Matrix."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.mass_matrix(base_transform, joint_positions)

    def centroidal_momentum_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Centroidal Momentum Matrix."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.centroidal_momentum_matrix(base_transform, joint_positions)

    def forward_kinematics(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the homogeneous transform from ``frame`` to world."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.forward_kinematics(frame, base_transform, joint_positions)

    def jacobian(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the floating-base Jacobian of ``frame``."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.jacobian(frame, base_transform, joint_positions)

    def relative_jacobian(
        self,
        frame: str,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Jacobian between the root link and ``frame``."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.relative_jacobian(frame, joint_positions)

    def jacobian_dot(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the time derivative of the Jacobian of ``frame``."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.jacobian_dot(
            frame, base_transform, joint_positions, base_velocity, joint_velocities
        )

    def CoM_position(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Center of Mass position."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.CoM_position(base_transform, joint_positions)

    def CoM_jacobian(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Center of Mass Jacobian."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.CoM_jacobian(base_transform, joint_positions)

    def bias_force(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the bias force, i.e. the sum of the Coriolis and gravity terms."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.bias_force(
            base_transform, joint_positions, base_velocity, joint_velocities
        )

    def coriolis_term(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Coriolis term."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.coriolis_term(
            base_transform, joint_positions, base_velocity, joint_velocities
        )

    def gravity_term(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the gravity term."""
        kindyn = self._at(length_multiplier, densities)
        return kindyn.gravity_term(base_transform, joint_positions)

    def get_total_mass(self, length_multiplier: Any, densities: Any) -> ArrayT:
        """Returns the total mass of the robot."""
        return self._at(length_multiplier, densities).get_total_mass()

    def get_original_densities(self) -> list[float]:
        """Returns the densities of the parametric links in the URDF."""
        return self._factory.original_densities()
