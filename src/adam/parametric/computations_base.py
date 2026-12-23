# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import warnings
from typing import Any, Generic

import urdf_parser_py.urdf

from adam.core.array_ops import ArrayT
from adam.core.constants import Representations
from adam.core.kindyn_base import DEFAULT_GRAVITY
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.core.spatial_math import SpatialMath
from adam.model import Model
from adam.model.std_factories.std_model import (
    URDFModelFactory,
    get_xml_string,
    urdf_remove_sensors_tags,
)
from adam.parametric.model import ParametricLink, URDFParametricModelFactory


class KinDynParametricBase(Generic[ArrayT]):
    """Shared base class for parametric floating-base kinematics and dynamics (NumPy/JAX/PyTorch)."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        math: SpatialMath[ArrayT],
        root_link: str | None = None,
        gravity: Any = None,
    ) -> None:
        self.math = math
        self.urdfstring = urdfstring
        self.joints_name_list = joints_name_list
        self.links_name_list = links_name_list
        self.g = math.ops.as_vector(DEFAULT_GRAVITY if gravity is None else gravity)
        self._rep_value: int = Representations.MIXED_REPRESENTATION.value

        # Parse URDF XML once instead of re-reading from disk on every evaluation.
        self._resource_roots = URDFModelFactory._infer_resource_roots(urdfstring)
        xml_string = urdf_remove_sensors_tags(get_xml_string(urdfstring))
        self._urdf_desc = urdf_parser_py.urdf.URDF.from_xml_string(xml_string)

        ones = [1.0] * len(self.links_name_list)
        self.rbdalgos: RBDAlgorithms[ArrayT] = self._build_rbdalgos(ones, ones)
        self.NDoF = self.rbdalgos.NDoF
        self._zero_gravity = math.zeros(6)
        self._zero_base_vel = math.zeros(6)
        self._zero_joint_vel = math.zeros(self.NDoF)

        if root_link is not None:
            warnings.warn(
                "The root_link argument is not used. The root link is automatically chosen as the link with no parent in the URDF",
                DeprecationWarning,
                stacklevel=3,
            )

    @property
    def representation(self) -> Representations:
        return Representations(self._rep_value)

    @representation.setter
    def representation(self, representation: Representations) -> None:
        self._rep_value = Representations(representation).value
        self.rbdalgos.set_frame_velocity_representation(representation)

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the velocity representation used for frame quantities.

        Args:
            representation (Representations): Velocity representation to use.
        """
        self.representation = representation

    def _build_rbdalgos(
        self, length_multiplier: Any, densities: Any
    ) -> RBDAlgorithms[ArrayT]:
        factory = URDFParametricModelFactory(
            path=self.urdfstring,
            math=self.math,
            links_name_list=self.links_name_list,
            length_multiplier=length_multiplier,
            densities=densities,
            urdf_desc=self._urdf_desc,
            resource_roots=self._resource_roots,
        )
        model = Model.build(factory=factory, joints_name_list=self.joints_name_list)
        rbdalgos: RBDAlgorithms[ArrayT] = RBDAlgorithms(model=model, math=self.math)
        rbdalgos._rep_value = self._rep_value
        return rbdalgos

    def mass_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Mass Matrix computed with CRBA for the given link parameters.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Mass matrix of shape ``(6 + NDoF, 6 + NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.mass_matrix(base_transform, joint_positions)

    def centroidal_momentum_matrix(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Centroidal Momentum Matrix computed with CRBA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Centroidal momentum matrix of shape ``(6, 6 + NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.centroidal_momentum_matrix(base_transform, joint_positions)

    def forward_kinematics(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Computes the forward kinematics relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            4x4 homogeneous transform from ``frame`` to world frame.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.forward_kinematics(frame, base_transform, joint_positions)

    def jacobian(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the floating-base Jacobian relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Jacobian matrix of shape ``(6, 6 + NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.jacobian(frame, base_transform, joint_positions)

    def relative_jacobian(
        self,
        frame: str,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Jacobian between the root link and ``frame``.

        Args:
            frame (str): Tip link or frame of the chain.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Relative Jacobian matrix of shape ``(6, NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.relative_jacobian(frame, joint_positions)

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
        """Returns the Jacobian time derivative relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Jacobian derivative matrix of shape ``(6, 6 + NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.jacobian_dot(
            frame, base_transform, joint_positions, base_velocity, joint_velocities
        )

    def CoM_position(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Center of Mass position.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            3D Center of Mass position vector.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.CoM_position(base_transform, joint_positions)

    def CoM_jacobian(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the Center of Mass Jacobian.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            CoM Jacobian matrix of shape ``(3, 6 + NDoF)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.CoM_jacobian(base_transform, joint_positions)

    def bias_force(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the bias force via reduced RNEA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Generalized bias force vector of shape ``(6 + NDoF,)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.rnea(
            base_transform, joint_positions, base_velocity, joint_velocities, self.g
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
        """Returns the Coriolis/centrifugal term via reduced RNEA with zero gravity.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Generalized Coriolis force vector of shape ``(6 + NDoF,)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self._zero_gravity,
        )

    def gravity_term(
        self,
        base_transform: Any,
        joint_positions: Any,
        length_multiplier: Any,
        densities: Any,
    ) -> ArrayT:
        """Returns the gravity term via reduced RNEA with zero velocity.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector.
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Generalized gravity force vector of shape ``(6 + NDoF,)``.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.rnea(
            base_transform,
            joint_positions,
            self._zero_base_vel,
            self._zero_joint_vel,
            self.g,
        )

    def get_total_mass(self, length_multiplier: Any, densities: Any) -> ArrayT:
        """Returns the total mass of the robot for the given link parameters.

        Args:
            length_multiplier: Length multipliers of the parametrized links.
            densities: Densities of the parametrized links.

        Returns:
            Scalar total mass of the robot.
        """
        rbd = self._build_rbdalgos(length_multiplier, densities)
        return rbd.get_total_mass()

    def get_original_densities(self) -> list[float]:
        """Returns the nominal densities of the parametrized links from the URDF.

        Returns:
            list[float]: Original densities ordered as ``links_name_list``.

        Raises:
            TypeError: If a configured parametric link is not a ``ParametricLink``.
        """
        densities = []
        model = self.rbdalgos.model
        for name in self.links_name_list:
            link = model.links[name]
            if not isinstance(link, ParametricLink):
                raise TypeError(
                    f"Expected link {name!r} to be a ParametricLink, got {type(link).__name__}"
                )
            densities.append(link.original_density)
        return densities
