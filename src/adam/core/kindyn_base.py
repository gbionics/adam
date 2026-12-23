# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any, Final, Generic, TypeVar

from adam.core.constants import Representations
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.core.spatial_math import SpatialMath
from adam.model import Model, build_model_factory
from adam.model.kindyn_mixin import KinDynFactoryMixin

DEFAULT_GRAVITY: Final[tuple[float, ...]] = (0.0, 0.0, -9.80665, 0.0, 0.0, 0.0)

OutT = TypeVar("OutT")


class KinDynBase(KinDynFactoryMixin, Generic[OutT]):
    """Shared base class for floating-base kinematics and dynamics computations."""

    def __init__(
        self,
        urdfstring: Any,
        math: SpatialMath[Any],
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
        gravity: Any = None,
    ) -> None:
        factory = build_model_factory(description=urdfstring, math=math)
        model = Model.build(
            factory=factory,
            joints_name_list=joints_name_list,
            root_link=root_link,
        )
        self.rbdalgos: RBDAlgorithms[Any] = RBDAlgorithms(model=model, math=math)
        self._factory = factory
        self._joints_name_list = model.actuated_joints
        self.NDoF = model.NDoF
        self._math = math
        self.g = math.ops.as_vector(DEFAULT_GRAVITY if gravity is None else gravity)
        self._zero_gravity = math.zeros(6)
        self._zero_base_vel = math.zeros(6)
        self._zero_joint_vel = math.zeros(self.NDoF)

    def _unwrap(self, value: Any) -> OutT:
        return value

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames.

        Args:
            representation (Representations): Velocity representation to use.
        """
        self.rbdalgos.set_frame_velocity_representation(representation)

    def set_root_link(self, root_link: str) -> None:
        """Changes the floating base of the robot model.

        Args:
            root_link (str): Name of the link to use as the new floating base.
        """
        model = Model.build(
            factory=self._factory,
            joints_name_list=self._joints_name_list,
            root_link=root_link,
        )
        self.rbdalgos.set_root_link(model)
        self.NDoF = model.NDoF
        self._zero_joint_vel = self._math.zeros(self.NDoF)

    def mass_matrix(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Mass Matrix computed with CRBA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Mass matrix of shape ``(..., 6 + NDoF, 6 + NDoF)``.
        """
        return self._unwrap(self.rbdalgos.mass_matrix(base_transform, joint_positions))

    def centroidal_momentum_matrix(
        self, base_transform: Any, joint_positions: Any
    ) -> OutT:
        """Returns the Centroidal Momentum Matrix computed with CRBA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Centroidal momentum matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.centroidal_momentum_matrix(base_transform, joint_positions)
        )

    def forward_kinematics(
        self, frame: str, base_transform: Any, joint_positions: Any
    ) -> OutT:
        """Computes the forward kinematics relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Homogeneous transform from ``frame`` to world frame of shape ``(..., 4, 4)``.
        """
        return self._unwrap(
            self.rbdalgos.forward_kinematics(frame, base_transform, joint_positions)
        )

    def link_poses(self, base_transform: Any, joint_positions: Any) -> dict[str, OutT]:
        """Returns world-to-link transforms for all links in the model.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            dict[str, Any]: Homogeneous transforms keyed by link name.
        """
        return {
            name: self._unwrap(transform)
            for name, transform in self.rbdalgos.link_poses(
                base_transform, joint_positions
            ).items()
        }

    def jacobian(self, frame: str, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the floating-base Jacobian relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Jacobian matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.jacobian(frame, base_transform, joint_positions)
        )

    def relative_jacobian(self, frame: str, joint_positions: Any) -> OutT:
        """Returns the Jacobian between the root link and ``frame``.

        Args:
            frame (str): Tip link or frame of the chain.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Relative Jacobian matrix of shape ``(..., 6, NDoF)``.
        """
        return self._unwrap(self.rbdalgos.relative_jacobian(frame, joint_positions))

    def jacobian_dot(
        self,
        frame: str,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
    ) -> OutT:
        """Returns the Jacobian time derivative relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.

        Returns:
            Time derivative of the Jacobian of shape ``(..., 6, 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.jacobian_dot(
                frame, base_transform, joint_positions, base_velocity, joint_velocities
            )
        )

    def CoM_position(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Center of Mass position.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            3D Center of Mass position vector of shape ``(..., 3)``.
        """
        return self._unwrap(self.rbdalgos.CoM_position(base_transform, joint_positions))

    def CoM_jacobian(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Center of Mass Jacobian.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            CoM Jacobian matrix of shape ``(..., 3, 6 + NDoF)``.
        """
        return self._unwrap(self.rbdalgos.CoM_jacobian(base_transform, joint_positions))

    def bias_force(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
    ) -> OutT:
        """Returns the bias force ``h = C(q, qdot)qdot + g(q)`` via reduced RNEA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.

        Returns:
            Generalized bias force vector of shape ``(..., 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.rnea(
                base_transform,
                joint_positions,
                base_velocity,
                joint_velocities,
                self.g,
            )
        )

    def coriolis_term(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
    ) -> OutT:
        """Returns the Coriolis/centrifugal term via reduced RNEA with zero gravity.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.

        Returns:
            Generalized Coriolis force vector of shape ``(..., 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.rnea(
                base_transform,
                joint_positions,
                base_velocity,
                joint_velocities,
                self._zero_gravity,
            )
        )

    def gravity_term(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the gravity term via reduced RNEA with zero velocity.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Generalized gravity force vector of shape ``(..., 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.rnea(
                base_transform,
                joint_positions,
                self._zero_base_vel,
                self._zero_joint_vel,
                self.g,
            )
        )

    def aba(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        joint_torques: Any,
        external_wrenches: dict[str, Any] | None = None,
    ) -> OutT:
        """Featherstone Articulated-Body Algorithm for floating-base forward dynamics.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.
            joint_torques: Joint torque/force vector.
            external_wrenches (dict[str, Any] | None, optional): External 6D wrenches
                keyed by frame name. Defaults to ``None``.

        Returns:
            Generalized accelerations ``(base_acc, joint_qdd)`` of shape ``(..., 6 + NDoF)``.
        """
        return self._unwrap(
            self.rbdalgos.aba(
                base_transform,
                joint_positions,
                base_velocity,
                joint_velocities,
                joint_torques,
                self.g,
                external_wrenches,
            )
        )

    def get_total_mass(self) -> OutT:
        """Returns the total mass of the robot.

        Returns:
            Scalar total mass of the robot.
        """
        return self._unwrap(self.rbdalgos.get_total_mass())
