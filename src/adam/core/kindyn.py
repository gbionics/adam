# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

from adam.core.constants import Representations
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.core.tensor_dynamics import TensorDynamics
from adam.core.tables import build_tables
from adam.core.tensor_validation import validate_joint_model
from adam.model import Model, build_model_factory
from adam.model.kindyn_mixin import KinDynFactoryMixin

DEFAULT_GRAVITY = (0.0, 0.0, -9.80665, 0.0, 0.0, 0.0)


class KinDynBase(KinDynFactoryMixin):
    """Backend-agnostic kinematics and dynamics of a floating-base robot.

    The backend subclasses only provide the spatial math (used to parse the model) and the
    array ops. All quantities accept arbitrary leading batch dimensions and are
    differentiable with the backend's autodiff.

    Methods that depend on the frame velocity representation take an optional
    ``representation`` argument that defaults to the one set with
    :meth:`set_frame_velocity_representation`. The default is read when the call is made, so
    ``jax.jit`` captures it at trace time: pass ``representation`` explicitly (and mark it
    static) if you switch it after compiling.

    Attributes:
        NDoF: number of actuated joints.
        g: gravity as a spatial acceleration.
        rbdalgos: reference (non-batched-optimized) algorithms, used for ``jacobian_dot``.
    """

    def __init__(
        self,
        description: Any,
        joints_name_list: list[str] | None,
        root_link: str | None,
        gravity,
        math,
        ops,
    ) -> None:
        self._ops = ops
        self._factory = build_model_factory(description=description, math=math)
        model = Model.build(
            factory=self._factory,
            joints_name_list=joints_name_list,
            root_link=root_link,
        )
        self.rbdalgos = RBDAlgorithms(model=model, math=math)
        self._joints_name_list = model.actuated_joints
        self._representation = Representations.MIXED_REPRESENTATION
        self.g = ops.asarray(gravity)
        self._build_engine(model)

    def _build_engine(self, model: Model) -> None:
        tables = build_tables(model)
        validate_joint_model(model, tables)
        self._engine = TensorDynamics(model, self._ops, tables)
        self.NDoF = model.NDoF

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the default representation of the velocity of the frames

        Args:
            representation (Representations): The representation of the velocity
        """
        self._representation = representation
        self.rbdalgos.set_frame_velocity_representation(representation)

    def set_root_link(self, root_link: str) -> None:
        """Changes the floating base of the robot model.

        Args:
            root_link (str): name of the link to use as the new floating base.
        """
        model = Model.build(
            factory=self._factory,
            joints_name_list=self._joints_name_list,
            root_link=root_link,
        )
        self.rbdalgos.set_root_link(model)
        self._build_engine(model)

    def _rep(self, representation: Representations | None) -> Representations:
        return self._representation if representation is None else representation

    def mass_matrix(
        self, base_transform, joint_positions, representation=None
    ):
        """Returns the Mass Matrix computed with the CRBA

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            representation (Representations, optional): overrides the default representation

        Returns:
            M: Mass Matrix
        """
        return self._engine.mass_matrix(
            base_transform, joint_positions, self._rep(representation)
        )

    def centroidal_momentum_matrix(
        self, base_transform, joint_positions, representation=None
    ):
        """Returns the Centroidal Momentum Matrix

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joint positions
            representation (Representations, optional): overrides the default representation

        Returns:
            Jcc: Centroidal Momentum matrix
        """
        return self._engine.centroidal_momentum_matrix(
            base_transform, joint_positions, self._rep(representation)
        )

    def forward_kinematics(self, frame: str, base_transform, joint_positions):
        """Computes the forward kinematics relative to the specified frame

        Args:
            frame (str): The frame to which the fk will be computed
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position

        Returns:
            H: The fk represented as Homogenous transformation matrix
        """
        return self._engine.forward_kinematics(frame, base_transform, joint_positions)

    def link_poses(self, base_transform, joint_positions) -> dict:
        """Return root-to-link transforms for the whole model.

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position

        Returns:
            dict: link names mapped to their poses as homogenous transformation matrices
        """
        return self._engine.link_poses(base_transform, joint_positions)

    def jacobian(
        self, frame: str, base_transform, joint_positions, representation=None
    ):
        """Returns the Jacobian relative to the specified frame

        Args:
            frame (str): The frame to which the jacobian will be computed
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            representation (Representations, optional): overrides the default representation

        Returns:
            J_tot: The Jacobian relative to the frame
        """
        return self._engine.jacobian(
            frame, base_transform, joint_positions, self._rep(representation)
        )

    def relative_jacobian(self, frame: str, joint_positions, representation=None):
        """Returns the Jacobian between the root link and a specified frame

        Args:
            frame (str): The tip of the chain
            joint_positions: The joints position
            representation (Representations, optional): overrides the default representation

        Returns:
            J: The Jacobian between the root and the frame
        """
        return self._engine.relative_jacobian(
            frame, joint_positions, self._rep(representation)
        )

    def jacobian_dot(
        self,
        frame: str,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        representation=None,
    ):
        """Returns the Jacobian derivative relative to the specified frame

        Args:
            frame (str): The frame to which the jacobian will be computed
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            base_velocity: The base velocity
            joint_velocities: The joint velocities
            representation (Representations, optional): overrides the default representation

        Returns:
            Jdot: The Jacobian derivative relative to the frame
        """
        with self._ops.precision():
            return self.rbdalgos.jacobian_dot(
                frame,
                base_transform,
                joint_positions,
                base_velocity,
                joint_velocities,
                self._rep(representation),
            ).array

    def CoM_position(self, base_transform, joint_positions):
        """Returns the CoM position

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position

        Returns:
            CoM: The CoM position
        """
        return self._engine.CoM_position(base_transform, joint_positions)

    def CoM_jacobian(self, base_transform, joint_positions, representation=None):
        """Returns the CoM Jacobian

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            representation (Representations, optional): overrides the default representation

        Returns:
            Jcom: The CoM Jacobian
        """
        return self._engine.CoM_jacobian(
            base_transform, joint_positions, self._rep(representation)
        )

    def bias_force(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        representation=None,
    ):
        """Returns the bias force of the floating-base dynamics equation,
        using a reduced RNEA (no acceleration and external forces)

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            base_velocity: The base velocity
            joint_velocities: The joint velocities
            representation (Representations, optional): overrides the default representation

        Returns:
            h: the bias force
        """
        return self._engine.rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self.g,
            self._rep(representation),
        )

    def coriolis_term(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        representation=None,
    ):
        """Returns the coriolis term of the floating-base dynamics equation,
        using a reduced RNEA (no acceleration and external forces)

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            base_velocity: The base velocity
            joint_velocities: The joint velocities
            representation (Representations, optional): overrides the default representation

        Returns:
            C: the Coriolis term
        """
        return self._engine.rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self._ops.zeros((6,)),
            self._rep(representation),
        )

    def gravity_term(self, base_transform, joint_positions, representation=None):
        """Returns the gravity term of the floating-base dynamics equation,
        using a reduced RNEA (no acceleration and external forces)

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            representation (Representations, optional): overrides the default representation

        Returns:
            G: the gravity term
        """
        return self._engine.rnea(
            base_transform,
            joint_positions,
            self._ops.zeros((6,)),
            self._ops.zeros((self.NDoF,)),
            self.g,
            self._rep(representation),
        )

    def get_total_mass(self) -> float:
        """Returns the total mass of the robot

        Returns:
            mass: The total mass
        """
        return self.rbdalgos.get_total_mass()

    def aba(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        joint_torques,
        external_wrenches: dict | None = None,
        representation=None,
        check_singular: bool | None = None,
    ):
        """Featherstone Articulated-Body Algorithm (floating base, O(n)).

        Args:
            base_transform: The homogenous transform from base to world frame
            joint_positions: The joints position
            base_velocity: The base velocity
            joint_velocities: The joint velocities
            joint_torques: The joint torques
            external_wrenches (dict, optional): wrenches applied to the robot, by frame name.
            representation (Representations, optional): overrides the default representation
            check_singular (bool, optional): raise ``LinAlgError`` when a joint has zero
                articulated inertia. Needs concrete values (not traceable, forces a host sync
                on GPU), so it defaults to True on NumPy only. Without it the result is
                inf/NaN, as in any reciprocal.

        Returns:
            The base acceleration and the joint accelerations
        """
        return self._engine.aba(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            joint_torques,
            self.g,
            self._rep(representation),
            external_wrenches,
            check_singular,
        )
