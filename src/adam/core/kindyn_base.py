# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, Generic, TypeVar

from adam.core.constants import Representations
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.model import Model, ModelFactory

DEFAULT_GRAVITY: Final = (0.0, 0.0, -9.80665, 0.0, 0.0, 0.0)

OutT = TypeVar("OutT")


class KinDynBase(Generic[OutT]):
    """Floating-base kinematics and dynamics, shared by all backends."""

    def __init__(
        self,
        factory: ModelFactory,
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
    ) -> None:
        self._factory = factory
        self._math = factory.math
        with self._math.preserve_dtype():
            model = Model.build(factory, joints_name_list, root_link)
        self.rbdalgos = RBDAlgorithms(model=model, math=self._math)
        self.g = self._math.as_vector(gravity)

    @classmethod
    def from_urdf(cls, urdfstring: Any, *args, **kwargs):
        """Instantiate from the path or the content of a URDF."""
        return cls(urdfstring, *args, **kwargs)

    @classmethod
    def from_mujoco_model(
        cls, mujoco_model: Any, use_mujoco_actuators: bool = False, *args, **kwargs
    ):
        """Instantiate from a MuJoCo model.

        Args:
            mujoco_model (MjModel): MuJoCo model instance.
            use_mujoco_actuators (bool): If True, ``joints_name_list`` defaults to the joints
                driven by the actuators of the model, in their order, instead of all its
                joints.
        """
        if use_mujoco_actuators:
            from adam.model.mj_factory.mujoco_model import actuated_joint_names

            kwargs.setdefault("joints_name_list", actuated_joint_names(mujoco_model))
        return cls(mujoco_model, *args, **kwargs)

    @classmethod
    def from_usd(
        cls, usd_path: Any, robot_prim_path: str | None = None, *args, **kwargs
    ):
        """Instantiate from an OpenUSD file.

        Args:
            usd_path: Path of a .usd/.usda/.usdc/.usdz file.
            robot_prim_path (str | None): Articulation root of the robot. Needed only if the
                stage contains more than one.
        """
        description = {"usd_path": usd_path, "robot_prim_path": robot_prim_path}
        return cls(description, *args, **kwargs)

    @classmethod
    def from_usd_stage(
        cls, usd_stage: Any, robot_prim_path: str | None = None, *args, **kwargs
    ):
        """Instantiate from an in-memory ``pxr.Usd.Stage``. See :meth:`from_usd`."""
        description = {"usd_stage": usd_stage, "robot_prim_path": robot_prim_path}
        return cls(description, *args, **kwargs)

    @property
    def model(self) -> Model:
        """Robot model."""
        return self.rbdalgos.model

    @property
    def NDoF(self) -> int:
        """Number of actuated joints."""
        return self.model.NDoF

    def _to_native(self, value: Any) -> OutT:
        """Convert a result to the native type of the backend.

        The identity, except for CasADi, which computes on ``cs.ArrayInterface``.
        """
        return value

    def _evaluate(self, method: Callable[..., Any], *args: Any) -> OutT:
        """Evaluate an algorithm in the precision of the model."""
        with self._math.preserve_dtype():
            return self._to_native(method(*args))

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
        with self._math.preserve_dtype():
            self.rbdalgos.model = Model.build(
                self._factory, self.model.actuated_joints, root_link
            )

    def mass_matrix(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Mass Matrix computed with CRBA.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Mass matrix of shape ``(..., 6 + NDoF, 6 + NDoF)``.
        """
        return self._evaluate(
            self.rbdalgos.mass_matrix, base_transform, joint_positions
        )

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
        return self._evaluate(
            self.rbdalgos.centroidal_momentum_matrix, base_transform, joint_positions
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
        return self._evaluate(
            self.rbdalgos.forward_kinematics, frame, base_transform, joint_positions
        )

    def link_poses(self, base_transform: Any, joint_positions: Any) -> dict[str, OutT]:
        """Returns world-to-link transforms for all links in the model.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            dict[str, Any]: Homogeneous transforms keyed by link name.
        """
        with self._math.preserve_dtype():
            poses = self.rbdalgos.link_poses(base_transform, joint_positions)
        return {name: self._to_native(pose) for name, pose in poses.items()}

    def jacobian(self, frame: str, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the floating-base Jacobian relative to ``frame``.

        Args:
            frame (str): Target link or frame name.
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Jacobian matrix of shape ``(..., 6, 6 + NDoF)``.
        """
        return self._evaluate(
            self.rbdalgos.jacobian, frame, base_transform, joint_positions
        )

    def relative_jacobian(self, frame: str, joint_positions: Any) -> OutT:
        """Returns the Jacobian between the root link and ``frame``.

        Args:
            frame (str): Tip link or frame of the chain.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Relative Jacobian matrix of shape ``(..., 6, NDoF)``.
        """
        return self._evaluate(self.rbdalgos.relative_jacobian, frame, joint_positions)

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
        return self._evaluate(
            self.rbdalgos.jacobian_dot,
            frame,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
        )

    def CoM_position(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Center of Mass position.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            3D Center of Mass position vector of shape ``(..., 3)``.
        """
        return self._evaluate(
            self.rbdalgos.CoM_position, base_transform, joint_positions
        )

    def CoM_jacobian(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the Center of Mass Jacobian.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            CoM Jacobian matrix of shape ``(..., 3, 6 + NDoF)``.
        """
        return self._evaluate(
            self.rbdalgos.CoM_jacobian, base_transform, joint_positions
        )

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
        return self._evaluate(
            self.rbdalgos.rnea,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self._math.zeros(6),
            self._math.zeros(self.NDoF),
            self.g,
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
        return self._evaluate(
            self.rbdalgos.rnea,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self._math.zeros(6),
            self._math.zeros(self.NDoF),
            self._math.zeros(6),
        )

    def gravity_term(self, base_transform: Any, joint_positions: Any) -> OutT:
        """Returns the gravity term via reduced RNEA with zero velocity.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).

        Returns:
            Generalized gravity force vector of shape ``(..., 6 + NDoF)``.
        """
        return self._evaluate(
            self.rbdalgos.rnea,
            base_transform,
            joint_positions,
            self._math.zeros(6),
            self._math.zeros(self.NDoF),
            self._math.zeros(6),
            self._math.zeros(self.NDoF),
            self.g,
        )

    def inverse_dynamics(
        self,
        base_transform: Any,
        joint_positions: Any,
        base_velocity: Any,
        joint_velocities: Any,
        base_acceleration: Any,
        joint_accelerations: Any,
        external_wrenches: dict[str, Any] | None = None,
    ) -> OutT:
        """Returns the forces producing the given accelerations, via RNEA.

        It is the inverse of :meth:`aba`, and it is cheaper than evaluating
        ``M(q) nu_dot + h(q, nu)`` from the mass matrix and the bias force.

        Args:
            base_transform: Homogeneous transform from base to world frame.
            joint_positions: Joint positions vector (optionally batched).
            base_velocity: 6D base spatial velocity.
            joint_velocities: Joint velocities vector.
            base_acceleration: Derivative of ``base_velocity``.
            joint_accelerations: Joint accelerations vector.
            external_wrenches (dict[str, Any] | None, optional): External 6D wrenches
                keyed by frame name. Defaults to ``None``.

        Returns:
            Generalized forces ``(base_wrench, joint_torques)`` of shape ``(..., 6 + NDoF)``.
            The base wrench is zero when the accelerations are consistent with the external
            wrenches.
        """
        return self._evaluate(
            self.rbdalgos.rnea,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            base_acceleration,
            joint_accelerations,
            self.g,
            external_wrenches,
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
        return self._evaluate(
            self.rbdalgos.aba,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            joint_torques,
            self.g,
            external_wrenches,
        )

    def get_total_mass(self) -> OutT:
        """Returns the total mass of the robot.

        Returns:
            Scalar total mass of the robot.
        """
        return self._evaluate(self.rbdalgos.get_total_mass)
