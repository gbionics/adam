from __future__ import annotations

import dataclasses
from enum import Enum, auto
from typing import Any, Final

import casadi as cs
import numpy as np
from liecasadi import SE3, SO3

from adam.casadi.computations import KinDynComputations

# Opti parameters must be finite. The solvers consider unbounded a value this large.
_INFINITE_BOUND = 1e20

DEFAULT_SOLVER_SETTINGS: Final = {"expand": True, "ipopt": {"print_level": 0}}


class TargetType(Enum):
    """Type of IK target supported by the solver."""

    POSITION = auto()
    ROTATION = auto()
    POSE = auto()


class FramesConstraint(Enum):
    """Type of constraint for the frames in the IK problem."""

    BALL = auto()  # Ball constraint (position only)
    FIXED = auto()  # Fixed constraint (position + rotation)


class RotationError(Enum):
    """Squared distance between two rotations at an angle ``theta``.

    The two agree for small angles, hence their weights are comparable.
    """

    CHORDAL = auto()  # 2 (1 - cos(theta)): bounded, flat close to 180 degrees
    GEODESIC = auto()  # theta^2: in squared radians, its gradient grows with the angle


@dataclasses.dataclass(frozen=True, slots=True)
class Target:
    """Desired position and rotation of a frame, ``None`` where not constrained."""

    target_type: TargetType
    param_pos: cs.MX | None
    param_rot: cs.MX | None


def _chordal_error(R_a: cs.MX, R_b: cs.MX) -> cs.MX:
    """Chordal distance between two rotations, ``||R_a^T R_b - I||_F^2 / 2``."""
    return 3 - cs.trace(R_a.T @ R_b)


def _geodesic_error(R_a: cs.MX, R_b: cs.MX) -> cs.MX:
    """Squared angle between two rotations, ``||log(R_a^T R_b)||^2``."""
    R = R_a.T @ R_b
    cos = (cs.trace(R) - 1) / 2
    sin_axis = cs.vertcat(R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]) / 2
    # The small constant keeps the square root differentiable at 0 and 180 degrees.
    return cs.atan2(cs.sqrt(cs.sumsqr(sin_axis) + 1e-12), cos) ** 2


_ROTATION_ERRORS = {
    RotationError.CHORDAL: _chordal_error,
    RotationError.GEODESIC: _geodesic_error,
}


class InverseKinematics:
    def __init__(
        self,
        model_path: Any,
        joints_list: list[str],
        joint_limits_active: bool = True,
        solver_settings: dict[str, Any] | None = None,
    ):
        """Initialize the InverseKinematics solver.

        Args:
            model_path (Any): Path/string to a URDF or USD file, a MuJoCo MjModel, or a
                USD stage/dict as accepted by KinDynComputations.
            joints_list (list[str]): List of joint names.
            joint_limits_active (bool, optional): If True, enforces joint limits. Defaults to True.
            solver_settings (dict[str, Any] | None, optional): Settings for the solver. Defaults to
                ``DEFAULT_SOLVER_SETTINGS``, which expand the problem to ``cs.SX``: it is faster to
                solve, but the custom costs and constraints must support it, thus they cannot use a
                ``cs.Callback``.
        """
        self.kd = KinDynComputations(model_path, joints_list)
        self._forward_kinematics_functions: dict[tuple[str, str], cs.Function] = {}
        self.ndof = len(joints_list)
        self.joints_list = joints_list

        # Opti variables --------------------------------------------------
        self.opti = cs.Opti()
        self.base_pos = self.opti.variable(3)  # translation (x,y,z)
        self.base_quat = self.opti.variable(4)  # unit quaternion (x,y,z,w)
        self.joint_pos = self.opti.variable(self.ndof)
        self.base_homogeneous = self.base_transform()
        self.opti.subject_to(cs.sumsqr(self.base_quat) == 1)  # enforce unit quaternion

        self.targets: dict[str, Target] = {}
        self.cost_terms: list[cs.MX] = []
        self._problem_built = False
        self.joint_position_target: cs.MX | None = None
        self.reset()
        self.joint_limits_active = joint_limits_active
        self._joint_limits: tuple[cs.MX, cs.MX] | None = None
        self.set_default_joint_limit_constraints()

        self.opti.solver("ipopt", solver_settings or DEFAULT_SOLVER_SETTINGS)

    def _forward_kinematics_function(self, frame: str) -> cs.Function:
        key = (self.kd.model.tree.root, frame)
        if key not in self._forward_kinematics_functions:
            self._forward_kinematics_functions[key] = self.kd.forward_kinematics_fun(
                frame
            )
        return self._forward_kinematics_functions[key]

    def _frame_pose(self, frame: str) -> tuple[cs.MX, cs.MX]:
        """Symbolic position and rotation of a frame."""
        H = self._forward_kinematics_function(frame)(
            self.base_homogeneous, self.joint_pos
        )
        return H[:3, 3], H[:3, :3]

    def get_opti_variables(self) -> dict[str, cs.MX]:
        """Get the optimization variables of the IK solver.

        Returns:
            dict[str, cs.MX]: Dictionary containing the optimization variables.

            - "base_pos": Position of the base (3D vector).
            - "base_quat": Quaternion representing the base orientation (4D vector with x, y, z, w).
            - "joint_pos": Joint variables (Vector with length equal to the number of non-fixed joints).
            - "base_homogeneous": Homogeneous transformation matrix of the base (4x4 matrix, from position and quaternion).

        """
        return {
            "base_pos": self.base_pos,
            "base_quat": self.base_quat,
            "joint_pos": self.joint_pos,
            "base_homogeneous": self.base_homogeneous,
        }

    def set_solver(self, solver_name: str, solver_settings: dict[str, Any]):
        """Set the solver for the optimization problem.

        Args:
            solver_name (str): The name of the solver to use.
            solver_settings (dict[str, Any]): The settings for the solver.
        """
        self.opti.solver(solver_name, solver_settings)
        self._cached_sol = None

    def get_opti(self) -> cs.Opti:
        """Get the CasADi Opti object for this IK solver. This can be used to add custom constraints or objectives.

        Returns:
            cs.Opti: The CasADi Opti object.
        """
        return self.opti

    def get_kin_dyn_computations(self) -> KinDynComputations:
        """Get the KinDynComputations object used by this IK solver.

        Returns:
            KinDynComputations: The KinDynComputations object.
        """
        return self.kd

    def set_default_joint_limit_constraints(self):
        """Set joint limit constraints if active."""
        if self.joint_limits_active:
            limits = [self.kd.model.joints[name].limit for name in self.joints_list]
            self.set_joint_limits(
                [limit.lower for limit in limits], [limit.upper for limit in limits]
            )

    def set_joint_limits(self, lower_bounds: np.ndarray, upper_bounds: np.ndarray):
        """Set custom joint limits for the optimization problem.

        Args:
            lower_bounds (np.ndarray): Lower bounds for each joint.
            upper_bounds (np.ndarray): Upper bounds for each joint.
        """
        self._ensure_graph_modifiable()
        if len(lower_bounds) != self.ndof or len(upper_bounds) != self.ndof:
            raise ValueError("Bounds must match the number of degrees of freedom")
        for i, bounds in enumerate(zip(lower_bounds, upper_bounds)):
            self._set_joint_bounds(i, *bounds)

    def _set_joint_bounds(self, idx: int, lower: float, upper: float):
        """Replace the bounds of a joint. They are parameters of a single constraint."""
        if self._joint_limits is None:
            lower_bounds = self.opti.parameter(self.ndof)
            upper_bounds = self.opti.parameter(self.ndof)
            self.opti.set_value(lower_bounds, np.full(self.ndof, -_INFINITE_BOUND))
            self.opti.set_value(upper_bounds, np.full(self.ndof, _INFINITE_BOUND))
            self.opti.subject_to(
                self.opti.bounded(lower_bounds, self.joint_pos, upper_bounds)
            )
            self._joint_limits = lower_bounds, upper_bounds
        for bounds, value in zip(self._joint_limits, (lower, upper)):
            value = np.clip(value, -_INFINITE_BOUND, _INFINITE_BOUND)
            self.opti.set_value(bounds[idx], value)

    def set_joint_limit(self, joint_name: str, lower_limit: float, upper_limit: float):
        """Set custom joint limits for a specific joint for the optimization problem.

        Args:
            joint_name (str): The name of the joint to set limits for.
            lower_limit (float): The lower limit for the joint.
            upper_limit (float): The upper limit for the joint.
        """
        self._ensure_graph_modifiable()
        if joint_name not in self.joints_list:
            raise ValueError(f"Joint '{joint_name}' not found in joints list")
        idx = self.joints_list.index(joint_name)
        self._set_joint_bounds(idx, lower_limit, upper_limit)

    def add_target_position(
        self,
        frame: str,
        *,
        as_soft_constraint: bool = True,
        weight: float = 1.0,
    ):
        """Add a target position for the IK solver.

        Args:
            frame (str): The name of the frame to target.
            as_soft_constraint (bool): If False, adds the target as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): The weight of the target, ignored if `as_soft_constraint` is `False`.

        Raises:
            ValueError: If the target frame already exists.
        """
        self.add_target(
            frame,
            TargetType.POSITION,
            as_soft_constraint=as_soft_constraint,
            weight=weight,
        )

    def add_frames_constraint(
        self,
        parent_frame: str,
        child_frame: str,
        constraint_type: FramesConstraint,
        as_soft_constraint: bool = True,
        weight: float = 1e5,
    ):
        """Add a constraint between two frames.

        Args:
            parent_frame (str): The name of the parent frame.
            child_frame (str): The name of the child frame.
            constraint_type (FramesConstraint): Type of constraint to apply.
            as_soft_constraint (bool): If False, adds the constraint as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the constraint in the cost function, ignored if `as_soft_constraint` is `False`.
        """
        self._ensure_graph_modifiable()
        # check that frames are different
        if parent_frame == child_frame:
            raise ValueError("Parent and child frames must be different")
        p_parent, R_parent = self._frame_pose(parent_frame)
        p_child, R_child = self._frame_pose(child_frame)
        is_fixed = constraint_type is FramesConstraint.FIXED

        if not as_soft_constraint:
            self.opti.subject_to(p_child == p_parent)
            if is_fixed:
                self.opti.subject_to(R_child == R_parent)
            return

        error = cs.sumsqr(p_child - p_parent)
        if is_fixed:
            error += _chordal_error(R_parent, R_child)
        # The small slack helps the numerical stability.
        slack = self.opti.variable(1)
        self.opti.subject_to(error <= slack)
        self.opti.subject_to(self.opti.bounded(0, slack, 1e-3))
        self.cost_terms.append(cs.sumsqr(slack) * weight)

    def add_ball_constraint(
        self,
        parent_frame: str,
        child_frame: str,
        as_soft_constraint: bool = True,
        weight: float = 1e5,
    ):
        """Add a ball constraint between two frames.

        Args:
            parent_frame (str): The name of the parent frame.
            child_frame (str): The name of the child frame.
            as_soft_constraint (bool): If False, adds the constraint as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the constraint in the cost function, ignored if `as_soft_constraint` is `False`
        """
        self.add_frames_constraint(
            parent_frame, child_frame, FramesConstraint.BALL, as_soft_constraint, weight
        )

    def add_fixed_constraint(
        self,
        parent_frame: str,
        child_frame: str,
        as_soft_constraint: bool = True,
        weight: float = 1e5,
    ):
        """Add a fixed constraint between two frames.

        Args:
            parent_frame (str): The name of the parent frame.
            child_frame (str): The name of the child frame.
            as_soft_constraint (bool): If False, adds the constraint as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the constraint in the cost function, ignored if `as_soft_constraint` is `False`
        """
        self.add_frames_constraint(
            parent_frame,
            child_frame,
            FramesConstraint.FIXED,
            as_soft_constraint,
            weight,
        )

    def add_min_distance_constraint(self, frames_list: list[str], distance: float):
        """Add a distance constraint between frames.

        Args:
            frames_list (list[str]): List of frame names to apply the distance constraint.
            distance (float): Minimum distance between consecutive frames.
        """
        self._ensure_graph_modifiable()
        if len(frames_list) < 2:
            raise ValueError("At least two frames are required for distance constraint")
        positions = [self._frame_pose(frame)[0] for frame in frames_list]
        for p_i, p_j in zip(positions, positions[1:]):
            self.opti.subject_to(cs.sumsqr(p_i - p_j) >= distance**2)

    def add_target_orientation(
        self,
        frame: str,
        *,
        as_soft_constraint: bool = True,
        weight: float = 1.0,
        rotation_error: RotationError = RotationError.CHORDAL,
    ):
        """Add an orientation target for a frame.

        Args:
            frame (str): The name of the frame to target.
            as_soft_constraint (bool): If False, adds the target as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the target in the cost function, ignored if `as_soft_constraint` is `False`.
            rotation_error (RotationError): Measure of the rotation error, chordal by default. Hard constraints do not depend on it.

        Raises:
            ValueError: If the target frame already exists.
        """
        self.add_target(
            frame,
            TargetType.ROTATION,
            as_soft_constraint=as_soft_constraint,
            weight=weight,
            rotation_error=rotation_error,
        )

    def add_target_pose(
        self,
        frame: str,
        *,
        as_soft_constraint: bool = True,
        weight: float = 1.0,
        rotation_weight: float | None = None,
        rotation_error: RotationError = RotationError.CHORDAL,
    ):
        """Add a pose target for a frame.

        Args:
            frame (str): The name of the frame to target.
            as_soft_constraint (bool): If False, adds the target as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the target in the cost function, ignored if `as_soft_constraint` is `False`.
            rotation_weight (float | None): Weight of the rotation error, in place of `weight`. Defaults to `weight`.
            rotation_error (RotationError): Measure of the rotation error, chordal by default. Hard constraints do not depend on it.

        Raises:
            ValueError: If the target frame already exists.
        """
        self.add_target(
            frame,
            TargetType.POSE,
            as_soft_constraint=as_soft_constraint,
            weight=weight,
            rotation_weight=rotation_weight,
            rotation_error=rotation_error,
        )

    def add_target(
        self,
        frame: str,
        target_type: TargetType,
        *,
        as_soft_constraint: bool = True,
        weight: float = 1.0,
        rotation_weight: float | None = None,
        rotation_error: RotationError = RotationError.CHORDAL,
    ):
        """Add a target for a frame.

        Args:
            frame (str): The name of the frame to target.
            target_type (TargetType): The type of target (position, rotation, or pose).
            as_soft_constraint (bool): If False, adds the target as a hard constraint. If True, adds it as a soft constraint (cost term).
            weight (float): Weight for the target in the cost function, ignored if `as_soft_constraint` is `False`.
            rotation_weight (float | None): Weight of the rotation error, in place of `weight`. Defaults to `weight`.
            rotation_error (RotationError): Measure of the rotation error, chordal by default. Hard constraints do not depend on it.
        """
        self._ensure_graph_modifiable()
        if frame in self.targets:
            raise ValueError(f"Target '{frame}' already exists")

        position, rotation = self._frame_pose(frame)
        param_pos = param_rot = None
        cost = 0
        if rotation_weight is None:
            rotation_weight = weight
        if target_type in (TargetType.POSITION, TargetType.POSE):
            param_pos = self.opti.parameter(3)
            self.opti.set_value(param_pos, np.zeros(3))
            cost += weight * cs.sumsqr(position - param_pos)
            if not as_soft_constraint:
                self.opti.subject_to(position == param_pos)
        if target_type in (TargetType.ROTATION, TargetType.POSE):
            param_rot = self.opti.parameter(3, 3)
            self.opti.set_value(param_rot, np.eye(3))
            error = _ROTATION_ERRORS[rotation_error](param_rot, rotation)
            cost += rotation_weight * error
            if not as_soft_constraint:
                self.opti.subject_to(_chordal_error(param_rot, rotation) == 0)
        if as_soft_constraint:
            self.cost_terms.append(cost)
        self.targets[frame] = Target(target_type, param_pos, param_rot)

    def add_joint_regularization(self, weight: float = 1e-3):
        """Add a regularization term to the cost function to minimize joint movement.

        Args:
            weight (float): Weight for the regularization term.
        """
        self._ensure_graph_modifiable()
        if self.joint_position_target is None:  # Shared by all the terms.
            self.joint_position_target = self.opti.parameter(self.ndof)
            self.opti.set_value(self.joint_position_target, np.zeros(self.ndof))
        self.cost_terms.append(
            weight * cs.sumsqr(self.joint_pos - self.joint_position_target)
        )

    def update_target_position(self, frame: str, position: np.ndarray):
        """Update the target position for a frame.

        Args:
            frame (str): The name of the frame to update.
            position (np.ndarray): The new target position.
        """
        self._check_target_type(frame, TargetType.POSITION)
        self.opti.set_value(self.targets[frame].param_pos, position)

    def update_target_orientation(self, frame: str, rotation: np.ndarray):
        """Update the target orientation for a frame.

        Args:
            frame (str): The name of the frame to update.
            rotation (np.ndarray): The new target rotation.
        """
        self._check_target_type(frame, TargetType.ROTATION)
        self.opti.set_value(self.targets[frame].param_rot, rotation)

    def update_target_pose(
        self, frame: str, position: np.ndarray, rotation: np.ndarray
    ):
        """Update the target pose for a frame.

        Args:
            frame (str): The name of the frame to update.
            position (np.ndarray): The new target position.
            rotation (np.ndarray): The new target rotation.
        """
        self._check_target_type(frame, TargetType.POSE)
        self.opti.set_value(self.targets[frame].param_pos, position)
        self.opti.set_value(self.targets[frame].param_rot, rotation)

    def update_target(
        self, frame: str, target: np.ndarray | tuple[np.ndarray, np.ndarray]
    ):
        """Update the target for a frame.

        Args:
            frame (str): The name of the frame to update.
            target (np.ndarray | tuple[np.ndarray, np.ndarray]): The new target position, rotation, or pose.

        Raises:
            KeyError: If the frame is not a target.
        """
        match self.targets[frame].target_type:
            case TargetType.POSITION:
                self.update_target_position(frame, target)
            case TargetType.ROTATION:
                self.update_target_orientation(frame, target)
            case TargetType.POSE:
                self.update_target_pose(frame, *target)

    def update_joint_regularization(self, joint_values: np.ndarray | None):
        """Update the joint regularization target, initially zero.

        Args:
            joint_values (np.ndarray | None): The new joint values to regularize towards.
                ``None`` selects the last solution, or zero before the first one.
        """
        if joint_values is None:
            solution = self._cached_sol
            joint_values = solution.value(self.joint_pos) if solution else 0.0
        self.opti.set_value(self.joint_position_target, joint_values)

    def set_initial_guess(self, base_transform: np.ndarray, joint_values: np.ndarray):
        """Set the initial guess for the optimization problem.

        Args:
            base_transform (np.ndarray): 4x4 transformation matrix for the floating base.
            joint_values (np.ndarray): Initial joint values for the robot.
        """
        pos, rot = base_transform[:3, 3], base_transform[:3, :3]
        quat = SO3.from_matrix(rot).as_quat().coeffs()  # (x,y,z,w)
        self.opti.set_initial(self.base_pos, pos)
        self.opti.set_initial(self.base_quat, quat)
        self.opti.set_initial(self.joint_pos, joint_values)
        self._warm_start = False

    def reset(self):
        """Forget the last solution and restore the default initial guess.

        The default guess is the base at the origin with zero joint positions. Targets,
        costs, constraints and joint limits are kept, so that the same problem can be used
        on unrelated motions.
        """
        self._cached_sol = None
        self._warm_start = False
        self.opti.set_initial(self.base_pos, [0, 0, 0])
        self.opti.set_initial(self.base_quat, [0, 0, 0, 1])
        self.opti.set_initial(self.joint_pos, np.zeros(self.ndof))

    def solve(self):
        """Solve the optimization problem.

        The solution is the initial guess of the next call, unless
        :meth:`set_initial_guess` provides another one.
        """
        if not self._problem_built:
            self._finalize_problem()
        if self._cached_sol is not None and self._warm_start:
            for variable in (self.base_pos, self.base_quat, self.joint_pos):
                self.opti.set_initial(variable, self._cached_sol.value(variable))
        self._cached_sol = self.opti.solve()
        self._warm_start = True

    def get_solution(self):
        """Get the solution of the optimization problem.

        Raises:
            RuntimeError: If the optimization problem has not been solved yet.

        Returns:
            Tuple[np.ndarray, np.ndarray]: The 4x4 transformation matrix and joint values.
        """
        if self._cached_sol is None:
            raise RuntimeError("No solution yet - call solve() first")
        pos = self._cached_sol.value(self.base_pos)
        quat = self._cached_sol.value(self.base_quat)
        joints = self._cached_sol.value(self.joint_pos)
        H = SE3.from_position_quaternion(pos, quat).as_matrix()  # 4x4 numpy
        return np.array(H), np.reshape(joints, self.ndof)

    def base_transform(self):
        """Symbolic 4x4 transform of the floating base."""
        return SE3.from_position_quaternion(self.base_pos, self.base_quat).as_matrix()

    def _ensure_graph_modifiable(self):
        if self._problem_built:
            raise RuntimeError(
                "Cannot add new targets after the problem has been assembled (first solve())."
            )

    def _finalize_problem(self):
        """Finalize the optimization problem.

        Raises:
            RuntimeError: If there is nothing to minimize.
        """
        if not self.cost_terms:
            raise RuntimeError(
                "No targets added to the problem. Please add at least one target."
            )
        self.opti.minimize(sum(self.cost_terms))
        self._problem_built = True

    def _check_target_type(self, frame: str, expected: TargetType):
        """Check the target type for a given frame.

        Args:
            frame (str): The name of the frame to check.
            expected (TargetType): The expected target type.

        Raises:
            ValueError: If the target type does not match the expected type.
        """
        if self.targets[frame].target_type is not expected:
            raise ValueError(f"Target '{frame}' is not of type {expected.name}")

    def add_cost(self, cost: cs.MX):
        """Add a custom cost term to the optimization problem.

        No cost terms can be added after the first call to `solve()`.

        Args:
            cost (cs.MX): The cost term to add.
        """
        self._ensure_graph_modifiable()
        self.cost_terms.append(cost)
