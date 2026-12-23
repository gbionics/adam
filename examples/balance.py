"""
Balance: push a humanoid and watch it recover, or fall.

A controller based on ADAM computes the joint torques 500 times per second, and MuJoCo
simulates the robot and its contacts with the ground. The controller does not know about the
pushes: it only sees their effect on the state of the robot.

Controller
----------
At each instant a quadratic program (QP) finds the accelerations ν̇ = (v̇_B, s̈) and the
wrenches f_k = (force, moment) of the two feet. The desired behavior of the center of mass
c, of the angular momentum L and of the posture s is

    c̈* = K_c (c₀ - c) - D_c ċ,     L̇* = - K_L L,     s̈* = K_s (s₀ - s) - D_s ṡ

and the wrenches give the first two, with p_k the position of the feet:

    c̈ = Σ force_k / m + g,         L̇ = Σ (p_k - c) × force_k + moment_k

The QP is

    min   ‖c̈ - c̈*‖² + ‖(L̇ - L̇*) / m‖² + 2e-3 ‖s̈ - s̈*‖² + regularization

    s.t.  RNEA(q, ν, ν̇, f) = [0; τ]                    inverse dynamics
          J_k ν̇ + J̇_k ν = - K_f J_k ν                  still feet
          |fx|, |fy| ≤ μ fz                            friction
          |mx| ≤ l_y fz,  |my| ≤ l_x fz                center of pressure in the feet
          |τ| ≤ τ_max,  joint limits

When the push is weak the ankles are enough. When the center of pressure reaches the border
of the feet, the only way to pull back the center of mass is to generate angular momentum,
and the robot bends its torso and swings its arms. It cannot make a step: too strong a push
makes it fall.

Usage
-----
    python3 examples/balance.py

Then open the printed URL and use the buttons to push the robot.

Dependencies
------------
pip install adam-robotics[casadi,mujoco,visualization]
"""

from __future__ import annotations

import argparse
import time

import casadi as cs
import mujoco
import numpy as np
from humanoid import humanoid_urdf
from scipy.spatial.transform import Rotation

from adam import Representations
from adam.casadi import KinDynComputations
from adam.numpy import KinDynComputations as NumpyKinDynComputations
from adam.visualization import Visualizer

FEET = ["l_sole", "r_sole"]
FOOT_HALF_SIZE = [0.105, 0.04, 0.015]
STANDING = {
    "hip_pitch": 0.3,
    "knee": 0.6,
    "ankle_pitch": -0.3,
    "shoulder_roll": 0.25,
    "elbow": 0.4,
}
MAX_TORQUE = {
    "torso": 120.0,
    "hip_pitch": 120.0,
    "hip_roll": 100.0,
    "hip_yaw": 60.0,
    "knee": 150.0,
    "ankle_pitch": 60.0,
    "ankle_roll": 40.0,
    "shoulder": 40.0,
    "elbow": 30.0,
}

COM_GAINS = (60.0, 20.0)
MOMENTUM_GAIN = 5.0
POSTURE_GAINS = (60.0, 12.0)
FOOT_GAIN = 20.0
# Bounds of fx, fy, mx, my and mz as fractions of fz, a bit smaller than the real ones.
WRENCH_BOUNDS = [0.5, 0.5, 0.035, 0.095, 0.03]
LIMIT_HORIZON = 0.1  # the joints must not reach their limits within this time
MAX_BRAKING = 300.0
GRAVITY = 9.80665

FRICTION = 0.8
SIMULATION_STEP = 1e-3
CONTROL_STEP = 2e-3
PUSH_DURATION = 0.1
FALLEN_HEIGHT = 0.35
DIRECTIONS = {
    "forwards": (1.0, 0.0),
    "backwards": (-1.0, 0.0),
    "to its left": (0.0, 1.0),
    "to its right": (0.0, -1.0),
}


def by_name(joints: list[str], values: dict[str, float]) -> np.ndarray:
    """Values of the joints whose name contains the given keys, zero for the others."""
    return np.array(
        [next((v for key, v in values.items() if key in j), 0.0) for j in joints]
    )


class Controller:
    """Joint torques keeping the robot in balance, from the solution of a QP."""

    def __init__(self) -> None:
        kin_dyn = KinDynComputations(humanoid_urdf())
        kin_dyn.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)
        self.joints = kin_dyn.model.actuated_joints
        self.standing = by_name(self.joints, STANDING)
        self.max_torque = by_name(self.joints, MAX_TORQUE)
        ndof = len(self.joints)
        limits = [kin_dyn.model.joints[joint].limit for joint in self.joints]
        lower = np.array([limit.lower for limit in limits])
        upper = np.array([limit.upper for limit in limits])
        mass = float(kin_dyn.get_total_mass())

        H, s = cs.SX.sym("H", 4, 4), cs.SX.sym("s", ndof)
        nu, com_reference = cs.SX.sym("nu", 6 + ndof), cs.SX.sym("com_reference", 3)
        nu_dot, wrenches = cs.SX.sym("nu_dot", 6 + ndof), cs.SX.sym("wrenches", 12)
        unknowns = cs.vertcat(nu_dot, wrenches)
        foot_wrenches = dict(zip(FEET, cs.vertsplit(wrenches, 6)))

        # c̈ = Σ force_k / m + g,  L̇ = Σ (p_k - c) × force_k + moment_k
        com = kin_dyn.CoM_position(H, s)
        momentum = kin_dyn.centroidal_momentum_matrix(H, s) @ nu
        com_velocity, angular_momentum = momentum[:3] / mass, momentum[3:]
        com_acceleration = cs.SX([0.0, 0.0, -GRAVITY])
        momentum_rate = cs.SX.zeros(3)
        for foot, wrench in foot_wrenches.items():
            arm = kin_dyn.forward_kinematics(foot, H, s)[:3, 3] - com
            com_acceleration += wrench[:3] / mass
            momentum_rate += cs.cross(arm, wrench[:3]) + wrench[3:]

        # RNEA(q, ν, ν̇, f) = [0; τ]
        forces = kin_dyn.inverse_dynamics(
            H, s, nu[:6], nu[6:], nu_dot[:6], nu_dot[6:], foot_wrenches
        )
        torques = forces[6:]

        k_com, d_com = COM_GAINS
        k_posture, d_posture = POSTURE_GAINS
        com_task = k_com * (com_reference - com) - d_com * com_velocity
        posture_task = k_posture * (self.standing - s) - d_posture * nu[6:]
        cost = (
            cs.sumsqr(com_acceleration - com_task)
            + cs.sumsqr((momentum_rate + MOMENTUM_GAIN * angular_momentum) / mass)
            + 2e-3 * cs.sumsqr(nu_dot[6:] - posture_task)
            + 1e-4 * cs.sumsqr(nu_dot[:6])
            + 1e-5 * cs.sumsqr(wrenches)
            + 1e-5 * cs.sumsqr(torques)
        )

        constraints, lower_bounds, upper_bounds = [], [], []

        def bound(low, expression, high):
            constraints.append(expression)
            lower_bounds.append(cs.DM.ones(expression.shape) * low)
            upper_bounds.append(cs.DM.ones(expression.shape) * high)

        bound(0.0, forces[:6], 0.0)
        bound(-1.0, torques / self.max_torque, 1.0)
        # s + T ṡ + ½ T² s̈ inside the limits, with a bounded braking
        reached = s + LIMIT_HORIZON * nu[6:]
        largest = cs.fmax(2 * (upper - reached) / LIMIT_HORIZON**2, -MAX_BRAKING)
        smallest = cs.fmin(2 * (lower - reached) / LIMIT_HORIZON**2, MAX_BRAKING)
        bound(-cs.inf, nu_dot[6:] - largest, 0.0)
        bound(0.0, nu_dot[6:] - smallest, cs.inf)
        for foot, wrench in foot_wrenches.items():
            # J ν̇ + J̇ ν = - K_f J ν
            jacobian = kin_dyn.jacobian(foot, H, s)
            jacobian_dot = kin_dyn.jacobian_dot(foot, H, s, nu[:6], nu[6:])
            drift = jacobian_dot @ nu + FOOT_GAIN * jacobian @ nu
            bound(0.0, jacobian @ nu_dot + drift, 0.0)
            normal, others = wrench[2], wrench[[0, 1, 3, 4, 5]]
            bound(1.0, normal, 2000.0)
            bound(0.0, cs.DM(WRENCH_BOUNDS) * normal - others, cs.inf)
            bound(0.0, cs.DM(WRENCH_BOUNDS) * normal + others, cs.inf)

        # ½ xᵀ P x + gᵀ x,  l ≤ A x + b ≤ u
        constraint = cs.vertcat(*constraints)
        self.lower_bounds = cs.vertcat(*lower_bounds)
        self.upper_bounds = cs.vertcat(*upper_bounds)
        P, gradient = cs.hessian(cost, unknowns)
        A = cs.jacobian(constraint, unknowns)
        g, b = (
            cs.substitute(expression, unknowns, cs.SX.zeros(unknowns.shape))
            for expression in (gradient, constraint)
        )
        self.qp = cs.Function("qp", [H, s, nu, com_reference], [P, g, A, b])
        self.torques = cs.Function("torques", [H, s, nu, unknowns], [torques])
        self.solver = cs.conic(
            "solver",
            "daqp",
            {"h": P.sparsity(), "a": A.sparsity()},
            {"error_on_fail": False},
        )
        self.feet = cs.Function(
            "feet",
            [H, s],
            [kin_dyn.forward_kinematics(foot, H, s)[:3, 3] for foot in FEET],
        )
        self.com = cs.Function("com", [H, s], [com])

    def __call__(
        self, H: np.ndarray, s: np.ndarray, nu: np.ndarray, com_reference: np.ndarray
    ) -> np.ndarray:
        P, g, A, b = self.qp(H, s, nu, com_reference)
        solution = self.solver(
            h=P, g=g, a=A, lba=self.lower_bounds - b, uba=self.upper_bounds - b
        )
        if not self.solver.stats()["success"]:
            return np.zeros(len(self.joints))  # it has fallen, let it go
        torques = self.torques(H, s, nu, solution["x"]).full().ravel()
        return np.clip(torques, -self.max_torque, self.max_torque)


def simulation_model() -> mujoco.MjModel:
    """The humanoid on the ground: its links touch the ground, but not each other."""
    compiler = (
        '<mujoco><compiler discardvisual="false" fusestatic="false" strippath="false"/>'
        "</mujoco></robot>"
    )
    spec = mujoco.MjSpec.from_string(humanoid_urdf().replace("</robot>", compiler))
    spec.worldbody.first_body().add_freejoint()
    for body in spec.bodies[1:]:
        for geom in body.geoms:
            is_foot = body.name in ("l_foot", "r_foot")
            geom.contype, geom.conaffinity = 0, int(not is_foot)
    for foot in ("l_foot", "r_foot"):
        spec.body(foot).add_geom(
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=FOOT_HALF_SIZE,
            pos=[0.035, 0.0, -0.06],
            mass=0.0,
            contype=0,
            conaffinity=1,
            friction=[FRICTION, 0.005, 0.0001],
        )
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[5.0, 5.0, 0.1],
        contype=1,
        conaffinity=0,
        friction=[FRICTION, 0.005, 0.0001],
    )
    spec.option.timestep = SIMULATION_STEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    return spec.compile()


class Simulation:
    """The robot in MuJoCo, moved by the controller and by the pushes."""

    def __init__(self) -> None:
        self.controller = Controller()
        self.model = simulation_model()
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint(name) for name in self.controller.joints]
        self.positions = [joint.qposadr[0] for joint in joints]
        self.velocities = [joint.dofadr[0] for joint in joints]
        self.chest = self.model.body("chest").id
        self.reset()

    def reset(self) -> None:
        """Stand still, with the center of mass above the center of the feet."""
        mujoco.mj_resetData(self.model, self.data)
        standing = self.controller.standing
        left, right = (
            foot.full().ravel() for foot in self.controller.feet(np.eye(4), standing)
        )
        self.data.qpos[2] = -left[2]
        self.data.qpos[self.positions] = standing
        mujoco.mj_forward(self.model, self.data)
        height = self.controller.com(np.eye(4), standing).full()[2, 0] - left[2]
        self.com_reference = np.array([*(left + right)[:2] / 2, height])
        self.impulse, self.push_end = np.zeros(3), 0.0

    def push(self, impulse: np.ndarray) -> None:
        """Push the chest with a horizontal impulse, in N s."""
        self.impulse = np.array([*impulse, 0.0])
        self.push_end = self.data.time + PUSH_DURATION

    @property
    def is_pushed(self) -> bool:
        return self.data.time < self.push_end

    @property
    def has_fallen(self) -> bool:
        return self.data.qpos[2] < FALLEN_HEIGHT

    def state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Base pose, joint positions and velocities, in the mixed representation."""
        qpos, qvel = self.data.qpos, self.data.qvel
        H = np.eye(4)
        H[:3, :3] = Rotation.from_quat(qpos[3:7], scalar_first=True).as_matrix()
        H[:3, 3] = qpos[:3]
        # MuJoCo expresses the angular velocity in the base frame.
        nu = np.concatenate([qvel[:3], H[:3, :3] @ qvel[3:6], qvel[self.velocities]])
        return H, qpos[self.positions], nu

    def step(self) -> None:
        """Advance the simulation by a period of the controller."""
        torques = self.controller(*self.state(), self.com_reference)
        self.data.qfrc_applied[self.velocities] = torques
        force = self.impulse / PUSH_DURATION if self.is_pushed else np.zeros(3)
        self.data.xfrc_applied[self.chest, :3] = force
        mujoco.mj_step(self.model, self.data, round(CONTROL_STEP / SIMULATION_STEP))


def measure_pushes() -> None:
    """Print the strongest push that the robot withstands in every direction."""
    simulation = Simulation()
    for name, direction in DIRECTIONS.items():
        strongest = 0
        for impulse in range(2, 40, 2):
            simulation.reset()
            simulation.push(impulse * np.array(direction))
            while simulation.data.time < 3.0 and not simulation.has_fallen:
                simulation.step()
            H, s, _ = simulation.state()
            com = simulation.controller.com(H, s).full().ravel()
            if np.linalg.norm(com - simulation.com_reference) > 0.03:
                break
            strongest = impulse
        print(f"Pushed {name}, the robot withstands {strongest} N s")


def visualize(host: str, port: int) -> None:
    simulation = Simulation()
    visualizer = Visualizer(
        host=host,
        port=port,
        ground=True,
        camera_position=(1.8, -1.8, 1.0),
        camera_look_at=(0.0, 0.0, 0.6),
    )
    robot = visualizer.add_model(
        NumpyKinDynComputations(humanoid_urdf(), simulation.controller.joints),
        name="humanoid",
    )
    scene, gui = visualizer.server.scene, visualizer.server.gui
    strength = gui.add_slider("Push [N s]", min=2, max=30, step=1, initial_value=10)
    pushes: list[np.ndarray] = []
    for name, direction in DIRECTIONS.items():
        gui.add_button(f"Push {name}").on_click(
            lambda _, direction=direction: pushes.append(
                strength.value * np.array(direction)
            )
        )
    resets: list[bool] = []
    gui.add_button("Stand up").on_click(lambda _: resets.append(True))
    print(f"Viser server running at http://{host}:{visualizer.server.get_port()}")
    print("Press Ctrl+C to exit.")

    arrow_end = 0.0
    start = time.perf_counter()
    try:
        while True:
            # The callbacks run in other threads: the simulation is modified only here.
            if resets:
                resets.clear()
                simulation.reset()
                start, arrow_end = time.perf_counter(), 0.0
            if pushes:
                simulation.push(pushes.pop(0))
                arrow_end = simulation.data.time + 0.3
            # Real time, or slower if the computer does not keep up.
            now = min(time.perf_counter() - start, simulation.data.time + 0.1)
            while simulation.data.time < now:
                simulation.step()
            start = max(start, time.perf_counter() - now - 0.1)

            H, s, _ = simulation.state()
            robot.update(H, s)
            chest = simulation.data.xpos[simulation.chest]
            tail = chest - 0.03 * simulation.impulse
            scene.add_arrows(
                "/push",
                points=np.array([[tail, chest]]),
                colors=(220, 40, 40),
                shaft_radius=0.02,
                head_radius=0.05,
                head_length=0.09,
                visible=simulation.data.time < arrow_end,
            )
            time.sleep(0.02)
    except KeyboardInterrupt:
        visualizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Balance of a humanoid")
    parser.add_argument("--host", default="127.0.0.1", help="Host of the viser server")
    parser.add_argument("--port", type=int, default=8080, help="Port of the server")
    parser.add_argument(
        "--no-visualize",
        action="store_true",
        help="Only print the strongest pushes that the robot withstands",
    )
    args = parser.parse_args()

    if args.no_visualize:
        measure_pushes()
    else:
        visualize(args.host, args.port)


if __name__ == "__main__":
    main()
