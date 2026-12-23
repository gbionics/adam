"""
Kick: find how a humanoid can kick a ball into the corner of a goal.

ADAM provides the inverse dynamics of the robot as a CasADi function, and the solver finds
the motion of all the joints, their torques, the wrench on the standing foot, the position
of the ball and its flight. Nothing tells the robot to swing its leg back or to balance with
its arms.

Model
-----
The floating base is the sole of the standing foot. It does not move, therefore the
configuration is given by the joint positions s alone, and the inverse dynamics (RNEA) gives

    [w; τ] = RNEA(s, ṡ, s̈) = M(s) [0; s̈] + h(s, ṡ)

where τ are the joint torques and w = (fx, fy, fz, mx, my, mz) is the wrench that the foot
receives from the ground: there is no need of contact constraints.

The toe hits the ball along the unit vector d. An impulse p gives the velocity v_ball d to
the ball, of mass m_ball, and changes the joint velocities from ṡ⁻ to ṡ⁺, with J the
Jacobian of the toe and e the coefficient of restitution:

    m_ball v_ball = p
    M_s (ṡ⁺ - ṡ⁻) = - Jᵀ d p                      M_s: joint block of the mass matrix
    v_ball - dᵀ J ṡ⁺ = e dᵀ J ṡ⁻

The faster the ball the better, but it is the inertia behind the foot that pushes it.

Optimization
------------
The swing and the recovery last T each, divided into N steps of duration Δt = T / N. The
subscript mean denotes the average of the two ends of a step, and ⁺ its final end:

    min   Σ Δt (‖τ / τ_max‖² + 1e-2 ‖s̈ / g‖² + 1e-2 ‖w / (m_tot g)‖²) - 0.15 v_ball

    s.t.  s⁺ = s + Δt ṡ_mean,   ṡ⁺ = ṡ + Δt s̈       integration
          [w; τ] = RNEA(s_mean, ṡ_mean, s̈)          inverse dynamics
          |fx|, |fy| ≤ μ fz                         friction
          |mx| ≤ l_y fz,  |my| ≤ l_x fz             center of pressure in the foot
          impact with the ball, between the swing and the recovery
          p_ball + v_ball d t + ½ g t² = target     flight of the ball
          joint, speed and torque limits, feet and legs apart, foot above the ground
          still at the beginning and at the end, in the same posture

Usage
-----
    python3 examples/kick.py
    python3 examples/kick.py --target -0.9 0.3

Then open the printed URL. The motion is shown in slow motion.

Dependencies
------------
pip install adam-robotics[casadi,visualization]
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import casadi as cs
import numpy as np
from humanoid import humanoid_urdf

from adam import Representations
from adam.casadi import KinDynComputations
from adam.numpy import KinDynComputations as NumpyKinDynComputations
from adam.visualization import Visualizer

STANDING_FOOT = "l_sole"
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
MAX_SPEED = 10.0
# Initial guess of the posture at the beginning and at the end.
STANDING = {
    "l_hip_pitch": 0.3,
    "l_knee": 0.6,
    "l_ankle_pitch": -0.3,
    "l_hip_roll": -0.15,
    "l_ankle_roll": 0.15,
    "r_hip_pitch": 0.5,
    "r_knee": 1.0,
    "r_ankle_pitch": -0.5,
    "r_hip_roll": -0.1,
    "l_shoulder_roll": 0.3,
    "r_shoulder_roll": 0.3,
    "l_elbow": 0.5,
    "r_elbow": 0.5,
}

SWING_STEPS, RECOVERY_STEPS = 40, 30
DURATION = (0.25, 0.8)
FRICTION = 0.4
# Half sizes of the area of the center of pressure, and bound of the yaw moment.
WRENCH_BOUNDS = np.array([FRICTION, FRICTION, 0.03, 0.08, 0.03])
CLEARANCE = 0.13  # between the feet, and between the shins
TOE = [0.105, 0.0, 0.03]  # in the frame of the sole
HEEL = [-0.105, 0.0, 0.0]

BALL_RADIUS, BALL_MASS = 0.11, 0.43
RESTITUTION = 0.6
GOAL_DISTANCE, GOAL_WIDTH, GOAL_HEIGHT = 4.0, 2.5, 1.2
GRAVITY = 9.80665


@dataclass
class Kick:
    """Joint positions, one column per instant, and flight of the ball."""

    times: np.ndarray
    joints: np.ndarray
    ball_position: np.ndarray
    ball_velocity: np.ndarray
    flight_time: float

    @property
    def impact_time(self) -> float:
        return self.times[SWING_STEPS]


@dataclass
class Robot:
    """Functions of the joint positions, with the standing foot as floating base."""

    joints: list[str]
    weight: float
    max_torque: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    inverse_dynamics: cs.Function
    momentum: cs.Function
    toe: cs.Function
    clearances: cs.Function


def build_robot() -> Robot:
    kin_dyn = KinDynComputations(humanoid_urdf(), root_link=STANDING_FOOT)
    kin_dyn.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)
    joints = kin_dyn.model.actuated_joints
    s, ds, dds = (cs.SX.sym(name, len(joints)) for name in ("s", "ds", "dds"))
    base, still = cs.SX.eye(4), cs.SX.zeros(6)
    forces = kin_dyn.inverse_dynamics(base, s, still, ds, still, dds)

    pelvis, sole, shin, standing_shin = (
        kin_dyn.forward_kinematics(link, base, s)
        for link in ("pelvis", "r_sole", "r_shin", "l_shin")
    )
    toe, heel = (sole[:3, 3] + sole[:3, :3] @ cs.DM(point) for point in (TOE, HEEL))
    clearances = cs.vertcat(
        heel[2],
        toe[2] - TOE[2],
        -CLEARANCE - heel[1],
        -CLEARANCE - toe[1],
        standing_shin[1, 3] - shin[1, 3] - CLEARANCE,
        pelvis[2, 3] - 0.5,
    )
    limits = [kin_dyn.model.joints[joint].limit for joint in joints]
    max_torque = [
        next(torque for name, torque in MAX_TORQUE.items() if name in joint)
        for joint in joints
    ]
    mass_matrix = kin_dyn.mass_matrix(base, s)[6:, 6:]
    toe_jacobian = cs.jacobian(toe, s)
    impulse = cs.SX.sym("impulse", 3)
    return Robot(
        joints=joints,
        weight=GRAVITY * float(kin_dyn.get_total_mass()),
        max_torque=np.array(max_torque),
        lower=np.array([limit.lower for limit in limits]),
        upper=np.array([limit.upper for limit in limits]),
        inverse_dynamics=cs.Function("rnea", [s, ds, dds], [forces], {"cse": True}),
        momentum=cs.Function(
            "momentum", [s, ds, impulse], [mass_matrix @ ds + toe_jacobian.T @ impulse]
        ),
        toe=cs.Function("toe", [s, ds], [toe, toe_jacobian @ ds]),
        clearances=cs.Function("clearances", [s], [clearances]),
    )


def initial_guess(joints: list[str]) -> np.ndarray:
    """Swing the leg back and forth, then return to the standing posture."""
    standing = np.array([STANDING.get(joint, 0.0) for joint in joints])
    swing = np.linspace(0, 1, SWING_STEPS + 1)
    recovery = np.linspace(1, 0, RECOVERY_STEPS + 1)
    guess = np.tile(standing[:, None], len(swing) + len(recovery))
    back = np.sin(np.pi * swing)
    guess[joints.index("r_hip_pitch")] += np.append(
        0.2 * swing**2 - back, 0.2 * recovery
    )
    guess[joints.index("r_knee")] += np.append(0.6 * (back - swing**2), -0.6 * recovery)
    return guess


def optimize(target: np.ndarray) -> Kick:
    """Find the fastest kick sending the ball to ``target``."""
    robot = build_robot()
    ndof, steps = len(robot.joints), SWING_STEPS + RECOVERY_STEPS

    # The variables are scaled: g for the accelerations, the weight for the wrenches and
    # the limits for the torques. The impact is between two instants with the same posture.
    opti = cs.Opti()
    s = opti.variable(ndof, steps + 2)
    ds = opti.variable(ndof, steps + 2)
    dds = opti.variable(ndof, steps)
    torques = opti.variable(ndof, steps)
    wrenches = opti.variable(6, steps)
    durations = opti.variable(2)
    ball = opti.variable(2)
    direction = opti.variable(3)
    ball_speed = opti.variable()
    flight_time = opti.variable()

    cost = 0.0
    for i in range(steps):
        swing = i < SWING_STEPS
        start = i if swing else i + 1
        dt = durations[0] / SWING_STEPS if swing else durations[1] / RECOVERY_STEPS
        s_mean = (s[:, start] + s[:, start + 1]) / 2
        ds_mean = (ds[:, start] + ds[:, start + 1]) / 2

        # s⁺ = s + Δt ṡ_mean,  ṡ⁺ = ṡ + Δt s̈
        opti.subject_to(s[:, start + 1] == s[:, start] + dt * ds_mean)
        opti.subject_to(ds[:, start + 1] == ds[:, start] + dt * GRAVITY * dds[:, i])

        # [w; τ] = RNEA(s_mean, ṡ_mean, s̈)
        forces = robot.inverse_dynamics(s_mean, ds_mean, GRAVITY * dds[:, i])
        actuation = cs.vertcat(
            robot.weight * wrenches[:, i], robot.max_torque * torques[:, i]
        )
        opti.subject_to((forces - actuation) / robot.weight == 0.0)

        # |fx|, |fy| ≤ μ fz,  |mx| ≤ l_y fz,  |my| ≤ l_x fz
        normal = wrenches[2, i]
        others = wrenches[[0, 1, 3, 4, 5], i]
        opti.subject_to(normal >= 0.1)
        opti.subject_to(
            opti.bounded(-WRENCH_BOUNDS * normal, others, WRENCH_BOUNDS * normal)
        )

        # Δt (‖τ / τ_max‖² + 1e-2 ‖s̈ / g‖² + 1e-2 ‖w / (m_tot g)‖²)
        cost += dt * (
            cs.sumsqr(torques[:, i])
            + 1e-2 * cs.sumsqr(dds[:, i])
            + 1e-2 * cs.sumsqr(wrenches[:, i])
        )

    # Impact: m_ball v_ball = p,  M_s (ṡ⁺ - ṡ⁻) + Jᵀ d p = 0,  v_ball - dᵀJṡ⁺ = e dᵀJṡ⁻
    before, after = SWING_STEPS, SWING_STEPS + 1
    impulse = BALL_MASS * ball_speed * direction
    toe, toe_velocity = robot.toe(s[:, before], ds[:, before])
    toe_velocity_after = robot.toe(s[:, before], ds[:, after])[1]
    opti.subject_to(s[:, after] == s[:, before])
    opti.subject_to(
        robot.momentum(s[:, before], ds[:, after] - ds[:, before], impulse) == 0.0
    )
    opti.subject_to(
        ball_speed - cs.dot(direction, toe_velocity_after)
        == RESTITUTION * cs.dot(direction, toe_velocity)
    )

    # Flight: p_ball + v_ball d t + ½ g t² = target
    center = cs.vertcat(ball, BALL_RADIUS)
    drop = cs.vertcat(0.0, 0.0, GRAVITY / 2 * flight_time**2)
    opti.subject_to(cs.sumsqr(direction) == 1.0)
    opti.subject_to(direction[0] >= 0.5)
    opti.subject_to(toe == center - BALL_RADIUS * direction)
    opti.subject_to(center + ball_speed * direction * flight_time - drop == target)

    for i in range(steps + 2):
        opti.subject_to(robot.clearances(s[:, i]) >= 0.0)
        opti.subject_to(opti.bounded(robot.lower, s[:, i], robot.upper))
    opti.subject_to(opti.bounded(-MAX_SPEED, cs.vec(ds), MAX_SPEED))
    opti.subject_to(opti.bounded(-1.0, cs.vec(torques), 1.0))
    opti.subject_to(opti.bounded(DURATION[0], durations, DURATION[1]))
    opti.subject_to(opti.bounded(1.0, ball_speed, 40.0))
    opti.subject_to(opti.bounded(0.1, flight_time, 2.0))
    opti.subject_to(ds[:, 0] == 0.0)
    opti.subject_to(ds[:, -1] == 0.0)
    opti.subject_to(s[:, -1] == s[:, 0])

    guess = initial_guess(robot.joints)
    speeds = np.diff(guess) * SWING_STEPS / 0.5
    opti.set_initial(s, guess)
    opti.set_initial(ds[:, :-1], np.clip(speeds, -MAX_SPEED, MAX_SPEED))
    opti.set_initial(durations, 0.5)
    opti.set_initial(wrenches[2, :], 1.0)
    opti.set_initial(direction, [0.95, 0.2, 0.2])
    opti.set_initial(ball_speed, 8.0)
    opti.set_initial(flight_time, 0.5)
    opti.set_initial(ball, [0.3, -0.2])

    # A posture close to the given one is preferred at the beginning.
    cost += 0.1 * cs.sumsqr(s[:, 0] - guess[:, 0])
    opti.minimize(cost - 0.15 * ball_speed)
    options = {
        "max_iter": 500,
        "tol": 1e-4,
        "constr_viol_tol": 1e-5,
        "mu_strategy": "adaptive",
        "print_level": 0,
    }
    opti.solver("ipopt", {"print_time": False}, {**options, "sb": "yes"})
    print("Optimizing the kick, it takes about half a minute...")
    solution = opti.solve()

    value = solution.value
    print(f"The foot hits the ball at {np.linalg.norm(value(toe_velocity)):.1f} m/s")
    print(f"The ball leaves at {value(ball_speed):.1f} m/s")
    swing_time, recovery_time = value(durations)
    times = np.concatenate(
        [
            np.linspace(0.0, swing_time, SWING_STEPS + 1),
            swing_time + np.linspace(0.0, recovery_time, RECOVERY_STEPS + 1),
        ]
    )
    return Kick(
        times=times,
        joints=value(s),
        ball_position=value(center),
        ball_velocity=value(ball_speed * direction),
        flight_time=value(flight_time),
    )


def add_goal(visualizer: Visualizer) -> None:
    thickness = 0.06
    post = (thickness, thickness, GOAL_HEIGHT)
    bar = (thickness, GOAL_WIDTH + thickness, thickness)
    for name, size, y, z in (
        ("left_post", post, GOAL_WIDTH / 2, GOAL_HEIGHT / 2),
        ("right_post", post, -GOAL_WIDTH / 2, GOAL_HEIGHT / 2),
        ("bar", bar, 0.0, GOAL_HEIGHT),
    ):
        visualizer.server.scene.add_box(
            f"/goal/{name}",
            dimensions=size,
            position=(GOAL_DISTANCE, y, z),
            color=(230, 90, 60),
        )


def visualize(kick: Kick, slowdown: float, host: str, port: int) -> None:
    visualizer = Visualizer(
        host=host,
        port=port,
        ground=True,
        ground_width=14.0,
        camera_position=(-1.6, -4.2, 1.6),
        camera_look_at=(1.5, 0.1, 0.5),
    )
    robot = visualizer.add_model(
        NumpyKinDynComputations(humanoid_urdf(), root_link=STANDING_FOOT),
        name="humanoid",
    )
    ball = visualizer.server.scene.add_icosphere(
        "/ball", radius=BALL_RADIUS, color=(250, 250, 250)
    )
    add_goal(visualizer)
    print(f"Viser server running at http://{host}:{visualizer.server.get_port()}")
    print("Press Ctrl+C to exit.")
    start, pause = time.time(), 1.0
    try:
        while True:
            now = ((time.time() - start) / slowdown) % (kick.times[-1] + pause)
            joints = [np.interp(now, kick.times, values) for values in kick.joints]
            robot.update(np.eye(4), np.array(joints))
            flight = np.clip(now - kick.impact_time, 0.0, kick.flight_time)
            drop = np.array([0.0, 0.0, GRAVITY / 2 * flight**2])
            ball.position = kick.ball_position + kick.ball_velocity * flight - drop
            time.sleep(0.02)
    except KeyboardInterrupt:
        visualizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Kick of a humanoid")
    parser.add_argument(
        "--target",
        type=float,
        nargs=2,
        default=(0.9, 0.8),
        metavar=("Y", "Z"),
        help="Point of the goal to hit: left of the center and height",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host of the viser server")
    parser.add_argument("--port", type=int, default=8080, help="Port of the server")
    parser.add_argument("--slowdown", type=float, default=2.0, help="1 is real time")
    parser.add_argument(
        "--no-visualize", action="store_true", help="Only print the results"
    )
    args = parser.parse_args()

    kick = optimize(np.array([GOAL_DISTANCE, *args.target]))
    if not args.no_visualize:
        visualize(kick, args.slowdown, args.host, args.port)


if __name__ == "__main__":
    main()
