"""
Flip: find how a humanoid can jump, turn over and land on its feet.

ADAM provides the dynamics of the whole body as CasADi functions, and the solver finds the
motion, the joint torques, the contact forces and the duration of each phase together.
Nothing tells the robot to bend its knees, swing its arms or tuck in the air.

Model
-----
The motion is symmetric, hence planar. The coordinates are the position and the pitch of the
base and the joint angles shared by the two sides, y = (x, z, θ, s), and a constant matrix S
maps their velocity to the one of the whole robot, ν = S ẏ. Projecting the equations of
motion M ν̇ + h = [0; τ] + Jᵀ f on the planar motions gives

    Sᵀ (M(y) S ÿ + h(y, ẏ)) = [0; τ] + J(y)ᵀ f,       J = ∂p/∂y

where p(y) = (x, z, pitch) is the pose of the feet, f = (fx, fz, m) the total force and
moment that they receive from the ground, and τ the sum of the torques of the two sides.

Optimization
------------
Each phase lasts T and is divided into N steps of duration Δt = T / N, with T unknown. The
subscript mean denotes the average of the two ends of a step, and ⁺ its final end:

    min   Σ Δt (‖τ / τ_max‖² + 1e-3 ‖ÿ / g‖² + 1e-4 ‖f / (m_tot g)‖²)

    s.t.  y⁺ = y + Δt ẏ_mean,   ẏ⁺ = ẏ + Δt ÿ              integration
          equations of motion at (y_mean, ẏ_mean)

          push and land   J ẏ = 0                          still feet
                          fz ≥ 0,  |fx| ≤ μ fz             friction cone
                          |m| ≤ l fz                       center of pressure in the feet
                          head height ≥ h_min              no deep bow
          flight          f = 0,  heights(y) ≥ 0           no contact

          touchdown       p_z = 0,  p_pitch = ±2π          one turn later
          always          |τ| ≤ τ_max,  |ṡ| ≤ ṡ_max,  s_min ≤ s ≤ s_max
          start and end   standing posture, ẏ = 0

During the flight f = 0, therefore the center of mass follows a parabola and the angular
momentum is constant: the robot must leave the ground already turning, and tucking makes it
turn faster.

Usage
-----
    python3 examples/flip.py --back
    python3 examples/flip.py --front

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
from scipy.spatial.transform import Rotation

from adam import Representations
from adam.casadi import KinDynComputations
from adam.numpy import KinDynComputations as NumpyKinDynComputations
from adam.visualization import Visualizer

# Each posture variable moves the joints of both sides.
POSTURE = {
    "hip": ["l_hip_pitch", "r_hip_pitch"],
    "knee": ["l_knee", "r_knee"],
    "ankle": ["l_ankle_pitch", "r_ankle_pitch"],
    "torso": ["torso_pitch"],
    "shoulder": ["l_shoulder_pitch", "r_shoulder_pitch"],
    "elbow": ["l_elbow", "r_elbow"],
}
JOINTS = sum(POSTURE.values(), [])
JOINTS_FROM_POSTURE = np.array(
    [[joint in joints for joints in POSTURE.values()] for joint in JOINTS], dtype=float
)
STANDING = [0.3, 0.6, -0.3, 0.0, 0.0, 0.3]
MAX_TORQUE = np.array([120.0, 150.0, 60.0, 120.0, 40.0, 30.0])  # of each motor
MAX_SPEED = 15.0

# The planar coordinates are y = (x, z, pitch, posture), and this matrix is S in ν = S ẏ.
SIZE = 3 + len(POSTURE)
VELOCITY_FROM_PLANAR = np.zeros((6 + len(JOINTS), SIZE))
VELOCITY_FROM_PLANAR[[0, 2, 4], [0, 1, 2]] = 1.0
VELOCITY_FROM_PLANAR[6:, 3:] = JOINTS_FROM_POSTURE

STEPS = {"push": 20, "flight": 40, "land": 20}
DURATIONS = {"push": (0.2, 1.0), "flight": (0.25, 0.9), "land": (0.2, 1.0)}
FRICTION = 0.6
FOOT_HALF_LENGTH = 0.08
MIN_HEAD_HEIGHT = 0.6  # while the feet are on the ground
GRAVITY = 9.80665


@dataclass
class Motion:
    """Planar coordinates, one column per instant."""

    times: np.ndarray
    coordinates: np.ndarray


def planar_functions() -> tuple[cs.Function, cs.Function, cs.Function, float]:
    """Dynamics, foot pose and heights as functions of the planar coordinates."""
    kin_dyn = KinDynComputations(humanoid_urdf(), JOINTS)
    kin_dyn.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)
    y, dy, ddy = (cs.SX.sym(name, SIZE) for name in ("y", "dy", "ddy"))
    force = cs.SX.sym("force", 3)

    base = cs.SX.eye(4)
    base[[0, 2], 3] = y[:2]
    base[0, 0] = base[2, 2] = cs.cos(y[2])
    base[0, 2], base[2, 0] = cs.sin(y[2]), -cs.sin(y[2])
    q = JOINTS_FROM_POSTURE @ y[3:]
    sole, head, forearm, shin = (
        kin_dyn.forward_kinematics_fun(link)(base, q)
        for link in ("l_sole", "head", "l_forearm", "l_shin")
    )
    # The pitch comes from the joints, because it must count the turns.
    hip, knee, ankle = y[3], y[4], y[5]
    foot = cs.vertcat(sole[0, 3], sole[2, 3], y[2] - hip + knee + ankle)

    # Sᵀ (M S ÿ + h) - Jᵀ f, equal to [0; τ]
    velocity = VELOCITY_FROM_PLANAR @ dy
    mass_matrix = kin_dyn.mass_matrix_fun()(base, q)
    bias_force = kin_dyn.bias_force_fun()(base, q, velocity[:6], velocity[6:])
    generalized_force = mass_matrix @ (VELOCITY_FROM_PLANAR @ ddy) + bias_force
    residual = (
        VELOCITY_FROM_PLANAR.T @ generalized_force - cs.jacobian(foot, y).T @ force
    )
    toe, heel = sole[2, 3] - 0.1 * sole[2, 0], sole[2, 3] + 0.1 * sole[2, 0]
    clearances = cs.vertcat(
        toe, heel, head[2, 3] - 0.35, forearm[2, 3] - 0.1, shin[2, 3] - 0.06
    )
    return (
        cs.Function("dynamics", [y, dy, ddy, force], [residual], {"cse": True}),
        cs.Function("foot", [y, dy], [foot, cs.jacobian(foot, y) @ dy, head[2, 3]]),
        cs.Function("clearances", [y], [clearances]),
        GRAVITY * float(kin_dyn.get_total_mass()),
    )


def initial_guess(standing: np.ndarray, turn: float) -> np.ndarray:
    """Stand still, fly along a parabola while turning, and stand still again."""
    push, flight, land = STEPS.values()
    phase = np.concatenate(
        [np.zeros(push), np.linspace(0, 1, flight + 1), np.ones(land)]
    )
    guess = np.tile(standing[:, None], len(phase))
    guess[1] += 1.4 * phase * (1 - phase)
    guess[2] += turn * phase
    return guess


def optimize(turn: float) -> Motion:
    """Find the motion that turns the body by ``turn`` radians, positive forwards."""
    dynamics, foot, clearances, weight = planar_functions()
    kin_dyn = KinDynComputations(humanoid_urdf(), JOINTS)
    limits = [kin_dyn.model.joints[joints[0]].limit for joints in POSTURE.values()]
    max_torque = MAX_TORQUE * JOINTS_FROM_POSTURE.sum(axis=0)
    standing = np.array([0.0, 0.0, 0.0, *STANDING])
    standing[:2] = -foot(standing, 0.0)[0].full()[:2, 0]
    phases = [phase for phase, steps in STEPS.items() for _ in range(steps)]
    takeoff, touchdown = STEPS["push"], STEPS["push"] + STEPS["flight"]

    # The variables are scaled: g for the accelerations, the weight for the forces and
    # the limits for the torques.
    opti = cs.Opti()
    y = opti.variable(SIZE, len(phases) + 1)
    dy = opti.variable(SIZE, len(phases) + 1)
    ddy = opti.variable(SIZE, len(phases))
    forces = opti.variable(3, len(phases))
    torques = opti.variable(len(POSTURE), len(phases))
    durations = {phase: opti.variable() for phase in STEPS}
    for phase, (shortest, longest) in DURATIONS.items():
        opti.subject_to(opti.bounded(shortest, durations[phase], longest))
        opti.set_initial(durations[phase], 0.5)
    # The solver starts from a rigid turn in the air, with the weight on the feet before
    # and after.
    guess = initial_guess(standing, turn)
    steps = np.array([0.5 / STEPS[phase] for phase in phases])
    opti.set_initial(y, guess)
    opti.set_initial(dy[:, :-1], np.diff(guess) / steps)
    opti.set_initial(forces[1, :], [float(phase != "flight") for phase in phases])

    cost = 0.0
    for i, phase in enumerate(phases):
        dt = durations[phase] / STEPS[phase]
        middle, speed = (y[:, i] + y[:, i + 1]) / 2, (dy[:, i] + dy[:, i + 1]) / 2

        # y⁺ = y + Δt ẏ_mean,  ẏ⁺ = ẏ + Δt ÿ
        opti.subject_to(y[:, i + 1] == y[:, i] + dt * speed)
        opti.subject_to(dy[:, i + 1] == dy[:, i] + dt * GRAVITY * ddy[:, i])

        # Sᵀ (M S ÿ + h) - Jᵀ f = [0; τ]
        residual = dynamics(middle, speed, GRAVITY * ddy[:, i], weight * forces[:, i])
        actuation = cs.vertcat(cs.DM.zeros(3), max_torque * torques[:, i])
        opti.subject_to((residual - actuation) / weight == 0.0)

        if phase == "flight":
            opti.subject_to(forces[:, i] == 0.0)
            opti.subject_to(clearances(y[:, i + 1]) >= 0.0)
        else:
            tangential, normal, moment = cs.vertsplit(forces[:, i])
            # fz ≥ 0,  |fx| ≤ μ fz,  |m| ≤ l fz
            opti.subject_to(normal >= 0.0)
            opti.subject_to(
                opti.bounded(-FRICTION * normal, tangential, FRICTION * normal)
            )
            opti.subject_to(
                opti.bounded(
                    -FOOT_HALF_LENGTH * normal, moment, FOOT_HALF_LENGTH * normal
                )
            )
            opti.subject_to(foot(y[:, i], dy[:, i])[2] >= MIN_HEAD_HEIGHT)

        # Δt (‖τ / τ_max‖² + 1e-3 ‖ÿ / g‖² + 1e-4 ‖f / (m_tot g)‖²)
        cost += dt * (cs.sumsqr(torques[:, i]) + 1e-3 * cs.sumsqr(ddy[:, i]))
        cost += 1e-4 * dt * cs.sumsqr(forces[:, i])

    for limit, angles, speeds in zip(
        limits, cs.vertsplit(y[3:, :]), cs.vertsplit(dy[3:, :])
    ):
        opti.subject_to(opti.bounded(limit.lower, angles, limit.upper))
        opti.subject_to(opti.bounded(-MAX_SPEED, speeds, MAX_SPEED))
    opti.subject_to(opti.bounded(-1.0, cs.vec(torques), 1.0))

    # The feet touch the ground once and then keep still, J ẏ = 0: constraining their
    # position at every instant would let their velocity oscillate.
    opti.subject_to(foot(y[:, touchdown], dy[:, touchdown])[0][1:] == cs.DM([0, turn]))
    for i in [*range(1, takeoff + 1), *range(touchdown, len(phases))]:
        opti.subject_to(foot(y[:, i], dy[:, i])[1] == 0.0)

    opti.subject_to(y[:, 0] == standing)
    opti.subject_to(dy[:, 0] == 0.0)
    opti.subject_to(y[3:, -1] == standing[3:])
    opti.subject_to(dy[:, -1] == 0.0)

    opti.minimize(cost)
    options = {
        "max_iter": 1000,
        "tol": 1e-4,
        "mu_strategy": "adaptive",
        "print_level": 0,
    }
    opti.solver("ipopt", {"print_time": False}, {**options, "sb": "yes"})
    solution = opti.solve()

    steps = [solution.value(durations[phase]) / STEPS[phase] for phase in phases]
    push, flight, land = (solution.value(duration) for duration in durations.values())
    print(f"Push {push:.2f} s, flight {flight:.2f} s, landing {land:.2f} s")
    peaks = np.abs(solution.value(torques)).max(axis=1) * MAX_TORQUE
    print("Peak torques [Nm]:", dict(zip(POSTURE, peaks.round().tolist())))
    return Motion(np.concatenate([[0.0], np.cumsum(steps)]), solution.value(y))


def visualize(motion: Motion, slowdown: float, host: str, port: int) -> None:
    visualizer = Visualizer(
        host=host,
        port=port,
        ground=True,
        camera_position=(1.3, -4.0, 1.1),
        camera_look_at=(-0.3, 0.0, 0.8),
    )
    robot = visualizer.add_model(
        NumpyKinDynComputations(humanoid_urdf(), JOINTS), name="humanoid"
    )
    print(f"Viser server running at http://{host}:{visualizer.server.get_port()}")
    print("Press Ctrl+C to exit.")
    start, pause = time.time(), 1.0
    try:
        while True:
            now = ((time.time() - start) / slowdown) % (motion.times[-1] + pause)
            x, z, pitch, *posture = (
                np.interp(now, motion.times, values) for values in motion.coordinates
            )
            base = np.eye(4)
            base[:3, :3] = Rotation.from_euler("y", pitch).as_matrix()
            base[[0, 2], 3] = x, z
            robot.update(base, JOINTS_FROM_POSTURE @ posture)
            time.sleep(0.02)
    except KeyboardInterrupt:
        visualizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Flip of a humanoid")
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--front", action="store_true", help="Flip forwards")
    direction.add_argument(
        "--back", action="store_true", help="Flip backwards (default)"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Host of the viser server")
    parser.add_argument("--port", type=int, default=8080, help="Port of the server")
    parser.add_argument("--slowdown", type=float, default=2.0, help="1 is real time")
    parser.add_argument(
        "--no-visualize", action="store_true", help="Only print the results"
    )
    args = parser.parse_args()

    motion = optimize(2.0 * np.pi if args.front else -2.0 * np.pi)
    if not args.no_visualize:
        visualize(motion, args.slowdown, args.host, args.port)


if __name__ == "__main__":
    main()
