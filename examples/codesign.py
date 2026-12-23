"""
Co-design: optimize the legs of a humanoid together with the way it squats.

A small robot lowers its pelvis along a given path, with the feet on the ground. ADAM provides
its kinematics and statics as functions of the joint positions *and* of the lengths and
densities of the links, so that a single optimization finds the posture, the contact
wrenches and the proportions of the legs requiring the smallest joint torques:

    min   mean squared joint torques
    s.t.  g(q, legs) = [0; torques] + J_left^T f_left + J_right^T f_right
          pelvis upright and at the desired height, center of pressure inside the feet,
          joint limits, bent knees, same mass of each link as in the original robot

The motion is quasi-static: velocities and accelerations are neglected.

Usage
-----
    python3 examples/codesign.py

Then open the printed URL: the original robot is next to the optimized one, and a slider
goes through the iterations of the optimization (the constraints hold at the last one).

Dependencies
------------
pip install adam-robotics[casadi,visualization]
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import dataclass

import casadi as cs
import numpy as np
from humanoid import Palette, humanoid_urdf

from adam.core.kindyn_base import KinDynBase
from adam.numpy import SpatialMath
from adam.parametric.casadi import KinDynComputationsParametric
from adam.parametric.model import URDFParametricModelFactory
from adam.visualization import Visualizer

# The squat is symmetric: each posture variable moves the joints of both sides.
POSTURE = {
    "hip": ["l_hip_pitch", "r_hip_pitch"],
    "knee": ["l_knee", "r_knee"],
    "ankle": ["l_ankle_pitch", "r_ankle_pitch"],
    "torso": ["torso_pitch"],
    "shoulder": ["l_shoulder_pitch", "r_shoulder_pitch"],
}
JOINTS = sum(POSTURE.values(), [])
JOINTS_FROM_POSTURE = np.array(
    [[joint in joints for joints in POSTURE.values()] for joint in JOINTS], dtype=float
)
INITIAL_POSTURE = [0.7, 1.3, -0.6, 0.3, 0.5]

# So are the legs: one length multiplier for the thighs and one for the shins.
LINKS = ["l_thigh", "r_thigh", "l_shin", "r_shin"]
LINKS_FROM_LEG = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=float)
# The shorter the thighs, the smaller the torques: the lower bound decides their length.
LENGTH_BOUNDS = (0.6, 1.6)

PELVIS_HEIGHTS = np.linspace(0.68, 0.42, 25)
FOOT_HALF_LENGTH = 0.08
# Straight legs need no torque, but are singular.
MIN_KNEE_BEND = 0.3

# The original robot is blue, the co-designed one is orange.
URDF = humanoid_urdf()
ORIGINAL_URDF = humanoid_urdf(Palette(motor=(0.36, 0.56, 0.86)))


@dataclass
class Solution:
    """Legs and motion, as numeric arrays with one row per time step."""

    lengths: np.ndarray
    densities: np.ndarray
    base_transforms: np.ndarray
    joint_positions: np.ndarray
    torques: np.ndarray

    @property
    def rms_torque(self) -> float:
        """Root mean square of the norm of the joint torques."""
        return float(np.sqrt(np.mean(np.sum(self.torques**2, axis=1))))


def optimize(length_bounds: tuple[float, float]) -> list[Solution]:
    """Optimize the squat and the legs. Returns the iterations of the solver."""
    kin_dyn = KinDynComputationsParametric(URDF, JOINTS, LINKS)
    left_foot = kin_dyn.forward_kinematics_fun("l_sole")
    gravity_term = kin_dyn.gravity_term_fun()
    jacobians = [kin_dyn.jacobian_fun(foot) for foot in ("l_sole", "r_sole")]
    limits = [kin_dyn.model.joints[joint].limit for joint in JOINTS]
    original_densities = np.array(kin_dyn.get_original_densities(), dtype=float)

    opti = cs.Opti()
    leg_lengths = opti.variable(2)
    opti.set_initial(leg_lengths, 1.0)
    opti.subject_to(opti.bounded(length_bounds[0], leg_lengths, length_bounds[1]))
    lengths = LINKS_FROM_LEG @ leg_lengths
    # Each link keeps its mass, whatever its length.
    densities = original_densities / lengths

    cost, bases, joints, torques, previous = 0.0, [], [], [], None
    for height in PELVIS_HEIGHTS:
        posture, wrenches = opti.variable(len(POSTURE)), opti.variable(6, 2)
        opti.set_initial(posture, INITIAL_POSTURE)
        opti.set_initial(wrenches[2, :], 150.0)
        opti.subject_to(posture[list(POSTURE).index("knee")] >= MIN_KNEE_BEND)
        q = JOINTS_FROM_POSTURE @ posture

        # The world frame is the left sole, which gives the pose of the base.
        base = cs.inv(left_foot(np.eye(4), q, lengths, densities))
        opti.subject_to(base[2, 3] == height)
        opti.subject_to(base[0, 2] == 0.0)

        forces = gravity_term(base, q, lengths, densities)
        for i, jacobian in enumerate(jacobians):
            forces -= jacobian(base, q, lengths, densities).T @ wrenches[:, i]
        opti.subject_to(forces[:6] == 0.0)

        # The center of pressure is -moment_y / force_z.
        margin = FOOT_HALF_LENGTH * wrenches[2, :]
        opti.subject_to(opti.bounded(-margin, wrenches[4, :], margin))
        opti.subject_to(wrenches[2, :] >= 0.0)
        opti.subject_to(
            opti.bounded([l.lower for l in limits], q, [l.upper for l in limits])
        )

        cost += cs.sumsqr(forces[6:])
        cost += 1e-2 * cs.sumsqr(wrenches[[0, 1, 3, 5], :])
        if previous is not None:
            cost += 10.0 * cs.sumsqr(posture - previous)
        previous = posture
        bases.append(base)
        joints.append(q)
        torques.append(forces[6:])

    def snapshot(_iteration: int) -> None:
        value = opti.debug.value
        iterations.append(
            Solution(
                lengths=value(lengths),
                densities=value(densities),
                base_transforms=np.array([value(base) for base in bases]),
                joint_positions=np.array([value(q) for q in joints]),
                torques=np.array([value(torque) for torque in torques]),
            )
        )

    iterations: list[Solution] = []
    opti.minimize(cost / len(PELVIS_HEIGHTS))
    opti.callback(snapshot)
    opti.solver("ipopt", {"print_time": False}, {"print_level": 0, "sb": "yes"})
    opti.solve()
    return iterations


def add_robot(visualizer: Visualizer, urdf: str, name: str, solution: Solution):
    """Add the robot with the legs of ``solution``. Returns its root node and its handle."""
    factory = URDFParametricModelFactory(
        urdf, SpatialMath(), LINKS, solution.lengths, solution.densities
    )
    root = visualizer.scene.add_frame(f"/{name}", show_axes=False)
    return root, visualizer.add_model(KinDynBase(factory, JOINTS), name=name)


def visualize(
    original: Solution, iterations: list[Solution], host: str, port: int
) -> None:
    visualizer = Visualizer(
        host=host,
        port=port,
        ground=True,
        ground_width=4.0,
        ground_height=4.0,
        camera_position=(1.3, -1.9, 0.9),
        camera_look_at=(0.35, 0.0, 0.55),
    )
    shift = np.eye(4)
    shift[0, 3] = 0.8
    _, original_robot = add_robot(visualizer, ORIGINAL_URDF, "original", original)
    robots = [
        add_robot(visualizer, URDF, f"iteration_{i}", solution)
        for i, solution in enumerate(iterations)
    ]
    for text, x in (("original", 0.8), ("co-designed", 0.0)):
        visualizer.scene.add_label(f"/labels/{text}", text, position=(x, -0.085, 1.4))

    last = len(iterations) - 1
    slider = visualizer.gui.add_slider(
        "Iteration", min=0, max=last, step=1, initial_value=last
    )
    summary = visualizer.gui.add_markdown("")

    def show(_event=None) -> None:
        for i, (root, _) in enumerate(robots):
            root.visible = i == slider.value
        solution = iterations[slider.value]
        summary.content = (
            f"RMS torque: **{solution.rms_torque:.1f} Nm** "
            f"(original: {original.rms_torque:.1f} Nm)\n\n"
            f"Thigh length: x{solution.lengths[0]:.2f}\n\n"
            f"Shin length: x{solution.lengths[-1]:.2f}"
        )

    slider.on_update(show)
    show()

    print(f"Viser server running at http://{host}:{visualizer.server.get_port()}")
    print("Press Ctrl+C to exit.")
    steps = range(len(PELVIS_HEIGHTS))
    try:
        for step in itertools.cycle([*steps, *reversed(steps)]):
            original_robot.update(
                shift @ original.base_transforms[step], original.joint_positions[step]
            )
            solution = iterations[slider.value]
            _, robot = robots[slider.value]
            robot.update(solution.base_transforms[step], solution.joint_positions[step])
            time.sleep(0.05)
    except KeyboardInterrupt:
        visualizer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Co-design of the legs of a humanoid")
    parser.add_argument("--host", default="127.0.0.1", help="Host of the viser server")
    parser.add_argument("--port", type=int, default=8080, help="Port of the server")
    parser.add_argument(
        "--no-visualize", action="store_true", help="Only print the results"
    )
    args = parser.parse_args()

    original = optimize(length_bounds=(1.0, 1.0))[-1]
    # The problem is not convex: this is the minimum reached from the original robot.
    iterations = optimize(LENGTH_BOUNDS)
    best = iterations[-1]
    change = best.rms_torque / original.rms_torque - 1.0
    print(f"RMS torque, best squat of the original robot: {original.rms_torque:.1f} Nm")
    print(f"RMS torque, co-designed robot: {best.rms_torque:.1f} Nm ({change:.0%})")
    print(f"Length: thighs x{best.lengths[0]:.2f}, shins x{best.lengths[-1]:.2f}")

    if not args.no_visualize:
        visualize(original, iterations, args.host, args.port)


if __name__ == "__main__":
    main()
