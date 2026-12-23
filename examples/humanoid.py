"""A small humanoid made of simple solids, described by a URDF built on the fly.

The bones of the limbs are single cylinders and the motors are separate links, fixed to
the end of the bones: the parametric models of ADAM can stretch a bone, and the motor
follows.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import product
from math import pi
from pathlib import Path
from tempfile import gettempdir

import numpy as np
import trimesh

THIGH_LENGTH = 0.30
SHIN_LENGTH = 0.30
SOLE_TO_ANKLE = 0.075

Vector = tuple[float, float, float]
ORIGIN: Vector = (0.0, 0.0, 0.0)
X, Y, Z = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
# Rotations of a cylinder, which is along z.
ALONG_X, ALONG_Y, ALONG_Z = (0.0, pi / 2, 0.0), (pi / 2, 0.0, 0.0), ORIGIN


@dataclass(frozen=True)
class Palette:
    """RGB colors of the robot, between 0 and 1."""

    shell: Vector = (0.95, 0.94, 0.91)
    motor: Vector = (0.98, 0.52, 0.33)
    dark: Vector = (0.16, 0.18, 0.24)
    light: Vector = (0.45, 0.93, 0.95)


def _text(vector: Vector) -> str:
    return " ".join(f"{x:.6g}" for x in vector)


@dataclass(frozen=True)
class Solid:
    """Colored solid, with the principal moments of inertia it has for a unit mass."""

    shape: str
    moments: Vector
    color: Vector
    xyz: Vector
    rpy: Vector

    @property
    def origin(self) -> str:
        return f'<origin xyz="{_text(self.xyz)}" rpy="{_text(self.rpy)}"/>'

    @property
    def visual(self) -> str:
        name = "color_" + "_".join(f"{255 * x:.0f}" for x in self.color)
        return (
            f"<visual>{self.origin}<geometry>{self.shape}</geometry>"
            f'<material name="{name}"><color rgba="{_text(self.color)} 1"/></material>'
            "</visual>"
        )


def sphere(radius: float, color: Vector, xyz: Vector = (0.0, 0.0, 0.0)) -> Solid:
    moments = (0.4 * radius**2,) * 3
    return Solid(f'<sphere radius="{radius}"/>', moments, color, xyz, (0.0, 0.0, 0.0))


def cylinder(
    radius: float,
    length: float,
    color: Vector,
    xyz: Vector = (0.0, 0.0, 0.0),
    rpy: Vector = (0.0, 0.0, 0.0),
) -> Solid:
    radial = (3 * radius**2 + length**2) / 12
    moments = (radial, radial, radius**2 / 2)
    shape = f'<cylinder radius="{radius}" length="{length}"/>'
    return Solid(shape, moments, color, xyz, rpy)


def box(size: Vector, color: Vector, xyz: Vector = (0.0, 0.0, 0.0)) -> Solid:
    x, y, z = size
    moments = ((y**2 + z**2) / 12, (x**2 + z**2) / 12, (x**2 + y**2) / 12)
    return Solid(f'<box size="{_text(size)}"/>', moments, color, xyz, (0.0, 0.0, 0.0))


def rounded_box(
    size: Vector, radius: float, color: Vector, xyz: Vector = (0.0, 0.0, 0.0)
) -> Solid:
    """Box with round edges: the convex hull of a sphere in each corner.

    URDF has no such primitive, so the mesh is saved in the temporary directory.
    """
    ball = trimesh.creation.icosphere(subdivisions=3, radius=radius).vertices
    corners = [(radius - x / 2, x / 2 - radius) for x in size]
    points = np.concatenate([ball + corner for corner in product(*corners)])
    name = "_".join(f"{1000 * x:.0f}" for x in (*size, radius))
    path = Path(gettempdir()) / f"adam_rounded_box_{name}.stl"
    trimesh.convex.convex_hull(points).export(path)
    return replace(box(size, color, xyz), shape=f'<mesh filename="{path}"/>')


def link(name: str, mass: float, *solids: Solid) -> str:
    """Link whose mass is distributed as the first solid."""
    ixx, iyy, izz = (mass * moment for moment in solids[0].moments)
    visuals = "".join(solid.visual for solid in solids)
    return (
        f'<link name="{name}"><inertial>{solids[0].origin}<mass value="{mass}"/>'
        f'<inertia ixx="{ixx:.6g}" iyy="{iyy:.6g}" izz="{izz:.6g}" ixy="0" ixz="0" '
        f'iyz="0"/></inertial>{visuals}</link>'
    )


def joint(
    name: str,
    parent: str,
    child: str,
    xyz: Vector,
    axis: Vector | None = None,
    limits: tuple[float, float] = (0.0, 0.0),
    rpy: Vector = (0.0, 0.0, 0.0),
) -> str:
    """Revolute joint, or fixed if it has no axis."""
    motion = ""
    if axis is not None:
        motion = (
            f'<axis xyz="{_text(axis)}"/><limit lower="{limits[0]}" '
            f'upper="{limits[1]}" effort="200" velocity="20"/>'
        )
    return (
        f'<joint name="{name}" type="{"revolute" if axis else "fixed"}">'
        f'<parent link="{parent}"/><child link="{child}"/>'
        f'<origin xyz="{_text(xyz)}" rpy="{_text(rpy)}"/>{motion}</joint>'
    )


def _motor(
    radius: float,
    width: float,
    colors: Palette,
    rpy: Vector = ALONG_Y,
    xyz: Vector = (0.0, 0.0, 0.0),
) -> list[Solid]:
    """Motor turning around its axis, with a dark cap and a light on both sides."""
    return [
        cylinder(radius, width, colors.motor, xyz, rpy),
        cylinder(0.72 * radius, 1.12 * width, colors.dark, xyz, rpy),
        cylinder(0.24 * radius, 1.18 * width, colors.light, xyz, rpy),
    ]


def _bone(radius: float, length: float, colors: Palette) -> Solid:
    return cylinder(radius, length, colors.shell, (0.0, 0.0, -length / 2))


def _leg(side: str, sign: float, colors: Palette) -> list[str]:
    """Leg with 6 joints. The axes of the hip meet in one point, and so do those of the ankle."""
    hip, yaw_motor, thigh, knee, shin, ankle, heel, foot, sole = (
        f"{side}_{name}"
        for name in "hip hip_yaw_motor thigh knee_motor shin ankle_motor heel foot sole".split()
    )
    hip_center, yaw_center = (0.0, 0.10 * sign, -0.03), (0.0, 0.0, -0.068)
    bone_length = THIGH_LENGTH + yaw_center[2]
    return [
        link(hip, 0.8, *_motor(0.041, 0.085, colors, ALONG_X)),
        link(yaw_motor, 0.6, *_motor(0.036, 0.050, colors, ALONG_Z, yaw_center)),
        link(thigh, 1.4, _bone(0.030, bone_length, colors)),
        link(knee, 1.2, *_motor(0.050, 0.080, colors)),
        link(shin, 0.9, _bone(0.025, SHIN_LENGTH, colors)),
        link(ankle, 0.5, *_motor(0.034, 0.065, colors)),
        link(heel, 0.2, *_motor(0.016, 0.040, colors, ALONG_X, (-0.018, 0.0, 0.0))),
        link(
            foot,
            0.5,
            rounded_box(
                (0.21, 0.08, 0.030), 0.0149, colors.shell, (0.035, 0.0, -0.060)
            ),
            cylinder(0.020, 0.050, colors.dark, (0.0, 0.0, -0.025)),
        ),
        f'<link name="{sole}"/>',
        joint(f"{side}_hip_pitch", "pelvis", hip, hip_center, (0, -1, 0), (-0.8, 2.3)),
        joint(f"{side}_hip_roll", hip, yaw_motor, ORIGIN, X, (-0.4, 0.4)),
        joint(f"{side}_hip_yaw", yaw_motor, thigh, yaw_center, Z, (-0.6, 0.6)),
        joint(f"{side}_knee_mount", thigh, knee, (0, 0, -bone_length)),
        joint(f"{side}_knee", knee, shin, ORIGIN, Y, (0.0, 2.5)),
        joint(f"{side}_ankle_mount", shin, ankle, (0, 0, -SHIN_LENGTH)),
        joint(f"{side}_ankle_pitch", ankle, heel, ORIGIN, Y, (-1.2, 0.8)),
        joint(f"{side}_ankle_roll", heel, foot, ORIGIN, X, (-0.4, 0.4)),
        joint(f"{side}_sole_mount", foot, sole, (0.035, 0, -SOLE_TO_ANKLE)),
    ]


def _arm(side: str, sign: float, colors: Palette) -> list[str]:
    """Arm with 4 joints: the motors of the shoulder follow one another."""
    shoulder, yaw_motor, upper, elbow, forearm = (
        f"{side}_{name}"
        for name in "shoulder shoulder_yaw_motor upper_arm elbow_motor forearm".split()
    )
    roll_center, yaw_center = (0.0, 0.058 * sign, 0.0), (0.0, 0.0, -0.062)
    return [
        link(
            shoulder,
            0.8,
            *_motor(0.042, 0.046, colors),
            *_motor(0.036, 0.066, colors, ALONG_X, roll_center),
        ),
        link(yaw_motor, 0.3, *_motor(0.030, 0.045, colors, ALONG_Z, yaw_center)),
        link(upper, 0.4, _bone(0.021, 0.138, colors)),
        link(elbow, 0.5, *_motor(0.034, 0.056, colors)),
        link(
            forearm,
            0.6,
            _bone(0.018, 0.17, colors),
            sphere(0.032, colors.shell, (0.0, 0.0, -0.19)),
        ),
        joint(
            f"{side}_shoulder_pitch",
            "chest",
            shoulder,
            (0, 0.144 * sign, 0.18),
            (0, -1, 0),
            (-1.0, 2.8),
        ),
        joint(
            f"{side}_shoulder_roll",
            shoulder,
            yaw_motor,
            roll_center,
            (sign, 0, 0),
            (0.0, 1.5),
            (0.06 * sign, 0, 0),
        ),
        joint(f"{side}_shoulder_yaw", yaw_motor, upper, yaw_center, Z, (-1.2, 1.2)),
        joint(f"{side}_elbow_mount", upper, elbow, (0, 0, -0.138)),
        joint(
            f"{side}_elbow",
            elbow,
            forearm,
            ORIGIN,
            (0, -1, 0),
            (0.0, 2.4),
            (0, -0.35, 0),
        ),
    ]


def humanoid_urdf(colors: Palette = Palette()) -> str:
    """URDF of the humanoid, 1.3 m tall and with 23 joints."""
    elements = [
        # The motor between the legs moves the pitch of both hips.
        link(
            "pelvis",
            4.3,
            *_motor(0.050, 0.100, colors, ALONG_Y, (0.0, 0.0, -0.03)),
            *_motor(0.055, 0.040, colors, ALONG_Z, (0.0, 0.0, 0.030)),
        ),
        # The axes of the torso meet in one point, in the pitch motor below the chest.
        link(
            "waist_yoke",
            0.6,
            cylinder(0.032, 0.055, colors.dark, (0.0, 0.0, -0.0325)),
            *_motor(0.018, 0.050, colors, ALONG_X, (-0.021, 0.0, 0.0)),
        ),
        link("waist", 0.9, *_motor(0.042, 0.115, colors)),
        link(
            "chest",
            8.0,
            rounded_box((0.14, 0.22, 0.24), 0.035, colors.shell, (0.0, 0.0, 0.145)),
            cylinder(0.034, 0.24, colors.shell, (0.0, 0.0, 0.18), ALONG_Y),
            cylinder(0.030, 0.012, colors.dark, (0.069, 0.0, 0.175), ALONG_X),
            cylinder(0.018, 0.016, colors.light, (0.069, 0.0, 0.175), ALONG_X),
        ),
        link(
            "head",
            1.5,
            rounded_box((0.16, 0.19, 0.16), 0.045, colors.shell, (0.0, 0.0, 0.11)),
            cylinder(0.019, 0.012, colors.dark, (0.076, 0.036, 0.115), ALONG_X),
            cylinder(0.019, 0.012, colors.dark, (0.076, -0.036, 0.115), ALONG_X),
            cylinder(0.011, 0.016, colors.light, (0.076, 0.036, 0.115), ALONG_X),
            cylinder(0.011, 0.016, colors.light, (0.076, -0.036, 0.115), ALONG_X),
            cylinder(0.030, 0.06, colors.dark, (0.0, 0.0, 0.01)),
            cylinder(0.026, 0.205, colors.motor, (0.0, 0.0, 0.10), ALONG_Y),
        ),
        joint("torso_yaw", "pelvis", "waist_yoke", (0, 0, 0.110), Z, (-1.2, 1.2)),
        joint("torso_roll", "waist_yoke", "waist", ORIGIN, X, (-0.3, 0.3)),
        joint("torso_pitch", "waist", "chest", ORIGIN, Y, (-0.2, 0.8)),
        joint("neck", "chest", "head", (0, 0, 0.285)),
    ]
    for side, sign in (("l", 1.0), ("r", -1.0)):
        elements += _leg(side, sign, colors) + _arm(side, sign, colors)
    return f'<robot name="humanoid">{"".join(elements)}</robot>'
