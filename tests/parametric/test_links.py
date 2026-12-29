"""Geometry and inertia of the parametric links."""

import numpy as np
import pytest
from conftest import two_link_urdf
from scipy.spatial.transform import Rotation

from adam.parametric.numpy import KinDynComputationsParametric


def _parametric(shape: str, center: float, joint: float, rpy="0 0 0"):
    urdf = two_link_urdf(
        visual=f'<visual><origin xyz="0 0 {center}" rpy="{rpy}"/>'
        f"<geometry>{shape}</geometry></visual>",
        joint_origin=f'<origin xyz="0 0 {joint}"/>',
    )
    return KinDynComputationsParametric(urdf, ["joint"], ["base"])


BOX, SPHERE = '<box size="0.1 0.2 1"/>', '<sphere radius="0.5"/>'


@pytest.mark.parametrize(
    "shape, center, joint, scaled_joint",
    [
        (BOX, 0.5, 1.0, 2.0),
        (BOX, -0.5, -1.0, -2.0),
        # The end closer to the link origin is fixed, and so are the joints on it.
        (BOX, 0.5, -0.1, -0.1),
        (BOX, -0.5, 0.0, 0.0),
        # The surface of a sphere moves on both sides.
        (SPHERE, 0.0, 0.5, 1.0),
        (SPHERE, 0.0, -0.5, -1.0),
    ],
)
def test_parametric_child_joint_follows_the_link(shape, center, joint, scaled_joint):
    kindyn = _parametric(shape, center, joint)
    for multiplier, expected in ((1.0, joint), (2.0, scaled_joint)):
        H = kindyn.forward_kinematics("child", np.eye(4), [0.0], [multiplier], [1.0])
        assert H[2, 3] == pytest.approx(expected)


@pytest.mark.parametrize(
    "rpy", ["0 0 0", "0 1.5707963267948966 0", "1.5707963267948966 0 0", "0.1 0.06 1"]
)
def test_parametric_cylinder_inertia_is_rotated_once(rpy):
    kindyn = _parametric('<cylinder radius="0.1" length="1"/>', 0.0, 1.0, rpy)
    link = kindyn._at([1.0], [1.0]).model.links["base"]
    mass = np.pi * 0.1**2
    radial, axial = mass * (3 * 0.1**2 + 1) / 12, mass * 0.1**2 / 2
    R = Rotation.from_euler("xyz", [float(x) for x in rpy.split()]).as_matrix()
    expected = R @ np.diag([radial, radial, axial]) @ R.T
    np.testing.assert_allclose(link.spatial_inertia()[3:, 3:], expected, atol=1e-12)


def test_parametric_link_without_origins():
    urdf = two_link_urdf(
        visual=f"<visual><geometry>{BOX}</geometry></visual>", joint_origin=""
    )
    kindyn = KinDynComputationsParametric(urdf, ["joint"], ["base"])
    H = kindyn.forward_kinematics("child", np.eye(4), [0.0], [1.0], [1.0])
    np.testing.assert_allclose(H, np.eye(4))
