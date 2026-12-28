"""Small models covering cases that the robots of the other tests do not include."""

import numpy as np
import pytest

from adam.numpy import KinDynComputations

INERTIAL = """<inertial><mass value="1"/>
<inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>"""


def _urdf(
    joint_type="revolute",
    limit='<limit lower="-1" upper="2" effort="3" velocity="4"/>',
    visual="",
    joint_origin='<origin xyz="0 0 1"/>',
    child="child",
    extra="",
) -> str:
    return f"""<robot name="robot">{extra}
    <link name="base">{INERTIAL}{visual}</link>
    <link name="{child}">{INERTIAL}</link>
    <joint name="joint" type="{joint_type}">
      <parent link="base"/><child link="{child}"/>{joint_origin}
      <axis xyz="0 1 0"/>{limit}
    </joint></robot>"""


# --- Model ---


def test_continuous_joint_with_limit_element_is_unbounded():
    urdf = _urdf("continuous", '<limit effort="3" velocity="4"/>')
    limit = KinDynComputations(urdf).model.joints["joint"].limit
    assert limit.lower == -2 * np.pi and limit.upper == 2 * np.pi
    assert (limit.effort, limit.velocity) == (3, 4)


def test_duplicate_joint_names_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        KinDynComputations(_urdf(), ["joint", "joint"])


def test_actuated_joints_without_a_moving_model():
    with pytest.warns(UserWarning, match="are fixed"):
        kindyn = KinDynComputations(_urdf("fixed", ""), ["joint"])
    assert kindyn.forward_kinematics("child", np.eye(4), [0.0])[2, 3] == 1.0
    with pytest.raises(ValueError, match="floating"):
        KinDynComputations(_urdf("floating", ""))
    assert KinDynComputations(_urdf("floating", ""), []).NDoF == 0


def test_ignored_mimic_joint_warns():
    mimic = '<limit lower="-1" upper="1" effort="1" velocity="1"/><mimic joint="a"/>'
    with pytest.warns(UserWarning, match="mimic"):
        KinDynComputations(_urdf(limit=mimic))


def test_material_defined_at_robot_level():
    kindyn = KinDynComputations(
        _urdf(
            visual='<visual><geometry><sphere radius="1"/></geometry>'
            '<material name="blue"/></visual>',
            extra='<material name="blue"><color rgba="0 0 1 1"/></material>',
        )
    )
    assert kindyn.model.links["base"].visuals[0].material.rgba == (0, 0, 1, 1)


@pytest.mark.parametrize("backend", ["numpy", "casadi", "pytorch"])
def test_empty_list_of_joint_positions(backend):
    module = pytest.importorskip(f"adam.{backend}")
    kindyn = module.KinDynComputations(_urdf(), [])
    assert kindyn.mass_matrix(np.eye(4), []).shape == (6, 6)


def test_batch_of_joint_positions_on_the_base_link():
    kindyn = KinDynComputations(_urdf())
    q = np.zeros((5, 1))
    assert kindyn.forward_kinematics("base", np.eye(4), q).shape == (5, 4, 4)
    poses = kindyn.link_poses(np.eye(4), q)
    assert {pose.shape for pose in poses.values()} == {(5, 4, 4)}
