"""Small models covering cases that the robots of the other tests do not include."""

import numpy as np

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


def test_material_defined_at_robot_level():
    kindyn = KinDynComputations(
        _urdf(
            visual='<visual><geometry><sphere radius="1"/></geometry>'
            '<material name="blue"/></visual>',
            extra='<material name="blue"><color rgba="0 0 1 1"/></material>',
        )
    )
    assert kindyn.model.links["base"].visuals[0].material.rgba == (0, 0, 1, 1)
