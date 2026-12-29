import numpy as np
import pytest
from conftest import RobotCfg, State

from adam.model import Model, build_model_factory
from adam.numpy.computations import KinDynComputations
from adam.numpy.spatial_math import SpatialMath


@pytest.fixture(scope="module")
def setup_test(
    tests_setup, tmp_path_factory
) -> tuple[KinDynComputations, KinDynComputations, RobotCfg, State]:
    robot_cfg, state = tests_setup
    if robot_cfg.root_link is not None:
        pytest.skip("root link parametrization tested in numpy and casadi only")

    out_dir = tmp_path_factory.mktemp(f"usd_{robot_cfg.robot_name}")
    usd_path = out_dir / f"{robot_cfg.robot_name}.usda"

    model_factory = build_model_factory(
        description=robot_cfg.model_path,
        math=SpatialMath(),
    )
    model = Model.build(
        factory=model_factory,
        joints_name_list=robot_cfg.joints_name_list,
    )
    out = model.to_usd(usd_path, robot_prim_path="/Robot")

    kd_urdf = KinDynComputations.from_urdf(
        robot_cfg.model_path,
        joints_name_list=robot_cfg.joints_name_list,
    )
    kd_usd = KinDynComputations.from_usd(
        out,
        robot_prim_path="/Robot",
        joints_name_list=robot_cfg.joints_name_list,
    )

    kd_urdf.set_frame_velocity_representation(robot_cfg.velocity_representation)
    kd_usd.set_frame_velocity_representation(robot_cfg.velocity_representation)

    return kd_urdf, kd_usd, robot_cfg, state


def test_model_to_usd(setup_test):
    kd_urdf, kd_usd, _robot_cfg, state = setup_test

    assert kd_urdf.NDoF == kd_usd.NDoF
    assert set(kd_urdf.rbdalgos.model.links) == set(kd_usd.rbdalgos.model.links)

    H_base = state.H
    q = state.joints_pos

    links = list(kd_urdf.rbdalgos.model.links.keys())
    for frame in links[: min(5, len(links))]:
        fk_urdf = kd_urdf.forward_kinematics(frame, H_base, q)
        fk_usd = kd_usd.forward_kinematics(frame, H_base, q)
        np.testing.assert_allclose(fk_usd, fk_urdf, atol=1e-5, rtol=1e-5)

    tip = links[-1]
    jac_urdf = kd_urdf.jacobian(tip, H_base, q)
    jac_usd = kd_usd.jacobian(tip, H_base, q)
    np.testing.assert_allclose(jac_usd, jac_urdf, atol=1e-5, rtol=1e-5)

    com_urdf = kd_urdf.CoM_position(H_base, q)
    com_usd = kd_usd.CoM_position(H_base, q)
    np.testing.assert_allclose(com_usd, com_urdf, atol=1e-5, rtol=1e-5)


def test_model_to_usd_preserves_rotated_inertial_frame(tmp_path):
    urdf = """
    <robot name="rotated_inertia">
      <link name="base">
        <inertial>
          <origin xyz="0.1 -0.2 0.3" rpy="0.4 -0.3 0.2"/>
          <mass value="3.5"/>
          <inertia ixx="0.4" ixy="0.0" ixz="0.0" iyy="0.5" iyz="0.0" izz="0.6"/>
        </inertial>
      </link>
    </robot>
    """

    math = SpatialMath()
    model = Model.build(
        factory=build_model_factory(description=urdf, math=math),
        joints_name_list=[],
    )

    usd_path = tmp_path / "rotated_inertia.usda"
    out = model.to_usd(usd_path, robot_prim_path="/Robot")
    model_usd = Model.build(
        factory=build_model_factory(description=out, math=math),
        joints_name_list=[],
    )

    original_link = model.links["base"]
    usd_link = model_usd.links["base"]

    np.testing.assert_allclose(
        usd_link.inertial.origin.xyz,
        original_link.inertial.origin.xyz,
        atol=1e-6,
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        usd_link.spatial_inertia(),
        original_link.spatial_inertia(),
        atol=1e-6,
        rtol=1e-6,
    )


def test_model_to_usd_preserves_the_joint_axis_in_double_precision(tmp_path):
    link = """<link name="{}"><inertial><mass value="1"/>
        <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>"""
    urdf = f"""<robot name="robot">{link.format("base")}{link.format("tip")}
        <joint name="joint" type="continuous">
          <parent link="base"/><child link="tip"/><axis xyz="1 2 3"/>
        </joint></robot>"""
    model = KinDynComputations(urdf, ["joint"]).model
    usd_path = model.to_usd(tmp_path / "robot.usda")

    axis = KinDynComputations.from_usd(usd_path).model.joints["joint"].axis
    np.testing.assert_allclose(axis, model.joints["joint"].axis, rtol=0, atol=1e-15)


def test_usd_conversion_preserves_names_invalid_in_usd(usd_stage):
    model = KinDynComputations.from_usd_stage(usd_stage).model
    assert set(model.links) == {"base", "child-1"}
    assert model.actuated_joints == ["joint"]
