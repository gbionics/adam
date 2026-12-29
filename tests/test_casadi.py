import casadi as cs
import numpy as np
import pytest
from conftest import RobotCfg, State

from adam.casadi import KinDynComputations
from adam.casadi.spatial_math import SpatialMath
from adam.core.array_ops import to_numpy


@pytest.fixture(scope="module")
def setup_test(tests_setup) -> KinDynComputations | RobotCfg | State:
    robot_cfg, state = tests_setup
    adam_kin_dyn = KinDynComputations(
        robot_cfg.model_path,
        robot_cfg.joints_name_list,
        root_link=robot_cfg.root_link,
    )
    adam_kin_dyn.set_frame_velocity_representation(robot_cfg.velocity_representation)
    return adam_kin_dyn, robot_cfg, state


def test_mass_matrix(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_mass_matrix = robot_cfg.idyn_function_values.mass_matrix
    adam_mass_matrix = cs.DM(adam_kin_dyn.mass_matrix(state.H, state.joints_pos))
    assert adam_mass_matrix - idyn_mass_matrix == pytest.approx(0.0, abs=1e-5)
    adam_mass_matrix = cs.DM(adam_kin_dyn.mass_matrix_fun()(state.H, state.joints_pos))
    assert adam_mass_matrix - idyn_mass_matrix == pytest.approx(0.0, abs=1e-5)


def test_CMM(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_cmm = robot_cfg.idyn_function_values.centroidal_momentum_matrix
    adam_cmm = cs.DM(adam_kin_dyn.centroidal_momentum_matrix(state.H, state.joints_pos))
    assert adam_cmm - idyn_cmm == pytest.approx(0.0, abs=1e-5)
    adam_cmm = cs.DM(
        adam_kin_dyn.centroidal_momentum_matrix_fun()(state.H, state.joints_pos)
    )
    assert adam_cmm - idyn_cmm == pytest.approx(0.0, abs=1e-5)


def test_CoM_pos(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_com = robot_cfg.idyn_function_values.CoM_position
    adam_com = cs.DM(adam_kin_dyn.CoM_position_fun()(state.H, state.joints_pos))
    assert adam_com - idyn_com == pytest.approx(0.0, abs=1e-5)
    adam_com = cs.DM(adam_kin_dyn.CoM_position_fun()(state.H, state.joints_pos))
    assert adam_com - idyn_com == pytest.approx(0.0, abs=1e-5)


def test_CoM_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_com_jacobian = robot_cfg.idyn_function_values.CoM_jacobian
    adam_com_jacobian = cs.DM(
        adam_kin_dyn.CoM_jacobian_fun()(state.H, state.joints_pos)
    )
    assert adam_com_jacobian - idyn_com_jacobian == pytest.approx(0.0, abs=1e-5)
    adam_com_jacobian = cs.DM(adam_kin_dyn.CoM_jacobian(state.H, state.joints_pos))
    assert adam_com_jacobian - idyn_com_jacobian == pytest.approx(0.0, abs=1e-5)


def test_total_mass(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_total_mass = robot_cfg.idyn_function_values.total_mass
    assert cs.DM(adam_kin_dyn.get_total_mass()) - idyn_total_mass == pytest.approx(
        0.0, abs=1e-5
    )


def test_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian
    adam_jacobian = cs.DM(adam_kin_dyn.jacobian("l_sole", state.H, state.joints_pos))
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)
    adam_jacobian = cs.DM(
        adam_kin_dyn.jacobian_fun("l_sole")(state.H, state.joints_pos)
    )
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian_non_actuated
    adam_jacobian = cs.DM(adam_kin_dyn.jacobian("head", state.H, state.joints_pos))
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)
    adam_jacobian = cs.DM(adam_kin_dyn.jacobian_fun("head")(state.H, state.joints_pos))
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_dot(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian_dot_nu = robot_cfg.idyn_function_values.jacobian_dot_nu
    adam_jacobian_dot_nu = cs.DM(
        adam_kin_dyn.jacobian_dot(
            "l_sole", state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    ) @ np.concatenate((state.base_vel, state.joints_vel))
    assert idyn_jacobian_dot_nu - adam_jacobian_dot_nu == pytest.approx(0.0, abs=1e-5)
    adam_jacobian_dot_nu = cs.DM(
        adam_kin_dyn.jacobian_dot_fun("l_sole")(
            state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    ) @ np.concatenate((state.base_vel, state.joints_vel))
    assert idyn_jacobian_dot_nu - adam_jacobian_dot_nu == pytest.approx(0.0, abs=1e-5)


def test_relative_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.relative_jacobian
    adam_jacobian = cs.DM(adam_kin_dyn.relative_jacobian("l_sole", state.joints_pos))
    assert idyn_jacobian - adam_jacobian == pytest.approx(0.0, abs=1e-5)
    adam_jacobian = cs.DM(
        adam_kin_dyn.relative_jacobian_fun("l_sole")(state.joints_pos)
    )
    assert idyn_jacobian - adam_jacobian == pytest.approx(0.0, abs=1e-5)


def test_fk(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics
    adam_H = cs.DM(adam_kin_dyn.forward_kinematics("l_sole", state.H, state.joints_pos))
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)
    adam_H = cs.DM(
        adam_kin_dyn.forward_kinematics_fun("l_sole")(state.H, state.joints_pos)
    )
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_link_poses(setup_test):
    adam_kin_dyn, _robot_cfg, state = setup_test
    link_poses = adam_kin_dyn.link_poses(state.H, state.joints_pos)
    link_name = next(iter(link_poses))
    adam_H = adam_kin_dyn.forward_kinematics(link_name, state.H, state.joints_pos)

    assert cs.DM(link_poses[link_name]) - cs.DM(adam_H) == pytest.approx(
        0.0,
        abs=1e-5,
    )


def test_fk_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics_non_actuated
    adam_H = cs.DM(adam_kin_dyn.forward_kinematics("head", state.H, state.joints_pos))
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)
    adam_H = cs.DM(
        adam_kin_dyn.forward_kinematics_fun("head")(state.H, state.joints_pos)
    )
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_bias_force(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_h = robot_cfg.idyn_function_values.bias_force
    adam_h = cs.DM(
        adam_kin_dyn.bias_force(
            state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    )
    assert idyn_h - adam_h == pytest.approx(0.0, abs=1e-4)
    adam_h = cs.DM(
        adam_kin_dyn.bias_force_fun()(
            state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    )
    assert idyn_h - adam_h == pytest.approx(0.0, abs=1e-4)


def test_coriolis_matrix(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_coriolis = robot_cfg.idyn_function_values.coriolis_term
    adam_coriolis = cs.DM(
        adam_kin_dyn.coriolis_term(
            state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    )
    assert idyn_coriolis - adam_coriolis == pytest.approx(0.0, abs=1e-4)
    adam_coriolis = cs.DM(
        adam_kin_dyn.coriolis_term_fun()(
            state.H, state.joints_pos, state.base_vel, state.joints_vel
        )
    )
    assert idyn_coriolis - adam_coriolis == pytest.approx(0.0, abs=1e-4)


def test_gravity_term(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_gravity = robot_cfg.idyn_function_values.gravity_term
    adam_gravity = cs.DM(adam_kin_dyn.gravity_term(state.H, state.joints_pos))
    assert idyn_gravity - adam_gravity == pytest.approx(0.0, abs=1e-4)
    adam_gravity = cs.DM(adam_kin_dyn.gravity_term_fun()(state.H, state.joints_pos))
    assert idyn_gravity - adam_gravity == pytest.approx(0.0, abs=1e-4)


def test_inverse_dynamics(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_forces = robot_cfg.idyn_function_values.inverse_dynamics
    inputs = (
        state.H,
        state.joints_pos,
        state.base_vel,
        state.joints_vel,
        state.base_vel,
        state.joints_vel,
    )
    adam_forces = cs.DM(adam_kin_dyn.inverse_dynamics(*inputs))
    assert idyn_forces - adam_forces == pytest.approx(0.0, abs=1e-4)
    for symbolic_type in (cs.SX, cs.MX):
        function = adam_kin_dyn.inverse_dynamics_fun(symbolic_type)
        assert idyn_forces - function(*inputs) == pytest.approx(0.0, abs=1e-4)


def test_aba(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    torques = np.random.randn(len(state.joints_pos)) * 10
    H = state.H
    joints_pos = state.joints_pos
    base_vel = state.base_vel
    joints_vel = state.joints_vel

    wrenches = {
        "l_sole": np.random.randn(6) * 10,
        "torso_1": np.random.randn(6) * 10,
        "head": np.random.randn(6) * 10,
    }

    # Test direct method (SX) - with external wrenches
    adam_qdd = cs.DM(
        adam_kin_dyn.aba(
            base_transform=H,
            joint_positions=joints_pos,
            base_velocity=base_vel,
            joint_velocities=joints_vel,
            joint_torques=torques,
            external_wrenches=wrenches,
        )
    )
    # Verify using the equations of motion: M @ qdd + h = tau + J^T @ wrench
    M = cs.DM(adam_kin_dyn.mass_matrix(H, joints_pos))
    h = cs.DM(adam_kin_dyn.bias_force(H, joints_pos, base_vel, joints_vel))

    generalized_external_wrenches = np.zeros(6 + len(joints_pos))
    for frame, wrench in wrenches.items():
        J = cs.DM(adam_kin_dyn.jacobian(frame, H, joints_pos))
        generalized_external_wrenches += (J.T @ wrench).full().flatten()

    base_wrench = np.zeros(6)
    full_tau = np.concatenate([base_wrench, torques])
    residual = (
        M @ adam_qdd + h - full_tau
    ).full().flatten() - generalized_external_wrenches

    assert residual == pytest.approx(0.0, abs=1e-4)
    # Test function method
    adam_qdd_fun = cs.DM(
        adam_kin_dyn.aba_fun()(H, joints_pos, base_vel, joints_vel, torques)
    )
    residual_fun = (M @ adam_qdd_fun + h - full_tau).full().flatten()
    assert residual_fun == pytest.approx(0.0, abs=1e-4)


def test_mx_direct_and_fun(setup_test):
    """Verify CasADi 3.8.2 MX direct calls, MX *_fun(), and Function.transform()."""
    adam_kin_dyn, robot_cfg, state = setup_test
    ndof = adam_kin_dyn.NDoF

    H_mx = cs.MX.sym("H", 4, 4)
    s_mx = cs.MX.sym("s", ndof)
    vb_mx = cs.MX.sym("v_b", 6)
    sd_mx = cs.MX.sym("s_dot", ndof)
    tau_mx = cs.MX.sym("tau", ndof)

    # Direct MX calls return native cs.MX expressions
    fk_expr = adam_kin_dyn.forward_kinematics("l_sole", H_mx, s_mx)
    M_expr = adam_kin_dyn.mass_matrix(H_mx, s_mx)
    h_expr = adam_kin_dyn.bias_force(H_mx, s_mx, vb_mx, sd_mx)
    aba_expr = adam_kin_dyn.aba(H_mx, s_mx, vb_mx, sd_mx, tau_mx)
    assert isinstance(fk_expr, cs.MX)
    assert isinstance(M_expr, cs.MX)
    assert isinstance(h_expr, cs.MX)
    assert isinstance(aba_expr, cs.MX)

    # MX *_fun() with default Function.transform matches SX *_fun() and preserves input sparsities
    f_fk_mx = adam_kin_dyn.forward_kinematics_fun("l_sole", symbolic_type=cs.MX)
    f_M_mx = adam_kin_dyn.mass_matrix_fun(symbolic_type=cs.MX)
    f_h_mx = adam_kin_dyn.bias_force_fun(symbolic_type=cs.MX)
    f_aba_mx = adam_kin_dyn.aba_fun(symbolic_type=cs.MX)

    assert f_fk_mx.nnz_in(0) == 16 and f_fk_mx.nnz_in(1) == ndof
    assert f_M_mx.nnz_in(0) == 16 and f_M_mx.nnz_in(1) == ndof

    torques = np.zeros(ndof)
    assert cs.DM(
        f_fk_mx(state.H, state.joints_pos)
    ) - robot_cfg.idyn_function_values.forward_kinematics == pytest.approx(
        0.0, abs=1e-5
    )
    assert cs.DM(
        f_M_mx(state.H, state.joints_pos)
    ) - robot_cfg.idyn_function_values.mass_matrix == pytest.approx(0.0, abs=1e-5)
    assert cs.DM(
        f_h_mx(state.H, state.joints_pos, state.base_vel, state.joints_vel)
    ) - robot_cfg.idyn_function_values.bias_force == pytest.approx(0.0, abs=1e-4)

    qdd_sx = cs.DM(
        adam_kin_dyn.aba_fun()(
            state.H, state.joints_pos, state.base_vel, state.joints_vel, torques
        )
    )
    qdd_mx = cs.DM(
        f_aba_mx(state.H, state.joints_pos, state.base_vel, state.joints_vel, torques)
    )
    assert qdd_mx - qdd_sx == pytest.approx(0.0, abs=1e-5)


def test_python_sequence_of_symbolic_scalars():
    """Verify CasadiOps.as_vector/as_matrix accept Python lists of symbolic scalars."""
    urdf = """
    <robot name="two_dof">
      <link name="base"/>
      <link name="l1"/>
      <link name="l2"/>
      <joint name="j1" type="revolute">
        <parent link="base"/><child link="l1"/>
        <origin xyz="0 0 0.1" rpy="0 0 0"/><axis xyz="0 0 1"/>
      </joint>
      <joint name="j2" type="revolute">
        <parent link="l1"/><child link="l2"/>
        <origin xyz="0.2 0 0" rpy="0 0 0"/><axis xyz="0 1 0"/>
      </joint>
    </robot>
    """
    kd = KinDynComputations.from_urdf(urdf, ["j1", "j2"])
    q1 = cs.SX.sym("q1")
    q2 = cs.SX.sym("q2")
    px = cs.SX.sym("px")
    H_list = [
        [1.0, 0.0, 0.0, px],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    fk_expr = kd.forward_kinematics("l2", H_list, [q1, q2])
    fn = cs.Function("fk_seq", [px, q1, q2], [fk_expr])
    expected = kd.forward_kinematics_fun("l2")(
        np.array([[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]),
        [0.3, -0.4],
    )
    assert cs.DM(fn(0.5, 0.3, -0.4)) - expected == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("to_backend", [cs.DM, cs.SX, cs.MX, SpatialMath().as_vector])
def test_to_numpy(to_backend):
    values = [1.0, 2.0, 3.0]
    np.testing.assert_allclose(to_numpy(to_backend(values)).ravel(), values)
