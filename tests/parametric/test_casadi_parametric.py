import casadi as cs
import numpy as np
import pytest
from conftest import RobotCfg, State

from adam.parametric.casadi import KinDynComputationsParametric


@pytest.fixture(scope="module")
def setup_test(tests_setup) -> KinDynComputationsParametric | RobotCfg | State:
    robot_cfg, state = tests_setup
    # skip the tests if the model is not the StickBot
    if robot_cfg.robot_name != "StickBot":
        pytest.skip("Skipping the test because the model is not StickBot")
    if robot_cfg.root_link is not None:
        pytest.skip("root link parametrization tested in numpy and casadi only")
    link_name_list = ["chest"]
    adam_kin_dyn = KinDynComputationsParametric(
        robot_cfg.model_path, robot_cfg.joints_name_list, link_name_list
    )
    # This is the original density value associated to the chest link, computed as mass/volume
    original_density = [628.0724496264945]
    original_length = np.ones(len(link_name_list))
    adam_kin_dyn.set_frame_velocity_representation(robot_cfg.velocity_representation)
    return adam_kin_dyn, robot_cfg, state, original_density, original_length


def test_mass_matrix(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_mass_matrix = robot_cfg.idyn_function_values.mass_matrix
    adam_mass_matrix = cs.DM(
        adam_kin_dyn.mass_matrix_fun()(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert adam_mass_matrix - idyn_mass_matrix == pytest.approx(0.0, abs=1e-5)


def test_CMM(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_cmm = robot_cfg.idyn_function_values.centroidal_momentum_matrix
    adam_cmm = cs.DM(
        adam_kin_dyn.centroidal_momentum_matrix_fun()(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert adam_cmm - idyn_cmm == pytest.approx(0.0, abs=1e-5)


def test_CoM_pos(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_com = robot_cfg.idyn_function_values.CoM_position
    adam_com = cs.DM(
        adam_kin_dyn.CoM_position_fun()(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert adam_com - idyn_com == pytest.approx(0.0, abs=1e-5)


def test_total_mass(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_total_mass = robot_cfg.idyn_function_values.total_mass
    adam_total_mass = cs.DM(
        adam_kin_dyn.get_total_mass()(original_length, original_density)
    )
    assert adam_total_mass - idyn_total_mass == pytest.approx(0.0, abs=1e-5)


def test_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian
    adam_jacobian = cs.DM(
        adam_kin_dyn.jacobian_fun("l_sole")(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian_non_actuated
    adam_jacobian = cs.DM(
        adam_kin_dyn.jacobian_fun("head")(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_dot(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_jacobian_dot_nu = robot_cfg.idyn_function_values.jacobian_dot_nu
    adam_jacobian_dot_nu = cs.DM(
        adam_kin_dyn.jacobian_dot_fun("l_sole")(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            original_length,
            original_density,
        )
    ) @ np.concatenate((state.base_vel, state.joints_vel))
    assert idyn_jacobian_dot_nu - adam_jacobian_dot_nu == pytest.approx(0.0, abs=1e-5)


def test_relative_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.relative_jacobian
    adam_jacobian = cs.DM(
        adam_kin_dyn.relative_jacobian_fun("l_sole")(
            state.joints_pos, original_length, original_density
        )
    )
    assert idyn_jacobian - adam_jacobian == pytest.approx(0.0, abs=1e-5)


def test_fk(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics
    adam_H = cs.DM(
        adam_kin_dyn.forward_kinematics_fun("l_sole")(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_fk_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics_non_actuated
    adam_H = cs.DM(
        adam_kin_dyn.forward_kinematics_fun("head")(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_bias_force(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_h = robot_cfg.idyn_function_values.bias_force
    adam_h = cs.DM(
        adam_kin_dyn.bias_force_fun()(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            original_length,
            original_density,
        )
    )
    assert idyn_h - adam_h == pytest.approx(0.0, abs=1e-5)


def test_coriolis_matrix(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_coriolis = robot_cfg.idyn_function_values.coriolis_term
    adam_coriolis = cs.DM(
        adam_kin_dyn.coriolis_term_fun()(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            original_length,
            original_density,
        )
    )
    assert idyn_coriolis - adam_coriolis == pytest.approx(0.0, abs=1e-5)


def test_gravity_term(setup_test):
    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    idyn_gravity = robot_cfg.idyn_function_values.gravity_term
    adam_gravity = cs.DM(
        adam_kin_dyn.gravity_term_fun()(
            state.H, state.joints_pos, original_length, original_density
        )
    )
    assert idyn_gravity - adam_gravity == pytest.approx(0.0, abs=1e-5)


def test_parametric_casadi_parity(setup_test):
    from adam.core.constants import Representations

    adam_kin_dyn, robot_cfg, state, original_density, original_length = setup_test
    assert adam_kin_dyn.model is adam_kin_dyn.rbdalgos.model

    scaled_length = np.asarray(original_length) * 1.15
    scaled_density = np.asarray(original_density) * 0.9

    # CoM_jacobian_fun matches linear CMM / total_mass in MIXED representation
    Jcom = np.asarray(
        adam_kin_dyn.CoM_jacobian_fun(
            representation=Representations.MIXED_REPRESENTATION
        )(state.H, state.joints_pos, scaled_length, scaled_density)
    )
    cmm = np.asarray(
        adam_kin_dyn.centroidal_momentum_matrix_fun(
            representation=Representations.MIXED_REPRESENTATION
        )(state.H, state.joints_pos, scaled_length, scaled_density)
    )
    total_mass = float(
        adam_kin_dyn.get_total_mass()(scaled_length, scaled_density)
    )
    np.testing.assert_allclose(Jcom, cmm[:3, :] / total_mass, atol=1e-11)

    # aba_fun satisfies M @ qdd + h == [0; tau] and differentiates w.r.t. link parameters
    tau = np.linspace(-1.0, 1.0, adam_kin_dyn.NDoF)
    rep = Representations.BODY_FIXED_REPRESENTATION
    M_fun = adam_kin_dyn.mass_matrix_fun(representation=rep)
    h_fun = adam_kin_dyn.bias_force_fun(representation=rep)
    aba_fun = adam_kin_dyn.aba_fun(representation=rep)

    M = np.asarray(M_fun(state.H, state.joints_pos, scaled_length, scaled_density))
    h = np.asarray(
        h_fun(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            scaled_length,
            scaled_density,
        )
    ).reshape(-1)
    qdd = np.asarray(
        aba_fun(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            tau,
            scaled_length,
            scaled_density,
        )
    ).reshape(-1)
    rhs = np.concatenate((np.zeros(6), tau))
    np.testing.assert_allclose(M @ qdd + h, rhs, atol=1e-9)

    # Verify symbolic derivative of aba_fun w.r.t. length_multiplier against central FD
    length_in = aba_fun.name_in()[-2]
    jac_fun = aba_fun.factory(
        "aba_jac_l",
        aba_fun.name_in(),
        [f"jac:o0:{length_in}"],
    )
    J_sym = np.asarray(
        jac_fun(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            tau,
            scaled_length,
            scaled_density,
        )
    ).reshape(-1)
    eps = 1e-6
    qdd_plus = np.asarray(
        aba_fun(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            tau,
            scaled_length + eps,
            scaled_density,
        )
    ).reshape(-1)
    qdd_minus = np.asarray(
        aba_fun(
            state.H,
            state.joints_pos,
            state.base_vel,
            state.joints_vel,
            tau,
            scaled_length - eps,
            scaled_density,
        )
    ).reshape(-1)
    np.testing.assert_allclose(
        J_sym, (qdd_plus - qdd_minus) / (2 * eps), rtol=1e-5, atol=1e-5
    )

    # Representation override did not mutate the default representation
    assert (
        adam_kin_dyn.rbdalgos.frame_velocity_representation
        == robot_cfg.velocity_representation
    )
