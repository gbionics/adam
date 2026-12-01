import casadi as cs
import numpy as np
import pytest
from conftest import RobotCfg, State

from adam.casadi import CasadiTensor, KinDynComputations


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


def test_casadi_uses_single_unified_model_and_algorithms():
    kd = KinDynComputations("tests/resources/stickbot.urdf")
    assert kd.model is kd.rbdalgos.model

    jacobian_dot = kd.jacobian_dot(
        "l_sole",
        np.eye(4),
        np.zeros(kd.NDoF),
        np.zeros(6),
        np.zeros(kd.NDoF),
    )
    assert jacobian_dot.shape == (6, 6 + kd.NDoF)
    assert kd.get_total_mass() > 0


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


def _eval_tensor(tensor: CasadiTensor, sym, val: np.ndarray) -> np.ndarray:
    f = cs.Function("f", [sym], [tensor.data])
    return np.asarray(f(val.ravel(order="C")), dtype=np.float64).reshape(tensor.shape)


@pytest.mark.parametrize("sym_cls", [cs.SX, cs.MX])
def test_casadi_tensor_ops_match_numpy(sym_cls):
    rng = np.random.default_rng(7)
    A_np = rng.normal(size=(2, 3, 4))
    B_np = rng.normal(size=(2, 4, 2))
    M_np = rng.normal(size=(4, 5))
    v_np = rng.normal(size=(2, 4, 1))
    bias_np = rng.normal(size=(1, 3, 1))

    x_sym = sym_cls.sym("x", A_np.size + B_np.size + v_np.size)
    offset = 0
    A = CasadiTensor(x_sym[offset : offset + A_np.size], A_np.shape)
    offset += A_np.size
    B = CasadiTensor(x_sym[offset : offset + B_np.size], B_np.shape)
    offset += B_np.size
    v = CasadiTensor(x_sym[offset : offset + v_np.size], v_np.shape)
    x_val = np.concatenate([A_np.ravel(), B_np.ravel(), v_np.ravel()])

    # 2-D C-order round-trip to/from CasADi
    mat_sym = sym_cls.sym("m", 3, 4)
    mat_val = rng.normal(size=(3, 4))
    mat_roundtrip = CasadiTensor(mat_sym).to_casadi()
    assert np.allclose(
        cs.Function("rt", [mat_sym], [mat_roundtrip])(mat_val).full(), mat_val
    )

    # Elementwise ufuncs & broadcasting (scalar, leading, trailing, general)
    expr = np.sin(A) + np.cos(+A) * bias_np - (-A) / 2.5
    ref = np.sin(A_np) + np.cos(+A_np) * bias_np - (-A_np) / 2.5
    assert np.allclose(_eval_tensor(expr, x_sym, x_val), ref)

    assert np.allclose(
        _eval_tensor(np.broadcast_to(A[:, :1, :1], (2, 3, 4)), x_sym, x_val),
        np.broadcast_to(A_np[:, :1, :1], (2, 3, 4)),
    )
    assert np.allclose(
        _eval_tensor(np.broadcast_to(A[0], (3, 3, 4)), x_sym, x_val),
        np.broadcast_to(A_np[0], (3, 3, 4)),
    )
    assert np.allclose(
        _eval_tensor(np.broadcast_to(A[:1], (3, 3, 4)), x_sym, x_val),
        np.broadcast_to(A_np[:1], (3, 3, 4)),
    )
    with pytest.raises(ValueError):
        np.broadcast_to(A, (2, 3))

    # Indexing: contiguous slice, inverted empty slice, ellipsis + fancy array, newaxis, bool
    idx = np.array([3, 1, 0])
    assert np.allclose(_eval_tensor(A[1:], x_sym, x_val), A_np[1:])
    assert _eval_tensor(A[2:1], x_sym, x_val).shape == (0, 3, 4)
    assert np.allclose(_eval_tensor(A[..., idx], x_sym, x_val), A_np[..., idx])
    assert np.allclose(_eval_tensor(A[:, None, -1], x_sym, x_val), A_np[:, None, -1])
    assert np.allclose(_eval_tensor(A[True], x_sym, x_val), A_np[True])
    assert A[False].shape == (0, 2, 3, 4)
    empty_2d = CasadiTensor(sym_cls.zeros(0, 1), (3, 0))
    assert empty_2d[1].shape == (0,)
    assert empty_2d[:2].shape == (2, 0)
    assert empty_2d.to_casadi().shape == (3, 0)
    with pytest.raises(ValueError):
        A.reshape(-1, -1)
    with pytest.raises(ValueError):
        A.reshape(-2, -12)

    # Matmul: batched n>1, batched n=1, right-unbatched, 1-D dot, k=0 inner dim
    assert np.allclose(_eval_tensor(A @ B, x_sym, x_val), A_np @ B_np)
    assert np.allclose(_eval_tensor(A @ v, x_sym, x_val), A_np @ v_np)
    assert np.allclose(_eval_tensor(A @ M_np, x_sym, x_val), A_np @ M_np)
    assert np.allclose(
        _eval_tensor(A[0, 0] @ B[0, :, 0], x_sym, x_val), A_np[0, 0] @ B_np[0, :, 0]
    )
    empty_a = CasadiTensor(sym_cls.zeros(0, 1), (2, 3, 0))
    empty_b = CasadiTensor(sym_cls.zeros(0, 1), (2, 0, 4))
    assert (empty_a @ empty_b).shape == (2, 3, 4)

    # Concatenate (first/middle/last), stack, transpose/swapaxes, sum (all axes)
    for ax in (0, 1, 2):
        assert np.allclose(
            _eval_tensor(np.concatenate([A, A_np], axis=ax), x_sym, x_val),
            np.concatenate([A_np, A_np], axis=ax),
        )
    assert np.allclose(
        _eval_tensor(np.stack([A, A_np], axis=1), x_sym, x_val),
        np.stack([A_np, A_np], axis=1),
    )
    assert np.allclose(
        _eval_tensor(np.swapaxes(A, 0, 2), x_sym, x_val), np.swapaxes(A_np, 0, 2)
    )
    assert np.allclose(_eval_tensor(A.T, x_sym, x_val), A_np.T)
    for ax in (None, 0, 1, 2):
        assert np.allclose(
            _eval_tensor(np.sum(A, axis=ax, keepdims=True), x_sym, x_val),
            np.sum(A_np, axis=ax, keepdims=True),
        )

    # Batched & 1-D RHS solve
    spd_np = np.einsum("bij,bkj->bik", A_np, A_np) + 3.0 * np.eye(3)
    rhs_batched = rng.normal(size=(2, 3, 2))
    rhs_1d = rng.normal(size=(3,))
    spd_t = A @ np.swapaxes(A, -1, -2) + 3.0 * np.eye(3)
    assert np.allclose(
        _eval_tensor(np.linalg.solve(spd_t, rhs_batched), x_sym, x_val),
        np.linalg.solve(spd_np, rhs_batched),
    )
    assert np.allclose(
        _eval_tensor(np.linalg.solve(spd_t, rhs_1d), x_sym, x_val),
        np.linalg.solve(spd_np, rhs_1d),
    )


def test_casadi_mx_kinematics_dynamics_and_gradients():
    kd = KinDynComputations("tests/resources/stickbot.urdf")
    n = kd.NDoF
    rng = np.random.default_rng(42)

    # Random SE(3) pose and state
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    theta = 0.4
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    H_val = np.eye(4)
    H_val[:3, :3] = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
    H_val[:3, 3] = rng.normal(size=3)
    s_val = rng.normal(size=n) * 0.3
    vb_val = rng.normal(size=6) * 0.2
    sd_val = rng.normal(size=n) * 0.2
    tau_val = rng.normal(size=n) * 2.0
    w_val = rng.normal(size=6)

    H_mx, s_mx = cs.MX.sym("H", 4, 4), cs.MX.sym("s", n)
    vb_mx, sd_mx, tau_mx = cs.MX.sym("vb", 6), cs.MX.sym("sd", n), cs.MX.sym("tau", n)
    w_mx = cs.MX.sym("w", 6)

    cases = [
        (
            "fk",
            kd.forward_kinematics("l_sole", H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.forward_kinematics("l_sole", H_val, s_val),
        ),
        (
            "jac",
            kd.jacobian("l_sole", H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.jacobian("l_sole", H_val, s_val),
        ),
        (
            "jdot",
            kd.jacobian_dot("l_sole", H_mx, s_mx, vb_mx, sd_mx),
            [H_mx, s_mx, vb_mx, sd_mx],
            [H_val, s_val, vb_val, sd_val],
            kd.jacobian_dot("l_sole", H_val, s_val, vb_val, sd_val),
        ),
        (
            "rel_jac",
            kd.relative_jacobian("l_sole", s_mx),
            [s_mx],
            [s_val],
            kd.relative_jacobian("l_sole", s_val),
        ),
        (
            "com",
            kd.CoM_position(H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.CoM_position(H_val, s_val),
        ),
        (
            "jcom",
            kd.CoM_jacobian(H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.CoM_jacobian(H_val, s_val),
        ),
        (
            "M",
            kd.mass_matrix(H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.mass_matrix(H_val, s_val),
        ),
        (
            "cmm",
            kd.centroidal_momentum_matrix(H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.centroidal_momentum_matrix(H_val, s_val),
        ),
        (
            "bias",
            kd.bias_force(H_mx, s_mx, vb_mx, sd_mx),
            [H_mx, s_mx, vb_mx, sd_mx],
            [H_val, s_val, vb_val, sd_val],
            kd.bias_force(H_val, s_val, vb_val, sd_val),
        ),
        (
            "coriolis",
            kd.coriolis_term(H_mx, s_mx, vb_mx, sd_mx),
            [H_mx, s_mx, vb_mx, sd_mx],
            [H_val, s_val, vb_val, sd_val],
            kd.coriolis_term(H_val, s_val, vb_val, sd_val),
        ),
        (
            "gravity",
            kd.gravity_term(H_mx, s_mx),
            [H_mx, s_mx],
            [H_val, s_val],
            kd.gravity_term(H_val, s_val),
        ),
        (
            "aba",
            kd.aba(
                H_mx, s_mx, vb_mx, sd_mx, tau_mx, external_wrenches={"l_sole": w_mx}
            ),
            [H_mx, s_mx, vb_mx, sd_mx, tau_mx, w_mx],
            [H_val, s_val, vb_val, sd_val, tau_val, w_val],
            kd.aba(
                H_val,
                s_val,
                vb_val,
                sd_val,
                tau_val,
                external_wrenches={"l_sole": w_val},
            ),
        ),
    ]

    for name, expr, syms, vals, ref in cases:
        assert isinstance(expr, cs.MX), f"{name} did not return cs.MX"
        f = cs.Function(f"mx_{name}", syms, [expr])
        assert np.allclose(f(*vals).full(), cs.DM(ref).full(), atol=1e-10), name

    poses_mx = kd.link_poses(H_mx, s_mx)
    link_name = next(iter(poses_mx))
    assert isinstance(poses_mx[link_name], cs.MX)
    f_pose = cs.Function("mx_pose", [H_mx, s_mx], [poses_mx[link_name]])
    assert np.allclose(
        f_pose(H_val, s_val).full(),
        cs.DM(kd.forward_kinematics(link_name, H_val, s_val)).full(),
        atol=1e-10,
    )

    # Differentiate MX graphs via cs.jacobian and compare with SX Jacobians
    H_sx, s_sx = cs.SX.sym("H", 4, 4), cs.SX.sym("s", n)
    vb_sx, sd_sx, tau_sx = cs.SX.sym("vb", 6), cs.SX.sym("sd", n), cs.SX.sym("tau", n)
    qdd_mx = kd.aba(H_mx, s_mx, vb_mx, sd_mx, tau_mx)
    qdd_sx = kd.aba(H_sx, s_sx, vb_sx, sd_sx, tau_sx)
    J_mx = cs.Function(
        "J_aba_mx",
        [H_mx, s_mx, vb_mx, sd_mx, tau_mx],
        [cs.jacobian(qdd_mx, cs.vertcat(s_mx, sd_mx, tau_mx))],
    )
    J_sx = cs.Function(
        "J_aba_sx",
        [H_sx, s_sx, vb_sx, sd_sx, tau_sx],
        [cs.jacobian(qdd_sx, cs.vertcat(s_sx, sd_sx, tau_sx))],
    )
    assert np.allclose(
        J_mx(H_val, s_val, vb_val, sd_val, tau_val).full(),
        J_sx(H_val, s_val, vb_val, sd_val, tau_val).full(),
        atol=1e-10,
    )


@pytest.mark.parametrize("sym_cls", [cs.SX, cs.MX])
def test_casadi_zero_dof(sym_cls):
    kd = KinDynComputations("tests/resources/stickbot.urdf", joints_name_list=[])
    assert kd.NDoF == 0
    H = sym_cls.sym("H", 4, 4)
    s = sym_cls.sym("s", 0)
    vb = sym_cls.sym("vb", 6)
    sd = sym_cls.sym("sd", 0)
    tau = sym_cls.sym("tau", 0)

    M = kd.mass_matrix(H, s)
    J = kd.jacobian("l_sole", H, s)
    h = kd.bias_force(H, s, vb, sd)
    qdd = kd.aba(H, s, vb, sd, tau)
    assert isinstance(M, sym_cls) and M.shape == (6, 6)
    assert isinstance(J, sym_cls) and J.shape == (6, 6)
    assert isinstance(h, sym_cls) and h.shape == (6, 1)
    assert isinstance(qdd, sym_cls) and qdd.shape == (6, 1)


def test_build_casadi_function_rejects_unknown_input():
    from adam.casadi.computations import build_casadi_function

    with pytest.raises(ValueError, match="Unknown symbolic input 'v_B'"):
        build_casadi_function("bad", lambda x: x, ("v_B",), n_dof=6, f_opts={})


def test_fun_representation_override():
    from adam.core.constants import Representations

    kd = KinDynComputations("tests/resources/stickbot.urdf", joints_name_list=None)
    kd.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)

    rng = np.random.default_rng(0)
    angle = 0.4
    H = np.eye(4)
    H[:3, :3] = [
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ]
    H[:3, 3] = [0.1, -0.2, 0.5]
    s = rng.uniform(-0.3, 0.3, kd.NDoF)
    vb = rng.uniform(-0.5, 0.5, 6)
    sd = rng.uniform(-0.5, 0.5, kd.NDoF)
    tau = rng.uniform(-1.0, 1.0, kd.NDoF)

    body = Representations.BODY_FIXED_REPRESENTATION
    assert np.allclose(
        kd.mass_matrix_fun(representation=body)(H, s).full(),
        cs.DM(kd.mass_matrix(H, s, representation=body)).full(),
        atol=1e-10,
    )
    assert np.allclose(
        kd.jacobian_fun("l_sole", representation=body)(H, s).full(),
        cs.DM(kd.jacobian("l_sole", H, s, representation=body)).full(),
        atol=1e-10,
    )
    assert np.allclose(
        kd.aba_fun(representation=body)(H, s, vb, sd, tau).full(),
        cs.DM(kd.aba(H, s, vb, sd, tau, representation=body)).full(),
        atol=1e-10,
    )
    # Default representation on the instance is unchanged.
    assert np.allclose(
        kd.jacobian_fun("l_sole")(H, s).full(),
        cs.DM(
            kd.jacobian(
                "l_sole", H, s, representation=Representations.MIXED_REPRESENTATION
            )
        ).full(),
        atol=1e-10,
    )


def test_spatial_math_stack_follows_numpy_semantics():
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    x, y = cs.SX.sym("x", 3), cs.SX.sym("y", 3)
    x_val, y_val = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])

    def evaluate(expr):
        return np.array(cs.Function("f", [x, y], [expr])(x_val, y_val))

    expected = np.stack([x_val, y_val])
    np.testing.assert_allclose(evaluate(math.stack([x, y])), expected)
    np.testing.assert_allclose(evaluate(math.stack([x, y], axis=1)), expected.T)
    assert math.concatenate([x, y]).shape == (6, 1)
