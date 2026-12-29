import casadi as cs
import numpy as np
import pytest
from conftest import RobotCfg, State, two_link_urdf
from liecasadi import SO3
from scipy.spatial.transform import Rotation

from adam.casadi import KinDynComputations
from adam.casadi.inverse_kinematics import InverseKinematics, RotationError

# Root link used to constrain the floating base
ROOT_LINK = "root_link"

# End-effector frames used as IK targets — exist in both iCubGenova04 and StickBot
IK_TARGET_FRAMES = ["l_hand", "r_hand", "l_ankle_2", "r_ankle_2"]

TOL = 1e-4  # metres / radians  (warm start)


def _fk_poses(
    kd: KinDynComputations, base_transform: np.ndarray, joint_pos: np.ndarray
) -> dict:
    """Return {frame: (p, R)} for the root link and all end-effector frames."""
    poses = {}
    for frame in [ROOT_LINK] + IK_TARGET_FRAMES:
        H = np.array(kd.forward_kinematics_fun(frame)(base_transform, joint_pos))
        poses[frame] = (H[:3, 3], H[:3, :3])
    return poses


def _build_ik_position(robot_cfg: RobotCfg) -> InverseKinematics:
    """IK with position-only targets for end-effectors (+ full pose on root link)."""
    ik = InverseKinematics(
        robot_cfg.model_path,
        robot_cfg.joints_name_list,
        joint_limits_active=True,
        solver_settings={"ipopt": {"print_level": 0, "tol": 1e-15, "max_iter": 4000}},
    )
    ik.add_target_pose(ROOT_LINK, as_soft_constraint=True, weight=1e8)
    for frame in IK_TARGET_FRAMES:
        ik.add_target_position(frame, as_soft_constraint=True, weight=1e8)
    return ik


def _build_ik_orientation(robot_cfg: RobotCfg) -> InverseKinematics:
    """IK with orientation-only targets for end-effectors (+ full pose on root link)."""
    ik = InverseKinematics(
        robot_cfg.model_path,
        robot_cfg.joints_name_list,
        joint_limits_active=True,
        solver_settings={"ipopt": {"print_level": 0, "tol": 1e-15, "max_iter": 4000}},
    )
    ik.add_target_pose(ROOT_LINK, as_soft_constraint=True, weight=1e8)
    for frame in IK_TARGET_FRAMES:
        ik.add_target_orientation(frame, as_soft_constraint=True, weight=1e8)
    return ik


def _build_ik_pose(robot_cfg: RobotCfg) -> InverseKinematics:
    """IK with full pose targets for end-effectors (+ full pose on root link)."""
    ik = InverseKinematics(
        robot_cfg.model_path,
        robot_cfg.joints_name_list,
        joint_limits_active=True,
        solver_settings={"ipopt": {"print_level": 0, "tol": 1e-15, "max_iter": 4000}},
    )
    ik.add_target_pose(ROOT_LINK, as_soft_constraint=True, weight=1e8)
    for frame in IK_TARGET_FRAMES:
        ik.add_target_pose(frame, as_soft_constraint=True, weight=1e8)
    return ik


def test_inverse_kinematics_reuses_frame_functions_and_tracks_root_changes():
    from conftest import get_robot_model_path

    model_path = get_robot_model_path("StickBot")
    kd = KinDynComputations(model_path)
    ik = InverseKinematics(model_path, kd.rbdalgos.model.actuated_joints)
    original = ik.kd.forward_kinematics_fun
    calls = 0

    def count_function_builds(frame):
        nonlocal calls
        calls += 1
        return original(frame)

    ik.kd.forward_kinematics_fun = count_function_builds
    ik.add_target_position("l_sole")
    ik._forward_kinematics_function("l_sole")
    assert calls == 1

    root = ik.kd.rbdalgos.model.tree.root
    new_root = next(name for name in ik.kd.rbdalgos.model.links if name != root)
    ik.kd.set_root_link(new_root)
    ik._forward_kinematics_function("l_sole")
    assert calls == 2


@pytest.fixture(scope="module")
def ik_reference(
    tests_setup,
) -> tuple[KinDynComputations, RobotCfg, np.ndarray, np.ndarray]:
    """Expose kd, robot_cfg, H_ref and q_ref (clamped to joint limits) from tests_setup."""
    robot_cfg, state = tests_setup
    kd = KinDynComputations(robot_cfg.model_path, robot_cfg.joints_name_list)

    lower = np.array(
        [kd.rbdalgos.model.joints[j].limit.lower for j in robot_cfg.joints_name_list]
    )
    upper = np.array(
        [kd.rbdalgos.model.joints[j].limit.upper for j in robot_cfg.joints_name_list]
    )
    q_ref = np.clip(state.joints_pos, lower, upper)
    H_ref = state.H  # base pose from tests_setup

    return kd, robot_cfg, H_ref, q_ref


def test_ik_position(ik_reference):
    """Position-only targets: IK should match FK positions within tolerance."""
    kd, robot_cfg, H_ref, q_ref = ik_reference
    poses = _fk_poses(kd, H_ref, q_ref)

    ik = _build_ik_position(robot_cfg)
    ik.update_target(ROOT_LINK, poses[ROOT_LINK])
    for frame in IK_TARGET_FRAMES:
        ik.update_target_position(frame, poses[frame][0])

    noise = np.random.default_rng(0).normal(scale=0.01, size=q_ref.shape)
    ik.set_initial_guess(H_ref, q_ref + noise)
    ik.solve()
    H_sol, q_sol = ik.get_solution()

    sol_poses = _fk_poses(kd, H_sol, q_sol)
    for frame in IK_TARGET_FRAMES:
        p_des = poses[frame][0]
        p_sol = sol_poses[frame][0]
        pos_err = np.linalg.norm(p_sol - p_des)
        assert pos_err < TOL, f"[{frame}] position error too large: {pos_err:.6f} m"


def test_ik_orientation(ik_reference):
    """Orientation-only targets: IK should match FK orientations within tolerance."""
    kd, robot_cfg, H_ref, q_ref = ik_reference
    poses = _fk_poses(kd, H_ref, q_ref)

    ik = _build_ik_orientation(robot_cfg)
    ik.update_target(ROOT_LINK, poses[ROOT_LINK])
    for frame in IK_TARGET_FRAMES:
        ik.update_target_orientation(frame, poses[frame][1])

    noise = np.random.default_rng(0).normal(scale=0.01, size=q_ref.shape)
    ik.set_initial_guess(H_ref, q_ref + noise)
    ik.solve()
    H_sol, q_sol = ik.get_solution()

    sol_poses = _fk_poses(kd, H_sol, q_sol)
    for frame in IK_TARGET_FRAMES:
        R_des = poses[frame][1]
        R_sol = sol_poses[frame][1]
        R_rel = SO3.from_matrix(R_des).inverse() * SO3.from_matrix(R_sol)
        rot_err = float(np.linalg.norm(np.array(R_rel.log().vec)))
        assert rot_err < TOL, f"[{frame}] rotation error too large: {rot_err:.6f} rad"


def test_ik_pose(ik_reference):
    """Full pose targets: IK should match FK poses and joint angles within tolerance."""
    kd, robot_cfg, H_ref, q_ref = ik_reference
    poses = _fk_poses(kd, H_ref, q_ref)

    ik = _build_ik_pose(robot_cfg)
    for frame, (p, R) in poses.items():
        ik.update_target(frame, (p, R))

    noise = np.random.default_rng(0).normal(scale=0.01, size=q_ref.shape)
    ik.set_initial_guess(H_ref, q_ref + noise)
    ik.solve()
    H_sol, q_sol = ik.get_solution()

    sol_poses = _fk_poses(kd, H_sol, q_sol)
    for frame in IK_TARGET_FRAMES:
        p_des, R_des = poses[frame]
        p_sol, R_sol = sol_poses[frame]

        pos_err = np.linalg.norm(p_sol - p_des)
        R_rel = SO3.from_matrix(R_des).inverse() * SO3.from_matrix(R_sol)
        rot_err = float(np.linalg.norm(np.array(R_rel.log().vec)))

        assert pos_err < TOL, f"[{frame}] position error too large: {pos_err:.6f} m"
        assert rot_err < TOL, f"[{frame}] rotation error too large: {rot_err:.6f} rad"

    joint_err = np.linalg.norm(q_sol - q_ref)
    assert joint_err < TOL, f"joint error too large: {joint_err:.6f} rad"


def _ik(urdf: str) -> InverseKinematics:
    settings = {"ipopt": {"print_level": 0}, "print_time": False}
    ik = InverseKinematics(urdf, ["joint"], solver_settings=settings)
    ik.add_target_pose("base", weight=100.0)
    ik.add_target_orientation("child")
    return ik


def _aim(ik: InverseKinematics, angle: float) -> None:
    ik.update_target_orientation("child", Rotation.from_euler("y", angle).as_matrix())


@pytest.mark.parametrize(
    "urdf",
    [
        two_link_urdf("continuous", '<limit effort="3" velocity="4"/>'),
        two_link_urdf("continuous", ""),
    ],
)
def test_ik_moves_continuous_joints(urdf):
    ik = _ik(urdf)
    _aim(ik, 0.5)
    ik.solve()
    _, q = ik.get_solution()
    assert q.shape == (1,)
    assert q == pytest.approx([0.5], abs=1e-3)


def test_ik_supports_infinite_limits():
    ik = InverseKinematics(
        two_link_urdf("prismatic", ""),
        ["joint"],
        solver_settings={"ipopt.print_level": 0},
    )
    ik.add_target_pose("base", weight=100.0)
    ik.add_target_position("child")
    ik.update_target_position("child", np.array([0.0, 3.0, 1.0]))
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([3.0], abs=1e-3)


def test_ik_joint_limits_are_replaced():
    ik = _ik(
        two_link_urdf(limit='<limit lower="-0.1" upper="0.1" effort="1" velocity="1"/>')
    )
    ik.set_joint_limits([-1.0], [1.0])
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)

    ik = _ik(two_link_urdf())
    ik.set_joint_limit("joint", -0.2, 0.2)
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.2], abs=1e-3)


def test_ik_initial_guess_after_the_first_solution():
    ik = _ik(two_link_urdf())
    guesses = []
    solve = ik.opti.solve

    def record_guess_and_solve():
        guesses.append(ik.opti.debug.value(ik.joint_pos, ik.opti.initial()))
        return solve()

    ik.opti.solve = record_guess_and_solve
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_opti().stats()["success"]
    solution = ik.get_solution()[1][0]
    ik.solve()
    ik.set_initial_guess(np.eye(4), np.array([0.123]))
    ik.solve()
    assert guesses == pytest.approx([0.0, solution, 0.123])


def test_ik_reset():
    ik = _ik(two_link_urdf())
    _aim(ik, 0.5)
    ik.solve()
    ik.set_initial_guess(np.eye(4), np.array([0.123]))
    ik.reset()
    with pytest.raises(RuntimeError):
        ik.get_solution()
    initial = ik.opti.debug.value(ik.joint_pos, ik.opti.initial())
    assert initial == pytest.approx(0.0)
    ik.solve()  # The targets are kept.
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


@pytest.mark.parametrize(
    "weight, rotation_weight", [(2.0, None), (2.0, 5.0), (2.0, 0.0)]
)
def test_ik_pose_target_weights(weight, rotation_weight):
    ik = InverseKinematics(two_link_urdf(), ["joint"])
    ik.add_target_pose("base", weight=weight, rotation_weight=rotation_weight)
    angle = 0.5
    R = Rotation.from_euler("z", angle).as_matrix()
    ik.update_target_pose("base", np.array([0.0, 3.0, 0.0]), R)
    cost = ik.opti.debug.value(ik.cost_terms[0], ik.opti.initial())
    expected_weight = weight if rotation_weight is None else rotation_weight
    expected = weight * 9.0 + expected_weight * 2 * (1 - np.cos(angle))
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("angle", [0.0, 1e-4, 0.5, 2.0, 3.1])
@pytest.mark.parametrize("rotation_error", RotationError)
def test_ik_rotation_error(rotation_error, angle):
    ik = InverseKinematics(two_link_urdf(), ["joint"])
    ik.add_target_orientation("base", weight=3.0, rotation_error=rotation_error)
    R = Rotation.from_rotvec(angle * np.array([0.6, 0.0, 0.8])).as_matrix()
    ik.update_target_orientation("base", R)
    is_chordal = rotation_error is RotationError.CHORDAL
    expected = 2 * (1 - np.cos(angle)) if is_chordal else angle**2
    hessian, gradient = cs.hessian(ik.cost_terms[0], ik.base_quat)
    cost, gradient, hessian = (
        ik.opti.debug.value(x, ik.opti.initial())
        for x in (ik.cost_terms[0], cs.densify(gradient), cs.densify(hessian))
    )
    assert cost == pytest.approx(3.0 * expected, abs=1e-8)
    assert np.isfinite(gradient).all() and np.isfinite(hessian).all()


@pytest.mark.parametrize("as_soft_constraint", [True, False])
@pytest.mark.parametrize("rotation_error", RotationError)
def test_ik_solves_with_each_rotation_error(rotation_error, as_soft_constraint):
    ik = InverseKinematics(two_link_urdf(), ["joint"])
    ik.add_target_pose("base", weight=100.0, rotation_error=rotation_error)
    ik.add_target_orientation(
        "child", as_soft_constraint=as_soft_constraint, rotation_error=rotation_error
    )
    _aim(ik, 0.5)
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


def test_ik_regularization_terms_share_the_target():
    ik = InverseKinematics(two_link_urdf(), ["joint"])
    ik.add_target_pose("base")
    ik.add_joint_regularization(1.0)
    ik.add_joint_regularization(1.0)
    ik.update_joint_regularization(np.array([0.5]))
    ik.solve()
    assert ik.get_solution()[1] == pytest.approx([0.5], abs=1e-3)


def test_ik_regularization_cannot_be_added_after_the_first_solution():
    ik = _ik(two_link_urdf())
    ik.solve()
    with pytest.raises(RuntimeError):
        ik.add_joint_regularization()
