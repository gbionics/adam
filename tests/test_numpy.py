import numpy as np
import pytest
from conftest import RobotCfg, State
from scipy.spatial.transform import Rotation

from adam import Representations
from adam.numpy import KinDynComputations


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
    adam_mass_matrix = adam_kin_dyn.mass_matrix(state.H, state.joints_pos)
    assert adam_mass_matrix - idyn_mass_matrix == pytest.approx(0.0, abs=1e-5)


def test_CMM(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_cmm = robot_cfg.idyn_function_values.centroidal_momentum_matrix
    adam_cmm = adam_kin_dyn.centroidal_momentum_matrix(state.H, state.joints_pos)
    assert adam_cmm - idyn_cmm == pytest.approx(0.0, abs=1e-5)


def test_CoM_pos(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_com = robot_cfg.idyn_function_values.CoM_position
    adam_com = adam_kin_dyn.CoM_position(state.H, state.joints_pos)
    assert adam_com - idyn_com == pytest.approx(0.0, abs=1e-5)


def test_CoM_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_com_jacobian = robot_cfg.idyn_function_values.CoM_jacobian
    adam_com_jacobian = adam_kin_dyn.CoM_jacobian(state.H, state.joints_pos)
    assert adam_com_jacobian - idyn_com_jacobian == pytest.approx(0.0, abs=1e-5)


def test_total_mass(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_total_mass = robot_cfg.idyn_function_values.total_mass
    assert adam_kin_dyn.get_total_mass() - idyn_total_mass == pytest.approx(
        0.0, abs=1e-5
    )


def test_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian
    adam_jacobian = adam_kin_dyn.jacobian("l_sole", state.H, state.joints_pos)
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.jacobian_non_actuated
    adam_jacobian = adam_kin_dyn.jacobian("head", state.H, state.joints_pos)
    assert adam_jacobian - idyn_jacobian == pytest.approx(0.0, abs=1e-5)


def test_jacobian_dot(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian_dot_nu = robot_cfg.idyn_function_values.jacobian_dot_nu
    adam_jacobian_dot_nu = adam_kin_dyn.jacobian_dot(
        "l_sole", state.H, state.joints_pos, state.base_vel, state.joints_vel
    ) @ np.concatenate((state.base_vel, state.joints_vel))
    assert idyn_jacobian_dot_nu - adam_jacobian_dot_nu == pytest.approx(0.0, abs=1e-5)


def test_relative_jacobian(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_jacobian = robot_cfg.idyn_function_values.relative_jacobian
    adam_jacobian = adam_kin_dyn.relative_jacobian("l_sole", state.joints_pos)
    assert idyn_jacobian - adam_jacobian == pytest.approx(0.0, abs=1e-5)


def test_fk(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics
    adam_H = adam_kin_dyn.forward_kinematics("l_sole", state.H, state.joints_pos)
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_fk_non_actuated(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_H = robot_cfg.idyn_function_values.forward_kinematics_non_actuated
    adam_H = adam_kin_dyn.forward_kinematics("head", state.H, state.joints_pos)
    assert idyn_H - adam_H == pytest.approx(0.0, abs=1e-5)


def test_bias_force(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_h = robot_cfg.idyn_function_values.bias_force
    adam_h = adam_kin_dyn.bias_force(
        state.H, state.joints_pos, state.base_vel, state.joints_vel
    )
    assert idyn_h - adam_h == pytest.approx(0.0, abs=1e-4)


def test_coriolis_matrix(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_coriolis = robot_cfg.idyn_function_values.coriolis_term
    adam_coriolis = adam_kin_dyn.coriolis_term(
        state.H, state.joints_pos, state.base_vel, state.joints_vel
    )
    assert idyn_coriolis - adam_coriolis == pytest.approx(0.0, abs=1e-4)


def test_gravity_term(setup_test):
    adam_kin_dyn, robot_cfg, state = setup_test
    idyn_gravity = robot_cfg.idyn_function_values.gravity_term
    adam_gravity = adam_kin_dyn.gravity_term(state.H, state.joints_pos)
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

    adam_qdd = adam_kin_dyn.aba(
        base_transform=H,
        joint_positions=joints_pos,
        base_velocity=base_vel,
        joint_velocities=joints_vel,
        joint_torques=torques,
        external_wrenches=wrenches,
    )

    M = adam_kin_dyn.mass_matrix(H, joints_pos)
    h = adam_kin_dyn.bias_force(H, joints_pos, base_vel, joints_vel)

    generalized_external_wrenches = np.zeros(6 + len(joints_pos))
    for frame, wrench in wrenches.items():
        J = adam_kin_dyn.jacobian(frame, H, joints_pos)
        generalized_external_wrenches += J.T @ wrench

    base_wrench = np.zeros(6)
    full_tau = np.concatenate([base_wrench, torques])
    residual = M @ adam_qdd + h - full_tau - generalized_external_wrenches

    assert residual == pytest.approx(0.0, abs=1e-4)


def test_tree_reversed(setup_test):
    adam_kin_dyn, _, _ = setup_test
    tree = adam_kin_dyn.rbdalgos.model.tree
    forward_names = [node.name for node in tree]
    reverse_names = [node.name for node in reversed(tree)]
    assert reverse_names == list(reversed(forward_names))


def _integrate_base(H, velocity, dt, representation):
    """Move the base with a constant twist in the given representation."""
    linear, angular = velocity[:3] * dt, velocity[3:] * dt
    step = np.eye(4)
    step[:3, :3] = Rotation.from_rotvec(angular).as_matrix()
    if representation == Representations.MIXED_REPRESENTATION:
        moved = H.copy()
        moved[:3, :3] = step[:3, :3] @ H[:3, :3]
        moved[:3, 3] += linear
        return moved
    # First order in dt, which is enough for central differences.
    step[:3, 3] = linear
    if representation == Representations.BODY_FIXED_REPRESENTATION:
        return H @ step
    return step @ H


def test_jacobian_dot_is_the_derivative_of_the_jacobian(setup_test):
    """Every column is checked, not only the product with the velocity."""
    kd, robot_cfg, state = setup_test
    dt = 1e-6

    def jacobian_at(time):
        H = _integrate_base(
            state.H, state.base_vel, time, robot_cfg.velocity_representation
        )
        return kd.jacobian("l_sole", H, state.joints_pos + time * state.joints_vel)

    expected = (jacobian_at(dt) - jacobian_at(-dt)) / (2 * dt)
    J_dot = kd.jacobian_dot(
        "l_sole", state.H, state.joints_pos, state.base_vel, state.joints_vel
    )
    scale = max(1.0, np.abs(expected).max())
    np.testing.assert_allclose(J_dot, expected, atol=1e-6 * scale)


def test_batched_aba_matches_single_evaluations(setup_test):
    kd, _, state = setup_test
    scales = np.array([0.5, 1.0, 1.5])
    q, dq = np.outer(scales, state.joints_pos), np.outer(scales, state.joints_vel)
    tau = np.outer(scales, np.ones(kd.NDoF))
    batched = kd.aba(state.H, q, state.base_vel, dq, tau)
    single = [
        kd.aba(state.H, q[i], state.base_vel, dq[i], tau[i]) for i in range(len(scales))
    ]
    np.testing.assert_allclose(batched, np.stack(single))


def test_to_numpy_singledispatch_across_backends():
    import casadi as cs
    import torch

    import adam.casadi  # noqa: F401
    import adam.pytorch  # noqa: F401
    from adam.casadi.casadi_like import SpatialMath
    from adam.core.array_ops import to_numpy

    np.testing.assert_allclose(to_numpy(torch.tensor([1.0, 2.0])), [1.0, 2.0])
    np.testing.assert_allclose(to_numpy(cs.DM([3.0, 4.0])).ravel(), [3.0, 4.0])
    np.testing.assert_allclose(to_numpy(cs.SX([5.0, 6.0])).ravel(), [5.0, 6.0])
    np.testing.assert_allclose(to_numpy(cs.MX([7.0, 8.0])).ravel(), [7.0, 8.0])
    vec = SpatialMath().as_vector([1.5, 2.5, 3.5])
    assert to_numpy(vec).shape == (3,)
    np.testing.assert_allclose(to_numpy(vec), [1.5, 2.5, 3.5])

    class _FakeCudaGradArray:
        def __init__(self, arr):
            self._arr = arr
            self.detached = False
            self.moved_to_cpu = False

        def detach(self):
            self.detached = True
            return self

        def cpu(self):
            self.moved_to_cpu = True
            return self

        def numpy(self):
            assert self.detached and self.moved_to_cpu
            return self._arr

    fake = _FakeCudaGradArray(np.array([9.0, 10.0]))
    np.testing.assert_allclose(to_numpy(fake), [9.0, 10.0])


def test_rotated_prismatic_joint_matches_idyntree():
    import idyntree.bindings as idyn

    from adam.core.constants import Representations

    urdf = """
    <robot name="rotated_prismatic">
      <link name="base">
        <inertial>
          <mass value="2.0"/>
          <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.2" iyz="0" izz="0.3"/>
        </inertial>
      </link>
      <link name="slider">
        <inertial>
          <mass value="1.5"/>
          <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.07"/>
        </inertial>
      </link>
      <joint name="j_slide" type="prismatic">
        <parent link="base"/>
        <child link="slider"/>
        <origin xyz="0.1 0.2 0.3" rpy="0.4 0.5 0.6"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.0" upper="1.0" effort="50.0" velocity="2.0"/>
      </joint>
    </robot>
    """
    kd = KinDynComputations.from_urdf(urdf, ["j_slide"])
    kd.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)

    ml = idyn.ModelLoader()
    assert ml.loadModelFromString(urdf)
    ikd = idyn.KinDynComputations()
    assert ikd.loadRobotModel(ml.model())
    ikd.setFrameVelocityRepresentation(idyn.MIXED_REPRESENTATION)

    q = np.array([0.45])
    qd = np.array([-0.3])
    s = idyn.VectorDynSize(1)
    s[0] = q[0]
    ds = idyn.VectorDynSize(1)
    ds[0] = qd[0]
    g = idyn.Vector3()
    g[0], g[1], g[2] = 0.0, 0.0, -9.80665
    assert ikd.setRobotState(idyn.Transform.Identity(), s, idyn.Twist.Zero(), ds, g)

    fk = kd.forward_kinematics("slider", np.eye(4), q)
    fk_idyn = ikd.getWorldTransform("slider").asHomogeneousTransform().toNumPy()
    np.testing.assert_allclose(fk, fk_idyn, atol=1e-7)

    J_idyn = idyn.MatrixDynSize(6, 7)
    assert ikd.getFrameFreeFloatingJacobian("slider", J_idyn)
    np.testing.assert_allclose(
        kd.jacobian("slider", np.eye(4), q), J_idyn.toNumPy(), atol=1e-7
    )

    M_idyn = idyn.MatrixDynSize(7, 7)
    assert ikd.getFreeFloatingMassMatrix(M_idyn)
    np.testing.assert_allclose(
        kd.mass_matrix(np.eye(4), q), M_idyn.toNumPy(), atol=1e-7
    )

    h_idyn = idyn.FreeFloatingGeneralizedTorques(ml.model())
    assert ikd.generalizedBiasForces(h_idyn)
    h_ref = np.concatenate(
        [h_idyn.baseWrench().toNumPy(), h_idyn.jointTorques().toNumPy()]
    )
    np.testing.assert_allclose(
        kd.bias_force(np.eye(4), q, np.zeros(6), qd), h_ref, atol=1e-7
    )

    # Verify batched prismatic transforms match unbatched
    H_batch = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    q_batch = np.array([[0.45], [-0.2]])
    fk_batch = kd.forward_kinematics("slider", H_batch, q_batch)
    np.testing.assert_allclose(fk_batch[0], fk, atol=1e-12)


@pytest.mark.parametrize("joint_type", ["revolute", "prismatic"])
@pytest.mark.parametrize(
    "axis_tag, unit_axis",
    [
        ('<axis xyz="1 1 0"/>', np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)),
        ("", np.array([1.0, 0.0, 0.0])),
    ],
    ids=["not_unit", "missing"],
)
def test_joint_axis_is_normalized(tmp_path, joint_type, axis_tag, unit_axis):
    link = """<link name="{}"><inertial><mass value="1"/>
        <inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial></link>"""
    urdf = tmp_path / "robot.urdf"
    urdf.write_text(f"""<robot name="robot">{link.format("base")}{link.format("tip")}
        <joint name="joint" type="{joint_type}">
          <parent link="base"/><child link="tip"/>{axis_tag}
          <limit lower="-1" upper="1" effort="1" velocity="1"/>
        </joint></robot>""")
    q = 0.7
    expected = np.eye(4)
    if joint_type == "revolute":
        expected[:3, :3] = Rotation.from_rotvec(q * unit_axis).as_matrix()
    else:
        expected[:3, 3] = q * unit_axis
    kin_dyn = KinDynComputations(str(urdf), ["joint"])
    H = kin_dyn.forward_kinematics("tip", np.eye(4), np.array([q]))
    np.testing.assert_allclose(H, expected, atol=1e-12)
