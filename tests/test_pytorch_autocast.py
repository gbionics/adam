import icub_models
import pytest
import torch

from adam.parametric.pytorch import KinDynComputationsParametric
from adam.pytorch import KinDynComputations

JOINTS = ["torso_pitch", "l_shoulder_pitch", "l_elbow", "l_hip_pitch", "l_knee"]
FRAME = "l_sole"
METHODS = {
    "mass_matrix": lambda kd, H, s, v, sd, tau: kd.mass_matrix(H, s),
    "centroidal_momentum_matrix": lambda kd, H, s, v, sd, tau: (
        kd.centroidal_momentum_matrix(H, s)
    ),
    "forward_kinematics": lambda kd, H, s, v, sd, tau: (
        kd.forward_kinematics(FRAME, H, s)
    ),
    "link_poses": lambda kd, H, s, v, sd, tau: kd.link_poses(H, s)["head"],
    "jacobian": lambda kd, H, s, v, sd, tau: kd.jacobian(FRAME, H, s),
    "relative_jacobian": lambda kd, H, s, v, sd, tau: kd.relative_jacobian(FRAME, s),
    "jacobian_dot": lambda kd, H, s, v, sd, tau: kd.jacobian_dot(FRAME, H, s, v, sd),
    "CoM_position": lambda kd, H, s, v, sd, tau: kd.CoM_position(H, s),
    "CoM_jacobian": lambda kd, H, s, v, sd, tau: kd.CoM_jacobian(H, s),
    "bias_force": lambda kd, H, s, v, sd, tau: kd.bias_force(H, s, v, sd),
    "coriolis_term": lambda kd, H, s, v, sd, tau: kd.coriolis_term(H, s, v, sd),
    "gravity_term": lambda kd, H, s, v, sd, tau: kd.gravity_term(H, s),
    "aba": lambda kd, H, s, v, sd, tau: kd.aba(H, s, v, sd, tau),
}


@pytest.fixture(scope="module")
def kin_dyn(device):
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    return KinDynComputations(urdf, JOINTS, device=device, dtype=torch.float32)


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def _inputs(device):
    generator = torch.Generator().manual_seed(0)
    n = len(JOINTS)
    H = torch.eye(4, dtype=torch.float32).repeat(3, 1, 1)
    vectors = [
        torch.randn(3, size, generator=generator, dtype=torch.float32)
        for size in (n, 6, n, n)
    ]
    return [x.to(device).requires_grad_() for x in (H, *vectors)]


@pytest.mark.parametrize("name", METHODS)
def test_autocast_does_not_change_values_and_gradients(kin_dyn, device, name):
    expected_inputs, inputs = _inputs(device), _inputs(device)
    expected = METHODS[name](kin_dyn, *expected_inputs)
    expected.sum().backward()
    with _autocast(device):
        value = METHODS[name](kin_dyn, *inputs)
    value.sum().backward()

    assert value.dtype == torch.float32
    assert torch.equal(value, expected)
    for x, expected_x in zip(inputs, expected_inputs):
        assert (x.grad is None) == (expected_x.grad is None)
        assert x.grad is None or torch.equal(x.grad, expected_x.grad)


def test_autocast_does_not_change_the_model(device):
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    expected = KinDynComputations(urdf, JOINTS, device=device, dtype=torch.float32)
    with _autocast(device):
        kin_dyn = KinDynComputations(urdf, JOINTS, device=device, dtype=torch.float32)

    def assert_same_inertias():
        for body, expected_body in zip(kin_dyn.model.bodies, expected.model.bodies):
            assert torch.equal(body.inertia, expected_body.inertia)

    assert_same_inertias()
    expected.set_root_link("l_ankle_2")
    with _autocast(device):
        kin_dyn.set_root_link("l_ankle_2")
    assert_same_inertias()


def test_autocast_does_not_change_the_parametric_model(tests_setup, device):
    robot_cfg, _ = tests_setup
    if robot_cfg.robot_name != "StickBot":
        pytest.skip("the parametric links are described in StickBot only")
    kin_dyn = KinDynComputationsParametric(
        robot_cfg.model_path, JOINTS, ["chest"], device=device, dtype=torch.float32
    )
    H, s, *_ = _inputs(device)
    H, s = H[0], s[0]
    length = torch.tensor([1.1], dtype=torch.float32, device=device)
    density = torch.tensor([628.0], dtype=torch.float32, device=device)
    expected = kin_dyn.mass_matrix(H, s, length, density)
    with _autocast(device):
        value = kin_dyn.mass_matrix(H, s, length, density)
    assert torch.equal(value, expected)
