import icub_models
import pytest
import torch
from conftest import KINDYN_METHODS, REDUCED_JOINTS

from adam.parametric.pytorch import KinDynComputationsParametric
from adam.pytorch import KinDynComputations


@pytest.fixture(scope="module")
def kin_dyn(device):
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    return KinDynComputations(urdf, REDUCED_JOINTS, device=device, dtype=torch.float32)


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def _inputs(device):
    generator = torch.Generator().manual_seed(0)
    n = len(REDUCED_JOINTS)
    H = torch.eye(4, dtype=torch.float32).repeat(3, 1, 1)
    vectors = [
        torch.randn(3, size, generator=generator, dtype=torch.float32)
        for size in (n, 6, n, n)
    ]
    return [x.to(device).requires_grad_() for x in (H, *vectors)]


@pytest.mark.parametrize("name", KINDYN_METHODS)
def test_autocast_does_not_change_values_and_gradients(kin_dyn, device, name):
    expected_inputs, inputs = _inputs(device), _inputs(device)
    expected = KINDYN_METHODS[name](kin_dyn, *expected_inputs)
    expected.sum().backward()
    with _autocast(device):
        value = KINDYN_METHODS[name](kin_dyn, *inputs)
    value.sum().backward()

    assert value.dtype == torch.float32
    assert torch.equal(value, expected)
    for x, expected_x in zip(inputs, expected_inputs):
        assert (x.grad is None) == (expected_x.grad is None)
        assert x.grad is None or torch.equal(x.grad, expected_x.grad)


def test_autocast_does_not_change_the_model(device):
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    expected = KinDynComputations(
        urdf, REDUCED_JOINTS, device=device, dtype=torch.float32
    )
    with _autocast(device):
        kin_dyn = KinDynComputations(
            urdf, REDUCED_JOINTS, device=device, dtype=torch.float32
        )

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
        robot_cfg.model_path,
        REDUCED_JOINTS,
        ["chest"],
        device=device,
        dtype=torch.float32,
    )
    H, s, *_ = _inputs(device)
    H, s = H[0], s[0]
    length = torch.tensor([1.1], dtype=torch.float32, device=device)
    density = torch.tensor([628.0], dtype=torch.float32, device=device)
    expected = kin_dyn.mass_matrix(H, s, length, density)
    with _autocast(device):
        value = kin_dyn.mass_matrix(H, s, length, density)
    assert torch.equal(value, expected)
