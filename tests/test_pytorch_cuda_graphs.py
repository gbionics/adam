"""The methods of adam can be recorded in a CUDA graph, together with their gradient."""

import icub_models
import pytest
import torch

from adam.pytorch import KinDynComputations

if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

FRAME, BATCH = "l_sole", 4


@pytest.fixture(scope="module")
def kin_dyn():
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    return KinDynComputations(urdf, device="cuda", dtype=torch.float64)


METHODS = {
    "forward_kinematics": lambda k, H, q, v, dq, x: k.forward_kinematics(FRAME, H, q),
    "jacobian": lambda k, H, q, v, dq, x: k.jacobian(FRAME, H, q),
    "jacobian_dot": lambda k, H, q, v, dq, x: k.jacobian_dot(FRAME, H, q, v, dq),
    "mass_matrix": lambda k, H, q, v, dq, x: k.mass_matrix(H, q),
    "centroidal_momentum": lambda k, H, q, v, dq, x: k.centroidal_momentum_matrix(H, q),
    "CoM_position": lambda k, H, q, v, dq, x: k.CoM_position(H, q),
    "bias_force": lambda k, H, q, v, dq, x: k.bias_force(H, q, v, dq),
    "inverse_dynamics": lambda k, H, q, v, dq, x: k.inverse_dynamics(
        H, q, v, dq, v, x, {FRAME: v}
    ),
    "aba": lambda k, H, q, v, dq, x: k.aba(H, q, v, dq, x, {FRAME: v}),
}


@pytest.mark.parametrize("method", METHODS)
def test_record_and_replay(kin_dyn, method):
    torch.manual_seed(0)

    def random(size):
        return 0.3 * torch.randn(BATCH, size, dtype=torch.float64, device="cuda")

    H = torch.eye(4, dtype=torch.float64, device="cuda").repeat(BATCH, 1, 1)
    q = random(kin_dyn.NDoF).requires_grad_()
    others = random(6), random(kin_dyn.NDoF), random(kin_dyn.NDoF)

    def compute():
        output = METHODS[method](kin_dyn, H, q, *others)
        return output.detach(), torch.autograd.grad(output.square().sum(), q)[0]

    compute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        recorded = compute()
    with torch.no_grad():
        q.copy_(random(kin_dyn.NDoF))
    graph.replay()
    for actual, expected in zip(recorded, compute()):
        torch.testing.assert_close(actual, expected)
