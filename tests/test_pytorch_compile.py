import icub_models
import pytest
import torch

from adam.core.constants import Representations
from adam.pytorch import KinDynComputations

JOINTS = [
    "torso_pitch",
    "torso_roll",
    "torso_yaw",
    "l_shoulder_pitch",
    "l_shoulder_roll",
    "l_shoulder_yaw",
    "l_elbow",
    "r_shoulder_pitch",
    "r_shoulder_roll",
    "r_shoulder_yaw",
    "r_elbow",
    "l_hip_pitch",
    "l_hip_roll",
    "l_hip_yaw",
    "l_knee",
    "l_ankle_pitch",
    "l_ankle_roll",
    "r_hip_pitch",
    "r_hip_roll",
    "r_hip_yaw",
    "r_knee",
    "r_ankle_pitch",
    "r_ankle_roll",
]


@pytest.fixture(scope="module")
def kd_cpu():
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    return KinDynComputations(
        urdf, JOINTS, device=torch.device("cpu"), dtype=torch.float64
    )


def _make_inputs(ndof: int, batch: int | None, requires_grad: bool = False):
    gen = torch.Generator().manual_seed(42)
    shape = () if batch is None else (batch,)
    H = torch.eye(4, dtype=torch.float64).expand(shape + (4, 4)).clone()
    H[..., :3, 3] = torch.randn(shape + (3,), generator=gen, dtype=torch.float64) * 0.2
    s = torch.randn(shape + (ndof,), generator=gen, dtype=torch.float64) * 0.3
    vb = torch.randn(shape + (6,), generator=gen, dtype=torch.float64) * 0.2
    sd = torch.randn(shape + (ndof,), generator=gen, dtype=torch.float64) * 0.2
    tau = torch.randn(shape + (ndof,), generator=gen, dtype=torch.float64) * 5.0
    if requires_grad:
        H.requires_grad_(True)
        s.requires_grad_(True)
        vb.requires_grad_(True)
        sd.requires_grad_(True)
        tau.requires_grad_(True)
    return H, s, vb, sd, tau


@pytest.mark.parametrize("batch", [None, 4])
def test_torch_compile_fullgraph_all_methods(kd_cpu, batch):
    """All core KinDynComputations methods compile with fullgraph=True (no graph breaks)."""
    kd_cpu.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)
    H, s, vb, sd, tau = _make_inputs(kd_cpu.NDoF, batch=batch)

    # Use eager backend for fast, deterministic Dynamo fullgraph verification
    cases = [
        (lambda H, s: kd_cpu.forward_kinematics("l_sole", H, s), (H, s)),
        (lambda H, s: kd_cpu.jacobian("l_sole", H, s), (H, s)),
        (lambda s: kd_cpu.relative_jacobian("l_sole", s), (s,)),
        (
            lambda H, s, vb, sd: kd_cpu.jacobian_dot("l_sole", H, s, vb, sd),
            (H, s, vb, sd),
        ),
        (kd_cpu.CoM_position, (H, s)),
        (kd_cpu.CoM_jacobian, (H, s)),
        (kd_cpu.mass_matrix, (H, s)),
        (kd_cpu.centroidal_momentum_matrix, (H, s)),
        (kd_cpu.bias_force, (H, s, vb, sd)),
        (kd_cpu.coriolis_term, (H, s, vb, sd)),
        (kd_cpu.gravity_term, (H, s)),
        (kd_cpu.inverse_dynamics, (H, s, vb, sd, vb, tau)),
        (kd_cpu.aba, (H, s, vb, sd, tau)),
    ]

    for fn, args in cases:
        eager_out = fn(*args)
        compiled_fn = torch.compile(fn, backend="eager", fullgraph=True)
        compiled_out = compiled_fn(*args)
        assert torch.allclose(eager_out, compiled_out, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "representation",
    [
        Representations.MIXED_REPRESENTATION,
        Representations.BODY_FIXED_REPRESENTATION,
        Representations.INERTIAL_FIXED_REPRESENTATION,
    ],
)
def test_torch_compile_fullgraph_representations(kd_cpu, representation):
    """Fullgraph compilation works across all three velocity representations."""
    kd_cpu.set_frame_velocity_representation(representation)
    H, s, vb, sd, tau = _make_inputs(kd_cpu.NDoF, batch=4)
    w_sole = torch.randn(4, 6, dtype=torch.float64)
    w_torso = torch.randn(4, 6, dtype=torch.float64)
    for fn, args in (
        (kd_cpu.CoM_jacobian, (H, s)),
        (kd_cpu.bias_force, (H, s, vb, sd)),
        (kd_cpu.aba, (H, s, vb, sd, tau)),
        (
            lambda H, s, vb, sd, tau, w1, w2: kd_cpu.aba(
                H, s, vb, sd, tau, external_wrenches={"l_sole": w1, "torso_1": w2}
            ),
            (H, s, vb, sd, tau, w_sole, w_torso),
        ),
    ):
        eager_out = fn(*args)
        compiled_out = torch.compile(fn, backend="eager", fullgraph=True)(*args)
        assert torch.allclose(eager_out, compiled_out, atol=1e-10, rtol=1e-10)


def test_torch_compile_inductor_forward_and_backward(kd_cpu):
    """Verify full Inductor compilation + autograd backward matches eager."""
    kd_cpu.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)

    def loss_fn(H, s):
        fk = kd_cpu.forward_kinematics("l_sole", H, s)
        M = kd_cpu.mass_matrix(H, s)
        return fk.sum() + M.sum()

    H_e, s_e, _, _, _ = _make_inputs(kd_cpu.NDoF, batch=4, requires_grad=True)
    H_c = H_e.detach().clone().requires_grad_(True)
    s_c = s_e.detach().clone().requires_grad_(True)

    loss_e = loss_fn(H_e, s_e)
    loss_e.backward()

    compiled_loss = torch.compile(loss_fn, fullgraph=True)
    loss_c = compiled_loss(H_c, s_c)
    loss_c.backward()

    assert torch.allclose(loss_e, loss_c, atol=1e-8, rtol=1e-8)
    assert torch.allclose(H_e.grad, H_c.grad, atol=1e-8, rtol=1e-8)
    assert torch.allclose(s_e.grad, s_c.grad, atol=1e-8, rtol=1e-8)


def test_torch_compile_parametric_fullgraph_and_backward():
    """Parametric KinDynComputations compiles with fullgraph=True and differentiates morphology."""
    from conftest import get_robot_model_path

    from adam.parametric.pytorch import KinDynComputationsParametric

    urdf = get_robot_model_path("StickBot")
    kd_param = KinDynComputationsParametric(
        urdf,
        ["torso_pitch", "torso_roll"],
        ["chest"],
        device=torch.device("cpu"),
        dtype=torch.float64,
    )

    def loss_fn(H, s, lm, dens):
        fk = kd_param.forward_kinematics("l_sole", H, s, lm, dens)
        M = kd_param.mass_matrix(H, s, lm, dens)
        return fk.sum() + M.sum()

    H_e = torch.eye(4, dtype=torch.float64)
    s_e = torch.tensor([0.1, -0.2], dtype=torch.float64, requires_grad=True)
    lm_e = torch.tensor([1.1], dtype=torch.float64, requires_grad=True)
    dens_e = torch.tensor([628.0], dtype=torch.float64, requires_grad=True)

    s_c = s_e.detach().clone().requires_grad_(True)
    lm_c = lm_e.detach().clone().requires_grad_(True)
    dens_c = dens_e.detach().clone().requires_grad_(True)

    loss_e = loss_fn(H_e, s_e, lm_e, dens_e)
    loss_e.backward()

    loss_c = torch.compile(loss_fn, backend="eager", fullgraph=True)(
        H_e, s_c, lm_c, dens_c
    )
    loss_c.backward()

    assert torch.allclose(loss_e, loss_c, atol=1e-10, rtol=1e-10)
    assert torch.allclose(s_e.grad, s_c.grad, atol=1e-10, rtol=1e-10)
    assert torch.allclose(lm_e.grad, lm_c.grad, atol=1e-10, rtol=1e-10)
    assert torch.allclose(dens_e.grad, dens_c.grad, atol=1e-10, rtol=1e-10)
