"""The level-batched engine against the reference algorithms, and the properties it must keep.

Every public quantity is compared with ``RBDAlgorithms`` (the per-body reference that is
itself validated against iDynTree), so these tests also pin down the representation
conventions. The remaining tests cover autodiff transforms, graph capture and numerical edge
cases that matter when the engine sits inside a training loop.
"""

import numpy as np
import pytest
from batching_utils import (
    FRAME,
    GRAVITY,
    JOINTS,
    N,
    OPS,
    REPRESENTATIONS,
    SINGULAR_URDF,
    URDF,
    Adapter,
    make_state,
    sample,
    usable_torch_cuda,
)

from adam import Representations


def reference(algos, op, H, q, v, qd, tau, g):
    zeros6, zeros_n = np.zeros(6), np.zeros(N)
    return {
        "fk": lambda: algos.forward_kinematics(FRAME, H, q),
        "jacobian": lambda: algos.jacobian(FRAME, H, q),
        "com": lambda: algos.CoM_position(H, q),
        "com_jacobian": lambda: algos.CoM_jacobian(H, q),
        "mass": lambda: algos.crba(H, q)[0],
        "cmm": lambda: algos.crba(H, q)[1],
        "bias": lambda: algos.rnea(H, q, v, qd, g),
        "coriolis": lambda: algos.rnea(H, q, v, qd, zeros6),
        "gravity": lambda: algos.rnea(H, q, zeros6, zeros_n, g),
        "aba": lambda: algos.aba(H, q, v, qd, tau, g, None),
    }[op]().array


@pytest.mark.parametrize("root", [None, "l3"], ids=["root", "rerooted"])
@pytest.mark.parametrize("batch", [(), (3,), (2, 3)], ids=str)
@pytest.mark.parametrize("rep", REPRESENTATIONS, ids=lambda r: r.name)
@pytest.mark.parametrize("op", [o for o in OPS if o != "jacobian_dot"])
def test_engine_matches_reference_algorithms(op, rep, batch, root):
    ad = Adapter("numpy")
    if root is not None:
        ad.kd.set_root_link(root)
    ad.kd.set_frame_velocity_representation(rep)
    state = make_state(np.random.default_rng(0), batch)
    args = ad.inputs(state)
    expected = reference(ad.kd.rbdalgos, op, *args, ad.kd.g)
    got = OPS[op].fn(ad.kd, *args)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


def humanoid_like_urdf(seed=0):
    """A 16-DoF tree: torso chain, two arms and two legs, random origins and inertias."""
    rng = np.random.default_rng(seed)
    fmt = lambda x: " ".join(f"{v:.6f}" for v in x)
    links, joints, actuated = [], [], []

    def link(name, massless=False):
        if massless:
            links.append(f'<link name="{name}"/>')
            return
        a = rng.normal(size=(3, 3)) * 0.1
        i = a @ a.T + 0.02 * np.eye(3)
        links.append(
            f'<link name="{name}"><inertial><origin xyz="{fmt(rng.normal(size=3) * 0.05)}"'
            f' rpy="{fmt(rng.normal(size=3) * 0.3)}"/><mass value="{rng.uniform(0.5, 3):.4f}"/>'
            f'<inertia ixx="{i[0, 0]}" ixy="{i[0, 1]}" ixz="{i[0, 2]}" iyy="{i[1, 1]}"'
            f' iyz="{i[1, 2]}" izz="{i[2, 2]}"/></inertial></link>'
        )

    def joint(name, kind, parent, child, axis="0 0 1"):
        body = ""
        if kind != "fixed":
            actuated.append(name)
            body = f'<axis xyz="{axis}"/><limit lower="-3" upper="3" effort="1" velocity="1"/>'
        joints.append(
            f'<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{fmt(rng.normal(size=3) * 0.2)}" rpy="{fmt(rng.normal(size=3))}"/>'
            f"{body}</joint>"
        )

    def limb(prefix, parent, kinds_axes):
        for k, (kind, axis) in enumerate(kinds_axes):
            child = f"{prefix}{k}"
            link(child)
            joint(f"j_{child}", kind, parent, child, axis)
            parent = child
        link(f"{prefix}_end", massless=True)
        joint(f"f_{prefix}_end", "fixed", parent, f"{prefix}_end")

    link("pelvis")
    limb("torso", "pelvis", [("revolute", "0 0 1"), ("revolute", "0 1 0")])
    for side in ("l", "r"):
        limb(f"{side}_arm", "torso1", [("revolute", "0 1 0"), ("revolute", "1 0 0"), ("revolute", "0.6 0 0.8")])
        limb(f"{side}_leg", "pelvis", [("revolute", "0 0 1"), ("revolute", "1 0 0"), ("prismatic", "0 0 1"), ("revolute", "0 1 0")])
    urdf = f'<robot name="tree">{"".join(links)}{"".join(joints)}</robot>'
    return urdf, actuated


@pytest.mark.parametrize("root", [None, "r_leg3"], ids=["root", "rerooted"])
@pytest.mark.parametrize("rep", REPRESENTATIONS, ids=lambda r: r.name)
def test_engine_matches_reference_on_a_branching_tree(rep, root):
    """Several nodes per level, siblings, a general axis and joints of every kind."""
    from adam.numpy import KinDynComputations

    urdf, joints = humanoid_like_urdf()
    kd = KinDynComputations(urdf, joints, gravity=GRAVITY)
    if root is not None:
        kd.set_root_link(root)
    kd.set_frame_velocity_representation(rep)
    algos, n = kd.rbdalgos, kd.NDoF
    assert n == 16

    rng = np.random.default_rng(7)
    state = make_state(rng, (3,))
    H = state["H"]
    q, v, qd, tau = (rng.uniform(-1, 1, (3, k)) for k in (n, 6, n, n))
    frames = [f for f in ("l_arm_end", "r_arm_end", "l_leg_end", "torso1") if f != root]
    expected = {
        "mass": algos.crba(H, q)[0],
        "cmm": algos.crba(H, q)[1],
        "com_jacobian": algos.CoM_jacobian(H, q),
        "bias": algos.rnea(H, q, v, qd, GRAVITY),
        "aba": algos.aba(H, q, v, qd, tau, GRAVITY, None),
    }
    got = {
        "mass": kd.mass_matrix(H, q),
        "cmm": kd.centroidal_momentum_matrix(H, q),
        "com_jacobian": kd.CoM_jacobian(H, q),
        "bias": kd.bias_force(H, q, v, qd),
        "aba": kd.aba(H, q, v, qd, tau),
    }
    for frame in frames:
        expected[f"jacobian {frame}"] = algos.jacobian(frame, H, q)
        got[f"jacobian {frame}"] = kd.jacobian(frame, H, q)
        expected[f"fk {frame}"] = algos.forward_kinematics(frame, H, q)
        got[f"fk {frame}"] = kd.forward_kinematics(frame, H, q)
    for name, value in expected.items():
        np.testing.assert_allclose(got[name], value.array, rtol=1e-9, atol=1e-9, err_msg=name)


def test_relative_jacobian_and_link_poses_match_reference():
    ad = Adapter("numpy")
    H, q, *_ = ad.inputs(make_state(np.random.default_rng(1), (3,)))
    algos = ad.kd.rbdalgos
    for rep in REPRESENTATIONS:
        ad.kd.set_frame_velocity_representation(rep)
        np.testing.assert_allclose(
            ad.kd.relative_jacobian("l4", q),
            algos.relative_jacobian("l4", q).array,
            atol=1e-9,
        )
    poses, expected = ad.kd.link_poses(H, q), algos.link_poses(H, q)
    assert poses.keys() == expected.keys()
    for name in poses:
        np.testing.assert_allclose(poses[name], expected[name].array, atol=1e-9)


@pytest.mark.parametrize("joint", range(N))
def test_jacobian_columns_are_the_forward_kinematics_derivative(joint):
    """The joint axes include the joint origin rotation (also for prismatic joints)."""
    ad = Adapter("numpy")
    ad.kd.set_frame_velocity_representation(Representations.MIXED_REPRESENTATION)
    state = make_state(np.random.default_rng(2), ())
    H, q, *_ = ad.inputs(state)
    eps = 1e-6
    dq = np.zeros(N)
    dq[joint] = eps
    fk = lambda q_: ad.kd.forward_kinematics(FRAME, H, q_)[:3, 3]
    numeric = (fk(q + dq) - fk(q - dq)) / (2 * eps)
    analytic = ad.kd.jacobian(FRAME, H, q)[:3, 6 + joint]
    np.testing.assert_allclose(analytic, numeric, atol=1e-7)


@pytest.mark.parametrize("rep", REPRESENTATIONS, ids=lambda r: r.name)
def test_jacobian_dot_representation_override_does_not_mutate_default(rep):
    actual, reference_kd = Adapter("numpy"), Adapter("numpy")
    state = make_state(np.random.default_rng(3), (2,))
    H, q, v, qd, _ = actual.inputs(state)
    reference_kd.kd.set_frame_velocity_representation(rep)
    expected = reference_kd.kd.jacobian_dot(FRAME, H, q, v, qd)

    default_representation = actual.kd.rbdalgos.frame_velocity_representation
    result = actual.kd.jacobian_dot(
        FRAME, H, q, v, qd, representation=rep
    )

    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-9)
    assert actual.kd.rbdalgos.frame_velocity_representation == default_representation


def test_unnormalized_joint_axis_is_rejected():
    from adam.numpy import KinDynComputations

    urdf = URDF.replace('<axis xyz="0 1 0"/>', '<axis xyz="0 2 0"/>', 1)
    with pytest.raises(ValueError, match="unit vector"):
        KinDynComputations(urdf, JOINTS)


# ------------------------------------------------------------ singular pivots


def _singular_aba(kd, xp, **kwargs):
    return kd.aba(xp.eye(4), xp.zeros(1), xp.zeros(6), xp.zeros(1), xp.zeros(1), **kwargs)


def test_aba_check_singular_is_opt_in_off_the_cpu_backends():
    torch = pytest.importorskip("torch")
    from adam.pytorch import KinDynComputations

    kd = KinDynComputations(
        SINGULAR_URDF, ["joint"], device=torch.device("cpu"), dtype=torch.float64
    )
    assert not torch.isfinite(_singular_aba(kd, torch)).all()
    with pytest.raises(np.linalg.LinAlgError, match="Singular matrix"):
        _singular_aba(kd, torch, check_singular=True)


# ----------------------------------------------------------- autodiff and jit


def test_jax_jit_follows_the_explicit_representation():
    pytest.importorskip("jax")
    import jax

    ad = Adapter("jax")
    H, q, *_ = ad.inputs(make_state(np.random.default_rng(3), (4,)))
    jitted = jax.jit(ad.kd.mass_matrix, static_argnames="representation")
    results = []
    for rep in REPRESENTATIONS:
        got = jitted(H, q, representation=rep)
        np.testing.assert_allclose(
            np.asarray(got),
            np.asarray(ad.kd.mass_matrix(H, q, representation=rep)),
            atol=1e-9,
        )
        results.append(np.asarray(got))
    assert not np.allclose(results[0], results[1])


def test_torch_vmap_jacfwd_of_aba_matches_per_sample_jacobians():
    pytest.importorskip("torch")
    import torch
    from torch.func import jacfwd, vmap

    ad = Adapter("torch")
    state = make_state(np.random.default_rng(4), (3,))
    H, q, v, qd, tau = ad.inputs(state)

    def aba(H_, q_, v_, qd_, tau_):
        return ad.kd.aba(H_, q_, v_, qd_, tau_)

    batched = vmap(jacfwd(aba, argnums=(1, 3, 4)))(H, q, v, qd, tau)
    for i in range(3):
        single = jacfwd(aba, argnums=(1, 3, 4))(H[i], q[i], v[i], qd[i], tau[i])
        for b, s in zip(batched, single):
            torch.testing.assert_close(b[i], s)


def test_torch_training_through_aba_reduces_the_loss():
    """A network supplies the torques; its gradients flow through the dynamics."""
    pytest.importorskip("torch")
    import torch

    ad = Adapter("torch")
    torch.manual_seed(0)
    state = make_state(np.random.default_rng(5), (32,))
    H, q, v, qd, _ = ad.inputs(state)
    target = ad.kd.aba(H, q, v, qd, torch.full((32, N), 0.5, dtype=ad.dtype))
    net = torch.nn.Sequential(
        torch.nn.Linear(2 * N, 32), torch.nn.Tanh(), torch.nn.Linear(32, N)
    ).to(ad.dtype)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(60):
        tau = net(torch.cat([q, qd], -1))
        loss = ((ad.kd.aba(H, q, v, qd, tau) - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


# ------------------------------------------------------------ graph capture


@pytest.mark.parametrize("op", ["mass", "cmm", "bias", "jacobian", "aba"])
def test_torch_functions_compile_without_graph_breaks(op):
    pytest.importorskip("torch")
    import torch

    ad = Adapter("torch")
    args = ad.inputs(make_state(np.random.default_rng(6), (4,)))
    fn = lambda *a: OPS[op].fn(ad.kd, *a)
    compiled = torch.compile(fn, fullgraph=True, backend="aot_eager")

    def value_and_grad(f):
        q = args[1].clone().requires_grad_()
        out = f(args[0], q, *args[2:])
        weights = torch.linspace(-1, 1, out.numel(), dtype=out.dtype).reshape(out.shape)
        (out * weights).sum().backward()
        return out.detach(), q.grad

    for got, expected in zip(value_and_grad(compiled), value_and_grad(fn)):
        torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("op", ["mass", "bias", "aba"])
def test_torch_cuda_graph_replay(op):
    torch = usable_torch_cuda()
    from adam.pytorch import KinDynComputations

    kd = KinDynComputations(
        URDF, JOINTS, device=torch.device("cuda"), dtype=torch.float32
    )

    def inputs(seed):
        state = make_state(np.random.default_rng(seed), (8,))
        return [
            torch.as_tensor(state[k], dtype=torch.float32, device="cuda")
            for k in ("H", "q", "v", "qd", "tau")
        ]

    static = inputs(0)
    fn = lambda *a: OPS[op].fn(kd, *a)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*static)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(*static)

    for seed in (1, 2):
        new = inputs(seed)
        for dst, src in zip(static, new):
            dst.copy_(src)
        graph.replay()
        torch.testing.assert_close(out, fn(*new))
