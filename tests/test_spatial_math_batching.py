"""Direct tests of the joint transforms in ``adam.core.spatial_math``.

Every batched result is compared with (a) stacking independent unbatched
evaluations and (b) an independent NumPy reference written in this file.
"""

import numpy as np
import pytest

try:  # keep float64 for JAX, as the other test modules do
    import jax

    jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

Q_SHAPES = [(), (1,), (5,), (2, 3)]
XYZ = np.array([0.1, -0.2, 0.3])
RPY = np.array([0.3, -0.5, 0.7])
AXIS = np.array([0.0, 0.6, 0.8])


def _backend(name):
    if name == "numpy":
        from adam.numpy.numpy_like import SpatialMath

        return SpatialMath(dtype=np.float64), lambda x: np.asarray(x)
    if name == "jax":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        from adam.jax.jax_like import SpatialMath

        return SpatialMath(dtype=jnp.float64), lambda x: np.asarray(x)
    if name == "torch":
        import torch
        from adam.pytorch.torch_like import SpatialMath

        return (
            SpatialMath(dtype=torch.float64),
            lambda x: x.detach().cpu().numpy(),
        )
    raise ValueError(name)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    pytest.importorskip(request.param)
    return _backend(request.param)


def _rot_rpy(rpy):
    r, p, y = rpy
    Rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    Ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    Rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def _rot_axis(axis, q):
    K = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    return np.eye(3) + np.sin(q) * K + (1 - np.cos(q)) * K @ K


def _ref_H(kind, q):
    H = np.eye(4)
    H[:3, :3] = _rot_rpy(RPY)
    H[:3, 3] = XYZ
    if kind == "revolute":
        H[:3, :3] = H[:3, :3] @ _rot_axis(AXIS, q)
    elif kind == "prismatic":
        # the axis is expressed in the joint frame, which the origin rpy rotates
        H[:3, 3] = XYZ + q * (_rot_rpy(RPY) @ AXIS)
    return H


def _call_H(math, kind, q_np):
    xyz, rpy, axis = (math.asarray(a) for a in (XYZ, RPY, AXIS))
    if kind == "fixed":
        return math.H_from_Pos_RPY(xyz, rpy)
    q = math.asarray(q_np)
    return getattr(math, f"H_{kind}_joint")(xyz, rpy, axis, q)


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "fixed"])
@pytest.mark.parametrize("q_shape", Q_SHAPES, ids=str)
def test_joint_transform_batching(backend, kind, q_shape):
    math, to_np = backend
    rng = np.random.default_rng(0)
    q = rng.uniform(-2, 2, size=q_shape)
    out = to_np(_call_H(math, kind, q))

    if kind == "fixed":
        # q is irrelevant: fixed joints must stay unbatched
        assert out.shape == (4, 4)
        np.testing.assert_allclose(out, _ref_H(kind, 0.0), rtol=1e-12, atol=1e-12)
        return

    assert out.shape == q_shape + (4, 4)
    assert out.dtype == np.float64

    for idx in np.ndindex(*q_shape):
        single = to_np(_call_H(math, kind, np.asarray(q[idx])))
        assert single.shape == (4, 4)
        np.testing.assert_allclose(out[idx], single, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            out[idx], _ref_H(kind, q[idx]), rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("kind", ["revolute", "prismatic"])
def test_joint_transform_does_not_mutate_static_inputs(backend, kind):
    math, to_np = backend
    xyz, rpy, axis = (math.asarray(a) for a in (XYZ, RPY, AXIS))
    q = math.asarray(np.linspace(-1, 1, 6).reshape(2, 3))
    fn = getattr(math, f"H_{kind}_joint")
    fn(xyz, rpy, axis, q)
    np.testing.assert_array_equal(to_np(xyz), XYZ)
    np.testing.assert_array_equal(to_np(rpy), RPY)
    np.testing.assert_array_equal(to_np(axis), AXIS)


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "fixed"])
def test_joint_transform_casadi_unbatched(kind):
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    q = 0.37
    got = np.array(cs.DM(_call_H(math, kind, q)))
    np.testing.assert_allclose(got, _ref_H(kind, q), rtol=1e-12, atol=1e-12)


def test_prismatic_translation_broadcasts_q_over_axis(backend):
    """A batch of size 3 must not be mistaken for a 3-vector."""
    math, to_np = backend
    q = np.array([0.1, 0.2, 0.3])
    out = to_np(_call_H(math, "prismatic", q))
    expected = XYZ + q[:, None] * (_rot_rpy(RPY) @ AXIS)
    np.testing.assert_allclose(out[:, :3, 3], expected, rtol=1e-12, atol=1e-12)


def test_numpy_solve_batched_matrices_with_shared_rhs():
    math, to_np = _backend("numpy")
    matrices = np.broadcast_to(np.eye(2), (3, 2, 2))
    rhs = np.eye(2)

    result = math.solve(math.asarray(matrices), math.asarray(rhs))

    assert result.shape == (3, 2, 2)
    np.testing.assert_allclose(to_np(result), matrices)


def test_spatial_math_native_vertcat_and_mtimes(backend):
    math, to_np = backend
    vec = math.asarray(np.arange(6, dtype=np.float64))
    mat = vec.reshape(2, 3)

    z = math.zeros(1)
    vcat = math.vertcat(z, z, z, vec[0], vec[1], vec[2])
    assert vcat.shape == (6, 1)
    np.testing.assert_array_equal(to_np(vcat)[:, 0], [0, 0, 0, 0, 1, 2])

    prod = math.mtimes(mat, mat.T)
    np.testing.assert_allclose(
        to_np(prod), np.arange(6).reshape(2, 3) @ np.arange(6).reshape(2, 3).T
    )


def test_torch_array_conversion_preserves_autograd():
    torch = pytest.importorskip("torch")
    from adam.pytorch.torch_like import SpatialMath

    math = SpatialMath(dtype=torch.float64)
    source = torch.arange(3, dtype=torch.float32, requires_grad=True)

    converted = math.asarray(source)
    converted.sum().backward()

    assert converted.dtype == torch.float64
    assert source.grad is not None
    torch.testing.assert_close(source.grad, torch.ones_like(source))


@pytest.mark.parametrize("batch_shape", [(), (2, 3)], ids=str)
def test_spatial_algebra_identities_and_batching(backend, batch_shape):
    math, to_np = backend
    rng = np.random.default_rng(42)

    rpy = rng.uniform(-1.0, 1.0, size=batch_shape + (3,))
    p = rng.uniform(-1.0, 1.0, size=batch_shape + (3,))
    v = rng.uniform(-1.0, 1.0, size=batch_shape + (6,))

    R = math.R_from_RPY(math.asarray(rpy))
    H = math.homogeneous(R, math.asarray(p))
    H_inv = math.homogeneous_inverse(H)
    eye4 = np.broadcast_to(np.eye(4), batch_shape + (4, 4))
    np.testing.assert_allclose(to_np(H @ H_inv), eye4, atol=1e-12)

    v_arr = math.asarray(v)
    ad = math.adjoint(H)
    ad_inv = math.adjoint_inverse(H)
    ad_dot = math.adjoint_derivative(H, v_arr)
    ad_inv_dot = math.adjoint_inverse_derivative(H, v_arr)
    eye6 = np.broadcast_to(np.eye(6), batch_shape + (6, 6))
    np.testing.assert_allclose(to_np(ad @ ad_inv), eye6, atol=1e-12)
    np.testing.assert_allclose(
        to_np(ad_dot @ ad_inv + ad @ ad_inv_dot),
        np.zeros_like(eye6),
        atol=1e-12,
    )

    ad_m = math.adjoint_mixed(H)
    ad_m_inv = math.adjoint_mixed_inverse(H)
    ad_m_dot = math.adjoint_mixed_derivative(H, v_arr)
    np.testing.assert_allclose(to_np(ad_m @ ad_m_inv), eye6, atol=1e-12)
    # R_dot = skew(omega) @ R -> diagonal blocks of adjoint_mixed_derivative match
    R_dot = to_np(math.skew(math.asarray(v[..., 3:])) @ R)
    ad_m_dot_np = to_np(ad_m_dot)
    np.testing.assert_allclose(ad_m_dot_np[..., :3, :3], R_dot, atol=1e-12)
    np.testing.assert_allclose(ad_m_dot_np[..., 3:, 3:], R_dot, atol=1e-12)

    sk = to_np(math.spatial_skew(v_arr))
    sk_star = to_np(math.spatial_skew_star(v_arr))
    np.testing.assert_allclose(sk_star, -np.swapaxes(sk, -1, -2), atol=1e-12)

    # Column-vector input to skew
    w_col = math.asarray(p[..., None])
    np.testing.assert_allclose(
        to_np(math.skew(w_col)), to_np(math.skew(math.asarray(p))), atol=1e-12
    )


def test_spatial_algebra_casadi_symbolic_and_row_vector():
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    p_sym = cs.SX.sym("p", 3)
    v_sym = cs.SX.sym("v", 6)
    R = math.R_from_RPY(math.asarray(RPY))
    H = math.homogeneous(R, p_sym)

    ad = math.adjoint(H)
    ad_inv = math.adjoint_inverse(H)
    ad_dot = math.adjoint_derivative(H, v_sym)
    ad_inv_dot = math.adjoint_inverse_derivative(H, v_sym)

    p_val = np.array([0.2, -0.4, 0.7])
    v_val = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    fn = cs.Function(
        "check",
        [p_sym, v_sym],
        [
            ad @ ad_inv,
            ad_dot @ ad_inv + ad @ ad_inv_dot,
            cs.jacobian(math.skew(p_sym.T), p_sym),
            math.mtimes(p_sym, p_sym.T),
            math.sin(p_sym),
        ],
    )
    prod, deriv_sum, jac_skew, mtimes_p, sin_p = [
        np.asarray(cs.DM(o)) for o in fn(p_val, v_val)
    ]

    np.testing.assert_allclose(prod, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(deriv_sum, np.zeros((6, 6)), atol=1e-12)
    assert np.count_nonzero(jac_skew) == 6
    np.testing.assert_allclose(mtimes_p, np.outer(p_val, p_val), atol=1e-12)
    np.testing.assert_allclose(sin_p[:, 0], np.sin(p_val), atol=1e-12)
    np.testing.assert_allclose(float(cs.DM(math.sin(0.5))), np.sin(0.5), atol=1e-12)


def test_spatial_algebra_preserves_torch_and_jax_gradients():
    torch = pytest.importorskip("torch")
    from adam.pytorch.torch_like import SpatialMath as TorchSpatialMath

    t_math = TorchSpatialMath(dtype=torch.float64)
    p_t = torch.tensor([0.2, -0.4, 0.7], dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor(
        [0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=torch.float64, requires_grad=True
    )
    H_t = t_math.homogeneous(
        t_math.R_from_RPY(t_math.asarray(RPY)), t_math.asarray(p_t)
    )
    loss_t = t_math.adjoint_derivative(H_t, t_math.asarray(v_t)).pow(2).sum()
    loss_t.backward()
    assert p_t.grad is not None and v_t.grad is not None

    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from adam.jax.jax_like import SpatialMath as JaxSpatialMath

    j_math = JaxSpatialMath(dtype=jnp.float64)
    R_j = j_math.R_from_RPY(j_math.asarray(RPY))

    def loss_j(p_j, v_j):
        H_j = j_math.homogeneous(R_j, j_math.asarray(p_j))
        return jnp.sum(j_math.adjoint_derivative(H_j, j_math.asarray(v_j)) ** 2)

    gp_j, gv_j = jax.jit(jax.grad(loss_j, argnums=(0, 1)))(
        jnp.array([0.2, -0.4, 0.7]),
        jnp.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6]),
    )
    np.testing.assert_allclose(np.asarray(gp_j), p_t.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(np.asarray(gv_j), v_t.grad.numpy(), atol=1e-12)


def test_spatial_math_zeros_and_eye_shape_forms(backend):
    math, to_np = backend

    for z in (math.zeros(2, 3), math.zeros((2, 3)), math.zeros([2, 3])):
        arr = to_np(z)
        assert arr.shape == (2, 3)
        np.testing.assert_array_equal(arr, np.zeros((2, 3)))

    for eye in (math.eye(3), math.eye((3,))):
        arr = to_np(eye)
        assert arr.shape == (3, 3)
        np.testing.assert_array_equal(arr, np.eye(3))

    expected = np.broadcast_to(np.eye(3), (2, 3, 3))
    for eye in (math.eye(2, 3), math.eye((2, 3)), math.eye([2, 3])):
        arr = to_np(eye)
        assert arr.shape == (2, 3, 3)
        np.testing.assert_array_equal(arr, expected)


def test_spatial_inertia_across_backends(backend):
    math, to_np = backend
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3))
    I_np = A @ A.T + np.eye(3)
    m_np = np.array([1.5, 2.5])
    c_np = rng.normal(size=(2, 3))
    rpy_np = rng.uniform(-1.0, 1.0, size=(2, 3))

    out = to_np(
        math.spatial_inertia(
            math.asarray(I_np),
            math.asarray(m_np),
            math.asarray(c_np),
            math.asarray(rpy_np),
        )
    )
    assert out.shape == (2, 6, 6)
    for k in range(2):
        single = to_np(
            math.spatial_inertia(
                math.asarray(I_np),
                math.asarray(m_np[k]),
                math.asarray(c_np[k]),
                math.asarray(rpy_np[k]),
            )
        )
        np.testing.assert_allclose(out[k], single, atol=1e-12)


def test_casadi_spatial_math_geometry_and_dm_spec():
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    q_sym = cs.SX.sym("q")
    m_sym = cs.SX.sym("m")
    c_sym = cs.SX.sym("c", 3)
    rpy_sym = cs.SX.sym("rpy", 3)
    I_val = np.diag([0.2, 0.3, 0.4])

    H_rev = math.H_revolute_joint(
        math.asarray(XYZ), math.asarray(RPY), math.asarray(AXIS), q_sym
    )
    H_pri = math.H_prismatic_joint(
        math.asarray(XYZ), math.asarray(RPY), math.asarray(AXIS), q_sym
    )
    M_sp = math.spatial_inertia(math.asarray(I_val), m_sym, c_sym, rpy_sym)

    fn = cs.Function(
        "f",
        [q_sym, m_sym, c_sym, rpy_sym],
        [H_rev, H_pri, M_sp, cs.jacobian(M_sp, m_sym)],
    )
    H_r, H_p, M_v, dM_dm = [np.asarray(cs.DM(x)) for x in fn(0.4, 2.5, XYZ, RPY)]

    np.testing.assert_allclose(H_r, _ref_H("revolute", 0.4), atol=1e-12)
    np.testing.assert_allclose(H_p, _ref_H("prismatic", 0.4), atol=1e-12)
    np.testing.assert_allclose(M_v[:3, :3], 2.5 * np.eye(3), atol=1e-12)
    assert np.count_nonzero(dM_dm) > 0

    dm_math = SpatialMath(cs.DM)
    H_dm = dm_math.H_revolute_joint(
        dm_math.asarray(XYZ),
        dm_math.asarray(RPY),
        dm_math.asarray(AXIS),
        dm_math.asarray(0.4),
    )
    assert isinstance(H_dm, cs.DM)
    np.testing.assert_allclose(np.asarray(H_dm), _ref_H("revolute", 0.4), atol=1e-12)
    assert isinstance(dm_math.mtimes(H_dm, H_dm), cs.DM)


def test_solve_across_backends_and_rhs_shapes(backend):
    math, to_np = backend
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 4, 4)) + 4.0 * np.eye(4)
    B_mat = rng.normal(size=(3, 4, 2))
    B_vec = rng.normal(size=(3, 4))
    A_sq = rng.normal(size=(2, 2, 2)) + 4.0 * np.eye(2)
    B_shared_sq = rng.normal(size=(2, 2))

    sol_mat = to_np(math.solve(math.asarray(A), math.asarray(B_mat)))
    sol_vec = to_np(math.solve(math.asarray(A), math.asarray(B_vec)))
    sol_sq = to_np(math.solve(math.asarray(A_sq), math.asarray(B_shared_sq)))

    assert sol_mat.shape == (3, 4, 2)
    assert sol_vec.shape == (3, 4)
    assert sol_sq.shape == (2, 2, 2)
    np.testing.assert_allclose(A @ sol_mat, B_mat, atol=1e-12)
    np.testing.assert_allclose((A @ sol_vec[..., None])[..., 0], B_vec, atol=1e-12)
    np.testing.assert_allclose(
        A_sq @ sol_sq, np.broadcast_to(B_shared_sq, (2, 2, 2)), atol=1e-12
    )


def test_ops_abc_enforces_contract_and_to_numpy_converts_native_arrays(backend):
    from adam.core.backends import _Ops, to_numpy

    class IncompleteOps(_Ops):
        pass

    with pytest.raises(TypeError):
        IncompleteOps()

    math, _ = backend
    arr = math.asarray(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(to_numpy(arr), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        to_numpy([arr, math.asarray(np.array([4.0, 5.0, 6.0]))]),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )
