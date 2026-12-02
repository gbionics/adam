"""Tests of the spatial objects in ``adam.core.spatial_math``.

Batched results are compared with unbatched evaluations and with independent NumPy/SciPy
references written in this file.
"""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

try:  # keep float64 for JAX, as the other test modules do
    import jax

    jax.config.update("jax_enable_x64", True)
except ImportError:
    pass

from adam.core.spatial_math import (
    SE3,
    SO3,
    ScrewMotion,
    SpatialInertia,
    Twist,
    Wrench,
)

Q_SHAPES = [(), (1,), (5,), (2, 3)]
XYZ = np.array([0.1, -0.2, 0.3])
RPY = np.array([0.3, -0.5, 0.7])
AXIS = np.array([0.0, 0.6, 0.8])


def _backend(name):
    if name == "numpy":
        from adam.numpy.numpy_like import SpatialMath

        return SpatialMath(dtype=np.float64), np.asarray
    if name == "jax":
        import jax.numpy as jnp

        from adam.jax.jax_like import SpatialMath

        return SpatialMath(dtype=jnp.float64), np.asarray
    if name == "torch":
        import torch

        from adam.pytorch.torch_like import SpatialMath

        return SpatialMath(dtype=torch.float64, device="cpu"), lambda x: (
            x.detach().cpu().numpy()
        )
    raise ValueError(name)


@pytest.fixture(params=["numpy", "jax", "torch"])
def backend(request):
    pytest.importorskip(request.param)
    return _backend(request.param)


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def _H(R, p):
    H = np.eye(4)
    H[:3, :3], H[:3, 3] = R, p
    return H


def _adjoint(H):
    R, p = H[:3, :3], H[:3, 3]
    X = np.zeros((6, 6))
    X[:3, :3] = X[3:, 3:] = R
    X[:3, 3:] = _skew(p) @ R
    return X


def _rpy(rpy):
    return Rotation.from_euler("xyz", rpy).as_matrix()


def _joint_reference(kind, q):
    R0 = _rpy(RPY)
    if kind == "revolute":
        return _H(R0 @ Rotation.from_rotvec(q * AXIS).as_matrix(), XYZ)
    if kind == "prismatic":
        return _H(R0, XYZ + q * R0 @ AXIS)
    return _H(R0, XYZ)


def _screw(kind):
    S = np.zeros(6)
    if kind == "revolute":
        S[3:] = AXIS
    elif kind == "prismatic":
        S[:3] = AXIS
    return S


def _random_pose(rng, batch=()):
    R = Rotation.random(int(np.prod(batch)) or 1, random_state=rng).as_matrix()
    return R.reshape(batch + (3, 3)), rng.normal(size=batch + (3,))


# ------------------------------------------------------------------ joint screws


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "fixed"])
@pytest.mark.parametrize("q_shape", Q_SHAPES, ids=str)
def test_screw_motion_batches_over_joint_values(backend, kind, q_shape):
    math, to_np = backend
    q = np.random.default_rng(0).uniform(-2, 2, size=q_shape)
    origin = SE3.from_pos_rpy(math.asarray(XYZ), math.asarray(RPY), math)
    out = to_np(
        ScrewMotion(_screw(kind), math).transform(math.asarray(q), origin).as_matrix()
    )

    assert out.shape == q_shape + (4, 4)
    for idx in np.ndindex(*q_shape):
        np.testing.assert_allclose(out[idx], _joint_reference(kind, q[idx]), atol=1e-12)


def test_prismatic_batch_of_three_is_not_mistaken_for_a_vector(backend):
    math, to_np = backend
    q = np.array([0.1, 0.2, 0.3])
    origin = SE3.from_pos_rpy(math.asarray(XYZ), math.asarray(RPY), math)
    H = ScrewMotion(_screw("prismatic"), math).transform(math.asarray(q), origin)
    expected = XYZ + q[:, None] * (_rpy(RPY) @ AXIS)
    np.testing.assert_allclose(to_np(H.as_matrix())[:, :3, 3], expected, atol=1e-12)


@pytest.mark.parametrize("kind", ["revolute", "prismatic", "fixed"])
def test_screw_motion_on_casadi_symbols(kind):
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    q = cs.SX.sym("q")
    origin = SE3.from_pos_rpy(math.asarray(XYZ), math.asarray(RPY), math)
    H = ScrewMotion(_screw(kind), math).transform(math.scalar(q), origin).as_matrix()
    value = np.array(cs.Function("H", [q], [math.ops.output(H)])(0.37))
    np.testing.assert_allclose(value, _joint_reference(kind, 0.37), atol=1e-12)


# --------------------------------------------------------------------- SO3 / SE3


@pytest.mark.parametrize("batch", [(), (2, 3)], ids=str)
def test_se3_composition_inverse_and_action(backend, batch):
    math, to_np = backend
    rng = np.random.default_rng(1)
    (Ra, pa), (Rb, pb) = _random_pose(rng, batch), _random_pose(rng, batch)
    x = rng.normal(size=batch + (3,))
    A = SE3(math.asarray(Ra), math.asarray(pa), math)
    B = SE3(math.asarray(Rb), math.asarray(pb), math)
    Ha, Hb = to_np(A.as_matrix()), to_np(B.as_matrix())

    np.testing.assert_allclose(to_np((A @ B).as_matrix()), Ha @ Hb, atol=1e-12)
    from_matrices = SE3.from_matrix(A.as_matrix(), math) @ SE3.from_matrix(
        B.as_matrix(), math
    )
    np.testing.assert_allclose(to_np(from_matrices.as_matrix()), Ha @ Hb, atol=1e-12)
    np.testing.assert_allclose(
        to_np(A.inverse().as_matrix()), np.linalg.inv(Ha), atol=1e-12
    )
    expected = (Ha[..., :3, :3] @ x[..., None])[..., 0] + Ha[..., :3, 3]
    np.testing.assert_allclose(to_np(A.act(math.asarray(x))), expected, atol=1e-12)


def test_so3_constructors_match_scipy(backend):
    math, to_np = backend
    angle = 0.8
    np.testing.assert_allclose(
        to_np(SO3.from_rpy(math.asarray(RPY), math).as_matrix()), _rpy(RPY), atol=1e-12
    )
    np.testing.assert_allclose(
        to_np(SO3.from_axis_angle(math.asarray(AXIS), math.asarray(angle), math).R),
        Rotation.from_rotvec(angle * AXIS).as_matrix(),
        atol=1e-12,
    )


# ------------------------------------------------------------------------ Adjoint


def _adjoints(math, R, p, pure_rotation):
    pose = SE3(math.asarray(R), math.asarray(p), math)
    X = pose.rotation.adjoint() if pure_rotation else pose.adjoint()
    X_ref = np.stack(
        [_adjoint(_H(R[k], 0 * p[k] if pure_rotation else p[k])) for k in range(len(R))]
    )
    return X, X_ref


@pytest.mark.parametrize("pure_rotation", [False, True], ids=["pose", "rotation"])
def test_adjoint_actions_match_the_6x6_matrix(backend, pure_rotation):
    math, to_np = backend
    rng = np.random.default_rng(2)
    R, p = _random_pose(rng, (4,))
    m, f = rng.normal(size=(4, 6)), rng.normal(size=(4, 6))
    X, X_ref = _adjoints(math, R, p, pure_rotation)

    np.testing.assert_allclose(to_np(X.as_matrix()), X_ref, atol=1e-12)
    np.testing.assert_allclose(
        to_np(X.apply(Twist(math.asarray(m), math)).vector),
        (X_ref @ m[..., None])[..., 0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        to_np(X.apply_transpose(Wrench(math.asarray(f), math)).vector),
        (np.swapaxes(X_ref, -1, -2) @ f[..., None])[..., 0],
        atol=1e-12,
    )


@pytest.mark.parametrize("pure_rotation", [False, True], ids=["pose", "rotation"])
def test_adjoint_inverse_and_dual(backend, pure_rotation):
    math, to_np = backend
    rng = np.random.default_rng(5)
    R, p = _random_pose(rng, (4,))
    f = rng.normal(size=(4, 6))
    X, X_ref = _adjoints(math, R, p, pure_rotation)
    np.testing.assert_allclose(
        to_np(X.inverse().as_matrix()), np.linalg.inv(X_ref), atol=1e-12
    )
    np.testing.assert_allclose(
        to_np(X.apply_dual(Wrench(math.asarray(f), math)).vector),
        (np.linalg.inv(np.swapaxes(X_ref, -1, -2)) @ f[..., None])[..., 0],
        atol=1e-12,
    )


@pytest.mark.parametrize("pure_rotation", [False, True], ids=["pose", "rotation"])
def test_adjoint_derivative_matches_finite_differences(backend, pure_rotation):
    """``H(t) = expm(t v^) H``: the twist ``v`` is expressed in the reference frame."""
    math, to_np = backend
    rng = np.random.default_rng(3)
    (R,), (p,) = _random_pose(rng, (1,))
    p = 0 * p if pure_rotation else p
    v = rng.normal(size=6)
    if pure_rotation:
        v[:3] = 0.0  # a pure rotation stays at the origin
    V = np.zeros((4, 4))
    V[:3, :3], V[:3, 3] = _skew(v[3:]), v[:3]
    H, dt = _H(R, p), 1e-6
    numeric = (_adjoint(expm(dt * V) @ H) - _adjoint(expm(-dt * V) @ H)) / (2 * dt)

    pose = SE3(math.asarray(R), math.asarray(p), math)
    X = pose.rotation.adjoint() if pure_rotation else pose.adjoint()
    np.testing.assert_allclose(
        to_np(X.derivative(Twist(math.asarray(v), math))), numeric, atol=1e-8
    )


def test_twist_cross_products(backend):
    math, to_np = backend
    rng = np.random.default_rng(4)
    v, m, f = (rng.normal(size=(3, 6)) for _ in range(3))
    twist = Twist(math.asarray(v), math)
    cross = to_np(twist.cross_matrix())
    for k in range(3):
        expected = np.zeros((6, 6))
        expected[:3, :3] = expected[3:, 3:] = _skew(v[k, 3:])
        expected[:3, 3:] = _skew(v[k, :3])
        np.testing.assert_allclose(cross[k], expected, atol=1e-12)
    np.testing.assert_allclose(
        to_np(twist.cross_force_matrix()), -np.swapaxes(cross, -1, -2), atol=1e-12
    )
    np.testing.assert_allclose(
        to_np(twist.cross(Twist(math.asarray(m), math)).vector),
        (cross @ m[..., None])[..., 0],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        to_np(twist.cross_force(Wrench(math.asarray(f), math)).vector),
        (-np.swapaxes(cross, -1, -2) @ f[..., None])[..., 0],
        atol=1e-12,
    )


# ---------------------------------------------------------------- SpatialInertia


def test_spatial_inertia_batches_and_matches_the_definition(backend):
    math, to_np = backend
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 3))
    I_c = A @ A.T + np.eye(3)
    mass, com, rpy = (
        np.array([1.5, 2.5]),
        rng.normal(size=(2, 3)),
        rng.normal(size=(2, 3)),
    )
    batched = to_np(
        SpatialInertia.from_mass_com_inertia(
            math.asarray(mass),
            math.asarray(com),
            math.asarray(I_c),
            math.asarray(rpy),
            math,
        ).as_matrix()
    )

    assert batched.shape == (2, 6, 6)
    for k in range(2):
        R, C = _rpy(rpy[k]), _skew(com[k])
        expected = np.block(
            [
                [mass[k] * np.eye(3), mass[k] * C.T],
                [mass[k] * C, R @ I_c @ R.T + mass[k] * C @ C.T],
            ]
        )
        np.testing.assert_allclose(batched[k], expected, atol=1e-12)


def test_spatial_inertia_transform_is_a_congruence(backend):
    math, to_np = backend
    rng = np.random.default_rng(8)
    R, p = _random_pose(rng, (2,))
    I = rng.normal(size=(2, 6, 6))
    X = SE3(math.asarray(R), math.asarray(p), math).adjoint()
    X_ref = np.stack([_adjoint(_H(R[k], p[k])) for k in range(2)])
    out = SpatialInertia(math.asarray(I), math).transformed(X)
    np.testing.assert_allclose(
        to_np(out.as_matrix()), np.swapaxes(X_ref, -1, -2) @ I @ X_ref, atol=1e-12
    )


def test_spatial_inertia_on_casadi_symbols():
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_like import SpatialMath

    math = SpatialMath()
    mass, com, rpy = cs.SX.sym("m"), cs.SX.sym("c", 3), cs.SX.sym("rpy", 3)
    I = SpatialInertia.from_mass_com_inertia(
        math.scalar(mass),
        math.asarray(com),
        math.asarray(np.diag([0.2, 0.3, 0.4])),
        math.asarray(rpy),
        math,
    )
    M = math.ops.output(I.as_matrix())
    value, d_mass = cs.Function("f", [mass, com, rpy], [M, cs.jacobian(M, mass)])(
        2.5, XYZ, RPY
    )
    np.testing.assert_allclose(np.array(value)[:3, :3], 2.5 * np.eye(3), atol=1e-12)
    assert np.count_nonzero(np.array(d_mass)) > 0


# ------------------------------------------------------------------ autodiff/ops


def test_adjoint_derivative_gradients_agree_between_torch_and_jax():
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from adam.jax.jax_like import SpatialMath as JaxSpatialMath
    from adam.pytorch.torch_like import SpatialMath as TorchSpatialMath

    p0, v0 = np.array([0.2, -0.4, 0.7]), np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])

    t_math = TorchSpatialMath(dtype=torch.float64, device="cpu")
    p_t = torch.tensor(p0, requires_grad=True)
    v_t = torch.tensor(v0, requires_grad=True)
    pose = SE3(SO3.from_rpy(t_math.asarray(RPY), t_math).R, p_t, t_math)
    pose.adjoint().derivative(Twist(v_t, t_math)).pow(2).sum().backward()

    j_math = JaxSpatialMath(dtype=jnp.float64)
    R_j = SO3.from_rpy(j_math.asarray(RPY), j_math).R

    def loss(p, v):
        return jnp.sum(SE3(R_j, p, j_math).adjoint().derivative(Twist(v, j_math)) ** 2)

    grad_p, grad_v = jax.jit(jax.grad(loss, argnums=(0, 1)))(
        jnp.array(p0), jnp.array(v0)
    )
    np.testing.assert_allclose(np.asarray(grad_p), p_t.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(np.asarray(grad_v), v_t.grad.numpy(), atol=1e-12)


def test_torch_conversion_preserves_autograd():
    torch = pytest.importorskip("torch")
    from adam.pytorch.torch_like import SpatialMath

    math = SpatialMath(dtype=torch.float64, device="cpu")
    source = torch.arange(3, dtype=torch.float32, requires_grad=True)
    converted = math.asarray(source)
    converted.sum().backward()
    assert converted.dtype == torch.float64
    torch.testing.assert_close(source.grad, torch.ones_like(source))


def test_ops_solve_batched_matrix_and_vector_rhs(backend):
    math, to_np = backend
    rng = np.random.default_rng(11)
    A = rng.normal(size=(3, 4, 4)) + 4.0 * np.eye(4)
    B = rng.normal(size=(3, 4, 2))
    solution = to_np(math.ops.solve(math.asarray(A), math.asarray(B)))
    np.testing.assert_allclose(A @ solution, B, atol=1e-12)


def test_ops_broadcast_expands_only_the_batch(backend):
    math, to_np = backend
    R, p = math.asarray(np.eye(3)), math.asarray(np.ones((5, 3)))
    R_b, p_b = math.ops.broadcast([R, p], [2, 1])
    assert tuple(R_b.shape) == (5, 3, 3) and p_b is p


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


def test_to_numpy_converts_torch_tensor_with_grad():
    torch = pytest.importorskip("torch")
    from adam.core.backends import to_numpy
    import adam.pytorch.torch_like  # noqa: F401 - registers torch converter

    t = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    out = to_numpy(t)
    assert out.shape == (3,)
    assert out.dtype == np.float64
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])


def test_to_numpy_converts_casadi_tensors_and_matrices():
    cs = pytest.importorskip("casadi")
    from adam.casadi.casadi_tensor import CasadiTensor
    from adam.core.backends import to_numpy
    import adam.casadi.casadi_like  # noqa: F401 - registers CasADi converters

    scalar = CasadiTensor(cs.DM(3.5), ())
    assert to_numpy(scalar).shape == ()
    np.testing.assert_allclose(to_numpy(scalar), 3.5)

    vec = CasadiTensor(cs.DM([1.0, 2.0, 3.0]), (3,))
    assert to_numpy(vec).shape == (3,)
    np.testing.assert_allclose(to_numpy(vec), [1.0, 2.0, 3.0])

    cube = np.arange(24, dtype=float).reshape(2, 3, 4)
    for raw in (cube, cs.SX(cube.ravel()), cs.MX(cube.ravel())):
        tensor3d = CasadiTensor(raw, (2, 3, 4))
        assert to_numpy(tensor3d).shape == (2, 3, 4)
        np.testing.assert_allclose(to_numpy(tensor3d), cube)

    mat = np.array([[1.0, 2.0], [3.0, 4.0]])
    for cls in (cs.DM, cs.SX, cs.MX):
        converted = to_numpy(cls(mat))
        assert converted.shape == (2, 2)
        np.testing.assert_allclose(converted, mat)

    np.testing.assert_allclose(
        to_numpy([vec, CasadiTensor(cs.DM([4.0, 5.0, 6.0]), (3,))]),
        [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
    )


def test_joint_subclasses_and_invariants():
    from adam.model.description import (
        FixedJoint,
        Limits,
        Pose,
        PrismaticJoint,
        RevoluteJoint,
    )
    from adam.model.tree import ReversedJoint
    from adam.numpy.numpy_like import SpatialMath

    math = SpatialMath()
    origin = Pose.build(XYZ, RPY, math)

    fixed = FixedJoint(
        math=math,
        name="f1",
        parent="a",
        child="b",
        origin=origin,
        limit=Limits.resolve(None, FixedJoint),
    )
    assert fixed.type == "fixed" and fixed.nq == 0 and fixed.nv == 0
    np.testing.assert_allclose(fixed.homogeneous(0.5), fixed.origin_transform())

    rev = RevoluteJoint(
        math=math,
        name="r1",
        parent="a",
        child="b",
        axis=AXIS,
        origin=origin,
        limit=Limits.resolve(None, RevoluteJoint),
    )
    cont = RevoluteJoint(
        math=math,
        name="c1",
        parent="a",
        child="b",
        axis=AXIS,
        continuous=True,
        origin=origin,
        limit=Limits.resolve(None, RevoluteJoint),
    )
    pris = PrismaticJoint(
        math=math,
        name="p1",
        parent="a",
        child="b",
        axis=AXIS,
        origin=origin,
        limit=Limits.resolve(None, PrismaticJoint),
    )
    assert rev.type == "revolute" and rev.nq == 1 and rev.nv == 1
    assert cont.type == "continuous" and cont.continuous
    assert pris.type == "prismatic" and pris.nq == 1 and pris.nv == 1
    np.testing.assert_allclose(rev.axis, AXIS)

    with pytest.raises(ValueError, match="unit vector"):
        RevoluteJoint(
            math=math,
            name="bad",
            parent="a",
            child="b",
            axis=[0.0, 2.0, 0.0],
            origin=origin,
            limit=Limits.resolve(None, RevoluteJoint),
        )
    with pytest.raises(ValueError, match="unit vector"):
        PrismaticJoint(
            math=math,
            name="bad",
            parent="a",
            child="b",
            axis=None,
            origin=origin,
            limit=Limits.resolve(None, PrismaticJoint),
        )

    reversed_joint = ReversedJoint(rev)
    assert reversed_joint.type == "revolute" and reversed_joint.nq == 1
    np.testing.assert_allclose(reversed_joint.axis, AXIS)
    np.testing.assert_allclose(
        reversed_joint.homogeneous(0.4) @ rev.homogeneous(0.4),
        np.eye(4),
        atol=1e-12,
    )
