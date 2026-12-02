# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

"""Spatial algebra objects bound to a backend's array ops.

Rotations (:class:`SO3`), rigid transforms (:class:`SE3`), their spatial motion transforms
(:class:`Adjoint`), spatial vectors (:class:`Twist`, :class:`Wrench`) and spatial inertias
(:class:`SpatialInertia`). Spatial vectors are ordered ``[linear; angular]``.

Every object wraps arrays with arbitrary leading batch dimensions, so one object holds a whole
batch (for example all the bodies of a tree level), and keeps the :class:`SpatialMath` it was
built with to run on the same backend, dtype and device. Nothing synchronizes with the host,
so the objects can be traced by ``jax.jit``, ``torch.compile`` and CasADi.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adam.core.backends import _Ops


def skew_matrix(w: np.ndarray) -> np.ndarray:
    """Host ``skew(w)`` (..., 3, 3) of vectors ``w`` (..., 3), so that ``skew(w) x = w x x``."""
    x, y, z = np.moveaxis(np.asarray(w, dtype=np.float64), -1, 0)
    zero = np.zeros_like(x)
    rows = [zero, -z, y, z, zero, -x, -y, x, zero]
    return np.stack(rows, -1).reshape(np.shape(w)[:-1] + (3, 3))


class SpatialMath:
    """Backend binding of the spatial objects: array ops, constants and primitives.

    Build the objects with it, e.g. ``SE3.from_matrix(H, math)``.
    """

    def __init__(self, ops: _Ops):
        self.ops = ops
        skew = skew_matrix(np.eye(3))  # skew[k] = skew(e_k)
        motion_cross = np.zeros((6, 6, 6))
        for k in range(3):
            motion_cross[k, :3, 3:] = skew[k]
            motion_cross[3 + k, :3, :3] = motion_cross[3 + k, 3:, 3:] = skew[k]
        force_cross = -np.swapaxes(motion_cross, -1, -2)
        const = ops.const
        self._skew_basis = const(skew.reshape(3, 9))
        self._motion_cross_basis = const(motion_cross.reshape(6, 36))
        self._force_cross_basis = const(force_cross.reshape(6, 36))
        self._bottom_row = const(np.array([[0.0, 0.0, 0.0, 1.0]]))
        self.eye3 = const(np.eye(3))

    def asarray(self, x):
        """Backend array of a model value (number, list, NumPy or native array)."""
        return self.ops.asarray(x)

    def scalar(self, x):
        """Backend array of scalar values, such as a link mass or joint values."""
        return self.asarray(x)

    def mv(self, A, x):
        """Matrix-vector product ``A x`` broadcast over batch dimensions."""
        return self.ops.matmul(A, x[..., None])[..., 0]

    def skew(self, w):
        """``skew(w)`` (..., 3, 3) of vectors ``w`` (..., 3)."""
        return self.ops.matmul(w, self._skew_basis).reshape(w.shape[:-1] + (3, 3))

    def cross(self, a, b):
        """Cross product ``a x b`` of vectors (..., 3)."""
        return self.mv(self.skew(a), b)

    def block_upper_triangular(self, A, B):
        """``[[A, B], [0, A]]`` of 3x3 blocks (..., 3, 3)."""
        A, B = self.ops.broadcast([A, B], [2, 2])
        cat = self.ops.cat
        return cat([cat([A, B], -1), cat([self.ops.zeros(A.shape), A], -1)], -2)


class SO3:
    """Rotations ``R`` (..., 3, 3)."""

    __slots__ = ("R", "math")

    def __init__(self, R, math: SpatialMath):
        self.R = R
        self.math = math

    @classmethod
    def from_rpy(cls, rpy, math: SpatialMath) -> SO3:
        """``Rz(yaw) Ry(pitch) Rx(roll)`` from fixed-axis angles ``rpy`` (..., 3)."""
        matmul = math.ops.matmul
        Rz, Ry, Rx = (cls._about_axis(rpy[..., k], k, math) for k in (2, 1, 0))
        return cls(matmul(matmul(Rz, Ry), Rx), math)

    @classmethod
    def from_axis_angle(cls, axis, angle, math: SpatialMath) -> SO3:
        """Rotation by ``angle`` (...) about the unit ``axis`` (..., 3)."""
        K = math.skew(axis)
        sine = math.ops.sin(angle)[..., None, None]
        cosine = math.ops.cos(angle)[..., None, None]
        return cls(math.eye3 + sine * K + (1 - cosine) * math.ops.matmul(K, K), math)

    @staticmethod
    def _about_axis(angle, axis: int, math: SpatialMath):
        c, s = math.ops.cos(angle), math.ops.sin(angle)
        z = math.ops.zeros(c.shape)
        o = z + 1
        rows = {
            0: [[o, z, z], [z, c, -s], [z, s, c]],
            1: [[c, z, s], [z, o, z], [-s, z, c]],
            2: [[c, -s, z], [s, c, z], [z, z, o]],
        }[axis]
        return math.ops.stack([math.ops.stack(r, -1) for r in rows], -2)

    def as_matrix(self):
        return self.R

    def inverse(self) -> SO3:
        return SO3(self.math.ops.swap(self.R), self.math)

    def __matmul__(self, other: SO3) -> SO3:
        return SO3(self.math.ops.matmul(self.R, other.R), self.math)

    def act(self, v):
        """Rotate the vectors ``v`` (..., 3)."""
        return self.math.mv(self.R, v)

    def derivative(self, omega):
        """``dR/dt = skew(omega) R`` for the angular velocity ``omega`` (..., 3) of the frame."""
        return self.math.ops.matmul(self.math.skew(omega), self.R)

    def adjoint(self) -> Adjoint:
        """``diag(R, R)``: rotates both parts of a spatial vector (mixed representation)."""
        return Adjoint(self.R, None, self.math)


class SE3:
    """Rigid transforms ``H = [[R, p], [0, 1]]`` with ``R`` (..., 3, 3) and ``p`` (..., 3).

    A transform built from a 4x4 matrix keeps it: composing two of them is one 4x4 product,
    and ``R`` and ``p`` are sliced only when needed.
    """

    __slots__ = ("_R", "_p", "_H", "math")

    def __init__(self, R, p, math: SpatialMath, matrix=None):
        self._R = R
        self._p = p
        self._H = matrix
        self.math = math

    @classmethod
    def from_matrix(cls, H, math: SpatialMath) -> SE3:
        return cls(None, None, math, H)

    @classmethod
    def from_rotation_translation(cls, rotation: SO3, translation) -> SE3:
        return cls(rotation.R, translation, rotation.math)

    @classmethod
    def from_pos_rpy(cls, xyz, rpy, math: SpatialMath) -> SE3:
        """Transform with translation ``xyz`` and fixed-axis orientation ``rpy``, as in URDF."""
        return cls(SO3.from_rpy(rpy, math).R, xyz, math)

    @property
    def R(self):
        if self._R is None:
            self._R = self._H[..., :3, :3]
        return self._R

    @property
    def p(self):
        if self._p is None:
            self._p = self._H[..., :3, 3]
        return self._p

    @property
    def rotation(self) -> SO3:
        return SO3(self.R, self.math)

    @property
    def translation(self):
        return self.p

    def as_matrix(self):
        if self._H is None:
            ops = self.math.ops
            R, p = self.math.ops.broadcast([self._R, self._p], [2, 1])
            bottom = ops.expand(self.math._bottom_row, tuple(R.shape[:-2]) + (1, 4))
            self._H = ops.cat([ops.cat([R, p[..., None]], -1), bottom], -2)
        return self._H

    def take(self, nodes) -> SE3:
        """The transforms at ``nodes`` of the last batch dimension."""
        if self._H is not None:
            return SE3.from_matrix(self._H[..., nodes, :, :], self.math)
        return SE3(self._R[..., nodes, :, :], self._p[..., nodes, :], self.math)

    def inverse(self) -> SE3:
        R_T = self.math.ops.swap(self.R)
        return SE3(R_T, -self.math.mv(R_T, self.p), self.math)

    def __matmul__(self, other: SE3) -> SE3:
        math = self.math
        if self._H is not None and other._H is not None:
            return SE3.from_matrix(math.ops.matmul(self._H, other._H), math)
        R = math.ops.matmul(self.R, other.R)
        return SE3(R, math.mv(self.R, other.p) + self.p, math)

    def act(self, points):
        """Transform the points ``points`` (..., 3)."""
        return self.math.mv(self.R, points) + self.p

    def adjoint(self) -> Adjoint:
        return Adjoint(self.R, self.p, self.math)


class Adjoint:
    """Spatial motion transform ``X = [[R, skew(p) R], [0, R]]`` of the pose ``(R, p)``.

    ``X`` maps twists from the pose's frame to its reference frame. Wrenches map the same way
    with ``X^-T`` (:meth:`apply_dual`) and back with ``X^T`` (:meth:`apply_transpose`).
    ``p = None`` is a pure rotation, ``X = diag(R, R)``.
    """

    __slots__ = ("R", "p", "math")

    def __init__(self, R, p, math: SpatialMath):
        self.R = R
        self.p = p
        self.math = math

    def as_matrix(self):
        if self.p is None:
            upper_right = self.math.ops.zeros(self.R.shape)
        else:
            upper_right = self.math.ops.matmul(self.math.skew(self.p), self.R)
        return self.math.block_upper_triangular(self.R, upper_right)

    def inverse(self) -> Adjoint:
        R_T = self.math.ops.swap(self.R)
        p = None if self.p is None else -self.math.mv(R_T, self.p)
        return Adjoint(R_T, p, self.math)

    def derivative(self, v: Twist):
        """``dX/dt`` (..., 6, 6) when the pose moves with the twist ``v`` of its reference frame.

        With ``v = [v; w]``: ``dR/dt = skew(w) R`` and ``dp/dt = v + w x p``. A pure rotation
        keeps ``p = 0``.
        """
        math = self.math
        omega = v.angular
        R_dot = math.ops.matmul(math.skew(omega), self.R)
        if self.p is None:
            return math.block_upper_triangular(R_dot, math.ops.zeros(R_dot.shape))
        p_dot = v.linear - math.cross(self.p, omega)
        upper_right = math.ops.matmul(math.skew(p_dot), self.R) + math.ops.matmul(
            math.skew(self.p), R_dot
        )
        return math.block_upper_triangular(R_dot, upper_right)

    def apply(self, m: Twist) -> Twist:
        """``X m``."""
        math = self.math
        angular = math.mv(self.R, m.angular)
        linear = math.mv(self.R, m.linear)
        if self.p is not None:
            linear = linear + math.cross(self.p, angular)
        return Twist(math.ops.cat([linear, angular], -1), math)

    def apply_transpose(self, f: Wrench) -> Wrench:
        """``X^T f``."""
        math = self.math
        R_T = math.ops.swap(self.R)
        angular = (
            f.angular if self.p is None else f.angular - math.cross(self.p, f.linear)
        )
        return Wrench(
            math.ops.cat([math.mv(R_T, f.linear), math.mv(R_T, angular)], -1), math
        )

    def apply_dual(self, f: Wrench) -> Wrench:
        """``X^-T f``."""
        math = self.math
        linear = math.mv(self.R, f.linear)
        angular = math.mv(self.R, f.angular)
        if self.p is not None:
            angular = angular + math.cross(self.p, linear)
        return Wrench(math.ops.cat([linear, angular], -1), math)


class _SpatialVector:
    __slots__ = ("vector", "math")

    def __init__(self, vector, math: SpatialMath):
        self.vector = vector
        self.math = math

    @property
    def linear(self):
        return self.vector[..., :3]

    @property
    def angular(self):
        return self.vector[..., 3:]

    def take(self, nodes):
        """The vectors at ``nodes`` of the last batch dimension."""
        return type(self)(self.vector[..., nodes, :], self.math)

    def __add__(self, other):
        return type(self)(self.vector + other.vector, self.math)

    def __sub__(self, other):
        return type(self)(self.vector - other.vector, self.math)

    def __neg__(self):
        return type(self)(-self.vector, self.math)

    def __mul__(self, scale):
        """Scale by ``scale``, an array broadcast against the vectors (..., 6)."""
        return type(self)(self.vector * scale, self.math)


class Twist(_SpatialVector):
    """Motion vector ``[v; w]`` (..., 6): a spatial velocity, acceleration or joint axis."""

    __slots__ = ()

    def cross_matrix(self):
        """``v x`` (..., 6, 6), the motion cross-product matrix."""
        basis = self.math._motion_cross_basis
        return self.math.ops.matmul(self.vector, basis).reshape(
            self.vector.shape[:-1] + (6, 6)
        )

    def cross_force_matrix(self):
        """``v x*`` (..., 6, 6), the force cross-product matrix."""
        basis = self.math._force_cross_basis
        return self.math.ops.matmul(self.vector, basis).reshape(
            self.vector.shape[:-1] + (6, 6)
        )

    def cross(self, m: Twist) -> Twist:
        """``v x m``."""
        return Twist(self.math.mv(self.cross_matrix(), m.vector), self.math)

    def cross_force(self, f: Wrench) -> Wrench:
        """``v x* f``."""
        return Wrench(self.math.mv(self.cross_force_matrix(), f.vector), self.math)


class Wrench(_SpatialVector):
    """Force vector ``[f; n]`` (..., 6)."""

    __slots__ = ()


class SpatialInertia:
    """Spatial inertia matrices (..., 6, 6) of rigid (or articulated) bodies."""

    __slots__ = ("matrix", "math")

    def __init__(self, matrix, math: SpatialMath):
        self.matrix = matrix
        self.math = math

    @classmethod
    def from_mass_com_inertia(
        cls, mass, com, rotational_inertia, rpy, math: SpatialMath
    ) -> SpatialInertia:
        """Inertia about the frame origin of a body of ``mass`` with CoM at ``com``.

        ``rotational_inertia`` (..., 3, 3) is about the CoM, in the frame rotated by ``rpy``.
        """
        ops = math.ops
        matmul, swap, cat = ops.matmul, ops.swap, ops.cat
        C = math.skew(com)
        R = SO3.from_rpy(rpy, math).R
        m = mass[..., None, None]
        mass_I3, mass_C = m * math.eye3, m * C
        rotational = matmul(matmul(R, rotational_inertia), swap(R)) + m * matmul(
            C, swap(C)
        )
        mass_I3, mass_C, rotational = math.ops.broadcast(
            [mass_I3, mass_C, rotational], [2, 2, 2]
        )
        matrix = cat(
            [cat([mass_I3, swap(mass_C)], -1), cat([mass_C, rotational], -1)], -2
        )
        return cls(matrix, math)

    def as_matrix(self):
        return self.matrix

    def take(self, nodes) -> SpatialInertia:
        """The inertias at ``nodes`` of the last batch dimension."""
        return SpatialInertia(self.matrix[..., nodes, :, :], self.math)

    def apply(self, v: Twist) -> Wrench:
        """``I v``: the momentum of the velocity ``v`` (or the force of the acceleration)."""
        return Wrench(self.math.mv(self.matrix, v.vector), self.math)

    def transformed(self, X: Adjoint) -> SpatialInertia:
        """``X^T I X``: the inertia seen from the frame ``X`` maps twists from."""
        ops = self.math.ops
        X = X.as_matrix()
        return SpatialInertia(
            ops.matmul(ops.swap(X), ops.matmul(self.matrix, X)), self.math
        )

    def __add__(self, other: SpatialInertia) -> SpatialInertia:
        return SpatialInertia(self.matrix + other.matrix, self.math)

    def __sub__(self, other: SpatialInertia) -> SpatialInertia:
        return SpatialInertia(self.matrix - other.matrix, self.math)


class ScrewMotion:
    """Joint motions ``exp(q S^)`` along motion subspaces ``S = (v, w)`` (..., 6) with unit axes.

    With ``K = skew(w)`` the rotation is ``R = I + sin(q) K + (1 - cos(q)) K^2`` and the
    translation is ``p = (I - R) (w x v) + q c``, where ``c`` is the translation along the
    screw axis (``v`` for prismatic joints, whose ``w`` is zero). A zero ``S`` (fixed joint)
    gives the identity.
    """

    def __init__(self, S: np.ndarray, math: SpatialMath):
        S = np.asarray(S, dtype=np.float64)
        v, w = S[..., :3], S[..., 3:]
        K = skew_matrix(w)
        prismatic = ~w.any(-1, keepdims=True)
        axial = np.where(prismatic, v, (w * v).sum(-1, keepdims=True) * w)
        const = math.ops.const
        self.math = math
        self._K, self._K2 = const(K), const(K @ K)
        self._w_cross_v, self._axial = const(np.cross(w, v)), const(axial)

    def transform(self, q, origin: SE3, select: Any = slice(None)) -> SE3:
        """``origin exp(q S^)`` for the screws picked by ``select``."""
        math = self.math
        sine = math.ops.sin(q)[..., None, None]
        cosine = math.ops.cos(q)[..., None, None]
        R = math.eye3 + sine * self._K[select] + (1 - cosine) * self._K2[select]
        w_cross_v = self._w_cross_v[select]
        p = w_cross_v - math.mv(R, w_cross_v) + q[..., None] * self._axial[select]
        R0 = origin.R
        return SE3(math.ops.matmul(R0, R), math.mv(R0, p) + origin.p, math)
