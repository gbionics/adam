import numpy as np
import numpy.typing as npt

from adam.core.backends import _Ops


def _shape_tuple(shape: tuple) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(shape[0])
    return shape


class SpatialAlgebra:
    """Spatial-vector operations implemented over a backend's raw array ops.

    Spatial vectors are ordered ``[linear; angular]`` and all operations broadcast over
    leading batch dimensions.
    """

    def __init__(self, ops: _Ops):
        self.ops = ops
        skew, motion, force = (ops.const(b) for b in self._cross_product_bases())
        self._skew_basis, self._motion_basis, self._force_basis = skew, motion, force
        self._eye3 = ops.const(np.eye(3))
        self._bottom_row = ops.const(np.array([[0.0, 0.0, 0.0, 1.0]]))

    @staticmethod
    def skew_matrix(w: np.ndarray) -> np.ndarray:
        """NumPy ``skew(w)`` for vectors ``w`` of shape (..., 3)."""
        x, y, z = np.moveaxis(w, -1, 0)
        zero = np.zeros_like(x)
        rows = [zero, -z, y, z, zero, -x, -y, x, zero]
        return np.stack(rows, -1).reshape(w.shape[:-1] + (3, 3))

    @classmethod
    def _cross_product_bases(cls) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Linear maps from vectors to their skew and spatial cross-product matrices."""
        skew = cls.skew_matrix(np.eye(3))
        motion = np.zeros((6, 6, 6))
        for k in range(3):
            motion[k, :3, 3:] = skew[k]
            motion[3 + k, :3, :3] = motion[3 + k, 3:, 3:] = skew[k]
        force = -np.swapaxes(motion, -1, -2)
        return skew.reshape(3, 9), motion.reshape(6, 36), force.reshape(6, 36)

    def mv(self, A, x):
        return self.ops.matmul(A, x[..., None])[..., 0]

    def skew(self, w):
        return self.ops.matmul(w, self._skew_basis).reshape(w.shape[:-1] + (3, 3))

    def cross(self, a, b):
        return self.mv(self.skew(a), b)

    def motion_cross_matrix(self, v):
        return self.ops.matmul(v, self._motion_basis).reshape(v.shape[:-1] + (6, 6))

    def force_cross_matrix(self, v):
        return self.ops.matmul(v, self._force_basis).reshape(v.shape[:-1] + (6, 6))

    def upper_block_triangular(self, A, B):
        """Return ``[[A, B], [0, A]]``."""
        if A.shape != B.shape:
            shape = np.broadcast_shapes(A.shape, B.shape)
            A = self.ops.expand(A, shape)
            B = self.ops.expand(B, shape)
        cat = self.ops.cat
        return cat([cat([A, B], -1), cat([self.ops.zeros(A.shape), A], -1)], -2)

    def block_diagonal_rotation(self, R):
        """Return ``diag(R, R)``."""
        return self.upper_block_triangular(R, self.ops.zeros(R.shape))

    def homogeneous(self, R, p):
        """Return the 4x4 transform of pose ``(R, p)``."""
        if R.shape[:-2] != p.shape[:-1]:
            batch = np.broadcast_shapes(R.shape[:-2], p.shape[:-1])
            R = self.ops.expand(R, batch + (3, 3))
            p = self.ops.expand(p, batch + (3,))
        bottom = self.ops.expand(self._bottom_row, R.shape[:-2] + (1, 4))
        return self.ops.cat([self.ops.cat([R, p[..., None]], -1), bottom], -2)

    def homogeneous_inverse(self, H):
        R_T = self.ops.swap(H[..., :3, :3])
        p = -self.mv(R_T, H[..., :3, 3])
        return self.homogeneous(R_T, p)

    def motion_transform(self, R, p):
        """Return ``[[R, skew(p) R], [0, R]]`` for pose ``(R, p)``."""
        return self.upper_block_triangular(R, self.ops.matmul(self.skew(p), R))

    def motion_transform_inverse(self, R, p):
        R_transpose = self.ops.swap(R)
        return self.motion_transform(R_transpose, -self.mv(R_transpose, p))

    def adjoint(self, H):
        return self.motion_transform(H[..., :3, :3], H[..., :3, 3])

    def adjoint_inverse(self, H):
        return self.motion_transform_inverse(H[..., :3, :3], H[..., :3, 3])

    def _pose_derivative(self, H, v):
        R, p = H[..., :3, :3], H[..., :3, 3]
        omega = v[..., 3:]
        R_dot = self.ops.matmul(self.skew(omega), R)
        p_dot = v[..., :3] - self.cross(p, omega)
        return R, p, R_dot, p_dot

    def adjoint_derivative(self, H, v):
        R, p, R_dot, p_dot = self._pose_derivative(H, v)
        upper_right = self.ops.matmul(self.skew(p_dot), R) + self.ops.matmul(
            self.skew(p), R_dot
        )
        return self.upper_block_triangular(R_dot, upper_right)

    def adjoint_inverse_derivative(self, H, v):
        R, p, R_dot, p_dot = self._pose_derivative(H, v)
        R_T, R_dot_T = self.ops.swap(R), self.ops.swap(R_dot)
        upper_right = -self.ops.matmul(R_dot_T, self.skew(p)) - self.ops.matmul(
            R_T, self.skew(p_dot)
        )
        return self.upper_block_triangular(R_dot_T, upper_right)

    def adjoint_mixed(self, H):
        return self.block_diagonal_rotation(H[..., :3, :3])

    def adjoint_mixed_inverse(self, H):
        return self.block_diagonal_rotation(self.ops.swap(H[..., :3, :3]))

    def adjoint_mixed_derivative(self, H, v):
        R = H[..., :3, :3]
        R_dot = self.ops.matmul(self.skew(v[..., 3:]), R)
        return self.block_diagonal_rotation(R_dot)

    def transform_motion(self, R, p, m):
        """Apply ``motion_transform(R, p)`` to the motion vector ``m`` without building it."""
        angular = self.mv(R, m[..., 3:])
        linear = self.mv(R, m[..., :3]) + self.cross(p, angular)
        return self.ops.cat([linear, angular], -1)

    def transform_force(self, R, p, f):
        """Apply the force transform of pose ``(R, p)`` to the force vector ``f``."""
        linear = self.mv(R, f[..., :3])
        angular = self.mv(R, f[..., 3:]) + self.cross(p, linear)
        return self.ops.cat([linear, angular], -1)

    def _axis_rotation(self, q, axis: int):
        c, s = self.ops.cos(q), self.ops.sin(q)
        z = self.ops.zeros(c.shape)
        o = z + 1
        if axis == 0:
            rows = [[o, z, z], [z, c, -s], [z, s, c]]
        elif axis == 1:
            rows = [[c, z, s], [z, o, z], [-s, z, c]]
        else:
            rows = [[c, -s, z], [s, c, z], [z, z, o]]
        return self.ops.stack([self.ops.stack(r, -1) for r in rows], -2)

    def rotation_x(self, q):
        return self._axis_rotation(q, 0)

    def rotation_y(self, q):
        return self._axis_rotation(q, 1)

    def rotation_z(self, q):
        return self._axis_rotation(q, 2)

    def rotation_from_rpy(self, rpy):
        mm = self.ops.matmul
        return mm(
            mm(self.rotation_z(rpy[..., 2]), self.rotation_y(rpy[..., 1])),
            self.rotation_x(rpy[..., 0]),
        )

    def rotation_from_axis_angle(self, axis, q):
        K = self.skew(axis)
        K2 = self.ops.matmul(K, K)
        s = self.ops.sin(q)[..., None, None]
        c = self.ops.cos(q)[..., None, None]
        return self._eye3 + s * K + (1 - c) * K2

    def revolute_rotation(self, rpy, axis, q):
        R_axis = self.rotation_from_axis_angle(axis, q)
        R_rpy = self.rotation_from_rpy(rpy)
        # XLA compiles a batched-times-batched matmul faster than static-times-batched.
        if R_rpy.ndim < R_axis.ndim:
            R_rpy = self.ops.expand(R_rpy, R_axis.shape)
        return self.ops.matmul(R_rpy, R_axis)

    def revolute_transform(self, xyz, rpy, axis, q):
        return self.homogeneous(self.revolute_rotation(rpy, axis, q), xyz)

    def prismatic_transform(self, xyz, rpy, axis, q):
        R = self.rotation_from_rpy(rpy)
        # The axis is expressed in the joint frame, i.e. rotated by the origin rpy.
        p = xyz + q[..., None] * self.mv(R, axis)
        return self.homogeneous(R, p)

    def spatial_inertia(self, inertia_matrix, mass, c, rpy):
        Sc = self.skew(c)
        R = self.rotation_from_rpy(rpy)
        m = mass[..., None, None]
        mm, swap, cat = self.ops.matmul, self.ops.swap, self.ops.cat
        mass_I3 = m * self._eye3
        mass_Sc = m * Sc
        mass_Sc_T = swap(mass_Sc)
        bottom_right = mm(mm(R, inertia_matrix), swap(R)) + m * mm(Sc, swap(Sc))
        if not (mass_I3.shape == mass_Sc.shape == bottom_right.shape):
            shape = np.broadcast_shapes(
                mass_I3.shape, mass_Sc.shape, bottom_right.shape
            )
            mass_I3 = self.ops.expand(mass_I3, shape)
            mass_Sc = self.ops.expand(mass_Sc, shape)
            mass_Sc_T = self.ops.expand(mass_Sc_T, shape)
            bottom_right = self.ops.expand(bottom_right, shape)
        return cat(
            [cat([mass_I3, mass_Sc_T], -1), cat([mass_Sc, bottom_right], -1)], -2
        )


class ScrewMotion:
    """Joint motions ``exp(q S^)`` along motion subspaces ``S = (v, w)`` (..., 6) with unit axes.

    With ``K = skew(w)`` the rotation is ``R = I + sin(q) K + (1 - cos(q)) K^2`` and the
    translation is ``p = (I - R) (w x v) + q c``, where ``c`` is the translation along the
    screw axis (``v`` for prismatic joints, whose ``w`` is zero). A zero ``S`` (fixed joint)
    gives the identity.
    """

    def __init__(self, S: np.ndarray, ops: _Ops):
        S = np.asarray(S, dtype=np.float64)
        v, w = S[..., :3], S[..., 3:]
        K = SpatialAlgebra.skew_matrix(w)
        prismatic = ~w.any(-1, keepdims=True)
        axial = np.where(prismatic, v, (w * v).sum(-1, keepdims=True) * w)
        self.ops = ops
        self._K, self._K2 = ops.const(K), ops.const(K @ K)
        self._w_cross_v, self._axial = ops.const(np.cross(w, v)), ops.const(axial)
        self._eye3 = ops.const(np.eye(3))

    def transform(self, q, R0, p0, select=slice(None)):
        """Pose ``(R0, p0) exp(q S^)`` as ``(R, p)`` of the screws picked by ``select``."""
        ops = self.ops
        sine = ops.sin(q)[..., None, None]
        cosine = ops.cos(q)[..., None, None]
        R = self._eye3 + sine * self._K[select] + (1 - cosine) * self._K2[select]
        w_cross_v = self._w_cross_v[select]
        rotated = ops.matmul(R, w_cross_v[..., None])[..., 0]
        p = w_cross_v - rotated + q[..., None] * self._axial[select]
        p = ops.matmul(R0, p[..., None])[..., 0] + p0
        return ops.matmul(R0, R), p


class SpatialMath:
    """Backend-agnostic geometric and spatial-algebra operations returning native arrays."""

    def __init__(self, ops: _Ops):
        self._ops = ops
        self._algebra = SpatialAlgebra(ops)

    @property
    def ops(self) -> _Ops:
        return self._ops

    def _as_ops(self, x):
        return self._ops.asarray(x)

    def _as_vec(self, x):
        a = self._as_ops(x)
        return a[..., 0] if a.ndim >= 2 and a.shape[-1] == 1 else a

    def _as_scalar(self, x):
        """Backend array for a joint value or angle; backends may override it.

        CasADi has no 0-D matrices, so its override collapses ``1x1`` inputs to a scalar.
        """
        return self._as_ops(x)

    def _as_output(self, x):
        return self._ops.output(x)

    def zeros(self, *shape):
        """Return a zero array of the given shape."""
        return self._as_output(self._ops.zeros(_shape_tuple(shape)))

    def eye(self, *shape):
        """Return an identity matrix (optionally batched with leading dimensions)."""
        *batch, n = _shape_tuple(shape)
        n = int(n)
        base = self._ops.const(np.eye(n))
        return self._as_output(
            self._ops.expand(base, (*batch, n, n)) if batch else base
        )

    def asarray(self, x):
        """Convert ``x`` into a native backend array."""
        return self._as_output(self._ops.asarray(x))

    def vertcat(self, *x):
        """Vertical concatenation of elements ``x`` (scalars and 1-D vectors become rows)."""
        rows = [self._as_ops(xi) for xi in x]
        rows = [r if r.ndim >= 2 else r.reshape(1, -1) for r in rows]
        return self._as_output(self._ops.cat(rows, axis=0))

    def concatenate(self, x: npt.ArrayLike, axis: int = 0) -> npt.ArrayLike:
        """Concatenation of elements ``x`` along ``axis``."""
        return self._as_output(self._ops.cat([self._as_ops(xi) for xi in x], axis=axis))

    def stack(self, x: npt.ArrayLike, axis: int = 0) -> npt.ArrayLike:
        """Stack elements ``x`` along ``axis``."""
        return self._as_output(
            self._ops.stack([self._as_ops(xi) for xi in x], axis=axis)
        )

    def mtimes(self, x: npt.ArrayLike, y: npt.ArrayLike) -> npt.ArrayLike:
        return self.asarray(x) @ self.asarray(y)

    def solve(self, A: npt.ArrayLike, B: npt.ArrayLike) -> npt.ArrayLike:
        """Solve the linear system ``A @ X = B``, supporting batched matrix and vector RHS."""
        a, b = self._as_ops(A), self._as_ops(B)
        if (
            b.ndim >= 2
            and a.shape[:-1] == b.shape
            and b.shape != (a.shape[-1], a.shape[-1])
        ):
            return self._as_output(self._ops.solve(a, b[..., None])[..., 0])
        return self._as_output(self._ops.solve(a, b))

    def sin(self, x: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            x (npt.ArrayLike): angle value

        Returns:
            npt.ArrayLike: sin value of x
        """
        return self._as_output(self._ops.sin(self._as_ops(x)))

    def cos(self, x: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            x (npt.ArrayLike): angle value

        Returns:
            npt.ArrayLike: cos value of angle x
        """
        return self._as_output(self._ops.cos(self._as_ops(x)))

    def skew(self, x: npt.ArrayLike) -> npt.ArrayLike:
        """Return the 3x3 skew-symmetric matrix of vector ``x``."""
        return self._as_output(self._algebra.skew(self._as_vec(x)))

    def R_from_axis_angle(self, axis, q):
        """
        axis: (...,3) - normalized axis vector, batched if q is batched
        q   : (...,)  - rotation angle, batched or scalar
        returns: (...,3,3) - rotation matrix
        """
        return self._as_output(
            self._algebra.rotation_from_axis_angle(
                self._as_vec(axis), self._as_scalar(q)
            )
        )

    def Rx(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            q (npt.ArrayLike): angle value

        Returns:
            npt.ArrayLike: rotation matrix around x axis
        """
        return self._as_output(self._algebra.rotation_x(self._as_scalar(q)))

    def Ry(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            q (npt.ArrayLike): angle value

        Returns:
            npt.ArrayLike: rotation matrix around y axis
        """
        return self._as_output(self._algebra.rotation_y(self._as_scalar(q)))

    def Rz(self, q: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            q (npt.ArrayLike): angle value

        Returns:
            npt.ArrayLike: rotation matrix around z axis
        """
        return self._as_output(self._algebra.rotation_z(self._as_scalar(q)))

    def H_revolute_joint(
        self,
        xyz: npt.ArrayLike,
        rpy: npt.ArrayLike,
        axis: npt.ArrayLike,
        q: npt.ArrayLike,
    ) -> npt.ArrayLike:
        """
        Args:
            xyz (npt.ArrayLike): joint origin in the urdf
            rpy (npt.ArrayLike): joint orientation in the urdf
            axis (npt.ArrayLike): joint axis in the urdf
            q (npt.ArrayLike): joint angle value

        Returns:
            npt.ArrayLike: Homogeneous transform
        """
        return self._as_output(
            self._algebra.revolute_transform(
                self._as_vec(xyz),
                self._as_vec(rpy),
                self._as_vec(axis),
                self._as_scalar(q),
            )
        )

    def joint_transform(self, H0, S: np.ndarray, q):
        """Joint transform ``H0 exp(q S^)`` for the motion subspace ``S`` (6,) at value ``q``."""
        H0 = self._as_ops(H0)
        R, p = ScrewMotion(S, self._ops).transform(
            self._as_scalar(q), H0[..., :3, :3], H0[..., :3, 3]
        )
        return self._as_output(self._algebra.homogeneous(R, p))

    def homogeneous(self, R, p):
        return self._as_output(
            self._algebra.homogeneous(self._as_ops(R), self._as_vec(p))
        )

    def H_prismatic_joint(
        self,
        xyz: npt.ArrayLike,
        rpy: npt.ArrayLike,
        axis: npt.ArrayLike,
        q: npt.ArrayLike,
    ) -> npt.ArrayLike:
        """
        Args:
            xyz (npt.ArrayLike): joint origin in the urdf
            rpy (npt.ArrayLike): joint orientation in the urdf
            axis (npt.ArrayLike): joint axis in the urdf
            q (npt.ArrayLike): joint angle value

        Returns:
            npt.ArrayLike: Homogeneous transform
        """
        return self._as_output(
            self._algebra.prismatic_transform(
                self._as_vec(xyz),
                self._as_vec(rpy),
                self._as_vec(axis),
                self._as_scalar(q),
            )
        )

    def H_from_Pos_RPY(self, xyz: npt.ArrayLike, rpy: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            xyz (npt.ArrayLike): translation vector
            rpy (npt.ArrayLike): rotation as rpy angles

        Returns:
            npt.ArrayLike: Homegeneous transform
        """
        return self._as_output(
            self._algebra.homogeneous(
                self._algebra.rotation_from_rpy(self._as_vec(rpy)),
                self._as_vec(xyz),
            )
        )

    def R_from_RPY(self, rpy: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
           rpy (npt.ArrayLike): rotation as rpy angles

        Returns:
            npt.ArrayLike: Rotation matrix
        """
        return self._as_output(self._algebra.rotation_from_rpy(self._as_vec(rpy)))

    def spatial_inertia(
        self,
        inertia_matrix: npt.ArrayLike,
        mass: npt.ArrayLike,
        c: npt.ArrayLike,
        rpy: npt.ArrayLike,
    ) -> npt.ArrayLike:
        """
        Args:
            inertia_matrix (npt.ArrayLike): inertia values from urdf
            mass (npt.ArrayLike): mass value from urdf
            c (npt.ArrayLike): origin of the link from urdf
            rpy (npt.ArrayLike): orientation of the link from the urdf

        Returns:
            npt.ArrayLike: the 6x6 inertia matrix expressed at the origin of the link (with rotation)
        """
        return self._as_output(
            self._algebra.spatial_inertia(
                self._as_ops(inertia_matrix),
                self._as_scalar(mass),
                self._as_vec(c),
                self._as_vec(rpy),
            )
        )

    def spatial_skew(self, v: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            v (npt.ArrayLike): 6D vector

        Returns:
            npt.ArrayLike: spatial skew matrix
        """
        return self._as_output(self._algebra.motion_cross_matrix(self._as_vec(v)))

    def spatial_skew_star(self, v: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            v (npt.ArrayLike): 6D vector

        Returns:
            npt.ArrayLike: negative spatial skew matrix traspose
        """
        return self._as_output(self._algebra.force_cross_matrix(self._as_vec(v)))

    def adjoint(self, H: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform

        Returns:
            npt.ArrayLike: adjoint matrix
        """
        return self._as_output(self._algebra.adjoint(self._as_ops(H)))

    def adjoint_derivative(self, H: npt.ArrayLike, v: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform
            v (npt.ArrayLike): 6D twist

        Returns:
            npt.ArrayLike: adjoint matrix derivative
        """
        return self._as_output(
            self._algebra.adjoint_derivative(self._as_ops(H), self._as_vec(v))
        )

    def adjoint_inverse(self, H: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform

        Returns:
            npt.ArrayLike: adjoint matrix
        """
        return self._as_output(self._algebra.adjoint_inverse(self._as_ops(H)))

    def adjoint_inverse_derivative(
        self, H: npt.ArrayLike, v: npt.ArrayLike
    ) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform
            v (npt.ArrayLike): 6D twist

        Returns:
            npt.ArrayLike: adjoint matrix derivative
        """
        return self._as_output(
            self._algebra.adjoint_inverse_derivative(self._as_ops(H), self._as_vec(v))
        )

    def adjoint_mixed(self, H: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform

        Returns:
            npt.ArrayLike: adjoint matrix
        """
        return self._as_output(self._algebra.adjoint_mixed(self._as_ops(H)))

    def adjoint_mixed_inverse(self, H: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform

        Returns:
            npt.ArrayLike: adjoint matrix
        """
        return self._as_output(self._algebra.adjoint_mixed_inverse(self._as_ops(H)))

    def adjoint_mixed_derivative(
        self, H: npt.ArrayLike, v: npt.ArrayLike
    ) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform
            v (npt.ArrayLike): 6D twist

        Returns:
            npt.ArrayLike: adjoint matrix derivative
        """
        return self._as_output(
            self._algebra.adjoint_mixed_derivative(self._as_ops(H), self._as_vec(v))
        )

    def homogeneous_inverse(self, H: npt.ArrayLike) -> npt.ArrayLike:
        """
        Args:
            H (npt.ArrayLike): Homogeneous transform

        Returns:
            npt.ArrayLike: inverse of the homogeneous transform
        """
        return self._as_output(self._algebra.homogeneous_inverse(self._as_ops(H)))
