"""Joint-local transforms used by the tensorized kinematics and dynamics algorithms."""

from __future__ import annotations

import numpy as np

from adam.core.tables import Tables


class JointTransforms:
    """Evaluate joint parent-to-child transforms from precomputed screw data."""

    def __init__(self, tables: Tables, ops):
        self.ops = ops
        const, index = ops.const, ops.index
        self._R0, self._p0 = const(tables.R0), const(tables.p0)
        self._K, self._K2 = const(tables.K), const(tables.K2)
        self._c1, self._c2 = const(tables.c1), const(tables.c2)
        self._dof_idx = index(
            np.where(
                tables.dof_of_node >= 0, tables.dof_of_node, tables.n
            )
        )
        self._eye3 = const(np.eye(3))

    def node_values(self, values):
        """Gather DoF values into node order; non-actuated nodes receive zero."""
        extended = self.ops.cat(
            [values, self.ops.zeros(values.shape[:-1] + (1,))], -1
        )
        return extended[..., self._dof_idx]

    def local(self, q):
        """Return joint poses ``(R, p)`` via the screw exponential ``H0 exp(q S^)``."""
        theta = self.node_values(q)
        sine = self.ops.sin(theta)[..., None, None]
        cosine = self.ops.cos(theta)[..., None, None]
        R = self._eye3 + sine * self._K + (1 - cosine) * self._K2
        rotated_c1 = self.ops.matmul(R, self._c1[..., None])[..., 0]
        p = self._c1 - rotated_c1 + theta[..., None] * self._c2
        p = self.ops.matmul(self._R0, p[..., None])[..., 0] + self._p0
        return self.ops.matmul(self._R0, R), p
