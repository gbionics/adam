"""Static, backend-independent description of a kinematic tree for the tensorized engine.

Nodes are stored in breadth-first (level) order, so every level is a contiguous slice and
all bodies of a level can be processed by one batched operation. Joints are described
by their zero-configuration pose and their motion subspace ``S = (v, w)``: the joint
transform is ``H(q) = H0 exp(q S^)``, which covers revolute, prismatic and re-rooted
(reversed) joints without per-type code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from adam.core.backends import to_numpy
from adam.model import Model


def _skew(w: np.ndarray) -> np.ndarray:
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


@dataclass
class Tables:
    n: int  # joint DoF count (the floating base is not included)
    names: tuple[str, ...]  # node names in level order, root first
    parent: np.ndarray  # (N,) parent node, the root (index 0) is its own parent
    levels: tuple[tuple[int, int], ...]  # [start, stop) of every level
    parent_local: tuple[np.ndarray, ...]  # per level d >= 1: parent position in level d-1
    aggregator: tuple[np.ndarray, ...]  # per level d >= 1: one-hot (|L_{d-1}|, |L_d|)
    dof_of_node: np.ndarray  # (N,) DoF index of the parent joint, -1 if not actuated
    node_of_dof: np.ndarray  # (n,)
    R0: np.ndarray  # (N, 3, 3) parent-to-child rotation at q = 0
    p0: np.ndarray  # (N, 3)
    K: np.ndarray  # (N, 3, 3) skew(w), zero for nodes without a DoF
    K2: np.ndarray  # (N, 3, 3)
    c1: np.ndarray  # (N, 3) w x v
    c2: np.ndarray  # (N, 3) (w . v) w, or v for prismatic joints
    S: np.ndarray  # (N, 6) motion subspace, zero for nodes without a DoF
    inertia: np.ndarray  # (N, 6, 6) spatial inertia at the link frame
    mass: np.ndarray  # (N,)
    com: np.ndarray  # (N, 3) CoM in the link frame
    dof_chain: np.ndarray  # (N, n) bool, DoFs on the root-to-node path (node's own included)

    @property
    def num_nodes(self) -> int:
        return len(self.names)

    @property
    def total_mass(self) -> float:
        return float(self.mass.sum())

    def node_index(self, name: str) -> int:
        return self.names.index(name)


def build_tables(model: Model) -> Tables:
    graph = model.tree.graph
    root = model.tree.root

    order = [root]
    levels = [(0, 1)]
    frontier = [root]
    while True:
        frontier = [c.name for name in frontier for c in graph[name].children]
        if not frontier:
            break
        levels.append((len(order), len(order) + len(frontier)))
        order += frontier
    N, n = len(order), model.NDoF
    index = {name: i for i, name in enumerate(order)}

    parent = np.zeros(N, dtype=np.int64)
    dof_of_node = np.full(N, -1, dtype=np.int64)
    R0 = np.tile(np.eye(3), (N, 1, 1))
    p0 = np.zeros((N, 3))
    S = np.zeros((N, 6))
    K, K2 = np.zeros((N, 3, 3)), np.zeros((N, 3, 3))
    c1, c2 = np.zeros((N, 3)), np.zeros((N, 3))
    inertia = np.zeros((N, 6, 6))
    mass, com = np.zeros(N), np.zeros((N, 3))

    for i, name in enumerate(order):
        link, joint, parent_link = graph[name].get_elements()
        inertia[i] = to_numpy(link.spatial_inertia())
        mass[i] = float(to_numpy(link.inertial.mass))
        com[i] = to_numpy(link.homogeneous())[:3, 3]
        if joint is None:
            continue
        parent[i] = index[parent_link.name]
        H0 = joint_homogeneous(joint, np.zeros(1))[0]
        R0[i], p0[i] = H0[:3, :3], H0[:3, 3]
        if joint.idx is None:
            continue  # unactuated joints stay at q = 0
        dof_of_node[i] = joint.idx
        S[i] = to_numpy(joint.motion_subspace()).reshape(6)
        v, w = S[i, :3], S[i, 3:]
        w_norm = np.linalg.norm(w)
        norm = w_norm if w_norm > 0 else np.linalg.norm(v)
        if abs(norm - 1.0) > 1e-6:
            raise ValueError(
                f"Joint '{joint.name}' axis must be a unit vector (norm is {norm:.6g})."
            )
        K[i] = _skew(w)
        K2[i] = K[i] @ K[i]
        c1[i] = np.cross(w, v)
        c2[i] = (w @ v) * w if w_norm > 0 else v

    node_of_dof = np.full(n, -1, dtype=np.int64)
    for i in np.flatnonzero(dof_of_node >= 0):
        node_of_dof[dof_of_node[i]] = i
    if n and (node_of_dof < 0).any():
        raise ValueError(
            "Some joints of `joints_name_list` are not part of the kinematic tree: "
            f"DoF indices {np.flatnonzero(node_of_dof < 0).tolist()}"
        )

    parent_local, aggregator = [], []
    for d in range(1, len(levels)):
        (a, b), (pa, pb) = levels[d], levels[d - 1]
        local = parent[a:b] - pa
        parent_local.append(local)
        agg = np.zeros((pb - pa, b - a))
        agg[local, np.arange(b - a)] = 1.0
        aggregator.append(agg)

    dof_chain = np.zeros((N, n), dtype=bool)
    for i in range(1, N):
        dof_chain[i] = dof_chain[parent[i]]
        if dof_of_node[i] >= 0:
            dof_chain[i, dof_of_node[i]] = True

    return Tables(
        n=n,
        names=tuple(order),
        parent=parent,
        levels=tuple(levels),
        parent_local=tuple(parent_local),
        aggregator=tuple(aggregator),
        dof_of_node=dof_of_node,
        node_of_dof=node_of_dof,
        R0=R0,
        p0=p0,
        K=K,
        K2=K2,
        c1=c1,
        c2=c2,
        S=S,
        inertia=inertia,
        mass=mass,
        com=com,
        dof_chain=dof_chain,
    )


def joint_homogeneous(joint, q: np.ndarray) -> np.ndarray:
    """Evaluate ``joint.homogeneous`` for a (k,) array of joint values; returns (k, 4, 4)."""
    return np.broadcast_to(to_numpy(joint.homogeneous(joint.math.asarray(q))), (len(q), 4, 4))


def joint_spatial_transform(joint, q: np.ndarray) -> np.ndarray:
    """Evaluate ``joint.spatial_transform`` for a (k,) array of joint values; returns (k, 6, 6)."""
    return np.broadcast_to(to_numpy(joint.spatial_transform(joint.math.asarray(q))), (len(q), 6, 6))


@dataclass
class FrameInfo:
    node: int  # tree node the frame is rigidly attached to
    H_static: np.ndarray | None  # node-to-frame transform, None when it is the identity
    chain_mask: np.ndarray  # (n,) DoFs on the root-to-frame path


def resolve_frames(model: Model, tables: Tables) -> dict[str, FrameInfo]:
    """Attach every link and frame to the tree; frames hanging off non-fixed joints are skipped."""
    names = set(tables.names)
    frame_joints = {j.child: j for j in model.joints.values() if j.child in model.frames}
    out = {}
    for frame in {*model.links, *model.frames}:
        H_static, current = None, frame
        while current not in names:
            joint = frame_joints.get(current)
            if joint is None or joint.type != "fixed":
                break
            H = joint_homogeneous(joint, np.zeros(1))[0]
            H_static = H if H_static is None else H @ H_static
            current = joint.parent
        if current not in names:
            continue
        attach = tables.node_index(current)
        out[frame] = FrameInfo(attach, H_static, tables.dof_chain[attach])
    return out
