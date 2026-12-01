from __future__ import annotations

import dataclasses
import pathlib
from collections.abc import Mapping
from itertools import accumulate, chain
from typing import Any

import numpy as np

from adam.core.backends import to_numpy
from adam.model.abc_factories import Joint, Link, ModelFactory
from adam.model.tree import Tree

NO_DOF = -1


@dataclasses.dataclass(frozen=True)
class FrameAttachment:
    """Tree node and rigid offset attaching a link or frame to the kinematic tree."""

    node: int  # tree node the frame is rigidly attached to
    offset: Any  # (4, 4) node-to-frame transform


@dataclasses.dataclass(frozen=True)
class ModelData:
    """Level-ordered kinematic and inertial arrays extracted from a :class:`Model`.

    Nodes are stored in breadth-first (level) order so every level is a contiguous slice
    and all bodies of a level can be processed in one batched operation.
    """

    names: tuple[str, ...]  # node names in level order, root first
    parent: np.ndarray  # (N,) parent node; the root (index 0) is its own parent
    levels: tuple[slice, ...]  # node range of every level
    parent_in_level: tuple[np.ndarray, ...]  # d >= 1: parent position in level d - 1
    children_to_parent: tuple[np.ndarray, ...]  # level d >= 1: one-hot (|L_d-1|, |L_d|)
    dof_of_node: np.ndarray  # (N,) DoF of the node's parent joint, or NO_DOF
    node_of_dof: np.ndarray  # (n,)
    dof_chain: np.ndarray  # (N, n) DoFs on the root-to-node path, own DoF included
    origin: Any  # (N, 4, 4) parent-to-node transform at q = 0
    S: np.ndarray  # (N, 6) motion subspace, zero for nodes without a DoF
    inertia: Any  # (N, 6, 6) spatial inertia in the link frame
    mass: Any  # (N,)
    com: Any  # (N, 3) CoM in the link frame
    frames: Mapping[str, FrameAttachment]  # every link and frame reachable in the tree

    @property
    def num_dofs(self) -> int:
        return len(self.node_of_dof)

    def root_path(self, node: int) -> np.ndarray:
        """Nodes from the root to ``node``, both included."""
        path = [node]
        while path[-1] != 0:
            path.append(int(self.parent[path[-1]]))
        return np.array(path[::-1])


@dataclasses.dataclass(frozen=True, slots=True)
class Model:
    """
    Model class. It describes the robot using links and frames and their connectivity"""

    name: str
    links: dict[str, Link]
    frames: dict[str, Link]
    joints: dict[str, Joint]
    tree: Tree
    NDoF: int
    actuated_joints: list[str]

    @property
    def N(self) -> int:
        """

        Returns:
            int: the number of links in the model
        """
        return len(self.links)

    @staticmethod
    def build(
        factory: ModelFactory,
        joints_name_list: list[str] = None,
        root_link: str = None,
    ) -> "Model":
        """generates the model starting from the list of joints and the links-joints factory

        Args:
            factory (ModelFactory): the factory that generates the links and the joints, starting from a description (eg. urdf)
            joints_name_list (list[str]): the list of the actuated joints
            root_link (str, optional): the link to use as the floating base. When ``None``
                the link with no parent in the model description is used.

        Returns:
            Model: the model describing the robot
        """

        joints_list = factory.get_joints()
        links_list = factory.get_links()
        frames_list = factory.get_frames()

        # a massless fixed-joint leaf is classified as a frame and
        # excluded from the tree. If it's requested as root, promote it to a real link
        # so it can be re-rooted onto.
        # promote-on-demand instead of always keeping frames in the tree
        if root_link is not None:
            frame_names = {f.name for f in frames_list}
            if root_link in frame_names:
                promoted = next(f for f in frames_list if f.name == root_link)
                frames_list = [f for f in frames_list if f.name != root_link]
                links_list = links_list + [promoted]

        # if the joints_name_list is None, set it to the list of all the joints that are not fixed
        if joints_name_list is None:
            joints_name_list = [
                joint.name for joint in joints_list if joint.type != "fixed"
            ]

        # check if the joints in the list are in the model
        for joint_str in joints_name_list:
            if joint_str not in [joint.name for joint in joints_list]:
                raise ValueError(
                    f"{joint_str} is not in the robot model. Check the joints_name_list"
                )

        # set idx to the actuated joints
        for [idx, joint_str] in enumerate(joints_name_list):
            for joint in joints_list:
                if joint.name == joint_str:
                    joint.idx = idx

        tree = Tree.build_tree(links=links_list, joints=joints_list)

        if root_link is not None and root_link != tree.root:
            tree = tree.reroot(root_link)

        # generate some useful dict
        joints: dict[str, Joint] = {joint.name: joint for joint in joints_list}
        links: dict[str, Link] = {link.name: link for link in links_list}
        frames: dict[str, Link] = {frame.name: frame for frame in frames_list}

        return Model(
            name=factory.name,
            links=links,
            frames=frames,
            joints=joints,
            tree=tree,
            NDoF=len(joints_name_list),
            actuated_joints=joints_name_list,
        )

    def get_joints_chain(self, root: str, target: str) -> list[Joint]:
        """generate the joints chains from a link to a link

        Args:
            root (str): the starting link
            target (str): the target link

        Returns:
            list[Joint]: the list of the joints
        """

        if target not in list(self.links) and target not in list(self.frames):
            raise ValueError(f"{target} is not not in the robot model.")

        if target == root:
            return []
        chain = []
        current_node = [
            joint for joint in self.joints.values() if joint.child == target
        ][0]

        chain.insert(0, current_node)
        while current_node.parent != root:
            current_node = [
                joint
                for joint in self.joints.values()
                if joint.child == current_node.parent
            ][0]
            chain.insert(0, current_node)
        return chain

    def get_total_mass(self) -> float:
        """total mass of the robot

        Returns:
            float: the total mass of the robot
        """
        mass = 0.0
        for item in self.links:
            link = self.links[item]
            mass += link.inertial.mass.array
        return mass

    def print_table(self):
        """print the table that describes the connectivity between the elements.
        You need rich to use it
        """
        try:
            from rich.console import Console
            from rich.table import Table
        except Exception:
            print("rich is not installed!")
            return

        console = Console()

        table = Table(show_header=True, header_style="bold red")
        table.add_column("Idx")
        table.add_column("Parent Link")
        table.add_column("Joint name")
        table.add_column("Child Link")
        table.add_column("Type")

        nodes = self.tree.graph

        j = 1
        for item in nodes:
            if len(nodes[item].children) != 0:
                for arc in nodes[item].arcs:
                    table.add_row(str(j), item, arc.name, arc.child, arc.type)
                    j += 1

        console.print(table)

    def to_model_data(self, ops) -> ModelData:
        """Extract level-ordered topology and backend-bound arrays for dynamics algorithms."""
        graph = self.tree.graph
        level_names = _level_order(graph, self.tree.root)
        names = tuple(chain.from_iterable(level_names))
        nodes = [graph[name] for name in names]
        index = {name: i for i, name in enumerate(names)}

        stops = list(accumulate(map(len, level_names)))
        levels = tuple(
            slice(stop - len(lv), stop) for stop, lv in zip(stops, level_names)
        )
        parent = np.array(
            [0 if n.parent_arc is None else index[n.parent.name] for n in nodes]
        )
        dof_of_node = np.array([_dof(n.parent_arc) for n in nodes], dtype=np.int64)
        parent_in_level = [
            parent[lv] - prev.start for prev, lv in zip(levels, levels[1:])
        ]

        return ModelData(
            names=names,
            parent=parent,
            levels=levels,
            parent_in_level=tuple(parent_in_level),
            children_to_parent=tuple(
                _one_hot(p, prev.stop - prev.start)
                for p, prev in zip(parent_in_level, levels)
            ),
            dof_of_node=dof_of_node,
            node_of_dof=_node_of_dof(dof_of_node, self.NDoF),
            dof_chain=_dof_chain(parent, dof_of_node, self.NDoF),
            origin=_pack_array([_joint_origin(n.parent_arc) for n in nodes], ops),
            S=np.stack([_motion_subspace(n.parent_arc) for n in nodes]),
            inertia=_pack_array([n.link.spatial_inertia() for n in nodes], ops),
            mass=_pack_scalars([n.link.inertial.mass for n in nodes], ops),
            com=_pack_array(
                [_unwrap_com(n.link.homogeneous(), ops) for n in nodes], ops
            ),
            frames=_attach_frames(self, index, ops),
        )

    def to_usd(
        self,
        usd_output_path: str | pathlib.Path,
        *,
        robot_prim_path: str = "/Robot",
    ) -> pathlib.Path:
        """Export this model to a USD file containing one articulation robot."""
        from adam.model.conversions.usd import model_to_usd

        return model_to_usd(
            model=self,
            usd_output_path=usd_output_path,
            robot_prim_path=robot_prim_path,
        )


def _unwrap(value):
    return getattr(value, "array", value)


def _is_numeric_host(value) -> bool:
    return isinstance(value, (np.ndarray, np.generic, float, int)) and not (
        isinstance(value, np.ndarray) and value.dtype == object
    )


def _pack_array(items: list, ops):
    """Stack model arrays onto ``ops`` while preserving autograd/symbolic entries."""
    raw = [_unwrap(item) for item in items]
    if all(_is_numeric_host(x) for x in raw):
        return ops.const(np.stack(raw))
    return ops.stack([ops.asarray(x) for x in raw])


def _pack_scalars(items: list, ops):
    """Stack scalar link masses onto ``ops`` without detaching differentiable/symbolic entries."""
    raw = [_unwrap(item) for item in items]
    if all(_is_numeric_host(x) for x in raw):
        return ops.const(
            np.array(
                [float(np.asarray(x).reshape(-1)[0]) for x in raw], dtype=np.float64
            )
        )
    return ops.stack([ops.asarray(x).reshape(()) for x in raw])


def _unwrap_com(homogeneous, ops):
    raw = _unwrap(homogeneous)
    if _is_numeric_host(raw):
        return raw[:3, 3]
    return ops.asarray(raw)[:3, 3]


def _joint_origin(joint: Joint | None):
    if joint is None:
        return np.eye(4)
    return joint.homogeneous(joint.math.asarray(0.0))


def _level_order(graph, root: str) -> list[list[str]]:
    levels = [[root]]
    while children := [c.name for name in levels[-1] for c in graph[name].children]:
        levels.append(children)
    return levels


def _dof(joint: Joint | None) -> int:
    return NO_DOF if joint is None or joint.idx is None else joint.idx


def _motion_subspace(joint: Joint | None) -> np.ndarray:
    if _dof(joint) == NO_DOF:
        return np.zeros(6)  # unactuated joints stay at q = 0
    return to_numpy(joint.motion_subspace()).reshape(6)


def _one_hot(rows: np.ndarray, num_rows: int) -> np.ndarray:
    matrix = np.zeros((num_rows, len(rows)))
    matrix[rows, np.arange(len(rows))] = 1.0
    return matrix


def _node_of_dof(dof_of_node: np.ndarray, num_dofs: int) -> np.ndarray:
    node_of_dof = np.full(num_dofs, NO_DOF, dtype=np.int64)
    actuated = np.flatnonzero(dof_of_node != NO_DOF)
    node_of_dof[dof_of_node[actuated]] = actuated
    return node_of_dof


def _dof_chain(
    parent: np.ndarray, dof_of_node: np.ndarray, num_dofs: int
) -> np.ndarray:
    dof_chain = np.zeros((len(parent), num_dofs), dtype=bool)
    for i in range(1, len(parent)):  # parents precede children in level order
        dof_chain[i] = dof_chain[parent[i]]
        if dof_of_node[i] != NO_DOF:
            dof_chain[i, dof_of_node[i]] = True
    return dof_chain


def _compose_frame_offset(joints: list[Joint], ops):
    """Compose fixed-joint transforms from a tree node to an attached frame."""
    origins = [_unwrap(_joint_origin(joint)) for joint in joints]
    if all(_is_numeric_host(origin) for origin in origins):
        offset = np.eye(4)
        for origin in origins:
            offset = origin @ offset
        return ops.const(offset)
    offset = ops.const(np.eye(4))
    for origin in origins:
        offset = ops.matmul(ops.asarray(origin), offset)
    return offset


def _attach_frames(
    model: Model, index: dict[str, int], ops
) -> dict[str, FrameAttachment]:
    """Attach every link and frame to the tree; frames hanging off non-fixed joints are skipped."""
    fixed_joint_of = {
        j.child: j
        for j in model.joints.values()
        if j.child in model.frames and j.type == "fixed"
    }
    attachments = {}
    for frame in {*model.links, *model.frames}:
        fixed_chain: list[Joint] = []
        current = frame
        while current not in index and current in fixed_joint_of:
            joint = fixed_joint_of[current]
            fixed_chain.append(joint)
            current = joint.parent
        if current in index:
            attachments[frame] = FrameAttachment(
                index[current], _compose_frame_offset(fixed_chain, ops)
            )
    return attachments
