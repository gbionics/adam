from __future__ import annotations

import dataclasses
from typing import Any, Iterable, Iterator, Union

import numpy.typing as npt

from adam.model.abc_factories import Joint, Link


class ReversedJoint(Joint):
    """Reverses the direction of a joint for kinematic-tree re-rooting.

    When re-rooting from ``new_root`` to the original root, each joint on
    the path needs to carry the child from its *new* parent to its *new*
    child (which are swapped with respect to the original).

    Mathematical convention (same as in ``RBDAlgorithms``):
    * ``spatial_transform(q)``  = ``adjoint_inverse(H(q))``
    * ``homogeneous(q)``        = H(q)   (4x4 homogeneous transform parent→child)

    For the reversed joint (new parent ← original child, new child ← original parent):
    * ``H_rev(q)``     = ``H_orig(q)⁻¹``
    * ``X_rev(q)``     = ``adjoint_inverse(H_rev(q))``
                       = ``adjoint_inverse(H_orig(q)⁻¹)``
                       = ``adjoint(H_orig(q))``
    * ``S_rev``        = ``-adjoint(H_orig(0)) @ S_orig``   (constant, pre-computed)
    """

    def __init__(self, original: Joint) -> None:
        self.math = original.math
        self.name = original.name
        self.parent = original.child  # swapped
        self.child = original.parent  # swapped
        self.type = original.type
        self.axis = original.axis
        self.origin = original.origin
        self.limit = original.limit
        self.idx = original.idx
        self.original = original
        # H(0) = H_from_Pos_RPY(origin.xyz, origin.rpy) for all joint types
        # (revolute/prismatic offset and fixed transform coincide at q=0).
        H0 = original.origin_transform()
        S_orig = original.motion_subspace()
        adj_H0 = original.math.adjoint(H0)
        self._H_origin = original.math.homogeneous_inverse(H0)
        self._X_origin = adj_H0
        self._motion_subspace = -(adj_H0 @ S_orig)

    def origin_transform(self) -> npt.ArrayLike:
        return self._H_origin

    def origin_spatial_transform(self) -> npt.ArrayLike:
        return self._X_origin

    def homogeneous(self, q: npt.ArrayLike) -> npt.ArrayLike:
        return self.math.homogeneous_inverse(self.original.homogeneous(q))

    def spatial_transform(self, q: npt.ArrayLike) -> npt.ArrayLike:
        return self.math.adjoint(self.original.homogeneous(q))

    def motion_subspace(self) -> npt.ArrayLike:
        return self._motion_subspace


@dataclasses.dataclass
class Node:
    """The node class"""

    name: str
    link: Link
    arcs: list[Joint]
    children: list["Node"]
    parent: Union[Link, None] = None
    parent_arc: Union[Joint, None] = None

    def __hash__(self) -> int:
        return hash(self.name)

    def get_elements(self) -> tuple[Link, Joint, Link]:
        """returns the node with its parent arc and parent link

        Returns:
            tuple[Link, Joint, Link]: the node, the parent_arc, the parent_link
        """
        return self.link, self.parent_arc, self.parent


@dataclasses.dataclass(frozen=True, slots=True)
class TreeData:
    """Precomputed topology, inertias, and static transforms of a :class:`Tree`."""

    node_count: int
    root_index: int
    node_names: tuple[str, ...]
    node_index_by_name: dict[str, int]
    node_indices: tuple[int, ...]
    rev_node_indices: tuple[int, ...]
    parent_indices: tuple[int, ...]
    joint_indices: tuple[int | None, ...]
    joints: tuple[Joint | None, ...]
    motion_subspaces: tuple[Any, ...]
    motion_subspaces_1d: tuple[Any, ...]
    spatial_inertias: tuple[Any, ...]
    link_homogeneous: tuple[Any, ...]
    link_masses: tuple[Any, ...]
    joint_index_to_node: dict[int, int]
    total_mass: Any


def _build_tree_data(tree: Tree) -> TreeData:
    """Precompute all static tree topology, inertias, and motion subspaces once."""
    node_names = tuple(tree.ordered_nodes_list)
    node_count = len(node_names)
    node_index_by_name = {name: idx for idx, name in enumerate(node_names)}
    nodes = [tree.graph[name] for name in node_names]

    math = nodes[0].link.math
    ops = math.ops
    root_motion_subspace = math.eye6

    parent_indices = [-1] * node_count
    joint_indices: list[int | None] = [None] * node_count
    joints: list[Joint | None] = [None] * node_count
    motion_subspaces: list[Any] = [None] * node_count
    motion_subspaces_1d: list[Any] = [None] * node_count
    spatial_inertias: list[Any] = [None] * node_count
    link_homogeneous: list[Any] = [None] * node_count
    link_masses: list[Any] = [None] * node_count
    joint_index_to_node: dict[int, int] = {}
    mass: Any = 0.0

    for idx, node in enumerate(nodes):
        link, joint, parent_link = node.get_elements()
        joints[idx] = joint
        spatial_inertias[idx] = link.spatial_inertia()
        link_homogeneous[idx] = link.homogeneous()
        link_masses[idx] = link.inertial.mass
        mass = mass + link.inertial.mass
        parent_indices[idx] = (
            node_index_by_name[parent_link.name] if parent_link is not None else -1
        )
        if joint is None:
            motion_subspaces[idx] = root_motion_subspace
            motion_subspaces_1d[idx] = None
            joint_indices[idx] = None
            continue

        S = joint.motion_subspace()
        motion_subspaces[idx] = S
        motion_subspaces_1d[idx] = ops.take_last(S, 0)
        joint_indices[idx] = joint.idx
        if joint.idx is not None:
            joint_index_to_node[int(joint.idx)] = idx

    node_indices = tuple(range(node_count))
    return TreeData(
        node_count=node_count,
        root_index=node_index_by_name[tree.root],
        node_names=node_names,
        node_index_by_name=node_index_by_name,
        node_indices=node_indices,
        rev_node_indices=tuple(reversed(node_indices)),
        parent_indices=tuple(parent_indices),
        joint_indices=tuple(joint_indices),
        joints=tuple(joints),
        motion_subspaces=tuple(motion_subspaces),
        motion_subspaces_1d=tuple(motion_subspaces_1d),
        spatial_inertias=tuple(spatial_inertias),
        link_homogeneous=tuple(link_homogeneous),
        link_masses=tuple(link_masses),
        joint_index_to_node=joint_index_to_node,
        total_mass=math.asarray(mass),
    )


def _reroot_graph(
    graph: dict[str, Node], current_root: str, new_root: str
) -> dict[str, Node]:
    if new_root == current_root:
        return graph
    if new_root not in graph:
        raise ValueError(
            f"{new_root!r} is not a link in the robot model. "
            f"Available links: {list(graph)}"
        )

    # Build the path [new_root, ..., old_root] following parent pointers.
    path: list[str] = []
    current: str = new_root
    while True:
        path.append(current)
        node = graph[current]
        if node.parent is None:
            break
        current = node.parent.name

    path_set: set[str] = set(path)
    new_nodes: dict[str, Node] = {
        name: Node(
            name=name,
            link=old_node.link,
            arcs=[],
            children=[],
            parent=None,
            parent_arc=None,
        )
        for name, old_node in graph.items()
    }

    # Copy all edges that are NOT on the reversal path.
    for name, old_node in graph.items():
        for joint, child_node in zip(old_node.arcs, old_node.children):
            if child_node.name in path_set:
                continue
            new_nodes[name].children.append(new_nodes[child_node.name])
            new_nodes[name].arcs.append(joint)
            new_nodes[child_node.name].parent = new_nodes[name].link
            new_nodes[child_node.name].parent_arc = joint

    # Re-wire path edges in reverse direction using ReversedJoint wrappers.
    for i in range(len(path) - 1):
        orig_joint = graph[path[i]].parent_arc
        rev_joint = ReversedJoint(orig_joint)
        new_nodes[path[i]].children.append(new_nodes[path[i + 1]])
        new_nodes[path[i]].arcs.append(rev_joint)
        new_nodes[path[i + 1]].parent = new_nodes[path[i]].link
        new_nodes[path[i + 1]].parent_arc = rev_joint

    return new_nodes


@dataclasses.dataclass
class Tree(Iterable):
    """The directed tree class"""

    graph: dict[str, Node]
    root: str
    data: TreeData = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self):
        self.ordered_nodes_list = self.get_ordered_nodes_list(self.root)
        self.data = _build_tree_data(self)

    @staticmethod
    def build_tree(
        links: list[Link],
        joints: list[Joint],
        root_link: str | None = None,
    ) -> "Tree":
        """Build the directed kinematic tree from links and joints.

        Args:
            links (list[Link]): Links of the model.
            joints (list[Joint]): Joints of the model.
            root_link (str | None, optional): Optional root link override. When
                provided and different from the natural root, the graph is re-rooted
                before constructing the ``Tree`` so static ``TreeData`` is computed once.

        Returns:
            Tree: The directed kinematic tree.
        """
        nodes: dict[str, Node] = {
            l.name: Node(
                name=l.name, link=l, arcs=[], children=[], parent=None, parent_arc=None
            )
            for l in links
        }

        for joint in joints:
            # don't add the frames
            if joint.parent not in nodes.keys() or joint.child not in nodes.keys():
                continue

            if joint.child not in {l.name for l in nodes[joint.parent].children}:
                nodes[joint.parent].children.append(nodes[joint.child])
                nodes[joint.parent].arcs.append(joint)
                nodes[joint.child].parent = nodes[joint.parent].link
                nodes[joint.child].parent_arc = joint

        roots = [l for l in nodes if nodes[l].parent is None]
        if len(roots) != 1:
            raise ValueError(f"Expected only one root, found {len(roots)}: {roots}")
        natural_root = roots[0]
        if root_link is not None and root_link != natural_root:
            nodes = _reroot_graph(nodes, natural_root, root_link)
            natural_root = root_link
        return Tree(nodes, natural_root)

    def reroot(self, new_root: str) -> "Tree":
        """Return a new ``Tree`` rooted at ``new_root``.

        Joints on the path from ``new_root`` to the original root are
        wrapped in :class:`ReversedJoint` so that their parent/child
        direction, spatial transform, and motion subspace are all consistent
        with the new root.  All other joints are unchanged.

        Args:
            new_root (str): name of the link that should become the new root.

        Returns:
            Tree: a new tree with ``new_root`` as root.

        Example:
            Given a tree ``A → B → C → D`` (with ``E`` as a child of ``A``
            and ``F`` as a child of ``D``) and ``A`` as root, rerooting at
            ``C`` reverses the path ``[C, B, A]`` and leaves subtrees
            hanging off the path (e.g. ``D``, ``E``, ``F``) unchanged::

                Original (root=A):       Rerooted (root=C):
                     A                        C
                    / \\                      / \\
                   B   E                    D   B    <- reversed joint
                   |                        |   |
                   C                        F   A    <- reversed joint
                   |                            |
                   D                            E    <- copied as-is
                   |
                   F
        """
        if new_root == self.root:
            return self
        return Tree(_reroot_graph(self.graph, self.root, new_root), new_root)

    def print(self, root):
        """prints the tree

        Args:
            root (str): the root of the tree
        """
        import pptree

        pptree.print_tree(self.graph[root])

    def get_ordered_nodes_list(self, start: str) -> list[str]:
        """get the ordered list of the nodes, given the connectivity

        Args:
            start (str): the start node

        Returns:
            list[str]: the ordered list
        """
        ordered_list = [start]
        self.get_children(self.graph[start], ordered_list)
        return ordered_list

    @classmethod
    def get_children(cls, node: Node, ordered: list[str]) -> None:
        """Recursively append descendant node names in depth-first pre-order."""
        for child in node.children:
            ordered.append(child.name)
            cls.get_children(child, ordered)

    def get_idx_from_name(self, name: str) -> int:
        """
        Args:
            name (str): node name

        Returns:
            int: the index of the node in the ordered list
        """
        idx = self.data.node_index_by_name.get(name)
        if idx is None:
            raise ValueError(f"{name!r} is not in the tree.")
        return idx

    def get_name_from_idx(self, idx: int) -> str:
        """
        Args:
            idx (int): the index in the ordered list

        Returns:
            str: the corresponding node name
        """
        return self.ordered_nodes_list[idx]

    def get_node_from_name(self, name: str) -> Node:
        """
        Args:
            name (str): the node name

        Returns:
            Node: the node istance
        """
        return self.graph[name]

    def __iter__(self) -> Iterator[Node]:
        """This method allows to iterate on the model
        Returns:
            Node: the node istance

        Yields:
            Iterator[Node]: the list of the nodes
        """
        yield from [self.graph[name] for name in self.ordered_nodes_list]

    def __reversed__(self) -> Iterator[Node]:
        """Yield nodes in reverse depth-first order."""
        yield from (self.graph[name] for name in reversed(self.ordered_nodes_list))

    def __getitem__(self, key) -> Node:
        """get the item at key in the model

        Args:
            key (Union[int, Slice]): _description_

        Returns:
            Node: _description_
        """
        return self.graph[self.ordered_nodes_list[key]]

    def __len__(self) -> int:
        """
        Returns:
            int: the length of the model
        """
        return len(self.ordered_nodes_list)
