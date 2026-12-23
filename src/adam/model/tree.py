from __future__ import annotations

import dataclasses
from collections.abc import Iterator

from adam.model.abc_factories import Joint, Link


@dataclasses.dataclass
class Node:
    """A link, the joint moving it and the joints attached to it."""

    name: str
    link: Link
    parent_arc: Joint | None = None
    arcs: list[Joint] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class Tree:
    """Directed kinematic tree, iterated depth-first from the root."""

    graph: dict[str, Node]
    root: str

    @staticmethod
    def build_tree(
        links: list[Link], joints: list[Joint], root_link: str | None = None
    ) -> Tree:
        """Build the tree connecting ``links``.

        Args:
            links (list[Link]): Links of the model.
            joints (list[Joint]): Joints of the model. Those attached to other elements,
                such as frames, are ignored.
            root_link (str | None, optional): Root of the tree. Defaults to the only link
                without a parent. The joints on the path between the two are reversed.
        """
        links_by_name = {link.name: link for link in links}
        connected: dict[str, list[Joint]] = {name: [] for name in links_by_name}
        children = set()
        for joint in joints:
            if joint.parent in links_by_name and joint.child in links_by_name:
                connected[joint.parent].append(joint)
                connected[joint.child].append(joint)
                children.add(joint.child)

        roots = [name for name in links_by_name if name not in children]
        if len(roots) != 1:
            raise ValueError(f"Expected only one root, found {len(roots)}: {roots}")
        root = roots[0] if root_link is None else root_link
        if root not in links_by_name:
            raise ValueError(f"{root!r} is not a link in the robot model.")

        graph: dict[str, Node] = {}

        def visit(name: str, parent_arc: Joint | None) -> None:
            node = graph[name] = Node(name, links_by_name[name], parent_arc)
            for joint in connected[name]:
                arc = joint if joint.parent == name else joint.reversed()
                if arc.child not in graph:
                    node.arcs.append(arc)
                    visit(arc.child, arc)

        visit(root, None)
        return Tree(graph, root)

    def __iter__(self) -> Iterator[Node]:
        return iter(self.graph.values())

    def __reversed__(self) -> Iterator[Node]:
        return reversed(self.graph.values())

    def __len__(self) -> int:
        return len(self.graph)
