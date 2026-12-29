from __future__ import annotations

import dataclasses
import pathlib
import warnings

import numpy.typing as npt
from prettytable import PrettyTable

from adam.model.abc_factories import Joint, Link, ModelFactory
from adam.model.tree import Tree


@dataclasses.dataclass(frozen=True, slots=True)
class Body:
    """Links rigidly connected to each other, moved by one actuated joint.

    The body frame is the frame of the child link of ``joint``. The floating base has no
    joint and no parent.
    """

    joint: Joint | None
    parent: int | None
    inertia: npt.ArrayLike


@dataclasses.dataclass(frozen=True, slots=True)
class Model:
    """Robot model.

    ``tree`` describes how links are connected, while ``bodies`` is the equivalent system
    seen by the algorithms: links connected by non-actuated joints are lumped together, and
    ``attachments`` locates each link and frame in its body.
    """

    name: str
    links: dict[str, Link]
    frames: dict[str, Link]
    joints: dict[str, Joint]
    tree: Tree
    actuated_joints: list[str]
    bodies: list[Body]
    attachments: dict[str, tuple[int, npt.ArrayLike]]

    @property
    def NDoF(self) -> int:
        return len(self.actuated_joints)

    @staticmethod
    def build(
        factory: ModelFactory,
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
    ) -> Model:
        """Build the model from the elements created by a factory.

        Args:
            factory (ModelFactory): Factory creating links, frames and joints.
            joints_name_list (list[str] | None, optional): Actuated joints, in the order of
                the joint vector. Defaults to all the non-fixed joints.
            root_link (str | None, optional): Link or frame used as floating base. Defaults
                to the link without a parent.
        """
        joints = {joint.name: joint for joint in factory.get_joints()}
        links = {link.name: link for link in factory.get_links()}
        frames = {frame.name: frame for frame in factory.get_frames()}
        if root_link in frames:
            links[root_link] = frames.pop(root_link)

        if joints_name_list is None:
            joints_name_list = [j.name for j in joints.values() if j.type != "fixed"]
        joints_name_list = list(joints_name_list)
        if len(set(joints_name_list)) != len(joints_name_list):
            raise ValueError(f"Duplicate names in the joint list: {joints_name_list}")
        unknown_joints = [name for name in joints_name_list if name not in joints]
        if unknown_joints:
            raise ValueError(f"{unknown_joints} are not in the robot model.")
        _check_actuated_joints([joints[name] for name in joints_name_list])
        for idx, name in enumerate(joints_name_list):
            joints[name].idx = idx

        tree = Tree.build_tree(list(links.values()), list(joints.values()), root_link)
        bodies, attachments = _lump_links(tree)
        for joint in joints.values():
            if joint.child in frames:
                body, H = attachments[joint.parent]
                attachments[joint.child] = body, H @ joint.origin_transform()

        return Model(
            name=factory.name,
            links=links,
            frames=frames,
            joints=joints,
            tree=tree,
            actuated_joints=joints_name_list,
            bodies=bodies,
            attachments=attachments,
        )

    def attachment(self, frame: str) -> tuple[int, npt.ArrayLike]:
        """Index of the body holding a link or frame, and transform from the frame to it."""
        if frame not in self.attachments:
            raise ValueError(f"{frame} is not in the robot model.")
        return self.attachments[frame]

    def path_to_base(self, body_index: int) -> list[Body]:
        """Bodies from ``body_index`` to the floating base, which is excluded."""
        path = []
        while body_index > 0:
            path.append(self.bodies[body_index])
            body_index = self.bodies[body_index].parent
        return path

    def get_total_mass(self) -> npt.ArrayLike:
        """Total mass of the robot."""
        return sum(link.inertial.mass for link in self.links.values())

    def print_table(self) -> None:
        """Print the table describing the connectivity between the elements."""
        table = PrettyTable(["Idx", "Parent Link", "Joint name", "Child Link", "Type"])
        arcs = [arc for node in self.tree for arc in node.arcs]
        for i, arc in enumerate(arcs, start=1):
            table.add_row([i, arc.parent, arc.name, arc.child, arc.type])
        print(table)

    def to_usd(
        self,
        usd_output_path: str | pathlib.Path,
        *,
        robot_prim_path: str = "/Robot",
    ) -> pathlib.Path:
        """Export this model to a USD file containing one articulation robot."""
        from adam.model.conversions.usd import model_to_usd

        return model_to_usd(self, usd_output_path, robot_prim_path=robot_prim_path)


def _check_actuated_joints(joints: list[Joint]) -> None:
    """Reject the joints without a kinematic model, and warn about the fixed ones."""
    supported = ("fixed", "prismatic", "revolute", "continuous")
    unsupported = {j.name: j.type for j in joints if j.type not in supported}
    if unsupported:
        raise ValueError(
            f"Unsupported types of the actuated joints: {unsupported}. Leave them out of "
            "`joints_name_list` to lock them."
        )
    fixed = [joint.name for joint in joints if joint.type == "fixed"]
    if fixed:
        warnings.warn(
            f"The actuated joints {fixed} are fixed: the mass matrix is singular and the "
            "forward dynamics is not defined.",
            stacklevel=2,
        )


def _lump_links(tree: Tree) -> tuple[list[Body], dict[str, tuple[int, npt.ArrayLike]]]:
    """Lump the links connected by non-actuated joints, visiting parents first."""
    nodes = list(tree)
    root, math = nodes[0], nodes[0].link.math
    joints: list[tuple[Joint | None, int | None]] = [(None, None)]
    inertias = [root.link.spatial_inertia()]
    attachments = {root.name: (0, math.eye4)}
    for node in nodes[1:]:
        joint, inertia = node.parent_arc, node.link.spatial_inertia()
        body, H = attachments[joint.parent]
        if joint.idx is None:
            H = H @ joint.origin_transform()
            X = math.adjoint_inverse(H)
            inertias[body] = inertias[body] + math.mT(X) @ inertia @ X
            attachments[node.name] = body, H
        else:
            attachments[node.name] = len(joints), math.eye4
            joints.append((joint.moved(H), body))
            inertias.append(inertia)
    bodies = [
        Body(joint, parent, inertia)
        for (joint, parent), inertia in zip(joints, inertias)
    ]
    return bodies, attachments
