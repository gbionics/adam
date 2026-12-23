from __future__ import annotations

import copy
import dataclasses
import logging
import pathlib
from typing import Any

from adam.model.abc_factories import Joint, Link, ModelFactory
from adam.model.tree import Tree, TreeData

logger = logging.getLogger(__name__)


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
    def data(self) -> TreeData:
        """Precomputed topology and inertia data owned by :attr:`tree`."""
        return self.tree.data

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

        # Factories (e.g. MuJoCo/USD) may cache joints: copy and reset idx so models do not share state.
        joints_list = [copy.copy(joint) for joint in factory.get_joints()]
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
            logger.debug(
                "joints_name_list is None. Setting it to the list of all the joints that are not fixed: %s",
                joints_name_list,
            )

        joints_by_name = {joint.name: joint for joint in joints_list}
        for joint in joints_list:
            joint.idx = None
        for idx, joint_str in enumerate(joints_name_list):
            joint = joints_by_name.get(joint_str)
            if joint is None:
                raise ValueError(
                    f"{joint_str} is not in the robot model. Check the joints_name_list"
                )
            joint.idx = idx

        tree = Tree.build_tree(
            links=links_list, joints=joints_list, root_link=root_link
        )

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

    def _incoming_joint(self, name: str) -> Joint | None:
        node = self.tree.graph.get(name)
        if node is not None:
            return node.parent_arc
        if name in self.frames:
            return next((j for j in self.joints.values() if j.child == name), None)
        return None

    def get_joints_chain(self, root: str, target: str) -> list[Joint]:
        """Generate the ordered joint chain from ``root`` to ``target``.

        Respects reversed joints when the model tree has been re-rooted.

        Args:
            root (str): Starting link name.
            target (str): Target link or frame name.

        Returns:
            list[Joint]: Joints ordered from ``root`` to ``target``.

        Raises:
            ValueError: If ``target`` is not in the model or no path exists from ``root``.
        """
        if target not in self.links and target not in self.frames:
            raise ValueError(f"{target} is not in the robot model.")

        if target == root:
            return []

        chain_reversed: list[Joint] = []
        current = target
        while current != root:
            joint = self._incoming_joint(current)
            if joint is None:
                raise ValueError(f"Unable to find a chain from {root} to {target}.")
            chain_reversed.append(joint)
            current = joint.parent

        chain_reversed.reverse()
        return chain_reversed

    def get_frame_attachment(self, frame: str) -> tuple[str, tuple[Joint, ...]]:
        """Return ``(host_link, fixed_chain)`` attaching ``frame`` to a link in ``self.tree``.

        When ``frame`` is itself a link in ``self.tree``, ``fixed_chain`` is empty.

        Args:
            frame (str): Link or frame name.

        Returns:
            tuple[str, tuple[Joint, ...]]: Host tree link name and ordered joints from host to ``frame``.

        Raises:
            ValueError: If ``frame`` is not in the model or is disconnected from the tree.
        """
        if frame in self.tree.graph:
            return frame, ()
        if frame not in self.frames:
            raise ValueError(f"{frame} is not in the robot model.")

        chain_reversed: list[Joint] = []
        current = frame
        while current not in self.tree.graph:
            joint = self._incoming_joint(current)
            if joint is None:
                raise ValueError(
                    f"Unable to find a host link in the tree for frame {frame!r}."
                )
            chain_reversed.append(joint)
            current = joint.parent

        return current, tuple(reversed(chain_reversed))

    def get_total_mass(self) -> Any:
        """Return the precomputed total mass of the robot.

        Returns:
            Any: Total mass scalar in the model's backend representation.
        """
        return self.tree.data.total_mass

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
