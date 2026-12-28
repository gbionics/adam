from __future__ import annotations

import pathlib
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import urdf_parser_py.urdf as urdf
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Joint, Link, ModelFactory
from adam.model.std_factories.std_joint import StdJoint
from adam.model.std_factories.std_link import StdLink
from adam.model.std_factories.urdf_visual import normalize_urdf_visual
from adam.model.visuals import Visual


class StdModelFactory(ModelFactory):
    """Factory for descriptions expressed as ``urdf_parser_py`` elements.

    All the supported formats are translated to URDF links and joints. A link without
    inertial, children and moving joint is a frame, not a part of the kinematic tree.
    """

    def __init__(
        self,
        name: str,
        links: list[urdf.Link],
        joints: list[urdf.Joint],
        math: SpatialMath,
    ) -> None:
        self.name = name
        self.math = math
        self._links = links
        self._joints = joints
        self._dynamic_links = {
            *(link.name for link in links if link.inertial is not None),
            *(joint.parent for joint in joints),
            *(joint.child for joint in joints if joint.joint_type != "fixed"),
        }

    def build_link(self, link: urdf.Link) -> Link:
        return StdLink(link, self.math, self.build_visuals(link))

    def build_visuals(self, link: urdf.Link) -> list[Visual]:
        return link.visuals

    def build_joint(self, joint: urdf.Joint) -> Joint:
        return StdJoint(joint, self.math)

    def get_links(self) -> list[Link]:
        return [
            self.build_link(l) for l in self._links if l.name in self._dynamic_links
        ]

    def get_frames(self) -> list[Link]:
        return [
            self.build_link(l) for l in self._links if l.name not in self._dynamic_links
        ]

    def get_joints(self) -> list[Joint]:
        return [self.build_joint(joint) for joint in self._joints]


class URDFModelFactory(StdModelFactory):
    """Factory for URDF files and strings."""

    def __init__(self, path: str | pathlib.Path, math: SpatialMath) -> None:
        if isinstance(path, str) and "<robot" in path:
            xml, self.resource_roots = path, ()
        else:
            path = pathlib.Path(path).resolve()
            xml, self.resource_roots = path.read_text(), tuple(path.parents)

        # urdf_parser_py warns on the valid but unsupported sensor elements.
        # See https://github.com/ami-iit/ADAM/issues/59
        root = ET.fromstring(xml)
        for sensor in root.findall("sensor"):
            root.remove(sensor)
        robot = urdf.URDF.from_xml_string(ET.tostring(root))
        _resolve_materials(robot)
        mimics = [joint.name for joint in robot.joints if joint.mimic is not None]
        if mimics:
            warnings.warn(
                f"The mimic elements are ignored: {mimics} are independent joints.",
                stacklevel=2,
            )
        super().__init__(robot.name, robot.links, robot.joints, math)

    def build_visuals(self, link: urdf.Link) -> list[Visual]:
        return [
            normalize_urdf_visual(visual, self.math, self.resource_roots)
            for visual in link.visuals
        ]


def _resolve_materials(robot: urdf.URDF) -> None:
    """Replace the materials referenced only by name with their definition."""
    visuals = [visual for link in robot.links for visual in link.visuals]
    materials = [*(visual.material for visual in visuals), *robot.materials]
    defined = {m.name: m for m in materials if m is not None and m.color is not None}
    for visual in visuals:
        if visual.material is not None and visual.material.color is None:
            visual.material = defined.get(visual.material.name, visual.material)


def urdf_pose(xyz: np.ndarray, rotation: Rotation) -> urdf.Pose:
    """URDF pose from a position and a rotation."""
    with warnings.catch_warnings():
        # In gimbal lock scipy picks one of the equivalent solutions: any is fine.
        warnings.filterwarnings("ignore", message="Gimbal lock detected")
        return urdf.Pose(xyz=xyz, rpy=rotation.as_euler("xyz"))
