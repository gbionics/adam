import pathlib
import xml.etree.ElementTree as ET

import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint
from adam.model.abc_factories import ModelFactory
from adam.model.std_factories.std_joint import StdJoint
from adam.model.std_factories.std_link import StdLink
from adam.model.std_factories.urdf_visual import normalize_urdf_visual


def urdf_remove_sensors_tags(xml_string):
    root = ET.fromstring(xml_string)
    for sensors_tag in root.findall("sensor"):
        root.remove(sensors_tag)
    return ET.tostring(root)


def get_xml_string(path: str | pathlib.Path):
    if isinstance(path, pathlib.Path):
        return path.read_text()
    if "<robot" not in path:
        return pathlib.Path(path).resolve().read_text()

    root = ET.fromstring(path)
    if any(elem.tag == "robot" for elem in root.iter()):
        return path
    raise ValueError(
        f"Invalid urdf string: {path}. It is neither a path nor a urdf string"
    )


class URDFModelFactory(ModelFactory):
    """Factory that generates robot elements from ``urdf_parser_py``."""

    def __init__(self, path: str, math: SpatialMath):
        self.math = math
        self.resource_roots = self._infer_resource_roots(path)
        xml_string = get_xml_string(path)

        # Strip <sensor> tags before passing XML to urdf_parser_py to avoid noisy warnings
        # (see https://github.com/ami-iit/ADAM/issues/59).
        xml_string_without_sensors_tags = urdf_remove_sensors_tags(xml_string)
        self.urdf_desc = urdf_parser_py.urdf.URDF.from_xml_string(
            xml_string_without_sensors_tags
        )
        self.name = self.urdf_desc.name
        self._non_fixed_children = {
            j.child for j in self.urdf_desc.joints if j.type != "fixed"
        }

    @staticmethod
    def _infer_resource_roots(path: str | pathlib.Path) -> tuple[pathlib.Path, ...]:
        if isinstance(path, pathlib.Path):
            return tuple(path.resolve().parents)
        if isinstance(path, str) and "<robot" not in path:
            return tuple(pathlib.Path(path).resolve().parents)
        return ()

    def _is_real_link(self, link: urdf_parser_py.urdf.Link) -> bool:
        return (
            link.inertial is not None
            or link.name in self.urdf_desc.child_map
            or link.name in self._non_fixed_children
        )

    def get_joints(self) -> list[Joint]:
        return [self.build_joint(j) for j in self.urdf_desc.joints]

    def get_links(self) -> list[StdLink]:
        return [
            self.build_link(l) for l in self.urdf_desc.links if self._is_real_link(l)
        ]

    def get_frames(self) -> list[StdLink]:
        return [
            self.build_link(l)
            for l in self.urdf_desc.links
            if not self._is_real_link(l)
        ]

    def build_joint(self, joint: urdf_parser_py.urdf.Joint) -> Joint:
        return StdJoint(joint, self.math)

    def build_link(self, link: urdf_parser_py.urdf.Link) -> StdLink:
        visuals = [
            normalize_urdf_visual(
                visual, math=self.math, resource_roots=self.resource_roots
            )
            for visual in link.visuals
        ]
        return StdLink(link, self.math, visuals=visuals)
