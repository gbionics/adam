import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Link, ModelFactory, StdJoint, StdLink
from adam.model.std_factories.std_model import get_xml_string, urdf_remove_sensors_tags
from adam.model.std_factories.std_model import URDFModelFactory
from adam.model.std_factories.urdf_visual import normalize_urdf_visual
from adam.parametric.model import ParametricJoint, ParametricLink


class URDFParametricModelFactory(ModelFactory):
    """This factory generates robot elements from urdf_parser_py parametrized w.r.t. link lengths and densities

    Args:
        ModelFactory: the Model factory
    """

    @staticmethod
    def _parse_urdf(path: str):
        """Parse a URDF file path or XML string once, stripping ignored sensor tags."""
        resource_roots = URDFModelFactory._infer_resource_roots(path)
        xml_string = urdf_remove_sensors_tags(get_xml_string(path))
        return urdf_parser_py.urdf.URDF.from_xml_string(xml_string), resource_roots

    # TODO: path can be either a path and an urdf-string, leaving path for back compatibility, to be changed to meaningfull name
    def __init__(
        self,
        path: str,
        math: SpatialMath,
        links_name_list: list,
        length_multiplier,
        densities,
        *,
        urdf_desc=None,
        resource_roots=None,
        build_visuals: bool = True,
    ):
        self.math = math
        self.links_name_list = links_name_list
        self._build_visuals = build_visuals
        if urdf_desc is None:
            urdf_desc, parsed_roots = self._parse_urdf(path)
            if resource_roots is None:
                resource_roots = parsed_roots
        self.urdf_desc = urdf_desc
        self.resource_roots = resource_roots if resource_roots is not None else ()
        self._links_by_name = {link.name: link for link in self.urdf_desc.links}
        self._param_index = {name: i for i, name in enumerate(links_name_list)}
        self._parametric_links: dict[str, ParametricLink] = {}
        self.name = self.urdf_desc.name
        self.length_multiplier = length_multiplier
        self.densities = densities

    def _get_parametric_link(self, link_name: str) -> ParametricLink:
        link = self._parametric_links.get(link_name)
        if link is None:
            index_link = self._param_index[link_name]
            link = ParametricLink(
                self._links_by_name[link_name],
                self.math,
                self.length_multiplier[index_link],
                self.densities[index_link],
                build_visuals=self._build_visuals,
            )
            self._parametric_links[link_name] = link
        return link

    def get_joints(self) -> list[Joint]:
        """
        Returns:
            list[Joint]: build the list of the joints
        """
        return [self.build_joint(j) for j in self.urdf_desc.joints]

    def get_links(self) -> list[Link]:
        """
        Returns:
            list[Link]: build the list of the links
        """
        return [
            self.build_link(l) for l in self.urdf_desc.links if l.inertial is not None
        ]

    def get_frames(self) -> list[StdLink]:
        """
        Returns:
            list[Link]: build the list of the links
        """
        return [self.build_link(l) for l in self.urdf_desc.links if l.inertial is None]

    def build_joint(self, joint: urdf_parser_py.urdf.Joint) -> Joint:
        """
        Args:
            joint (Joint): the urdf_parser_py joint

        Returns:
            StdJoint/ParametricJoint: our joint representation
        """
        if joint.parent in self._param_index:
            return ParametricJoint(
                joint, self.math, self._get_parametric_link(joint.parent)
            )

        return StdJoint(joint, self.math)

    def build_link(self, link: urdf_parser_py.urdf.Link) -> Link:
        """
        Args:
            link (Link): the urdf_parser_py link

        Returns:
            StdLink/ParametricLink: our link representation
        """
        if link.name in self._param_index:
            return self._get_parametric_link(link.name)
        visuals = (
            [
                normalize_urdf_visual(
                    visual, math=self.math, resource_roots=self.resource_roots
                )
                for visual in link.visuals
            ]
            if self._build_visuals
            else []
        )
        return StdLink(link, self.math, visuals=visuals)
