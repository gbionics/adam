from __future__ import annotations

import copy
import pathlib

import numpy.typing as npt
import urdf_parser_py.urdf as urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Joint, Link, StdJoint, URDFModelFactory
from adam.parametric.model.parametric_factories.parametric_link import ParametricLink


class URDFParametricModelFactory(URDFModelFactory):
    """URDF factory parametrized w.r.t. the lengths and densities of some links."""

    def __init__(
        self,
        path: str | pathlib.Path,
        math: SpatialMath,
        links_name_list: list[str],
        length_multiplier: npt.ArrayLike,
        densities: npt.ArrayLike,
    ) -> None:
        super().__init__(path, math)
        self.links_name_list = links_name_list
        self._set_parameters(length_multiplier, densities)

    def _set_parameters(
        self, length_multiplier: npt.ArrayLike, densities: npt.ArrayLike
    ) -> None:
        math = self.math
        length_multiplier = math.as_vector(length_multiplier)
        densities = math.as_vector(densities)
        links = {link.name: link for link in self._links}
        self._parametric_links = {
            name: ParametricLink(
                links[name],
                math,
                math.item(length_multiplier, i),
                math.item(densities, i),
            )
            for i, name in enumerate(self.links_name_list)
        }

    def with_parameters(
        self, length_multiplier: npt.ArrayLike, densities: npt.ArrayLike
    ) -> URDFParametricModelFactory:
        """Factory of the same robot with other parameters, without parsing it again."""
        factory = copy.copy(self)
        factory._set_parameters(length_multiplier, densities)
        return factory

    def original_densities(self) -> list[float]:
        """Densities of the parametric links in the URDF."""
        return [link.original_density for link in self._parametric_links.values()]

    def build_link(self, link: urdf.Link) -> Link:
        return self._parametric_links.get(link.name) or super().build_link(link)

    def build_joint(self, joint: urdf.Joint) -> Joint:
        parent = self._parametric_links.get(joint.parent)
        origin = parent.child_joint_origin(joint) if parent else None
        return StdJoint(joint, self.math, origin)
