import copy
import math
from enum import Enum

import urdf_parser_py.urdf

from adam.core.spatial_math import SpatialMath
from adam.model import Link
from adam.model.abc_factories import Inertia, Inertial, Pose
from adam.model.std_factories.urdf_visual import normalize_urdf_visual


class Geometry(Enum):
    """The different types of geometries that constitute the URDF"""

    BOX = 1
    CYLINDER = 2
    SPHERE = 3


class ParametricLink(Link):
    """Parametric Link class"""

    def __init__(
        self,
        link: urdf_parser_py.urdf.Link,
        math: SpatialMath,
        length_multiplier,
        densities,
        build_visuals: bool = True,
    ):
        self.math = math
        self.name = link.name
        self.length_multiplier = length_multiplier
        self.densities = densities
        self.original_visual = (
            copy.deepcopy(link.visual) if build_visuals else link.visual
        )
        self.visuals = []
        self.geometry_type, self.visual_data = self.get_geometry(self.original_visual)
        original_volume, self._original_dims = self.compute_volume(
            length_multiplier=1.0
        )
        self.original_density = link.inertial.mass / original_volume
        self.link_offset = self.compute_offset()
        self.volume, self.visual_data_new = self.compute_volume(
            length_multiplier=self.length_multiplier
        )
        # Keep the native mass (e.g. a CasADi SX) for the parametric inertia below.
        self.mass = self.compute_mass()
        inertia_parametric = self.compute_inertia_parametric()
        origin = self.modify_origin()
        self.inertial = Inertial(
            mass=self.math.scalar(self.mass), inertia=inertia_parametric, origin=origin
        )
        self.collisions = copy.deepcopy(link.collisions) if build_visuals else []
        if build_visuals:
            self.update_visuals()

    def _principal_length(self, dims):
        """Return the link dimension along which the kinematic chain grows."""
        if self.geometry_type == Geometry.CYLINDER:
            rpy = self.original_visual.origin.rpy
            if rpy[0] < 0.0 or rpy[1] > 0.0:
                return 2 * dims[1]
            return dims[0]
        if self.geometry_type == Geometry.SPHERE:
            return dims
        if self.geometry_type == Geometry.BOX:
            return dims[2]
        raise ValueError("THE GEOMETRY IS NOT SPECIFIED")

    def get_principal_length(self):
        """Return the original principal link length."""
        return self._principal_length(self._original_dims)

    def get_principal_length_parametric(self):
        """Return the parametrized principal link length."""
        return self._principal_length(self.visual_data_new)

    def compute_offset(self):
        """Return the link offset along the principal axis."""
        v_l = self.get_principal_length()
        v_o = self.original_visual.origin.xyz[2]
        return v_l / 2 + v_o if v_o < 0 else v_o - v_l / 2

    def compute_joint_offset(self, joint_i, parent_offset):
        """Return the child joint offset along the principal axis."""
        v_l = self.get_principal_length()
        j_0 = joint_i.origin.xyz[2]
        if j_0 < 0:
            return -(v_l + j_0 - parent_offset)
        return v_l + parent_offset - j_0

    @staticmethod
    def get_geometry(visual_obj):
        """
        Returns:
            (Geometry, urdf geometry): the geometry of the link and the related urdf object
        """
        if isinstance(visual_obj.geometry, urdf_parser_py.urdf.Box):
            return Geometry.BOX, visual_obj.geometry
        if isinstance(visual_obj.geometry, urdf_parser_py.urdf.Cylinder):
            return Geometry.CYLINDER, visual_obj.geometry
        if isinstance(visual_obj.geometry, urdf_parser_py.urdf.Sphere):
            return Geometry.SPHERE, visual_obj.geometry

        raise NotImplementedError(
            f"The visual type {visual_obj.geometry.__class__} is not supported"
        )

    def compute_volume(self, length_multiplier):
        """Compute scaled volume and dimensions for the link's geometry."""
        if self.geometry_type == Geometry.BOX:
            dims = [
                self.visual_data.size[0],
                self.visual_data.size[1],
                self.visual_data.size[2] * length_multiplier,
            ]
            return dims[0] * dims[1] * dims[2], dims
        if self.geometry_type == Geometry.CYLINDER:
            dims = [
                self.visual_data.length * length_multiplier,
                self.visual_data.radius,
            ]
            return math.pi * dims[1] ** 2 * dims[0], dims
        if self.geometry_type == Geometry.SPHERE:
            radius = self.visual_data.radius * length_multiplier
            return 4 * math.pi * radius**3 / 3, radius
        return 0.0, [0.0, 0.0, 0.0]

    def compute_mass(self):
        """
        Function that computes the mass starting from the densities, and the link volume
        Returns:
            (npt.ArrayLike): the link mass
        """
        return self.volume * self.densities

    def modify_origin(self):
        """
        Returns:
            (npt.ArrayLike): the link origin parametrized
        """
        origin = self.original_visual.origin
        if self.geometry_type == Geometry.SPHERE:
            return Pose.build(origin.xyz, origin.rpy, self.math)

        xyz = list(origin.xyz)
        v_o = xyz[2]
        length = self.get_principal_length_parametric()
        if v_o < 0:
            xyz[2] = self.link_offset - length / 2
        else:
            xyz[2] = length / 2 + self.link_offset
        return Pose.build(xyz, origin.rpy, self.math)

    def compute_inertia_parametric(self):
        """
        Returns:
            Inertia Parametric: inertia (ixx, iyy and izz) with the formula that corresponds to the geometry
        Formulas retrieved from https://en.wikipedia.org/wiki/List_of_moments_of_inertia
        """
        mass = self.mass
        if self.geometry_type == Geometry.BOX:
            coeff_x = (self.visual_data_new[1] ** 2 + self.visual_data_new[2] ** 2) / 12
            coeff_y = (self.visual_data_new[0] ** 2 + self.visual_data_new[2] ** 2) / 12
            coeff_z = (self.visual_data_new[0] ** 2 + self.visual_data_new[1] ** 2) / 12
            ixx = mass * coeff_x
            iyy = mass * coeff_y
            izz = mass * coeff_z
        elif self.geometry_type == Geometry.CYLINDER:
            coeff_xy = (
                3 * (self.visual_data_new[1] ** 2) + self.visual_data_new[0] ** 2
            ) / 12
            coeff_zz = self.visual_data_new[1] ** 2 / 2
            ixx = mass * coeff_xy
            iyy = mass * coeff_xy
            izz = mass * coeff_zz
            rpy = self.original_visual.origin.rpy
            # Handle orientation swaps without item assignment
            if rpy[0] > 0 and rpy[1] == 0.0 and rpy[2] == 0.0:
                iyy, izz = izz, ixx
            elif rpy[1] > 0.0:
                ixx, izz = izz, iyy
        elif self.geometry_type == Geometry.SPHERE:
            coeff_s = 2 * self.visual_data_new**2 / 5
            ixx = mass * coeff_s
            iyy, izz = ixx, ixx
        else:
            ixx, iyy, izz = 0.0, 0.0, 0.0

        return Inertia.build(
            ixx=ixx, ixy=0.0, ixz=0.0, iyy=iyy, iyz=0.0, izz=izz, math=self.math
        )

    def update_visuals(self):
        visual = copy.deepcopy(self.original_visual)
        origin_z = float(self.inertial.origin.xyz[2])
        if self.geometry_type == Geometry.BOX:
            visual.geometry.size = self.visual_data_new
            visual.origin.xyz[2] = origin_z
        elif self.geometry_type == Geometry.CYLINDER:
            visual.geometry.length = self.visual_data_new[0]
            visual.origin.xyz[2] = origin_z
        elif self.geometry_type == Geometry.SPHERE:
            visual.geometry.radius = self.visual_data_new
        self.visuals = [normalize_urdf_visual(visual, math=self.math)]
