from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from pxr import Usd, UsdGeom, UsdShade
from scipy.linalg import polar
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Pose
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    EmbeddedMeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
    VisualGeometry,
    VisualMaterial,
    capsule_mesh_geometry,
)

# Index of each axis, and rotation bringing z onto it.
_AXES = {
    "X": (0, Rotation.from_euler("y", 90, degrees=True)),
    "Y": (1, Rotation.from_euler("x", -90, degrees=True)),
    "Z": (2, Rotation.identity()),
}
_VISUAL_SCHEMAS = (
    UsdGeom.Cube,
    UsdGeom.Sphere,
    UsdGeom.Cylinder,
    UsdGeom.Capsule,
    UsdGeom.Mesh,
)


def _linear_to_srgb(color: np.ndarray) -> np.ndarray:
    color = np.clip(color, 0.0, 1.0)
    return np.where(
        color <= 0.0031308, 12.92 * color, 1.055 * color ** (1 / 2.4) - 0.055
    )


def _shader_value(shader: UsdShade.Shader, name: str) -> Any:
    """Value of a shader input, None if it is not authored or comes from a texture."""
    shader_input = shader.GetInput(name)
    if not shader_input:
        return None
    # The value can be authored on the material and connected to the shader.
    attributes = shader_input.GetValueProducingAttributes()
    if not attributes or not UsdShade.Input.IsInput(attributes[0]):
        return None
    return attributes[0].Get()


def _preview_surface(prim: Usd.Prim) -> VisualMaterial | None:
    """Color of the ``UsdPreviewSurface`` bound to a prim."""
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if not material:
        return None
    shader = material.ComputeSurfaceSource()[0]
    if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
        return None
    color = _shader_value(shader, "diffuseColor")
    if color is None:
        return None
    opacity = _shader_value(shader, "opacity")
    # The colors of the shaders are linear, the ones of the visuals are sRGB.
    rgb = _linear_to_srgb(np.array(color, dtype=float)).tolist()
    return VisualMaterial((*rgb, 1.0 if opacity is None else opacity))


def _material(prim: Usd.Prim) -> VisualMaterial | None:
    """Color of the bound material, or the display color without one."""
    material = _preview_surface(prim)
    if material is not None:
        return material
    gprim = UsdGeom.Gprim(prim)
    colors = gprim.GetDisplayColorAttr().Get()
    if not colors:
        return None
    opacities = gprim.GetDisplayOpacityAttr().Get() or [1.0]
    return VisualMaterial((*colors[0], opacities[0]))


def _geometry(
    prim: Usd.Prim, scale: np.ndarray
) -> tuple[VisualGeometry, Rotation] | None:
    """Scaled geometry, and rotation from the geometry to the prim frame."""
    size_scale = np.abs(scale)
    if prim.IsA(UsdGeom.Cube):
        size = UsdGeom.Cube(prim).GetSizeAttr().Get()
        return BoxVisualGeometry(tuple(size * size_scale)), Rotation.identity()
    if prim.IsA(UsdGeom.Sphere):
        radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get()
        return SphereVisualGeometry(radius * size_scale.max()), Rotation.identity()
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        points = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        indices = mesh.GetFaceVertexIndicesAttr().Get()
        if not points or not counts or not indices:  # Empty, or not authored.
            return None
        points, counts, indices = map(np.array, (points, counts, indices))
        polygons = np.split(indices, np.cumsum(counts)[:-1])
        faces = trimesh.util.triangle_fans_to_faces(polygons)
        return (
            EmbeddedMeshVisualGeometry(
                (points * scale).astype(np.float32), faces.astype(np.uint32)
            ),
            Rotation.identity(),
        )

    is_cylinder = prim.IsA(UsdGeom.Cylinder)
    schema = UsdGeom.Cylinder(prim) if is_cylinder else UsdGeom.Capsule(prim)
    axis, rotation = _AXES[schema.GetAxisAttr().Get()]
    radius = schema.GetRadiusAttr().Get() * np.delete(size_scale, axis).max()
    length = schema.GetHeightAttr().Get() * size_scale[axis]
    build = CylinderVisualGeometry if is_cylinder else capsule_mesh_geometry
    return build(radius=radius, length=length), rotation


class USDVisualBuilder:
    """Collects the visuals of the rigid bodies of a robot."""

    def __init__(self, rigid_body_paths: list[Any], math: SpatialMath) -> None:
        self._rigid_body_paths = rigid_body_paths
        self._math = math
        self._xform_cache = UsdGeom.XformCache()

    def _is_visual(self, prim: Usd.Prim, link_path: Any) -> bool:
        """Whether a descendant of a link is a visible geometry of that link."""
        path = prim.GetPath()
        in_nested_link = any(
            nested != link_path
            and nested.HasPrefix(link_path)
            and path.HasPrefix(nested)
            for nested in self._rigid_body_paths
        )
        if in_nested_link or not any(prim.IsA(schema) for schema in _VISUAL_SCHEMAS):
            return False
        imageable = UsdGeom.Imageable(prim)
        return (
            imageable.ComputeVisibility() != UsdGeom.Tokens.invisible
            and imageable.ComputePurpose() not in ("guide", "proxy")
        )

    def _visual(self, link_prim: Usd.Prim, prim: Usd.Prim) -> Visual | None:
        # USD matrices act on row vectors.
        transform, _ = self._xform_cache.ComputeRelativeTransform(prim, link_prim)
        transform = np.array(transform).T
        rotation, stretch = polar(transform[:3, :3])
        handedness = np.sign(np.linalg.det(rotation))  # Negative for mirrored prims.
        rotation *= handedness
        geometry = _geometry(prim, handedness * np.diag(stretch))
        if geometry is None:
            return None
        geometry, geometry_rotation = geometry
        rotation = Rotation.from_matrix(rotation) * geometry_rotation
        return Visual(
            name=prim.GetName(),
            origin=Pose.from_rotation(transform[:3, 3], rotation, self._math),
            geometry=geometry,
            material=_material(prim),
        )

    def link_visuals(self, link_prim: Usd.Prim) -> list[Visual]:
        """Visuals of a link, expressed in the link frame."""
        prims = Usd.PrimRange(link_prim, Usd.TraverseInstanceProxies())
        visuals = (
            self._visual(link_prim, prim)
            for prim in prims
            if self._is_visual(prim, link_prim.GetPath())
        )
        return [visual for visual in visuals if visual is not None]
