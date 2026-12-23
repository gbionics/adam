from __future__ import annotations

import pathlib

import urdf_parser_py.urdf as urdf

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Pose
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    MeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
    VisualGeometry,
    VisualMaterial,
)


def _resolve_mesh_filename(
    filename: str, resource_roots: tuple[pathlib.Path, ...]
) -> str:
    """Absolute path of a mesh, or ``filename`` itself when it cannot be located."""
    path = filename.removeprefix("file://")
    if path.startswith("package://"):
        package, _, relative = path.removeprefix("package://").partition("/")
        candidates = [
            root / relative if root.name == package else root / package / relative
            for root in resource_roots
        ]
    else:
        # Joining an absolute path discards the root.
        candidates = [root / path for root in (*resource_roots, pathlib.Path.cwd())]
    return next((str(c.resolve()) for c in candidates if c.exists()), filename)


def _normalize_geometry(
    geometry: urdf.GeometricType, resource_roots: tuple[pathlib.Path, ...]
) -> VisualGeometry:
    match geometry:
        case urdf.Box():
            return BoxVisualGeometry(tuple(geometry.size))
        case urdf.Cylinder():
            return CylinderVisualGeometry(geometry.radius, geometry.length)
        case urdf.Sphere():
            return SphereVisualGeometry(geometry.radius)
        case urdf.Mesh():
            return MeshVisualGeometry(
                _resolve_mesh_filename(geometry.filename, resource_roots),
                tuple(geometry.scale or (1.0, 1.0, 1.0)),
            )
    raise NotImplementedError(
        f"The visual type {type(geometry).__name__} is not supported"
    )


def normalize_urdf_visual(
    visual: urdf.Visual,
    math: SpatialMath,
    resource_roots: tuple[pathlib.Path, ...] = (),
) -> Visual:
    """Convert a URDF visual to the format-independent representation."""
    origin, material = visual.origin, visual.material
    return Visual(
        origin=(
            Pose.zero(math)
            if origin is None
            else Pose.build(origin.xyz, origin.rpy, math)
        ),
        geometry=_normalize_geometry(visual.geometry, resource_roots),
        material=(
            VisualMaterial(tuple(material.color.rgba))
            if material is not None and material.color is not None
            else None
        ),
    )
