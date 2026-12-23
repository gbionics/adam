from __future__ import annotations

import dataclasses

import numpy as np
import trimesh

from adam.model.abc_factories import Pose


@dataclasses.dataclass(frozen=True, slots=True)
class VisualMaterial:
    rgba: tuple[float, float, float, float] | None = None


@dataclasses.dataclass(frozen=True, slots=True)
class BoxVisualGeometry:
    size: tuple[float, float, float]


@dataclasses.dataclass(frozen=True, slots=True)
class CylinderVisualGeometry:
    radius: float
    length: float


@dataclasses.dataclass(frozen=True, slots=True)
class SphereVisualGeometry:
    radius: float


@dataclasses.dataclass(frozen=True, slots=True)
class MeshVisualGeometry:
    filename: str
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclasses.dataclass(frozen=True, slots=True)
class EmbeddedMeshVisualGeometry:
    vertices: np.ndarray
    faces: np.ndarray


VisualGeometry = (
    BoxVisualGeometry
    | CylinderVisualGeometry
    | SphereVisualGeometry
    | MeshVisualGeometry
    | EmbeddedMeshVisualGeometry
)


@dataclasses.dataclass(frozen=True, slots=True)
class Visual:
    """Visual attached to a link, independent of the source format."""

    origin: Pose
    geometry: VisualGeometry
    material: VisualMaterial | None = None
    name: str | None = None


def capsule_mesh_geometry(radius: float, length: float) -> EmbeddedMeshVisualGeometry:
    """Mesh of a capsule along z, centered at the origin. ``length`` excludes the caps."""
    mesh = trimesh.creation.capsule(height=length, radius=radius)
    return EmbeddedMeshVisualGeometry(
        vertices=mesh.vertices.astype(np.float32), faces=mesh.faces.astype(np.uint32)
    )
