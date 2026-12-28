from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import Pose
from adam.model.std_factories.std_model import urdf_pose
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


def _mesh_geometry(
    mj_model: mujoco.MjModel, mesh_id: int
) -> EmbeddedMeshVisualGeometry:
    mesh = mj_model.mesh(mesh_id)
    first_vertex, first_face = mesh.vertadr[0], mesh.faceadr[0]
    return EmbeddedMeshVisualGeometry(
        vertices=mj_model.mesh_vert[
            first_vertex : first_vertex + mesh.vertnum[0]
        ].astype(np.float32),
        faces=mj_model.mesh_face[first_face : first_face + mesh.facenum[0]].astype(
            np.uint32
        ),
    )


def _geometry(mj_model: mujoco.MjModel, geom: Any) -> VisualGeometry | None:
    x, y, z = geom.size
    match mujoco.mjtGeom(geom.type[0]):
        case mujoco.mjtGeom.mjGEOM_BOX:
            return BoxVisualGeometry((2 * x, 2 * y, 2 * z))
        case mujoco.mjtGeom.mjGEOM_SPHERE:
            return SphereVisualGeometry(x)
        case mujoco.mjtGeom.mjGEOM_CYLINDER:
            return CylinderVisualGeometry(radius=x, length=2 * y)
        case mujoco.mjtGeom.mjGEOM_CAPSULE:
            return capsule_mesh_geometry(radius=x, length=2 * y)
        case mujoco.mjtGeom.mjGEOM_MESH:
            return _mesh_geometry(mj_model, geom.dataid[0])
    return None


def _rgba(mj_model: mujoco.MjModel, geom: Any) -> tuple[float, ...]:
    """Color of a geom. As in the MuJoCo viewer, a non-default one hides the material."""
    material = geom.matid[0]
    is_default = np.allclose(geom.rgba, (0.5, 0.5, 0.5, 1.0))
    rgba = mj_model.mat_rgba[material] if material >= 0 and is_default else geom.rgba
    return tuple(rgba.tolist())


def _shape_and_pose(geom: Any) -> tuple[float, ...]:
    return (*geom.type, *geom.dataid, *geom.size, *geom.pos, *geom.quat)


def body_visuals(
    mj_model: mujoco.MjModel, body: Any, math: SpatialMath
) -> list[Visual]:
    """Visuals of a body, skipping the collision geoms that duplicate a visual one."""
    first = body.geomadr[0]
    geoms = [mj_model.geom(first + i) for i in range(body.geomnum[0])]
    collides = {geom.id: geom.contype[0] or geom.conaffinity[0] for geom in geoms}
    visual_shapes = {_shape_and_pose(geom) for geom in geoms if not collides[geom.id]}

    visuals = []
    for geom in geoms:
        geometry = _geometry(mj_model, geom)
        is_duplicate = collides[geom.id] and _shape_and_pose(geom) in visual_shapes
        if geometry is None or is_duplicate:
            continue
        pose = urdf_pose(geom.pos, Rotation.from_quat(geom.quat, scalar_first=True))
        visuals.append(
            Visual(
                name=geom.name or f"geom_{geom.id}",
                origin=Pose.build(pose.xyz, pose.rpy, math),
                geometry=geometry,
                material=VisualMaterial(_rgba(mj_model, geom)),
            )
        )
    return visuals
