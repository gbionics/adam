from __future__ import annotations

import pathlib
from collections.abc import Iterable

import numpy as np
import trimesh
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from adam.core.array_ops import to_numpy, to_scalar
from adam.model.abc_factories import Joint, Link, Pose
from adam.model.model import Model
from adam.model.std_factories.std_model import URDFModelFactory
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    EmbeddedMeshVisualGeometry,
    MeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
)
from adam.numpy.spatial_math import SpatialMath


def _quat(rotation: Rotation) -> Gf.Quatf:
    return Gf.Quatf(*rotation.as_quat(scalar_first=True).tolist())


def _position_and_rotation(pose: Pose) -> tuple[list[float], Rotation]:
    rotation = Rotation.from_euler("xyz", to_numpy(pose.rpy))
    return to_numpy(pose.xyz).tolist(), rotation


def _prim_paths(names: Iterable[str], parent_path: str) -> dict[str, str]:
    """Unique prim path of each element. Not every URDF name is a valid USD one."""
    paths: dict[str, str] = {}
    # The valid names come first, so that they are never altered.
    for name in sorted(names, key=lambda name: Tf.MakeValidIdentifier(name) != name):
        path = f"{parent_path}/{Tf.MakeValidIdentifier(name)}"
        while path in paths.values():
            path += "_"
        paths[name] = path
    return paths


def _store_name(prim: Usd.Prim, name: str) -> None:
    """Store the names altered by :func:`_prim_paths`, for the ADAM loader."""
    if prim.GetName() != name:
        prim.CreateAttribute("adam:name", Sdf.ValueTypeNames.String).Set(name)


def _define_mesh(
    stage: Usd.Stage, path: str, vertices: np.ndarray, faces: np.ndarray
) -> UsdGeom.Mesh:
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(np.asarray(vertices, dtype=np.float32))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(np.asarray(faces, dtype=np.int32).ravel())
    return mesh


def _define_visual(stage: Usd.Stage, path: str, visual: Visual) -> None:
    geometry = visual.geometry
    scale = (1.0, 1.0, 1.0)
    match geometry:
        case BoxVisualGeometry():
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(1.0)
            scale = geometry.size
        case CylinderVisualGeometry():
            geom = UsdGeom.Cylinder.Define(stage, path)
            geom.CreateRadiusAttr(geometry.radius)
            geom.CreateHeightAttr(geometry.length)
            geom.CreateAxisAttr(UsdGeom.Tokens.z)
        case SphereVisualGeometry():
            geom = UsdGeom.Sphere.Define(stage, path)
            geom.CreateRadiusAttr(geometry.radius)
        case MeshVisualGeometry():
            mesh = trimesh.load(geometry.filename, force="mesh")
            geom = _define_mesh(stage, path, mesh.vertices, mesh.faces)
            scale = geometry.scale
        case EmbeddedMeshVisualGeometry():
            geom = _define_mesh(stage, path, geometry.vertices, geometry.faces)

    position, rotation = _position_and_rotation(visual.origin)
    geom.AddTranslateOp().Set(Gf.Vec3d(position))
    geom.AddOrientOp().Set(_quat(rotation))
    geom.AddScaleOp().Set(Gf.Vec3d(*scale))
    if visual.material is not None and visual.material.rgba is not None:
        *rgb, alpha = visual.material.rgba
        geom.CreateDisplayColorPrimvar(UsdGeom.Tokens.constant).Set([Gf.Vec3f(rgb)])
        geom.CreateDisplayOpacityPrimvar(UsdGeom.Tokens.constant).Set([alpha])


def _define_link(stage: Usd.Stage, path: str, link: Link) -> None:
    prim = UsdGeom.Xform.Define(stage, path).GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    _store_name(prim, link.name)

    # USD stores the principal moments of inertia, and the rotation from the principal
    # axes to the link frame.
    com, rotation = _position_and_rotation(link.inertial.origin)
    R = rotation.as_matrix()
    moments, axes = np.linalg.eigh(R @ to_numpy(link.inertial.inertia) @ R.T)
    axes[:, 0] *= np.linalg.det(axes)  # Make the principal axes right-handed.
    mass_api = UsdPhysics.MassAPI.Apply(prim)
    mass_api.CreateMassAttr(to_scalar(link.inertial.mass))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(com))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(moments.tolist()))
    mass_api.CreatePrincipalAxesAttr(_quat(Rotation.from_matrix(axes)))

    if link.visuals:
        UsdGeom.Scope.Define(stage, f"{path}/visuals")
    for i, visual in enumerate(link.visuals):
        name = f"{Tf.MakeValidIdentifier(visual.name or 'visual')}_{i}"
        _define_visual(stage, f"{path}/visuals/{name}", visual)


def _define_joint(
    stage: Usd.Stage, path: str, joint: Joint, parent_path: str, child_path: str
) -> None:
    match joint.type:
        case "revolute" | "continuous":
            usd_joint = UsdPhysics.RevoluteJoint.Define(stage, path)
        case "prismatic":
            usd_joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        case "fixed":
            usd_joint = UsdPhysics.FixedJoint.Define(stage, path)
        case _:
            raise ValueError(f"Unsupported joint type for USD conversion: {joint.type}")

    _store_name(usd_joint.GetPrim(), joint.name)
    if joint.type != "fixed":
        # USD only supports the coordinate axes: the ADAM loader reads the exact axis from
        # a custom attribute, the other tools get the closest one.
        axis = to_numpy(joint.axis)
        usd_joint.CreateAxisAttr("XYZ"[np.argmax(np.abs(axis))])
        usd_joint.GetPrim().CreateAttribute(
            "adam:axis", Sdf.ValueTypeNames.Double3
        ).Set(Gf.Vec3d(axis.tolist()))
        limits = np.array([joint.limit.lower, joint.limit.upper], dtype=float)
        if joint.type != "continuous" and np.isfinite(limits).all():
            lower, upper = limits if joint.type == "prismatic" else np.degrees(limits)
            usd_joint.CreateLowerLimitAttr(lower)
            usd_joint.CreateUpperLimitAttr(upper)

    usd_joint.CreateBody0Rel().SetTargets([parent_path])
    usd_joint.CreateBody1Rel().SetTargets([child_path])
    # As in ADAM, the joint frame coincides with the child frame.
    position, rotation = _position_and_rotation(joint.origin)
    usd_joint.CreateLocalPos0Attr(Gf.Vec3f(position))
    usd_joint.CreateLocalRot0Attr(_quat(rotation))
    usd_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0))
    usd_joint.CreateLocalRot1Attr(_quat(Rotation.identity()))


def model_to_usd_stage(
    model: Model,
    *,
    stage: Usd.Stage | None = None,
    robot_prim_path: str = "/Robot",
) -> Usd.Stage:
    """Convert an ADAM model to an OpenUSD stage containing one articulation robot."""
    stage = stage or Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)

    robot_prim = UsdGeom.Xform.Define(stage, robot_prim_path).GetPrim()
    UsdPhysics.ArticulationRootAPI.Apply(robot_prim)
    robot_prim.SetAssetInfoByKey("name", model.name)
    stage.SetDefaultPrim(robot_prim)

    links = model.links | model.frames
    link_paths = _prim_paths(links, robot_prim_path)
    for name, link in links.items():
        _define_link(stage, link_paths[name], link)
    joints_path = f"{robot_prim_path}/__joints__"
    UsdGeom.Scope.Define(stage, joints_path)
    joint_paths = _prim_paths(model.joints, joints_path)
    for name, joint in model.joints.items():
        _define_joint(
            stage,
            joint_paths[name],
            joint,
            link_paths[joint.parent],
            link_paths[joint.child],
        )
    return stage


def model_to_usd(
    model: Model,
    usd_output_path: str | pathlib.Path,
    *,
    robot_prim_path: str = "/Robot",
) -> pathlib.Path:
    """Convert an ADAM model to a USD file, overwriting it if it exists."""
    usd_output_path = pathlib.Path(usd_output_path)
    stage = model_to_usd_stage(model, robot_prim_path=robot_prim_path)
    stage.GetRootLayer().Export(str(usd_output_path))
    return usd_output_path


def urdf_to_usd(
    urdf_path: str | pathlib.Path,
    usd_output_path: str | pathlib.Path,
    *,
    joints_name_list: list[str] | None = None,
    robot_prim_path: str = "/Robot",
) -> pathlib.Path:
    """Convert a URDF to a USD file containing one articulation robot."""
    model = Model.build(URDFModelFactory(urdf_path, SpatialMath()), joints_name_list)
    return model_to_usd(model, usd_output_path, robot_prim_path=robot_prim_path)
