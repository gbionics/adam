from __future__ import annotations

import pathlib
from typing import Any

import numpy as np
import urdf_parser_py.urdf as urdf
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath
from adam.model.std_factories.std_model import StdModelFactory, urdf_pose

from .usd_visual import USDVisualBuilder

_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}


def _rotation(quat: Any) -> Rotation:
    return Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])


def _name(prim: Usd.Prim) -> str:
    """Name of a link or joint: the original one, if the ADAM exporter altered it."""
    original_name = prim.GetAttribute("adam:name")
    return original_name.Get() if original_name else prim.GetName()


def _target(relationship: Usd.Relationship) -> Any:
    """First target of a relationship, or ``None``."""
    return next(iter(relationship.GetTargets()), None)


class USDModelFactory(StdModelFactory):
    """Factory for one articulation of an OpenUSD stage.

    The non-rigid Xforms directly under a rigid body are exposed as frames.
    """

    def __init__(
        self,
        usd_source: str | pathlib.Path | Usd.Stage,
        math: SpatialMath,
        robot_prim_path: str | None = None,
    ) -> None:
        if isinstance(usd_source, Usd.Stage):
            self.stage = usd_source
        else:
            self.stage = Usd.Stage.Open(str(usd_source))
        self._joint_prims = [
            prim for prim in self.stage.TraverseAll() if prim.IsA(UsdPhysics.Joint)
        ]
        robot_prim = self._robot_prim(robot_prim_path)
        bodies = self._rigid_bodies(robot_prim)
        self._link_names = {prim.GetPath(): _name(prim) for prim in bodies}
        if len(set(self._link_names.values())) != len(bodies):
            raise ValueError(
                f"Duplicate rigid-body names under {robot_prim.GetPath()}: "
                f"{sorted(self._link_names.values())}"
            )

        visual_builder = USDVisualBuilder(list(self._link_names), math)
        links = []
        for prim in bodies:
            link = urdf.Link(name=_name(prim), inertial=self._inertial(prim))
            link.visuals = visual_builder.link_visuals(prim)
            links.append(link)
        joints = [
            self._joint(prim)
            for prim in self._joint_prims
            if self._link_names.keys() >= set(self._joint_bodies(prim))
        ]
        for prim in bodies:
            self._add_frames(prim, links, joints)
        super().__init__(robot_prim.GetName(), links, joints, math)

    def _robot_prim(self, robot_prim_path: str | None) -> Usd.Prim:
        """Articulation root at the given path, or the only one of the stage."""
        roots = {
            str(prim.GetPath()): prim
            for prim in self.stage.TraverseAll()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI)
        }
        if robot_prim_path is None and len(roots) == 1:
            return next(iter(roots.values()))
        if robot_prim_path not in roots:
            raise ValueError(
                "Select the robot with `robot_prim_path`, among the articulation roots "
                f"of the USD stage: {list(roots)}. Got: {robot_prim_path!r}"
            )
        return roots[robot_prim_path]

    @staticmethod
    def _joint_bodies(joint_prim: Usd.Prim) -> tuple[Any, Any]:
        """Paths of the parent and child bodies of a joint, ``None`` for the world."""
        joint = UsdPhysics.Joint(joint_prim)
        return _target(joint.GetBody0Rel()), _target(joint.GetBody1Rel())

    def _rigid_bodies(self, robot_prim: Usd.Prim) -> list[Usd.Prim]:
        root_path = robot_prim.GetPath()
        is_root_link = robot_prim.HasAPI(UsdPhysics.RigidBodyAPI)
        scope = root_path.GetParentPath() if is_root_link else root_path
        bodies = {
            prim.GetPath(): prim
            for prim in self.stage.TraverseAll()
            if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetPath().HasPrefix(scope)
        }
        if not is_root_link:
            return list(bodies.values())

        # When the articulation root is the root link, the other links may be its siblings:
        # keep only the bodies connected to it, leaving out the other articulations.
        connected, previous = {root_path}, set()
        while connected != previous:
            previous = set(connected)
            for joint_prim in self._joint_prims:
                pair = bodies.keys() & set(self._joint_bodies(joint_prim))
                if pair & connected:
                    connected |= pair
        return [prim for path, prim in bodies.items() if path in connected]

    @staticmethod
    def _inertial(prim: Usd.Prim) -> urdf.Inertial | None:
        mass_api = UsdPhysics.MassAPI(prim)
        mass = mass_api.GetMassAttr().Get()
        if not mass:
            return None
        # The schema fallbacks for unauthored attributes are not physical values.
        com_attr = mass_api.GetCenterOfMassAttr()
        com = com_attr.Get() if com_attr.HasAuthoredValue() else (0.0, 0.0, 0.0)
        axes_attr = mass_api.GetPrincipalAxesAttr()
        # principalAxes rotates the principal-inertia frame to the link frame. Rotating the
        # tensor itself avoids the singularities of the Euler angles.
        R = (
            _rotation(axes_attr.Get()).as_matrix()
            if axes_attr.HasAuthoredValue()
            else np.eye(3)
        )
        I = R @ np.diag(mass_api.GetDiagonalInertiaAttr().Get()) @ R.T
        return urdf.Inertial(
            mass=mass,
            inertia=urdf.Inertia(
                ixx=I[0, 0],
                ixy=I[0, 1],
                ixz=I[0, 2],
                iyy=I[1, 1],
                iyz=I[1, 2],
                izz=I[2, 2],
            ),
            origin=urdf.Pose(xyz=np.array(com), rpy=np.zeros(3)),
        )

    def _joint(self, prim: Usd.Prim) -> urdf.Joint:
        joint = UsdPhysics.Joint(prim)
        parent, child = (self._link_names[path] for path in self._joint_bodies(prim))
        # The joint frame is given in both bodies: H_origin = H_parent @ H_child^{-1}.
        child_rotation = _rotation(joint.GetLocalRot1Attr().Get())
        rotation = _rotation(joint.GetLocalRot0Attr().Get()) * child_rotation.inv()
        position = np.array(joint.GetLocalPos0Attr().Get()) - rotation.apply(
            joint.GetLocalPos1Attr().Get()
        )
        description = urdf.Joint(
            name=_name(prim),
            parent=parent,
            child=child,
            origin=urdf_pose(position, rotation),
        )
        if prim.IsA(UsdPhysics.FixedJoint):
            description.joint_type = "fixed"
            return description

        if prim.IsA(UsdPhysics.RevoluteJoint):
            schema, description.joint_type = UsdPhysics.RevoluteJoint(prim), "revolute"
            to_adam_units = np.radians
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            schema, description.joint_type = (
                UsdPhysics.PrismaticJoint(prim),
                "prismatic",
            )
            to_adam_units = float
        else:
            raise ValueError(
                f"Unsupported USD joint type {prim.GetTypeName()} at {prim.GetPath()}."
            )

        exact_axis = prim.GetAttribute("adam:axis")
        if exact_axis:  # Written by the ADAM exporter, already in the child frame.
            description.axis = np.array(exact_axis.Get(), dtype=float)
        else:
            token = schema.GetAxisAttr().Get().upper()
            sign = -1.0 if token.startswith("-") else 1.0
            description.axis = sign * child_rotation.apply(_AXES[token[-1]])

        lower, upper = schema.GetLowerLimitAttr(), schema.GetUpperLimitAttr()
        if lower.HasAuthoredValue() or upper.HasAuthoredValue():
            description.limit = urdf.JointLimit(
                lower=to_adam_units(lower.Get()), upper=to_adam_units(upper.Get())
            )
        return description

    @staticmethod
    def _add_frames(
        prim: Usd.Prim, links: list[urdf.Link], joints: list[urdf.Joint]
    ) -> None:
        """Append a massless link and a fixed joint for each non-rigid child Xform."""
        names = {link.name for link in links}
        for child in prim.GetChildren():
            name = child.GetName()
            if (
                name in names
                or not child.IsA(UsdGeom.Xformable)
                or child.HasAPI(UsdPhysics.RigidBodyAPI)
            ):
                continue
            transform = UsdGeom.Xformable(child).GetLocalTransformation()
            # The rotation can be extracted only from an orthonormal matrix.
            transform = transform.RemoveScaleShear()
            links.append(urdf.Link(name=name))
            joints.append(
                urdf.Joint(
                    name=f"{_name(prim)}_to_{name}_fixed",
                    parent=_name(prim),
                    child=name,
                    joint_type="fixed",
                    origin=urdf_pose(
                        np.array(transform.ExtractTranslation()),
                        _rotation(transform.ExtractRotationQuat()),
                    ),
                )
            )
