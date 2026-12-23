from __future__ import annotations

from typing import Any

import mujoco
import urdf_parser_py.urdf as urdf
from scipy.spatial.transform import Rotation

from adam.core.spatial_math import SpatialMath
from adam.model.std_factories.std_model import StdModelFactory, urdf_pose

from .mujoco_visual import body_visuals

_JOINT_TYPES = {
    int(mujoco.mjtJoint.mjJNT_HINGE): "revolute",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "prismatic",
}


def _rotation(quat: Any) -> Rotation:
    return Rotation.from_quat(quat, scalar_first=True)


class MujocoModelFactory(StdModelFactory):
    """Factory for ``mujoco.MjModel``. Sites are exposed as frames."""

    def __init__(self, mj_model: mujoco.MjModel, math: SpatialMath) -> None:
        # Body 0 is the world.
        bodies = [mj_model.body(i) for i in range(1, mj_model.nbody)]
        self._body_names = {body.id: body.name or f"body_{body.id}" for body in bodies}
        links = []
        joints = []
        for body in bodies:
            links.append(self._link(mj_model, body, math))
            if body.parentid[0] > 0:
                joints.extend(self._joints_of(mj_model, body))

        for site in (mj_model.site(i) for i in range(mj_model.nsite)):
            name = site.name or f"site_{site.id}"
            if site.bodyid[0] > 0 and name not in self._body_names.values():
                links.append(urdf.Link(name=name))
                joints.append(
                    self._fixed_joint(
                        self._body_names[site.bodyid[0]],
                        name,
                        urdf_pose(site.pos, _rotation(site.quat)),
                    )
                )
        super().__init__("mujoco_model", links, joints, math)

    def _link(
        self, mj_model: mujoco.MjModel, body: Any, math: SpatialMath
    ) -> urdf.Link:
        ixx, iyy, izz = body.inertia
        inertial = urdf.Inertial(
            mass=body.mass[0],
            inertia=urdf.Inertia(ixx=ixx, iyy=iyy, izz=izz),
            origin=urdf_pose(body.ipos, _rotation(body.iquat)),
        )
        link = urdf.Link(
            name=self._body_names[body.id],
            inertial=inertial if body.mass[0] > 0 else None,
        )
        link.visuals = body_visuals(mj_model, body, math)
        return link

    @staticmethod
    def _fixed_joint(parent: str, child: str, origin: urdf.Pose) -> urdf.Joint:
        return urdf.Joint(
            name=f"{parent}_to_{child}_fixed",
            parent=parent,
            child=child,
            joint_type="fixed",
            origin=origin,
        )

    def _joints_of(self, mj_model: mujoco.MjModel, body: Any) -> list[urdf.Joint]:
        """Joints between a body and its parent."""
        parent = self._body_names[body.parentid[0]]
        child = self._body_names[body.id]
        rotation = _rotation(body.quat)
        if body.jntnum[0] == 0:
            return [self._fixed_joint(parent, child, urdf_pose(body.pos, rotation))]

        first = body.jntadr[0]
        mj_joints = [mj_model.joint(first + i) for i in range(body.jntnum[0])]
        return [
            urdf.Joint(
                name=joint.name or f"joint_{joint.id}",
                parent=parent,
                child=child,
                joint_type=_JOINT_TYPES[joint.type[0]],
                axis=joint.axis,
                origin=urdf_pose(body.pos + rotation.apply(joint.pos), rotation),
                limit=(
                    urdf.JointLimit(lower=joint.range[0], upper=joint.range[1])
                    if joint.limited[0]
                    else None
                ),
            )
            for joint in mj_joints
            # The pose of free and ball joints is provided externally.
            if joint.type[0] in _JOINT_TYPES
        ]
