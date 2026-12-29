from __future__ import annotations

import warnings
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
_JOINT_TRANSMISSIONS = {
    int(mujoco.mjtTrn.mjTRN_JOINT),
    int(mujoco.mjtTrn.mjTRN_JOINTINPARENT),
}


def _rotation(quat: Any) -> Rotation:
    return Rotation.from_quat(quat, scalar_first=True)


def _joint_name(joint: Any) -> str:
    return joint.name or f"joint_{joint.id}"


def actuated_joint_names(mj_model: mujoco.MjModel) -> list[str]:
    """Names of the joints driven by the actuators, in the order of the actuators."""
    names = []
    for i in range(mj_model.nu):
        actuator = mj_model.actuator(i)
        if actuator.trntype[0] not in _JOINT_TRANSMISSIONS:
            raise ValueError(
                f"The actuator {actuator.name or i!r} does not drive a joint. Pass "
                "`joints_name_list` instead of `use_mujoco_actuators`."
            )
        names.append(_joint_name(mj_model.joint(actuator.trnid[0])))
    return list(dict.fromkeys(names))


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
                anchors, body_joints = self._connect(mj_model, body)
                links.extend(anchors)
                joints.extend(body_joints)
            else:
                self._warn_ignored_joints(mj_model, body)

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

    @staticmethod
    def _warn_ignored_joints(mj_model: mujoco.MjModel, root: Any) -> None:
        first = root.jntadr[0]
        joints = [mj_model.joint(first + i) for i in range(root.jntnum[0])]
        ignored = [
            _joint_name(joint)
            for joint in joints
            if joint.type[0] != mujoco.mjtJoint.mjJNT_FREE
        ]
        if ignored:
            warnings.warn(
                f"The joints {ignored} between the world and the root body are ignored: "
                "the base is floating, and its pose is given by `base_transform`.",
                stacklevel=2,
            )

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

    def _connect(
        self, mj_model: mujoco.MjModel, body: Any
    ) -> tuple[list[urdf.Link], list[urdf.Joint]]:
        """Massless links and joints connecting a body to its parent.

        MuJoCo applies the joints of a body in sequence, each about its own anchor
        ``joint.pos``, while a URDF joint moves one link about the origin of that link. A
        link is hence placed at each anchor, unless the last one is the body origin.
        The body pose is the one at ``qpos0``, not zero if the joint has a ``ref``.
        """
        parent, child = self._body_names[body.parentid[0]], self._body_names[body.id]
        position, rotation = body.pos, _rotation(body.quat)
        links, joints = [], []
        first = body.jntadr[0]
        for joint in (mj_model.joint(first + i) for i in range(body.jntnum[0])):
            name = _joint_name(joint)
            if joint.type[0] not in _JOINT_TYPES:
                raise ValueError(f"Unsupported MuJoCo joint type for joint {name!r}.")
            anchor = f"{child}_{name}_anchor"
            position = position + rotation.apply(joint.pos)
            to_zero = -joint.qpos0[0] * joint.axis
            if _JOINT_TYPES[joint.type[0]] == "revolute":
                rotation = rotation * Rotation.from_rotvec(to_zero)
            else:
                position = position + rotation.apply(to_zero)
            links.append(urdf.Link(name=anchor))
            joints.append(
                urdf.Joint(
                    name=name,
                    parent=parent,
                    child=anchor,
                    joint_type=_JOINT_TYPES[joint.type[0]],
                    axis=joint.axis,
                    origin=urdf_pose(position, rotation),
                    limit=(
                        urdf.JointLimit(lower=joint.range[0], upper=joint.range[1])
                        if joint.limited[0]
                        else None
                    ),
                )
            )
            parent, position, rotation = anchor, -joint.pos, Rotation.identity()

        if joints and not position.any():
            links.pop()
            joints[-1].child = child
        else:
            origin = urdf_pose(position, rotation)
            joints.append(self._fixed_joint(parent, child, origin))
        return links, joints
