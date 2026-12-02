from typing import Optional, TYPE_CHECKING
import warnings

import numpy as np
from scipy.spatial.transform import Rotation as R

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import ModelFactory, partition_links_and_frames
from adam.model.description import (
    FixedJoint,
    Inertia,
    Inertial,
    Joint,
    Limits,
    Link,
    Pose,
    PrismaticJoint,
    RevoluteJoint,
)
from adam.model.visuals import Visual

from .mujoco_visual import MujocoVisualBuilder

if TYPE_CHECKING:
    import mujoco


def _normalize_quaternion(quat: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(quat)
    if norm == 0:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return quat / norm


def _quat_to_rpy(quat: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Gimbal lock detected.*",
            category=UserWarning,
        )
        return R.from_quat(quat, scalar_first=True).as_euler("xyz")


class MujocoModelFactory(ModelFactory):
    """Factory that builds a model starting from a mujoco.MjModel."""

    def __init__(self, mj_model: "mujoco.MjModel", math: SpatialMath):
        self.math = math
        self.mujoco = self._import_mujoco()
        self.mj_model = self._model_exists(mj_model)
        self.name = getattr(self.mj_model, "name", None) or "mujoco_model"
        self._visual_builder = MujocoVisualBuilder(
            mujoco=self.mujoco,
            mj_model=self.mj_model,
            math=self.math,
            normalize_quaternion=_normalize_quaternion,
            quat_to_rpy=_quat_to_rpy,
        )

        self._links = self._build_links()
        self._joints = self._build_joints()
        self._site_links, self._site_joints = self._build_sites()
        self._real_links, self._body_frames = partition_links_and_frames(
            self._links, self._joints
        )

    def _import_mujoco(self):
        try:
            import mujoco
        except ImportError as exc:  # pragma: no cover - dependency optional
            raise ImportError(
                "The 'MuJoCo' package is required to load MuJoCo models."
            ) from exc
        return mujoco

    def _model_exists(self, mj_model):
        if isinstance(mj_model, self.mujoco.MjModel):
            return mj_model

        raise ValueError(
            f"Expected a MuJoCo MjModel object, but got {type(mj_model).__name__}."
        )

    def _body_name(self, body_id: int) -> str:
        name = self.mujoco.mj_id2name(
            self.mj_model, self.mujoco.mjtObj.mjOBJ_BODY, body_id
        )
        return name if name is not None else f"body_{body_id}"

    def _joint_name(self, joint_id: int) -> str:
        name = self.mujoco.mj_id2name(
            self.mj_model, self.mujoco.mjtObj.mjOBJ_JOINT, joint_id
        )
        return name if name is not None else f"joint_{joint_id}"

    def _link_inertial(self, body_id: int) -> Inertial:
        mass = self.math.asarray(float(self.mj_model.body_mass[body_id]))
        inertia_diagonal = self.mj_model.body_inertia[body_id]
        inertia = Inertia.build(
            ixx=float(inertia_diagonal[0]),
            ixy=0.0,
            ixz=0.0,
            iyy=float(inertia_diagonal[1]),
            iyz=0.0,
            izz=float(inertia_diagonal[2]),
            math=self.math,
        )

        ipos = np.array(self.mj_model.body_ipos[body_id], dtype=float)
        iquat = _normalize_quaternion(
            np.array(self.mj_model.body_iquat[body_id], dtype=float)
        )
        origin = Pose.build(ipos, _quat_to_rpy(iquat), self.math)
        return Inertial(mass=mass, inertia=inertia, origin=origin)

    def _link_visuals(self, body_id: int) -> list[Visual]:
        return self._visual_builder.link_visuals(body_id)

    def _build_links(self) -> list[Link]:
        return [
            Link(
                math=self.math,
                name=self._body_name(body_id),
                inertial=self._link_inertial(body_id),
                visuals=self._link_visuals(body_id),
                collisions=[],
            )
            for body_id in range(1, self.mj_model.nbody)
        ]

    def _joint_origin(self, body_id: int, joint_id: Optional[int]) -> Pose:
        body_pos = np.array(self.mj_model.body_pos[body_id], dtype=float)
        body_quat = _normalize_quaternion(
            np.array(self.mj_model.body_quat[body_id], dtype=float)
        )
        xyz = body_pos
        if joint_id is not None:
            j_pos = np.array(self.mj_model.jnt_pos[joint_id], dtype=float)
            if np.linalg.norm(j_pos) > 0.0:
                xyz = xyz + R.from_quat(body_quat, scalar_first=True).apply(j_pos)
        return Pose.build(xyz, _quat_to_rpy(body_quat), self.math)

    def _build_limits(self, joint_id: int) -> Optional[Limits]:
        if not bool(self.mj_model.jnt_limited[joint_id]):
            return None
        lower, upper = self.mj_model.jnt_range[joint_id]
        return Limits(lower=lower, upper=upper, effort=None, velocity=None)

    def _build_fixed_joint(
        self, parent_name: str, child_name: str, origin: Pose
    ) -> FixedJoint:
        return FixedJoint(
            math=self.math,
            name=f"{parent_name}_to_{child_name}_fixed",
            parent=parent_name,
            child=child_name,
            origin=origin,
            limit=Limits.resolve(None, FixedJoint),
        )

    def _build_actuated_joint(
        self, body_id: int, joint_id: int, parent_name: str
    ) -> Optional[Joint]:
        mj_type = int(self.mj_model.jnt_type[joint_id])
        joint_cls = {
            self.mujoco.mjtJoint.mjJNT_HINGE: RevoluteJoint,
            self.mujoco.mjtJoint.mjJNT_SLIDE: PrismaticJoint,
        }.get(mj_type)
        if joint_cls is None:
            # Skip free/ball joints; base pose is provided externally.
            return None
        return joint_cls(
            math=self.math,
            name=self._joint_name(joint_id),
            parent=parent_name,
            child=self._body_name(body_id),
            axis=np.array(self.mj_model.jnt_axis[joint_id], dtype=float),
            origin=self._joint_origin(body_id, joint_id),
            limit=Limits.resolve(self._build_limits(joint_id), joint_cls),
        )

    def _build_joints(self) -> list[Joint]:
        joints: list[Joint] = []
        for body_id in range(1, self.mj_model.nbody):
            parent_id = int(self.mj_model.body_parentid[body_id])
            if parent_id < 1:
                continue
            parent_name = self._body_name(parent_id)
            joint_start = int(self.mj_model.body_jntadr[body_id])
            joint_num = int(self.mj_model.body_jntnum[body_id])

            if joint_num == 0:
                joints.append(
                    self._build_fixed_joint(
                        parent_name,
                        self._body_name(body_id),
                        self._joint_origin(body_id, None),
                    )
                )
                continue

            for joint_id in range(joint_start, joint_start + joint_num):
                joint = self._build_actuated_joint(body_id, joint_id, parent_name)
                if joint is not None:
                    joints.append(joint)
        return joints

    def _site_name(self, site_id: int) -> str:
        name = self.mujoco.mj_id2name(
            self.mj_model, self.mujoco.mjtObj.mjOBJ_SITE, site_id
        )
        return name if name is not None else f"site_{site_id}"

    def _build_sites(self) -> tuple[list[Link], list[Joint]]:
        """Build zero-mass links and fixed joints for MuJoCo sites."""
        site_links: list[Link] = []
        site_joints: list[Joint] = []
        existing_names = {link.name for link in self._links}

        for site_id in range(self.mj_model.nsite):
            site_name = self._site_name(site_id)
            if site_name in existing_names:
                continue

            body_id = int(self.mj_model.site_bodyid[site_id])
            if body_id < 1:
                # Site attached to the world body; skip.
                continue
            parent_name = self._body_name(body_id)

            site_pos = np.array(self.mj_model.site_pos[site_id], dtype=float)
            site_quat = _normalize_quaternion(
                np.array(self.mj_model.site_quat[site_id], dtype=float)
            )
            site_links.append(
                Link(
                    math=self.math,
                    name=site_name,
                    inertial=Inertial.zero(self.math),
                    visuals=[],
                    collisions=[],
                )
            )
            site_joints.append(
                self._build_fixed_joint(
                    parent_name,
                    site_name,
                    Pose.build(site_pos, _quat_to_rpy(site_quat), self.math),
                )
            )
            existing_names.add(site_name)

        return site_links, site_joints

    def get_joints(self) -> list[Joint]:
        return self._joints + self._site_joints

    def get_links(self) -> list[Link]:
        return list(self._real_links)

    def get_frames(self) -> list[Link]:
        return self._body_frames + self._site_links
