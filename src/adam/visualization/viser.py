from __future__ import annotations

from typing import Any

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from adam.core.array_ops import to_numpy
from adam.core.kindyn_base import KinDynBase
from adam.model.abc_factories import Pose
from adam.model.visuals import (
    BoxVisualGeometry,
    CylinderVisualGeometry,
    EmbeddedMeshVisualGeometry,
    MeshVisualGeometry,
    SphereVisualGeometry,
    Visual,
)

try:
    import viser
except ImportError:  # pragma: no cover - optional dependency
    viser = None

Color = tuple[int, int, int]


def _pose_to_matrix(origin: Pose) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", to_numpy(origin.rpy)).as_matrix()
    transform[:3, 3] = to_numpy(origin.xyz)
    return transform


def _move(handles: list[Any], transforms: list[np.ndarray]) -> None:
    """Convert all the rotations together: one at a time is much slower."""
    if not handles:
        return
    stacked = np.stack(transforms)
    rotations = Rotation.from_matrix(stacked[:, :3, :3])
    quaternions = rotations.as_quat(scalar_first=True)
    for handle, wxyz, position in zip(handles, quaternions, stacked[:, :3, 3]):
        handle.wxyz = wxyz
        handle.position = position


def _color_and_opacity(visual: Visual, default: Color) -> tuple[Color, float | None]:
    if visual.material is None or visual.material.rgba is None:
        return default, None
    *rgb, alpha = visual.material.rgba
    return tuple(round(255 * channel) for channel in rgb), alpha if alpha < 1 else None


def _scene_path(name: str, root_name: str | None = None) -> str:
    """Absolute scene path. Names starting with ``/`` ignore the root."""
    if root_name is not None and not name.startswith("/"):
        name = f"{root_name.strip('/')}/{name}"
    return f"/{name.strip('/')}"


class ModelHandle:
    """Scene nodes of one robot attached to a Visualizer."""

    def __init__(
        self,
        visualizer: Visualizer,
        kindyn: KinDynBase,
        *,
        root_name: str,
        base_transform: Any | None = None,
        joint_positions: Any | None = None,
        show_frames: bool = False,
        axes_length: float = 0.1,
        axes_radius: float = 0.01,
        origin_radius: float | None = None,
        default_color: Color = (160, 160, 160),
    ) -> None:
        self.visualizer = visualizer
        self.kindyn = kindyn
        self.model = kindyn.model
        self.root_name = _scene_path(root_name)
        self.default_color = default_color
        self._frame_handles: dict[str, Any] = {}
        self._visual_handles: dict[tuple[str, int], Any] = {}
        self._visual_origins: dict[tuple[str, int], np.ndarray] = {}
        self._joint_slider_handles: dict[str, Any] = {}

        for node in self.model.tree:
            if show_frames:
                self._frame_handles[node.name] = visualizer.scene.add_frame(
                    self.scene_path(f"frames/{node.name}"),
                    show_axes=True,
                    axes_length=axes_length,
                    axes_radius=axes_radius,
                    origin_radius=origin_radius,
                )
            visuals = node.link.visuals
            names = [visual.name or "visual" for visual in visuals]
            for i, (name, visual) in enumerate(zip(names, visuals)):
                is_unique = visual.name is not None and names.count(name) == 1
                path = f"{node.name}/{name if is_unique else f'{name}_{i}'}"
                self._visual_origins[node.name, i] = _pose_to_matrix(visual.origin)
                self._visual_handles[node.name, i] = self._add_visual(
                    self.scene_path(path), visual
                )

        self.update(
            np.eye(4) if base_transform is None else base_transform,
            np.zeros(self.model.NDoF) if joint_positions is None else joint_positions,
        )

    def scene_path(self, name: str) -> str:
        """Scene path of ``name`` under the root of this model."""
        return _scene_path(name, self.root_name)

    def _add_visual(self, path: str, visual: Visual) -> Any:
        scene = self.visualizer.scene
        color, opacity = _color_and_opacity(visual, self.default_color)
        style = {"color": color, "opacity": opacity}
        match visual.geometry:
            case BoxVisualGeometry(size):
                return scene.add_box(path, dimensions=size, **style)
            case CylinderVisualGeometry(radius, length):
                return scene.add_cylinder(path, radius=radius, height=length, **style)
            case SphereVisualGeometry(radius):
                return scene.add_icosphere(path, radius=radius, **style)
            case EmbeddedMeshVisualGeometry(vertices, faces):
                pass
            case MeshVisualGeometry(filename, scale):
                mesh = trimesh.load(filename, force="mesh")
                vertices, faces = np.asarray(mesh.vertices) * scale, mesh.faces
        return scene.add_mesh_simple(
            path,
            vertices=np.asarray(vertices, dtype=np.float32),
            faces=np.asarray(faces, dtype=np.uint32),
            **style,
        )

    def update(self, base_transform: Any, joint_positions: Any) -> None:
        """Move the robot to the given configuration."""
        joint_positions = to_numpy(joint_positions)
        if joint_positions.shape == (self.model.NDoF, 1):  # CasADi column vectors
            joint_positions = joint_positions[:, 0]
        if joint_positions.shape != (self.model.NDoF,):
            raise ValueError(
                f"`joint_positions` must have shape ({self.model.NDoF},). "
                f"Got {joint_positions.shape!r}."
            )
        self._current_base_transform = to_numpy(base_transform)
        self._current_joint_positions = joint_positions.copy()

        poses = self.kindyn.link_poses(
            self._current_base_transform, self._current_joint_positions
        )
        poses = {name: to_numpy(pose) for name, pose in poses.items()}
        frames = [poses[link] for link in self._frame_handles]
        visuals = [
            poses[link] @ self._visual_origins[link, i]
            for link, i in self._visual_handles
        ]
        handles = [*self._frame_handles.values(), *self._visual_handles.values()]
        _move(handles, frames + visuals)

    def add_joint_sliders(
        self,
        *,
        folder_name: str = "Joints",
        expand_by_default: bool = False,
        step: float | None = None,
        initial_joint_positions: Any | None = None,
    ) -> dict[str, Any]:
        """Add a panel with one slider per actuated joint, keyed by joint name."""
        if self._joint_slider_handles:
            return self._joint_slider_handles
        if initial_joint_positions is not None:
            self.update(self._current_base_transform, initial_joint_positions)

        gui = self.visualizer.gui
        with gui.add_folder(folder_name, expand_by_default=expand_by_default):
            reset_button = gui.add_button("Reset Joints")
            for i, name in enumerate(self.model.actuated_joints):
                lower, upper = self._slider_limits(name)
                slider = gui.add_slider(
                    name,
                    min=lower,
                    max=upper,
                    step=step or max((upper - lower) / 200, 1e-3),
                    initial_value=float(
                        np.clip(self._current_joint_positions[i], lower, upper)
                    ),
                )
                self._joint_slider_handles[name] = slider

        sliders = self._joint_slider_handles.values()
        defaults = [slider.value for slider in sliders]

        def apply_sliders(_event: Any) -> None:
            self.update(
                self._current_base_transform, [slider.value for slider in sliders]
            )

        def reset(_event: Any) -> None:
            for slider, default in zip(sliders, defaults):
                slider.value = default

        for slider in sliders:
            slider.on_update(apply_sliders)
        reset_button.on_click(reset)
        return self._joint_slider_handles

    def _slider_limits(self, joint_name: str) -> tuple[float, float]:
        joint = self.model.joints[joint_name]
        lower, upper = joint.limit.lower, joint.limit.upper
        if joint.type != "continuous" and np.isfinite([lower, upper]).all():
            return lower, upper
        bound = 1.0 if joint.type == "prismatic" else np.pi
        return -bound, bound


class Visualizer:
    """Viser scene hosting one or more robot models."""

    def __init__(
        self,
        kindyn: KinDynBase | None = None,
        *,
        server: Any | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        up_direction: str = "+z",
        world_axes: bool = False,
        ground: bool = False,
        ground_name: str = "/ground",
        ground_width: float = 160.0,
        ground_height: float = 160.0,
        ground_plane: str = "xy",
        ground_cell_size: float = 0.25,
        ground_section_size: float = 0.5,
        default_lights: bool | None = None,
        default_lights_cast_shadow: bool = True,
        camera_position: tuple[float, float, float] | None = None,
        camera_look_at: tuple[float, float, float] | None = None,
        root_name: str = "/adam",
        **model_options: Any,
    ) -> None:
        """
        Args:
            kindyn (KinDynBase | None, optional): Robot to add at ``root_name``. The
                ``model_options`` are forwarded to :meth:`add_model`.
            server (viser.ViserServer | None, optional): Existing server to use, instead of
                starting a new one on ``host`` and ``port``.
        """
        self._owns_server = server is None
        if server is None:
            if viser is None:
                raise ImportError(
                    "The optional dependency 'viser' is required for visualization. "
                    "Install it with `pip install adam-robotics[visualization]`."
                )
            server = viser.ViserServer(host=host, port=port)
        self.server = server
        self._models: dict[str, ModelHandle] = {}

        self.scene.set_up_direction(up_direction)
        if default_lights is not None:
            self.scene.configure_default_lights(
                enabled=default_lights, cast_shadow=default_lights_cast_shadow
            )
        if world_axes:
            self.scene.world_axes.visible = True
        if ground:
            self.scene.add_grid(
                ground_name,
                width=ground_width,
                height=ground_height,
                plane=ground_plane,
                cell_size=ground_cell_size,
                section_size=ground_section_size,
                cell_color=(214, 217, 223),
                cell_thickness=0.9,
                section_color=(214, 217, 223),
                section_thickness=0.9,
                plane_color=(248, 249, 251),
                plane_opacity=1.0,
                shadow_opacity=0.22,
            )
        if camera_position is not None:
            server.initial_camera.position = camera_position
        if camera_look_at is not None:
            server.initial_camera.look_at = camera_look_at

        if kindyn is not None:
            self.add_model(kindyn, root_name=root_name, **model_options)

    @property
    def scene(self) -> Any:
        """Viser scene."""
        return self.server.scene

    @property
    def gui(self) -> Any:
        """Viser GUI."""
        return self.server.gui

    @property
    def models(self) -> dict[str, ModelHandle]:
        """Handles of the models, keyed by root name."""
        return dict(self._models)

    @property
    def default_model(self) -> ModelHandle:
        """Handle of the first model added to the scene."""
        if not self._models:
            raise RuntimeError("The scene is empty. Add a robot with `add_model()`.")
        return next(iter(self._models.values()))

    def scene_path(self, name: str, *, root_name: str | None = None) -> str:
        """Scene path of ``name``, under ``root_name`` unless it starts with ``/``."""
        return _scene_path(name, root_name)

    def add_scene_node(
        self,
        method_name: str,
        name: str,
        *,
        root_name: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Call a method of the viser scene, such as ``add_box``, on a namespaced node."""
        add_node = getattr(self.scene, method_name)
        return add_node(self.scene_path(name, root_name=root_name), **kwargs)

    def add_model(
        self,
        kindyn: KinDynBase,
        *,
        name: str | None = None,
        root_name: str | None = None,
        **options: Any,
    ) -> ModelHandle:
        """Add a robot to the scene.

        Args:
            kindyn (KinDynBase): Kinematics of the robot, on any backend.
            name (str | None, optional): Name of the robot. Defaults to the model name.
            root_name (str | None, optional): Scene path of the robot. Defaults to its name.
            **options: ``base_transform``, ``joint_positions``, ``show_frames``,
                ``axes_length``, ``axes_radius``, ``origin_radius``, ``default_color``.
        """
        root_name = _scene_path(root_name or name or kindyn.model.name)
        if root_name in self._models:
            raise ValueError(f"A model is already registered at root '{root_name}'.")
        handle = ModelHandle(self, kindyn, root_name=root_name, **options)
        self._models[root_name] = handle
        return handle

    def update(self, base_transform: Any, joint_positions: Any) -> None:
        """Move the default model. See :meth:`ModelHandle.update`."""
        self.default_model.update(base_transform, joint_positions)

    def add_joint_sliders(self, **kwargs: Any) -> dict[str, Any]:
        """Add sliders to the default model. See :meth:`ModelHandle.add_joint_sliders`."""
        return self.default_model.add_joint_sliders(**kwargs)

    def close(self) -> None:
        """Stop the server, unless it was provided by the user."""
        if self._owns_server:
            self.server.stop()
