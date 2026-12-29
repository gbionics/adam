from __future__ import annotations

import pathlib
from typing import Any

from adam.core.spatial_math import SpatialMath
from adam.model.abc_factories import ModelFactory
from adam.model.std_factories.std_model import URDFModelFactory

_USD_SUFFIXES = {".usd", ".usda", ".usdc", ".usdz"}


def build_model_factory(description: Any, math: SpatialMath) -> ModelFactory:
    """Return the factory matching a robot description.

    Args:
        description (Any): URDF path or string, ``mujoco.MjModel``, USD path or
            ``pxr.Usd.Stage``. A USD source can be paired with the path of the robot prim,
            as ``{"usd_path": ..., "robot_prim_path": ...}``,
            ``{"usd_stage": ..., "robot_prim_path": ...}`` or ``(source, robot_prim_path)``.
        math (SpatialMath): Backend used to build the model.
    """
    match description:
        case {"usd_path": source} | {"usd_stage": source}:
            robot_prim_path = description.get("robot_prim_path")
        case (source, str(robot_prim_path)):
            pass
        case _:
            source, robot_prim_path = description, None

    # The optional dependencies are recognized without importing them.
    module = type(source).__module__
    is_path = isinstance(source, (str, pathlib.Path))
    suffix = pathlib.Path(source).suffix.lower() if is_path else None

    if module.startswith("mujoco"):
        from adam.model.mj_factory.mujoco_model import MujocoModelFactory

        return MujocoModelFactory(source, math)
    if module == "pxr.Usd" or suffix in _USD_SUFFIXES:
        from adam.model.usd_factory.usd_model import USDModelFactory

        return USDModelFactory(source, math, robot_prim_path)
    if suffix == ".urdf" or (is_path and "<robot" in str(source)):
        return URDFModelFactory(source, math)
    raise ValueError(
        "Unsupported model description. Expected a URDF path/string, a mujoco.MjModel, "
        f"or a USD path/stage. Got: {type(description)!r}"
    )
