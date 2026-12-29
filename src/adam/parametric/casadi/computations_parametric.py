# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import casadi as cs

from adam.casadi.spatial_math import SpatialMath
from adam.casadi.computations import CasadiKinDynBase
from adam.core.kindyn_base import DEFAULT_GRAVITY
from adam.parametric.computations_base import warn_unused_root_link
from adam.parametric.model import URDFParametricModelFactory


class KinDynComputationsParametric(CasadiKinDynBase):
    """Parametric floating-base kinematics and dynamics computations using CasADi.

    The functions returned by the ``*_fun()`` methods take the length multipliers and the
    densities of the parametric links as last two inputs.
    """

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
        f_opts: dict[str, Any] | None = None,
        symbolic_type: type[cs.SX] | type[cs.MX] = cs.SX,
        transform: bool | list | None = None,
    ) -> None:
        warn_unused_root_link(root_link)
        self.links_name_list = links_name_list
        self.length_multiplier, self.densities = self.parameters = [
            symbolic_type.sym(name, len(links_name_list))
            for name in ("length_multiplier", "densities")
        ]
        factory = URDFParametricModelFactory(
            urdfstring, SpatialMath(), links_name_list, *self.parameters
        )
        super().__init__(
            factory, joints_name_list, None, gravity, f_opts, symbolic_type, transform
        )

    def get_total_mass(self) -> cs.Function:
        """Returns the total mass function ``m(length_multiplier, densities)``."""
        return self._function("m", super().get_total_mass, [])

    def get_original_densities(self) -> list[float]:
        """Returns the densities of the parametric links in the URDF."""
        return self._factory.original_densities()
