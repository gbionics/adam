# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any
import warnings

import casadi as cs

from adam.casadi.casadi_like import SpatialMath
from adam.casadi.computations import build_casadi_function, default_f_opts
from adam.core import RBDAlgorithms
from adam.core.constants import Representations
from adam.core.kindyn import DEFAULT_GRAVITY
from adam.model import Model
from adam.parametric.model import ParametricLink, URDFParametricModelFactory


class KinDynComputationsParametric:
    """Symbolic parametric kinematics and dynamics using CasADi for Floating Base systems.

    Functions built by ``*_fun()`` capture the current frame velocity representation
    (unless overridden via ``representation``) at build time; subsequent calls to
    :meth:`set_frame_velocity_representation` do not affect already-built functions.
    """

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Sequence[float] | Any = DEFAULT_GRAVITY,
        f_opts: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            urdfstring (str): either path or string of the urdf
            joints_name_list (list[str]): list of the actuated joints
            links_name_list (list[str]): list of the parametrized links
            root_link (str, optional): Deprecated. The root link is automatically chosen as the link with no parent in the URDF. Defaults to None.
            gravity (optional): gravity as a spatial acceleration.
            f_opts (dict, optional): options of the functions returned by ``*_fun()``.
        """
        math = SpatialMath()
        n_param_links = len(links_name_list)
        self.densities = cs.SX.sym("densities", n_param_links)
        self.length_multiplier = cs.SX.sym("length_multiplier", n_param_links)
        self.links_name_list = links_name_list
        factory = URDFParametricModelFactory(
            path=urdfstring,
            math=math,
            links_name_list=links_name_list,
            length_multiplier=self.length_multiplier,
            densities=self.densities,
            build_visuals=False,
        )
        model = Model.build(factory=factory, joints_name_list=joints_name_list)
        self._model = model
        self.rbdalgos = RBDAlgorithms(model.to_model_data(math.ops), math.ops)
        self.NDoF = self.rbdalgos.NDoF
        self.g = math.ops.asarray(gravity)
        self.f_opts = default_f_opts() if f_opts is None else f_opts
        if root_link is not None:
            warnings.warn(
                "The root_link argument is not used. The root link is automatically chosen as the link with no parent in the URDF",
                DeprecationWarning,
                stacklevel=2,
            )

    @property
    def model(self) -> Model:
        return self._model

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames."""
        self.rbdalgos.set_frame_velocity_representation(representation)

    def _function(
        self, name: str, method: Callable[..., cs.SX], *inputs: str
    ) -> cs.Function:
        return build_casadi_function(
            name,
            method,
            inputs,
            self.NDoF,
            self.f_opts,
            extra_inputs=(self.length_multiplier, self.densities),
        )

    def mass_matrix_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Mass Matrix function computed with the CRBA: ``f(H, s, length_multiplier, densities) -> M``."""
        return self._function(
            "M",
            partial(self.rbdalgos.mass_matrix, representation=representation),
            "H",
            "s",
        )

    def centroidal_momentum_matrix_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Centroidal Momentum Matrix function: ``f(H, s, length_multiplier, densities) -> Jcm``."""
        return self._function(
            "Jcm",
            partial(
                self.rbdalgos.centroidal_momentum_matrix, representation=representation
            ),
            "H",
            "s",
        )

    def forward_kinematics_fun(self, frame: str) -> cs.Function:
        """Returns the forward kinematics function of ``frame``: ``f(H, s, length_multiplier, densities) -> T_fk``."""
        return self._function(
            "T_fk", partial(self.rbdalgos.forward_kinematics, frame), "H", "s"
        )

    def jacobian_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian function of ``frame``: ``f(H, s, length_multiplier, densities) -> J_tot``."""
        return self._function(
            "J_tot",
            partial(self.rbdalgos.jacobian, frame, representation=representation),
            "H",
            "s",
        )

    def relative_jacobian_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian function between the root link and ``frame``: ``f(s, length_multiplier, densities) -> J``."""
        return self._function(
            "J",
            partial(
                self.rbdalgos.relative_jacobian, frame, representation=representation
            ),
            "s",
        )

    def jacobian_dot_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian derivative function of ``frame``: ``f(H, s, v_b, s_dot, length_multiplier, densities) -> J_dot``."""
        return self._function(
            "J_dot",
            partial(self.rbdalgos.jacobian_dot, frame, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def CoM_position_fun(self) -> cs.Function:
        """Returns the CoM position function: ``f(H, s, length_multiplier, densities) -> CoM_pos``."""
        return self._function("CoM_pos", self.rbdalgos.CoM_position, "H", "s")

    def CoM_jacobian_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the CoM Jacobian function: ``f(H, s, length_multiplier, densities) -> J_com``."""
        return self._function(
            "J_com",
            partial(self.rbdalgos.CoM_jacobian, representation=representation),
            "H",
            "s",
        )

    def bias_force_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the bias force function: ``f(H, s, v_b, s_dot, length_multiplier, densities) -> h``."""
        return self._function(
            "h",
            partial(self.rbdalgos.rnea, g=self.g, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def coriolis_term_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Coriolis term function: ``f(H, s, v_b, s_dot, length_multiplier, densities) -> C``."""
        return self._function(
            "C",
            partial(self.rbdalgos.coriolis_term, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def gravity_term_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the gravity term function: ``f(H, s, length_multiplier, densities) -> G``."""
        return self._function(
            "G",
            partial(
                self.rbdalgos.gravity_term, g=self.g, representation=representation
            ),
            "H",
            "s",
        )

    def aba_fun(self, representation: Representations | None = None) -> cs.Function:
        """Returns the forward dynamics (ABA) function: ``f(H, s, v_b, s_dot, tau, length_multiplier, densities) -> qdd``."""
        return self._function(
            "qdd",
            partial(self.rbdalgos.aba, g=self.g, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
            "tau",
        )

    def get_total_mass(self) -> cs.Function:
        """Returns the total mass function: ``f(length_multiplier, densities) -> m``."""
        return self._function("m", self.rbdalgos.get_total_mass)

    def get_original_densities(self) -> list[float]:
        """Returns the original densities of the parametric links."""
        model = self._model
        densities = []
        for name in self.links_name_list:
            link = model.links[name]
            assert isinstance(link, ParametricLink)
            densities.append(link.original_density)
        return densities
