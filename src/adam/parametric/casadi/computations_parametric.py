# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from functools import partial
import warnings

import casadi as cs
import numpy as np

from adam.casadi.casadi_like import SpatialMath
from adam.core import RBDAlgorithms
from adam.core.constants import Representations
from adam.core.kindyn import DEFAULT_GRAVITY
from adam.model import Model
from adam.parametric.model import ParametricLink, URDFParametricModelFactory


class KinDynComputationsParametric:
    """Symbolic parametric kinematics and dynamics using CasADi for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list,
        links_name_list: list,
        root_link: str = None,
        gravity=DEFAULT_GRAVITY,
        f_opts: dict | None = None,
    ) -> None:
        """
        Args:
            urdfstring (str): either path or string of the urdf
            joints_name_list (list): list of the actuated joints
            links_name_list (list): list of the parametrized links
            root_link (str, optional): Deprecated. The root link is automatically chosen as the link with no parent in the URDF. Defaults to None.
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
        self.rbdalgos = RBDAlgorithms(model=model, ops=math.ops)
        self.NDoF = self.rbdalgos.NDoF
        self.g = np.asarray(gravity, dtype=np.float64)
        self.f_opts = (
            dict(jit=False, jit_options=dict(flags="-Ofast"))
            if f_opts is None
            else f_opts
        )
        if root_link is not None:
            warnings.warn(
                "The root_link argument is not used. The root link is automatically chosen as the link with no parent in the URDF",
                DeprecationWarning,
                stacklevel=2,
            )

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames."""
        self.rbdalgos.set_frame_velocity_representation(representation)

    def _function(self, name: str, method, *inputs: str) -> cs.Function:
        shapes = {"T_b": (4, 4), "H": (4, 4), "v_b": (6, 1)}
        symbols = [cs.SX.sym(i, *shapes.get(i, (self.NDoF, 1))) for i in inputs]
        return cs.Function(
            name,
            [*symbols, self.length_multiplier, self.densities],
            [method(*symbols)],
            self.f_opts,
        )

    def mass_matrix_fun(self) -> cs.Function:
        """Returns the Mass Matrix function computed with the CRBA."""
        return self._function("M", self.rbdalgos.mass_matrix, "T_b", "s")

    def centroidal_momentum_matrix_fun(self) -> cs.Function:
        """Returns the Centroidal Momentum Matrix function computed with the CRBA."""
        return self._function(
            "Jcm", self.rbdalgos.centroidal_momentum_matrix, "T_b", "s"
        )

    def forward_kinematics_fun(self, frame: str) -> cs.Function:
        """Returns the forward kinematics function relative to the specified frame."""
        return self._function(
            "T_fk", partial(self.rbdalgos.forward_kinematics, frame), "T_b", "s"
        )

    def jacobian_fun(self, frame: str) -> cs.Function:
        """Returns the Jacobian function relative to the specified frame."""
        return self._function(
            "J_tot", partial(self.rbdalgos.jacobian, frame), "T_b", "s"
        )

    def relative_jacobian_fun(self, frame: str) -> cs.Function:
        """Returns the Jacobian function between the root link and the specified frame."""
        return self._function("J", partial(self.rbdalgos.relative_jacobian, frame), "s")

    def jacobian_dot_fun(self, frame: str) -> cs.Function:
        """Returns the Jacobian derivative function relative to the specified frame."""
        return self._function(
            "J_dot",
            partial(self.rbdalgos.jacobian_dot, frame),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def CoM_position_fun(self) -> cs.Function:
        """Returns the CoM position function."""
        return self._function("CoM_pos", self.rbdalgos.CoM_position, "T_b", "s")

    def bias_force_fun(self) -> cs.Function:
        """Returns the bias force function of the floating-base dynamics equation."""
        return self._function(
            "h",
            lambda T_b, s, v_b, s_dot: self.rbdalgos.rnea(T_b, s, v_b, s_dot, self.g),
            "T_b",
            "s",
            "v_b",
            "s_dot",
        )

    def coriolis_term_fun(self) -> cs.Function:
        """Returns the Coriolis term function of the floating-base dynamics equation."""
        return self._function(
            "C",
            lambda T_b, q, v_b, q_dot: self.rbdalgos.rnea(
                T_b, q, v_b, q_dot, np.zeros(6)
            ),
            "T_b",
            "q",
            "v_b",
            "q_dot",
        )

    def gravity_term_fun(self) -> cs.Function:
        """Returns the gravity term function of the floating-base dynamics equation."""
        return self._function(
            "G",
            lambda T_b, q: self.rbdalgos.rnea(
                T_b, q, np.zeros(6), np.zeros(self.NDoF), self.g
            ),
            "T_b",
            "q",
        )

    def get_total_mass(self) -> cs.Function:
        """Returns the total mass function of the robot."""
        return self._function("m", self.rbdalgos.get_total_mass)

    def get_original_densities(self) -> list[float]:
        """Returns the original densities of the parametric links."""
        model = self.rbdalgos.model
        densities = []
        for name in self.links_name_list:
            link = model.links[name]
            assert isinstance(link, ParametricLink)
            densities.append(link.original_density)
        return densities
