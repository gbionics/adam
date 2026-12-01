# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from functools import partial

import casadi as cs

from adam.casadi.casadi_like import CasadiOps
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using CasADi for Floating Base systems.

    The methods take ``cs.SX``, ``cs.MX``, or numeric inputs and return ``cs.MX`` for
    ``MX`` inputs and ``cs.SX`` otherwise. The ``*_fun()`` methods wrap them in a
    ``cs.Function`` over ``SX`` symbols (which also evaluates on ``MX``). Functions built
    before :meth:`set_root_link` keep the previous floating base.
    """

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list = None,
        root_link: str = None,
        gravity=DEFAULT_GRAVITY,
        f_opts: dict | None = None,
    ) -> None:
        """
        Args:
            urdfstring (str): path/string of a URDF or a MuJoCo MjModel.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list): list of the actuated joints
            root_link (str, optional): the link to use as the floating base.
                When ``None`` the link with no parent in the URDF is used.
            gravity (optional): gravity as a spatial acceleration.
            f_opts (dict, optional): options of the functions returned by ``*_fun()``.
        """
        super().__init__(
            urdfstring,
            joints_name_list,
            root_link,
            gravity,
            CasadiOps(),
        )
        self.f_opts = (
            dict(jit=False, jit_options=dict(flags="-Ofast"), cse=True)
            if f_opts is None
            else f_opts
        )

    def _function(self, name: str, method, *inputs: str) -> cs.Function:
        """``cs.Function`` of ``method`` over SX symbols named after the state ``inputs``."""
        shapes = {"H": (4, 4), "v_b": (6, 1)}
        symbols = [cs.SX.sym(i, *shapes.get(i, (self.NDoF, 1))) for i in inputs]
        return cs.Function(name, symbols, [method(*symbols)], self.f_opts)

    def mass_matrix_fun(self) -> cs.Function:
        """Returns the Mass Matrix function computed with the CRBA"""
        return self._function("M", self.mass_matrix, "H", "s")

    def centroidal_momentum_matrix_fun(self) -> cs.Function:
        """Returns the Centroidal Momentum Matrix function"""
        return self._function("Jcm", self.centroidal_momentum_matrix, "H", "s")

    def forward_kinematics_fun(self, frame: str) -> cs.Function:
        """Returns the forward kinematics function of the specified frame"""
        return self._function("H", partial(self.forward_kinematics, frame), "H", "s")

    def jacobian_fun(self, frame: str) -> cs.Function:
        """Returns the Jacobian function of the specified frame"""
        return self._function("J_tot", partial(self.jacobian, frame), "H", "s")

    def relative_jacobian_fun(self, frame: str) -> cs.Function:
        """Returns the function of the Jacobian between the root link and the frame"""
        return self._function("J", partial(self.relative_jacobian, frame), "s")

    def jacobian_dot_fun(self, frame: str) -> cs.Function:
        """Returns the Jacobian derivative function of the specified frame"""
        jacobian_dot = partial(self.jacobian_dot, frame)
        return self._function("J_dot", jacobian_dot, "H", "s", "v_b", "s_dot")

    def CoM_position_fun(self) -> cs.Function:
        """Returns the CoM position function"""
        return self._function("CoM_pos", self.CoM_position, "H", "s")

    def CoM_jacobian_fun(self) -> cs.Function:
        """Returns the CoM Jacobian function"""
        return self._function("J_com", self.CoM_jacobian, "H", "s")

    def bias_force_fun(self) -> cs.Function:
        """Returns the bias force function of the floating-base dynamics equation"""
        return self._function("h", self.bias_force, "H", "s", "v_b", "s_dot")

    def coriolis_term_fun(self) -> cs.Function:
        """Returns the Coriolis term function of the floating-base dynamics equation"""
        return self._function("C", self.coriolis_term, "H", "s", "v_b", "s_dot")

    def gravity_term_fun(self) -> cs.Function:
        """Returns the gravity term function of the floating-base dynamics equation"""
        return self._function("G", self.gravity_term, "H", "s")

    def aba_fun(self) -> cs.Function:
        """Returns the forward dynamics (ABA) function: base and joint accelerations"""
        return self._function("qdd", self.aba, "H", "s", "v_b", "s_dot", "tau")
