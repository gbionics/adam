# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any, Final

import casadi as cs

from adam.casadi.spatial_math import CasadiArray, SpatialMath
from adam.core.kindyn_base import DEFAULT_GRAVITY, KinDynBase
from adam.model import ModelFactory, build_model_factory

DEFAULT_F_OPTS: Final = {
    "jit": False,
    "jit_options": {"flags": "-Ofast"},
    "cse": True,
}
DEFAULT_TRANSFORM_PIPELINE: Final = [["simplify", "const_folding", "ref_count", "cse"]]


class CasadiKinDynBase(KinDynBase[CasadiArray]):
    """CasADi kinematics and dynamics, evaluated directly or as ``cs.Function``.

    Direct methods accept ``cs.DM``, ``cs.SX``, ``cs.MX`` or NumPy inputs and return native
    CasADi types. The ``*_fun()`` methods build a ``cs.Function`` on ``symbolic_type``
    symbols, whose trailing inputs are the ``parameters`` the model depends on.
    """

    parameters: Sequence[cs.SX | cs.MX] = ()

    def __init__(
        self,
        factory: ModelFactory,
        joints_name_list: list[str] | None,
        root_link: str | None,
        gravity: Any,
        f_opts: dict[str, Any] | None,
        symbolic_type: type[cs.SX] | type[cs.MX],
        transform: bool | list | None,
    ) -> None:
        super().__init__(factory, joints_name_list, root_link, gravity)
        self.f_opts = DEFAULT_F_OPTS if f_opts is None else f_opts
        self._symbolic_type = _check_symbolic_type(symbolic_type)
        self._transform = transform

    def _to_native(self, value: cs.ArrayInterface) -> CasadiArray:
        return value.to_casadi()

    def _function(
        self,
        name: str,
        method: Callable[..., CasadiArray],
        inputs: list[str],
        symbolic_type: type[cs.SX] | type[cs.MX] | None = None,
    ) -> cs.Function:
        """Build the ``cs.Function`` evaluating ``method`` on the named inputs."""
        sym = _check_symbolic_type(symbolic_type or self._symbolic_type)
        shapes = {"H": (4, 4), "v_b": (6, 1), "v_b_dot": (6, 1)}
        symbols = [sym.sym(i, *shapes.get(i, (self.NDoF, 1))) for i in inputs]
        function = cs.Function(
            name, [*symbols, *self.parameters], [method(*symbols)], self.f_opts
        )
        transform = sym is cs.MX if self._transform is None else self._transform
        if not transform:
            return function
        pipeline = DEFAULT_TRANSFORM_PIPELINE if transform is True else transform
        return function.transform(pipeline)

    def set_root_link(self, root_link: str) -> None:
        """Changes the floating base of the robot model.

        The ``cs.Function`` objects previously obtained from the ``*_fun()`` methods still
        refer to the old base and must be recomputed.
        """
        super().set_root_link(root_link)

    def mass_matrix_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Mass Matrix function ``M(H, s)``."""
        return self._function("M", self.mass_matrix, ["H", "s"], symbolic_type)

    def centroidal_momentum_matrix_fun(
        self, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the Centroidal Momentum Matrix function ``Jcm(H, s)``."""
        return self._function(
            "Jcm", self.centroidal_momentum_matrix, ["H", "s"], symbolic_type
        )

    def forward_kinematics_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the forward kinematics function of ``frame``, ``H(H, s)``."""
        method = partial(self.forward_kinematics, frame)
        return self._function("H", method, ["H", "s"], symbolic_type)

    def jacobian_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the floating-base Jacobian function of ``frame``, ``J_tot(H, s)``."""
        method = partial(self.jacobian, frame)
        return self._function("J_tot", method, ["H", "s"], symbolic_type)

    def relative_jacobian_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the root-to-frame Jacobian function ``J(s)``."""
        method = partial(self.relative_jacobian, frame)
        return self._function("J", method, ["s"], symbolic_type)

    def jacobian_dot_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the Jacobian derivative function ``J_dot(H, s, v_b, s_dot)``."""
        method = partial(self.jacobian_dot, frame)
        return self._function(
            "J_dot", method, ["H", "s", "v_b", "s_dot"], symbolic_type
        )

    def CoM_position_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Center of Mass position function ``CoM_pos(H, s)``."""
        return self._function("CoM_pos", self.CoM_position, ["H", "s"], symbolic_type)

    def CoM_jacobian_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Center of Mass Jacobian function ``J_com(H, s)``."""
        return self._function("J_com", self.CoM_jacobian, ["H", "s"], symbolic_type)

    def bias_force_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the bias force function ``h(H, s, v_b, s_dot)``."""
        return self._function(
            "h", self.bias_force, ["H", "s", "v_b", "s_dot"], symbolic_type
        )

    def coriolis_term_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Coriolis term function ``C(H, s, v_b, s_dot)``."""
        return self._function(
            "C", self.coriolis_term, ["H", "s", "v_b", "s_dot"], symbolic_type
        )

    def gravity_term_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the gravity term function ``G(H, s)``."""
        return self._function("G", self.gravity_term, ["H", "s"], symbolic_type)

    def inverse_dynamics_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the inverse dynamics ``tau(H, s, v_b, s_dot, v_b_dot, s_ddot)``."""
        return self._function(
            "tau",
            self.inverse_dynamics,
            ["H", "s", "v_b", "s_dot", "v_b_dot", "s_ddot"],
            symbolic_type,
        )

    def aba_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the forward dynamics function ``qdd(H, s, v_b, s_dot, tau)``."""
        return self._function(
            "qdd", self.aba, ["H", "s", "v_b", "s_dot", "tau"], symbolic_type
        )


class KinDynComputations(CasadiKinDynBase):
    """Floating-base kinematics and dynamics computations using CasADi."""

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
        gravity: Any = DEFAULT_GRAVITY,
        f_opts: dict[str, Any] | None = None,
        symbolic_type: type[cs.SX] | type[cs.MX] = cs.SX,
        transform: bool | list | None = None,
    ) -> None:
        """
        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): Actuated joints. Defaults to all
                the non-fixed joints.
            root_link (str | None, optional): Link to use as floating base. Defaults to the
                link without a parent.
            gravity (Any, optional): 6D gravity vector.
            f_opts (dict[str, Any] | None, optional): Options of the ``cs.Function`` objects.
            symbolic_type (type, optional): Symbols used to build them: ``cs.SX`` or ``cs.MX``.
            transform (bool | list | None, optional): ``Function.transform`` pipeline applied
                to them. ``True`` selects the default one, ``None`` only for ``cs.MX``.
        """
        super().__init__(
            build_model_factory(urdfstring, SpatialMath()),
            joints_name_list,
            root_link,
            gravity,
            f_opts,
            symbolic_type,
            transform,
        )


def _check_symbolic_type(symbolic_type: type) -> type[cs.SX] | type[cs.MX]:
    if symbolic_type not in (cs.SX, cs.MX):
        raise ValueError(
            f"symbolic_type must be casadi.SX or casadi.MX, got {symbolic_type!r}"
        )
    return symbolic_type
