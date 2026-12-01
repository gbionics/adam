# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import casadi as cs

from adam.casadi.casadi_like import CasadiOps
from adam.core.constants import Representations
from adam.core.kindyn import DEFAULT_GRAVITY, KinDynBase


def default_f_opts() -> dict[str, Any]:
    """Return a fresh copy of the default CasADi ``cs.Function`` options."""
    return {"jit": False, "jit_options": {"flags": "-Ofast"}, "cse": True}


def build_casadi_function(
    name: str,
    method: Callable[..., cs.SX],
    input_names: Sequence[str],
    n_dof: int,
    f_opts: dict[str, Any],
    *,
    extra_inputs: Sequence[cs.SX] = (),
) -> cs.Function:
    """Wrap ``method`` in a ``cs.Function`` over explicit SX state symbols."""
    shapes: dict[str, tuple[int, int]] = {
        "H": (4, 4),
        "s": (n_dof, 1),
        "v_b": (6, 1),
        "s_dot": (n_dof, 1),
        "tau": (n_dof, 1),
    }
    try:
        symbols = [cs.SX.sym(inp, *shapes[inp]) for inp in input_names]
    except KeyError as exc:
        raise ValueError(
            f"Unknown symbolic input {exc.args[0]!r}; expected one of {tuple(shapes)}"
        ) from None
    return cs.Function(name, [*symbols, *extra_inputs], [method(*symbols)], f_opts)


class KinDynComputations(KinDynBase):
    """Robot kinematics and dynamics using CasADi for Floating Base systems.

    The methods take ``cs.SX``, ``cs.MX``, or numeric inputs and return ``cs.MX`` for
    ``MX`` inputs and ``cs.SX`` otherwise. The ``*_fun()`` methods wrap them in a
    ``cs.Function`` over ``SX`` symbols (which also evaluates on ``MX``). Functions built
    by ``*_fun()`` capture the current floating base and frame velocity representation
    (unless overridden via ``representation``) at build time; subsequent calls to
    :meth:`set_root_link` or :meth:`set_frame_velocity_representation` do not affect
    already-built functions.
    """

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
        gravity: Sequence[float] | Any = DEFAULT_GRAVITY,
        f_opts: dict[str, Any] | None = None,
    ) -> None:
        """
        Args:
            urdfstring: path/string of a URDF, a MuJoCo MjModel, or a USD stage/dict.
                NOTE: The parameter name `urdfstring` is deprecated and will be renamed to `model` in a future release.
            joints_name_list (list[str], optional): list of the actuated joints.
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
        self.f_opts = default_f_opts() if f_opts is None else f_opts

    def _function(
        self, name: str, method: Callable[..., cs.SX], *inputs: str
    ) -> cs.Function:
        return build_casadi_function(name, method, inputs, self.NDoF, self.f_opts)

    def mass_matrix_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Mass Matrix function computed with the CRBA: ``f(H, s) -> M``."""
        return self._function(
            "M", partial(self.mass_matrix, representation=representation), "H", "s"
        )

    def centroidal_momentum_matrix_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Centroidal Momentum Matrix function: ``f(H, s) -> Jcm``."""
        return self._function(
            "Jcm",
            partial(self.centroidal_momentum_matrix, representation=representation),
            "H",
            "s",
        )

    def forward_kinematics_fun(self, frame: str) -> cs.Function:
        """Returns the forward kinematics function of ``frame``: ``f(H, s) -> H_frame``."""
        return self._function("H", partial(self.forward_kinematics, frame), "H", "s")

    def jacobian_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian function of ``frame``: ``f(H, s) -> J_tot``."""
        return self._function(
            "J_tot",
            partial(self.jacobian, frame, representation=representation),
            "H",
            "s",
        )

    def relative_jacobian_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian function between the root link and ``frame``: ``f(s) -> J``."""
        return self._function(
            "J",
            partial(self.relative_jacobian, frame, representation=representation),
            "s",
        )

    def jacobian_dot_fun(
        self, frame: str, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Jacobian derivative function of ``frame``: ``f(H, s, v_b, s_dot) -> J_dot``."""
        return self._function(
            "J_dot",
            partial(self.jacobian_dot, frame, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def CoM_position_fun(self) -> cs.Function:
        """Returns the CoM position function: ``f(H, s) -> CoM_pos``."""
        return self._function("CoM_pos", self.CoM_position, "H", "s")

    def CoM_jacobian_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the CoM Jacobian function: ``f(H, s) -> J_com``."""
        return self._function(
            "J_com",
            partial(self.CoM_jacobian, representation=representation),
            "H",
            "s",
        )

    def bias_force_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the bias force function: ``f(H, s, v_b, s_dot) -> h``."""
        return self._function(
            "h",
            partial(self.bias_force, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def coriolis_term_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the Coriolis term function: ``f(H, s, v_b, s_dot) -> C``."""
        return self._function(
            "C",
            partial(self.coriolis_term, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
        )

    def gravity_term_fun(
        self, representation: Representations | None = None
    ) -> cs.Function:
        """Returns the gravity term function: ``f(H, s) -> G``."""
        return self._function(
            "G",
            partial(self.gravity_term, representation=representation),
            "H",
            "s",
        )

    def aba_fun(self, representation: Representations | None = None) -> cs.Function:
        """Returns the forward dynamics (ABA) function: ``f(H, s, v_b, s_dot, tau) -> qdd``."""
        return self._function(
            "qdd",
            partial(self.aba, representation=representation),
            "H",
            "s",
            "v_b",
            "s_dot",
            "tau",
        )
