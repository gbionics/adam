# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any

import casadi as cs

from adam.casadi.casadi_like import (
    DEFAULT_F_OPTS,
    CasadiArray,
    CasadiSymbolicType,
    SpatialMath,
    TransformSpec,
    build_casadi_function,
    validate_symbolic_type,
)
from adam.core.kindyn_base import KinDynBase


class KinDynComputations(KinDynBase[CasadiArray]):
    """Floating-base kinematics and dynamics computations using CasADi 3.8.2+.

    Direct methods accept ``cs.DM``, ``cs.SX``, ``cs.MX``, or NumPy inputs via
    ``casadi.ArrayInterface`` and return native CasADi types. Symbolic ``*_fun()``
    methods build ``cs.Function`` objects using ``symbolic_type`` (``cs.SX`` by
    default, or ``cs.MX``) and optionally optimize graphs with ``Function.transform``.
    """

    def __init__(
        self,
        urdfstring: Any,
        joints_name_list: list[str] | None = None,
        root_link: str | None = None,
        gravity: Any = None,
        f_opts: dict[str, Any] | None = None,
        symbolic_type: CasadiSymbolicType = cs.SX,
        transform: TransformSpec = None,
    ) -> None:
        """Initialize CasADi kinematics and dynamics computations.

        Args:
            urdfstring (Any): Path/string of a URDF, a MuJoCo MjModel, or a USD description.
            joints_name_list (list[str] | None, optional): List of actuated joint names.
            root_link (str | None, optional): Link to use as floating base.
            gravity (Any, optional): 6D gravity vector. Defaults to standard Earth gravity.
            f_opts (dict[str, Any] | None, optional): CasADi ``Function`` options dictionary.
            symbolic_type (type, optional): Default symbolic expression type (``cs.SX`` or ``cs.MX``).
            transform (bool | list | None, optional): CasADi 3.8.2 ``Function.transform`` setting.
                ``None`` applies the default optimization pipeline for ``MX`` functions; ``True``
                applies it to both ``SX`` and ``MX``; ``False`` disables it; a ``list`` passes a
                custom transform pipeline.
        """
        self._symbolic_type = validate_symbolic_type(symbolic_type)
        self.f_opts = dict(DEFAULT_F_OPTS) if f_opts is None else dict(f_opts)
        self._transform = transform
        super().__init__(
            urdfstring=urdfstring,
            math=SpatialMath(symbolic_type=self._symbolic_type),
            joints_name_list=joints_name_list,
            root_link=root_link,
            gravity=gravity,
        )

    def _unwrap(self, value: Any) -> CasadiArray:
        return self._math.ops.to_casadi(value)

    def _resolve_sym(self, symbolic_type: type | None) -> CasadiSymbolicType:
        return (
            self._symbolic_type
            if symbolic_type is None
            else validate_symbolic_type(symbolic_type)
        )

    def _build_function(
        self,
        name: str,
        inputs: list[Any],
        outputs: list[Any],
        symbolic_type: CasadiSymbolicType,
    ) -> cs.Function:
        return build_casadi_function(
            name,
            inputs,
            outputs,
            f_opts=self.f_opts,
            symbolic_type=symbolic_type,
            transform=self._transform,
        )

    def _sym_config(self, sym: CasadiSymbolicType) -> tuple[Any, Any]:
        return sym.sym("H", 4, 4), sym.sym("s", self.NDoF)

    def _sym_state(self, sym: CasadiSymbolicType) -> tuple[Any, Any, Any, Any]:
        H, s = self._sym_config(sym)
        return H, s, sym.sym("v_b", 6), sym.sym("s_dot", self.NDoF)

    def set_root_link(self, root_link: str) -> None:
        """Changes the floating base of the robot model.

        Any ``cs.Function`` objects previously obtained from ``*_fun()`` methods
        are no longer valid and must be recomputed after calling this.
        """
        super().set_root_link(root_link)

    def mass_matrix_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Mass Matrix CasADi Function computed with CRBA."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function("M", [H, s], [self.mass_matrix(H, s)], sym)

    def centroidal_momentum_matrix_fun(
        self, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the Centroidal Momentum Matrix CasADi Function computed with CRBA."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function(
            "Jcm", [H, s], [self.centroidal_momentum_matrix(H, s)], sym
        )

    def forward_kinematics_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the forward kinematics CasADi Function relative to ``frame``."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function(
            "H", [H, s], [self.forward_kinematics(frame, H, s)], sym
        )

    def jacobian_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the floating-base Jacobian CasADi Function relative to ``frame``."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function("J_tot", [H, s], [self.jacobian(frame, H, s)], sym)

    def relative_jacobian_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the root-to-frame Jacobian CasADi Function."""
        sym = self._resolve_sym(symbolic_type)
        s = sym.sym("s", self.NDoF)
        return self._build_function("J", [s], [self.relative_jacobian(frame, s)], sym)

    def jacobian_dot_fun(
        self, frame: str, symbolic_type: type | None = None
    ) -> cs.Function:
        """Returns the Jacobian time-derivative CasADi Function relative to ``frame``."""
        sym = self._resolve_sym(symbolic_type)
        H, s, v_b, s_dot = self._sym_state(sym)
        J_dot = self.jacobian_dot(frame, H, s, v_b, s_dot)
        return self._build_function("J_dot", [H, s, v_b, s_dot], [J_dot], sym)

    def CoM_position_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Center of Mass position CasADi Function."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function("CoM_pos", [H, s], [self.CoM_position(H, s)], sym)

    def CoM_jacobian_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Center of Mass Jacobian CasADi Function."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function("J_com", [H, s], [self.CoM_jacobian(H, s)], sym)

    def bias_force_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the bias force CasADi Function via reduced RNEA."""
        sym = self._resolve_sym(symbolic_type)
        H, s, v_b, s_dot = self._sym_state(sym)
        h = self.bias_force(H, s, v_b, s_dot)
        return self._build_function("h", [H, s, v_b, s_dot], [h], sym)

    def coriolis_term_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Coriolis term CasADi Function via reduced RNEA."""
        sym = self._resolve_sym(symbolic_type)
        H, s, v_b, s_dot = self._sym_state(sym)
        C = self.coriolis_term(H, s, v_b, s_dot)
        return self._build_function("C", [H, s, v_b, s_dot], [C], sym)

    def gravity_term_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the gravity term CasADi Function via reduced RNEA."""
        sym = self._resolve_sym(symbolic_type)
        H, s = self._sym_config(sym)
        return self._build_function("G", [H, s], [self.gravity_term(H, s)], sym)

    def aba_fun(self, symbolic_type: type | None = None) -> cs.Function:
        """Returns the Articulated-Body Algorithm forward dynamics CasADi Function."""
        sym = self._resolve_sym(symbolic_type)
        H, s, v_b, s_dot = self._sym_state(sym)
        tau = sym.sym("tau", self.NDoF)
        qdd = self.aba(H, s, v_b, s_dot, tau, None)
        return self._build_function("qdd", [H, s, v_b, s_dot, tau], [qdd], sym)
