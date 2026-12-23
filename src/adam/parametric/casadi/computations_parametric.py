# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

import warnings
from typing import Any

import casadi as cs

from adam.casadi.casadi_like import (
    DEFAULT_F_OPTS,
    CasadiSymbolicType,
    SpatialMath,
    TransformSpec,
    build_casadi_function,
    validate_symbolic_type,
)
from adam.core.constants import Representations
from adam.core.kindyn_base import DEFAULT_GRAVITY
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.model import Model
from adam.parametric.model import ParametricLink, URDFParametricModelFactory


class KinDynComputationsParametric:
    """Symbolic CasADi floating-base kinematics and dynamics parametric w.r.t. link lengths and densities."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list[str],
        links_name_list: list[str],
        root_link: str | None = None,
        gravity: Any = None,
        f_opts: dict[str, Any] | None = None,
        symbolic_type: CasadiSymbolicType = cs.SX,
        transform: TransformSpec = None,
    ) -> None:
        self._symbolic_type = validate_symbolic_type(symbolic_type)
        self._transform = transform
        self._math = SpatialMath(symbolic_type=self._symbolic_type)
        n_param_links = len(links_name_list)
        self.densities = self._symbolic_type.sym("densities", n_param_links)
        self.length_multiplier = self._symbolic_type.sym(
            "length_multiplier", n_param_links
        )
        self.links_name_list = links_name_list

        factory = URDFParametricModelFactory(
            path=urdfstring,
            math=self._math,
            links_name_list=links_name_list,
            length_multiplier=self._math.ops.as_vector(self.length_multiplier),
            densities=self._math.ops.as_vector(self.densities),
        )
        model = Model.build(factory=factory, joints_name_list=joints_name_list)
        self.rbdalgos = RBDAlgorithms(model=model, math=self._math)
        self.NDoF = self.rbdalgos.NDoF
        self.g = self._math.ops.as_vector(
            DEFAULT_GRAVITY if gravity is None else gravity
        )
        self._zero_gravity = self._math.zeros(6)
        self._zero_base_vel = self._math.zeros(6)
        self._zero_joint_vel = self._math.zeros(self.NDoF)
        self.f_opts = dict(DEFAULT_F_OPTS) if f_opts is None else dict(f_opts)
        if root_link is not None:
            warnings.warn(
                "The root_link argument is not used. The root link is automatically chosen as the link with no parent in the URDF",
                DeprecationWarning,
                stacklevel=2,
            )

    def _build_function(
        self, name: str, inputs: list[Any], outputs: list[Any]
    ) -> cs.Function:
        return build_casadi_function(
            name,
            inputs,
            outputs,
            f_opts=self.f_opts,
            symbolic_type=self._symbolic_type,
            transform=self._transform,
        )

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        self.rbdalgos.set_frame_velocity_representation(representation)

    def mass_matrix_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        M = self.rbdalgos.mass_matrix(T_b, s)
        return self._build_function(
            "M", [T_b, s, self.length_multiplier, self.densities], [M]
        )

    def centroidal_momentum_matrix_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        Jcm = self.rbdalgos.centroidal_momentum_matrix(T_b, s)
        return self._build_function(
            "Jcm", [T_b, s, self.length_multiplier, self.densities], [Jcm]
        )

    def forward_kinematics_fun(self, frame: str) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        T_fk = self.rbdalgos.forward_kinematics(frame, T_b, s)
        return self._build_function(
            "T_fk", [T_b, s, self.length_multiplier, self.densities], [T_fk]
        )

    def jacobian_fun(self, frame: str) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        J_tot = self.rbdalgos.jacobian(frame, T_b, s)
        return self._build_function(
            "J_tot", [T_b, s, self.length_multiplier, self.densities], [J_tot]
        )

    def relative_jacobian_fun(self, frame: str) -> cs.Function:
        sym = self._symbolic_type
        s = sym.sym("s", self.NDoF)
        J = self.rbdalgos.relative_jacobian(frame, s)
        return self._build_function(
            "J", [s, self.length_multiplier, self.densities], [J]
        )

    def jacobian_dot_fun(self, frame: str) -> cs.Function:
        sym = self._symbolic_type
        base_transform = sym.sym("H", 4, 4)
        joint_positions = sym.sym("s", self.NDoF)
        base_velocity = sym.sym("v_b", 6)
        joint_velocities = sym.sym("s_dot", self.NDoF)
        J_dot = self.rbdalgos.jacobian_dot(
            frame, base_transform, joint_positions, base_velocity, joint_velocities
        )
        return self._build_function(
            "J_dot",
            [
                base_transform,
                joint_positions,
                base_velocity,
                joint_velocities,
                self.length_multiplier,
                self.densities,
            ],
            [J_dot],
        )

    def CoM_position_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        com_pos = self.rbdalgos.CoM_position(T_b, s)
        return self._build_function(
            "CoM_pos", [T_b, s, self.length_multiplier, self.densities], [com_pos]
        )

    def CoM_jacobian_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        J_com = self.rbdalgos.CoM_jacobian(T_b, s)
        return self._build_function(
            "J_com", [T_b, s, self.length_multiplier, self.densities], [J_com]
        )

    def bias_force_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        s = sym.sym("s", self.NDoF)
        v_b = sym.sym("v_b", 6)
        s_dot = sym.sym("s_dot", self.NDoF)
        h = self.rbdalgos.rnea(T_b, s, v_b, s_dot, self.g)
        return self._build_function(
            "h", [T_b, s, v_b, s_dot, self.length_multiplier, self.densities], [h]
        )

    def coriolis_term_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        q = sym.sym("q", self.NDoF)
        v_b = sym.sym("v_b", 6)
        q_dot = sym.sym("q_dot", self.NDoF)
        C = self.rbdalgos.rnea(T_b, q, v_b, q_dot, self._zero_gravity)
        return self._build_function(
            "C", [T_b, q, v_b, q_dot, self.length_multiplier, self.densities], [C]
        )

    def gravity_term_fun(self) -> cs.Function:
        sym = self._symbolic_type
        T_b = sym.sym("T_b", 4, 4)
        q = sym.sym("q", self.NDoF)
        G = self.rbdalgos.rnea(
            T_b, q, self._zero_base_vel, self._zero_joint_vel, self.g
        )
        return self._build_function(
            "G", [T_b, q, self.length_multiplier, self.densities], [G]
        )

    def get_total_mass(self) -> cs.Function:
        m = self.rbdalgos.get_total_mass()
        return self._build_function("m", [self.length_multiplier, self.densities], [m])

    def get_original_densities(self) -> list[float]:
        densities = []
        model = self.rbdalgos.model
        for name in self.links_name_list:
            link = model.links[name]
            if not isinstance(link, ParametricLink):
                raise TypeError(
                    f"Expected link {name!r} to be a ParametricLink, got {type(link).__name__}"
                )
            densities.append(link.original_density)
        return densities
