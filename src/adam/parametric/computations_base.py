# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from __future__ import annotations

from typing import Any
import warnings

import numpy as np

from adam.core.constants import Representations
from adam.core.kindyn import DEFAULT_GRAVITY
from adam.core.rbd_algorithms import RBDAlgorithms
from adam.core.spatial_math import SpatialMath
from adam.model import Model
from adam.model.model import _joint_origin
from adam.parametric.model import (
    ParametricJoint,
    ParametricLink,
    URDFParametricModelFactory,
)


class KinDynParametricBase:
    """Backend-agnostic parametric kinematics and dynamics w.r.t. link lengths and densities."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list,
        links_name_list: list,
        math: SpatialMath,
        root_link: str | None = None,
        gravity=DEFAULT_GRAVITY,
    ) -> None:
        self.urdfstring = urdfstring
        self.joints_name_list = joints_name_list
        self.links_name_list = links_name_list
        self.math = math
        self.g = math.ops.asarray(gravity)
        if root_link is not None:
            warnings.warn(
                "The root_link argument is not used. The root link is automatically chosen as the link with no parent in the URDF",
                DeprecationWarning,
                stacklevel=3,
            )

        urdf_desc, resource_roots = URDFParametricModelFactory._parse_urdf(urdfstring)
        self._urdf_links = {link.name: link for link in urdf_desc.links}
        self._urdf_joints = {joint.name: joint for joint in urdf_desc.joints}

        n_param = len(links_name_list)
        nominal_factory = URDFParametricModelFactory(
            path=urdfstring,
            math=math,
            links_name_list=links_name_list,
            length_multiplier=[1.0] * n_param,
            densities=[1.0] * n_param,
            urdf_desc=urdf_desc,
            resource_roots=resource_roots,
            build_visuals=False,
        )
        model = Model.build(factory=nominal_factory, joints_name_list=joints_name_list)
        self.rbdalgos = RBDAlgorithms(model=model, ops=math.ops)
        self.NDoF = model.NDoF
        self._original_densities = [
            model.links[name].original_density for name in links_name_list
        ]

        # Cache static node arrays once so per-call queries only re-evaluate the parametric subset.
        ops = math.ops
        data = self.rbdalgos._data
        n_nodes = len(data.names)
        self._eye4 = ops.const(np.eye(4))
        self._base_origins = [data.origin[i] for i in range(n_nodes)]
        self._base_inertias = [data.inertia[i] for i in range(n_nodes)]
        self._base_masses = [data.mass[i] for i in range(n_nodes)]
        self._base_coms = [data.com[i] for i in range(n_nodes)]

        param_links = set(links_name_list)
        graph = model.tree.graph
        self._param_link_nodes = [
            (i, name) for i, name in enumerate(data.names) if name in param_links
        ]
        self._param_joint_nodes = [
            (i, graph[name].parent_arc.name, graph[name].parent_arc.parent)
            for i, name in enumerate(data.names)
            if graph[name].parent_arc is not None
            and graph[name].parent_arc.parent in param_links
        ]

        # Fixed-joint chains for attached frames whose offset depends on a parametric link.
        index = {name: i for i, name in enumerate(data.names)}
        fixed_joint_of = {
            j.child: j
            for j in model.joints.values()
            if j.child in model.frames and j.type == "fixed"
        }
        self._param_frame_chains: dict[str, list[tuple[bool, str, Any]]] = {}
        for frame in {*model.links, *model.frames}:
            fixed_chain = []
            current = frame
            while current not in index and current in fixed_joint_of:
                joint = fixed_joint_of[current]
                fixed_chain.append(joint)
                current = joint.parent
            if current in index and any(j.parent in param_links for j in fixed_chain):
                chain_entries = []
                for j in fixed_chain:
                    if j.parent in param_links:
                        chain_entries.append((True, j.name, j.parent))
                    else:
                        chain_entries.append(
                            (False, j.name, ops.asarray(_joint_origin(j)))
                        )
                self._param_frame_chains[frame] = chain_entries

    def _algorithms(self, length_multiplier, densities) -> RBDAlgorithms:
        ops = self.math.ops
        param_links = {
            name: ParametricLink(
                self._urdf_links[name],
                self.math,
                length_multiplier[i],
                densities[i],
                build_visuals=False,
            )
            for i, name in enumerate(self.links_name_list)
        }
        param_joints: dict[str, Any] = {}

        def joint_origin(joint_name: str, parent_name: str):
            origin = param_joints.get(joint_name)
            if origin is None:
                joint = ParametricJoint(
                    self._urdf_joints[joint_name], self.math, param_links[parent_name]
                )
                origin = ops.asarray(_joint_origin(joint))
                param_joints[joint_name] = origin
            return origin

        if self._param_joint_nodes:
            origins = list(self._base_origins)
            for node_idx, joint_name, parent_name in self._param_joint_nodes:
                origins[node_idx] = joint_origin(joint_name, parent_name)
            origin = ops.stack(origins)
        else:
            origin = self.rbdalgos._data.origin

        if self._param_link_nodes:
            inertias = list(self._base_inertias)
            masses = list(self._base_masses)
            coms = list(self._base_coms)
            for node_idx, name in self._param_link_nodes:
                link = param_links[name]
                inertias[node_idx] = ops.asarray(link.spatial_inertia())
                masses[node_idx] = ops.asarray(link.inertial.mass).reshape(())
                coms[node_idx] = ops.asarray(link.inertial.origin.xyz)
            inertia = ops.stack(inertias)
            mass = ops.stack(masses)
            com = ops.stack(coms)
        else:
            inertia = self.rbdalgos._data.inertia
            mass = self.rbdalgos._data.mass
            com = self.rbdalgos._data.com

        frame_offsets = None
        if self._param_frame_chains:
            frame_offsets = {}
            for frame_name, chain in self._param_frame_chains.items():
                offset = self._eye4
                for is_param, joint_name, parent_or_origin in chain:
                    joint_h = (
                        joint_origin(joint_name, parent_or_origin)
                        if is_param
                        else parent_or_origin
                    )
                    offset = ops.matmul(joint_h, offset)
                frame_offsets[frame_name] = offset

        return self.rbdalgos.with_parameters(
            origin=origin,
            inertia=inertia,
            mass=mass,
            com=com,
            frame_offsets=frame_offsets,
        )

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames."""
        self.rbdalgos.set_frame_velocity_representation(representation)

    def mass_matrix(
        self, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the Mass Matrix computed with the CRBA."""
        return self._algorithms(length_multiplier, densities).mass_matrix(
            base_transform, joint_positions
        )

    def centroidal_momentum_matrix(
        self, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the Centroidal Momentum Matrix computed with the CRBA."""
        return self._algorithms(
            length_multiplier, densities
        ).centroidal_momentum_matrix(base_transform, joint_positions)

    def forward_kinematics(
        self, frame: str, base_transform, joint_positions, length_multiplier, densities
    ):
        """Computes the forward kinematics relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).forward_kinematics(
            frame, base_transform, joint_positions
        )

    def jacobian(
        self, frame: str, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the Jacobian relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).jacobian(
            frame, base_transform, joint_positions
        )

    def relative_jacobian(
        self, frame: str, joint_positions, length_multiplier, densities
    ):
        """Returns the Jacobian between the root link and a specified frame."""
        return self._algorithms(length_multiplier, densities).relative_jacobian(
            frame, joint_positions
        )

    def jacobian_dot(
        self,
        frame: str,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        length_multiplier,
        densities,
    ):
        """Returns the Jacobian derivative relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).jacobian_dot(
            frame, base_transform, joint_positions, base_velocity, joint_velocities
        )

    def CoM_position(
        self, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the CoM position."""
        return self._algorithms(length_multiplier, densities).CoM_position(
            base_transform, joint_positions
        )

    def bias_force(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        length_multiplier,
        densities,
    ):
        """Returns the bias force of the floating-base dynamics equation."""
        return self._algorithms(length_multiplier, densities).rnea(
            base_transform, joint_positions, base_velocity, joint_velocities, self.g
        )

    def coriolis_term(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        length_multiplier,
        densities,
    ):
        """Returns the Coriolis term of the floating-base dynamics equation."""
        algos = self._algorithms(length_multiplier, densities)
        return algos.rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self.math.ops.zeros((6,)),
        )

    def gravity_term(
        self, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the gravity term of the floating-base dynamics equation."""
        algos = self._algorithms(length_multiplier, densities)
        return algos.rnea(
            base_transform,
            joint_positions,
            self.math.ops.zeros((6,)),
            self.math.ops.zeros((self.NDoF,)),
            self.g,
        )

    def get_total_mass(self, length_multiplier, densities):
        """Returns the total mass of the robot."""
        return self._algorithms(length_multiplier, densities).get_total_mass()

    def get_original_densities(self) -> list[float]:
        """Returns the original densities of the parametric links."""
        return list(self._original_densities)
