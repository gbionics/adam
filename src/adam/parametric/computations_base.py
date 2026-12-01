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
from adam.parametric.model import (
    ParametricJoint,
    ParametricLink,
    URDFParametricModelFactory,
)


class KinDynParametricBase:
    """Backend-agnostic parametric kinematics and dynamics w.r.t. link lengths and densities.

    Methods that depend on the frame velocity representation take an optional
    ``representation`` argument that defaults to the one set with
    :meth:`set_frame_velocity_representation`.
    """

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

        urdf_desc, resource_roots = URDFParametricModelFactory.parse_urdf(urdfstring)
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
        self._model = model
        self.rbdalgos = RBDAlgorithms(model.to_model_data(math.ops), math.ops)
        self.NDoF = model.NDoF
        self._original_densities = [
            model.links[name].original_density for name in links_name_list
        ]
        self._cache_parametric_layout(model, set(links_name_list))

    def _cache_parametric_layout(self, model: Model, param_links: set[str]) -> None:
        """Locate once the nodes, joints and frames that depend on the parametric links.

        Per-call queries then rebuild only these entries and reuse the nominal ones.
        """
        ops = self.math.ops
        data = self.rbdalgos.model_data
        graph = model.tree.graph
        self._eye4 = ops.const(np.eye(4))
        self._nominal_origins = list(data.origin)
        self._nominal_inertias = list(data.inertia)
        self._nominal_masses = list(data.mass)
        self._nominal_coms = list(data.com)

        self._param_link_of_node = {
            node: name for node, name in enumerate(data.names) if name in param_links
        }
        self._param_joint_of_node = {
            node: arc.name
            for node, name in enumerate(data.names)
            if (arc := graph[name].parent_arc) is not None and arc.parent in param_links
        }

        # Attached frames whose fixed-joint chain (frame to tree node) crosses a parametric link.
        param_frames = {
            frame: attachment.fixed_joints
            for frame, attachment in data.frames.items()
            if any(joint.parent in param_links for joint in attachment.fixed_joints)
        }
        self._param_frame_chains = {
            frame: tuple(joint.name for joint in joints)
            for frame, joints in param_frames.items()
        }
        chain_joints = [joint for joints in param_frames.values() for joint in joints]
        self._static_chain_origins = {
            joint.name: ops.asarray(joint.origin_transform())
            for joint in chain_joints
            if joint.parent not in param_links
        }

        tree_joints = [graph[name].parent_arc for name in data.names]
        self._param_joint_parent = {
            joint.name: joint.parent
            for joint in tree_joints + chain_joints
            if joint is not None and joint.parent in param_links
        }

    def _algorithms(self, length_multiplier, densities) -> RBDAlgorithms:
        links = self._parametric_links(length_multiplier, densities)
        joint_origins = self._parametric_joint_origins(links)
        inertia, mass, com = self._stacked_inertials(links)
        return self.rbdalgos.with_parameters(
            origin=self._stacked_joint_origins(joint_origins),
            inertia=inertia,
            mass=mass,
            com=com,
            frame_offsets=self._frame_offsets(joint_origins),
        )

    def _parametric_links(
        self, length_multiplier, densities
    ) -> dict[str, ParametricLink]:
        return {
            name: ParametricLink(
                self._urdf_links[name],
                self.math,
                length_multiplier[i],
                densities[i],
                build_visuals=False,
            )
            for i, name in enumerate(self.links_name_list)
        }

    def _parametric_joint_origins(
        self, links: dict[str, ParametricLink]
    ) -> dict[str, Any]:
        """Origin transforms of the joints whose parent link is parametric."""
        return {
            name: self.math.ops.asarray(
                ParametricJoint(
                    self._urdf_joints[name], self.math, links[parent]
                ).origin_transform()
            )
            for name, parent in self._param_joint_parent.items()
        }

    def _stacked_joint_origins(self, joint_origins: dict[str, Any]):
        if not self._param_joint_of_node:
            return self.rbdalgos.model_data.origin
        origins = list(self._nominal_origins)
        for node, joint_name in self._param_joint_of_node.items():
            origins[node] = joint_origins[joint_name]
        return self.math.ops.stack(origins)

    def _stacked_inertials(self, links: dict[str, ParametricLink]):
        """Per-node ``(spatial inertia, mass, CoM)`` arrays with the parametric links updated."""
        if not self._param_link_of_node:
            data = self.rbdalgos.model_data
            return data.inertia, data.mass, data.com
        ops = self.math.ops
        inertias = list(self._nominal_inertias)
        masses = list(self._nominal_masses)
        coms = list(self._nominal_coms)
        for node, name in self._param_link_of_node.items():
            link = links[name]
            inertias[node] = ops.asarray(link.spatial_inertia())
            masses[node] = ops.asarray(link.inertial.mass).reshape(())
            coms[node] = ops.asarray(link.inertial.origin.xyz)
        return ops.stack(inertias), ops.stack(masses), ops.stack(coms)

    def _frame_offsets(self, joint_origins: dict[str, Any]) -> dict[str, Any] | None:
        """Node-to-frame offsets of the attached frames that depend on parametric links."""
        if not self._param_frame_chains:
            return None
        origins = {**self._static_chain_origins, **joint_origins}
        offsets = {}
        for frame, chain in self._param_frame_chains.items():
            offset = self._eye4
            for joint_name in chain:
                offset = self.math.ops.matmul(origins[joint_name], offset)
            offsets[frame] = offset
        return offsets

    @property
    def model(self) -> Model:
        return self._model

    def set_frame_velocity_representation(
        self, representation: Representations
    ) -> None:
        """Sets the representation of the velocity of the frames."""
        self.rbdalgos.set_frame_velocity_representation(representation)

    def mass_matrix(
        self,
        base_transform,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the Mass Matrix computed with the CRBA."""
        return self._algorithms(length_multiplier, densities).mass_matrix(
            base_transform, joint_positions, representation
        )

    def centroidal_momentum_matrix(
        self,
        base_transform,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the Centroidal Momentum Matrix computed with the CRBA."""
        return self._algorithms(
            length_multiplier, densities
        ).centroidal_momentum_matrix(base_transform, joint_positions, representation)

    def forward_kinematics(
        self, frame: str, base_transform, joint_positions, length_multiplier, densities
    ):
        """Computes the forward kinematics relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).forward_kinematics(
            frame, base_transform, joint_positions
        )

    def link_poses(
        self, base_transform, joint_positions, length_multiplier, densities
    ) -> dict:
        """Return root-to-link transforms for the whole model."""
        return self._algorithms(length_multiplier, densities).link_poses(
            base_transform, joint_positions
        )

    def jacobian(
        self,
        frame: str,
        base_transform,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the Jacobian relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).jacobian(
            frame, base_transform, joint_positions, representation
        )

    def relative_jacobian(
        self,
        frame: str,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the Jacobian between the root link and a specified frame."""
        return self._algorithms(length_multiplier, densities).relative_jacobian(
            frame, joint_positions, representation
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
        representation: Representations | None = None,
    ):
        """Returns the Jacobian derivative relative to the specified frame."""
        return self._algorithms(length_multiplier, densities).jacobian_dot(
            frame,
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            representation,
        )

    def CoM_position(
        self, base_transform, joint_positions, length_multiplier, densities
    ):
        """Returns the CoM position."""
        return self._algorithms(length_multiplier, densities).CoM_position(
            base_transform, joint_positions
        )

    def CoM_jacobian(
        self,
        base_transform,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the CoM Jacobian."""
        return self._algorithms(length_multiplier, densities).CoM_jacobian(
            base_transform, joint_positions, representation
        )

    def bias_force(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the bias force of the floating-base dynamics equation."""
        return self._algorithms(length_multiplier, densities).rnea(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            self.g,
            representation,
        )

    def coriolis_term(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the Coriolis term of the floating-base dynamics equation."""
        return self._algorithms(length_multiplier, densities).coriolis_term(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            representation,
        )

    def gravity_term(
        self,
        base_transform,
        joint_positions,
        length_multiplier,
        densities,
        representation: Representations | None = None,
    ):
        """Returns the gravity term of the floating-base dynamics equation."""
        return self._algorithms(length_multiplier, densities).gravity_term(
            base_transform, joint_positions, self.g, representation
        )

    def aba(
        self,
        base_transform,
        joint_positions,
        base_velocity,
        joint_velocities,
        joint_torques,
        length_multiplier,
        densities,
        external_wrenches: dict | None = None,
        representation: Representations | None = None,
        check_singular: bool | None = None,
    ):
        """Featherstone Articulated-Body Algorithm (floating base, O(n))."""
        return self._algorithms(length_multiplier, densities).aba(
            base_transform,
            joint_positions,
            base_velocity,
            joint_velocities,
            joint_torques,
            self.g,
            external_wrenches=external_wrenches,
            representation=representation,
            check_singular=check_singular,
        )

    def get_total_mass(self, length_multiplier, densities):
        """Returns the total mass of the robot."""
        return self._algorithms(length_multiplier, densities).get_total_mass()

    def get_original_densities(self) -> list[float]:
        """Returns the original densities of the parametric links."""
        return list(self._original_densities)
