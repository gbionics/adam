# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

from adam.core.kindyn import DEFAULT_GRAVITY
from adam.jax.jax_like import SpatialMath
from adam.parametric.computations_base import KinDynParametricBase


class KinDynComputationsParametric(KinDynParametricBase):
    """Parametric kinematics and dynamics using JAX for Floating Base systems."""

    def __init__(
        self,
        urdfstring: str,
        joints_name_list: list,
        links_name_list: list,
        root_link: str = None,
        gravity=DEFAULT_GRAVITY,
    ) -> None:
        """
        Args:
            urdfstring (str): either path or string of the urdf
            joints_name_list (list): list of the actuated joints
            links_name_list (list): list of parametric links
            root_link (str, optional): Deprecated. The root link is automatically chosen as the link with no parent in the URDF. Defaults to None.
        """
        super().__init__(
            urdfstring=urdfstring,
            joints_name_list=joints_name_list,
            links_name_list=links_name_list,
            math=SpatialMath(),
            root_link=root_link,
            gravity=gravity,
        )

    def forward_kinematics_fun(self, frame, length_multiplier, densities):
        return lambda T, joint_positions: self.forward_kinematics(
            frame, T, joint_positions, length_multiplier, densities
        )
