import abc
import dataclasses

from adam.core.spatial_math import SpatialMath
from adam.model.description import FixedJoint, Joint, Link


def partition_links_and_frames(
    links: list[Link], joints: list[Joint]
) -> tuple[list[Link], list[Link]]:
    """Split bodies into real links and massless fixed-joint leaf frames."""
    parents = {j.parent for j in joints}
    non_fixed_children = {j.child for j in joints if not isinstance(j, FixedJoint)}
    real_links: list[Link] = []
    frames: list[Link] = []
    for link in links:
        is_real = (
            float(link.inertial.mass) != 0.0
            or link.name in parents
            or link.name in non_fixed_children
        )
        (real_links if is_real else frames).append(link)
    return real_links, frames


@dataclasses.dataclass
class ModelFactory(abc.ABC):
    """Abstract factory producing links, frames, and joints for a robot model."""

    math: SpatialMath
    name: str

    @abc.abstractmethod
    def get_links(self) -> list[Link]:
        """Return the list of links in the model."""

    @abc.abstractmethod
    def get_frames(self) -> list[Link]:
        """Return the list of massless leaf frames in the model."""

    @abc.abstractmethod
    def get_joints(self) -> list[Joint]:
        """Return the list of joints in the model."""
