from enum import IntEnum, auto


class Representations(IntEnum):
    """Velocity representation for floating-base and frame spatial quantities."""

    BODY_FIXED_REPRESENTATION = auto()
    MIXED_REPRESENTATION = auto()
    INERTIAL_FIXED_REPRESENTATION = auto()
