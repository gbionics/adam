# Copyright (C) Istituto Italiano di Tecnologia (IIT). All rights reserved.

import numpy as np
import numpy.typing as npt

from adam.core.spatial_math import SpatialMath as _SpatialMath


class SpatialMath(_SpatialMath[np.ndarray]):
    """Spatial algebra on NumPy arrays."""

    xp = np

    def __init__(self, dtype: npt.DTypeLike = np.float64) -> None:
        super().__init__(dtype)
