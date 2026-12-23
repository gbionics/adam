"""The gradients of the PyTorch backend against finite differences."""

import icub_models
import numpy as np
import pytest
import torch
from conftest import (
    KINDYN_METHODS,
    REDUCED_JOINTS,
    VELOCITY_REPRESENTATIONS,
    get_robot_model_path,
)
from scipy.spatial.transform import Rotation
from torch.autograd import gradcheck, gradgradcheck

from adam.parametric.pytorch import KinDynComputationsParametric
from adam.pytorch import KinDynComputations

TOLERANCES = {"atol": 1e-5, "rtol": 1e-4}


@pytest.fixture(scope="module")
def kin_dyn():
    return KinDynComputations(
        str(icub_models.get_model_file("iCubGazeboV2_5")),
        REDUCED_JOINTS,
        device="cpu",
        dtype=torch.float64,
    )


def _inputs(zero_state=False):
    rng = np.random.default_rng(0)
    batch, n = 2, len(REDUCED_JOINTS)
    H = np.tile(np.eye(4), (batch, 1, 1))
    H[:, :3, :3] = Rotation.random(batch, random_state=0).as_matrix()
    H[:, :3, 3] = rng.normal(size=(batch, 3))
    scale = 0.0 if zero_state else 1.0
    vectors = [scale * rng.normal(size=(batch, size)) for size in (n, 6, n, n)]
    return [torch.tensor(x, requires_grad=True) for x in (H, *vectors)]


@pytest.mark.parametrize("representation", VELOCITY_REPRESENTATIONS, ids=str)
@pytest.mark.parametrize(
    "zero_state", [False, True], ids=["random_state", "zero_state"]
)
@pytest.mark.parametrize("name", KINDYN_METHODS)
def test_gradients(kin_dyn, name, zero_state, representation):
    kin_dyn.set_frame_velocity_representation(representation)

    def method(*inputs):
        return KINDYN_METHODS[name](kin_dyn, *inputs)

    inputs = _inputs(zero_state)
    assert gradcheck(method, inputs, **TOLERANCES)
    assert gradgradcheck(method, inputs, fast_mode=True, **TOLERANCES)


@pytest.mark.parametrize("name", KINDYN_METHODS)
def test_parametric_gradients(name):
    kin_dyn = KinDynComputationsParametric(
        get_robot_model_path("StickBot"),
        REDUCED_JOINTS,
        ["chest", "l_upper_leg"],
        device="cpu",
        dtype=torch.float64,
    )
    inputs = [x[0].detach() for x in _inputs()]

    def method(length_multiplier, scaled_densities):
        # Finite differences need densities of order one.
        parameters = (length_multiplier, 1e3 * scaled_densities)
        return KINDYN_METHODS[name](kin_dyn._at(*parameters), *inputs)

    parameters = [
        torch.tensor(x, dtype=torch.float64, requires_grad=True)
        for x in ([1.1, 0.9], [0.6, 0.5])
    ]
    assert gradcheck(method, parameters, **TOLERANCES)
