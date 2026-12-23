"""The gradients of the JAX backend against finite differences."""

import icub_models
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import KINDYN_METHODS, REDUCED_JOINTS, VELOCITY_REPRESENTATIONS
from jax.test_util import check_grads
from scipy.spatial.transform import Rotation

from adam.jax import KinDynComputations

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def kin_dyn():
    urdf = str(icub_models.get_model_file("iCubGazeboV2_5"))
    return KinDynComputations(urdf, REDUCED_JOINTS)


@pytest.mark.parametrize("representation", VELOCITY_REPRESENTATIONS, ids=str)
@pytest.mark.parametrize("name", KINDYN_METHODS)
def test_gradients(kin_dyn, name, representation):
    kin_dyn.set_frame_velocity_representation(representation)
    rng = np.random.default_rng(0)
    n = len(REDUCED_JOINTS)
    H = np.eye(4)
    H[:3, :3] = Rotation.random(random_state=0).as_matrix()
    H[:3, 3] = rng.normal(size=3)
    vectors = [rng.normal(size=size) for size in (n, 6, n, n)]
    inputs = [jnp.asarray(x) for x in (H, *vectors)]

    # A new function for each case: jit would otherwise reuse the old representation.
    method = jax.jit(lambda *inputs: KINDYN_METHODS[name](kin_dyn, *inputs))
    check_grads(method, inputs, order=1, modes=("fwd", "rev"), atol=1e-5, rtol=1e-4)
