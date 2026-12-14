# SPDX-FileCopyrightText: Generative Bionics S.R.L.
# SPDX-License-Identifier: LicenseRef-GenerativeBionics-AllRightsReserved

import mujoco
import pytest
import torch

from adam.pytorch import KinDynComputations

_MIXED_MJCF = """
<mujoco><compiler angle="radian"/><worldbody>
  <body name="b0"><freejoint/><geom type="sphere" size="0.1"/>
    <body name="b1" pos="0.12 -0.05 0.3" euler="0.2 -0.3 0.4">
      <joint name="j_rev1" type="hinge" axis="0.3 0.4 0.8660254"/>
      <geom type="sphere" size="0.05"/>
      <body name="b2" pos="-0.1 0.2 0.15" euler="-0.1 0.25 -0.2">
        <joint name="j_pris" type="slide" axis="0.6 0.8 0.0"/>
        <geom type="sphere" size="0.05"/>
        <body name="b3" pos="0.05 0.07 -0.1" euler="0.3 0.1 -0.5">
          <geom type="sphere" size="0.05"/>
          <body name="b4" pos="0.2 -0.1 0.05" euler="-0.2 0.1 0.3">
            <joint name="j_rev2" type="hinge" axis="0 1 0"/>
            <geom type="sphere" size="0.05"/>
            <body name="b5" pos="0 0.1 0.2" euler="0.1 0.2 0.3">
              <joint name="j_unact" type="hinge" axis="1 0 0"/>
              <geom type="sphere" size="0.05"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </body>
</worldbody></mujoco>
"""


@pytest.mark.parametrize("root_link", [None, "b2", "b4"])
@pytest.mark.parametrize("batch_shape", [(), (4,), (2, 3)])
def test_vectorized_link_poses_values_and_gradcheck(root_link, batch_shape):
    mj_model = mujoco.MjModel.from_xml_string(_MIXED_MJCF)
    kd = KinDynComputations.from_mujoco_model(
        mj_model,
        joints_name_list=["j_rev1", "j_pris", "j_rev2"],
        root_link=root_link,
        device="cpu",
        dtype=torch.float64,
    )

    torch.manual_seed(0)
    H = torch.randn(*batch_shape, 4, 4, dtype=torch.float64)
    H[..., 3, :] = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    q = torch.randn(*batch_shape, kd.NDoF, dtype=torch.float64)

    poses = kd.link_poses(H, q)
    H_flat = H.reshape(-1, 4, 4)
    q_flat = q.reshape(-1, kd.NDoF)
    for idx in range(H_flat.shape[0]):
        ref = {
            name: val.array
            for name, val in kd.rbdalgos.link_poses(H_flat[idx], q_flat[idx]).items()
        }
        assert tuple(poses.keys()) == tuple(ref.keys())
        for name, ref_H in ref.items():
            assert torch.allclose(
                poses[name].reshape(-1, 4, 4)[idx], ref_H, atol=1e-12, rtol=1e-12
            )

    H_gc = H.clone().requires_grad_(True)
    q_gc = q.clone().requires_grad_(True)

    def _fn(H_in, q_in):
        out = kd.link_poses(H_in, q_in)
        return torch.stack(list(out.values()), dim=-3)

    assert torch.autograd.gradcheck(_fn, (H_gc, q_gc), eps=1e-6, atol=1e-6, rtol=1e-5)


def test_vectorized_link_poses_set_root_link_and_zero_dof():
    mj_model = mujoco.MjModel.from_xml_string(_MIXED_MJCF)
    kd = KinDynComputations.from_mujoco_model(
        mj_model,
        joints_name_list=["j_rev1", "j_pris", "j_rev2"],
        device="cpu",
        dtype=torch.float64,
    )
    kd.set_root_link("b4")
    H = torch.eye(4, dtype=torch.float64)
    q = torch.tensor([0.2, -0.3, 0.4], dtype=torch.float64)
    poses = kd.link_poses(H, q)
    ref = {k: v.array for k, v in kd.rbdalgos.link_poses(H, q).items()}
    assert tuple(poses.keys()) == tuple(ref.keys())
    for name in ref:
        assert torch.allclose(poses[name], ref[name], atol=1e-12, rtol=1e-12)

    single_xml = (
        '<mujoco><worldbody><body name="only"><freejoint/>'
        '<geom type="sphere" size="0.1"/></body></worldbody></mujoco>'
    )
    kd0 = KinDynComputations.from_mujoco_model(
        mujoco.MjModel.from_xml_string(single_xml),
        joints_name_list=[],
        device="cpu",
        dtype=torch.float64,
    )
    H0 = torch.eye(4, dtype=torch.float64, requires_grad=True)
    q0 = torch.empty(0, dtype=torch.float64, requires_grad=True)
    poses0 = kd0.link_poses(H0, q0)
    assert list(poses0.keys()) == ["only"]
    assert torch.allclose(poses0["only"], H0)
    poses0["only"].sum().backward()
    assert torch.allclose(H0.grad, torch.ones(4, 4, dtype=torch.float64))
