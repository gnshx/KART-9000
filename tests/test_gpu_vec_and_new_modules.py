from __future__ import annotations

import importlib.util

import numpy as np
import pytest


def test_gpu_vec_env_if_torch_available():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch not installed locally")
    import torch

    from environments.gpu_vec_env import GPUVecKartEnv, scripted_guided_actions

    env = GPUVecKartEnv(num_envs=16, num_agents=2, max_steps=50, use_lidar=True, device="cpu", seed=1)
    obs = env.reset()
    assert obs.shape == (16, 2, 24)
    # Lidar rays must be normalized in [0, 1]
    assert float(obs[:, :, 16:].min()) >= 0.0
    assert float(obs[:, :, 16:].max()) <= 1.0

    for _ in range(10):
        a0 = scripted_guided_actions(env, obs, 0)
        a1 = torch.randint(0, 18, (16,))
        obs, rew, done, info = env.step(torch.stack([a0, a1], dim=-1))
        assert obs.shape == (16, 2, 24)
        assert rew.shape == (16, 2)
        assert done.shape == (16,)


def test_optical_flow_labeler_if_cv2_available():
    if importlib.util.find_spec("cv2") is None:
        pytest.skip("cv2 not installed locally")
    from scripts.label_video_actions import infer_transition_action

    # Create textured image shifted right (+fx -> steer left=0)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (96, 160), dtype=np.uint8)
    shifted = np.roll(base, shift=4, axis=1)
    rec = infer_transition_action(base, shifted, [])
    assert rec["steer"] in (0, 1, 2)
    assert rec["throttle"] in (0, 1, 2)
    assert rec["fire"] in (0, 1)
    assert 0.0 <= rec["confidence"] <= 1.0
