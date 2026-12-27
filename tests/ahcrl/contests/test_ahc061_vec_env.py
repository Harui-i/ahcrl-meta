from pathlib import Path

import numpy as np
import torch

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    CRITIC_FEATURE_SHAPE,
    NUM_PLANES,
    NUM_SCALARS,
    NUM_SPATIAL_PLANES,
    reconstruct_planes,
    split_planes,
)
from ahcrl.envs import RustVecEnv, cargo_server_command

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "contests" / "ahc-061" / "rl-tools" / "Cargo.toml"


def create_env(num_envs: int = 1, *, seed_start: int = 0) -> RustVecEnv:
    return RustVecEnv(
        cargo_server_command(MANIFEST, release=False),
        num_envs,
        config={"fixed_m": 4, "fixed_u": 3, "pf_particles": 2},
        seed_start=seed_start,
        cwd=ROOT,
    )


def test_schema_step_and_partial_reset() -> None:
    with create_env(2) as env:
        spatial = env.obs["spatial_planes"].copy()
        scalars = env.obs["scalars"].copy()
        assert spatial.shape == (2, NUM_SPATIAL_PLANES, 10, 10)
        assert spatial.dtype == np.float16
        assert scalars.shape == (2, NUM_SCALARS)
        assert scalars.dtype == np.float16
        assert env.obs["mask"].shape == (2, 100)
        assert env.obs["mask"].dtype == np.bool_
        assert env.obs["critic_oracle"].shape == (2, *CRITIC_FEATURE_SHAPE)
        assert env.obs["critic_oracle"].dtype == np.float16
        actions = np.argmax(env.obs["mask"], axis=1).astype(np.uint32)
        result = env.step(actions)
        stepped = result.obs["spatial_planes"].copy()
        reset = env.reset_done(np.asarray([False, True]), seed_start=100)["spatial_planes"].copy()
        np.testing.assert_array_equal(reset[0], stepped[0])
        with create_env(seed_start=101) as expected:
            np.testing.assert_array_equal(reset[1], expected.obs["spatial_planes"][0])


def test_seed_group_size_shares_inputs_within_group() -> None:
    with RustVecEnv(
        cargo_server_command(MANIFEST, release=False),
        4,
        config={"fixed_m": 4, "fixed_u": 3, "pf_particles": 2, "seed_group_size": 2},
        seed_start=10,
        seed_stride=1,
        cwd=ROOT,
    ) as env:
        spatial = env.obs["spatial_planes"].copy()
        np.testing.assert_array_equal(spatial[0], spatial[1])
        np.testing.assert_array_equal(spatial[2], spatial[3])
        assert not np.array_equal(spatial[0], spatial[2])


def test_compact_obs_reconstruct_and_split_roundtrip() -> None:
    with create_env(2, seed_start=42) as env:
        for _ in range(3):
            spatial = torch.from_numpy(env.obs["spatial_planes"].copy())
            scalars = torch.from_numpy(env.obs["scalars"].copy())
            planes = reconstruct_planes(spatial, scalars)
            assert planes.shape == (2, NUM_PLANES, 10, 10)
            round_spatial, round_scalars, coords = split_planes(planes)
            assert torch.equal(round_spatial, spatial)
            assert torch.equal(round_scalars, scalars)
            assert torch.equal(
                reconstruct_planes(round_spatial, round_scalars, static_coords=coords), planes
            )
            actions = np.argmax(env.obs["mask"], axis=1).astype(np.uint32)
            env.step(actions)


def test_action_features_match_legal_mask_and_are_finite() -> None:
    with create_env(2, seed_start=7) as env:
        for _ in range(3):
            af = env.obs["action_features"].copy()
            mask = env.obs["mask"].reshape(2, 10, 10)
            assert af.shape == (2, ACTION_FEATURE_DIM, 10, 10)
            assert af.dtype == np.float16
            assert np.isfinite(af).all()
            # Illegal cells are strictly zero across all 17 channels.
            assert np.all(af.transpose(0, 2, 3, 1)[~mask] == 0.0)
            # Legal cells have exactly one active action-type flag in channels 4..9.
            type_sum = af[:, 4:9].astype(np.float32).sum(axis=1)
            np.testing.assert_allclose(type_sum[mask], 1.0, atol=1e-4)
            actions = np.argmax(env.obs["mask"], axis=1).astype(np.uint32)
            env.step(actions)
