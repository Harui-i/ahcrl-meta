from pathlib import Path

import numpy as np
import torch

from ahcrl.contests.ahc061.encoder import (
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
        initial = env.obs["planes"].copy()
        assert initial.shape == (2, NUM_PLANES, 10, 10)
        assert initial.dtype == np.float16
        assert env.obs["mask"].shape == (2, 100)
        assert env.obs["mask"].dtype == np.bool_
        assert env.obs["critic_oracle"].shape == (2, *CRITIC_FEATURE_SHAPE)
        assert env.obs["critic_oracle"].dtype == np.float16
        actions = np.argmax(env.obs["mask"], axis=1).astype(np.uint32)
        result = env.step(actions)
        stepped = result.obs["planes"].copy()
        reset = env.reset_done(np.asarray([False, True]), seed_start=100)["planes"].copy()
        np.testing.assert_array_equal(reset[0], stepped[0])
        with create_env(seed_start=101) as expected:
            np.testing.assert_array_equal(reset[1], expected.obs["planes"][0])


def test_seed_group_size_shares_inputs_within_group() -> None:
    with RustVecEnv(
        cargo_server_command(MANIFEST, release=False),
        4,
        config={"fixed_m": 4, "fixed_u": 3, "pf_particles": 2, "seed_group_size": 2},
        seed_start=10,
        seed_stride=1,
        cwd=ROOT,
    ) as env:
        planes = env.obs["planes"].copy()
        np.testing.assert_array_equal(planes[0], planes[1])
        np.testing.assert_array_equal(planes[2], planes[3])
        assert not np.array_equal(planes[0], planes[2])


def test_compact_obs_reconstructs_full_planes_bit_for_bit() -> None:
    with (
        RustVecEnv(
            cargo_server_command(MANIFEST, release=False),
            2,
            config={"fixed_m": 4, "fixed_u": 3, "pf_particles": 2, "compact_obs": False},
            seed_start=42,
            cwd=ROOT,
        ) as full_env,
        RustVecEnv(
            cargo_server_command(MANIFEST, release=False),
            2,
            config={"fixed_m": 4, "fixed_u": 3, "pf_particles": 2, "compact_obs": True},
            seed_start=42,
            cwd=ROOT,
        ) as compact_env,
    ):
        assert compact_env.obs["spatial_planes"].shape == (2, NUM_SPATIAL_PLANES, 10, 10)
        assert compact_env.obs["scalars"].shape == (2, NUM_SCALARS)
        for _ in range(3):
            expected = torch.from_numpy(full_env.obs["planes"].copy())
            reconstructed = reconstruct_planes(
                torch.from_numpy(compact_env.obs["spatial_planes"].copy()),
                torch.from_numpy(compact_env.obs["scalars"].copy()),
            )
            assert torch.equal(reconstructed, expected)
            spatial, scalars, coords = split_planes(expected)
            assert torch.equal(reconstruct_planes(spatial, scalars, static_coords=coords), expected)
            np.testing.assert_array_equal(compact_env.obs["mask"], full_env.obs["mask"])
            np.testing.assert_array_equal(
                compact_env.obs["critic_oracle"], full_env.obs["critic_oracle"]
            )
            actions = np.argmax(full_env.obs["mask"], axis=1).astype(np.uint32)
            full_env.step(actions)
            compact_env.step(actions)
