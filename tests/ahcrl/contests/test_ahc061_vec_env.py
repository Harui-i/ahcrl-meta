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


def test_action_features_match_legal_mask_and_are_finite() -> None:
    with RustVecEnv(
        cargo_server_command(MANIFEST, release=False),
        2,
        config={
            "fixed_m": 4,
            "fixed_u": 3,
            "pf_particles": 2,
            "compact_obs": True,
        },
        seed_start=7,
        cwd=ROOT,
    ) as env:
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


def test_pf_search_forks_without_exposing_real_opponent_parameters() -> None:
    with create_env() as env, create_env() as control:
        planes = env.obs["planes"].copy()
        oracle = env.obs["critic_oracle"].copy()
        action = env.obs["mask"].argmax(axis=1).astype(np.uint32)
        roots = env.begin_search()
        _, children = env.search_expand(np.repeat(roots, 2), np.repeat(action, 2))
        env.end_search()
        np.testing.assert_array_equal(env.obs["planes"], planes)
        np.testing.assert_array_equal(env.obs["critic_oracle"], oracle)
        np.testing.assert_array_equal(children.obs["planes"][0], children.obs["planes"][1])
        assert not np.array_equal(children.obs["critic_oracle"][:1], oracle)
        np.testing.assert_array_equal(
            env.step(action).obs["planes"], control.step(action).obs["planes"]
        )
