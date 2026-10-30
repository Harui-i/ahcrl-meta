from pathlib import Path

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072.encoder import ACTIONS_PER_SOURCE, MAX_BOARD_SIZE
from ahcrl.contests.ahc072.train_supervised import _action_mask
from ahcrl.envs import RustVecEnv, cargo_server_command

ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "contests" / "ahc-072" / "rl-tools" / "Cargo.toml"


def create_env(board_size: int) -> RustVecEnv:
    return RustVecEnv(
        cargo_server_command(MANIFEST),
        1,
        config={"fixed_n": board_size},
        workers=1,
        seed_start=1,
        cwd=ROOT,
    )


def observation_action_mask(env: RustVecEnv) -> np.ndarray:
    # The supervised policy derives legality directly from the padded board,
    # independently of the Rust environment's action IDs.
    floor = torch.from_numpy(env.obs["floor"].copy())
    stacks = torch.from_numpy(env.obs["stacks"].copy())
    return _action_mask(floor, stacks).numpy()


@pytest.mark.parametrize("board_size", [12, 16, 20])
def test_action_mask_matches_padded_observation_coordinates(board_size: int) -> None:
    with create_env(board_size) as env:
        np.testing.assert_array_equal(
            env.obs["action_mask"].astype(np.bool_),
            observation_action_mask(env),
            err_msg=f"N={board_size}: action sources must use row * 20 + col",
        )


@pytest.mark.parametrize("board_size", [12, 16, 20])
def test_step_uses_padded_source_coordinates(board_size: int) -> None:
    with create_env(board_size) as env:
        legal_actions = np.flatnonzero(observation_action_mask(env)[0])
        # The first four parameters retain zero slimes and jump one cell.
        # Use a source near the bottom of the board to expose a row-stride error.
        empty_source_actions = legal_actions[legal_actions % ACTIONS_PER_SOURCE < 4]
        assert empty_source_actions.size > 0
        action = int(empty_source_actions[-1])
        source = action // ACTIONS_PER_SOURCE
        row, col = divmod(source, MAX_BOARD_SIZE)
        assert env.obs["stacks"][0, :, row, col].any()

        result = env.step(np.asarray([action], dtype=np.uint32))

        assert not result.obs["stacks"][0, :, row, col].any(), (
            f"N={board_size}: action must empty its padded source ({row}, {col})"
        )
