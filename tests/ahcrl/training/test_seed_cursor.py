import ast
import importlib
import inspect
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from jaxtyping import TypeCheckError

from ahcrl.training import (
    LoadedTrainingCheckpoint,
    TrainingProgress,
    TrainingSeedCursor,
    load_latest_training_checkpoint,
    save_training_checkpoint,
)
from ahcrl.training.seed_cursor import UINT64_MAX
from scripts.contest_init import starter_files


def checkpoint(extras: dict[str, Any], **config: int) -> LoadedTrainingCheckpoint:
    return LoadedTrainingCheckpoint(
        TrainingProgress(global_step=120, update=5),
        {"seed_start": 7, "seed_stride": 3, "num_envs": 4, "rollout_steps": 6} | config,
        extras,
    )


def test_checkpoint_round_trip_and_changed_env_count(tmp_path: Path) -> None:
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters())
    cursor = TrainingSeedCursor(7, 3)
    assert cursor.allocate_block(4) == 7
    assert cursor.allocate_block(4) == 19
    saved = checkpoint({"seed_cursor": cursor.state_dict()})
    save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        config=saved.config,
        progress=saved.progress,
        extras=saved.extras,
    )
    loaded = load_latest_training_checkpoint(
        tmp_path, model=model, optimizer=optimizer, device=torch.device("cpu")
    )
    restored = TrainingSeedCursor.from_checkpoint(loaded, seed_start=7, seed_stride=3)
    assert restored.allocate_block(2) == 31
    assert restored.next_seed_start == 37
    assert restored.allocate_block(5) == 37


def test_legacy_migration_and_next_save() -> None:
    with pytest.warns(UserWarning, match="next_seed_start=2527"):
        cursor = TrainingSeedCursor.from_checkpoint(checkpoint({}), seed_start=7, seed_stride=3)
    assert cursor.next_seed_start == 7 + (5 + 2) * 120 * 3
    with warnings.catch_warnings(record=True) as caught:
        restored = TrainingSeedCursor.from_checkpoint(
            checkpoint({"seed_cursor": cursor.state_dict()}), seed_start=7, seed_stride=3
        )
    assert not caught
    assert restored.allocate_block(2) == 2527


@pytest.mark.parametrize("config", [{"num_envs": 200}, {"rollout_steps": 300}])
def test_legacy_migration_uses_saved_dimensions(config: dict[str, int]) -> None:
    with pytest.warns(UserWarning):
        cursor = TrainingSeedCursor.from_checkpoint(
            checkpoint({}, **config), seed_start=7, seed_stride=3
        )
    assert cursor.next_seed_start == 7 + 7 * max(120, *config.values()) * 3


@pytest.mark.parametrize(
    "state",
    [
        None,
        {},
        {"version": 2},
        {"version": 1, "seed_start": 7, "seed_stride": 3, "next_seed_start": None},
        {"version": 1, "seed_start": 7, "seed_stride": 3, "next_seed_start": 10.0},
        {"version": True, "seed_start": 7, "seed_stride": 3, "next_seed_start": 10},
        {"version": 1, "seed_start": 7, "seed_stride": 3, "next_seed_start": 8},
        {"version": 1, "seed_start": 7, "seed_stride": 0, "next_seed_start": 10},
        {"version": 1, "seed_start": 7, "seed_stride": 3, "next_seed_start": UINT64_MAX + 1},
        {"version": 1, "seed_start": 10, "seed_stride": 3, "next_seed_start": 13},
    ],
)
def test_corrupt_state_is_not_migrated(state: Any) -> None:
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor.from_checkpoint(
            checkpoint({"seed_cursor": state}), seed_start=7, seed_stride=3
        )


@pytest.mark.parametrize(
    "start,stride", [(-1, 1), (0, 0), (0, -1), (True, 1), (0, 1.5), (UINT64_MAX + 1, 1)]
)
def test_invalid_configuration(start: Any, stride: Any) -> None:
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor(start, stride)


def test_bounds_and_atomic_allocation() -> None:
    cursor = TrainingSeedCursor(UINT64_MAX - 6, 3)
    assert cursor.allocate_block(2) == UINT64_MAX - 6
    assert cursor.next_seed_start == UINT64_MAX
    with pytest.raises((ValueError, TypeCheckError)):
        cursor.allocate_block(1)
    assert cursor.next_seed_start == UINT64_MAX
    for count in [0, -1, True, 1.5]:
        with pytest.raises((ValueError, TypeCheckError)):
            cursor.allocate_block(count)  # type: ignore[arg-type]
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor(7, 3, 4)
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor.from_checkpoint(
            checkpoint({}, seed_start=8), seed_start=7, seed_stride=3
        )
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor.from_checkpoint(
            checkpoint({}, seed_stride=1), seed_start=7, seed_stride=3
        )
    with pytest.raises((ValueError, TypeCheckError)):
        TrainingSeedCursor.from_checkpoint(
            checkpoint({}, seed_start=UINT64_MAX), seed_start=UINT64_MAX, seed_stride=3
        )


class FakeEnv:
    def __init__(self, seed_start: int, seed_stride: int, num_envs: int) -> None:
        self.seen = [seed_start + i * seed_stride for i in range(num_envs)]

    def reset_done(self, done: np.ndarray, start: int, stride: int) -> dict:
        seeds = [start + int(i) * stride for i in np.flatnonzero(done)]
        assert not set(seeds) & set(self.seen)
        self.seen.extend(seeds)
        return {}


@pytest.mark.parametrize("contest", ["ahc061", "ahc063", "ahc072", "c_league2026_2_open"])
def test_trainer_seed_paths_with_fake_env(contest: str) -> None:
    """実 trainer の seed 経路を実行し、Rust・学習計算から独立して検証する。"""
    module = importlib.import_module(f"ahcrl.contests.{contest}.train_ppo")
    main = ast.parse(inspect.getsource(module.main))
    rollout = ast.parse(inspect.getsource(module.collect_rollout))
    env_call = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "RustVecEnv"
        and any(
            keyword.arg == "seed_start" and "args.num_envs" in ast.unparse(keyword.value)
            for keyword in n.keywords
        )
    )
    initial_seed = next(k.value for k in env_call.keywords if k.arg == "seed_start")
    reset = next(
        n
        for n in ast.walk(rollout)
        if isinstance(n, ast.If) and "result.done.any()" == ast.unparse(n.test)
    )
    save_call = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "save_training_checkpoint"
    )
    extras = next(k.value for k in save_call.keywords if k.arg == "extras")
    assert isinstance(extras, ast.Dict)
    state = next(
        v
        for k, v in zip(extras.keys, extras.values, strict=True)
        if isinstance(k, ast.Constant) and k.value == "seed_cursor"
    )
    restore = next(
        n
        for n in ast.walk(main)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "TrainingSeedCursor.from_checkpoint"
    )
    env_position = env_call.lineno
    assert restore.lineno < env_position
    args = SimpleNamespace(num_envs=4, seed_start=7, seed_stride=3)
    namespace: dict[str, Any] = {
        "seed_cursor": TrainingSeedCursor(7, 3),
        "args": args,
        "TrainingSeedCursor": TrainingSeedCursor,
    }

    def evaluate(expression: ast.expr) -> Any:
        return eval(compile(ast.Expression(expression), "<trainer seed path>", "eval"), namespace)

    namespace["env"] = FakeEnv(evaluate(initial_seed), 3, 4)
    reset_code = compile(ast.Module(body=[reset], type_ignores=[]), "<trainer reset>", "exec")
    for _ in range(3):  # 複数 rollout にまたがる同期・非同期・一部終了・終了なし
        for done in [
            [False] * 4,
            [True] * 4,
            [True, False, False, False],
            [False, True, False, True],
        ]:
            before = namespace["seed_cursor"].next_seed_start
            namespace["result"] = SimpleNamespace(done=np.array(done))
            exec(reset_code, namespace)
            assert namespace["seed_cursor"].next_seed_start == before + (12 if any(done) else 0)
    saved_state = evaluate(state)
    namespace["checkpoint"] = checkpoint({"seed_cursor": saved_state})
    namespace["seed_cursor"] = evaluate(restore)
    args.num_envs = 2
    assert evaluate(initial_seed) == saved_state["next_seed_start"]
    assert namespace["seed_cursor"].next_seed_start == saved_state["next_seed_start"] + 6


def test_contest_template_demonstrates_seed_lifecycle() -> None:
    files = starter_files("ahc099", "ahc-099")
    template = files["src/ahcrl/contests/ahc099/train_ppo.py"]
    assert "from ahcrl.training import run_ppo" in template
    assert "run_ppo(" in template

    trainer_source = (
        Path(__file__).resolve().parents[3] / "src" / "ahcrl" / "training" / "trainer.py"
    ).read_text(encoding="utf-8")
    for snippet in [
        "TrainingSeedCursor.from_checkpoint",
        "seed_cursor.allocate_block(args.num_envs)",
        "seed_cursor.state_dict()",
        "train/next_seed_start",
        "result.done.any()",
    ]:
        assert snippet in trainer_source
