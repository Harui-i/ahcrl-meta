from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ahcrl.contests.ahc074 import train_supervised
from ahcrl.contests.ahc074.encoder import ACTION_COUNT, FINISH_ACTION, GROUPS, OBSERVATION_NAMES
from ahcrl.contests.ahc074.evaluate import MANIFEST, ROOT, make_env
from ahcrl.contests.ahc074.model import PPOModel
from ahcrl.contests.ahc074.teacher_data import (
    HEADER_BYTES,
    OBSERVATION_BYTES,
    EpisodeSubset,
    TeacherDataset,
    split_episodes,
)
from ahcrl.contests.ahc074.train_supervised import DEFAULT_CONFIG, cloning_loss, main, parse_args
from ahcrl.training import load_initial_model


@pytest.fixture(scope="module")
def teacher_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(MANIFEST), "--bins"],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    path = tmp_path_factory.mktemp("ahc074-teacher") / "data.bin"
    subprocess.run(
        [
            str(MANIFEST.parent / "target/release/generate_teacher_data"),
            "--num-seeds",
            "3",
            "--design-iterations",
            "32",
            "--design-beam-depth",
            "0",
            "--output",
            str(path),
        ],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    return path


def test_snapshots_replay_in_the_training_environment(teacher_path: Path) -> None:
    data = TeacherDataset(teacher_path)
    try:
        assert data.design_iterations == 32 and data.design_beam_depth == 0
        assert len(data.episodes) == 3
        assert len(data) == sum(e[3] for e in data.episodes)
        config = {
            **DEFAULT_CONFIG,
            "env_workers": 1,
            "design_iterations": 32,
            "design_beam_depth": 0,
        }
        with make_env(config, 1, 0) as env:
            # Check a complete order boundary, including automatic finishing.
            for i in range(160):
                *obs, action = data[i]
                for name, value in zip(OBSERVATION_NAMES, obs, strict=True):
                    np.testing.assert_array_equal(value.numpy(), env.obs[name][0])
                env.step(np.array([action.item()], dtype=np.int64))
        torch.testing.assert_close(data[-1][-1], data[len(data) - 1][-1])
        with pytest.raises(IndexError):
            data[len(data)]
        train, val, excluded = split_episodes(data, 0.5, 42, {0})
        assert excluded == [0]
        assert set(train).isdisjoint(val)
        assert sorted(train + val + excluded) == [0, 1, 2]
        subset = EpisodeSubset(data, val)
        torch.testing.assert_close(subset[0][-1], data[data.starts[val[0]]][-1])
        assert len(subset) == data.episodes[val[0]][3]
        assert split_episodes(data, 0.5, 42, {0}) == (train, val, excluded)
        with pytest.raises(ValueError):
            split_episodes(data, 0.5, 42, {0, 1})
    finally:
        data.close()


def test_teacher_actions_are_legal_model_targets(teacher_path: Path) -> None:
    data = TeacherDataset(teacher_path)
    try:
        metadata = json.loads(Path(f"{teacher_path}.json").read_text())
        assert metadata["algorithm"] == "staircase_table"
        assert metadata["mistakes"] == 0
        model = PPOModel(16, 8)
        for i in range(0, len(data), max(1, len(data) // 100)):
            *obs, action = data[i]
            logits = model.policy(*(x.unsqueeze(0) for x in obs))
            assert torch.isfinite(cloning_loss(logits, action.unsqueeze(0))[0])
    finally:
        data.close()


def test_dataset_rejects_corrupt_headers(tmp_path: Path, teacher_path: Path) -> None:
    for payload in (
        b"",
        b"A74TD001" + bytes(32),
        b"A74TD002" + bytes(32),
        b"A74TD003" + bytes(32),
        b"invalid",
        teacher_path.read_bytes()[: HEADER_BYTES + 5],
    ):
        path = tmp_path / "broken.bin"
        path.write_bytes(payload)
        with pytest.raises(ValueError):
            TeacherDataset(path)


def test_joint_loss_and_finish_gradient() -> None:
    logits = torch.zeros(2, ACTION_COUNT, requires_grad=True)
    actions = torch.tensor([27, FINISH_ACTION])
    loss, metrics = cloning_loss(logits, actions)
    torch.testing.assert_close(loss, F.cross_entropy(logits, actions))
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert metrics.shape == (2, 4)


def test_supervised_train_resume_and_ppo_initialization(
    tmp_path: Path, teacher_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logs: list[dict[str, Any]] = []
    settings: list[dict[str, Any]] = []

    def fake_init(*args: Any, **kwargs: Any) -> Any:
        settings.append({"wandb_config": args[0], **kwargs})
        return SimpleNamespace(log=lambda record: logs.append(dict(record)), finish=lambda: None)

    monkeypatch.setattr(train_supervised, "init_wandb", fake_init)
    smoke = ROOT / "contests/ahc-074/configs/supervised_smoke.toml"
    first = main(
        [
            "--config",
            str(smoke),
            "--dataset",
            str(teacher_path),
            "--artifact-dir",
            str(tmp_path),
            "--eval-seed-start",
            "0",
            "--log-interval-steps",
            "1",
            "--wandb-tags",
            "bc-test",
            "nnue",
        ]
    )
    split = json.loads((first / "split.json").read_text())
    assert split["excluded"] == [0]
    payload = torch.load(first / "checkpoint_latest.pt", weights_only=False)
    assert payload["progress"] == {"global_step": 16, "update": 1}
    assert (first / "checkpoint_best_nll.pt").is_file()
    assert (first / "checkpoint_best_score.pt").is_file()
    records = [json.loads(line) for line in (first / "metrics.jsonl").read_text().splitlines()]
    record = records[-1]
    assert [r["train/optimizer_steps"] for r in records] == [1, 2, 2]
    assert settings[0]["step_metric"] == "train/optimizer_steps"
    assert settings[0]["wandb_config"].tags == ["bc-test", "nnue"]
    assert [r["train/optimizer_steps"] for r in logs] == [1, 2, 2]
    assert [r["train/env_steps"] for r in logs] == [8, 16, 16]
    assert record["eval/seed_scores"][0][0] == 0
    assert record["eval/mistakes_mean"] <= 1024
    assert logs[-1]["eval/order_success_rate_mean"] == pytest.approx(
        1 - record["eval/mistakes_mean"] / 1024
    )
    assert logs[-1]["eval/moves_per_order_mean"] == record["eval/moves_mean"] / 1024
    assert logs[-1]["eval/order_count_sum"] == 1024
    assert logs[-1]["eval/env_steps"] >= record["eval/moves_mean"]
    assert logs[-1]["eval/score_std"] == 0
    assert logs[-1]["eval/seed_count"] == 1
    second = main(["--resume-dir", str(first), "--epochs", "2", "--wandb-tags", "resumed-bc"])
    restored = torch.load(second / "checkpoint_latest.pt", weights_only=False)
    assert restored["progress"] == {"global_step": 32, "update": 2}
    assert restored["extras"]["optimizer_steps"] == 4
    assert [r["train/optimizer_steps"] for r in logs] == [1, 2, 2, 3, 4, 4]
    assert [r["train/env_steps"] for r in logs] == [8, 16, 16, 24, 32, 32]
    assert settings[1]["wandb_config"].tags == ["resumed-bc"]
    assert restored["optimizer"]["step_count"] > payload["optimizer"]["step_count"]
    model = PPOModel(32, 16)
    load_initial_model(second / "checkpoint_latest.pt", model=model, device=torch.device("cpu"))
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, restored["model"][name])
    with pytest.raises(ValueError, match="disallowed"):
        parse_args(["--resume-dir", str(first), "--model-hidden-dim", "64"])


def test_invalid_config() -> None:
    for flags in (
        ["--batch-size", "0"],
        ["--validation-fraction", "1"],
        ["--lr", "nan"],
        ["--max-moves-per-order", "385"],
        ["--eval-seed-stride", "0"],
        ["--design-iterations", "-1"],
        ["--design-beam-depth", "5"],
    ):
        with pytest.raises(ValueError):
            parse_args(flags)


def test_dataset_validates_design_order_and_action(tmp_path: Path, teacher_path: Path) -> None:
    original = teacher_path.read_bytes()
    first_sample = HEADER_BYTES + 12 + 128
    for kind in ("design", "order", "action", "global", "group"):
        payload = bytearray(original)
        if kind == "design":
            payload[HEADER_BYTES + 12 + 1] = payload[HEADER_BYTES + 12]
        elif kind == "order":
            payload[first_sample + 1] = payload[first_sample]
        elif kind == "action":
            payload[first_sample + OBSERVATION_BYTES + 1 : first_sample + OBSERVATION_BYTES + 3] = (
                b"\xff\xff"
            )
        elif kind == "group":
            payload[first_sample + OBSERVATION_BYTES] = GROUPS
        else:
            payload[first_sample + 80 : first_sample + 84] = b"\x00\x00\xc0\x7f"
        path = tmp_path / f"{kind}.bin"
        path.write_bytes(payload)
        if kind == "design":
            with pytest.raises(ValueError, match="design"):
                TeacherDataset(path)
        else:
            data = TeacherDataset(path)
            try:
                with pytest.raises(ValueError):
                    data[0]
            finally:
                data.close()


def test_training_rejects_different_design_search(teacher_path: Path) -> None:
    with pytest.raises(ValueError, match="design search settings differ"):
        main(["--dataset", str(teacher_path), "--no-wandb-enabled", "--device", "cpu"])


def test_teacher_stop_advances_groups_in_fixed_order(teacher_path: Path) -> None:
    data = TeacherDataset(teacher_path)
    try:
        expected = 0
        stops = 0
        for i in range(400):
            _, _, _, group, action = data[i]
            assert group.item() == expected
            assert 0 <= action <= FINISH_ACTION == 81
            if action == FINISH_ACTION:
                expected = (expected + 1) % GROUPS
                stops += 1
        assert stops > GROUPS
    finally:
        data.close()


def test_local_cloning_loss_has_no_group_choice_and_compiles() -> None:
    logits = torch.randn(3, ACTION_COUNT, requires_grad=True)
    actions = torch.tensor([2, 17, FINISH_ACTION])
    assert ACTION_COUNT == 82
    reference = F.cross_entropy(logits, actions)
    loss, _ = torch.compile(cloning_loss)(logits, actions)
    torch.testing.assert_close(loss, reference)
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
