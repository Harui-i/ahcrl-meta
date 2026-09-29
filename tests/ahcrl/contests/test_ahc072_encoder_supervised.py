"""Feature experiments use synthetic observations, never policy score feedback."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from ahcrl.contests.ahc072 import train_encoder_supervised
from ahcrl.contests.ahc072.compare_encoder_runs import compare_runs, comparison_keys
from ahcrl.contests.ahc072.encoder_supervised import (
    IGNORE,
    EncoderDataset,
    EncoderNetwork,
    FeatureMetrics,
    build_targets,
    check_probe_split,
    episode_indices,
    split_seeds,
    task_losses,
)
from ahcrl.contests.ahc072.model import POOLING_MODES, _BoardEncoder
from ahcrl.contests.ahc072.teacher_data import MAGIC, TeacherDataset
from ahcrl.contests.ahc072.train_encoder_supervised import parse_args, run
from ahcrl.contests.ahc072.train_supervised import PolicyNetwork
from ahcrl.nn.modula import build_modula_parameter_specs
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, build_optimizer


def write_dataset(path: Path, *, duplicate: bool = False) -> None:
    with path.open("wb") as file:
        file.write(MAGIC + struct.pack("<Q", 6))
        for i in range(6):
            floor = np.zeros((20, 20), dtype=np.uint8)
            floor[:12, :12] = 1
            floor[2, 2] = 0
            nests = np.zeros_like(floor)
            nests[1, 1] = 2
            stacks = np.zeros((8, 20, 20), dtype=np.uint8)
            stacks[:3, 4, 5] = [1, 3, 2]
            stacks[:, 6, 6] = 4
            file.write(struct.pack("<QBB", i // 2 + 1 if duplicate else i + 1, 12, 4))
            file.write(floor.tobytes() + nests.tobytes())
            file.write(struct.pack("<I", 1))
            file.write(stacks.tobytes())
            file.write(struct.pack("<I", (4 * 20 + 5) * 144 + 1))


def config(tmp_path: Path, **overrides):
    values = vars(
        parse_args(
            [
                "--dataset",
                str(tmp_path / "data.bin"),
                "--artifact-dir",
                str(tmp_path / "runs"),
                "--device",
                "cpu",
                "--model-channels",
                "8",
                "--model-blocks",
                "1",
                "--batch-size",
                "2",
                "--holdout-fraction",
                "0.5",
                "--max-train-steps",
                "1",
                "--benchmark-warmup",
                "1",
                "--benchmark-iterations",
                "2",
                "--optimizer",
                "adamw",
                "--lr",
                "0.001",
            ]
        )
    )
    return values | overrides


def batch():
    floor = torch.zeros(1, 20, 20, dtype=torch.uint8)
    floor[:, :12, :12] = 1
    floor[:, 2, 2] = 0
    nests = torch.zeros_like(floor)
    nests[:, 1, 1] = 2
    stacks = torch.zeros(1, 8, 20, 20, dtype=torch.uint8)
    stacks[0, :3, 4, 5] = torch.tensor([1, 3, 2])
    stacks[0, :, 6, 6] = 4
    return {
        "floor": floor,
        "nests": nests,
        "stacks": stacks,
        "n": torch.tensor([12]),
        "k": torch.tensor([4]),
    }


def test_head_allocations_are_parallel_and_independent_of_registration_order(tmp_path):
    model = EncoderNetwork(config(tmp_path))
    graph = model.modula_graph()
    assert graph.children[-1].kind == "parallel"
    assert graph.children[-1].sensitivity == pytest.approx(
        sum(child.sensitivity for child in graph.children[-1].children)
    )
    before = {spec.name: spec.target_norm for spec in build_modula_parameter_specs(model)}
    assert len({before[f"heads.{name}.weight"] for name in model.tasks}) == 1
    model.heads = torch.nn.ModuleDict(dict(reversed(list(model.heads.items()))))
    after = {spec.name: spec.target_norm for spec in build_modula_parameter_specs(model)}
    assert after == pytest.approx(before)


@pytest.mark.parametrize("optimizer", ("adamw", "modula"))
def test_training_uses_only_current_batch_gradients(tmp_path, monkeypatch, optimizer):
    write_dataset(tmp_path / "data.bin")
    copies = []

    class CheckedMasterWeights(FP32MasterWeights):
        def __init__(self, model):
            super().__init__(model)
            self.latest = {}
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    parameter.register_hook(
                        lambda gradient, name=name: self.latest.__setitem__(
                            name, gradient.detach().clone()
                        )
                    )

        def copy_gradients_from_model(self):
            for name, parameter in zip(self.names, self.model_parameters, strict=True):
                torch.testing.assert_close(parameter.grad, self.latest[name])
            super().copy_gradients_from_model()
            copies.append(True)

    monkeypatch.setattr(train_encoder_supervised, "FP32MasterWeights", CheckedMasterWeights)
    run(config(tmp_path, optimizer=optimizer, batch_size=1, max_train_steps=2))
    assert len(copies) == 2


def test_targets_distinguish_terrain_padding_order_and_color_counts():
    targets = build_targets(batch())
    assert targets["terrain"][0, 42] == 0  # wall
    assert targets["terrain"][0, 21] == 3  # color 1 nest
    assert targets["terrain"][0, 85] == 1  # occupied floor, no nest
    assert targets["terrain"][0, 399] == IGNORE  # padding, not wall
    assert targets["height"][0, 42] == IGNORE
    assert targets["height"][0, 0] == 0
    assert targets["height"][0, 85] == 3
    assert targets["height"][0, 126] == 8
    assert targets["top"][0, 85] == 1
    assert targets["bottom"][0, 85] == 0
    assert targets["top"][0, 0] == IGNORE
    assert targets["color_count"][0, 85, :4].tolist() == [1, 1, 1, 0]
    assert targets["color_count"][0, 126, 3] == 8
    assert targets["color_count"][0, 85, 4:].eq(IGNORE).all()


def test_dataset_dimensions_and_split_keep_same_seed_together(tmp_path):
    path = tmp_path / "data.bin"
    write_dataset(path, duplicate=True)
    data = TeacherDataset(path)
    try:
        example = EncoderDataset(data)[-1]
        assert example["n"] == 12 and example["k"] == 4
        split = split_seeds(data, 0.5, 0)
        assert split == split_seeds(data, 0.5, 0)
        sets = [set(values) for values in split.values()]
        assert set.union(*sets) == {1, 2, 3}
        assert all(not sets[i] & sets[j] for i in range(3) for j in range(i))
        for seeds in split.values():
            assert len(episode_indices(data, seeds)) == 2
    finally:
        data.close()


@pytest.mark.parametrize("pooling", POOLING_MODES)
@pytest.mark.parametrize("stage", ("tower", "cell", "spatial"))
def test_all_pooling_stages_are_finite_and_backpropagate(tmp_path, pooling, stage):
    model = EncoderNetwork(
        config(
            tmp_path,
            model_pooling=pooling,
            feature_stage=stage,
            model_bottom_passthrough=True,
            model_top_passthrough=False,
            model_height_input=False,
            model_occupied_input=False,
        )
    )
    values = batch()
    targets = build_targets(values)
    outputs = model(values["floor"], values["nests"], values["stacks"])
    assert ("terrain" in outputs) == (stage != "tower")
    assert outputs["color_count"].shape == (1, 400, 12, 9)
    loss, _ = task_losses(outputs, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all()
        for p in model.parameters()
        if p.requires_grad
    )
    specs = build_modula_parameter_specs(model)
    assert len(specs) == len([p for p in model.parameters() if p.requires_grad])
    values["stacks"].zero_()
    empty = model(values["floor"], values["nests"], values["stacks"])
    empty_loss, _ = task_losses(empty, build_targets(values))
    assert torch.isfinite(empty_loss)


def test_empty_target_tasks_do_not_dilute_loss(tmp_path):
    model = EncoderNetwork(config(tmp_path, tasks=["height", "top", "bottom"]))
    values = batch()
    values["stacks"].zero_()
    outputs = model(values["floor"], values["nests"], values["stacks"])
    targets = build_targets(values)
    total, _ = task_losses(outputs, targets)
    height, _ = task_losses({"height": outputs["height"]}, targets)
    torch.testing.assert_close(total, height)
    labels = {task: torch.full_like(targets[task], IGNORE) for task in model.tasks}
    empty, _ = task_losses(outputs, labels)
    assert empty.item() == 0
    empty.backward()


def test_metrics_use_element_counts_and_report_unsupported_classes():
    metrics = FeatureMetrics(("height",))
    logits = torch.full((1, 400, 9), -10.0)
    logits[:, :, 0] = 10
    target = torch.full((1, 400), IGNORE, dtype=torch.long)
    target[0, :2] = torch.tensor([0, 8])
    _, elements = task_losses({"height": logits}, {"height": target})
    stacks = torch.zeros(1, 8, 20, 20, dtype=torch.uint8)
    stacks[:, :, 0, 1] = 1
    metrics.update({"height": logits}, {"height": target}, elements, stacks)
    result = metrics.result()["height"]
    assert result["accuracy"] == 0.5
    assert result["macro_recall"] == 0.5
    assert result["class_recall"][1] is None
    assert result["by_height"][8]["count"] == 1
    assert result["by_height"][7]["accuracy"] is None


def test_feature_api_matches_existing_mask_path_and_crops():
    values = batch()
    encoder = _BoardEncoder(8, 1)
    from ahcrl.contests.ahc072.train_supervised import _action_mask

    mask = _action_mask(values["floor"], values["stacks"])
    spatial, height, valid = encoder(values["floor"], values["nests"], values["stacks"], mask)
    features, height2, valid2 = encoder.forward_features(
        values["floor"], values["nests"], values["stacks"]
    )
    torch.testing.assert_close(features, spatial.flatten(2).transpose(1, 2), rtol=0, atol=0)
    torch.testing.assert_close(height, height2)
    torch.testing.assert_close(valid, valid2)
    small = _BoardEncoder(8, 1, board_size=12)
    features, _, _ = small.forward_features(values["floor"], values["nests"], values["stacks"])
    assert features.shape == (1, 144, 8)


def checkpoint(tmp_path: Path, *, version: str = "v2") -> Path:
    directory = tmp_path / "source" / "checkpoints"
    directory.mkdir(parents=True, exist_ok=True)
    policy = PolicyNetwork(8, 1)
    path = directory / "policy_best.pt"
    torch.save(
        {
            "format": "ahc072_supervised_policy_" + version,
            "model_channels": 8,
            "model_blocks": 1,
            "policy": policy.policy.state_dict(),
        },
        path,
    )
    (directory.parent / "config.json").write_text(
        json.dumps(
            {
                "dataset": str(tmp_path / "data.bin"),
                "seed": 0,
                "validation_fraction": 0.5,
            }
        )
    )
    return path


@pytest.mark.parametrize("optimizer_name", ("modula", "adamw"))
@pytest.mark.parametrize("version", ("v1", "v2"))
def test_probe_freezes_encoder_and_only_optimizes_head(tmp_path, optimizer_name, version):
    path = checkpoint(tmp_path, version=version)
    values = config(
        tmp_path,
        learning_mode="probe",
        encoder_checkpoint=path,
        optimizer=optimizer_name,
        lr=0.03,
        head="mlp",
    )
    model = EncoderNetwork(values)
    before = {key: value.clone() for key, value in model.encoder.state_dict().items()}
    head_before = {key: value.clone() for key, value in model.heads.state_dict().items()}
    master = FP32MasterWeights(model)
    assert all(name.startswith("heads.") for name in master.names)
    optimizer = build_optimizer(model=model, master_weights=master, config=values)
    if isinstance(optimizer, HybridModularOptimizer):
        optimizer.initialize_modular_parameters()
        master.copy_master_to_model()
    model.train()
    assert not model.encoder.training
    data = batch()
    loss, _ = task_losses(model(data["floor"], data["nests"], data["stacks"]), build_targets(data))
    loss.backward()
    master.copy_gradients_from_model()
    optimizer.step()
    master.copy_master_to_model()
    for name, value in model.encoder.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    assert any(
        not torch.equal(value, head_before[name])
        for name, value in model.heads.state_dict().items()
    )
    with pytest.raises(ValueError, match="configuration mismatch"):
        EncoderNetwork(values | {"model_top_passthrough": False})


def test_probe_split_checks_source_training_and_missing_provenance(tmp_path):
    write_dataset(tmp_path / "data.bin")
    path = checkpoint(tmp_path)
    data = TeacherDataset(tmp_path / "data.bin")
    try:
        split = split_seeds(data, 0.5, 0)
    finally:
        data.close()
    provenance = check_probe_split(path, split, tmp_path / "data.bin")
    assert provenance["source_training_seeds"] == sorted(split["train"])
    leaky = split | {"test": [split["train"][0]]}
    with pytest.raises(ValueError, match="overlaps"):
        check_probe_split(path, leaky, tmp_path / "data.bin")
    (path.parent.parent / "config.json").unlink()
    with pytest.raises(ValueError, match="requires source"):
        check_probe_split(path, split, tmp_path / "data.bin")
    manifest = tmp_path / "source_split.json"
    manifest.write_text(json.dumps(split))
    check_probe_split(path, split, tmp_path / "data.bin", source_split=manifest)


@pytest.mark.parametrize("mode", ("direct", "probe"))
@pytest.mark.parametrize("optimizer", ("modula", "adamw"))
def test_short_training_checkpoint_test_and_comparison(tmp_path, mode, optimizer):
    write_dataset(tmp_path / "data.bin")
    values = config(tmp_path, learning_mode=mode, optimizer=optimizer, lr=0.03)
    if mode == "probe":
        values["encoder_checkpoint"] = checkpoint(tmp_path)
    directory = run(values)
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["test"]["height"]["class_recall"][7] is None
    assert summary["test"]["height"]["class_counts"][8] > 0
    assert summary["performance"]["train_samples"] == 2
    assert summary["performance"]["model_inference_ms"] > 0
    saved = torch.load(directory / "checkpoints/encoder_best.pt", weights_only=False)
    restored = EncoderNetwork(values)
    restored.load_state_dict(saved["model"], strict=True)
    rows = compare_runs([directory], tmp_path / "comparison")
    assert rows[0]["test/height/loss/n"] == 1
    assert (tmp_path / "comparison/comparison.csv").is_file()
    assert "height" in (tmp_path / "comparison/comparison.md").read_text()
    assert comparison_keys(summary) == comparison_keys(
        summary | {"config": summary["config"] | {"seed": 1}}
    )
    different = summary | {"config": summary["config"] | {"feature_stage": "cell"}}
    assert comparison_keys(summary)[0] != comparison_keys(different)[0]


def test_configs_and_invalid_options(tmp_path):
    root = Path("contests/ahc-072/configs")
    for name in ("encoder_supervised", "encoder_sum_max", "encoder_bottom", "encoder_no_direct"):
        args = parse_args(["--config", str(root / (name + ".toml"))])
        assert args.learning_mode == "direct"
    args = parse_args(
        ["--config", str(root / "encoder_probe.toml"), "--encoder-checkpoint", "example.pt"]
    )
    assert args.learning_mode == "probe"
    for options in (
        ["--learning-mode", "probe"],
        ["--tasks", "terrain", "terrain"],
        ["--model-pooling", "unknown"],
        ["--epochs", "0"],
        ["--lr", "nan"],
    ):
        with pytest.raises(ValueError):
            parse_args(options)


def test_saved_encoder_can_be_probed_and_runs_aggregate_across_learning_seeds(tmp_path):
    write_dataset(tmp_path / "data.bin")
    values = config(tmp_path)
    directory = run(values)
    probe_values = values | {
        "learning_mode": "probe",
        "encoder_checkpoint": directory / "checkpoints/encoder_best.pt",
    }
    frozen = EncoderNetwork(probe_values)
    saved = torch.load(directory / "checkpoints/encoder_best.pt", weights_only=False)
    for key, value in frozen.encoder.state_dict().items():
        torch.testing.assert_close(value, saved["model"]["encoder." + key], rtol=0, atol=0)
    data = TeacherDataset(tmp_path / "data.bin")
    try:
        check_probe_split(
            probe_values["encoder_checkpoint"], split_seeds(data, 0.5, 0), tmp_path / "data.bin"
        )
    finally:
        data.close()
    summary = json.loads((directory / "summary.json").read_text())
    second = tmp_path / "second"
    second.mkdir()
    summary["config"]["seed"] = 1
    summary["test"]["loss"] += 1
    (second / "summary.json").write_text(json.dumps(summary))
    rows = compare_runs([directory, second, directory], tmp_path / "comparison")
    assert len(rows) == 1
    assert rows[0]["runs"] == 2
    assert rows[0]["test/loss/n"] == 2
    assert rows[0]["test/loss/std"] == pytest.approx(2**-0.5)


def test_routing_targets_allow_all_optimal_actions_and_ignore_no_route():
    value = batch()
    value["route_distance"] = torch.full((1, 400), IGNORE)
    value["route_distance"][0, 85] = 2
    value["route_distance"][0, 126] = 400
    value["route_first_bits"] = torch.zeros((1, 400), dtype=torch.long)
    value["route_first_bits"][0, 85] = (1 << 8) | (1 << 24)
    targets = build_targets(value)
    assert targets["route_first"][0, 85].sum() == 2
    assert targets["route_first"][0, 126].eq(IGNORE).all()
    logits = torch.zeros((1, 400, 32), requires_grad=True)
    loss, elements = task_losses({"route_first": logits}, targets)
    assert loss.item() == pytest.approx(np.log(16))
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 85, 8] < 0 and logits.grad[0, 85, 24] < 0
    assert logits.grad[0, 126].eq(0).all()
    with torch.no_grad():
        logits[0, 85, 24] = 3
    metrics = FeatureMetrics(("route_first",))
    metrics.update({"route_first": logits}, targets, elements, value["stacks"])
    result = metrics.result()["route_first"]
    assert result["count"] == 1 and result["accuracy"] == 1
    assert result["multiple_optimal_fraction"] == 1


def test_routing_distance_metrics_separate_unreachable():
    value = batch()
    labels = torch.full((1, 400), IGNORE)
    labels[0, 85] = 2
    labels[0, 126] = 400
    logits = torch.zeros((1, 400, 401))
    logits[0, 85, 3] = 10
    logits[0, 126, 400] = 10
    targets = {"route_distance": labels}
    _, elements = task_losses({"route_distance": logits}, targets)
    metrics = FeatureMetrics(("route_distance",))
    metrics.update({"route_distance": logits}, targets, elements, value["stacks"])
    result = metrics.result()["route_distance"]
    assert result["accuracy"] == 0.5
    assert result["reachable_mae"] == 1
    assert result["unreachable_recall"] == 1
    assert "confusion_matrix" not in result


def test_routing_cache_split_and_dataset_alignment(tmp_path):
    from ahcrl.contests.ahc072.route_labels import ROUTE_DTYPE, ROUTE_MAGIC, RouteLabels

    write_dataset(tmp_path / "data.bin")
    records = np.zeros(6, dtype=ROUTE_DTYPE)
    records["index"] = np.arange(6)
    records["distance"] = 65535
    records["distance"][:, 85] = 2
    records["first"][:, 85] = 1 << 24
    path = tmp_path / "routes.bin"
    path.write_bytes(ROUTE_MAGIC + struct.pack("<Q", 6) + records.tobytes())
    path.with_suffix(".json").write_text(json.dumps({"samples": 6}))
    data = TeacherDataset(tmp_path / "data.bin")
    routes = RouteLabels(path)
    try:
        dataset = EncoderDataset(data, routes, [2, 4])
        assert len(dataset) == 2
        assert routes.select(data, [2, 4]).tolist() == [1, 3]
        assert dataset[0]["route_distance"][85] == 2
        assert dataset[0]["route_distance"][86] == IGNORE
        assert dataset[0]["route_first_bits"][85] == 1 << 24
    finally:
        routes.close()
        data.close()


def test_attention_routing_network_has_complete_modula_graph(tmp_path):
    values = config(
        tmp_path,
        model_context="attention",
        model_attention_heads=2,
        tasks=["terrain", "route_distance", "route_first"],
    )
    model = EncoderNetwork(values)
    specs = build_modula_parameter_specs(model)
    assert {s.name for s in specs} == {n for n, p in model.named_parameters() if p.requires_grad}
    assert any("encoder.context" in s.name for s in specs)
    value = batch()
    outputs = model(value["floor"], value["nests"], value["stacks"])
    assert outputs["route_distance"].shape == (1, 400, 401)
    assert outputs["route_first"].shape == (1, 400, 32)
    assert torch.isfinite(outputs["route_distance"]).all()


def test_routing_tasks_require_cache(tmp_path):
    with pytest.raises(ValueError, match="routing tasks require"):
        parse_args(["--tasks", "route_distance", "route_first"])


def test_attention_routing_training_roundtrip(tmp_path):
    from ahcrl.contests.ahc072.encoder_supervised import dataset_info
    from ahcrl.contests.ahc072.route_labels import ROUTE_DTYPE, ROUTE_MAGIC

    path = tmp_path / "data.bin"
    write_dataset(path)
    data = TeacherDataset(path)
    try:
        info = dataset_info(data, path)
    finally:
        data.close()
    records = np.zeros(6, dtype=ROUTE_DTYPE)
    records["index"] = np.arange(6)
    records["distance"] = 65535
    records["distance"][:, 85] = 2
    records["first"][:, 85] = (1 << 8) | (1 << 24)
    routes = tmp_path / "routes.bin"
    routes.write_bytes(ROUTE_MAGIC + struct.pack("<Q", 6) + records.tobytes())
    routes.with_suffix(".json").write_text(
        json.dumps(
            {
                "samples": 6,
                "dataset_fingerprint": info["fingerprint"],
                "dataset_bytes": info["bytes"],
            }
        )
    )
    values = config(
        tmp_path,
        route_labels=routes,
        model_context="attention",
        model_attention_heads=2,
        optimizer="modula",
        lr=0.3,
        tasks=[
            "terrain",
            "height",
            "top",
            "bottom",
            "color_count",
            "route_distance",
            "route_first",
        ],
    )
    run_dir = run(values)
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["performance"]["train_samples"] == 2
    assert summary["test"]["route_distance"]["count"] == len(summary["split"]["test"])
    assert summary["test"]["route_first"]["count"] == len(summary["split"]["test"])
    assert np.isfinite(summary["test"]["loss"])


@pytest.mark.parametrize("scaling,expected", [("inverse_dim", 0.25), ("inverse_sqrt_dim", 0.5)])
def test_attention_scaling_matches_explicit_softmax(scaling, expected):
    from ahcrl.contests.ahc072.model import _TowerAttention

    torch.manual_seed(12)
    attention = _TowerAttention(8, 2, scaling)
    tokens = torch.randn(2, 5, 8)
    valid = torch.tensor([[True, True, False, True, True], [True] * 5])
    query = attention._split(attention.query(tokens))
    key = attention._split(attention.key(tokens))
    value = attention._split(attention.value(tokens))
    logits = (query @ key.transpose(-2, -1)) * expected
    weights = logits.masked_fill(~valid[:, None, None, :], -torch.inf).softmax(-1)
    merged = (weights @ value).transpose(1, 2).reshape_as(tokens)
    output = attention.output(merged / 3.0) * valid.unsqueeze(-1)
    torch.testing.assert_close(attention(tokens, valid), output)
    assert attention.logit_scale == expected


def test_shared_modula_initialization_matches_across_optimizers(tmp_path):
    from ahcrl.contests.ahc072.train_encoder_supervised import initialize_model

    states = []
    for name in ["modula", "adamw"]:
        torch.manual_seed(19)
        cfg = config(tmp_path, optimizer=name, initialization="modula")
        model = EncoderNetwork(cfg)
        master = FP32MasterWeights(model)
        optimizer = build_optimizer(model=model, master_weights=master, config=cfg)
        initialize_model(model, master, optimizer, cfg)
        states.append({key: value.clone() for key, value in model.state_dict().items()})
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)
