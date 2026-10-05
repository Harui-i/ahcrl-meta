import io
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest
import torch

from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.model import (
    CNN_ARCHITECTURE,
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    compact_action_mask,
)


def _exporter() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[3]
        / "contests/ahc-072/scripts/export_torchscript_submit.py"
    )
    spec = spec_from_file_location("ahc072_exporter", path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("architecture", "history_length"),
    [(CNN_ARCHITECTURE, 0), (GRID_TOWER_ATTENTION_ARCHITECTURE, 8)],
)
def test_export_matches_actor_on_changing_board_and_history(
    tmp_path: Path, architecture: str, history_length: int
) -> None:
    exporter = _exporter()
    model = PPOModel(
        architecture=architecture,
        channels=8,
        blocks=1,
        attention_blocks=1,
        attention_heads=2,
        history_length=history_length,
    ).eval()
    config = {
        "model_architecture": architecture,
        "model_channels": 8,
        "model_blocks": 1,
        "model_attention_blocks": 1,
        "model_attention_heads": 2,
        "model_history_length": history_length,
    }
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"format_version": 1, "model": model.state_dict(), "config": config}, checkpoint)
    policy, loaded_config = exporter.load_policy(checkpoint)
    assert loaded_config == config
    exported = torch.jit.load(io.BytesIO(exporter.export_torchscript(policy)))
    with torch.no_grad():
        for size, source_id in [(12, 21), (20, 250)]:
            floor = torch.zeros((1, 20, 20), dtype=torch.uint8)
            floor[:, :size, :size] = 1
            nests = torch.zeros_like(floor)
            nests[0, 1, 2] = 1
            nests[0, 2, 1] = 2
            stacks = torch.zeros((1, 8, 20, 20), dtype=torch.uint8)
            stacks[0, :3, source_id // 20, source_id % 20] = torch.tensor([1, 2, 1])
            full_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.uint8)
            full_mask[0, source_id * 144 : source_id * 144 + 4] = 1
            source = torch.tensor([source_id])
            mask = compact_action_mask(full_mask, source)
            history = torch.full((1, history_length), -1, dtype=torch.int32)
            if history_length:
                history[0, :2] = torch.tensor([source_id * 144 + 3, 21 * 144 + 7])
            inputs = (floor, nests, stacks, full_mask)
            eager = model.actor_context(*inputs, history if history_length else None)
            context = exported(floor, nests, stacks, mask, history)
            for actual, expected in zip(context, eager, strict=True):
                torch.testing.assert_close(actual, expected)
            conditional = exported.conditional(floor, source, context)
            expected = model.policy_logits_from_context(floor, source, eager)[1]
            torch.testing.assert_close(conditional, expected)


@pytest.mark.parametrize("temperature", [-1.0, float("nan"), float("inf")])
def test_export_rejects_invalid_temperature(temperature: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        _exporter().render_cpp(
            b"", history_length=8, temperature=temperature, max_operations=4096, seed=0
        )


def test_cpp_sampling_settings_and_embedding() -> None:
    exporter = _exporter()
    source = exporter.render_cpp(
        b"test model", history_length=8, temperature=0.5, max_operations=4096, seed=42
    )
    assert "TEMPERATURE=0.5" in source
    assert "HISTORY=8, MAX_OPERATIONS=4096" in source
    assert "mt19937 rng(42u)" in source
    assert "@MODEL@" not in source
    assert exporter.c_string_chunks('"?') == '    "\\"\\?"'
