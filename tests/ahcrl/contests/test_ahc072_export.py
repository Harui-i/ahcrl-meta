import io
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest
import torch

from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.model import (
    ARCHITECTURE,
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
    [(ARCHITECTURE, 0), (ARCHITECTURE, 8)],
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
    assert "TORCH_LIBRARY(ahcrl, m)" in source
    assert "ahc072_bfs_distances(Tensor floor, Tensor nests) -> Tensor" in source
    assert "@MODEL@" not in source
    assert exporter.c_string_chunks('"?') == '    "\\"\\?"'


def _unpack_tensor(stream: io.BytesIO, shape: tuple[int, ...]) -> torch.Tensor:
    import math
    import struct

    count = math.prod(shape)
    mode = stream.read(1)
    if mode == b"\x01":
        data = stream.read(2 * count)
        values = torch.tensor(struct.unpack(f"<{count}e", data))
    else:
        assert mode == b"\x00"
        codes = stream.read((count + 1) // 2)
        scale_count = (count + 127) // 128
        scales = struct.unpack(f"<{scale_count}e", stream.read(2 * scale_count))
        decoded = []
        for i in range(count):
            code = (codes[i // 2] >> (4 * (i % 2))) & 15
            decoded.append((code if code < 8 else code - 16) * scales[i // 128])
        values = torch.tensor(decoded)
    return values.reshape(shape)


@pytest.mark.parametrize("count", [7, 2048, 2177])
def test_q4_tensor_signed_values_zero_groups_and_odd_tail(count: int) -> None:
    exporter = _exporter()
    values = torch.linspace(-1, 1, count)
    if count >= 2048:
        values[128:256] = 0
    packed = exporter.pack_q4_tensor(values)
    restored = _unpack_tensor(io.BytesIO(packed), (count,))
    tolerance = 0.001 if count < 2048 else 1 / 14 + 0.001
    assert float((restored - values).abs().max()) < tolerance
    if count >= 2048:
        assert bool(restored[128:256].eq(0).all())
        assert len(packed) == 1 + (count + 1) // 2 + 2 * ((count + 127) // 128)
    else:
        assert len(packed) == 1 + 2 * count


def test_q4_graph_restores_actor_weights_and_both_methods() -> None:
    import copy
    import struct

    exporter = _exporter()
    model = PPOModel(
        architecture=ARCHITECTURE,
        channels=16,
        blocks=1,
        attention_blocks=1,
        attention_heads=2,
        history_length=8,
    ).eval()
    policy = exporter.ExportPolicy(model)
    original = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
    payload = exporter.export_q4_torchscript(policy)
    stream = io.BytesIO(payload)
    assert stream.read(9) == exporter.Q4_MAGIC
    graph_size = struct.unpack("<I", stream.read(4))[0]
    restored = torch.jit.load(io.BytesIO(stream.read(graph_size)))
    assert all(parameter.numel() == 0 for parameter in restored.parameters())
    reference = copy.deepcopy(policy)
    parameters = dict(restored.named_parameters())
    reference_parameters = dict(reference.named_parameters())
    count = struct.unpack("<I", stream.read(4))[0]
    assert count == len(parameters) == len(original)
    for _ in range(count):
        name_size = struct.unpack("<H", stream.read(2))[0]
        name = stream.read(name_size).decode()
        dimensions = stream.read(1)[0]
        shape = struct.unpack(f"<{dimensions}I", stream.read(4 * dimensions))
        tensor = _unpack_tensor(stream, shape)
        parameters[name].data = tensor
        reference_parameters[name].data = tensor.clone()
    assert stream.read() == b""
    for name, parameter in policy.named_parameters():
        torch.testing.assert_close(parameter, original[name], rtol=0, atol=0)
    restored = torch.jit.freeze(restored.eval(), preserved_attrs=["conditional"])
    floor = torch.ones((1, 20, 20), dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    nests[0, 1, 2] = 1
    stacks = torch.zeros((1, 8, 20, 20), dtype=torch.uint8)
    stacks[0, :2, 3, 4] = torch.tensor([1, 2])
    full_mask = torch.zeros((1, ACTION_COUNT), dtype=torch.uint8)
    full_mask[0, 64 * 144 : 64 * 144 + 4] = 1
    source = torch.tensor([64])
    mask = compact_action_mask(full_mask, source)
    history = torch.tensor(
        [[64 * 144 + 1, 21 * 144 + 2, -1, -1, -1, -1, -1, -1]], dtype=torch.int32
    )
    with torch.no_grad():
        context = restored(floor, nests, stacks, mask, history)
        expected = reference(floor, nests, stacks, mask, history)
        for actual, target in zip(context, expected, strict=True):
            torch.testing.assert_close(actual, target)
        torch.testing.assert_close(
            restored.conditional(floor, source, context),
            reference.conditional(floor, source, expected),
        )
    source_cpp = exporter.render_cpp(
        payload, history_length=8, temperature=1, max_operations=4096, seed=0, quantized_q4=True
    )
    assert "auto module=load_q4(bytes);" in source_cpp
    assert 'freeze_module(module,{"conditional"})' in source_cpp
