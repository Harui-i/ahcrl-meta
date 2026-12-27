import io
import struct
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

from ahcrl.contests.ahc061.encoder import ACTION_FEATURE_DIM, NUM_PLANES
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.nn.observation import RunningObservationNormalizer


def _load_script(script_name: str, module_name: str) -> ModuleType:
    path = Path(__file__).resolve().parents[3] / "contests" / "ahc-061" / "scripts" / script_name
    spec = spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"failed to load script spec from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_exporter() -> ModuleType:
    return _load_script("export_torchscript_submit.py", "ahc061_exporter")


def test_q4_tensor_layout_contains_cell_encoder_before_trunk() -> None:
    exporter = _load_exporter()
    model = PPOModel(channels=8, blocks=2)

    names = exporter._q4_tensor_names(model)  # type: ignore[attr-defined]

    assert len(names) == 26 + 9 * 2
    assert names[3:7] == [
        "policy.cell_encoder.0.weight",
        "policy.cell_encoder.0.bias",
        "policy.cell_encoder.2.weight",
        "policy.cell_encoder.2.bias",
    ]
    assert names[7] == "policy.trunk.0.weight"
    assert all(name in model.state_dict() for name in names)


def test_q4_pack_and_render_use_version_three_cell_encoder_layout(tmp_path: Path) -> None:
    exporter = _load_exporter()
    model = PPOModel(channels=8, blocks=1).to(dtype=torch.bfloat16)
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"format_version": 1, "model": model.state_dict()}, checkpoint_path)
    config: dict[str, Any] = {
        "model_channels": 8,
        "model_blocks": 1,
        "obs_norm": True,
    }

    packed = exporter.pack_q4_policy(checkpoint_path, config)
    rendered = exporter.render_q4_cpp(
        "encoded",
        checkpoint_name="test",
        packed_size=len(packed),
        pf_particles=1,
        temperature=1.0,
        channels=8,
        blocks=1,
    )

    assert packed[:9] == b"AHC061Q4\x04"
    assert int.from_bytes(packed[9:11], "little") == 26 + 9
    assert "cell_encoder1_weight" in rendered
    assert "expected_tensor_count = 26 + 9 * MODEL_BLOCKS" in rendered
    assert "cell_encoder1_weight = reader.take({MODEL_CHANNELS * 4, TYPED_NUM_PLANES})" in rendered
    assert "query_mlp1_weight" in rendered
    assert "ACTION_FEATURE_DIM" in rendered


def test_torchscript_export_traces_obs_and_action_features(tmp_path: Path) -> None:
    exporter = _load_exporter()
    model = PPOModel(channels=8, blocks=1).to(dtype=torch.bfloat16)
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
    model.eval()
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({"format_version": 1, "model": model.state_dict()}, checkpoint_path)
    config: dict[str, Any] = {
        "model_channels": 8,
        "model_blocks": 1,
        "obs_norm": True,
    }

    ts_bytes = exporter.export_torchscript(checkpoint_path, config)
    loaded = torch.jit.load(io.BytesIO(ts_bytes), map_location="cpu")
    loaded.eval()

    obs = torch.randn((1, NUM_PLANES, 10, 10), dtype=torch.bfloat16)
    af = torch.randn((1, ACTION_FEATURE_DIM, 10, 10), dtype=torch.bfloat16)
    with torch.no_grad():
        ts_logits, ts_value = loaded(obs, af)
        eager_logits, eager_value = model(obs, action_features=af)

    assert torch.allclose(ts_logits.float(), eager_logits.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(ts_value.float(), eager_value.float(), atol=1e-2, rtol=1e-2)


def test_q4_ensemble_packs_per_model_grid_attention(tmp_path: Path) -> None:
    exporter = _load_exporter()
    entries: list[tuple[Path, dict[str, object], float]] = []
    for idx, use_ga in enumerate((False, True)):
        model = PPOModel(channels=8, blocks=1, grid_attention=use_ga).to(dtype=torch.bfloat16)
        model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
        ckpt = tmp_path / f"ckpt_{idx}.pt"
        torch.save({"format_version": 1, "model": model.state_dict()}, ckpt)
        cfg: dict[str, object] = {
            "model_channels": 8,
            "model_blocks": 1,
            "model_grid_attention": use_ga,
            "obs_norm": True,
        }
        entries.append((ckpt, cfg, 1.0))

    packed = exporter.pack_q4_ensemble(entries)
    assert packed[:9] == b"AHC061Q4\x06"
    count = struct.unpack_from("<H", packed, 9)[0]
    assert count == 2
    pos = 11
    ga_flags: list[int] = []
    for _ in range(count):
        _ch, _blk, _ks, _gc, ga, _w, plen = struct.unpack_from("<HHBBBfI", packed, pos)
        pos += struct.calcsize("<HHBBBfI") + plen
        ga_flags.append(ga)
    assert pos == len(packed)
    assert ga_flags == [0, 1]

    rendered = exporter.render_q4_cpp(
        "encoded",
        checkpoint_name="test",
        packed_size=len(packed),
        pf_particles=1,
        temperature=0.0,
        channels=8,
        blocks=1,
    )
    assert "models.emplace_back(sub, ch, blk, ks, gc, ga);" in rendered


def test_q4_search_render_uses_distinct_critic_channels(tmp_path: Path) -> None:
    search_exporter = _load_script("export_q4_search.py", "ahc061_search_exporter")
    model = PPOModel(channels=8, critic_channels=16, blocks=1, grid_attention=True).to(
        dtype=torch.bfloat16
    )
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
    ckpt = tmp_path / "ckpt_asym.pt"
    torch.save({"format_version": 1, "model": model.state_dict()}, ckpt)
    config: dict[str, object] = {
        "model_channels": 8,
        "model_critic_channels": 16,
        "model_blocks": 1,
        "model_grid_attention": True,
        "obs_norm": True,
    }

    packed, reward_std = search_exporter.pack_q4_policy_value(ckpt, config)
    assert reward_std > 0.0
    rendered = search_exporter.render_q4_search_cpp(
        "encoded",
        checkpoint_name="ckpt_asym.pt",
        packed_size=len(packed),
        pf_particles=16,
        channels=8,
        critic_channels=16,
        blocks=1,
        grid_attention=True,
        gamma=0.99,
        reward_std=reward_std,
        top_k=4,
        num_samples=2,
        policy_weight=0.05,
        skip_prob=0.9,
        time_limit_ms=1650,
        value_tta=2,
    )
    assert "constexpr int MODEL_CHANNELS = 8;" in rendered
    assert "constexpr int MODEL_VALUE_CHANNELS = 16;" in rendered
    assert "constexpr int SEARCH_VALUE_TTA = 2;" in rendered
    assert "v_cell_encoder1_weight = reader.take({v_channels * 4, TYPED_NUM_PLANES});" in rendered
    assert "v_groups, v_channels" in rendered
    assert rendered.count("forward_value_tta(") >= 4


def test_pure_cpp_search_render_has_no_libtorch_and_supports_grid_attn(tmp_path: Path) -> None:
    pure_exporter = _load_script("export_pure_cpp_search.py", "ahc061_pure_exporter")
    search_exporter = _load_script("export_q4_search.py", "ahc061_search_exporter")
    model = PPOModel(channels=8, critic_channels=16, blocks=1, grid_attention=True).to(
        dtype=torch.bfloat16
    )
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
    ckpt = tmp_path / "ckpt_pure.pt"
    torch.save({"format_version": 1, "model": model.state_dict()}, ckpt)
    config: dict[str, object] = {
        "model_channels": 8,
        "model_critic_channels": 16,
        "model_blocks": 1,
        "model_grid_attention": True,
        "obs_norm": True,
    }
    packed, reward_std = search_exporter.pack_q4_policy_value(ckpt, config, q8_attn=True)
    rendered = pure_exporter.render_pure_cpp_search(
        "encoded",
        checkpoint_name="ckpt_pure.pt",
        packed_size=len(packed),
        pf_particles=16,
        channels=8,
        critic_channels=16,
        blocks=1,
        grid_attention=True,
        gamma=0.99,
        reward_std=reward_std,
        top_k=5,
        num_samples=3,
        policy_weight=0.15,
        skip_prob=0.8,
        time_limit_ms=1770,
    )
    assert "torch/torch.h" not in rendered
    assert "ATen/Parallel.h" not in rendered
    assert "constexpr int MODEL_CHANNELS = 8;" in rendered
    assert "constexpr int MODEL_VALUE_CHANNELS = 16;" in rendered
    assert "constexpr bool MODEL_GRID_ATTENTION = true;" in rendered
    assert "constexpr int SEARCH_TIME_LIMIT_MS = 1770;" in rendered
    assert "if (SEARCH_THREE_STEP_GAP > 0.0" in rendered
    assert "g_search_stats.three_step_turns += 1;" in rendered
    assert "#define AHC_USE_AVX2 1" in rendered
    assert "#if AHC_USE_AVX2" in rendered
    assert "if constexpr (SEARCH_DIRECT_FINAL) return cf;" in rendered


def test_qat_fake_quantize_matches_exporter_cutoff_and_q8_names() -> None:
    export_q4_search = _load_script("export_q4_search.py", "ahc061_q4_search_qat")
    finetune_qat_value = _load_script("finetune_qat_value.py", "ahc061_finetune_qat")

    torch.manual_seed(0)
    # 1024 < 2048 -> BF16 round-trip then FP16 in both exporter and QAT
    small = torch.randn(32, 32)
    q_small = finetune_qat_value.fake_quantize_tensor(small, is_q8=False)
    assert torch.equal(q_small, small.to(torch.bfloat16).float().to(torch.float16).float())

    # 2048 and 4096 >= 2048 -> Q4 (not FP16) in both exporter and QAT
    for shape in ((32, 64), (64, 64)):
        w = torch.randn(*shape)
        q4 = finetune_qat_value.fake_quantize_tensor(w, is_q8=False)
        fp16 = w.to(torch.bfloat16).float().to(torch.float16).float()
        assert not torch.allclose(q4, fp16, atol=1e-3)
        packed = export_q4_search._pack_tensors_q4(
            [w.to(torch.bfloat16).float()], names=["test"], q8_names=frozenset()
        )
        assert packed[0] == 0  # Q4 tag

    # Exact Q4 boundary parity including BF16 checkpoint round-trip:
    # 0.07144 rounds to 0.0712890625 in BF16 -> code 0 in both QAT and exporter
    boundary = torch.zeros(2048, dtype=torch.float32)
    boundary[0] = 1.0
    boundary[1] = 0.07144
    q4_boundary = finetune_qat_value.fake_quantize_tensor(boundary, is_q8=False)
    packed_b = export_q4_search._pack_tensors_q4(
        [boundary.to(torch.bfloat16).float()], names=["b"], q8_names=frozenset()
    )
    # Byte 0: tag(0), bytes 1..5: n(2048), bytes 5..1029: 1024 code bytes, bytes 1029..: fp16 scales
    lo0 = packed_b[5] & 0xF
    hi1 = (packed_b[5] >> 4) & 0xF
    code0 = lo0 - 16 if lo0 >= 8 else lo0
    code1 = hi1 - 16 if hi1 >= 8 else hi1
    scale0 = float(
        torch.frombuffer(bytearray(packed_b[5 + 1024 : 5 + 1026]), dtype=torch.float16)[0]
    )
    assert code0 == 7 and code1 == 0
    assert q4_boundary[0].item() == code0 * scale0
    assert q4_boundary[1].item() == code1 * scale0

    # Shared q8 name resolution matches grid_attention exclusion and excludes value.mlp.0.weight
    names = [
        "policy.policy.query_mlp.0.weight",
        "policy.policy.key_mlp.0.weight",
        "value.mlp.0.weight",
        "value.mlp.2.weight",
        "policy.trunk.grid_attn.qkv.weight",
    ]
    q8 = export_q4_search.resolve_q8_names(names, q8_heads=True, q8_attn=True, grid_attention=True)
    assert "policy.policy.query_mlp.0.weight" not in q8
    assert "value.mlp.0.weight" not in q8
    assert "policy.policy.key_mlp.0.weight" in q8
    assert "value.mlp.2.weight" in q8
    assert "policy.trunk.grid_attn.qkv.weight" in q8

    # export_qat_state_dict casts learned parameters to BF16 while preserving normalizer buffers
    model = PPOModel(channels=8, blocks=1, critic_channels=8, grid_attention=True)
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES, 1e-8)
    model.observation_normalizer.count.fill_(123456)
    model.observation_normalizer.mean.fill_(1.25)
    orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
    exported_sd = finetune_qat_value.export_qat_state_dict(model, orig_sd)
    assert (
        exported_sd["observation_normalizer.count"].dtype
        == orig_sd["observation_normalizer.count"].dtype
    )
    assert exported_sd["observation_normalizer.count"].item() == 123456
    assert (
        exported_sd["observation_normalizer.mean"].dtype
        == orig_sd["observation_normalizer.mean"].dtype
    )
    assert torch.equal(
        exported_sd["observation_normalizer.mean"], orig_sd["observation_normalizer.mean"]
    )
    assert exported_sd["policy.trunk.0.weight"].dtype == torch.bfloat16

    # direct_final_score checkpoints allow teacher distillation but reject MC-return variants
    direct_ckpt = {"extras": {"greedy_value_mode": "direct_final_score"}}
    finetune_qat_value.validate_variants_for_checkpoint(["teacher"], direct_ckpt)
    try:
        finetune_qat_value.validate_variants_for_checkpoint(["blend"], direct_ckpt)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for blend on direct_final_score checkpoint")


def test_rope_export_huffman_roundtrip_and_u1m2_render() -> None:
    rope_exporter = _load_script("export_rope_submit.py", "ahc061_rope_exporter")

    # Test empty, single-symbol, skewed-frequency (>15-bit Kraft cap), and random payloads
    skewed = b"\x00" * 40000 + bytes(range(256)) + b"\x01" * 10000 + b"\x02" * 5000
    for payload in (b"", b"A" * 128, bytes(range(256)) * 10, skewed):
        comp = rope_exporter.huffman_compress(payload)
        assert comp[:4] == b"HF1\x00"
        assert rope_exporter.huffman_decompress(comp) == payload
    assert len(rope_exporter.huffman_compress(skewed)) < len(skewed)

    rendered = rope_exporter.render(
        b"dummy_weights_blob" * 32,
        gamma=1.0,
        reward_std=0.07,
        time_limit_ms=1750,
        pf_particles=64,
        policy_tta=1,
        value_tta=1,
        m2_exact_last2=True,
        u1m2_dedicated=True,
        u1m2_horizon=14,
        u1m2_end_full=18,
        child_pf_particles=512,
    )
    assert "#define AHC061_U1M2_DEDICATED 1" in rendered
    assert "constexpr int SEARCH_U1M2_HORIZON = 14;" in rendered
    assert "constexpr int SEARCH_CHILD_PF_PARTICLES = 512;" in rendered
    assert "u1m2::exact_last2" in rendered
    assert "maybe_huff_decode" in rendered
    assert "fast_exp_avx2" in rendered
    assert "compact_filters" in rendered
    assert "apply_d4_planes" not in rendered
    assert "#define AHC061_MC_HYB 1" not in rendered

    rendered_mc = rope_exporter.render(
        b"dummy_weights_blob" * 32,
        gamma=1.0,
        reward_std=0.07,
        time_limit_ms=1835,
        pf_particles=64,
        policy_tta=1,
        value_tta=2,
        mc_min_u=3,
        mc_min_m=6,
        mc_samples=6,
        mc_endgame_turns=3,
        mc_two_step_k=2,
        mc_two_step_samples=2,
        mc_two_step_weight=0.5,
    )
    assert "#define AHC061_MC_HYB 1" in rendered_mc
    assert "constexpr int SEARCH_MC_SAMPLES = 6;" in rendered_mc
    assert "forward_value_orient" in rendered_mc
    assert "mc_hyb_search" in rendered_mc
    assert "vector<int> strata(S);" in rendered_mc
    assert "if (st.m >= 3 && st.turn == T - 1)" in rendered_mc
    assert "vector<int> strata(S);" not in rendered
    # Ensure rotated copy runs before in-place normalization on unrotated planes.
    assert rendered_mc.index("forward_value_orient(m,p,cf,pos0,true)") < rendered_mc.index(
        "forward_value_orient(m,p,cf,pos0,false)"
    )
    minified = rope_exporter._minify_cpp(rendered_mc)
    assert "using qF=float;using qD=double;" in minified
    assert len(minified) < len(rendered_mc)
