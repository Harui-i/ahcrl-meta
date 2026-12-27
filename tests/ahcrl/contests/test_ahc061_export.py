import shutil
import struct
import subprocess
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import ModuleType

import pytest

from ahcrl.contests.ahc061.encoder import NUM_PLANES
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.nn.observation import RunningObservationNormalizer


def _load_rope_exporter() -> ModuleType:
    path = (
        Path(__file__).resolve().parents[3]
        / "contests"
        / "ahc-061"
        / "scripts"
        / "export_rope_submit.py"
    )
    spec = spec_from_file_location("ahc061_rope_exporter", path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"failed to load script spec from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rope_export_huffman_roundtrip() -> None:
    exporter = _load_rope_exporter()
    skewed = b"\x00" * 40000 + bytes(range(256)) + b"\x01" * 10000 + b"\x02" * 5000
    for payload in (b"", b"A" * 128, bytes(range(256)) * 10, skewed):
        comp = exporter.huffman_compress(payload)
        assert comp[:4] == b"HF1\x00"
        assert exporter.huffman_decompress(comp) == payload
    assert len(exporter.huffman_compress(skewed)) < len(skewed)


def test_rope_export_pack_tensor_encodes_1d_and_2d_weights() -> None:
    exporter = _load_rope_exporter()
    model = PPOModel(channels=64, blocks=4, token_heads=2).eval()
    model.observation_normalizer = RunningObservationNormalizer(NUM_PLANES)
    mean, invstd = model.observation_normalizer.effective_affine()
    items = [
        *model.named_parameters(),
        ("obs_mean", mean.flatten()),
        ("obs_invstd", invstd.flatten()),
    ]
    blob = b"".join(exporter.pack_tensor(name, tensor) for name, tensor in items)

    pos = 0
    seen: list[str] = []
    while pos < len(blob):
        klen = blob[pos]
        pos += 1
        name = blob[pos : pos + klen].decode("ascii")
        pos += klen
        rows, cols = struct.unpack_from("<HH", blob, pos)
        pos += 4
        pos += rows * 4 if cols == 0 else rows * (2 + cols)
        seen.append(name)
    assert pos == len(blob)
    assert len(seen) == len(items)
    assert "policy.backbone.blocks.0.attention.qkv.weight" in seen
    assert "value.backbone.critic_encoder.weight" in seen
    assert "obs_mean" in seen and "obs_invstd" in seen


def test_rope_export_render_variants_and_dead_branch_removal() -> None:
    exporter = _load_rope_exporter()
    std_table = [0.05 + 0.001 * i for i in range(35)]

    rendered_u1m2 = exporter.render(
        b"dummy_weights_blob" * 32,
        gamma=1.0,
        reward_std_table=std_table,
        time_limit_ms=1750,
        pf_particles=64,
        value_tta=1,
        mc_samples=0,
        m2_exact_last2=True,
        u1m2_dedicated=True,
        u1m2_horizon=14,
        u1m2_end_full=18,
        child_pf_particles=512,
    )
    assert "#define AHC061_U1M2_DEDICATED 1" in rendered_u1m2
    assert "constexpr int SEARCH_U1M2_HORIZON = 14;" in rendered_u1m2
    assert "constexpr int SEARCH_CHILD_PF_PARTICLES = 512;" in rendered_u1m2
    assert "u1m2::exact_last2" in rendered_u1m2
    assert "maybe_huff_decode" in rendered_u1m2
    assert "fast_exp_avx2" in rendered_u1m2
    assert "compact_filters" in rendered_u1m2
    assert "#define AHC061_MC_HYB 1" not in rendered_u1m2
    assert "vector<int> strata(S);" not in rendered_u1m2
    for dead in (
        "TYPED_NUM_PLANES",
        "SEARCH_DIRECT_FINAL",
        "SEARCH_SKIP_PROB",
        "SEARCH_ENDGAME_VALUE_PRUNE",
        "apply_d4_planes",
    ):
        assert dead not in rendered_u1m2

    rendered_mc = exporter.render(
        b"dummy_weights_blob" * 32,
        gamma=1.0,
        reward_std_table=std_table,
        time_limit_ms=1835,
        pf_particles=4096,
        value_tta=2,
        mc_min_u=3,
        mc_min_m=6,
        mc_samples=6,
        mc_endgame_turns=3,
        mc_two_step_k=2,
        mc_two_step_samples=2,
        mc_two_step_weight=0.5,
        u1m2_dedicated=True,
    )
    assert "#define AHC061_MC_HYB 1" in rendered_mc
    assert "constexpr int SEARCH_MC_SAMPLES = 6;" in rendered_mc
    assert "forward_value_orient" in rendered_mc
    assert "mc_hyb_search" in rendered_mc
    assert "vector<int> strata(S);" in rendered_mc
    assert "if (st.m >= 3 && st.turn == T - 1)" in rendered_mc
    # Ensure rotated copy runs before in-place normalization on unrotated planes in TTA=2.
    tta_else = rendered_mc.split("if constexpr (SEARCH_VALUE_TTA <= 1)", 1)[1].split("} else {", 1)[
        1
    ]
    assert tta_else.index("forward_value_orient(model, planes, cf, pos0, true)") < (
        tta_else.index("forward_value_orient(model, planes, cf, pos0, false)")
    )
    minified = exporter._minify_cpp(rendered_mc)
    assert "using qF=float;using qD=double;" in minified
    assert len(minified) < len(rendered_mc)


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not installed")
def test_rope_export_generated_cpp_compiles_cleanly(tmp_path: Path) -> None:
    exporter = _load_rope_exporter()
    std_table = [0.06] * 35
    source = exporter.render(
        b"dummy_weights_blob" * 32,
        gamma=1.0,
        reward_std_table=std_table,
        time_limit_ms=1835,
        pf_particles=4096,
        value_tta=2,
        mc_samples=6,
        u1m2_dedicated=True,
    )
    for label, code in (("raw", source), ("minified", exporter._minify_cpp(source))):
        cpp_path = tmp_path / f"{label}.cpp"
        cpp_path.write_text(code)
        res = subprocess.run(
            ["g++", "-std=c++20", "-O2", "-fsyntax-only", str(cpp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"{label} compile failed:\n{res.stderr}"
