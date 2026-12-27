import subprocess
import tomllib
from pathlib import Path

import pytest

import scripts.contest_init as contest_init
from ahcrl.training import DEFAULT_PPO_CONFIG
from ahcrl.training.config import load_toml_config

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DEFAULTS = {
    **DEFAULT_PPO_CONFIG,
    "model_channels": 64,
    "model_blocks": 4,
}


def test_normalize_contest_accepts_common_spellings() -> None:
    assert contest_init.normalize_contest("ahc068") == ("ahc068", "ahc-068")
    assert contest_init.normalize_contest("ahc-068") == ("ahc068", "ahc-068")
    assert contest_init.normalize_contest("68") == ("ahc068", "ahc-068")


def test_normalize_contest_accepts_non_ahc_atcoder_contest_ids() -> None:
    assert contest_init.normalize_contest("c-league2026-2-open") == (
        "c_league2026_2_open",
        "c-league2026-2-open",
    )


def test_rust_type_stem_is_a_pascal_case_identifier() -> None:
    assert contest_init.rust_type_stem("ahc068") == "Ahc068"
    assert contest_init.rust_type_stem("c_league2026_2_open") == "CLeague20262Open"


def test_starter_pahcer_config_is_valid_toml_for_standard_and_interactive() -> None:
    files = contest_init.starter_files("ahc068", "ahc-068")
    config = tomllib.loads(files["contests/ahc-068/eval/pahcer_config.toml"])

    assert config["problem"]["problem_name"] == "ahc068"
    assert config["problem"]["objective"] == "Max"
    assert len(config["test"]["test_steps"]) == 2
    assert config["test"]["test_steps"][1]["current_dir"] == "../tools"
    assert config["test"]["test_steps"][1]["program"] == "./target/release/vis"

    interactive_files = contest_init.starter_files("ahc068", "ahc-068", interactive=True)
    interactive_config = tomllib.loads(
        interactive_files["contests/ahc-068/eval/pahcer_config.toml"]
    )
    assert len(interactive_config["test"]["test_steps"]) == 1
    assert (
        interactive_config["test"]["test_steps"][0]["program"] == "../tools/target/release/tester"
    )


def test_starter_ppo_configs_use_shared_training_sections(tmp_path: Path) -> None:
    files = contest_init.starter_files("ahc068", "ahc-068")

    for name in ("ppo_smoke.toml", "ppo_fast.toml", "ppo_train.toml"):
        path = tmp_path / name
        path.write_text(files[f"contests/ahc-068/configs/{name}"], encoding="utf-8")
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        config = load_toml_config(path, defaults=CONFIG_DEFAULTS)

        assert "train" not in parsed
        assert set(parsed) == {"training", "ppo", "evaluation", "wandb", "model"}
        assert config["wandb_project"] == "ahcrl-meta-ahc068"
        assert config["optimizer"] == "modula"
        assert config["proximal_ewma"] is True
        assert config["proximal_ewma_com"] == 256.0
        assert "ppo-ewma" in config["wandb_name"]
        assert "ewma" in config["wandb_tags"]


@pytest.mark.parametrize("template", ["grid", "set", "mlp"])
def test_starter_uses_shared_rust_env_protocol(tmp_path: Path, template: str) -> None:
    files = contest_init.starter_files("ahc068", "ahc-068", template=template)
    manifest = files["contests/ahc-068/rl-tools/Cargo.toml"]
    library = files["contests/ahc-068/rl-tools/src/lib.rs"]
    server = files["contests/ahc-068/rl-tools/src/bin/rl_env.rs"]

    assert 'ahcrl-env-core = { path = "../../../crates/ahcrl-env-core" }' in manifest
    assert 'tools = { path = "../tools" }' in manifest
    assert "impl EnvFactory for Ahc068Factory" in library
    assert "impl ContestEnv for Ahc068Env" in library
    assert "StepOutcome" in library
    assert "fn initial_outcome(&self) -> StepOutcome" in library
    assert "fn step(&mut self, action: u32) -> Result<StepOutcome, String>" in library
    assert "fn reward(&self)" not in library
    assert "pub fn from_seed(seed: u64, _config: &Ahc068EnvConfig)" in library
    assert "TODO: 公式 simulator を1ターン進める" in library
    assert "server_main::<Ahc068Factory>()" in server
    assert "src/ahcrl/contests/ahc068/rust_vec_env.py" not in files
    export_script = files["contests/ahc-068/scripts/export_submit.py"]
    assert "quantize_policy_q4" in export_script
    assert "parity_policy = policy if args.fp32 else quantize_policy_q4(policy)" in export_script
    assert "bool timed_out = false;" in export_script
    assert "if (timed_out) break;" in export_script
    assert files["contests/ahc-068/rust-toolchain.toml"].startswith(
        '[toolchain]\nchannel = "stable"'
    )
    assert (
        "公式toolsをどこまで編集してよいか" in files["contests/ahc-068/rl-tools/IMPLEMENTATION.md"]
    )
    assert "tools/src/rl_bridge.rs" in files["contests/ahc-068/README.md"]

    library_path = tmp_path / f"lib_{template}.rs"
    library_path.write_text(library, encoding="utf-8")
    subprocess.run(["rustfmt", "--check", str(library_path)], check=True)


def test_contest_check_make_target_accepts_generated_directory_name() -> None:
    result = subprocess.run(
        ["make", "-n", "contest-check", "CONTEST=ahc-068"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "contests/ahc-068/rl-tools/Cargo.toml" in result.stdout


def test_make_contest_init_accepts_c_league_contest_id() -> None:
    result = subprocess.run(
        ["make", "-n", "contest-init", "c-league2026-2-open"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert 'scripts/contest_init.py "c-league2026-2-open"' in result.stdout


def test_main_creates_layout_and_preserves_existing_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(contest_init, "ROOT", tmp_path)

    assert contest_init.main(["ahc068"]) == 0
    contest_root = tmp_path / "contests" / "ahc-068"
    assert (contest_root / "README.md").exists()
    assert (contest_root / "scripts" / "export_submit.py").exists()
    assert (contest_root / "tools" / "in").is_dir()
    assert (contest_root / "tools" / "out").is_dir()
    assert not (contest_root / "eval" / "tools").exists()

    readme = contest_root / "README.md"
    readme.write_text("user content\n", encoding="utf-8")
    assert contest_init.main(["ahc068"]) == 0
    assert readme.read_text(encoding="utf-8") == "user content\n"
