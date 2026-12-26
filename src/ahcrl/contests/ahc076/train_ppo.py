"""AHC076 PPO-EWMA training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ahcrl.training import run_ppo

from .encoder import MASK_KEY, OBS_KEYS
from .model import PPOModel, build_model

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "ahc-076" / "rl-tools" / "Cargo.toml"

CONTEST_DEFAULTS: dict[str, Any] = {
    "artifact_dir": ROOT / "contests/ahc-076/artifacts/ppo",
    "wandb_project": "ahcrl-meta-ahc076",
    "model_channels": 64,
    "model_blocks": 4,
    "model_global_context": False,
    "model_grid_attention": False,
}


def create_model(args: argparse.Namespace) -> PPOModel:
    return build_model(vars(args))


def main(argv: list[str] | None = None) -> Path:
    return run_ppo(
        model_factory=create_model,
        manifest_path=RL_TOOLS_MANIFEST,
        contest_defaults=CONTEST_DEFAULTS,
        obs_keys=OBS_KEYS,
        mask_key=MASK_KEY,
        cwd=ROOT,
        argv=argv,
    )


if __name__ == "__main__":
    main()
