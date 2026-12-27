"""RustVecEnv vs C++ submission score parity verification."""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ahcrl.training.evaluation import evaluate_fixed_seeds

DEFAULT_SCORE_REGEX = re.compile(r"(?m)^\s*Score\s*=\s*(?P<score>-?\d+)\s*$")


@dataclass(frozen=True)
class ParityResult:
    seed_pairs: tuple[tuple[int, int, int], ...]

    @property
    def all_match(self) -> bool:
        return all(rust_score == cpp_score for _, rust_score, cpp_score in self.seed_pairs)

    def format_report(self) -> str:
        lines = [
            f"parity: {'PASS' if self.all_match else 'MISMATCH'} ({len(self.seed_pairs)} seeds)"
        ]
        for seed, rust_score, cpp_score in self.seed_pairs:
            status = "OK" if rust_score == cpp_score else "DIFF!"
            lines.append(f"  seed={seed:04d} rust={rust_score} cpp={cpp_score} [{status}]")
        return "\n".join(lines)


def _run_cpp_seed(
    *,
    binary: Path,
    input_path: Path,
    output_path: Path,
    vis_binary: Path,
    tools_dir: Path,
    interactive: bool,
    score_regex: re.Pattern[str],
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if interactive:
        completed = subprocess.run(
            [str(vis_binary), str(binary)],
            stdin=input_path.open("rb"),
            stdout=output_path.open("wb"),
            stderr=subprocess.PIPE,
            cwd=str(tools_dir),
            check=True,
        )
        text = completed.stderr.decode("utf-8", errors="replace")
    else:
        subprocess.run(
            [str(binary)],
            stdin=input_path.open("rb"),
            stdout=output_path.open("wb"),
            check=True,
        )
        completed = subprocess.run(
            [str(vis_binary), str(input_path), str(output_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(tools_dir),
            check=True,
        )
        text = completed.stdout.decode("utf-8", errors="replace")
    match = score_regex.search(text)
    if match is None:
        raise RuntimeError(f"failed to parse score from official tool output:\n{text}")
    return int(match.group("score"))


def check_score_parity(
    *,
    policy: nn.Module,
    make_env: Callable[[int, int, int], Any],
    obs_keys: Sequence[str],
    mask_key: str | None,
    cpp_binary: Path,
    tools_dir: Path,
    seeds: Sequence[int] = (0, 1, 2),
    interactive: bool = False,
    vis_bin_name: str | None = None,
    score_regex: re.Pattern[str] = DEFAULT_SCORE_REGEX,
) -> ParityResult:
    """Compare greedy Python/RustVecEnv scores against the compiled C++ submission."""
    cpu_policy = policy.to("cpu").eval()

    def select_greedy(
        obs: dict[str, np.ndarray], active: np.ndarray, _seeds: np.ndarray
    ) -> np.ndarray:
        inputs = tuple(torch.from_numpy(obs[key].copy()) for key in obs_keys)
        with torch.inference_mode():
            logits = cpu_policy(*inputs).float()
        if mask_key is not None:
            mask = torch.from_numpy(obs[mask_key].copy()).bool()
            logits = logits.masked_fill(~mask, -1e9)
        actions = logits.argmax(dim=-1).numpy()
        return np.where(active, actions, 0)

    resolved_vis_name = vis_bin_name or ("tester" if interactive else "vis")
    vis_binary = tools_dir / "target" / "release" / resolved_vis_name
    if not vis_binary.exists():
        raise FileNotFoundError(
            f"official tool binary not found: {vis_binary}; "
            f"build it with `cargo build --release --manifest-path {tools_dir / 'Cargo.toml'}`"
        )

    pairs: list[tuple[int, int, int]] = []
    for seed in seeds:
        rust_eval = evaluate_fixed_seeds(
            make_env=make_env,
            action_selector=select_greedy,
            seed_start=seed,
            seed_num=1,
            seed_stride=1,
            num_envs=1,
        )
        rust_score = rust_eval.seed_scores[0][1]
        input_path = tools_dir / "in" / f"{seed:04d}.txt"
        output_path = tools_dir / "out" / f"parity_{seed:04d}.txt"
        cpp_score = _run_cpp_seed(
            binary=cpp_binary,
            input_path=input_path,
            output_path=output_path,
            vis_binary=vis_binary,
            tools_dir=tools_dir,
            interactive=interactive,
            score_regex=score_regex,
        )
        pairs.append((seed, rust_score, cpp_score))
    return ParityResult(tuple(pairs))
