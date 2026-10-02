"""Collect AHC072 policy rollouts in the teacher dataset format."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ahcrl.envs import RustVecEnv, cargo_server_command

from .encoder import ACTIONS_PER_SOURCE, MAX_BOARD_SIZE, MAX_STACK_HEIGHT
from .model import CNN_ARCHITECTURE, PPOModel
from .teacher_data import MAGIC
from .train_ppo import MODEL_DTYPE, _advance_action_history
from .train_ppo import ROOT as PROJECT_ROOT

RL_TOOLS_MANIFEST = PROJECT_ROOT / "contests" / "ahc-072" / "rl-tools" / "Cargo.toml"
BOARD_AREA = MAX_BOARD_SIZE * MAX_BOARD_SIZE
STACK_BYTES = BOARD_AREA * MAX_STACK_HEIGHT
UINT64_MAX = (1 << 64) - 1
MAX_OFFICIAL_STEPS = 100_000


@dataclass
class _BufferedEpisode:
    seed: int
    n: int
    k: int
    floor: bytes
    nests: bytes
    samples: bytearray
    sample_count: int = 0


class _DatasetWriter:
    """Buffer active episodes and append completed episodes to one dataset file."""

    def __init__(self, file, num_envs: int) -> None:
        self.file = file
        self.file.write(MAGIC)
        self.file.write(b"\0" * 8)
        self.active: list[_BufferedEpisode | None] = [None] * num_envs
        self.episode_count = 0
        self.sample_count = 0

    def start_episode(
        self,
        slot: int,
        *,
        seed: int,
        input_text: str,
        floor: np.ndarray,
        nests: np.ndarray,
    ) -> None:
        if self.active[slot] is not None:
            raise RuntimeError("cannot start a new episode before finishing the current one")
        n, k = _input_dimensions(input_text)
        floor_bytes = np.asarray(floor, dtype=np.uint8).tobytes(order="C")
        nests_bytes = np.asarray(nests, dtype=np.uint8).tobytes(order="C")
        if len(floor_bytes) != BOARD_AREA or len(nests_bytes) != BOARD_AREA:
            raise ValueError("invalid floor or nest snapshot size")
        self.active[slot] = _BufferedEpisode(
            seed=seed,
            n=n,
            k=k,
            floor=floor_bytes,
            nests=nests_bytes,
            samples=bytearray(),
        )

    def append(self, slot: int, stacks: np.ndarray, action: int) -> None:
        episode = self.active[slot]
        if episode is None:
            raise RuntimeError("no active episode")
        if not 0 <= action < BOARD_AREA * ACTIONS_PER_SOURCE:
            raise ValueError(f"action is out of range: {action}")
        if episode.sample_count >= MAX_OFFICIAL_STEPS:
            raise ValueError("episode exceeds the official operation limit")
        stack_bytes = np.asarray(stacks, dtype=np.uint8).tobytes(order="C")
        if len(stack_bytes) != STACK_BYTES:
            raise ValueError(f"invalid stack snapshot size: {len(stack_bytes)}")
        episode.samples.extend(stack_bytes)
        episode.samples.extend(struct.pack("<I", action))
        episode.sample_count += 1

    def finish_episode(self, slot: int) -> None:
        episode = self.active[slot]
        if episode is None:
            return
        if episode.sample_count:
            self.file.write(struct.pack("<QBB", episode.seed, episode.n, episode.k))
            self.file.write(episode.floor)
            self.file.write(episode.nests)
            self.file.write(struct.pack("<I", episode.sample_count))
            self.file.write(episode.samples)
            self.episode_count += 1
            self.sample_count += episode.sample_count
        self.active[slot] = None

    def finish_all(self) -> None:
        for slot in range(len(self.active)):
            self.finish_episode(slot)

    def finalize(self) -> None:
        if any(episode is not None for episode in self.active):
            raise RuntimeError("cannot finalize while an episode is active")
        end = self.file.tell()
        self.file.seek(len(MAGIC))
        self.file.write(struct.pack("<Q", self.episode_count))
        self.file.seek(end)
        self.file.flush()


def _input_dimensions(input_text: str) -> tuple[int, int]:
    first_line = input_text.splitlines()[0].split()
    if len(first_line) != 2:
        raise ValueError("Rust environment input must begin with 'N K'")
    n, k = (int(value) for value in first_line)
    if not 12 <= n <= 20 or not 4 <= k <= 12:
        raise ValueError(f"invalid AHC072 dimensions: N={n}, K={k}")
    return n, k


def _read_checkpoint(
    path: Path, device: torch.device
) -> tuple[PPOModel, dict[str, Any], dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError(f"unsupported PPO checkpoint: {path}")
    config = payload.get("config")
    state = payload.get("model")
    progress = payload.get("progress")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("PPO checkpoint is missing its config or model weights")
    if not isinstance(progress, dict):
        raise ValueError("PPO checkpoint is missing training progress")

    architecture = str(config.get("model_architecture", CNN_ARCHITECTURE))
    channels = int(config.get("model_channels", 64))
    blocks = int(config.get("model_blocks", 4))
    attention_blocks = int(config.get("model_attention_blocks", 2))
    attention_heads = int(config.get("model_attention_heads", 4))
    context = str(config.get("model_context", "none"))
    model = PPOModel(
        architecture=architecture,
        channels=channels,
        spatial_blocks=blocks,
        attention_blocks=attention_blocks,
        attention_heads=attention_heads,
        history_length=int(config.get("model_history_length", 0)),
        context=context,
    ).to(device=device)
    if device.type == "cuda":
        model = model.to(dtype=MODEL_DTYPE)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, config, progress


def _model_observations(
    obs: dict[str, np.ndarray], device: torch.device
) -> tuple[torch.Tensor, ...]:
    return tuple(
        torch.from_numpy(obs[key]).to(device=device)
        for key in ("floor", "nests", "stacks", "action_mask")
    )


def _pick_actions(
    model: PPOModel,
    observations: tuple[torch.Tensor, ...],
    *,
    temperature: float,
    generator: torch.Generator,
    history: torch.Tensor | None = None,
) -> torch.Tensor:
    floor, nests, stacks, action_mask = observations
    mask = action_mask.bool()
    batch_size = floor.shape[0]
    source_mask = mask.reshape(batch_size, BOARD_AREA, ACTIONS_PER_SOURCE).any(dim=-1)
    with torch.inference_mode():
        context = model.actor_context(floor, nests, stacks, action_mask, history=history)
        source_logits = context[0].float()
        if not bool(torch.isfinite(source_logits).all().item()):
            raise FloatingPointError("non-finite source logits during policy data collection")
        source_logits = source_logits.masked_fill(~source_mask, -1e9)
        if temperature == 0.0:
            source = source_logits.argmax(dim=1)
        else:
            source_probabilities = torch.softmax(source_logits / temperature, dim=1)
            source = torch.multinomial(source_probabilities, 1, generator=generator).squeeze(1)

        logits = model.policy_logits_from_context(floor, source, context)[1].float()
        local_mask = (
            mask.reshape(batch_size, BOARD_AREA, ACTIONS_PER_SOURCE)
            .gather(1, source[:, None, None].expand(-1, 1, ACTIONS_PER_SOURCE))
            .squeeze(1)
        )
        if not bool(torch.isfinite(logits).all().item()):
            raise FloatingPointError("non-finite action logits during policy data collection")
        logits = logits.masked_fill(~local_mask, -1e9)
        if temperature == 0.0:
            local_action = logits.argmax(dim=1)
        else:
            probabilities = torch.softmax(logits / temperature, dim=1)
            local_action = torch.multinomial(probabilities, 1, generator=generator).squeeze(1)
        actions = source * ACTIONS_PER_SOURCE + local_action
        if not bool(mask.gather(1, actions[:, None]).all().item()):
            raise RuntimeError("policy selected an illegal action")
        return actions


def _resolved_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="number of actions to record")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--env-workers", type=int)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-operations", type=int, help="override checkpoint episode limit")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    if args.steps <= 0:
        parser.error("--steps must be positive")
    if args.num_envs is not None and args.num_envs <= 0:
        parser.error("--num-envs must be positive")
    if args.env_workers is not None and args.env_workers < 0:
        parser.error("--env-workers must be non-negative")
    if args.max_operations is not None and not 1 <= args.max_operations <= MAX_OFFICIAL_STEPS:
        parser.error(f"--max-operations must be in 1..={MAX_OFFICIAL_STEPS}")
    if not 0 <= args.seed_start <= UINT64_MAX:
        parser.error("--seed-start must fit in uint64")
    if not 0 <= args.policy_seed <= UINT64_MAX:
        parser.error("--policy-seed must fit in uint64")
    if args.temperature is not None and (
        not math.isfinite(args.temperature) or args.temperature < 0
    ):
        parser.error("--temperature must be finite and non-negative")
    return args


def run(args: argparse.Namespace) -> dict[str, Any]:
    output = args.output.resolve()
    metadata_path = output.with_suffix(output.suffix + ".json")
    if output.exists() or metadata_path.exists():
        raise FileExistsError(f"output or metadata already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    device = _resolved_device(args.device)
    model, config, progress = _read_checkpoint(args.checkpoint, device)
    num_envs = args.num_envs or int(config.get("num_envs", 64))
    env_workers = (
        args.env_workers if args.env_workers is not None else int(config.get("env_workers", 0))
    )
    temperature = (
        args.temperature
        if args.temperature is not None
        else float(config.get("eval_temperature", 1.0))
    )
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("checkpoint eval_temperature must be finite and non-negative")
    if args.seed_start + num_envs - 1 > UINT64_MAX:
        raise ValueError("initial environment seed range overflows uint64")

    max_operations = (
        args.max_operations
        if args.max_operations is not None
        else int(config.get("max_operations", MAX_OFFICIAL_STEPS))
    )
    if not 1 <= max_operations <= MAX_OFFICIAL_STEPS:
        raise ValueError(f"max_operations must be in 1..={MAX_OFFICIAL_STEPS}")
    environment_config = {
        "fixed_n": config.get("fixed_n"),
        "fixed_k": config.get("fixed_k"),
        "fixed_rho": config.get("fixed_rho"),
        "fixed_beta": config.get("fixed_beta"),
        "max_operations": max_operations,
    }
    seed_cursor = args.seed_start + num_envs
    episode_seeds = [args.seed_start + index for index in range(num_envs)]
    policy_generator = torch.Generator(device=device).manual_seed(args.policy_seed)
    history_length = int(config.get("model_history_length", 0))
    history_state = (
        torch.full((num_envs, history_length), -1, dtype=torch.int32) if history_length else None
    )
    started = time.perf_counter()
    completed_steps = 0
    last_report = 0
    progress_interval = max(1, min(100_000, args.steps // 20))

    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".partial", dir=output.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(file_descriptor, "w+b", buffering=1024 * 1024) as dataset_file:
            dataset_writer = _DatasetWriter(dataset_file, num_envs)
            with RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                num_envs,
                config=environment_config,
                workers=env_workers,
                seed_start=args.seed_start,
                seed_stride=1,
                cwd=PROJECT_ROOT,
            ) as env:
                visualization = env.visualizer_data()
                obs = env.obs
                for slot, (input_text, _output_text) in enumerate(visualization):
                    dataset_writer.start_episode(
                        slot,
                        seed=episode_seeds[slot],
                        input_text=input_text,
                        floor=obs["floor"][slot],
                        nests=obs["nests"][slot],
                    )

                while completed_steps < args.steps:
                    take = min(num_envs, args.steps - completed_steps)
                    active = np.zeros(num_envs, dtype=np.bool_)
                    active[:take] = True
                    observations = _model_observations(obs, device)
                    history = None if history_state is None else history_state.to(device)
                    actions = _pick_actions(
                        model,
                        observations,
                        temperature=temperature,
                        generator=policy_generator,
                        history=history,
                    )
                    action_values = actions.cpu().numpy()

                    for slot in np.flatnonzero(active):
                        slot_index = int(slot)
                        dataset_writer.append(
                            slot_index, obs["stacks"][slot_index], int(action_values[slot_index])
                        )

                    result = env.step_mask(active, action_values)
                    obs = result.obs
                    if history_state is not None:
                        _advance_action_history(
                            history_state,
                            torch.from_numpy(action_values),
                            torch.from_numpy(result.done),
                        )
                    completed_steps += take
                    done = result.done & active
                    for slot in np.flatnonzero(done):
                        dataset_writer.finish_episode(int(slot))

                    if completed_steps < args.steps and done.any():
                        if seed_cursor + num_envs - 1 > UINT64_MAX:
                            raise ValueError("environment seed range overflows uint64")
                        obs = env.reset_done(done, seed_cursor, 1)
                        visualization = env.visualizer_data()
                        for slot in np.flatnonzero(done):
                            slot_index = int(slot)
                            episode_seeds[slot_index] = seed_cursor + slot_index
                            input_text, _output_text = visualization[slot_index]
                            dataset_writer.start_episode(
                                slot_index,
                                seed=episode_seeds[slot_index],
                                input_text=input_text,
                                floor=obs["floor"][slot_index],
                                nests=obs["nests"][slot_index],
                            )
                        seed_cursor += num_envs

                    if (
                        completed_steps - last_report >= progress_interval
                        or completed_steps == args.steps
                    ):
                        elapsed = max(time.perf_counter() - started, 1e-9)
                        print(
                            f"steps={completed_steps}/{args.steps} "
                            f"episodes={dataset_writer.episode_count} "
                            f"rate={completed_steps / elapsed:.0f}/s",
                            flush=True,
                        )
                        last_report = completed_steps

            dataset_writer.finish_all()
            dataset_writer.finalize()
            if dataset_writer.sample_count != completed_steps:
                raise RuntimeError(
                    f"dataset has {dataset_writer.sample_count} samples, expected {completed_steps}"
                )
            episode_count = dataset_writer.episode_count
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)

    dataset_bytes = output.stat().st_size
    elapsed = time.perf_counter() - started
    metadata = {
        "format": "ahc072_policy_teacher_data_v1",
        "dataset_format": MAGIC.decode("ascii"),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_global_step": int(progress.get("global_step", 0)),
        "checkpoint_update": int(progress.get("update", 0)),
        "steps": completed_steps,
        "episodes": episode_count,
        "temperature": temperature,
        "max_operations": max_operations,
        "policy_seed": args.policy_seed,
        "seed_start": args.seed_start,
        "num_envs": num_envs,
        "device": str(device),
        "dataset_bytes": dataset_bytes,
        "elapsed_seconds": elapsed,
    }
    temporary_metadata = metadata_path.with_suffix(metadata_path.suffix + ".partial")
    temporary_metadata.write_text(json.dumps(metadata, indent=2) + "\n")
    os.replace(temporary_metadata, metadata_path)
    print(json.dumps({"output": str(output), **metadata}, ensure_ascii=False), flush=True)
    return metadata


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
