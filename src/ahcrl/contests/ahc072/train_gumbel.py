"""Alternate exact Gumbel AlphaZero data collection and replay learning."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.training import (
    FP32MasterWeights,
    HybridModularOptimizer,
    TrainingProgress,
    TrainingSeedCursor,
    WandbConfig,
    build_optimizer,
    finish_wandb,
    init_wandb,
    prepare_run_dir,
    save_training_checkpoint,
    update_run_state,
    write_config,
)
from ahcrl.training.checkpoint import load_training_checkpoint
from ahcrl.training.config import load_toml_config
from ahcrl.training.metrics import build_completed_episode_score_metrics

from .encoder import ACTION_COUNT
from .gumbel_search import OBSERVATION_KEYS, advance_history, gumbel_search
from .model import GRID_TOWER_ATTENTION_ARCHITECTURE, TOWER_ATTENTION_ARCHITECTURE, PPOModel
from .train_ppo import DEFAULT_CONFIG as PPO_DEFAULT_CONFIG
from .train_ppo import RL_TOOLS_MANIFEST, ROOT, _PPOInferenceMethods, create_model

INHERITED_KEYS = {
    key for key in PPO_DEFAULT_CONFIG if key.startswith("model_") or key.startswith("modula_")
} | {
    "optimizer",
    "gamma",
    "max_operations",
    "seed_start",
    "seed_stride",
    "fixed_n",
    "fixed_k",
    "fixed_rho",
    "fixed_beta",
}
DEFAULT_CONFIG: dict[str, Any] = {
    "lr": PPO_DEFAULT_CONFIG["lr"],
    "weight_decay": 0.0,
    **{key: PPO_DEFAULT_CONFIG[key] for key in INHERITED_KEYS},
    "total_rounds": 1000,
    "num_envs": 64,
    "env_workers": 0,
    "rollout_steps": 128,
    "num_simulations": 16,
    "max_num_considered_actions": 8,
    "inference_batch_size": 512,
    "compile_inference": True,
    "profile_search": False,
    "collection_log_interval_steps": 32,
    "action_chunk_size": 65536,
    "value_scale": 0.1,
    "maxvisit_init": 50.0,
    "replay_rounds": 10,
    "train_epochs": 1,
    "minibatch_size": 512,
    "gradient_accumulation_steps": 4,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "seed": 0,
    "device": "auto",
    "artifact_dir": ROOT / "contests/ahc-072/artifacts/gumbel",
    "checkpoint_interval_rounds": 20,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc072",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": ["ahc072", "gumbel-alphazero"],
}
# Initialization always needs an existing trained actor and critic.
DEFAULT_CONFIG["modula_initialize"] = False
DEFAULT_CONFIG["modula_project"] = False


class ReplayBuffer:
    """FIFO collection rounds, with packed legal-action targets on CPU."""

    def __init__(self, retention: int) -> None:
        if retention < 1:
            raise ValueError("replay retention must be positive")
        self.retention = retention
        self.rounds: list[dict[str, torch.Tensor]] = []

    def __len__(self) -> int:
        return sum(len(shard["returns"]) for shard in self.rounds)

    def append(self, shard: dict[str, torch.Tensor]) -> None:
        self.rounds.append(shard)
        self.rounds = self.rounds[-self.retention :]

    def state_dict(self) -> dict[str, Any]:
        return {"version": 1, "retention": self.retention, "rounds": self.rounds}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> ReplayBuffer:
        if state.get("version") != 1:
            raise ValueError("unsupported replay version")
        buffer = cls(int(state["retention"]))
        for shard in state["rounds"]:
            buffer.append({key: value.cpu() for key, value in shard.items()})
        return buffer

    def batch(self, indices: np.ndarray) -> dict[str, torch.Tensor]:
        boundaries = np.cumsum([len(shard["returns"]) for shard in self.rounds])
        rows = []
        for index in indices:
            shard_id = int(np.searchsorted(boundaries, index, side="right"))
            local = int(index - (boundaries[shard_id - 1] if shard_id else 0))
            rows.append((self.rounds[shard_id], local))
        result = {
            key: torch.stack([shard[key][row] for shard, row in rows])
            for key in ("floor", "nests", "stacks", "history", "returns")
        }
        ids, probabilities = [], []
        mask = torch.zeros((len(rows), ACTION_COUNT), dtype=torch.bool)
        for batch_row, (shard, row) in enumerate(rows):
            start, end = int(shard["offsets"][row]), int(shard["offsets"][row + 1])
            actions = shard["legal_actions"][start:end].long()
            mask[batch_row, actions] = True
            ids.append(actions)
            probabilities.append(shard["policies"][start:end])
        result["action_mask"] = mask
        result["legal_actions"] = torch.cat(ids)
        result["policies"] = torch.cat(probabilities)
        return result


def discounted_returns(
    rewards: np.ndarray,
    done: np.ndarray,
    bootstrap: np.ndarray,
    gamma: float,
) -> np.ndarray:
    returns = np.empty_like(rewards, dtype=np.float32)
    value = bootstrap.astype(np.float32).copy()
    for step in reversed(range(len(rewards))):
        value = rewards[step] + gamma * value * (~done[step])
        returns[step] = value
    return returns


@torch.inference_mode()
def collect_round(
    model: PPOModel,
    env: RustVecEnv,
    histories: np.ndarray,
    seed_cursor: TrainingSeedCursor,
    rng: np.random.Generator,
    config: dict[str, Any],
    device: torch.device,
    reward_std: float,
    inference: Any | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, float | int]]:
    model.eval()
    fields: dict[str, list[np.ndarray]] = {
        key: [] for key in ("floor", "nests", "stacks", "history")
    }
    legal, policies, rewards, dones, scores = [], [], [], [], []
    metrics: dict[str, float | int] = {}
    collection_started = time.perf_counter()
    for collected_step in range(1, config["rollout_steps"] + 1):
        for key in ("floor", "nests", "stacks"):
            fields[key].append(env.obs[key].copy())
        fields["history"].append(histories.copy())
        output = gumbel_search(
            model,
            env,
            histories,
            rng=rng,
            device=device,
            reward_std=reward_std,
            profile_search=config["profile_search"],
            inference=inference,
            **{
                key: config[key]
                for key in (
                    "num_simulations",
                    "max_num_considered_actions",
                    "inference_batch_size",
                    "action_chunk_size",
                    "gamma",
                    "value_scale",
                    "maxvisit_init",
                )
            },
        )
        legal.extend(output.legal_actions)
        policies.extend(output.policies)
        for key, value in output.metrics.items():
            if key in {"depth_max", "max_leaf_batch"}:
                metrics[key] = max(metrics.get(key, 0.0), value)
            else:
                metrics[key] = metrics.get(key, 0.0) + value
        result = env.step(output.actions)
        rewards.append(result.reward.copy() / reward_std)
        dones.append(result.done.copy())
        scores.append(result.score.copy())
        for slot, action in enumerate(output.actions):
            histories[slot] = advance_history(histories[slot], int(action))
        histories[result.done] = -1
        if result.done.any():
            env.reset_done(
                result.done, seed_cursor.allocate_block(env.num_envs), config["seed_stride"]
            )
        interval = config["collection_log_interval_steps"]
        if interval and collected_step % interval == 0:
            print(
                f"phase=collect progress={collected_step}/{config['rollout_steps']} "
                f"wall={time.perf_counter() - collection_started:.2f}s "
                f"infer={metrics.get('timing/search/inference_seconds', 0.0):.2f}s "
                f"env={metrics.get('timing/search/env_expand_seconds', 0.0):.2f}s "
                f"tree={metrics.get('timing/search/tree_seconds', 0.0):.2f}s",
                flush=True,
            )
    tensors = tuple(torch.from_numpy(env.obs[key].copy()).to(device) for key in OBSERVATION_KEYS)
    bootstrap = model.value_predictions(*tensors).float().cpu().numpy()
    if not np.isfinite(bootstrap).all():
        raise FloatingPointError("non-finite value at collection boundary")
    returns = discounted_returns(np.stack(rewards), np.stack(dones), bootstrap, config["gamma"])
    shard = {key: torch.from_numpy(np.concatenate(values)) for key, values in fields.items()}
    shard["returns"] = torch.from_numpy(returns.reshape(-1))
    shard["offsets"] = torch.from_numpy(
        np.concatenate(([0], np.cumsum([len(ids) for ids in legal])))
    )
    # The 57,600 raw action IDs fit in uint16; convert to int64 only for indexing.
    shard["legal_actions"] = torch.from_numpy(np.concatenate(legal).astype(np.uint16))
    shard["policies"] = torch.from_numpy(np.concatenate(policies))
    metrics["depth_mean"] /= config["rollout_steps"]
    metrics["mean_reward"] = float(np.mean(rewards) * reward_std)
    metrics["completed_episodes"] = float(np.sum(dones))
    metrics.update(
        build_completed_episode_score_metrics(
            torch.from_numpy(np.stack(scores)), torch.from_numpy(np.stack(dones))
        )
    )
    return shard, metrics


def replay_loss(
    model: PPOModel,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    value_coef: float,
    action_chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    obs = tuple(batch[key].to(device) for key in OBSERVATION_KEYS)
    history = batch["history"].to(device) if batch["history"].shape[1] else None
    _, actions, logp = model.joint_action_log_probs(
        *obs,
        history=history,
        action_chunk_size=action_chunk_size,
    )
    if not torch.equal(actions, batch["legal_actions"].to(device)):
        raise ValueError("replay target and current legal action ordering disagree")
    policy_loss = -(batch["policies"].to(device) * logp).sum() / len(batch["returns"])
    value = model.value_predictions(*obs).float()
    value_loss = nn.functional.mse_loss(value, batch["returns"].to(device))
    return policy_loss + value_coef * value_loss, policy_loss, value_loss


def train_replay(
    model: PPOModel,
    master: FP32MasterWeights,
    optimizer: Any,
    buffer: ReplayBuffer,
    rng: np.random.Generator,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    model.train()
    totals = np.zeros(2, dtype=np.float64)
    seen = updates = 0
    for _ in range(config["train_epochs"]):
        order = rng.permutation(len(buffer))
        for start in range(0, len(order), config["minibatch_size"]):
            selected = order[start : start + config["minibatch_size"]]
            optimizer.zero_grad(set_to_none=True)
            model.zero_grad(set_to_none=True)
            micro_size = math.ceil(len(selected) / config["gradient_accumulation_steps"])
            for micro_start in range(0, len(selected), micro_size):
                ids = selected[micro_start : micro_start + micro_size]
                loss, policy_loss, value_loss = replay_loss(
                    model,
                    buffer.batch(ids),
                    device,
                    config["value_coef"],
                    config["action_chunk_size"],
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("non-finite Gumbel replay loss")
                (loss * (len(ids) / len(selected))).backward()
                totals += np.asarray(
                    [float(policy_loss.detach()), float(value_loss.detach())]
                ) * len(ids)
                seen += len(ids)
            master.copy_gradients_from_model()
            bad = master.first_nonfinite_gradient()
            if bad is not None:
                raise FloatingPointError(f"non-finite Gumbel gradient: {bad}")
            if not isinstance(optimizer, HybridModularOptimizer):
                nn.utils.clip_grad_norm_(master.parameters, config["max_grad_norm"])
            optimizer.step()
            master.copy_master_to_model()
            updates += 1
    return {
        "policy_loss": totals[0] / seen,
        "value_loss": totals[1] / seen,
        "optimizer_updates": float(updates),
        "samples": float(seen),
    }


def _load_payload(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format_version") != 1:
        raise ValueError("unsupported training checkpoint")
    if not isinstance(payload.get("model"), dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("checkpoint must contain model weights and configuration")
    return payload


def frozen_reward_std(payload: dict[str, Any]) -> float:
    extras = payload.get("extras", {})
    if "gumbel" in extras:
        state = extras["gumbel"]
        if state.get("version") != 1:
            raise ValueError("unsupported Gumbel checkpoint version")
        std = float(state["reward_std"])
        if not math.isfinite(std) or std <= 0:
            raise ValueError("invalid saved Gumbel reward scale")
        return std
    if not payload["config"].get("reward_scale", False):
        return 1.0
    scaler = extras.get("reward_scaler")
    if not isinstance(scaler, dict) or scaler.get("count", 0) <= 0:
        raise ValueError("PPO reward scaling requires a populated saved reward scaler")
    std = max(math.sqrt(float(scaler["m2"]) / int(scaler["count"])), float(scaler["epsilon"]))
    if not math.isfinite(std) or std <= 0:
        raise ValueError("invalid saved reward scale")
    return std


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--init-checkpoint", type=Path)
    source.add_argument("--resume-dir", type=Path)
    for key, value in DEFAULT_CONFIG.items():
        kwargs: dict[str, Any] = {"default": argparse.SUPPRESS}
        if isinstance(value, bool):
            kwargs["action"] = argparse.BooleanOptionalAction
        elif isinstance(value, list):
            kwargs.update(type=str, nargs="*")
        elif value is None:
            kwargs["type"] = (
                int
                if key in {"fixed_n", "fixed_k"}
                else (float if key in {"fixed_rho", "fixed_beta"} else str)
            )
        else:
            kwargs["type"] = type(value) if not isinstance(value, Path) else Path
        parser.add_argument("--" + key.replace("_", "-"), **kwargs)
    cli = vars(parser.parse_args(argv))
    path = cli["init_checkpoint"] or cli["resume_dir"] / "checkpoint_latest.pt"
    payload = _load_payload(path)
    config = dict(DEFAULT_CONFIG)
    if cli["resume_dir"] is not None:
        if "gumbel" not in payload.get("extras", {}):
            raise ValueError("--resume-dir requires a Gumbel run; use --init-checkpoint for PPO")
        config.update(payload["config"])
    else:
        config.update(
            {key: payload["config"][key] for key in INHERITED_KEYS if key in payload["config"]}
        )
    file_config = (
        load_toml_config(cli["config"], defaults=DEFAULT_CONFIG)
        if cli["config"] is not None
        else {}
    )
    if cli["init_checkpoint"] is not None and "lr" not in cli and "lr" not in file_config:
        raise ValueError("Gumbel initialization requires an explicit lr in config or --lr")
    config.update(file_config)
    config.update({key: value for key, value in cli.items() if key in DEFAULT_CONFIG})
    config["artifact_dir"] = Path(config["artifact_dir"])
    if config["device"] == "auto":
        config["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if config["device"].startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    for key in (
        "total_rounds",
        "num_envs",
        "rollout_steps",
        "num_simulations",
        "max_num_considered_actions",
        "inference_batch_size",
        "action_chunk_size",
        "replay_rounds",
        "train_epochs",
        "minibatch_size",
        "gradient_accumulation_steps",
        "checkpoint_interval_rounds",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if config["max_num_considered_actions"] > config["num_simulations"]:
        raise ValueError("root candidates cannot exceed the simulation budget")
    if config["model_architecture"] not in {
        TOWER_ATTENTION_ARCHITECTURE,
        GRID_TOWER_ATTENTION_ARCHITECTURE,
    }:
        raise ValueError("Gumbel training requires a tower/grid attention checkpoint")
    for key in (key for key in INHERITED_KEYS if key.startswith("model_")):
        if config[key] != payload["config"].get(key, PPO_DEFAULT_CONFIG[key]):
            raise ValueError(f"checkpoint model configuration cannot change: {key}")
    if config["modula_project"]:
        raise ValueError("Gumbel transfer does not project pretrained weights")
    config["modula_initialize"] = False
    if "seed_cursor" in payload.get("extras", {}):
        for key in ("seed_start", "seed_stride"):
            if config[key] != payload["extras"]["seed_cursor"][key]:
                raise ValueError(f"checkpoint seed configuration cannot change: {key}")
    if type(config["env_workers"]) is not int or config["env_workers"] < 0:
        raise ValueError("env_workers must be a nonnegative integer")
    if (
        type(config["collection_log_interval_steps"]) is not int
        or config["collection_log_interval_steps"] < 0
    ):
        raise ValueError("collection_log_interval_steps must be a nonnegative integer")
    if not math.isfinite(config["gamma"]) or not 0 < config["gamma"] <= 1:
        raise ValueError("gamma must be in (0, 1]")
    if not 1 <= config["max_operations"] <= 100_000:
        raise ValueError("max_operations must be in 1..100000")
    for key in ("value_coef", "maxvisit_init", "weight_decay"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("lr", "value_scale", "max_grad_norm"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cli["resume_dir"] is not None:
        mutable = {
            "total_rounds",
            "device",
            "artifact_dir",
            "env_workers",
            "inference_batch_size",
            "action_chunk_size",
            "compile_inference",
            "profile_search",
            "collection_log_interval_steps",
            "checkpoint_interval_rounds",
            "wandb_enabled",
            "wandb_name",
            "wandb_mode",
        }
        for key in DEFAULT_CONFIG.keys() - mutable:
            if config[key] != payload["config"].get(key, DEFAULT_CONFIG[key]):
                raise ValueError(f"Gumbel resume configuration cannot change: {key}")
    return argparse.Namespace(
        **config, init_checkpoint=cli["init_checkpoint"], resume_dir=cli["resume_dir"]
    )


def train(args: argparse.Namespace) -> Path:
    config = {key: getattr(args, key) for key in DEFAULT_CONFIG}
    device = torch.device(config["device"])
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    source = args.init_checkpoint or args.resume_dir / "checkpoint_latest.pt"
    payload = _load_payload(source)
    model = create_model(argparse.Namespace(**config), device)
    model.load_state_dict(payload["model"], strict=True)
    master = FP32MasterWeights(model)
    if "master_weights" in payload.get("extras", {}):
        master.load_state_dict(payload["extras"]["master_weights"])
        master.copy_master_to_model()
    optimizer = build_optimizer(model=model, master_weights=master, config=config)
    reward_std = frozen_reward_std(payload)
    buffer = ReplayBuffer(config["replay_rounds"])
    cursor = TrainingSeedCursor(config["seed_start"], config["seed_stride"])
    if "seed_cursor" in payload.get("extras", {}):
        saved_cursor = payload["extras"]["seed_cursor"]
        cursor = TrainingSeedCursor(
            saved_cursor["seed_start"], saved_cursor["seed_stride"], saved_cursor["next_seed_start"]
        )
    global_step = completed_rounds = optimizer_updates = 0
    provenance = {"checkpoint": str(source.resolve()), "progress": payload.get("progress", {})}
    if args.resume_dir is not None:
        # Replay can be much larger than VRAM: deserialize the entire payload
        # on CPU; model/optimizer loaders move their own tensors as needed.
        loaded = load_training_checkpoint(
            source, model=model, optimizer=optimizer, device=torch.device("cpu")
        )
        master.load_state_dict(loaded.extras["master_weights"])
        master.copy_master_to_model()
        state = loaded.extras["gumbel"]
        buffer = ReplayBuffer.from_state(state["replay"])
        rng.bit_generator.state = state["search_rng"]
        global_step = loaded.progress.global_step
        completed_rounds = loaded.progress.update
        optimizer_updates = state["optimizer_updates"]
        provenance = state["source_ppo"]
        if device.type == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    if completed_rounds >= config["total_rounds"]:
        raise ValueError("total_rounds must exceed the completed rounds")
    run_dir = prepare_run_dir(artifact_dir=config["artifact_dir"], resume_dir=None)
    saved_config = {
        key: str(value) if isinstance(value, Path) else value for key, value in config.items()
    }
    write_config(run_dir, saved_config)
    (run_dir / "resume.json").write_text(
        json.dumps(
            {
                "source_checkpoint": str(source.resolve()),
                "source_ppo": provenance,
                "global_step": global_step,
                "round": completed_rounds,
                "reward_std": reward_std,
            },
            indent=2,
        )
        + "\n"
    )
    wandb_run = init_wandb(
        WandbConfig(
            enabled=config["wandb_enabled"],
            project=config["wandb_project"],
            entity=config["wandb_entity"],
            name=config["wandb_name"],
            mode=config["wandb_mode"],
            tags=config["wandb_tags"],
        ),
        resolved_config=saved_config,
        run_id=None,
    )
    histories = np.full((config["num_envs"], config["model_history_length"]), -1, dtype=np.int64)
    # Reuse the PPO's compiled actor context and critic; checkpoint weights
    # remain owned by the raw model, which is also used for learning.
    inference = (
        _PPOInferenceMethods(model, compile_model=True)
        if config["compile_inference"] and device.type == "cuda"
        else None
    )
    env_config = {
        key: config[key]
        for key in ("fixed_n", "fixed_k", "fixed_rho", "fixed_beta", "max_operations")
    }
    print(f"gumbel run={run_dir} source={source} reward_std={reward_std:.8g}", flush=True)
    try:
        with RustVecEnv(
            cargo_server_command(RL_TOOLS_MANIFEST),
            config["num_envs"],
            config=env_config,
            workers=config["env_workers"],
            seed_start=cursor.allocate_block(config["num_envs"]),
            seed_stride=config["seed_stride"],
            cwd=ROOT,
        ) as env:
            for round_id in range(completed_rounds + 1, config["total_rounds"] + 1):
                started = time.perf_counter()
                print(f"phase=collect round={round_id} step={global_step}", flush=True)
                shard, search_metrics = collect_round(
                    model,
                    env,
                    histories,
                    cursor,
                    rng,
                    config,
                    device,
                    reward_std,
                    inference=inference,
                )
                collected = time.perf_counter()
                buffer.append(shard)
                global_step += len(shard["returns"])
                print(f"phase=learn round={round_id} replay_samples={len(buffer)}", flush=True)
                losses = train_replay(model, master, optimizer, buffer, rng, config, device)
                optimizer_updates += int(losses["optimizer_updates"])
                learned = time.perf_counter()
                checkpoint = None
                if (
                    round_id % config["checkpoint_interval_rounds"] == 0
                    or round_id == config["total_rounds"]
                ):
                    checkpoint = save_training_checkpoint(
                        run_dir,
                        model=model,
                        optimizer=optimizer,
                        config=saved_config,
                        progress=TrainingProgress(global_step=global_step, update=round_id),
                        extras={
                            "master_weights": master.state_dict(),
                            "seed_cursor": cursor.state_dict(),
                            "gumbel": {
                                "version": 1,
                                "reward_std": reward_std,
                                "optimizer_updates": optimizer_updates,
                                "source_ppo": provenance,
                                "search_rng": rng.bit_generator.state,
                                "replay": buffer.state_dict(),
                                "cuda_rng": torch.cuda.get_rng_state_all()
                                if device.type == "cuda"
                                else None,
                            },
                        },
                    )
                metrics = {
                    "summary/cumulative_env_steps": global_step,
                    "train/round": round_id,
                    "train/optimizer_updates": optimizer_updates,
                    "replay/samples": len(buffer),
                    "replay/rounds": len(buffer.rounds),
                    "timing/collect_seconds": collected - started,
                    "timing/learn_seconds": learned - collected,
                    **{
                        key if key.startswith(("episode/", "timing/")) else f"search/{key}": value
                        for key, value in search_metrics.items()
                    },
                    **{f"train/{key}": value for key, value in losses.items()},
                }
                with (run_dir / "metrics.jsonl").open("a") as file:
                    file.write(json.dumps(metrics) + "\n")
                if wandb_run is not None:
                    wandb_run.log(metrics)
                update_run_state(
                    run_dir,
                    global_step=global_step,
                    update=round_id,
                    wandb_run_id=None if wandb_run is None else wandb_run.id,
                )
                episode_suffix = f"episodes={metrics['episode/completed_count']}"
                if "episode/score_mean" in metrics:
                    episode_suffix += "".join(
                        f" score_{stat}={metrics[f'episode/score_{stat}']:.2f}"
                        for stat in ("mean", "min", "max", "std")
                    )
                print(
                    f"phase=gumbel round={round_id} step={global_step} "
                    f"collect={collected - started:.2f}s learn={learned - collected:.2f}s "
                    f"policy_loss={losses['policy_loss']:.5f} "
                    f"value_loss={losses['value_loss']:.5f} "
                    f"infer={metrics.get('timing/search/inference_seconds', 0.0):.2f}s "
                    f"env={metrics.get('timing/search/env_expand_seconds', 0.0):.2f}s "
                    f"tree={metrics.get('timing/search/tree_seconds', 0.0):.2f}s "
                    f"{episode_suffix} "
                    f"replay={len(buffer)} checkpoint={checkpoint}",
                    flush=True,
                )
    finally:
        finish_wandb(wandb_run)
    return run_dir


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
