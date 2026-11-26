"""Behavior cloning of the Rust group teacher, with held-out rollout evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from ahcrl.training import (
    FP32MasterWeights,
    HybridModularOptimizer,
    TrainingProgress,
    WandbConfig,
    build_evaluation_metrics,
    build_optimizer,
    config_for_save,
    finish_wandb,
    init_wandb,
    load_latest_training_checkpoint,
    prepare_run_dir,
    resolve_config,
    save_training_checkpoint,
    write_config,
    write_visualizer_artifacts,
)

from .encoder import FINISH_ACTION, PAPERS
from .evaluate import ROOT, evaluate
from .model import ARCHITECTURE, PPOModel
from .teacher_data import EpisodeSubset, TeacherDataset, split_episodes

DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": str(ROOT / "contests/ahc-074/artifacts/teacher.bin"),
    "artifact_dir": str(ROOT / "contests/ahc-074/artifacts/supervised"),
    "device": "auto",
    "cpu_threads": 1,
    "compile": True,
    "epochs": 20,
    "steps_per_epoch": 1000,
    "batch_size": 256,
    "log_interval_steps": 50,
    "validation_batches": 32,
    "validation_fraction": 0.1,
    "seed": 42,
    "optimizer": "modula",
    "lr": 0.0005,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_initialize": True,
    "modula_project": False,
    "modula_diagnostics_interval": 100,
    "max_grad_norm": 1.0,
    "model_architecture": ARCHITECTURE,
    "model_accumulator_dim": 256,
    "model_hidden_dim": 32,
    "design_iterations": 40_000,
    "design_beam_depth": 4,
    "shaping_coef": 1.0,
    "max_moves_per_order": 384,
    "env_workers": 0,
    "eval_enabled": True,
    "eval_seed_start": 1000000,
    "eval_seed_num": 4,
    "eval_seed_stride": 1,
    "eval_num_envs": 4,
    "eval_temperature": 0.0,
    "eval_interval_epochs": 1,
    "wandb_enabled": True,
    "wandb_project": "ahcrl-meta-ahc074",
    "wandb_name": "ahc074-supervised",
    "wandb_mode": "online",
    "wandb_tags": ["ahc074", "supervised"],
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--resume-dir", type=Path)
    for key, value in DEFAULT_CONFIG.items():
        option = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            parser.add_argument(
                option, action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS
            )
        elif isinstance(value, list):
            parser.add_argument(option, nargs="*", default=argparse.SUPPRESS)
        else:
            parser.add_argument(option, type=type(value), default=argparse.SUPPRESS)
    cli = vars(parser.parse_args(argv))
    path, resume = cli.pop("config"), cli.pop("resume_dir")
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=path,
        resume_dir=resume,
        allowed_resume_override_keys=(
            "epochs",
            "device",
            "compile",
            "cpu_threads",
            "artifact_dir",
            "log_interval_steps",
            "wandb_enabled",
            "wandb_project",
            "wandb_name",
            "wandb_mode",
            "wandb_tags",
        ),
        path_keys=("dataset", "artifact_dir"),
    )
    for key in (
        "epochs",
        "steps_per_epoch",
        "batch_size",
        "log_interval_steps",
        "validation_batches",
        "cpu_threads",
        "model_accumulator_dim",
        "model_hidden_dim",
        "eval_seed_num",
        "eval_seed_stride",
        "eval_num_envs",
        "eval_interval_epochs",
        "max_moves_per_order",
        "modula_diagnostics_interval",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "eval_seed_start", "env_workers"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("lr", "max_grad_norm"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not 0 < config["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be between zero and one")
    if config["optimizer"] not in ("modula", "adamw"):
        raise ValueError("unknown optimizer")
    if not 0 <= config["modula_momentum"] < 1:
        raise ValueError("invalid momentum")
    for key in ("weight_decay", "shaping_coef", "eval_temperature"):
        if not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if config["max_moves_per_order"] > 384:
        raise ValueError("max_moves_per_order must not exceed 384")
    if type(config["design_iterations"]) is not int or config["design_iterations"] < 0:
        raise ValueError("design_iterations must be nonnegative")
    if type(config["design_beam_depth"]) is not int or not 0 <= config["design_beam_depth"] <= 4:
        raise ValueError("design_beam_depth must be in 0..=4")
    if config["model_architecture"] != ARCHITECTURE:
        raise ValueError("model_architecture must be staircase_local_nnue_v1")
    if not isinstance(config["wandb_tags"], list) or any(
        not isinstance(tag, str) for tag in config["wandb_tags"]
    ):
        raise ValueError("wandb_tags must be a list of strings")
    return argparse.Namespace(**config, resume_dir=resume)


def cloning_loss(logits: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Cross entropy over 81 moves and Stop in the externally selected group.

    BC and PPO share this local distribution. Group scheduling is performed by
    the environment, so no probability mass or loss is assigned to group choice.
    """
    loss = F.cross_entropy(logits, actions, reduction="none")
    predicted = logits.argmax(-1)
    paper_correct = predicted // PAPERS == actions // PAPERS
    depth_correct = (predicted % PAPERS == actions % PAPERS) | (actions == FINISH_ACTION)
    metrics = torch.stack(
        (
            loss.detach(),
            paper_correct.float(),
            depth_correct.float(),
            (predicted == actions).float(),
        ),
        -1,
    )
    return loss.mean(), metrics


def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    config = config_for_save(vars(args), runtime_keys=("resume_dir",))
    dataset = TeacherDataset(args.dataset)
    run = None
    try:
        if (dataset.design_iterations, dataset.design_beam_depth) != (
            args.design_iterations,
            args.design_beam_depth,
        ):
            raise ValueError("teacher/evaluation design search settings differ")
        # Reserve rollout seeds even when rollout evaluation is temporarily disabled.
        excluded = {
            args.eval_seed_start + i * args.eval_seed_stride for i in range(args.eval_seed_num)
        }
        train_ids, val_ids, excluded_ids = split_episodes(
            dataset, args.validation_fraction, args.seed, excluded
        )
        with args.dataset.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        split = {
            "sha256": digest,
            "dataset": str(args.dataset.resolve()),
            "bytes": args.dataset.stat().st_size,
            "episodes": dataset.episodes,
            "train": train_ids,
            "validation": val_ids,
            "excluded": excluded_ids,
        }
        if args.resume_dir:
            previous_split = json.loads((args.resume_dir / "split.json").read_text())
            if previous_split != json.loads(json.dumps(split)):
                raise ValueError("resume dataset or split changed")
        train = EpisodeSubset(dataset, train_ids)
        validation = EpisodeSubset(dataset, val_ids)
        model = PPOModel(args.model_accumulator_dim, args.model_hidden_dim).to(device)
        masters = FP32MasterWeights(model)
        optimizer = build_optimizer(model=model, master_weights=masters, config=config)
        epoch = global_step = optimizer_steps = 0
        best_loss = best_score = math.inf
        if args.resume_dir:
            saved = load_latest_training_checkpoint(
                args.resume_dir, model=model, optimizer=optimizer, device=device
            )
            masters.load_state_dict(saved.extras["master_weights"])
            masters.copy_master_to_model()
            epoch, global_step = saved.progress.update, saved.progress.global_step
            optimizer_steps = saved.extras["optimizer_steps"]
            best_loss, best_score = saved.extras["best_loss"], saved.extras["best_score"]
            if args.epochs <= epoch:
                raise ValueError("epochs must exceed the resumed checkpoint epoch")
        elif args.modula_initialize and isinstance(optimizer, HybridModularOptimizer):
            optimizer.initialize_modular_parameters()
            masters.copy_master_to_model()
        run_dir = prepare_run_dir(artifact_dir=args.artifact_dir, resume_dir=None)
        write_config(run_dir, config)
        if args.resume_dir:
            for name in ("checkpoint_best_nll.pt", "checkpoint_best_score.pt"):
                if (args.resume_dir / name).exists():
                    shutil.copy2(args.resume_dir / name, run_dir / name)
        run = init_wandb(
            WandbConfig(
                args.wandb_enabled,
                args.wandb_project,
                None,
                args.wandb_name,
                args.wandb_mode,
                args.wandb_tags,
            ),
            resolved_config=config,
            run_id=None,
            step_metric="train/optimizer_steps",
        )
        (run_dir / "split.json").write_text(json.dumps(split, indent=2) + "\n")
        print(f"run_dir={run_dir}", flush=True)
        forward = torch.compile(model.policy) if args.compile else model.policy
        started = time.perf_counter()

        def log_record(record: dict[str, Any]) -> None:
            with (run_dir / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(record) + "\n")
            if run is not None:
                run.log(record)
            print(json.dumps(record), flush=True)

        while epoch < args.epochs:
            sampler = RandomSampler(
                train,
                replacement=True,
                num_samples=args.steps_per_epoch * args.batch_size,
                generator=torch.Generator().manual_seed(args.seed + epoch),
            )
            train_loader = DataLoader(train, sampler=sampler, batch_size=args.batch_size)
            validation_loader = DataLoader(
                validation,
                batch_size=args.batch_size,
                sampler=RandomSampler(
                    validation,
                    replacement=True,
                    num_samples=min(len(validation), args.validation_batches * args.batch_size),
                    generator=torch.Generator().manual_seed(args.seed),
                ),
            )
            summaries = {}
            for phase, loader in (("train", train_loader), ("validation", validation_loader)):
                model.policy.train(phase == "train")
                total = torch.zeros(4, device=device)
                count = 0
                window_total = torch.zeros(4, device=device)
                window_count = 0
                with torch.set_grad_enabled(phase == "train"):
                    for batch in loader:
                        order, target, global_features, group, actions = [
                            t.to(device) for t in batch
                        ]
                        logits = forward(order, target, global_features, group)
                        loss, metrics = cloning_loss(logits, actions)
                        if not torch.isfinite(loss):
                            raise FloatingPointError("nonfinite cloning loss")
                        if phase == "train":
                            model.zero_grad(set_to_none=True)
                            loss.backward()
                            masters.copy_gradients_from_model()
                            torch.nn.utils.clip_grad_norm_(
                                masters.parameters, args.max_grad_norm, error_if_nonfinite=True
                            )
                            optimizer.step()
                            masters.copy_master_to_model()
                            global_step += len(actions)
                            optimizer_steps += 1
                            window_total += metrics.sum(0)
                            window_count += len(actions)
                            if optimizer_steps % args.log_interval_steps == 0:
                                values = (window_total / window_count).tolist()
                                log_record(
                                    {
                                        "train/optimizer_steps": optimizer_steps,
                                        "train/env_steps": global_step,
                                        "global_step": global_step,
                                        "epoch": epoch + 1,
                                        **dict(
                                            zip(
                                                (
                                                    "train/nll",
                                                    "train/paper_accuracy",
                                                    "train/depth_accuracy",
                                                    "train/action_accuracy",
                                                ),
                                                values,
                                                strict=True,
                                            )
                                        ),
                                    }
                                )
                                window_total.zero_()
                                window_count = 0
                        total += metrics.sum(0)
                        count += len(actions)
                summaries.update(
                    zip(
                        (
                            f"{phase}/{key}"
                            for key in (
                                "nll",
                                "paper_accuracy",
                                "depth_accuracy",
                                "action_accuracy",
                            )
                        ),
                        (total / count).tolist(),
                        strict=True,
                    )
                )
            epoch += 1
            model.eval()
            record: dict[str, Any] = {
                "epoch": epoch,
                "global_step": global_step,
                "train/optimizer_steps": optimizer_steps,
                "train/env_steps": global_step,
                "elapsed_seconds": time.perf_counter() - started,
                **summaries,
            }
            improved_loss = summaries["validation/nll"] < best_loss
            best_loss = min(best_loss, summaries["validation/nll"])
            improved_score = False
            if args.eval_enabled and (
                epoch % args.eval_interval_epochs == 0 or epoch == args.epochs
            ):
                result, details = evaluate(config, model.policy, device)
                score = float(result.summary()["mean"])
                improved_score = score < best_score
                best_score = min(score, best_score)
                record.update(
                    {
                        **build_evaluation_metrics(result, temperature=args.eval_temperature),
                        "eval/seed_scores": result.seed_scores,
                        **details,
                    }
                )
                write_visualizer_artifacts(run_dir, global_step=global_step, result=result)
            path = save_training_checkpoint(
                run_dir,
                model=model,
                optimizer=optimizer,
                config=config,
                progress=TrainingProgress(global_step, epoch),
                extras={
                    "master_weights": masters.state_dict(),
                    "best_loss": best_loss,
                    "best_score": best_score,
                    "optimizer_steps": optimizer_steps,
                },
            )
            if improved_loss:
                shutil.copy2(path, run_dir / "checkpoint_best_nll.pt")
            if improved_score:
                shutil.copy2(path, run_dir / "checkpoint_best_score.pt")
            log_record(record)
        return run_dir
    finally:
        finish_wandb(run)
        dataset.close()


if __name__ == "__main__":
    main()
