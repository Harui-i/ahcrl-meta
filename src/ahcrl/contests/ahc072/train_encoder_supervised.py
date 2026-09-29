"""Train and diagnose AHC072 encoders without running game policies."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from ahcrl.training import (
    FP32MasterWeights,
    HybridModularOptimizer,
    WandbConfig,
    build_optimizer,
    config_for_save,
    finish_wandb,
    init_wandb,
    optimizer_metrics,
    prepare_run_dir,
    resolve_config,
    write_config,
)

from .encoder_supervised import (
    CLASSIFICATION_TASKS,
    ENCODER_FORMAT,
    ENCODER_KEYS,
    TASK_CLASSES,
    EncoderDataset,
    EncoderNetwork,
    FeatureMetrics,
    build_targets,
    check_probe_split,
    dataset_info,
    episode_indices,
    flat_metrics,
    split_seeds,
    task_losses,
)
from .model import FEATURE_STAGES, POOLING_MODES
from .route_labels import RouteLabels
from .teacher_data import TeacherDataset

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG: dict[str, Any] = {
    "dataset": ROOT / "contests/ahc-072/artifacts/teacher/teacher_data.bin",
    "artifact_dir": ROOT / "contests/ahc-072/artifacts/encoder_supervised",
    "learning_mode": "direct",
    "encoder_checkpoint": None,
    "source_config": None,
    "source_split": None,
    "feature_stage": "spatial",
    "head": "linear",
    "head_hidden": 64,
    "tasks": list(CLASSIFICATION_TASKS),
    "route_labels": None,
    "epochs": 1,
    "batch_size": 256,
    "num_workers": 0,
    "seed": 0,
    "split_seed": 0,
    "holdout_fraction": 0.1,
    "device": "auto",
    "log_interval_steps": 100,
    "validation_interval_steps": 1000,
    "max_train_steps": 0,
    "benchmark_warmup": 10,
    "benchmark_iterations": 100,
    "optimizer": "modula",
    "initialization": "optimizer",
    "lr": 0.3,
    "weight_decay": 0.0,
    "modula_momentum": 0.95,
    "modula_nesterov": False,
    "modula_diagnostics_interval": 10,
    "modula_initialize": True,
    "modula_project": False,
    "max_grad_norm": 0.5,
    "model_context": "none",
    "model_attention_blocks": 2,
    "model_attention_heads": 4,
    "model_attention_scaling": "inverse_dim",
    "model_channels": 64,
    "model_blocks": 2,
    "model_sequence_blocks": 2,
    "model_pooling": "mean+max",
    "model_top_passthrough": True,
    "model_bottom_passthrough": False,
    "model_height_input": True,
    "model_occupied_input": True,
    "wandb_enabled": False,
    "wandb_project": "ahcrl-meta-ahc072",
    "wandb_entity": None,
    "wandb_name": None,
    "wandb_mode": "online",
    "wandb_tags": ["ahc072", "encoder-supervised"],
}
PATH_KEYS = (
    "dataset",
    "artifact_dir",
    "encoder_checkpoint",
    "source_config",
    "source_split",
    "route_labels",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    for key, default in DEFAULT_CONFIG.items():
        option = "--" + key.replace("_", "-")
        if isinstance(default, bool):
            parser.add_argument(option, dest=key, action="store_true", default=argparse.SUPPRESS)
            parser.add_argument(
                "--no-" + key.replace("_", "-"),
                dest=key,
                action="store_false",
                default=argparse.SUPPRESS,
            )
        elif isinstance(default, list):
            parser.add_argument(option, nargs="+", default=argparse.SUPPRESS)
        else:
            value_type = Path if key in PATH_KEYS else str if default is None else type(default)
            parser.add_argument(option, type=value_type, default=argparse.SUPPRESS)
    cli = vars(parser.parse_args(argv))
    config = resolve_config(
        DEFAULT_CONFIG,
        cli_values=cli,
        config_path=cli.pop("config", None),
        resume_dir=None,
        allowed_resume_override_keys=(),
        path_keys=PATH_KEYS,
    )
    choices = {
        "learning_mode": ("direct", "probe"),
        "feature_stage": FEATURE_STAGES,
        "head": ("linear", "mlp"),
        "model_pooling": POOLING_MODES,
        "model_context": ("none", "attention"),
        "optimizer": ("modula", "adamw"),
        "initialization": ("optimizer", "modula"),
        "model_attention_scaling": ("inverse_dim", "inverse_sqrt_dim"),
    }
    for key, allowed in choices.items():
        if config[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}")
    for key in (
        "epochs",
        "batch_size",
        "head_hidden",
        "model_channels",
        "model_blocks",
        "model_sequence_blocks",
        "model_attention_blocks",
        "model_attention_heads",
        "log_interval_steps",
        "validation_interval_steps",
        "benchmark_iterations",
        "modula_diagnostics_interval",
    ):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("num_workers", "max_train_steps", "benchmark_warmup", "seed", "split_seed"):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key, default in DEFAULT_CONFIG.items():
        if isinstance(default, bool) and not isinstance(config[key], bool):
            raise ValueError(f"{key} must be boolean")
    for key in ("lr", "max_grad_norm"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    if not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    if not 0 < config["holdout_fraction"] < 1:
        raise ValueError("holdout_fraction must be between zero and one")
    if not 0 <= config["modula_momentum"] < 1:
        raise ValueError("modula_momentum must be in [0, 1)")
    tasks = config["tasks"]
    if (
        not isinstance(tasks, list)
        or not tasks
        or len(set(tasks)) != len(tasks)
        or set(tasks) - TASK_CLASSES.keys()
    ):
        raise ValueError("tasks must be a nonempty list of distinct supported task names")
    if {"route_distance", "route_first"}.intersection(tasks) and config["route_labels"] is None:
        raise ValueError("routing tasks require --route-labels")
    if config["model_context"] == "attention" and (
        config["feature_stage"] != "spatial"
        or config["model_channels"] % config["model_attention_heads"]
    ):
        raise ValueError("attention requires spatial stage and heads dividing channels")
    if config["learning_mode"] == "probe" and config["encoder_checkpoint"] is None:
        raise ValueError("probe requires --encoder-checkpoint")
    if config["learning_mode"] == "direct" and any(
        config[key] is not None for key in ("encoder_checkpoint", "source_config", "source_split")
    ):
        raise ValueError("checkpoint and source split options are only supported in probe mode")
    return argparse.Namespace(**config)


def initialize_model(model, master, optimizer, config):
    """Allow paired optimizer experiments to share identical Modula initialization."""
    initializer = optimizer
    if config["initialization"] == "modula" and not isinstance(optimizer, HybridModularOptimizer):
        initializer = build_optimizer(
            model=model, master_weights=master, config=dict(config, optimizer="modula")
        )
    if isinstance(initializer, HybridModularOptimizer) and (
        config["modula_initialize"] or config["initialization"] == "modula"
    ):
        initializer.initialize_modular_parameters()
        master.copy_master_to_model()


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def evaluate(model: EncoderNetwork, loader, device: torch.device) -> dict[str, Any]:
    model.eval()
    metrics = FeatureMetrics(model.tasks)
    with torch.inference_mode():
        for batch in loader:
            batch = _to_device(batch, device)
            outputs = model(batch["floor"], batch["nests"], batch["stacks"])
            targets = build_targets(batch)
            _, elements = task_losses(outputs, targets)
            metrics.update(outputs, targets, elements, batch["stacks"])
    return metrics.result()


def benchmark(model: EncoderNetwork, batch, device: torch.device, config) -> dict[str, Any]:
    model.eval()
    batch = _to_device(batch, device)
    inputs = tuple(batch[key] for key in ("floor", "nests", "stacks"))
    result: dict[str, Any] = {
        "batch_size": len(inputs[0]),
        "warmup": config["benchmark_warmup"],
        "iterations": config["benchmark_iterations"],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(),
        "encoder_parameters": sum(p.numel() for p in model.encoder.parameters()),
        "head_parameters": sum(p.numel() for p in model.heads.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    with torch.inference_mode():
        for name in ("encoder", "model"):

            def forward(kind=name):
                if kind == "encoder":
                    return model.encoder.forward_features(*inputs, stage=model.stage)
                return model(*inputs)

            for _ in range(config["benchmark_warmup"]):
                forward()
            _synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            for _ in range(config["benchmark_iterations"]):
                forward()
            _synchronize(device)
            seconds = (time.perf_counter() - start) / config["benchmark_iterations"]
            result[f"{name}_inference_ms"] = seconds * 1000
            result[f"{name}_samples_per_second"] = len(inputs[0]) / seconds
            result[f"{name}_peak_cuda_bytes"] = (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            )
    return result


def run(config: dict[str, Any]) -> Path:
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device(config["device"])
    with ExitStack() as resources:
        data = TeacherDataset(config["dataset"])
        resources.callback(data.close)
        split = split_seeds(data, config["holdout_fraction"], config["split_seed"])
        provenance = None
        if config["learning_mode"] == "probe":
            provenance = check_probe_split(
                config["encoder_checkpoint"],
                split,
                config["dataset"],
                source_config=config["source_config"],
                source_split=config["source_split"],
            )
        info = dataset_info(data, config["dataset"])
        routes = None
        if config["route_labels"] is not None:
            routes = RouteLabels(config["route_labels"])
            resources.callback(routes.close)
            if (
                routes.metadata["dataset_fingerprint"] != info["fingerprint"]
                or routes.metadata["dataset_bytes"] != info["bytes"]
            ):
                raise ValueError("routing cache belongs to a different teacher dataset")
            info["routing"] = routes.metadata
        loaders = {}
        for partition in ("train", "validation", "test"):
            if routes is not None:
                dataset = EncoderDataset(data, routes, split[partition])
            else:
                view = TeacherDataset(config["dataset"], episode_indices(data, split[partition]))
                resources.callback(view.close)
                dataset = EncoderDataset(view)
            if len(dataset) == 0:
                raise ValueError(f"{partition} split has no teacher observations")
            loaders[partition] = DataLoader(
                dataset,
                batch_size=config["batch_size"],
                shuffle=partition == "train",
                num_workers=config["num_workers"],
                generator=torch.Generator().manual_seed(config["seed"]),
            )
        if (
            config["max_train_steps"]
            and config["epochs"] * len(loaders["train"]) < config["max_train_steps"]
        ):
            raise ValueError("epochs insufficient to reach max_train_steps")
        model = EncoderNetwork(config).to(device)
        master = FP32MasterWeights(model)
        optimizer = build_optimizer(model=model, master_weights=master, config=config)
        initialize_model(model, master, optimizer, config)
        run_dir = prepare_run_dir(artifact_dir=config["artifact_dir"], resume_dir=None)
        saved = config_for_save(config, runtime_keys=())
        write_config(run_dir, saved)
        _write_json(run_dir / "split.json", split)
        _write_json(run_dir / "dataset.json", info)
        if provenance:
            _write_json(run_dir / "probe_source.json", provenance)
        wandb = init_wandb(
            WandbConfig(
                enabled=config["wandb_enabled"],
                project=config["wandb_project"],
                entity=config["wandb_entity"],
                name=config["wandb_name"],
                mode=config["wandb_mode"],
                tags=config["wandb_tags"],
            ),
            resolved_config=saved,
            run_id=None,
            step_metric="optimizer_step",
        )
        resources.callback(finish_wandb, wandb)
        log = resources.enter_context((run_dir / "metrics.jsonl").open("w"))
        best_loss = float("inf")
        best_step = 0
        step = samples = 0
        train_seconds = 0.0
        start = time.perf_counter()
        train_stats = FeatureMetrics(model.tasks)
        training_peak = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(1, config["epochs"] + 1):
            for batch_index, batch in enumerate(loaders["train"]):
                _synchronize(device)
                train_start = time.perf_counter()
                model.train()
                # The optimizer owns separate FP32 master weights; clear model gradients too.
                model.zero_grad(set_to_none=True)
                batch = _to_device(batch, device)
                targets = build_targets(batch)
                outputs = model(batch["floor"], batch["nests"], batch["stacks"])
                loss, elements = task_losses(outputs, targets)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                master.copy_gradients_from_model()
                if isinstance(optimizer, HybridModularOptimizer):
                    grad_norm = optimizer.validate_gradients()
                else:
                    grad_norm = float(
                        nn.utils.clip_grad_norm_(master.parameters, config["max_grad_norm"]).item()
                    )
                optimizer.step()
                master.copy_master_to_model()
                _synchronize(device)
                train_seconds += time.perf_counter() - train_start
                samples += len(batch["floor"])
                step += 1
                if device.type == "cuda":
                    training_peak = max(training_peak, torch.cuda.max_memory_allocated(device))
                limit = bool(config["max_train_steps"] and step >= config["max_train_steps"])
                validate = (
                    step % config["validation_interval_steps"] == 0
                    or batch_index + 1 == len(loaders["train"])
                    or limit
                )
                # Training confusion matrices are sampled only at logging steps.
                if step % config["log_interval_steps"] == 0 or validate:
                    train_stats.update(outputs, targets, elements, batch["stacks"])
                    metrics: dict[str, Any] = {
                        "optimizer_step": step,
                        "epoch": epoch,
                        "train/batch_loss": float(loss.item()),
                        "train/grad_norm": grad_norm,
                        "timing/elapsed_seconds": time.perf_counter() - start,
                        "timing/train_seconds": train_seconds,
                        "timing/train_samples_per_second": samples / train_seconds,
                    }
                    metrics.update(flat_metrics("train", train_stats.result()))
                    metrics.update(optimizer_metrics(optimizer))
                    if validate:
                        validation = evaluate(model, loaders["validation"], device)
                        _write_json(run_dir / "validation_latest.json", validation)
                        metrics.update(flat_metrics("validation", validation))
                        validation_loss = validation["loss"]
                        if validation_loss is None or not math.isfinite(validation_loss):
                            raise ValueError("validation has no finite loss")
                        if validation_loss < best_loss:
                            best_loss, best_step = validation_loss, step
                            torch.save(
                                {
                                    "format": ENCODER_FORMAT,
                                    "model": model.state_dict(),
                                    "encoder_config": {key: config[key] for key in ENCODER_KEYS},
                                    "feature_stage": model.stage,
                                    "tasks": model.tasks,
                                    "config": saved,
                                    "best_validation_loss": best_loss,
                                    "optimizer_step": step,
                                    "epoch": epoch,
                                },
                                run_dir / "checkpoints/encoder_best.pt",
                            )
                            _write_json(run_dir / "validation_best.json", validation)
                    log.write(json.dumps(metrics, allow_nan=False) + "\n")
                    log.flush()
                    if wandb is not None:
                        wandb.log(metrics, step=step)
                    print(
                        f"run={run_dir.name} step={step} loss={loss.item():.5f}"
                        + (f" validation_loss={validation_loss:.5f}" if validate else ""),
                        flush=True,
                    )
                    train_stats = FeatureMetrics(model.tasks)
                if limit:
                    break
            if config["max_train_steps"] and step >= config["max_train_steps"]:
                break
        torch.save(
            {
                "format": ENCODER_FORMAT,
                "model": model.state_dict(),
                "encoder_config": {key: config[key] for key in ENCODER_KEYS},
                "feature_stage": model.stage,
                "tasks": model.tasks,
                "config": saved,
                "optimizer_step": step,
                "epoch": epoch,
            },
            run_dir / "checkpoints/encoder_final.pt",
        )
        best = torch.load(
            run_dir / "checkpoints/encoder_best.pt", map_location=device, weights_only=False
        )
        model.load_state_dict(best["model"], strict=True)
        test = evaluate(model, loaders["test"], device)
        performance = benchmark(model, next(iter(loaders["test"])), device, config)
        performance.update(
            {
                "train_seconds": train_seconds,
                "train_samples": samples,
                "train_samples_per_second": samples / train_seconds,
                "training_peak_cuda_bytes": training_peak if device.type == "cuda" else None,
            }
        )
        summary = {
            "format": ENCODER_FORMAT,
            "config": saved,
            "dataset": info,
            "active_tasks": list(model.tasks),
            "split": split,
            "best_validation_loss": best_loss,
            "best_step": best_step,
            "test": test,
            "performance": performance,
        }
        _write_json(run_dir / "summary.json", summary)
        final_metrics = flat_metrics("test", test)
        final_metrics.update(
            {
                f"performance/{key}": value
                for key, value in performance.items()
                if isinstance(value, (int, float))
            }
        )
        if wandb is not None:
            wandb.log(final_metrics, step=step + 1)
        print(f"saved={run_dir} test_loss={test['loss']:.5f}", flush=True)
        return run_dir


def main(argv: list[str] | None = None) -> None:
    run(vars(parse_args(argv)))


if __name__ == "__main__":
    main()
