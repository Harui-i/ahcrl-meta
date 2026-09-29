"""Compare saved encoder runs; never launch training or policy evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from .encoder_supervised import ENCODER_FORMAT, ENCODER_KEYS, TASK_CLASSES, flat_metrics


def _identifier(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def comparison_keys(summary: dict[str, Any]) -> tuple[str, str]:
    """Keep dataset, split, readout and training conditions in separate cohorts."""
    config = summary["config"]
    ignored = set(ENCODER_KEYS) | {
        "seed",
        "dataset",
        "artifact_dir",
        "encoder_checkpoint",
        "source_config",
        "source_split",
        "benchmark_warmup",
        "benchmark_iterations",
        "log_interval_steps",
    }
    conditions = {
        key: value
        for key, value in config.items()
        if key not in ignored and not key.startswith("wandb_")
    }
    conditions.update(
        {
            "dataset_fingerprint": summary["dataset"]["fingerprint"],
            "dataset_bytes": summary["dataset"]["bytes"],
            "routing": summary["dataset"].get("routing"),
            "split": summary["split"],
            "active_tasks": summary["active_tasks"],
            "device": summary["performance"]["device"],
            "device_name": summary["performance"]["device_name"],
            "torch_version": summary["performance"]["torch_version"],
            "cpu_threads": summary["performance"]["cpu_threads"],
            "benchmark_batch_size": summary["performance"]["batch_size"],
        }
    )
    variant = {key: config[key] for key in ENCODER_KEYS}
    if config["learning_mode"] == "probe":
        variant["encoder_checkpoint"] = config["encoder_checkpoint"]
    return _identifier(conditions), _identifier(variant)


def compare_runs(paths: list[Path], output: Path) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    seen: set[Path] = set()
    for path in paths:
        source = (path / "summary.json" if path.is_dir() else path).resolve()
        if source in seen:
            continue
        seen.add(source)
        summary = json.loads(source.read_text())
        if summary.get("format") != ENCODER_FORMAT:
            raise ValueError(f"unsupported encoder summary: {source}")
        groups[comparison_keys(summary)].append((source, summary))
    rows = []
    for (cohort, variant), entries in groups.items():
        config = entries[0][1]["config"]
        row: dict[str, Any] = {
            "cohort": cohort,
            "variant": variant,
            "runs": len(entries),
            "learning_seeds": json.dumps([entry[1]["config"]["seed"] for entry in entries]),
            "run_paths": json.dumps([str(entry[0].parent) for entry in entries]),
            "learning_mode": config["learning_mode"],
            "feature_stage": config["feature_stage"],
            "head": config["head"],
            **{key: config[key] for key in ENCODER_KEYS},
        }
        all_metrics: dict[str, list[float]] = defaultdict(list)
        for _, summary in entries:
            metrics = flat_metrics("test", summary["test"])
            metrics.update(
                {
                    f"performance/{key}": float(value)
                    for key, value in summary["performance"].items()
                    if isinstance(value, (int, float))
                }
            )
            for key, value in metrics.items():
                all_metrics[key].append(value)
        for key, values in all_metrics.items():
            row[key + "/mean"] = statistics.mean(values)
            row[key + "/std"] = statistics.stdev(values) if len(values) > 1 else 0.0
            row[key + "/n"] = len(values)
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Encoder比較",
        "",
        "同じcohortの行はデータ・分割・読み出し・学習条件・計測環境が共通です。",
        "値は平均 ± 標本標準偏差。未評価は —。単一runの標準偏差は0です。",
        "",
        "| cohort | variant | mode/stage | pooling | runs | loss | model ms | samples/s |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:

        def display(key: str, values=row) -> str:
            mean = values.get(key + "/mean")
            return "—" if mean is None else f"{mean:.5g} ± {values[key + '/std']:.3g}"

        lines.append(
            f"| {row['cohort']} | {row['variant']} | "
            f"{row['learning_mode']}/{row['feature_stage']} | {row['model_pooling']} | "
            f"{row['runs']} | {display('test/loss')} | "
            f"{display('performance/model_inference_ms')} | "
            f"{display('performance/train_samples_per_second')} |"
        )
    for row in rows:
        lines.extend(
            [
                "",
                f"## {row['cohort']} / {row['variant']}",
                "",
                "| task | loss | accuracy | macro recall |",
                "|---|---:|---:|---:|",
            ]
        )
        for task in TASK_CLASSES:
            if not any(key.startswith(f"test/{task}/") for key in row):
                continue
            values = []
            for metric in ("loss", "accuracy", "macro_recall"):
                key = f"test/{task}/{metric}"
                mean = row.get(key + "/mean")
                values.append("—" if mean is None else f"{mean:.5g} ± {row[key + '/std']:.3g}")
            lines.append(f"| {task} | " + " | ".join(values) + " |")
        for task, metric in (
            ("route_distance", "reachable_mae"),
            ("route_distance", "unreachable_recall"),
            ("route_first", "height_ge_2/accuracy"),
        ):
            key = f"test/{task}/{metric}"
            mean = row.get(key + "/mean")
            if mean is not None:
                lines.append(f"{task}/{metric}: {mean:.5g} ± {row[key + '/std']:.3g}")
        lines.extend(
            [
                "",
                "構成: `"
                + json.dumps({key: row[key] for key in ENCODER_KEYS}, ensure_ascii=False)
                + "`",
                "",
                "Runs: " + row["run_paths"],
            ]
        )
    (output / "comparison.md").write_text("\n".join(lines) + "\n")
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("contests/ahc-072/artifacts/encoder_comparison")
    )
    args = parser.parse_args(argv)
    compare_runs(args.runs, args.output_dir)
    print(f"saved={args.output_dir / 'comparison.csv'} {args.output_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
