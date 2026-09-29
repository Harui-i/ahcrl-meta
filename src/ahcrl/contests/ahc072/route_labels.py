"""Cached exact routing targets, generated in Rust from existing teacher observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import subprocess
from pathlib import Path

import numpy as np

from .teacher_data import TeacherDataset

ROUTE_MAGIC = b"A72RT001"
ROUTE_CLASSES = 401  # 0..399 operations, 400 = unreachable
ROUTE_DTYPE = np.dtype([("index", "<u8"), ("distance", "<u2", (400,)), ("first", "<u4", (400,))])


class RouteLabels:
    def __init__(self, path: Path) -> None:
        self.metadata = json.loads(path.with_suffix(".json").read_text())
        self._file = path.open("rb")
        self._mapping = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        if self._mapping[:8] != ROUTE_MAGIC:
            raise ValueError("invalid routing label header")
        count = int.from_bytes(self._mapping[8:16], "little")
        if len(self._mapping) != 16 + count * ROUTE_DTYPE.itemsize:
            raise ValueError("truncated routing labels")
        self.records = np.ndarray((count,), dtype=ROUTE_DTYPE, buffer=self._mapping, offset=16)
        if count != self.metadata["samples"] or np.any(
            np.diff(self.records["index"].astype(np.int64)) <= 0
        ):
            raise ValueError("invalid routing sample indices")

    def select(self, data: TeacherDataset, seeds: list[int]) -> np.ndarray:
        ends = np.cumsum([episode[3] for episode in data.episodes])
        if len(self.records) and self.records["index"][-1] >= ends[-1]:
            raise ValueError("routing label indices exceed teacher dataset")
        episodes = np.searchsorted(ends, self.records["index"], side="right")
        selected = np.isin(np.array([e[0] for e in data.episodes])[episodes], seeds)
        return np.flatnonzero(selected)

    def close(self) -> None:
        del self.records
        self._mapping.close()
        self._file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples-per-episode", type=int, default=64)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise ValueError("output already exists; use a new cache path")
    from .encoder_supervised import dataset_info

    data = TeacherDataset(args.dataset)
    try:
        info = dataset_info(data, args.dataset)
    finally:
        data.close()
    root = Path(__file__).resolve().parents[4]
    source = root / "contests/ahc-072/rl-tools/src/bin/generate_route_labels.rs"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial")
    result = subprocess.run(
        [
            str(root / "contests/ahc-072/rl-tools/target/release/generate_route_labels"),
            "--dataset",
            str(args.dataset),
            "--output",
            str(partial),
            "--samples-per-episode",
            str(args.samples_per_episode),
            "--threads",
            str(args.threads),
        ],
        check=True,
        capture_output=False,
        stdout=subprocess.PIPE,
        text=True,
    )
    stats = json.loads(result.stdout)
    metadata = stats | {
        "format": "ahc072_single_top_routes_v1",
        "dataset_fingerprint": info["fingerprint"],
        "dataset_bytes": info["bytes"],
        "samples_per_episode": args.samples_per_episode,
        "selection": "evenly spaced snapshots including first and last of each episode",
        "generator_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "semantics": (
            "move only original top slime; other slimes fixed; shortest operation count; "
            "all optimal direction*8+(length-1) initial moves; 400=unreachable"
        ),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    partial.rename(args.output)
    print(json.dumps({"output": str(args.output), "samples": stats["samples"]}), flush=True)


if __name__ == "__main__":
    main()
