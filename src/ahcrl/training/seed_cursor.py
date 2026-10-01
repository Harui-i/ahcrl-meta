"""学習環境に割り当てる seed の単調増加カーソル。"""

import warnings
from collections.abc import Mapping
from typing import Any

from .checkpoint import LoadedTrainingCheckpoint

UINT64_MAX = (1 << 64) - 1


def _integer(name: str, value: Any, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= UINT64_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {UINT64_MAX}]")
    return value


class TrainingSeedCursor:
    """全環境分のブロックを予約する。未終了環境の seed は飛ばす。

    next_seed_start は使用済み seed の種類数ではなく、次の割り当て位置。
    カーソル自体も uint64 に収まる必要があり、上限では循環しない。
    """

    def __init__(
        self, seed_start: int, seed_stride: int = 1, next_seed_start: int | None = None
    ) -> None:
        self.seed_start = _integer("seed_start", seed_start)
        self.seed_stride = _integer("seed_stride", seed_stride, 1)
        self.next_seed_start = _integer(
            "next_seed_start", seed_start if next_seed_start is None else next_seed_start
        )
        if self.next_seed_start < seed_start or (self.next_seed_start - seed_start) % seed_stride:
            raise ValueError("next_seed_start must be on the configured seed sequence")

    def allocate_block(self, num_envs: int) -> int:
        """環境番号 i に start + i * seed_stride を割り当てる。"""
        _integer("num_envs", num_envs, 1)
        start = self.next_seed_start
        next_start = _integer("next_seed_start", start + num_envs * self.seed_stride)
        self.next_seed_start = next_start
        return start

    def state_dict(self) -> dict[str, int]:
        return {
            "version": 1,
            "seed_start": self.seed_start,
            "seed_stride": self.seed_stride,
            "next_seed_start": self.next_seed_start,
        }

    @classmethod
    def from_checkpoint(
        cls, checkpoint: LoadedTrainingCheckpoint, *, seed_start: int, seed_stride: int
    ) -> "TrainingSeedCursor":
        """保存状態を復元し、状態がない旧 checkpoint だけ保守的に移行する。"""
        cls(seed_start, seed_stride)
        for key, expected in (("seed_start", seed_start), ("seed_stride", seed_stride)):
            saved = _integer(key, checkpoint.config.get(key), 1 if key == "seed_stride" else 0)
            if saved != expected:
                raise ValueError(f"checkpoint {key} mismatch: saved={saved}, current={expected}")
        if "seed_cursor" in checkpoint.extras:
            state = checkpoint.extras["seed_cursor"]
            if not isinstance(state, Mapping) or set(state) != {
                "version",
                "seed_start",
                "seed_stride",
                "next_seed_start",
            }:
                raise ValueError("invalid checkpoint seed_cursor state")
            if type(state["version"]) is not int or state["version"] != 1:
                raise ValueError("unsupported seed_cursor version")
            restored = cls(
                _integer("seed_start", state["seed_start"]),
                _integer("seed_stride", state["seed_stride"], 1),
                _integer("next_seed_start", state["next_seed_start"]),
            )
            if restored.seed_start != seed_start or restored.seed_stride != seed_stride:
                raise ValueError("checkpoint seed_cursor seed configuration mismatch")
            return restored
        update = _integer("update", checkpoint.progress.update)
        global_step = _integer("global_step", checkpoint.progress.global_step)
        num_envs = _integer("num_envs", checkpoint.config.get("num_envs"), 1)
        rollout_steps = _integer("rollout_steps", checkpoint.config.get("rollout_steps"), 1)
        cursor = cls(
            seed_start,
            seed_stride,
            seed_start + (update + 2) * max(global_step, num_envs, rollout_steps) * seed_stride,
        )
        warnings.warn(
            "旧 checkpoint に seed_cursor がありません。未使用範囲への移行で "
            f"next_seed_start={cursor.next_seed_start} を採用します。間の seed は飛ばします。",
            UserWarning,
            stacklevel=2,
        )
        return cursor
