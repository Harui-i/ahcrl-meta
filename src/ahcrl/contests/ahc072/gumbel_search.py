"""Batched Gumbel AlphaZero over exact Rust simulator states.

Root scheduling and completed-Q transforms follow Policy Improvement by
Planning with Gumbel (Danihelka et al., 2022). Independent root branches in
one sequential-halving wave are evaluated together across all environments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from ahcrl.envs import RustVecEnv

from .model import PPOModel

OBSERVATION_KEYS = ("floor", "nests", "stacks", "action_mask")


@dataclass
class SearchNode:
    handle: int
    actions: np.ndarray
    logp: np.ndarray
    value: float
    history: np.ndarray
    visits: np.ndarray = field(init=False)
    sums: np.ndarray = field(init=False)
    rewards: np.ndarray = field(init=False)
    children: dict[int, SearchNode] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.visits = np.zeros(len(self.actions), dtype=np.int64)
        self.sums = np.zeros(len(self.actions), dtype=np.float64)
        self.rewards = np.zeros(len(self.actions), dtype=np.float64)

    def completed_q(self) -> np.ndarray:
        visited = self.visits > 0
        q = self.sums / np.maximum(self.visits, 1)
        if visited.any():
            priors = np.exp(self.logp[visited] - self.logp[visited].max())
            weighted = float(np.dot(priors, q[visited]) / priors.sum())
            count = int(self.visits.sum())
            mixed = (self.value + count * weighted) / (count + 1)
        else:
            mixed = self.value
        return np.where(visited, q, mixed)

    def qtransform(self, value_scale: float, maxvisit_init: float) -> np.ndarray:
        q = self.completed_q()
        return (
            (q - q.min())
            / max(float(np.ptp(q)), 1e-8)
            * value_scale
            * (maxvisit_init + int(self.visits.max()))
        )

    def improved_policy(self, value_scale: float, maxvisit_init: float) -> np.ndarray:
        logits = self.logp + self.qtransform(value_scale, maxvisit_init)
        weights = np.exp(logits - logits.max())
        return weights / weights.sum()


@dataclass
class SearchOutput:
    actions: np.ndarray
    legal_actions: list[np.ndarray]
    policies: list[np.ndarray]
    metrics: dict[str, float]


def advance_history(history: np.ndarray, action: int) -> np.ndarray:
    if not history.size:
        return history.copy()
    return np.concatenate((history[1:], np.asarray([action], dtype=history.dtype)))


@torch.inference_mode()
def evaluate_nodes(
    model: PPOModel,
    obs: dict[str, np.ndarray],
    histories: np.ndarray,
    handles: np.ndarray,
    done: np.ndarray,
    *,
    device: torch.device,
    inference_batch_size: int,
    action_chunk_size: int,
) -> list[SearchNode]:
    """One packed actor/critic evaluation per leaf microbatch, including roots."""
    nodes: list[SearchNode | None] = [None] * len(handles)
    active = np.flatnonzero(~done)
    for row in np.flatnonzero(done):
        nodes[row] = SearchNode(
            int(handles[row]), np.empty(0, np.int64), np.empty(0, np.float64), 0.0, histories[row]
        )
    for start in range(0, len(active), inference_batch_size):
        ids = active[start : start + inference_batch_size]
        tensors = tuple(
            torch.from_numpy(obs[key][ids].copy()).to(device) for key in OBSERVATION_KEYS
        )
        history = torch.from_numpy(histories[ids].copy()).to(device) if histories.shape[1] else None
        rows, actions, logp = model.joint_action_log_probs(
            *tensors,
            history=history,
            action_chunk_size=action_chunk_size,
        )
        values = model.value_predictions(*tensors).float()
        if not bool(torch.isfinite(logp).all() and torch.isfinite(values).all()):
            raise FloatingPointError("non-finite policy or value during Gumbel search")
        row_array, action_array, logp_array = (item.cpu().numpy() for item in (rows, actions, logp))
        value_array = values.cpu().numpy()
        for batch_row, original in enumerate(ids):
            selected = row_array == batch_row
            if not selected.any():
                raise ValueError("nonterminal search state has no legal actions")
            nodes[original] = SearchNode(
                int(handles[original]),
                action_array[selected].copy(),
                logp_array[selected].astype(np.float64),
                float(value_array[batch_row]),
                histories[original].copy(),
            )
    return [node for node in nodes if node is not None]


def backup(path: list[tuple[SearchNode, int]], value: float, gamma: float) -> None:
    for node, edge in reversed(path):
        value = node.rewards[edge] + gamma * value
        node.visits[edge] += 1
        node.sums[edge] += value


def gumbel_search(
    model: PPOModel,
    env: RustVecEnv,
    histories: np.ndarray,
    *,
    rng: np.random.Generator,
    device: torch.device,
    num_simulations: int = 16,
    max_num_considered_actions: int = 8,
    inference_batch_size: int = 128,
    action_chunk_size: int = 65536,
    gamma: float = 0.99,
    reward_std: float = 1.0,
    value_scale: float = 0.1,
    maxvisit_init: float = 50.0,
) -> SearchOutput:
    """Expand each independent candidate once per wave, then back up together.

    A simulation expands at most one new leaf. Repeated simulations through
    the same root edge run in different waves, so they see earlier backups.
    Search handles are local to this call; cached leaf evaluations are reused.
    """
    if num_simulations < 1 or not 1 <= max_num_considered_actions <= num_simulations:
        raise ValueError("require 1 <= root candidates <= simulations")
    handles = env.begin_search()
    try:
        roots = evaluate_nodes(
            model,
            env.obs,
            histories,
            handles,
            np.zeros(env.num_envs, dtype=np.bool_),
            device=device,
            inference_batch_size=inference_batch_size,
            action_chunk_size=action_chunk_size,
        )
        noises = [rng.gumbel(size=len(root.actions)) for root in roots]
        active = [
            np.argsort(-(root.logp + noise))[:max_num_considered_actions]
            for root, noise in zip(roots, noises, strict=True)
        ]
        initial_counts = [len(indices) for indices in active]
        used = np.zeros(len(roots), dtype=np.int64)
        repeats = [
            max(1, num_simulations // (max(1, math.ceil(math.log2(count))) * count))
            for count in initial_counts
        ]
        expansions = 0
        depth_total = 0
        max_depth = 0
        waves = 0
        max_leaf_batch = 0
        while (used < num_simulations).any():
            requests: list[tuple[SearchNode, int, list[tuple[SearchNode, int]]]] = []
            for slot, root in enumerate(roots):
                if used[slot] >= num_simulations:
                    continue
                edges = active[slot][: num_simulations - used[slot]]
                for edge in edges:
                    node, edge = root, int(edge)
                    path: list[tuple[SearchNode, int]] = []
                    while True:
                        path.append((node, edge))
                        child = node.children.get(edge)
                        if child is None:
                            requests.append((node, edge, path))
                            break
                        if not child.actions.size:
                            backup(path, 0.0, gamma)
                            break
                        node = child
                        probabilities = node.improved_policy(value_scale, maxvisit_init)
                        edge = int(np.argmax(probabilities - node.visits / (1 + node.visits.sum())))
                    depth_total += len(path)
                    max_depth = max(max_depth, len(path))
                    used[slot] += 1
            if requests:
                parents = np.asarray([node.handle for node, _, _ in requests], dtype=np.uint32)
                actions = np.asarray(
                    [node.actions[edge] for node, edge, _ in requests], dtype=np.uint32
                )
                child_handles, result = env.search_expand(parents, actions)
                child_histories = np.stack(
                    [
                        advance_history(node.history, int(node.actions[edge]))
                        for node, edge, _ in requests
                    ]
                )
                children = evaluate_nodes(
                    model,
                    result.obs,
                    child_histories,
                    child_handles,
                    result.done,
                    device=device,
                    inference_batch_size=inference_batch_size,
                    action_chunk_size=action_chunk_size,
                )
                for index, ((parent, edge, path), child) in enumerate(
                    zip(requests, children, strict=True)
                ):
                    parent.children[edge] = child
                    parent.rewards[edge] = float(result.reward[index]) / reward_std
                    backup(path, child.value, gamma)
                expansions += len(requests)
                max_leaf_batch = max(max_leaf_batch, len(requests))
            waves += 1
            for slot, root in enumerate(roots):
                repeats[slot] -= 1
                if repeats[slot] <= 0 and used[slot] < num_simulations:
                    scores = root.logp + noises[slot] + root.qtransform(value_scale, maxvisit_init)
                    candidates = active[slot]
                    keep = min(len(candidates), max(2, len(candidates) // 2))
                    active[slot] = candidates[np.argsort(-scores[candidates])[:keep]]
                    repeats[slot] = max(
                        1,
                        num_simulations
                        // (max(1, math.ceil(math.log2(initial_counts[slot]))) * keep),
                    )
        chosen = []
        for root, noise in zip(roots, noises, strict=True):
            scores = root.logp + noise + root.qtransform(value_scale, maxvisit_init)
            scores = np.where(root.visits == root.visits.max(), scores, -np.inf)
            chosen.append(root.actions[int(scores.argmax())])
        return SearchOutput(
            np.asarray(chosen, dtype=np.uint32),
            [root.actions.copy() for root in roots],
            [root.improved_policy(value_scale, maxvisit_init).astype(np.float32) for root in roots],
            {
                "simulations": float(used.sum()),
                "expansions": float(expansions),
                "depth_mean": depth_total / int(used.sum()),
                "depth_max": float(max_depth),
                "waves": float(waves),
                "max_leaf_batch": float(max_leaf_batch),
            },
        )
    finally:
        env.end_search()
