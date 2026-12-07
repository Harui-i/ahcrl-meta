"""PPO trainer 共通のログメトリクス。"""

from collections.abc import Mapping

import torch


def calculate_explained_variance(values: torch.Tensor, returns: torch.Tensor) -> float:
    """Value prediction が return の分散をどれだけ説明するかを返す。"""
    values = values.float()
    returns = returns.float()
    return_variance = returns.var(unbiased=False)
    if float(return_variance.item()) <= 1e-8:
        return float("nan")
    return float((1.0 - (returns - values).var(unbiased=False) / return_variance).item())


def build_completed_episode_score_metrics(
    scores: torch.Tensor,
    dones: torch.Tensor,
) -> dict[str, float | int]:
    """終了したエピソードだけの score 集計を返す。

    ``score`` は RustVecEnv の共通プロトコルで提供される、環境ごとの
    コンテスト定義スコアである。未終了エピソードの途中経過を混ぜないため、
    ``done`` の位置だけを W&B に記録する。
    """
    score_values = scores.double()
    weights = dones.bool().to(score_values.dtype)
    count_tensor = weights.sum()
    count_float = float(count_tensor.item())
    count = int(count_float)
    metrics: dict[str, float | int] = {"episode/completed_count": count}
    if count == 0:
        return metrics
    mean = (score_values * weights).sum() / count_tensor
    centered = torch.where(dones.bool(), score_values - mean, 0.0)
    variance = centered.square().sum() / count_tensor
    minimum = score_values.masked_fill(~dones.bool(), torch.inf).amin()
    maximum = score_values.masked_fill(~dones.bool(), -torch.inf).amax()
    mean_value, minimum_value, maximum_value, std_value = (
        mean,
        minimum,
        maximum,
        variance.sqrt(),
    )
    mean_float, minimum_float, maximum_float, std_float = torch.stack(
        (mean_value, minimum_value, maximum_value, std_value)
    ).tolist()
    metrics |= {
        "episode/score_mean": mean_float,
        "episode/score_min": minimum_float,
        "episode/score_max": maximum_float,
        "episode/score_std": std_float,
    }
    return metrics


def build_standard_ppo_metrics(
    *,
    update: int,
    global_step: int,
    elapsed: float,
    rollout: Mapping[str, torch.Tensor],
    update_stats: Mapping[str, float],
) -> dict[str, float | int]:
    """コンテスト評価に依存しない PPO の診断メトリクスを返す。"""
    rewards = rollout["rewards"].float()
    scaled_rewards = rollout.get("scaled_rewards", rollout["rewards"]).float()
    dones = rollout["dones"].float()
    values = rollout["values"].float()
    advantages = rollout["advantages"].float()
    returns = rollout["returns"].float()
    masks = rollout.get("masks")
    float_values = values.float()
    float_returns = returns.float()
    return_variance = float_returns.var(unbiased=False)
    explained_variance_tensor = 1.0 - (float_returns - float_values).var(
        unbiased=False
    ) / return_variance.clamp_min(1e-8)
    if "valid_action_fraction" in rollout:
        # Compressed masks may retain only the sampled conditional branch.
        valid_action_fraction = float(rollout["valid_action_fraction"].item())
    else:
        valid_action_fraction = (
            1.0 if masks is None else int(masks.count_nonzero().item()) / masks.numel()
        )
    score_summaries: tuple[torch.Tensor, ...] = ()
    scores = rollout.get("scores")
    if scores is not None:
        score_values = scores.double()
        score_weights = dones.bool().to(score_values.dtype)
        score_count = score_weights.sum()
        score_mean = (score_values * score_weights).sum() / score_count.clamp_min(1)
        centered = torch.where(dones.bool(), score_values - score_mean, 0.0)
        score_variance = centered.square().sum() / score_count.clamp_min(1)
        score_minimum = score_values.masked_fill(~dones.bool(), torch.inf).amin()
        score_maximum = score_values.masked_fill(~dones.bool(), -torch.inf).amax()
        score_summaries = (
            score_count,
            score_mean,
            score_minimum,
            score_maximum,
            score_variance.sqrt(),
        )
    summary_tensors = [
        rewards.mean(),
        rewards.sum(),
        scaled_rewards.mean(),
        dones.sum(),
        float_values.mean(),
        float_returns.mean(),
        return_variance,
        explained_variance_tensor,
        advantages.mean(),
        advantages.std(unbiased=False),
        *score_summaries,
    ]
    summary_values = torch.stack(summary_tensors).tolist()
    (
        mean_reward,
        sum_reward,
        mean_scaled_reward,
        done_count,
        mean_value,
        mean_return,
        return_variance_value,
        explained_variance,
        mean_advantage,
        std_advantage,
        *score_values,
    ) = summary_values
    if return_variance_value <= 1e-8:
        explained_variance = float("nan")

    metrics: dict[str, float | int] = {
        "summary/cumulative_env_steps": global_step,
        "summary/updates": update,
        "summary/elapsed_sec": elapsed,
        "summary/fps": global_step / max(elapsed, 1e-6),
        "train/mean_reward": mean_reward,
        "train/sum_reward": sum_reward,
        "train/mean_scaled_reward": mean_scaled_reward,
        "train/done_count": int(done_count),
        "train/mean_value": mean_value,
        "train/mean_return": mean_return,
        "train/explained_variance": explained_variance,
        "train/mean_advantage": mean_advantage,
        "train/std_advantage": std_advantage,
        "train/valid_action_fraction": valid_action_fraction,
        "loss/policy": update_stats["policy_loss"],
        "loss/value": update_stats["value_loss"],
        "loss/weighted_policy": update_stats["weighted_policy_loss"],
        "loss/weighted_value": update_stats["weighted_value_loss"],
        "loss/entropy": update_stats["entropy_loss"],
        "loss/total": update_stats["total_loss"],
        "train/entropy": update_stats["entropy"],
        "train/clip_fraction": update_stats["clip_frac"],
        "model/grad_norm": update_stats["grad_norm"],
    }
    if scores is not None:
        score_count, score_mean, score_minimum, score_maximum, score_std = score_values
        metrics["episode/completed_count"] = int(score_count)
        if score_count > 0:
            metrics |= {
                "episode/score_mean": score_mean,
                "episode/score_min": score_minimum,
                "episode/score_max": score_maximum,
                "episode/score_std": score_std,
            }
    optional_stats = {
        "learning_rate": "train/learning_rate",
        "current_behavior_approx_kl": "train/current_behavior_approx_kl",
        "max_abs_log_ratio": "train/max_abs_log_ratio",
        "trust_region_stop_count": "train/trust_region_stop_count",
        "logits_max_abs": "model/logits_max_abs",
        "value_max_abs": "model/value_max_abs",
    }
    metrics |= {
        metric_name: update_stats[stat_name]
        for stat_name, metric_name in optional_stats.items()
        if stat_name in update_stats
    }
    metrics |= {
        key: value
        for key, value in update_stats.items()
        if key.startswith(("optimizer/", "timing/dualize_", "timing/optimizer_", "timing/project_"))
    }
    return metrics
