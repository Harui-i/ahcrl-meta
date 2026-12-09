"""QAT (Fake-Q4/Q8 STE) + PF-aligned Greedy-Return Value fine-tuning for AHC061."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_q4_search import (  # noqa: E402
    _FP16_MAX_ELEMENTS,
    _q4_value_tensor_names,
    resolve_q8_names,
)
from export_torchscript_submit import _q4_tensor_names, load_export_model  # noqa: E402

from ahcrl.contests.ahc061.model import PPOModel  # noqa: E402
from ahcrl.contests.ahc061.train_ppo import EPISODE_STEPS, RL_TOOLS_MANIFEST, ROOT  # noqa: E402
from ahcrl.envs import RustVecEnv, cargo_server_command  # noqa: E402


def fake_quantize_tensor(
    w: torch.Tensor,
    *,
    is_q8: bool,
) -> torch.Tensor:
    """Exact STE mirror of load_export_model (BF16) + pack_q4_policy_value quantization."""
    flat = w.to(torch.bfloat16).float().reshape(-1)
    n = flat.numel()
    if n < _FP16_MAX_ELEMENTS:
        q = flat.to(torch.float16).float()
        return w + (q.reshape(w.shape) - w).detach()

    pad = (128 - (n % 128)) % 128
    if pad > 0:
        padded = F.pad(flat, (0, pad))
    else:
        padded = flat
    groups = padded.reshape(-1, 128)
    abs_max = groups.abs().amax(dim=-1, keepdim=True)
    if is_q8:
        scale = torch.where(abs_max == 0.0, torch.ones_like(abs_max), abs_max / 127.0)
        q_groups = torch.clamp(torch.round(groups / scale), -127.0, 127.0) * scale
    else:
        scale = torch.where(abs_max == 0.0, torch.ones_like(abs_max), abs_max / 7.0)
        scale_fp16 = scale.to(torch.float16).float()
        q_groups = torch.clamp(torch.round(groups / scale), -8.0, 7.0) * scale_fp16
    q_flat = q_groups.reshape(-1)[:n]
    return w + (q_flat.reshape(w.shape) - w).detach()


def build_qat_params(
    model: torch.nn.Module,
    quant_names: set[str],
    q8_names: frozenset[str],
) -> dict[str, torch.Tensor]:
    params: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        if name in quant_names:
            params[name] = fake_quantize_tensor(p, is_q8=(name in q8_names))
        else:
            p_bf16 = p.to(torch.bfloat16).float()
            params[name] = p + (p_bf16 - p).detach()
    for name, b in model.named_buffers():
        params[name] = b
    return params


def collect_rollouts(
    teacher: torch.nn.Module,
    *,
    num_episodes: int,
    seed_start: int,
    pf_particles: int,
    gamma: float,
    reward_std: float,
    device: torch.device,
    direct_final_score: bool = False,
    noisy_fraction: float = 0.0,
    noisy_temp: float = 0.5,
    use_teacher_critic_features: bool = False,
) -> dict[str, torch.Tensor]:
    """Collect real states, FP32 teacher logits/values, PF critic features, and MC returns."""
    t0 = time.perf_counter()
    batch_envs = min(num_episodes, 128)
    assert num_episodes % batch_envs == 0
    num_batches = num_episodes // batch_envs

    all_planes: list[torch.Tensor] = []
    all_afs: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    all_pf_cfs: list[torch.Tensor] = []
    all_t_logits: list[torch.Tensor] = []
    all_t_values: list[torch.Tensor] = []
    all_mc_returns: list[torch.Tensor] = []
    all_is_greedy: list[torch.Tensor] = []

    rng = torch.Generator(device=device)
    rng.manual_seed(12345)

    teacher.eval()
    for bidx in range(num_batches):
        s_start = seed_start + bidx * batch_envs
        # First (1 - noisy_fraction) envs in each batch are pure greedy for exact greedy MC returns
        n_greedy = int(round(batch_envs * (1.0 - noisy_fraction)))
        greedy_mask = torch.zeros(batch_envs, dtype=torch.bool, device=device)
        greedy_mask[:n_greedy] = True

        ep_planes: list[torch.Tensor] = []
        ep_afs: list[torch.Tensor] = []
        ep_masks: list[torch.Tensor] = []
        ep_pf_cfs: list[torch.Tensor] = []
        ep_t_logits: list[torch.Tensor] = []
        ep_t_values: list[torch.Tensor] = []
        ep_rewards: list[np.ndarray] = []

        with RustVecEnv(
            cargo_server_command(RL_TOOLS_MANIFEST),
            batch_envs,
            config={"pf_particles": pf_particles, "seed_group_size": 1},
            workers=0,
            seed_start=s_start,
            seed_stride=1,
            cwd=ROOT,
        ) as env:
            obs = env.obs
            for _step in range(EPISODE_STEPS):
                planes_np = obs["planes"]
                af_np = obs["action_features"]
                mask_np = obs["mask"]
                if direct_final_score:
                    pf_cf_np = np.zeros((batch_envs, 8, 5), dtype=np.float32)
                    oracle_cf_t = torch.zeros(
                        (batch_envs, 8, 5), device=device, dtype=torch.float32
                    )
                else:
                    oracle_cf_np = obs["critic_oracle"]
                    # PF posterior mean lives in planes[:, 37:77, 0, 0] -> [B, 8, 5]
                    pf_cf_np = planes_np[:, 37:77, 0, 0].reshape(batch_envs, 8, 5).copy()
                    oracle_cf_t = torch.from_numpy(oracle_cf_np).to(
                        device=device, dtype=torch.float32
                    )

                planes_t = torch.from_numpy(planes_np).to(device=device, dtype=torch.float32)
                af_t = torch.from_numpy(af_np).to(device=device, dtype=torch.float32)
                mask_t = torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)

                with torch.inference_mode():
                    logits, values = teacher(planes_t, oracle_cf_t, action_features=af_t)
                    masked_logits = logits.masked_fill(~mask_t, -1e9)
                    greedy_act = masked_logits.argmax(dim=-1)
                    if n_greedy < batch_envs:
                        probs = F.softmax(masked_logits / noisy_temp, dim=-1)
                        sampled_act = torch.multinomial(probs, 1, generator=rng).squeeze(-1)
                        actions = torch.where(greedy_mask, greedy_act, sampled_act)
                    else:
                        actions = greedy_act

                ep_planes.append(torch.from_numpy(planes_np).to(torch.float16).clone())
                ep_afs.append(torch.from_numpy(af_np).to(torch.float16).clone())
                ep_masks.append(torch.from_numpy(mask_np).to(torch.bool).clone())
                critic_input = (
                    oracle_cf_t.cpu() if use_teacher_critic_features else torch.from_numpy(pf_cf_np)
                )
                ep_pf_cfs.append(critic_input.to(torch.float32).clone())
                ep_t_logits.append(logits.cpu().to(torch.float32))
                ep_t_values.append(values.cpu().to(torch.float32))

                res = env.step(actions.cpu().numpy())
                ep_rewards.append(res.reward.astype(np.float32))
                obs = res.obs

        # Compute exact discounted Monte-Carlo returns normalized by reward_std
        mc = np.zeros((EPISODE_STEPS, batch_envs), dtype=np.float32)
        running = np.zeros(batch_envs, dtype=np.float32)
        for t in reversed(range(EPISODE_STEPS)):
            running = ep_rewards[t] + gamma * running
            mc[t] = running / float(reward_std)

        all_planes.append(torch.cat(ep_planes, dim=0))
        all_afs.append(torch.cat(ep_afs, dim=0))
        all_masks.append(torch.cat(ep_masks, dim=0))
        all_pf_cfs.append(torch.cat(ep_pf_cfs, dim=0))
        all_t_logits.append(torch.cat(ep_t_logits, dim=0))
        all_t_values.append(torch.cat(ep_t_values, dim=0))
        all_mc_returns.append(torch.from_numpy(mc.reshape(-1)))
        all_is_greedy.append(greedy_mask.cpu().repeat(EPISODE_STEPS))

    dataset = {
        "planes": torch.cat(all_planes, dim=0),
        "afs": torch.cat(all_afs, dim=0),
        "masks": torch.cat(all_masks, dim=0),
        "pf_cfs": torch.cat(all_pf_cfs, dim=0),
        "t_logits": torch.cat(all_t_logits, dim=0),
        "t_values": torch.cat(all_t_values, dim=0),
        "mc_returns": torch.cat(all_mc_returns, dim=0),
        "is_greedy": torch.cat(all_is_greedy, dim=0),
    }
    print(
        f"Collected {dataset['planes'].shape[0]} states from {num_episodes} episodes "
        f"(seeds {seed_start}..{seed_start + num_episodes - 1}) in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )
    return dataset


def train_qat(
    base_model: PPOModel,
    dataset: dict[str, torch.Tensor],
    *,
    q8_heads: bool,
    q8_attn: bool,
    grid_attention: bool,
    value_target: str,
    epochs: int,
    batch_size: int,
    lr: float,
    policy_temp: float,
    device: torch.device,
) -> PPOModel:
    student = copy.deepcopy(base_model).to(device=device, dtype=torch.float32)
    student.train()

    p_names = _q4_tensor_names(student)
    v_names = _q4_value_tensor_names(student)
    all_names = p_names + v_names
    quant_names = set(all_names)
    q8_names = resolve_q8_names(
        all_names,
        q8_heads=q8_heads,
        q8_attn=q8_attn,
        grid_attention=grid_attention,
    )

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    n_total = dataset["planes"].shape[0]
    steps_per_epoch = n_total // batch_size
    total_steps = epochs * steps_per_epoch

    t0 = time.perf_counter()
    step = 0
    for ep in range(epochs):
        perm = torch.randperm(n_total)
        pol_loss_sum = 0.0
        val_loss_sum = 0.0
        agree_sum = 0.0
        n_batches = 0

        for start in range(0, n_total - batch_size + 1, batch_size):
            idx = perm[start : start + batch_size]
            planes = dataset["planes"][idx].to(device=device, dtype=torch.float32)
            afs = dataset["afs"][idx].to(device=device, dtype=torch.float32)
            masks = dataset["masks"][idx].to(device=device)
            pf_cfs = dataset["pf_cfs"][idx].to(device=device, dtype=torch.float32)
            t_logits = dataset["t_logits"][idx].to(device=device, dtype=torch.float32)
            t_values = dataset["t_values"][idx].to(device=device, dtype=torch.float32)
            mc_ret = dataset["mc_returns"][idx].to(device=device, dtype=torch.float32)
            is_greedy = dataset["is_greedy"][idx].to(device=device)

            # Cosine LR decay
            progress = step / max(total_steps - 1, 1)
            cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            q_params = build_qat_params(student, quant_names, q8_names)
            s_logits, s_values = functional_call(
                student,
                q_params,
                (planes, pf_cfs),
                {"normalize_input": True, "action_features": afs},
            )

            # Policy KL + centered valid logit MSE
            t_masked = t_logits.masked_fill(~masks, -1e9)
            s_masked = s_logits.masked_fill(~masks, -1e9)
            t_probs = F.softmax(t_masked / policy_temp, dim=-1)
            s_logp = F.log_softmax(s_masked / policy_temp, dim=-1)
            kl = -(t_probs * (s_logp - torch.log(t_probs.clamp_min(1e-12)))).sum(dim=-1).mean()

            # Center valid logits per row to preserve logit scale without global shift penalty
            m_f = masks.float()
            cnt = m_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            t_mean = (t_logits * m_f).sum(dim=-1, keepdim=True) / cnt
            s_mean = (s_logits * m_f).sum(dim=-1, keepdim=True) / cnt
            logit_mse = (((s_logits - s_mean) - (t_logits - t_mean)) ** 2 * m_f).sum() / m_f.sum()
            pol_loss = kl + 0.05 * logit_mse

            # Value loss
            if value_target == "teacher":
                v_loss = F.huber_loss(s_values, t_values, delta=1.0)
            elif value_target == "mc_greedy":
                if is_greedy.any():
                    v_loss = F.huber_loss(s_values[is_greedy], mc_ret[is_greedy], delta=1.0)
                else:
                    v_loss = F.huber_loss(s_values, mc_ret, delta=1.0)
            elif value_target == "blend":
                target_v = torch.where(is_greedy, 0.5 * t_values + 0.5 * mc_ret, t_values)
                v_loss = F.huber_loss(s_values, target_v, delta=1.0)
            else:
                raise ValueError(f"Unknown value_target: {value_target}")

            loss = pol_loss + 0.5 * v_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()

            with torch.no_grad():
                agree = (t_masked.argmax(dim=-1) == s_masked.argmax(dim=-1)).float().mean().item()
            pol_loss_sum += float(pol_loss.item())
            val_loss_sum += float(v_loss.item())
            agree_sum += agree
            n_batches += 1
            step += 1

        print(
            f"  [{value_target}] epoch {ep + 1:2d}/{epochs} | "
            f"pol_loss={pol_loss_sum / n_batches:.4f} | val_loss={val_loss_sum / n_batches:.4f} | "
            f"q_top1_agree={agree_sum / n_batches:.4f} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    student.eval()
    return student.cpu()


def export_qat_state_dict(
    student: PPOModel,
    orig_state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Convert learned parameters to BF16 while preserving original buffer values and dtypes."""
    param_names = {name for name, _ in student.named_parameters()}
    return {
        k: (
            v.detach().cpu().to(torch.bfloat16)
            if k in param_names
            else (orig_state_dict[k] if k in orig_state_dict else v.detach().cpu())
        )
        for k, v in student.state_dict().items()
    }


def validate_variants_for_checkpoint(
    variants: list[str],
    raw_ckpt: dict[str, Any],
) -> None:
    """Reject MC-return value variants for direct-final-score checkpoints."""
    extras = raw_ckpt.get("extras") or {}
    if extras.get("greedy_value_mode") == "direct_final_score":
        incompatible = [v for v in variants if v != "teacher"]
        if incompatible:
            raise ValueError(
                "Variants "
                + ", ".join(incompatible)
                + " use discounted reward-normalized MC returns and are incompatible with "
                "direct_final_score checkpoints; use --variants teacher."
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-episodes", type=int, default=1024)
    parser.add_argument("--seed-start", type=int, default=5000)
    parser.add_argument("--pf-particles", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--policy-temp", type=float, default=1.5)
    parser.add_argument("--q8-heads", action="store_true")
    parser.add_argument("--q8-attn", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["teacher", "blend", "mc_greedy"],
        choices=["teacher", "blend", "mc_greedy"],
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config: dict[str, Any] = json.loads((args.run_dir / "config.json").read_text())
    ckpt_path = (
        args.checkpoint if args.checkpoint is not None else args.run_dir / "checkpoint_latest.pt"
    )
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    validate_variants_for_checkpoint(args.variants, raw_ckpt)
    rs = (raw_ckpt.get("extras") or {}).get("reward_scaler")
    if isinstance(rs, dict) and rs.get("count", 0) > 0:
        reward_std = max(
            math.sqrt(float(rs["m2"]) / float(rs["count"])),
            float(rs.get("epsilon", 1e-8)),
        )
    else:
        reward_std = 1.0
    gamma = float(config.get("gamma", 0.99))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_export_model(ckpt_path, config).to(device=device, dtype=torch.float32).eval()

    direct_final_score = (raw_ckpt.get("extras") or {}).get(
        "greedy_value_mode"
    ) == "direct_final_score"
    dataset = collect_rollouts(
        teacher,
        num_episodes=args.num_episodes,
        seed_start=args.seed_start,
        pf_particles=args.pf_particles,
        gamma=gamma,
        reward_std=reward_std,
        device=device,
        direct_final_score=direct_final_score,
        noisy_fraction=0.2,
        noisy_temp=0.5,
    )

    grid_attention = bool(config.get("model_grid_attention", False))
    for variant in args.variants:
        student = train_qat(
            teacher,
            dataset,
            q8_heads=args.q8_heads,
            q8_attn=args.q8_attn,
            grid_attention=grid_attention,
            value_target=variant,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            policy_temp=args.policy_temp,
            device=device,
        )
        out_ckpt = dict(raw_ckpt)
        out_ckpt["model"] = export_qat_state_dict(student, raw_ckpt["model"])
        out_path = args.output_dir / f"r3_qat_{variant}.pt"
        torch.save(out_ckpt, out_path)
        print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
