"""Compare token model architectures on shared R3 distillation data."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from export_torchscript_submit import load_export_model
from finetune_qat_value import collect_rollouts

import wandb
from ahcrl.contests.ahc061.model import PPOModel
from ahcrl.contests.ahc061.train_ppo import RL_TOOLS_MANIFEST, ROOT, run_fixed_seed_evaluation
from ahcrl.envs import RustVecEnv, cargo_server_command

CANDIDATES = ((64, 4, 2), (64, 4, 4), (64, 2, 2), (64, 6, 2), (96, 4, 3))


def losses(model, dataset, indices, device):
    planes, actions, mask, critic, teacher_logits, teacher_values = (
        dataset[key][indices].to(device)
        for key in ("planes", "afs", "masks", "pf_cfs", "t_logits", "t_values")
    )
    with torch.autocast(device.type, dtype=torch.bfloat16):
        logits, values = model(
            planes.to(torch.bfloat16),
            critic.to(torch.bfloat16),
            action_features=actions.to(torch.bfloat16),
        )
    teacher = F.softmax(teacher_logits.masked_fill(~mask, -1e9), dim=1)
    student = F.log_softmax(logits.float().masked_fill(~mask, -1e9), dim=1)
    return F.kl_div(student, teacher, reduction="batchmean"), F.mse_loss(
        values.float(), teacher_values
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("teacher_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=120)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    checkpoint = args.teacher_dir / "checkpoint_latest.pt"
    config = json.loads((args.teacher_dir / "config.json").read_text())
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    teacher = load_export_model(checkpoint, config).to(device=device, dtype=torch.float32)
    direct = (ckpt.get("extras") or {}).get("greedy_value_mode") == "direct_final_score"
    del ckpt
    datasets = [
        collect_rollouts(
            teacher,
            num_episodes=episodes,
            seed_start=seed,
            pf_particles=64,
            gamma=0.99,
            reward_std=1.0,
            device=device,
            direct_final_score=direct,
            noisy_fraction=0.4,
            noisy_temp=1.0,
            use_teacher_critic_features=True,
        )
        for episodes, seed in ((256, 5000), (32, 6000))
    ]
    del teacher
    train, valid = datasets
    results_path = args.output / "pilot_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    completed = {(r["width"], r["layers"], r["heads"]) for r in results}
    eval_args = argparse.Namespace(
        eval_seed_start=6200,
        eval_seed_num=64,
        eval_seed_stride=1,
        eval_temperature=0.0,
    )
    with RustVecEnv(
        cargo_server_command(RL_TOOLS_MANIFEST),
        64,
        config={"pf_particles": 64, "seed_group_size": 1, "compact_obs": True},
        workers=0,
        seed_start=6200,
        seed_stride=1,
        cwd=ROOT,
    ) as env:
        for width, blocks, heads in CANDIDATES:
            if (width, blocks, heads) in completed:
                continue
            seed = 12345
            torch.manual_seed(seed)
            raw = PPOModel(channels=width, blocks=blocks, token_heads=heads).to(device)
            model = torch.compile(raw)
            optimizer = torch.optim.AdamW(raw.parameters(), lr=3e-4)
            rng = torch.Generator().manual_seed(seed)
            name = f"ahc061-rope-pilot-w{width}-l{blocks}-h{heads}"
            with wandb.init(
                project="ahcrl-meta-ahc061",
                name=name,
                group="ahc061-rope-pilot",
                config={
                    "width": width,
                    "layers": blocks,
                    "heads": heads,
                    "seed": seed,
                    "updates": args.updates,
                    "teacher": str(checkpoint),
                },
            ) as run:
                started = 0.0
                for step in range(args.updates):
                    indices = torch.randint(len(train["planes"]), (1024,), generator=rng)
                    optimizer.zero_grad(set_to_none=True)
                    kl, mse = losses(model, train, indices, device)
                    (kl + 0.5 * mse).backward()
                    optimizer.step()
                    if step == 4:
                        torch.cuda.synchronize()
                        started = time.perf_counter()
                    if step % 20 == 0:
                        run.log(
                            {"train/policy_kl": kl.item(), "train/value_mse": mse.item()}, step=step
                        )
                torch.cuda.synchronize()
                throughput = (
                    max(0, args.updates - 5) * 1024 / max(1e-9, time.perf_counter() - started)
                )
                raw.eval()
                with torch.no_grad():
                    validation = torch.stack(
                        [
                            torch.stack(losses(raw, valid, indices, device))
                            for indices in torch.arange(len(valid["planes"])).split(1024)
                        ]
                    )
                    weights = torch.tensor(
                        [len(i) for i in torch.arange(len(valid["planes"])).split(1024)],
                        device=device,
                    )
                    kl, mse = ((validation * weights[:, None]).sum(0) / weights.sum()).tolist()
                raw.to(dtype=torch.bfloat16)
                evaluated = run_fixed_seed_evaluation(raw, raw, env, eval_args, device)
                score = sum(s for _, s in evaluated.seed_scores) / 64
                row = {
                    "width": width,
                    "layers": blocks,
                    "heads": heads,
                    "validation_kl": kl,
                    "validation_value_mse": mse,
                    "greedy": score,
                    "update_samples_per_second": throughput,
                    "wandb_url": run.url,
                }
                run.log(row, step=args.updates)
                results.append(row)
                results_path.write_text(json.dumps(results, indent=2))
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
