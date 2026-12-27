import json
from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc061.encoder import (
    ACTION_FEATURE_DIM,
    BOARD_SIZE,
    CRITIC_FEATURE_SHAPE,
    NUM_SCALARS,
    NUM_SPATIAL_PLANES,
    reconstruct_planes,
    static_coord_planes,
)
from ahcrl.contests.ahc061.train_ppo import (
    RUNTIME_KEYS,
    FP32MasterWeights,
    PerMURewardScaler,
    _compute_advantages,
    _learning_rate,
    create_model,
    parse_args,
    update_model,
)
from ahcrl.training import (
    TrainingProgress,
    build_optimizer,
    config_for_save,
    load_latest_training_checkpoint,
    save_training_checkpoint,
)


def test_parse_args_uses_shared_toml_sections(tmp_path: Path) -> None:
    config_path = tmp_path / "ppo.toml"
    config_path.write_text(
        "[training]\nnum_envs = 4\ndevice = 'cpu'\nseed_start = 0\nseed_group_size = 1\n\n"
        "[model]\nchannels = 8\nblocks = 1\ntoken_heads = 2\n\n"
        "[contest]\npf_particles = 2\n"
    )
    args = parse_args(["--config", str(config_path), "--fixed-m", "4", "--fixed-u", "3"])
    assert args.num_envs == 4
    assert args.env_workers == 0
    assert args.model_channels == 8
    assert args.model_blocks == 1
    assert args.model_token_heads == 2
    assert args.pf_particles == 2
    assert args.fixed_m == 4
    assert args.fixed_u == 3


def test_parse_args_validates_env_workers_and_token_model_dims() -> None:
    assert parse_args(["--env-workers", "3"]).env_workers == 3
    with pytest.raises(ValueError, match="env_workers"):
        parse_args(["--env-workers", "-1"])
    with pytest.raises(ValueError, match="model_token_heads"):
        parse_args(["--model-token-heads", "0"])
    with pytest.raises(ValueError, match="divisible by four times model_token_heads"):
        parse_args(["--model-channels", "12", "--model-token-heads", "2"])


@pytest.mark.parametrize("config_name", ["ppo_smoke.toml", "ppo_rope_tokens_modula.toml"])
def test_tracked_ppo_configs_load_cleanly(config_name: str) -> None:
    config_path = (
        Path(__file__).resolve().parents[3] / "contests" / "ahc-061" / "configs" / config_name
    )

    args = parse_args(["--config", str(config_path)])

    assert args.optimizer == "modula"
    assert args.model_token_heads == 2
    assert args.reward_scale is True
    assert args.gamma == pytest.approx(1.0)


def test_checkpoint_round_trips_master_weights_and_per_mu_reward_scaler(tmp_path: Path) -> None:
    args = parse_args(
        [
            "--device",
            "cpu",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--model-token-heads",
            "2",
        ]
    )
    model = create_model(args, torch.device("cpu"))
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=vars(args))
    scaler = PerMURewardScaler()
    scaler.scale(torch.tensor([[1.0, 2.0]]), torch.tensor([[0, 34]]))
    config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        config=config,
        progress=TrainingProgress(global_step=8, update=1),
        extras={
            "master_weights": master.state_dict(),
            "reward_scaler": scaler.state_dict(),
        },
    )
    loaded_model = create_model(args, torch.device("cpu"))
    loaded_master = FP32MasterWeights(loaded_model)
    loaded_optimizer = build_optimizer(
        model=loaded_model, master_weights=loaded_master, config=vars(args)
    )
    loaded = load_latest_training_checkpoint(
        tmp_path, model=loaded_model, optimizer=loaded_optimizer, device=torch.device("cpu")
    )
    loaded_master.load_state_dict(loaded.extras["master_weights"])
    loaded_scaler = PerMURewardScaler()
    loaded_scaler.load_state_dict(loaded.extras["reward_scaler"])
    assert loaded.progress == TrainingProgress(global_step=8, update=1)
    assert loaded.config == config
    assert loaded_scaler.count == scaler.count


def test_update_model_runs_compact_rollout_and_records_post_update_entropy() -> None:
    args = parse_args(
        [
            "--device",
            "cpu",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--model-token-heads",
            "2",
            "--no-obs-norm",
            "--epochs",
            "1",
            "--minibatch-size",
            "2",
            "--seed-group-size",
            "1",
            "--grpo-weight",
            "0.0",
            "--entropy-target-start",
            "0.5",
            "--entropy-target-end",
            "0.5",
        ]
    )
    model = create_model(args, torch.device("cpu"))
    master_weights = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master_weights, config=vars(args))
    spatial = torch.randn(1, 2, NUM_SPATIAL_PLANES, BOARD_SIZE, BOARD_SIZE)
    scalars = torch.randn(1, 2, NUM_SCALARS)
    coords = static_coord_planes(torch.device("cpu"), torch.float32)
    action_features = torch.zeros(1, 2, ACTION_FEATURE_DIM, BOARD_SIZE, BOARD_SIZE)
    action_features[:, :, 4, 0, 0] = 1.0
    action_features[:, :, 5, 0, 1] = 1.0
    critic_features = torch.zeros(1, 2, *CRITIC_FEATURE_SHAPE)
    masks = torch.zeros(1, 2, BOARD_SIZE * BOARD_SIZE, dtype=torch.bool)
    masks[:, :, :2] = True
    planes = reconstruct_planes(spatial.flatten(0, 1), scalars.flatten(0, 1), static_coords=coords)
    with torch.inference_mode():
        logits, values = model(
            planes,
            critic_features.flatten(0, 1),
            normalize_input=False,
            action_features=action_features.flatten(0, 1),
        )
        distribution = torch.distributions.Categorical(
            logits=logits.float().masked_fill(~masks.flatten(0, 1), -1e9)
        )
        actions = torch.tensor([0, 1])
        behavior_logprobs = distribution.log_prob(actions)
    rollout = {
        "obs_spatial": spatial,
        "obs_scalars": scalars,
        "static_coords": coords,
        "action_features": action_features,
        "critic_features": critic_features,
        "actions": actions.reshape(1, 2),
        "logprobs": behavior_logprobs.reshape(1, 2),
        "advantages": torch.tensor([[1.0, -1.0]]),
        "returns": values.detach().reshape(1, 2),
        "masks": masks,
    }

    stats = update_model(
        model,
        model,
        optimizer,
        rollout,
        args,
        torch.device("cpu"),
        master_weights,
    )

    assert stats["clip_frac"] == pytest.approx(0.0)
    assert stats["current_behavior_approx_kl"] == pytest.approx(0.0, abs=1e-7)
    with torch.inference_mode():
        updated_logits = model.policy_logits(
            planes, False, action_features=action_features.flatten(0, 1)
        )
        updated_entropy = torch.distributions.Categorical(
            logits=updated_logits.float().masked_fill(~masks.flatten(0, 1), -1e9)
        ).entropy()
    expected = (updated_entropy / masks.sum(dim=-1).log().flatten()).mean().item()
    assert stats["post_update_normalized_entropy_valid_count"] == 2
    assert stats["post_update_normalized_entropy"] == pytest.approx(expected)


def test_max_rel_grpo_and_per_step_advantages() -> None:
    args = parse_args(
        [
            "--num-envs",
            "4",
            "--rollout-steps",
            "100",
            "--seed-start",
            "8",
            "--seed-group-size",
            "2",
            "--grpo-weight",
            "1.0",
            "--per-step-adv-norm",
        ]
    )
    rollout = {
        "advantages": torch.tensor([[1.0, -1.0, 2.0, -2.0], [0.0, 0.0, 0.0, 0.0]]),
        "dones": torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
        "scores": torch.tensor([[0, 0, 0, 0], [100_000, 300_000, 200_000, 200_000]]),
    }
    adv = _compute_advantages(rollout, args, torch.device("cpu"))
    assert adv.shape == (8,)
    assert adv[0] == pytest.approx(adv[4])
    assert adv[1] == pytest.approx(adv[5])
    assert adv[4] < 0.0
    assert adv[5] > 0.0
    assert adv[6] == pytest.approx(0.0)
    assert adv[7] == pytest.approx(0.0)


def test_parse_args_validates_grpo_alignment() -> None:
    with pytest.raises(ValueError, match="seed_start"):
        parse_args(["--num-envs", "4", "--seed-start", "3", "--seed-group-size", "2"])
    with pytest.raises(ValueError, match="rollout_steps"):
        parse_args(
            [
                "--num-envs",
                "4",
                "--rollout-steps",
                "64",
                "--seed-start",
                "0",
                "--seed-group-size",
                "2",
                "--grpo-weight",
                "0.35",
            ]
        )


def test_parse_args_validates_adaptive_entropy_options() -> None:
    args = parse_args(
        [
            "--entropy-coef",
            "0.003",
            "--entropy-target-start",
            "0.8",
            "--entropy-target-end",
            "0.3",
            "--entropy-auto-lr",
            "0.5",
        ]
    )
    assert args.entropy_target_start == pytest.approx(0.8)
    assert args.entropy_target_end == pytest.approx(0.3)
    assert args.entropy_auto_lr == pytest.approx(0.5)
    with pytest.raises(ValueError, match="entropy_target_start"):
        parse_args(["--entropy-target-end", "0.3"])


def test_power_law_lr_schedule_and_cooldown() -> None:
    args = parse_args(
        [
            "--total-steps",
            "1000000000",
            "--lr",
            "0.001",
            "--lr-power-t0",
            "100000000",
            "--lr-power-exponent",
            "0.5",
            "--lr-min-ratio",
            "0.01",
        ]
    )
    assert _learning_rate(args, 0) == pytest.approx(0.001)
    assert _learning_rate(args, 300_000_000) == pytest.approx(0.0005)
    assert _learning_rate(args, 800_000_000) == pytest.approx(0.001 / 3.0)

    cooldown = parse_args(
        [
            "--total-steps",
            "1000000000",
            "--lr",
            "0.001",
            "--lr-power-t0",
            "100000000",
            "--lr-power-exponent",
            "0.5",
            "--lr-decay-start-step",
            "800000000",
            "--lr-min-ratio",
            "0.01",
        ]
    )
    start_lr = 0.001 / 3.0
    floor_lr = 0.00001
    assert _learning_rate(cooldown, 800_000_000) == pytest.approx(start_lr)
    assert _learning_rate(cooldown, 900_000_000) == pytest.approx(0.5 * (start_lr + floor_lr))
    assert _learning_rate(cooldown, 1_000_000_000) == pytest.approx(floor_lr)

    constant = parse_args(["--lr", "0.001", "--lr-min-ratio", "1.0"])
    assert _learning_rate(constant, 500_000_000) == pytest.approx(0.001)

    with pytest.raises(ValueError, match="lr_power_t0"):
        parse_args(["--lr-power-t0", "0"])
    with pytest.raises(ValueError, match="lr_power_exponent"):
        parse_args(["--lr-power-exponent", "0"])
    with pytest.raises(ValueError, match="lr_decay_start_step"):
        parse_args(["--total-steps", "100", "--lr-decay-start-step", "200"])


def test_parse_args_supports_evaluation_section_and_validation(tmp_path: Path) -> None:
    defaults = parse_args([])
    assert defaults.eval_enabled is True
    assert defaults.eval_interval_updates is None
    assert defaults.eval_seed_start == 0
    assert defaults.eval_seed_num == 512
    assert defaults.eval_seed_stride == 1
    assert defaults.eval_temperature == pytest.approx(0.0)

    config_path = tmp_path / "eval.toml"
    config_path.write_text(
        "[evaluation]\n"
        "enabled = true\n"
        "interval_updates = 10\n"
        "seed_start = 100\n"
        "seed_num = 64\n"
        "seed_stride = 2\n"
        "temperature = 0.5\n"
    )
    args = parse_args(["--config", str(config_path)])
    assert args.eval_enabled is True
    assert args.eval_interval_updates == 10
    assert args.eval_seed_start == 100
    assert args.eval_seed_num == 64
    assert args.eval_seed_stride == 2
    assert args.eval_temperature == pytest.approx(0.5)

    with pytest.raises(ValueError, match="eval_temperature"):
        parse_args(["--eval-temperature", "-0.1"])
    with pytest.raises(ValueError, match="eval_seed_num"):
        parse_args(["--eval-seed-num", "0"])
    with pytest.raises(ValueError, match="eval_interval_updates"):
        parse_args(["--eval-interval-updates", "0"])


def test_resume_allows_extending_total_steps_and_cooldown(tmp_path: Path) -> None:
    base = parse_args(
        [
            "--total-steps",
            "200000000",
            "--lr",
            "0.00088296365",
            "--lr-min-ratio",
            "0.025",
            "--entropy-target-start",
            "0.5",
            "--entropy-target-end",
            "0.5",
        ]
    )
    (tmp_path / "config.json").write_text(
        json.dumps(config_for_save(vars(base), runtime_keys=RUNTIME_KEYS))
    )

    resumed = parse_args(
        [
            "--resume-dir",
            str(tmp_path),
            "--total-steps",
            "4500000000",
            "--lr-decay-start-step",
            "4100000000",
            "--lr-min-ratio",
            "0.01",
            "--wandb-name",
            "resumed-4p5g",
        ]
    )
    assert resumed.total_steps == 4_500_000_000
    assert resumed.lr_decay_start_step == 4_100_000_000
    assert resumed.lr_min_ratio == pytest.approx(0.01)


def test_resume_migrates_legacy_rope_config_and_rejects_unsupported_settings(
    tmp_path: Path,
) -> None:
    base = parse_args(["--total-steps", "200000000", "--entropy-target-start", "0.5"])
    saved = config_for_save(vars(base), runtime_keys=RUNTIME_KEYS)
    legacy_rope = {
        **saved,
        "proximal_ewma": False,
        "proximal_ewma_com": 256.0,
        "lr_schedule": "power",
        "lr_warmup": False,
        "lr_warmup_fraction": 0.04,
        "lr_decay_fraction": 0.15,
        "lr_resume_warmup_steps": 0,
        "lr_resume_warmup_start_step": None,
        "lr_resume_warmup_start_lr": None,
        "grpo_mode": "max_rel",
        "per_mu_reward_scale": True,
        "entropy_coef_end": None,
        "entropy_schedule_start_fraction": 0.0,
        "distill_teacher_checkpoint": None,
        "distill_coef": 0.0,
        "distill_decay_steps": 100_000_000,
        "distill_decay_start_steps": 0,
        "distill_schedule_floor": 0.0,
        "distill_teacher_steps": 0,
        "distill_stop_after_teacher": False,
        "distill_epochs": 1,
        "distill_value_coef": 0.0,
        "distill_value_follow_policy_schedule": False,
        "model_critic_channels": 0,
        "model_kernel_size": 3,
        "model_global_context": False,
        "model_grid_attention": False,
    }
    (tmp_path / "config.json").write_text(json.dumps(legacy_rope))

    resumed = parse_args(
        [
            "--resume-dir",
            str(tmp_path),
            "--total-steps",
            "4500000000",
            "--lr-decay-start-step",
            "4100000000",
            "--lr-min-ratio",
            "0.01",
        ]
    )
    assert resumed.total_steps == 4_500_000_000
    assert resumed.model_token_heads == 2
    assert not hasattr(resumed, "proximal_ewma")
    assert not hasattr(resumed, "lr_schedule")

    with pytest.raises(ValueError, match="disallowed keys"):
        parse_args(["--resume-dir", str(tmp_path), "--model-channels", "128"])

    for overrides, pattern in (
        ({"model_token_heads": 0}, "non-token"),
        ({"proximal_ewma": True}, "proximal_ewma"),
        ({"lr_schedule": "wsd"}, "lr_schedule"),
        ({"lr_warmup": True}, "lr_warmup"),
        ({"per_mu_reward_scale": False}, "scalar reward scaling"),
        ({"grpo_mode": "std"}, "grpo_mode"),
        ({"distill_coef": 0.5}, "distillation"),
        ({"entropy_coef_end": 0.001}, "entropy_coef_end"),
        ({"unknown_flag": 1}, "unknown saved config keys"),
    ):
        (tmp_path / pattern.replace(" ", "_")).mkdir(exist_ok=True)
        bad_dir = tmp_path / pattern.replace(" ", "_")
        (bad_dir / "config.json").write_text(json.dumps({**legacy_rope, **overrides}))
        with pytest.raises(ValueError, match=pattern):
            parse_args(["--resume-dir", str(bad_dir)])

    # Older pre-refactor configs omitting lr_schedule, per_mu_reward_scale, or grpo_mode
    # are also rejected because their historical defaults are no longer supported.
    for omitted_key, pattern in (
        ("lr_schedule", "lr_schedule='cosine'"),
        ("per_mu_reward_scale", "scalar reward scaling"),
        ("grpo_mode", "grpo_mode='std'"),
    ):
        older = {k: v for k, v in legacy_rope.items() if k != omitted_key}
        older_dir = tmp_path / f"omit_{omitted_key}"
        older_dir.mkdir()
        (older_dir / "config.json").write_text(json.dumps(older))
        with pytest.raises(ValueError, match=pattern):
            parse_args(["--resume-dir", str(older_dir)])


def test_per_mu_reward_scaler_scales_buckets_independently_and_round_trips() -> None:
    scaler = PerMURewardScaler()
    rewards = torch.tensor([[10.0, -10.0, 1.0, -1.0], [10.0, -10.0, 1.0, -1.0]])
    buckets = torch.tensor([[0, 0, 34, 34], [0, 0, 34, 34]])
    scaled = scaler.scale(rewards, buckets)
    assert torch.allclose(scaled[:, :2], torch.tensor([[1.0, -1.0], [1.0, -1.0]]), atol=1e-5)
    assert torch.allclose(scaled[:, 2:], torch.tensor([[1.0, -1.0], [1.0, -1.0]]), atol=1e-5)

    restored = PerMURewardScaler()
    restored.load_state_dict(scaler.state_dict())
    assert restored.count[0] == 4
    assert restored.count[34] == 4
    assert restored.count[1] == 0

    with pytest.raises(ValueError, match="scalar reward_scaler"):
        restored.load_state_dict({"epsilon": 1e-8, "count": 1, "mean": 0.0, "m2": 1.0})
