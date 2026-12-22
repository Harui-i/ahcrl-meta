from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc061.encoder import CRITIC_FEATURE_SHAPE, NUM_PLANES
from ahcrl.contests.ahc061.train_ppo import (
    RUNTIME_KEYS,
    FP32MasterWeights,
    PerMURewardScaler,
    ProximalPolicyEWMA,
    RunningRewardScaler,
    _compute_advantages,
    _distill_coefficient,
    _distill_schedule_factor,
    _distillation_enabled,
    _entropy_coef,
    _entropy_schedule_progress,
    _learning_rate,
    _masked_categorical_kl,
    create_model,
    parse_args,
    update_model,
)
from ahcrl.training import (
    TrainingProgress,
    config_for_save,
    load_latest_training_checkpoint,
    save_training_checkpoint,
)


def test_parse_args_uses_shared_toml_sections(tmp_path: Path) -> None:
    config_path = tmp_path / "ppo.toml"
    config_path.write_text(
        "[training]\nnum_envs = 4\ndevice = 'cpu'\n\n"
        "[model]\nchannels = 8\nblocks = 1\n\n"
        "[contest]\npf_particles = 2\n"
    )
    args = parse_args(["--config", str(config_path), "--fixed-m", "4", "--fixed-u", "3"])
    assert args.num_envs == 4
    assert args.env_workers == 0
    assert args.model_channels == 8
    assert args.model_blocks == 1
    assert args.pf_particles == 2
    assert args.fixed_m == 4
    assert args.fixed_u == 3


def test_parse_args_accepts_and_rejects_env_workers() -> None:
    assert parse_args(["--env-workers", "3"]).env_workers == 3
    with pytest.raises(ValueError, match="env_workers"):
        parse_args(["--env-workers", "-1"])


def test_parse_args_supports_proximal_ewma_and_rejects_invalid_com() -> None:
    defaults = parse_args([])
    assert defaults.proximal_ewma is True
    assert defaults.proximal_ewma_com == 256.0

    args = parse_args(["--no-proximal-ewma", "--proximal-ewma-com", "8"])

    assert args.proximal_ewma is False
    assert args.proximal_ewma_com == 8.0
    with pytest.raises(ValueError, match="proximal_ewma_com"):
        parse_args(["--proximal-ewma-com", "0"])


@pytest.mark.parametrize(
    "config_name",
    [
        "ppo_smoke.toml",
        "ppo_train.toml",
        "ppo_modula.toml",
        "ppo_modula_grpo.toml",
        "ppo_rope_tokens.toml",
        "ppo_rope_tokens_modula.toml",
    ],
)
def test_tracked_ppo_configs_explicitly_disable_proximal_ewma(config_name: str) -> None:
    config_path = (
        Path(__file__).resolve().parents[3] / "contests" / "ahc-061" / "configs" / config_name
    )

    args = parse_args(["--config", str(config_path)])

    assert args.proximal_ewma is False
    assert args.proximal_ewma_com == 256.0
    assert args.per_mu_reward_scale is True


def test_proximal_policy_ewma_uses_bias_corrected_fp32_weights_and_round_trips() -> None:
    args = parse_args(
        [
            "--device",
            "cpu",
            "--model-channels",
            "4",
            "--model-blocks",
            "1",
            "--no-obs-norm",
        ]
    )
    model = create_model(args, torch.device("cpu"))
    source = [parameter for parameter in model.parameters() if parameter.requires_grad]
    for parameter in source:
        parameter.data.zero_()
    ewma = ProximalPolicyEWMA(model, source, center_of_mass=1.0)
    assert all(not name.startswith("value.") for name, _ in ewma.model.named_parameters())
    assert sum(parameter.numel() for parameter in ewma.model.parameters()) == sum(
        parameter.numel() for parameter in model.policy.parameters()
    )
    for parameter in source:
        parameter.data.fill_(2.0)

    ewma.update(source)

    assert ewma.decay == pytest.approx(0.5)
    assert ewma.effective_center_of_mass == pytest.approx(1.0 / 3.0)
    for parameter in ewma.master_parameters:
        assert torch.allclose(parameter, torch.full_like(parameter, 4.0 / 3.0))

    restored = ProximalPolicyEWMA(model, source, center_of_mass=1.0)
    restored.load_state_dict(ewma.state_dict())
    assert restored.total_weight == pytest.approx(ewma.total_weight)
    assert restored.weighted_age == pytest.approx(ewma.weighted_age)
    for left, right in zip(restored.master_parameters, ewma.master_parameters, strict=True):
        assert torch.equal(left, right)


def test_checkpoint_round_trips_master_weights_and_reward_scaler(tmp_path: Path) -> None:
    args = parse_args(["--device", "cpu", "--model-channels", "8", "--model-blocks", "1"])
    model = create_model(args, torch.device("cpu"))
    master = FP32MasterWeights(model)
    proximal = ProximalPolicyEWMA(model, master.parameters, center_of_mass=8.0)
    proximal.update(master.parameters)
    optimizer = torch.optim.AdamW(master.parameters, lr=args.lr)
    scaler = RunningRewardScaler()
    scaler.scale(torch.tensor([[1.0, 2.0]]))
    config = config_for_save(vars(args), runtime_keys=RUNTIME_KEYS)
    save_training_checkpoint(
        tmp_path,
        model=model,
        optimizer=optimizer,
        config=config,
        progress=TrainingProgress(global_step=8, update=1),
        extras={
            "master_weights": master.state_dict(),
            "proximal_policy_ewma": proximal.state_dict(),
            "reward_scaler": scaler.state_dict(),
        },
    )
    loaded_model = create_model(args, torch.device("cpu"))
    loaded_master = FP32MasterWeights(loaded_model)
    loaded_proximal = ProximalPolicyEWMA(loaded_model, loaded_master.parameters, center_of_mass=8.0)
    loaded_optimizer = torch.optim.AdamW(loaded_master.parameters, lr=args.lr)
    loaded = load_latest_training_checkpoint(
        tmp_path, model=loaded_model, optimizer=loaded_optimizer, device=torch.device("cpu")
    )
    loaded_master.load_state_dict(loaded.extras["master_weights"])
    loaded_proximal.load_state_dict(loaded.extras["proximal_policy_ewma"])
    assert loaded.progress == TrainingProgress(global_step=8, update=1)
    assert loaded.config == config
    assert loaded_proximal.total_weight == pytest.approx(proximal.total_weight)


def test_update_model_records_proximal_diagnostics_for_identical_policies() -> None:
    args = parse_args(
        [
            "--device",
            "cpu",
            "--model-channels",
            "4",
            "--model-blocks",
            "1",
            "--no-obs-norm",
            "--epochs",
            "1",
            "--minibatch-size",
            "2",
            "--entropy-target-start",
            "0.85",
        ]
    )
    model = create_model(args, torch.device("cpu"))
    master_weights = FP32MasterWeights(model)
    optimizer = torch.optim.AdamW(master_weights.parameters, lr=0.01)
    proximal = ProximalPolicyEWMA(model, master_weights.parameters, center_of_mass=2.0)
    observations = torch.randn(1, 2, NUM_PLANES, 8, 8)
    critic_features = torch.zeros(1, 2, *CRITIC_FEATURE_SHAPE)
    masks = torch.ones(1, 2, 64, dtype=torch.bool)
    with torch.inference_mode():
        logits, values = model(
            observations.flatten(0, 1), critic_features.flatten(0, 1), normalize_input=False
        )
        distribution = torch.distributions.Categorical(logits=logits.float())
        actions = torch.tensor([0, 1])
        behavior_logprobs = distribution.log_prob(actions)
    rollout = {
        "obs": observations,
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
        proximal,
        proximal.model,
    )

    assert stats["clip_frac"] == pytest.approx(0.0)
    assert stats["current_behavior_approx_kl"] == pytest.approx(0.0, abs=1e-7)
    assert stats["behavior_proximal_approx_kl"] == pytest.approx(0.0, abs=1e-7)
    assert stats["proximal_current_kl"] == pytest.approx(0.0, abs=1e-7)
    assert stats["proximal_behavior_ratio_mean"] == pytest.approx(1.0)
    assert stats["proximal_behavior_ratio_std"] == pytest.approx(0.0)
    assert stats["proximal_behavior_ratio_ess_fraction"] == pytest.approx(1.0)
    with torch.inference_mode():
        updated_logits = model.policy_logits(observations.flatten(0, 1), False)
        updated_entropy = torch.distributions.Categorical(logits=updated_logits.float()).entropy()
    expected = (updated_entropy / masks.sum(dim=-1).log().flatten()).mean().item()
    assert stats["post_update_normalized_entropy_valid_count"] == 2
    assert stats["post_update_normalized_entropy"] == pytest.approx(expected)


def test_distill_stops_when_teacher_behavior_ends() -> None:
    args = parse_args(
        [
            "--distill-teacher-checkpoint",
            "teacher.pt",
            "--distill-coef",
            "1",
            "--distill-decay-steps",
            "0",
            "--distill-teacher-steps",
            "5000",
            "--distill-stop-after-teacher",
        ]
    )
    assert _distill_coefficient(args, 4999) == 1.0
    assert _distill_coefficient(args, 5000) == 0.0


def test_distill_decay_starts_after_hold_and_clamps_at_zero() -> None:
    args = parse_args(
        [
            "--distill-teacher-checkpoint",
            "teacher.pt",
            "--distill-coef",
            "1",
            "--distill-decay-start-steps",
            "20000000",
            "--distill-decay-steps",
            "80000000",
            "--distill-value-follow-policy-schedule",
        ]
    )
    assert _distill_schedule_factor(args, 5_000_000) == 1.0
    assert _distill_schedule_factor(args, 20_000_000) == 1.0
    assert _distill_schedule_factor(args, 60_000_000) == pytest.approx(0.5)
    assert _distill_schedule_factor(args, 100_000_000) == 0.0


def test_distill_decay_floor_preserves_weak_teacher_regularization() -> None:
    args = parse_args(
        [
            "--distill-teacher-checkpoint",
            "teacher.pt",
            "--distill-coef",
            "1",
            "--distill-decay-start-steps",
            "20000000",
            "--distill-decay-steps",
            "80000000",
            "--distill-schedule-floor",
            "0.1",
            "--distill-value-follow-policy-schedule",
            "--distill-value-coef",
            "0.5",
        ]
    )
    assert _distill_coefficient(args, 61_440_000) == pytest.approx(0.482)
    assert _distill_coefficient(args, 100_000_000) == pytest.approx(0.1)
    assert args.distill_value_coef * _distill_schedule_factor(args, 200_000_000) == pytest.approx(
        0.05
    )


def test_distill_only_updates_policy_and_scaled_value_without_ppo_loss() -> None:
    args = parse_args(
        [
            "--device",
            "cpu",
            "--model-channels",
            "4",
            "--model-blocks",
            "1",
            "--no-obs-norm",
            "--minibatch-size",
            "2",
        ]
    )
    model = create_model(args, torch.device("cpu"))
    master = FP32MasterWeights(model)
    optimizer = torch.optim.AdamW(master.parameters, lr=0.001)
    obs = torch.randn(1, 2, NUM_PLANES, 8, 8)
    critic = torch.zeros(1, 2, *CRITIC_FEATURE_SHAPE)
    mask = torch.ones(1, 2, 64, dtype=torch.bool)
    with torch.no_grad():
        logits, values = model(obs.flatten(0, 1), critic.flatten(0, 1), False)
        logprobs = torch.distributions.Categorical(logits=logits.float()).log_prob(
            torch.tensor([0, 1])
        )
    target = logits.detach().clone()
    target[:, 0] += 3
    rollout = {
        "obs": obs,
        "critic_features": critic,
        "actions": torch.tensor([[0, 1]]),
        "logprobs": logprobs.reshape(1, 2),
        "advantages": torch.tensor([[10.0, -10.0]]),
        "returns": values.detach().reshape(1, 2) + 10,
        "masks": mask,
        "teacher_logits": target.reshape(1, 2, 64),
        "teacher_values": (values.detach().reshape(1, 2) + 2) / 2,
    }
    stats = update_model(
        model,
        model,
        optimizer,
        rollout,
        args,
        torch.device("cpu"),
        master,
        distill_coef=1.0,
        distill_value_coef=0.5,
        teacher_value_scale=2.0,
        distill_only=True,
        update_epochs=1,
    )
    assert stats["weighted_policy_loss"] == 0
    assert stats["weighted_value_loss"] == 0
    assert stats["distill_kl"] > 0
    assert stats["distill_value_loss"] == pytest.approx(2.0)


def test_grpo_per_step_advantages_and_schedules() -> None:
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
            "0.5",
            "--per-step-adv-norm",
            "--lr",
            "0.001",
            "--lr-schedule",
            "cosine",
            "--lr-warmup",
            "--lr-warmup-fraction",
            "0.1",
            "--lr-min-ratio",
            "0.1",
            "--total-steps",
            "1000",
            "--entropy-coef",
            "0.003",
            "--entropy-coef-end",
            "0.001",
        ]
    )
    assert _learning_rate(args, 0) == pytest.approx(0.0)
    assert _learning_rate(args, 50) == pytest.approx(0.0005)
    assert _learning_rate(args, 100) == pytest.approx(0.001)
    assert _learning_rate(args, 1000) == pytest.approx(0.0001)
    assert _entropy_coef(args, 0) == pytest.approx(0.003)
    assert _entropy_coef(args, 500) == pytest.approx(0.002)
    assert _entropy_coef(args, 1000) == pytest.approx(0.001)

    rollout = {
        "advantages": torch.tensor([[1.0, -1.0, 2.0, -2.0], [0.0, 0.0, 0.0, 0.0]]),
        "dones": torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
        "scores": torch.tensor([[0, 0, 0, 0], [100_000, 300_000, 200_000, 200_000]]),
    }
    blended = _compute_advantages(rollout, args, torch.device("cpu"))
    assert blended.shape == (8,)
    assert blended[4] < 0.0
    assert blended[5] > 0.0
    assert blended[6] == pytest.approx(0.0)
    assert blended[7] == pytest.approx(0.0)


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


def test_delayed_entropy_schedule() -> None:
    from ahcrl.training.entropy import build_entropy_controller

    args = parse_args(
        [
            "--total-steps",
            "400000000",
            "--entropy-target-start",
            "0.5",
            "--entropy-target-end",
            "0.1",
            "--entropy-schedule-start-fraction",
            "0.75",
        ]
    )
    controller = build_entropy_controller(vars(args))
    assert controller is not None
    assert controller.target_at(_entropy_schedule_progress(args, 200_000_000)) == pytest.approx(0.5)
    assert controller.target_at(_entropy_schedule_progress(args, 300_000_000)) == pytest.approx(0.5)
    assert controller.target_at(_entropy_schedule_progress(args, 350_000_000)) == pytest.approx(0.3)
    assert controller.target_at(_entropy_schedule_progress(args, 400_000_000)) == pytest.approx(0.1)
    with pytest.raises(ValueError, match="entropy_schedule_start_fraction"):
        parse_args(["--entropy-schedule-start-fraction", "1"])


def test_masked_categorical_kl_matches_exact_kl_and_avoids_underflow_inf() -> None:
    mask = torch.tensor([[True, True, False], [True, True, False]])
    p_logits = torch.tensor([[1.0, 0.0, 5.0], [1.0, 0.0, 5.0]])
    q_logits = torch.tensor([[0.5, -0.5, 10.0], [120.0, 0.0, 10.0]])
    p_dist = torch.distributions.Categorical(logits=p_logits.masked_fill(~mask, -1e9))
    q_dist = torch.distributions.Categorical(logits=q_logits.masked_fill(~mask, -1e9))

    kl = _masked_categorical_kl(p_dist, q_dist, mask)

    # First row matches exact KL over the two valid actions.
    exact_0 = torch.distributions.kl_divergence(
        torch.distributions.Categorical(logits=p_logits[0, :2]),
        torch.distributions.Categorical(logits=q_logits[0, :2]),
    )
    assert kl[0].item() == pytest.approx(exact_0.item(), rel=1e-5, abs=1e-6)
    # Second row has float32 prob underflow in q_dist (exp(-100) == 0), where
    # PyTorch's kl_divergence returns inf, but log-space masked KL stays finite.
    assert torch.isinf(torch.distributions.kl_divergence(p_dist, q_dist)[1])
    assert torch.isfinite(kl[1])
    p_probs_1 = torch.softmax(p_logits[1, :2], dim=-1)
    expected_1 = (
        p_probs_1
        * (torch.log_softmax(p_logits[1, :2], dim=-1) - torch.log_softmax(q_logits[1, :2], dim=-1))
    ).sum()
    assert kl[1].item() == pytest.approx(expected_1.item(), rel=1e-5, abs=1e-5)


def test_parse_args_supports_evaluation_section_and_validation(tmp_path: Path) -> None:
    defaults = parse_args([])
    assert defaults.eval_enabled is True
    assert defaults.eval_interval_updates is None
    assert defaults.eval_seed_start == 0
    assert defaults.eval_seed_num == 256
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


def test_resume_allows_disabling_proximal_ewma_and_distillation(tmp_path: Path) -> None:
    import json

    base = parse_args(
        [
            "--total-steps",
            "400000000",
            "--lr",
            "0.00088296365",
            "--lr-min-ratio",
            "0.05",
            "--proximal-ewma",
            "--distill-teacher-checkpoint",
            "teacher.pt",
            "--distill-coef",
            "1.0",
            "--entropy-target-start",
            "0.5",
            "--entropy-target-end",
            "0.5",
        ]
    )
    assert _distillation_enabled(base) is True
    (tmp_path / "config.json").write_text(
        json.dumps(config_for_save(vars(base), runtime_keys=RUNTIME_KEYS))
    )

    resumed = parse_args(
        [
            "--resume-dir",
            str(tmp_path),
            "--total-steps",
            "1000000000",
            "--no-proximal-ewma",
            "--distill-coef",
            "0.0",
            "--entropy-target-start",
            "0.5",
            "--entropy-target-end",
            "0.5",
            "--wandb-name",
            "resumed-1g",
        ]
    )
    assert resumed.proximal_ewma is False
    assert resumed.total_steps == 1_000_000_000
    assert _distillation_enabled(resumed) is False
    fresh_1g = parse_args(
        [
            "--total-steps",
            "1000000000",
            "--lr",
            "0.00088296365",
            "--lr-min-ratio",
            "0.05",
        ]
    )
    for step in (400_000_000, 700_000_000, 1_000_000_000):
        assert _learning_rate(resumed, step) == pytest.approx(_learning_rate(fresh_1g, step))


def test_resume_lr_linear_warmup_interpolates_from_previous_lr_to_schedule(tmp_path: Path) -> None:
    import json

    base = parse_args(
        [
            "--total-steps",
            "200000000",
            "--lr",
            "0.00088296365",
            "--lr-schedule",
            "cosine",
            "--lr-min-ratio",
            "0.05",
            "--no-proximal-ewma",
        ]
    )
    (tmp_path / "config.json").write_text(
        json.dumps(config_for_save(vars(base), runtime_keys=RUNTIME_KEYS))
    )
    resume_step = 200_000_000
    prev_lr = _learning_rate(base, resume_step)
    resumed = parse_args(
        [
            "--resume-dir",
            str(tmp_path),
            "--total-steps",
            "1500000000",
            "--lr-resume-warmup-steps",
            "50000000",
            "--lr-resume-warmup-start-step",
            str(resume_step),
            "--lr-resume-warmup-start-lr",
            str(prev_lr),
        ]
    )
    fresh_1p5g = parse_args(
        [
            "--total-steps",
            "1500000000",
            "--lr",
            "0.00088296365",
            "--lr-schedule",
            "cosine",
            "--lr-min-ratio",
            "0.05",
        ]
    )
    assert _learning_rate(resumed, resume_step) == pytest.approx(prev_lr)
    mid_step = resume_step + 25_000_000
    assert _learning_rate(resumed, mid_step) == pytest.approx(
        0.5 * (prev_lr + _learning_rate(fresh_1p5g, mid_step))
    )
    for step in (250_000_000, 850_000_000, 1_500_000_000):
        assert _learning_rate(resumed, step) == pytest.approx(_learning_rate(fresh_1p5g, step))
    with pytest.raises(ValueError, match="lr_resume_warmup_steps"):
        parse_args(["--lr-resume-warmup-steps", "-1"])


def test_per_mu_reward_scaler_scales_buckets_independently_and_round_trips() -> None:
    assert parse_args([]).per_mu_reward_scale is True
    assert parse_args(["--no-per-mu-reward-scale"]).per_mu_reward_scale is False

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
        restored.load_state_dict(RunningRewardScaler().state_dict())
    with pytest.raises(ValueError, match="per-MU reward_scaler"):
        RunningRewardScaler().load_state_dict(scaler.state_dict())


def test_resume_preserves_legacy_defaults_for_missing_keys(tmp_path: Path) -> None:
    import json

    fresh = parse_args([])
    assert fresh.per_mu_reward_scale is True
    assert fresh.lr_schedule == "power"
    assert fresh.grpo_mode == "max_rel"

    legacy = config_for_save(vars(fresh), runtime_keys=RUNTIME_KEYS)
    legacy.pop("per_mu_reward_scale")
    legacy.pop("lr_schedule")
    legacy.pop("grpo_mode")
    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    (legacy_dir / "config.json").write_text(json.dumps(legacy))
    resumed_legacy = parse_args(["--resume-dir", str(legacy_dir)])
    assert resumed_legacy.per_mu_reward_scale is False
    assert resumed_legacy.lr_schedule == "cosine"
    assert resumed_legacy.grpo_mode == "std"

    modern = config_for_save(vars(fresh), runtime_keys=RUNTIME_KEYS)
    modern_dir = tmp_path / "modern"
    modern_dir.mkdir()
    (modern_dir / "config.json").write_text(json.dumps(modern))
    resumed_modern = parse_args(["--resume-dir", str(modern_dir)])
    assert resumed_modern.per_mu_reward_scale is True
    assert resumed_modern.lr_schedule == "power"
    assert resumed_modern.grpo_mode == "max_rel"


def test_wsd_learning_rate_schedule_and_decay_branch(tmp_path: Path) -> None:
    import json

    args = parse_args(
        [
            "--total-steps",
            "200000000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "wsd",
            "--lr-decay-fraction",
            "0.15",
            "--lr-min-ratio",
            "0.05",
        ]
    )
    assert _learning_rate(args, 0) == pytest.approx(0.001)
    assert _learning_rate(args, 100_000_000) == pytest.approx(0.001)
    assert _learning_rate(args, 170_000_000) == pytest.approx(0.001)
    assert _learning_rate(args, 185_000_000) == pytest.approx(0.001 * 0.525)
    assert _learning_rate(args, 200_000_000) == pytest.approx(0.001 * 0.05)

    # Warmup + stable + linear decay
    warm = parse_args(
        [
            "--total-steps",
            "1000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "wsd",
            "--lr-warmup",
            "--lr-warmup-fraction",
            "0.1",
            "--lr-decay-fraction",
            "0.2",
            "--lr-min-ratio",
            "0.1",
        ]
    )
    assert _learning_rate(warm, 50) == pytest.approx(0.0005)
    assert _learning_rate(warm, 100) == pytest.approx(0.001)
    assert _learning_rate(warm, 800) == pytest.approx(0.001)
    assert _learning_rate(warm, 900) == pytest.approx(0.00055)
    assert _learning_rate(warm, 1000) == pytest.approx(0.0001)

    # Resume a stable trunk into an explicit decay branch via --lr-decay-start-step
    trunk = parse_args(
        [
            "--total-steps",
            "500000000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "wsd",
            "--lr-min-ratio",
            "1.0",
        ]
    )
    (tmp_path / "config.json").write_text(
        json.dumps(config_for_save(vars(trunk), runtime_keys=RUNTIME_KEYS))
    )
    branch = parse_args(
        [
            "--resume-dir",
            str(tmp_path),
            "--total-steps",
            "230000000",
            "--lr-decay-start-step",
            "200000000",
            "--lr-min-ratio",
            "0.05",
        ]
    )
    assert _learning_rate(branch, 200_000_000) == pytest.approx(0.001)
    assert _learning_rate(branch, 215_000_000) == pytest.approx(0.001 * 0.525)
    assert _learning_rate(branch, 230_000_000) == pytest.approx(0.001 * 0.05)

    with pytest.raises(ValueError, match="lr_schedule"):
        parse_args(["--lr-schedule", "invalid"])
    with pytest.raises(ValueError, match="lr_decay_fraction"):
        parse_args(["--lr-decay-fraction", "1.5"])
    with pytest.raises(ValueError, match="lr_decay_start_step"):
        parse_args(["--total-steps", "100", "--lr-decay-start-step", "200"])
    with pytest.raises(ValueError, match="lr_warmup_fraction \\+ lr_decay_fraction"):
        parse_args(
            [
                "--lr-schedule",
                "wsd",
                "--lr-warmup",
                "--lr-warmup-fraction",
                "0.6",
                "--lr-decay-fraction",
                "0.5",
            ]
        )


def test_grpo_max_rel_mode_preserves_seed_weighting_and_global_scale() -> None:
    # Two seeds (G=4): seed 0 has small spread (~2%), seed 1 has large spread (~25%).
    scores = torch.tensor(
        [[198_000.0, 200_000.0, 200_000.0, 202_000.0, 150_000.0, 200_000.0, 200_000.0, 250_000.0]]
    )
    rollout = {
        "advantages": torch.zeros((1, 8)),
        "dones": torch.ones((1, 8), dtype=torch.bool),
        "scores": scores,
    }
    base_cli = [
        "--num-envs",
        "8",
        "--rollout-steps",
        "100",
        "--seed-group-size",
        "4",
        "--grpo-weight",
        "1.0",
    ]
    adv_std = _compute_advantages(
        rollout, parse_args([*base_cli, "--grpo-mode", "std"]), torch.device("cpu")
    )
    adv_max = _compute_advantages(
        rollout, parse_args([*base_cli, "--grpo-mode", "max_rel"]), torch.device("cpu")
    )

    # Both modes are zero-mean within each seed group.
    for adv in (adv_std, adv_max):
        assert adv[:4].mean().item() == pytest.approx(0.0, abs=1e-5)
        assert adv[4:].mean().item() == pytest.approx(0.0, abs=1e-5)

    # Global scale of max_rel matches std=1.0 so grpo_weight blending stays consistent.
    assert adv_max.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)

    # std mode equalizes both seeds; max_rel weights the high-spread seed much more.
    assert abs(adv_std[3].item()) == pytest.approx(abs(adv_std[7].item()), rel=0.1)
    assert abs(adv_max[7].item()) > 10.0 * abs(adv_max[3].item())

    with pytest.raises(ValueError, match="grpo_mode"):
        parse_args(["--grpo-mode", "invalid"])


def test_power_configs_decay_lr_monotonically() -> None:
    configs_dir = Path("contests/ahc-061/configs")
    power_configs = (
        "ppo_modula.toml",
        "ppo_modula_grpo.toml",
        "ppo_rope_tokens.toml",
        "ppo_rope_tokens_modula.toml",
        "ppo_rope_tokens_modula_no_entropy.toml",
    )
    for name in power_configs:
        args = parse_args(["--config", str(configs_dir / name)])
        assert args.lr_schedule == "power"
        assert args.lr_min_ratio < 1.0
        warmup_steps = int(args.total_steps * args.lr_warmup_fraction) if args.lr_warmup else 0
        mid_step = max(warmup_steps + 1, int(args.total_steps * 0.5))
        lr_start = _learning_rate(args, warmup_steps)
        lr_mid = _learning_rate(args, mid_step)
        lr_end = _learning_rate(args, args.total_steps)
        assert lr_start == pytest.approx(args.lr)
        assert lr_start > lr_mid > lr_end >= args.lr * args.lr_min_ratio
        if not args.lr_warmup:
            extended = parse_args(
                ["--config", str(configs_dir / name), "--total-steps", str(args.total_steps * 5)]
            )
            assert _learning_rate(extended, args.total_steps) == pytest.approx(lr_end)


def test_power_learning_rate_schedule_is_horizon_free_and_supports_cooldown() -> None:
    short = parse_args(
        [
            "--total-steps",
            "200000000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "power",
            "--lr-power-t0",
            "100000000",
            "--lr-power-exponent",
            "0.5",
            "--lr-min-ratio",
            "0.1",
        ]
    )
    long = parse_args(
        [
            "--total-steps",
            "2000000000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "power",
            "--lr-power-t0",
            "100000000",
            "--lr-power-exponent",
            "0.5",
            "--lr-min-ratio",
            "0.1",
        ]
    )
    # Identical LR at the same step regardless of total_steps.
    for step in (0, 100_000_000, 200_000_000):
        assert _learning_rate(short, step) == pytest.approx(_learning_rate(long, step))
    assert _learning_rate(long, 0) == pytest.approx(0.001)
    assert _learning_rate(long, 300_000_000) == pytest.approx(0.0005)
    # Clamps to floor (0.001 * 0.1 = 0.0001) far out.
    assert _learning_rate(long, 20_000_000_000) == pytest.approx(0.0001)

    # Optional linear cooldown branch from an arbitrary checkpoint.
    branch = parse_args(
        [
            "--total-steps",
            "400000000",
            "--lr",
            "0.001",
            "--lr-schedule",
            "power",
            "--lr-power-t0",
            "100000000",
            "--lr-power-exponent",
            "0.5",
            "--lr-decay-start-step",
            "300000000",
            "--lr-min-ratio",
            "0.1",
        ]
    )
    assert _learning_rate(branch, 300_000_000) == pytest.approx(0.0005)
    assert _learning_rate(branch, 350_000_000) == pytest.approx(0.0003)
    assert _learning_rate(branch, 400_000_000) == pytest.approx(0.0001)

    with pytest.raises(ValueError, match="lr_power_t0"):
        parse_args(["--lr-power-t0", "0"])
    with pytest.raises(ValueError, match="lr_power_exponent"):
        parse_args(["--lr-power-exponent", "0"])
