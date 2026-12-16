from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc061.encoder import CRITIC_FEATURE_SHAPE, NUM_PLANES
from ahcrl.contests.ahc061.train_ppo import (
    RUNTIME_KEYS,
    FP32MasterWeights,
    ProximalPolicyEWMA,
    RunningRewardScaler,
    _compute_advantages,
    _entropy_coef,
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
