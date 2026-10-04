import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from ahcrl.contests.ahc072 import train_ppo
from ahcrl.contests.ahc072.encoder import ACTION_COUNT, ACTIONS_PER_SOURCE, MAX_COLORS
from ahcrl.contests.ahc072.model import (
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    _AttentionBoardEncoder,
)
from ahcrl.contests.ahc072.train_ppo import (
    DEFAULT_CONFIG,
    _advance_action_history,
    _model_policy_logits,
    _policy_distributions,
    _PPOInferenceMethods,
    collect_rollout,
    create_model,
    parse_args,
    update_model,
)
from ahcrl.envs import RustVecEnv
from ahcrl.training import FixedSeedEvaluation, TrainingSeedCursor
from ahcrl.training.checkpoint import load_initial_model


def test_policy_logits_supports_actor_only_supervised_model() -> None:
    model = PPOModel(
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    ).policy
    observations = (
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(1, ACTION_COUNT, dtype=torch.uint8),
    )
    source_logits, conditional_logits = _model_policy_logits(
        model, observations, torch.zeros(1, dtype=torch.long)
    )
    assert source_logits.shape == (1, 400)
    assert conditional_logits.shape == (1, ACTION_COUNT // 400)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("key_length", [9, 413])
def test_packed_flash_attention_matches_masked_sdpa_and_gradients(key_length: int) -> None:
    from ahcrl.contests.ahc072.model import _masked_attention

    torch.manual_seed(72)
    query = torch.randn(3, 4, 413, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn(3, 4, key_length, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn_like(key, requires_grad=True)
    valid = torch.rand(3, key_length, device="cuda") > 0.5
    valid[:, -1] = True
    valid[0] = True
    valid[1] = False
    valid[1, -1] = True
    expected = torch.nn.functional.scaled_dot_product_attention(
        query, key, value, attn_mask=valid[:, None, None, :], scale=1 / 16
    )
    actual = _masked_attention(query, key, value, valid, scale=1 / 16)
    torch.testing.assert_close(actual, expected, atol=0.016, rtol=0.016)
    gradient = torch.randn_like(actual)
    for reference, packed in zip(
        torch.autograd.grad(expected, (query, key, value), gradient),
        torch.autograd.grad(actual, (query, key, value), gradient),
        strict=True,
    ):
        torch.testing.assert_close(packed, reference, atol=0.032, rtol=0.032)
        assert torch.isfinite(packed).all()


def test_defaults_use_modula_and_proximal_ewma() -> None:
    args = parse_args([])
    assert args.optimizer == "modula"
    assert args.proximal_ewma
    assert args.proximal_ewma_com == 256.0
    assert args.max_operations == 100_000
    assert DEFAULT_CONFIG["model_architecture"] == "cell_stack_sequence_v4_source_conditioned"


def test_rollout_actor_returns_same_logprob_as_conditioned_policy() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    model = create_model(args, torch.device("cpu"))
    floor = torch.zeros(2, 20, 20, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    mask = torch.zeros(2, ACTION_COUNT, dtype=torch.uint8)
    mask[:, :ACTIONS_PER_SOURCE] = 1
    inputs = (floor, nests, stacks, mask)
    with torch.inference_mode():
        actions, logprob, source_logprob, finite, _, legal_count = train_ppo._RolloutActor(model)(
            *inputs
        )
        sources = actions // ACTIONS_PER_SOURCE
        logits = model.policy_logits(*inputs, sources)
        distributions = _policy_distributions(logits, mask.bool(), sources)
        expected = train_ppo._action_logprob(distributions, actions)
        assert finite.item()
        assert legal_count.item() == mask.count_nonzero().item()
        assert (sources == 0).all()
        torch.testing.assert_close(logprob, expected)
        torch.testing.assert_close(source_logprob, distributions[0].log_prob(sources))


@pytest.mark.parametrize("board_size", [12, 20])
def test_compact_masks_preserve_encoder_outputs_distributions_and_gradients(
    board_size: int,
) -> None:
    from ahcrl.contests.ahc072.model import _BoardEncoder, compact_action_mask

    torch.manual_seed(72)
    mask = torch.rand(2, ACTION_COUNT) > 0.9
    sources = torch.tensor([3, 117])
    compact = compact_action_mask(mask, sources)
    stacks = torch.zeros(2, 8, board_size, board_size, dtype=torch.uint8)
    cropped = mask.reshape(2, 20, 20, ACTIONS_PER_SOURCE)
    cropped = cropped[:, :board_size, :board_size].reshape(2, -1)
    # Zero-colored stacks exercise the historical mask-derived height fallback.
    torch.testing.assert_close(
        _BoardEncoder._infer_height(stacks, compact),
        _BoardEncoder._infer_height(stacks, cropped),
    )
    logits = (
        torch.randn(2, 400, requires_grad=True),
        torch.randn(2, ACTIONS_PER_SOURCE, requires_grad=True),
    )
    original = _policy_distributions(logits, mask, sources)
    compressed = _policy_distributions(logits, compact, sources)
    for expected, actual in zip(original, compressed, strict=True):
        torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
        torch.testing.assert_close(actual.entropy(), expected.entropy(), rtol=0, atol=0)
    original_loss = torch.stack([dist.entropy().sum() for dist in original]).sum()
    compressed_loss = torch.stack([dist.entropy().sum() for dist in compressed]).sum()
    for expected, actual in zip(
        torch.autograd.grad(original_loss, logits),
        torch.autograd.grad(compressed_loss, logits),
        strict=True,
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cell_attention_ppo_config_keeps_compile_enabled() -> None:
    args = parse_args(
        [
            "--config",
            "contests/ahc-072/configs/ppo_modula_noewma_ezcur.toml",
            "--model-context",
            "attention",
            "--model-blocks",
            "2",
        ]
    )
    assert args.compile and args.total_steps == 20_000_000 and not args.proximal_ewma
    model = create_model(args, torch.device("cpu"))
    assert model.context == "attention"
    assert isinstance(model.policy.encoder, _AttentionBoardEncoder)
    assert isinstance(model.value.encoder, _AttentionBoardEncoder)
    assert len(model.policy.encoder.context.layers) == 2
    assert len(model.value.encoder.context.layers) == 2


def test_configured_operation_limit_and_generator_options_parse() -> None:
    args = parse_args(["--max-operations", "123", "--fixed-rho", "0.3", "--fixed-beta", "0.1"])
    assert args.max_operations == 123
    assert args.fixed_rho == 0.3
    assert args.fixed_beta == 0.1


def test_model_creation_from_smoke_config() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    model = create_model(args, torch.device("cpu"))
    assert model.architecture == "cell_stack_sequence_v4_source_conditioned"
    assert model.policy.encoder.board_size == 20
    assert model.value.encoder.board_size == 20
    source_logits, conditional_logits = model.policy_logits(
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 20, 20, dtype=torch.uint8),
        torch.zeros(1, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(1, ACTION_COUNT, dtype=torch.uint8),
        torch.zeros(1, dtype=torch.long),
    )
    assert source_logits.shape == (1, 400)
    assert conditional_logits.shape == (1, ACTION_COUNT // 400)


def test_model_creation_uses_maximum_board_size_when_training_on_fixed_board() -> None:
    args = parse_args(["--fixed-n", "12"])
    model = create_model(args, torch.device("cpu"))

    assert args.fixed_n == 12
    assert model.policy.encoder.board_size == 20
    assert model.value.encoder.board_size == 20


def test_fixed_board_crop_matches_full_padded_model_outputs_and_gradients() -> None:
    torch.manual_seed(1234)
    full = PPOModel(channels=8, spatial_blocks=1)
    cropped = PPOModel(channels=8, spatial_blocks=1, board_size=12)
    cropped.load_state_dict(full.state_dict())
    batch = 2
    board_size = 12
    floor = torch.zeros(batch, 20, 20, dtype=torch.uint8)
    floor[:, :board_size, :board_size] = 1
    nests = torch.zeros_like(floor)
    nests[:, :board_size, :board_size] = torch.randint(
        0, MAX_COLORS + 1, (batch, board_size, board_size), dtype=torch.uint8
    )
    stacks = torch.zeros(batch, 8, 20, 20, dtype=torch.uint8)
    for level in range(3):
        stacks[:, level, :board_size, :board_size] = torch.randint(
            1, MAX_COLORS + 1, (batch, board_size, board_size), dtype=torch.uint8
        )
    action_mask = torch.zeros(batch, ACTION_COUNT, dtype=torch.uint8)
    action_mask = action_mask.reshape(batch, 20, 20, ACTIONS_PER_SOURCE)
    action_mask[:, :board_size, :board_size, :40] = 1
    action_mask = action_mask.reshape(batch, ACTION_COUNT)
    observations = (floor, nests, stacks, action_mask)
    source_ids = torch.tensor([0, (board_size - 1) * 20 + board_size - 1])

    full_logits, full_value = full(*observations, source_ids)
    cropped_logits, cropped_value = cropped(*observations, source_ids)
    for actual, expected in zip(cropped_logits, full_logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(cropped_value, full_value, rtol=1e-5, atol=1e-6)

    cropped_distributions = _policy_distributions(cropped_logits, action_mask.bool(), source_ids)
    full_distributions = _policy_distributions(full_logits, action_mask.bool(), source_ids)
    cropped_loss = (
        sum(distribution.entropy().mean() for distribution in cropped_distributions)
        + cropped_value.square().mean()
    )
    full_loss = (
        sum(distribution.entropy().mean() for distribution in full_distributions)
        + full_value.square().mean()
    )
    cropped_loss.backward()
    full_loss.backward()
    parameters = zip(cropped.parameters(), full.parameters(), strict=True)
    for cropped_parameter, full_parameter in parameters:
        assert cropped_parameter.grad is not None
        assert full_parameter.grad is not None
        torch.testing.assert_close(
            cropped_parameter.grad, full_parameter.grad, rtol=1e-3, atol=1e-4
        )


def test_inference_method_wrappers_match_model_methods() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    inference = _PPOInferenceMethods(model, compile_model=False)
    observations = (
        torch.ones(2, 20, 20, dtype=torch.uint8),
        torch.zeros(2, 20, 20, dtype=torch.uint8),
        torch.zeros(2, 8, 20, 20, dtype=torch.uint8),
        torch.zeros(2, ACTION_COUNT, dtype=torch.uint8),
    )
    sources = torch.tensor([0, 1])
    with torch.inference_mode():
        context = inference.actor_context(*observations)
        assert torch.equal(context[0], model.source_logits(*observations))
        wrapped_policy = inference.policy_logits_from_context(observations[0], sources, context)
        original_policy = model.policy_logits(*observations, sources)
        for wrapped, original in zip(wrapped_policy, original_policy, strict=True):
            assert torch.equal(wrapped, original)
        assert torch.equal(
            inference.value_predictions(*observations), model.value_predictions(*observations)
        )


def test_ppo_modula_config_enables_wandb_and_modula() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_modula.toml"])
    assert args.optimizer == "modula"
    assert args.wandb_enabled
    assert isinstance(args.artifact_dir, Path)


def test_separate_history_allocation_requires_modula_and_history() -> None:
    options = [
        "--model-architecture",
        GRID_TOWER_ATTENTION_ARCHITECTURE,
        "--model-history-length",
        "8",
        "--modula-history-separate-allocation",
    ]
    assert parse_args(options).modula_history_separate_allocation
    for invalid in (
        [*options, "--model-history-length", "0"],
        [*options, "--optimizer", "adamw"],
    ):
        try:
            parse_args(invalid)
        except ValueError as error:
            assert "separate history allocation" in str(error)
        else:
            raise AssertionError("invalid separate history allocation was accepted")


def test_tower_attention_ppo_config_requires_eager_mode() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_transformer.toml"])
    assert args.model_architecture == TOWER_ATTENTION_ARCHITECTURE
    assert args.optimizer == "modula"
    assert not args.compile
    model = create_model(args, torch.device("cpu"))
    assert model.architecture == TOWER_ATTENTION_ARCHITECTURE
    try:
        parse_args(["--model-architecture", TOWER_ATTENTION_ARCHITECTURE])
    except ValueError as error:
        assert "compile=false" in str(error)
    else:
        raise AssertionError("compiled tower attention was accepted")

    grid_args = parse_args(
        [
            "--model-architecture",
            GRID_TOWER_ATTENTION_ARCHITECTURE,
            "--model-channels",
            "8",
            "--model-attention-heads",
            "2",
        ]
    )
    assert grid_args.compile
    grid_model = create_model(grid_args, torch.device("cpu"))
    assert grid_model.architecture == GRID_TOWER_ATTENTION_ARCHITECTURE


def test_update_transfers_action_masks_by_minibatch(monkeypatch) -> None:
    class SmallModel(PPOModel):
        def __init__(self) -> None:
            nn.Module.__init__(self)
            self.weight = nn.Parameter(torch.tensor(0.0))

        def forward(self, floor, nests, stacks, mask, source_ids):
            batch_size = floor.shape[0]
            assert batch_size <= 2
            return (
                torch.zeros(batch_size, 400) + self.weight,
                torch.zeros(batch_size, ACTION_COUNT // 400) + self.weight,
            ), self.weight.expand(batch_size)

    model = SmallModel()
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_smoke.toml"])
    args.minibatch_size = 2
    masks = torch.zeros(1, 5, ACTION_COUNT, dtype=torch.bool)
    masks[..., 0] = True
    rollout = {
        "obs_floor": torch.zeros(1, 5, 20, 20, dtype=torch.uint8),
        "obs_nests": torch.zeros(1, 5, 20, 20, dtype=torch.uint8),
        "obs_stacks": torch.zeros(1, 5, 8, 20, 20, dtype=torch.uint8),
        "actions": torch.zeros(1, 5, dtype=torch.int64),
        "logprobs": torch.zeros(1, 5),
        "source_logprobs": torch.zeros(1, 5),
        "advantages": torch.arange(5, dtype=torch.float32).reshape(1, 5),
        "returns": torch.ones(1, 5),
        "masks": masks,
    }
    mask_transfer_sizes = []
    original_to = torch.Tensor.to

    def track_mask_transfers(tensor, *to_args, **to_kwargs):
        if tensor.dtype == torch.bool and tensor.ndim == 2 and tensor.shape[-1] == ACTION_COUNT:
            mask_transfer_sizes.append(tensor.shape[0])
        return original_to(tensor, *to_args, **to_kwargs)

    monkeypatch.setattr(torch.Tensor, "to", track_mask_transfers)
    stats = update_model(
        model,
        model,
        torch.optim.SGD(model.parameters(), lr=0.01),
        rollout,
        args,
        torch.device("cpu"),
    )

    assert stats["minibatch_count"] == 3
    assert sorted(mask_transfer_sizes) == [1, 1, 2, 2, 2, 2]


def test_action_history_keeps_newest_first_and_clears_done_slots() -> None:
    history = torch.full((2, 3), -1, dtype=torch.int32)
    _advance_action_history(history, torch.tensor([10, 20]), torch.tensor([False, True]))
    assert history.tolist() == [[10, -1, -1], [-1, -1, -1]]
    _advance_action_history(history, torch.tensor([11, 21]), torch.tensor([False, False]))
    assert history.tolist() == [[11, 10, -1], [21, -1, -1]]


def test_action_history_survives_rollout_and_resets_on_done() -> None:
    class SimplePolicy(nn.Module):
        def actor_context(self, floor, nests, stacks, mask, history):
            assert history.shape == (2, 3)
            return (torch.zeros(2, 400),)

        def policy_logits_from_context(self, floor, source, context):
            return context[0], torch.zeros(2, ACTIONS_PER_SOURCE)

        def value_predictions(self, floor, nests, stacks, mask):
            return torch.zeros(floor.shape[0])

    class SimpleEnv(RustVecEnv):
        def __init__(self) -> None:
            self.steps = 0
            self.obs = {
                "floor": np.ones((2, 20, 20), dtype=np.uint8),
                "nests": np.zeros((2, 20, 20), dtype=np.uint8),
                "stacks": np.zeros((2, 8, 20, 20), dtype=np.uint8),
                "action_mask": np.zeros((2, ACTION_COUNT), dtype=np.uint8),
            }
            self.obs["action_mask"][:, 0] = 1

        def step(self, actions):
            assert actions.tolist() == [0, 0]
            self.steps += 1
            return SimpleNamespace(
                obs=self.obs,
                reward=np.zeros(2, dtype=np.float32),
                done=np.array([self.steps == 1, False]),
                score=np.zeros(2, dtype=np.int64),
            )

        def reset_done(self, done, seed_start, seed_stride):
            return self.obs

    args = parse_args(["--model-architecture", GRID_TOWER_ATTENTION_ARCHITECTURE])
    args.num_envs = 2
    args.rollout_steps = 2
    args.model_history_length = 3
    history = torch.full((2, 3), -1, dtype=torch.int32)
    env = SimpleEnv()
    rollout, _, _ = collect_rollout(
        SimplePolicy(),
        env,
        env.obs,
        args,
        torch.device("cpu"),
        None,
        seed_cursor=TrainingSeedCursor(0, 1),
        history_state=history,
    )
    assert rollout["history"].tolist() == [
        [[-1, -1, -1], [-1, -1, -1]],
        [[-1, -1, -1], [0, -1, -1]],
    ]
    assert history.tolist() == [[0, -1, -1], [0, 0, -1]]


def test_initial_checkpoint_only_allows_new_history_parameters(tmp_path: Path) -> None:
    class Extended(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = nn.Linear(2, 2)
            self.history = nn.Linear(2, 2)

    model = Extended()
    path = tmp_path / "initial.pt"
    torch.save(
        {
            "format_version": 1,
            "model": {"base.weight": torch.ones(2, 2), "base.bias": torch.zeros(2)},
            "optimizer": {},
            "config": {},
            "progress": {"global_step": 1, "update": 1},
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state()},
            "extras": {},
        },
        path,
    )
    load_initial_model(
        path,
        model=model,
        device=torch.device("cpu"),
        new_parameter_prefixes=("history.",),
    )
    torch.testing.assert_close(model.base.weight, torch.ones(2, 2))
    try:
        load_initial_model(
            path,
            model=model,
            device=torch.device("cpu"),
            new_parameter_prefixes=("unrelated.",),
        )
    except ValueError as error:
        assert "checkpoint model keys" in str(error)
    else:
        raise AssertionError("unrelated missing parameters were accepted")


@pytest.mark.parametrize("inference_wrapper", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_evaluation_passes_previous_actions_to_policy(
    monkeypatch, inference_wrapper: bool, temperature: float
) -> None:
    class SimplePolicy(PPOModel):
        def __init__(self) -> None:
            super().__init__(channels=8, spatial_blocks=1)
            self.seen: list[torch.Tensor] = []

        def actor_context(self, floor, nests, stacks, action_mask, history=None):
            assert history is not None
            self.seen.append(history.clone())
            return (torch.zeros(2, 400),)

        def policy_logits_from_context(self, floor, source_ids, context):
            return context[0], torch.zeros(2, ACTIONS_PER_SOURCE)

    model = SimplePolicy()
    obs = {
        "floor": np.ones((2, 20, 20), dtype=np.uint8),
        "nests": np.zeros((2, 20, 20), dtype=np.uint8),
        "stacks": np.zeros((2, 8, 20, 20), dtype=np.uint8),
        "action_mask": np.zeros((2, ACTION_COUNT), dtype=np.uint8),
    }
    obs["action_mask"][:, 0] = 1

    def fake_evaluation(**kwargs):
        selector = kwargs["action_selector"]
        seeds = np.array([100, 101], dtype=np.uint64)
        assert selector(obs, np.array([True, True]), seeds).tolist() == [0, 0]
        assert selector(obs, np.array([False, True]), seeds).tolist()[1] == 0
        return FixedSeedEvaluation(((100, 0), (101, 0)), 0.0, ((100, "", ""), (101, "", "")))

    monkeypatch.setattr(train_ppo, "evaluate_fixed_seeds", fake_evaluation)
    args = parse_args(["--model-architecture", GRID_TOWER_ATTENTION_ARCHITECTURE])
    args.model_history_length = 3
    args.eval_temperature = temperature
    evaluation_model = (
        _PPOInferenceMethods(model, compile_model=False) if inference_wrapper else model
    )
    train_ppo.evaluate_policy(evaluation_model, args, torch.device("cpu"))
    assert model.seen[0].tolist() == [[-1, -1, -1], [-1, -1, -1]]
    assert model.seen[1].tolist() == [[0, -1, -1], [0, -1, -1]]


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_source_distribution_accepts_byte_and_boolean_masks(dtype: torch.dtype) -> None:
    mask = torch.zeros(2, ACTION_COUNT, dtype=dtype)
    mask[0, 3 * ACTIONS_PER_SOURCE + 2] = 1
    mask[1, 100 * ACTIONS_PER_SOURCE + 18] = 1
    logits = torch.zeros(2, 400)
    logits[:, 0] = 100.0
    distribution = train_ppo._source_distribution(logits, mask)
    expected = torch.zeros_like(logits)
    expected[0, 3] = 1.0
    expected[1, 100] = 1.0
    torch.testing.assert_close(distribution.probs, expected, atol=0, rtol=0)


def test_resume_forks_without_changing_source_and_restores_training_state(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    args = parse_args(
        ["--config", "contests/ahc-072/configs/ppo_smoke.toml", "--optimizer", "adamw"]
    )
    args.artifact_dir = tmp_path / "branches"
    args.max_operations = args.eval_max_operations = 512
    args.gamma = 0.99
    config = train_ppo.config_for_save(vars(args), runtime_keys=train_ppo.RUNTIME_KEYS)
    train_ppo.write_config(source, config)
    train_ppo.update_run_state(source, global_step=128, update=1, wandb_run_id="source-wandb")
    model = create_model(args, torch.device("cpu"))
    master = train_ppo.FP32MasterWeights(model)
    optimizer = train_ppo.build_optimizer(model=model, master_weights=master, config=config)
    for parameter in master.parameters:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    master.copy_master_to_model()
    proximal = train_ppo.ProximalPolicyEWMA(model, master.parameters, args.proximal_ewma_com)
    proximal.update(master.parameters)
    scaler = train_ppo.RunningRewardScaler()
    scaler.scale(torch.tensor([1.0, 3.0]))
    train_ppo.save_training_checkpoint(
        source,
        model=model,
        optimizer=optimizer,
        config=config,
        progress=train_ppo.TrainingProgress(global_step=128, update=1),
        extras={
            "master_weights": master.state_dict(),
            "proximal_policy_ewma": proximal.state_dict(),
            "reward_scaler": scaler.state_dict(),
            "seed_cursor": TrainingSeedCursor(0, next_seed_start=2048).state_dict(),
        },
    )
    original_files = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    resumed_args = parse_args(
        [
            "--resume-dir",
            str(source),
            "--max-operations",
            "1024",
            "--eval-max-operations",
            "1024",
            "--gamma",
            "0.999",
            "--total-steps",
            "4096",
        ]
    )
    assert resumed_args.rollout_steps == args.rollout_steps
    captured = {}

    def capture_factory(name, factory):
        def create(*args, **kwargs):
            result = factory(*args, **kwargs)
            captured[name] = result
            return result

        return create

    for name in ["create_model", "build_optimizer", "ProximalPolicyEWMA", "RunningRewardScaler"]:
        monkeypatch.setattr(train_ppo, name, capture_factory(name, getattr(train_ppo, name)))
    monkeypatch.setattr(train_ppo, "parse_args", lambda: resumed_args)

    class StopBeforeRollout(Exception):
        pass

    def inspect_env(command, num_envs, *, config, seed_start, **kwargs):
        assert config["max_operations"] == 1024
        assert seed_start == 2048
        raise StopBeforeRollout

    monkeypatch.setattr(train_ppo, "RustVecEnv", inspect_env)
    with pytest.raises(StopBeforeRollout):
        train_ppo.main()

    restored_model = captured["create_model"]
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored_model.state_dict()[key], value, rtol=0, atol=0)
    assert captured["RunningRewardScaler"].state_dict() == scaler.state_dict()
    restored_optimizer = captured["build_optimizer"].state_dict()
    for key, state in optimizer.state_dict()["state"].items():
        for name, value in state.items():
            torch.testing.assert_close(
                restored_optimizer["state"][key][name], value, rtol=0, atol=0
            )
    restored_proximal = captured["ProximalPolicyEWMA"].state_dict()
    assert restored_proximal["total_weight"] == proximal.total_weight
    assert restored_proximal["weighted_age"] == proximal.weighted_age
    for actual, expected in zip(
        restored_proximal["master_parameters"], proximal.master_parameters, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert {p: p.read_bytes() for p in source.rglob("*") if p.is_file()} == original_files
    branch = resumed_args.run_dir
    assert branch != source and train_ppo.get_wandb_run_id(branch) is None
    lineage = json.loads((branch / "resume.json").read_text())
    assert lineage["source_checkpoint"] == str(source / "checkpoint_latest.pt")
    assert lineage["global_step"] == 128 and lineage["update"] == 1
    assert lineage["overrides"]["max_operations"] == {"before": 512, "after": 1024}
    assert lineage["overrides"]["gamma"] == {"before": 0.99, "after": 0.999}
    assert lineage["overrides"]["eval_max_operations"] == {"before": 512, "after": 1024}


def test_1024_training_configs_keep_rollout_length_and_discount() -> None:
    args = parse_args(["--config", "contests/ahc-072/configs/ppo_grid_attention_history_1024.toml"])
    assert args.max_operations == args.eval_max_operations == 1024
    assert args.rollout_steps == 512
    assert args.gamma == 0.99 and args.gae_lambda == 0.95
    assert args.model_history_length == 8 and args.modula_history_separate_allocation


@pytest.mark.parametrize("gamma", [0.0, -0.1, 1.1, float("nan"), float("inf")])
def test_invalid_discount_is_rejected(gamma) -> None:
    with pytest.raises(ValueError, match="gamma"):
        parse_args(["--gamma", str(gamma)])


def test_resume_still_rejects_model_changes(tmp_path: Path) -> None:
    args = parse_args([])
    train_ppo.write_config(
        tmp_path, train_ppo.config_for_save(vars(args), runtime_keys=train_ppo.RUNTIME_KEYS)
    )
    with pytest.raises(ValueError, match="model_history_length"):
        parse_args(["--resume-dir", str(tmp_path), "--model-history-length", "8"])
