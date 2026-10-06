import copy
import json
from pathlib import Path

import pytest
import torch

from ahcrl.contests.ahc072 import train_ppo
from ahcrl.contests.ahc072.encoder import ACTION_COUNT
from ahcrl.contests.ahc072.evaluation_metrics import completion_metrics
from ahcrl.contests.ahc072.train_supervised import PolicyNetwork, save_policy_checkpoint
from ahcrl.training import (
    FixedSeedEvaluation,
    FP32MasterWeights,
    HybridModularOptimizer,
    build_optimizer,
)
from ahcrl.training.checkpoint import (
    LoadedTrainingCheckpoint,
    TrainingProgress,
    load_training_checkpoint,
    save_training_checkpoint,
)


def _args(tmp_path: Path, optimizer: str = "modula"):
    args = train_ppo.parse_args(
        [
            "--model-history-length",
            "0",
            "--model-channels",
            "8",
            "--model-blocks",
            "1",
            "--optimizer",
            optimizer,
            "--lr",
            "0.001",
            "--weight-decay",
            "0.1",
            "--epochs",
            "1",
            "--minibatch-size",
            "1",
            "--no-compile",
            "--device",
            "cpu",
            "--no-wandb",
        ]
    )
    args.init_checkpoint = tmp_path / "arbitrary_name.pt"
    args.critic_warmup_updates = 2
    return args


def _save_bc(path: Path, args) -> PolicyNetwork:
    teacher = PolicyNetwork(8, 1)
    save_policy_checkpoint(
        path,
        teacher,
        args,
        epoch=1,
        step=3,
        split_id="test-split",
        selection_metric="eval/score_mean",
        selection_value=10.0,
    )
    return teacher


def _rollout(model, device: torch.device):
    floor = torch.ones(2, 20, 20, dtype=torch.uint8, device=device)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8, device=device)
    stacks[:, 0, 0, 0] = 1
    mask = torch.zeros(2, ACTION_COUNT, dtype=torch.uint8, device=device)
    mask[:, 1] = mask[:, 3] = 1
    actions = torch.tensor([1, 3], device=device)
    with torch.no_grad():
        logits = model.policy_logits(floor, nests, stacks, mask, torch.zeros_like(actions))
        distributions = train_ppo._policy_distributions(
            logits, mask.bool(), torch.zeros_like(actions)
        )
        logprobs = train_ppo._action_logprob(distributions, actions)
    return {
        "obs_floor": floor.cpu()[None],
        "obs_nests": nests.cpu()[None],
        "obs_stacks": stacks.cpu()[None],
        "masks": mask.cpu()[None],
        "actions": actions.cpu()[None],
        "logprobs": logprobs.cpu()[None],
        "source_logprobs": torch.zeros(1, 2),
        "advantages": torch.tensor([[0.4, -0.4]]),
        "returns": torch.tensor([[1.0, 2.0]]),
    }


@pytest.mark.parametrize("optimizer_name", ["modula", "adamw"])
@pytest.mark.parametrize(
    "device_name",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_warmup_preserves_actor_and_transitions_to_ppo(tmp_path, optimizer_name, device_name):
    args = _args(tmp_path, optimizer_name)
    _save_bc(args.init_checkpoint, args)
    device = torch.device(device_name)
    args.device = device_name
    model = train_ppo.create_model(args, device)
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=vars(args))
    train_ppo.initialize_parameters(args, model, master, optimizer, device)
    actor = {name: p.detach().clone() for name, p in model.policy.named_parameters()}
    actor_master = {
        name: p.detach().clone()
        for name, p in master.named_parameters()
        if name.startswith("policy.")
    }
    critic = [p.detach().clone() for p in model.value.parameters()]
    for _ in range(2):
        stats = train_ppo.update_model(
            model, model, optimizer, _rollout(model, device), args, device, master, critic_only=True
        )
        assert stats["minibatch_count"] == 2 and stats["policy_loss"] == 0
        assert stats["value_loss"] >= 0
    for name, parameter in model.policy.named_parameters():
        assert torch.equal(parameter, actor[name]) and parameter.grad is None
    for name, parameter in master.named_parameters():
        if name.startswith("policy."):
            assert torch.equal(parameter, actor_master[name]) and parameter.grad is None
    assert any(
        not torch.equal(p, old) for p, old in zip(model.value.parameters(), critic, strict=True)
    )
    if isinstance(optimizer, HybridModularOptimizer):
        state = optimizer.state_dict()
        for key in ("momentum_buffers", "bounded_first_moments", "bounded_steps"):
            assert all(name.startswith("value.") for name in state[key])
        if device_name == "cuda":
            optimizer.enable_cuda_graph()
    else:
        assert all(
            p not in optimizer.state
            for name, p in master.named_parameters()
            if name.startswith("policy.")
        )
    train_ppo.update_model(model, model, optimizer, _rollout(model, device), args, device, master)
    assert any(not torch.equal(p, actor[name]) for name, p in model.policy.named_parameters())
    if isinstance(optimizer, HybridModularOptimizer) and device_name == "cuda":
        assert optimizer._modular_cuda_graph is not None


@pytest.mark.parametrize("optimizer_name", ["modula", "adamw"])
def test_bc_load_preserves_actor_and_initializes_critic(tmp_path, optimizer_name):
    args = _args(tmp_path, optimizer_name)
    teacher = _save_bc(args.init_checkpoint, args)
    model = train_ppo.create_model(args, torch.device("cpu"))
    original_critic = copy.deepcopy(model.value.state_dict())
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=vars(args))
    train_ppo.initialize_parameters(args, model, master, optimizer, torch.device("cpu"))
    for key, value in model.policy.state_dict().items():
        assert torch.equal(value, teacher.policy.state_dict()[key])
    assert any(
        not torch.equal(value, original_critic[key])
        for key, value in model.value.state_dict().items()
    ) == (optimizer_name == "modula")
    for actual, expected in zip(master.parameters, model.parameters(), strict=True):
        torch.testing.assert_close(actual, expected.float(), rtol=0, atol=0)


def test_warmup_checkpoint_restores_progress_and_optimizer(tmp_path):
    args = _args(tmp_path)
    _save_bc(args.init_checkpoint, args)
    device = torch.device("cpu")
    model = train_ppo.create_model(args, device)
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=vars(args))
    train_ppo.initialize_parameters(args, model, master, optimizer, device)
    train_ppo.update_model(
        model, model, optimizer, _rollout(model, device), args, device, master, critic_only=True
    )
    run = tmp_path / "run"
    run.mkdir()
    path = save_training_checkpoint(
        run,
        model=model,
        optimizer=optimizer,
        config=vars(args),
        progress=TrainingProgress(global_step=2, update=1),
        extras={"critic_warmup_completed_updates": 1, "master_weights": master.state_dict()},
    )
    resumed = train_ppo.create_model(args, device)
    resumed_master = FP32MasterWeights(resumed)
    resumed_optimizer = build_optimizer(
        model=resumed, master_weights=resumed_master, config=vars(args)
    )
    checkpoint = load_training_checkpoint(
        path, model=resumed, optimizer=resumed_optimizer, device=device
    )
    resumed_master.load_state_dict(checkpoint.extras["master_weights"])
    assert train_ppo.restored_warmup_updates(args, checkpoint) == 1
    assert checkpoint.progress.global_step == 2
    assert resumed_optimizer.state_dict()["step_count"] == optimizer.state_dict()["step_count"]
    train_ppo.update_model(
        resumed,
        resumed,
        resumed_optimizer,
        _rollout(resumed, device),
        args,
        device,
        resumed_master,
        critic_only=True,
    )
    for key, value in model.policy.state_dict().items():
        assert torch.equal(value, resumed.policy.state_dict()[key])
    args.resume_dir = run
    before = copy.deepcopy(resumed.state_dict())
    train_ppo.initialize_parameters(args, resumed, resumed_master, resumed_optimizer, device)
    for key, value in before.items():
        assert torch.equal(value, resumed.state_dict()[key])


@pytest.mark.parametrize("completed", [-1, 3, True, "1", None])
def test_invalid_warmup_progress_is_rejected(tmp_path, completed):
    args = _args(tmp_path)
    checkpoint = LoadedTrainingCheckpoint(
        progress=TrainingProgress(global_step=2, update=1),
        config={},
        extras={} if completed is None else {"critic_warmup_completed_updates": completed},
    )
    with pytest.raises(ValueError, match="warmup progress"):
        train_ppo.restored_warmup_updates(args, checkpoint)


def test_warmup_requires_bc_and_legacy_resume_defaults_to_zero(tmp_path):
    with pytest.raises(ValueError, match="requires a BC"):
        train_ppo.parse_args(["--critic-warmup-updates", "8"])
    for value in ("-1",):
        with pytest.raises(ValueError, match="nonnegative"):
            train_ppo.parse_args(["--critic-warmup-updates", value])
    args = _args(tmp_path)
    torch.save({"format_version": 1}, args.init_checkpoint)
    model = train_ppo.create_model(args, torch.device("cpu"))
    master = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=master, config=vars(args))
    with pytest.raises(ValueError, match="supervised policy"):
        train_ppo.initialize_parameters(args, model, master, optimizer, torch.device("cpu"))
    args.critic_warmup_updates = 0
    checkpoint = LoadedTrainingCheckpoint(TrainingProgress(0, 0), {}, {})
    assert train_ppo.restored_warmup_updates(args, checkpoint) == 0


@pytest.mark.parametrize("counts", [(0, 0), (1, 2), (0, 2)])
def test_completion_metrics(counts):
    result = FixedSeedEvaluation(
        tuple((seed, 3 + 100_000 * count) for seed, count in enumerate(counts)),
        0.0,
        tuple((seed, "", "0 0 0 D 1\n" * 3) for seed in range(2)),
    )
    metrics = completion_metrics(result)
    assert metrics["eval/unfinished_count"] == sum(c > 0 for c in counts)
    assert metrics["eval/remaining_mean"] == sum(counts) / 2
    assert metrics["eval/completion_rate"] == sum(c == 0 for c in counts) / 2
    assert ("eval/completed_operations_mean" in metrics) == (0 in counts)


def test_completion_metrics_handles_official_operation_limit():
    result = FixedSeedEvaluation(((0, 200_000),), 0.0, ((0, "", "0 0 0 D 1\n" * 100_000),))
    assert completion_metrics(result)["eval/remaining_mean"] == 1
    with pytest.raises(ValueError, match="disagree"):
        completion_metrics(FixedSeedEvaluation(((0, 2),), 0.0, ((0, "", ""),)))


def test_training_loop_resumes_warmup_then_enters_ppo(tmp_path, monkeypatch):
    """Exercise checkpoint counters and phase transition without a solution rollout."""
    args = _args(tmp_path, "adamw")
    _save_bc(args.init_checkpoint, args)
    args.artifact_dir = tmp_path / "runs"
    args.num_envs = 2
    args.rollout_steps = 1
    args.total_steps = 2
    args.checkpoint_interval_updates = 20
    args.eval_enabled = False
    args.proximal_ewma = True
    captured = {}
    create_model = train_ppo.create_model
    parse_real = train_ppo.parse_args

    def capture_model(args, device):
        model = create_model(args, device)
        captured["model"] = model
        return model

    class FakeEnv:
        def __init__(self, *env_args, **kwargs):
            rollout = _rollout(captured["model"], torch.device("cpu"))
            self.obs = {
                key: rollout[f"obs_{key}"][0].numpy() for key in ("floor", "nests", "stacks")
            }
            self.obs["action_mask"] = rollout["masks"][0].numpy()

        def close(self):
            pass

    def fake_rollout(inference, env, obs, args, device, scaler, **kwargs):
        data = _rollout(captured["model"], device)
        data.update(
            values=torch.zeros(1, 2),
            rewards=torch.ones(1, 2),
            dones=torch.zeros(1, 2),
            scores=torch.zeros(1, 2, dtype=torch.int64),
        )
        timings = dict.fromkeys(
            (
                "forward_seconds",
                "observation_seconds",
                "rollout_store_seconds",
                "critic_forward_seconds",
                "critic_next_forward_seconds",
                "critic_batch_forward_seconds",
                "env_step_seconds",
                "gae_seconds",
                "rollout_total_seconds",
            ),
            0.0,
        )
        kwargs["seed_cursor"].allocate_block(2)
        return data, obs, timings

    monkeypatch.setattr(train_ppo, "create_model", capture_model)
    monkeypatch.setattr(train_ppo, "RustVecEnv", FakeEnv)
    monkeypatch.setattr(train_ppo, "collect_rollout", fake_rollout)
    monkeypatch.setattr(train_ppo, "parse_args", lambda: args)
    train_ppo.main()
    source = args.run_dir
    checkpoint = torch.load(source / "checkpoint_latest.pt", weights_only=False)
    assert checkpoint["extras"]["critic_warmup_completed_updates"] == 1
    actor = copy.deepcopy(captured["model"].policy.state_dict())
    restored_args = parse_real(["--resume-dir", str(source), "--total-steps", "6"])
    monkeypatch.setattr(train_ppo, "parse_args", lambda: restored_args)
    train_ppo.main()
    records = [
        json.loads(line)
        for line in (restored_args.run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    assert [r["train/critic_warmup_active"] for r in records] == [1, 0]
    assert [r["train/critic_warmup_completed_updates"] for r in records] == [2, 2]
    warmup = torch.load(restored_args.run_dir / "checkpoints/step_4.pt", weights_only=False)
    for key, value in actor.items():
        assert torch.equal(value, warmup["model"][f"policy.{key}"])
    final = torch.load(restored_args.run_dir / "checkpoint_latest.pt", weights_only=False)
    assert final["progress"] == {"global_step": 6, "update": 3}
    assert final["extras"]["critic_warmup_completed_updates"] == 2
    final_ewma = final["extras"]["proximal_policy_ewma"]
    initial_ewma = checkpoint["extras"]["proximal_policy_ewma"]
    assert final_ewma["total_weight"] > initial_ewma["total_weight"]
