from __future__ import annotations

import copy
from typing import cast

import pytest
import torch
import torch.nn.functional as F

from ahcrl.contests.ahc074.encoder import (
    ACTION_COUNT,
    ACTIVE_FEATURES,
    FEATURE_COUNT,
    FINISH_ACTION,
    GROUPS,
    PAPERS,
    VISIBLE_FEATURE_OFFSET,
    encode_observation,
)
from ahcrl.contests.ahc074.evaluate import Observation
from ahcrl.contests.ahc074.inference import NNUEInference
from ahcrl.contests.ahc074.model import PPOModel, validate_checkpoint
from ahcrl.contests.ahc074.train_ppo import DEFAULT_CONFIG
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, build_optimizer


@pytest.fixture
def observation() -> Observation:
    torch.manual_seed(9)
    torch.set_num_threads(1)
    papers = torch.cat(
        (torch.randint(0, 16, (2, GROUPS, 4)), torch.arange(16, 24).expand(2, GROUPS, 8)), -1
    ).byte()
    order = (
        torch.stack([torch.randperm(PAPERS) for _ in range(2 * GROUPS)])
        .reshape(2, GROUPS, PAPERS)
        .byte()
    )
    target = torch.randint(0, 16, (2, GROUPS), dtype=torch.uint8)
    return papers, order, target, torch.zeros(2, 4)


def test_features_visibility_and_local_mask(observation: Observation) -> None:
    papers, order, target, _ = observation
    features, legal = encode_observation(papers, order, target)
    assert features.shape == (2, GROUPS, ACTIVE_FEATURES)
    assert features.min() >= 0 and features.max() < FEATURE_COUNT
    for b in range(2):
        for g in range(GROUPS):
            covered = 0
            expected = torch.zeros(PAPERS, PAPERS, dtype=torch.bool)
            owners = [-1] * 4
            colors = [0] * 4
            for rank, k_ in enumerate(order[b, g]):
                k = int(k_)
                code = int(papers[b, g, k])
                opaque = 15 if code < 16 else 0 if code == 24 else 1 << ((code - 16) // 2)
                black = (
                    code
                    if code < 16
                    else 0
                    if code == 24
                    else ((code - 16) % 2) << ((code - 16) // 2)
                )
                exposed = opaque & ~covered
                if exposed:
                    expected[k] = True
                    expected[k, rank] = False
                for j in range(4):
                    if exposed & (1 << j):
                        owners[j], colors[j] = k, (black >> j) & 1
                covered |= opaque
            torch.testing.assert_close(legal[b, g].reshape(PAPERS, PAPERS), expected)
            for j in range(4):
                wanted = (int(target[b, g]) >> j) & 1
                index = (
                    VISIBLE_FEATURE_OFFSET + ((j * 2 + wanted) * PAPERS + owners[j]) * 2 + colors[j]
                )
                assert features[b, g, 27 + j] == index
    swapped = papers.clone()
    swapped[:, :, :2] = swapped[:, :, [1, 0]]
    other, _ = encode_observation(swapped, order, target)
    assert not torch.equal(features[..., 13:25], other[..., 13:25])


def test_sampling_probabilities_gradients_and_finish(observation: Observation) -> None:
    model = PPOModel(32, 16)
    assert not (
        {id(p) for p in model.policy.parameters()} & {id(p) for p in model.critic.parameters()}
    )
    actions, logprob = model.policy.sample(*observation)
    evaluated, entropy = model.policy.evaluate_actions(*observation, actions)
    torch.testing.assert_close(logprob, evaluated)
    assert torch.isfinite(entropy).all()
    (-evaluated.mean() - entropy.mean() * 0.001).backward()
    assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    model.critic(*observation).sum().backward()
    assert all(p.grad is None for p in model.policy.parameters())
    logits = model.policy(*observation)
    _, legal = encode_observation(*observation[:3])
    torch.testing.assert_close(torch.isfinite(logits[:, :-1]), legal.flatten(1))
    finish_logprob, _ = model.policy.evaluate_actions(*observation, torch.full((2,), FINISH_ACTION))
    torch.testing.assert_close(finish_logprob, logits.log_softmax(-1)[:, -1])
    with torch.no_grad():
        assert model.policy.moves.bias is not None and model.policy.finish.bias is not None
        model.policy.moves.weight.zero_()
        model.policy.moves.bias.fill_(-10)
        model.policy.finish.weight.zero_()
        model.policy.finish.bias.fill_(10)
    assert (model.policy.sample(*observation, temperature=0.0)[0] == FINISH_ACTION).all()
    with pytest.raises(ValueError, match="old MLP"):
        validate_checkpoint({"config": {"model_width": 32}})


def test_incremental_cache_changes_resets_and_weight_invalidation(observation: Observation) -> None:
    model = PPOModel(32, 16).eval()
    runtime = NNUEInference(model.policy, model.critic)
    updates = []
    hook = model.policy.tower.projection.register_forward_pre_hook(
        lambda _, x: updates.append(x[0].shape[0])
    )
    with torch.no_grad():
        logits, value = runtime.forward(*observation)
        assert updates == [2 * GROUPS]
        runtime.forward(*observation)
        assert updates == [2 * GROUPS]
        moved = tuple(t.clone() for t in observation)
        moved[1][0, 3] = moved[1][0, 3].roll(3)
        moved[3][:, 1] += 0.1
        runtime.forward(*moved)
        assert updates[-1] == 1
        for step in range(60):
            moved[1][step % 2, step % GROUPS] = moved[1][step % 2, step % GROUPS].roll(1)
            if step % 7 == 0:
                moved[2][step % 2, step % GROUPS] ^= 3
            cached, values = runtime.forward(*moved)
            torch.testing.assert_close(cached, model.policy(*moved), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(values, model.critic(*moved), atol=2e-5, rtol=2e-5)
        model.policy.tower.embedding.weight.add_(0.01)
        cached, _ = runtime.forward(*moved)
        torch.testing.assert_close(cached, model.policy(*moved), atol=2e-5, rtol=2e-5)
        resized = tuple(t[:1] for t in moved)
        cached, _ = runtime.forward(*resized)
        torch.testing.assert_close(cached, model.policy(*resized), atol=2e-5, rtol=2e-5)
    hook.remove()
    assert logits.shape == (2, ACTION_COUNT) and value is not None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_modula_and_compiled_backward(observation: Observation, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    obs = cast(Observation, tuple(t.to(device) for t in observation))
    model = PPOModel(32, 16).to(device)
    masters = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=masters, config=DEFAULT_CONFIG)
    assert isinstance(optimizer, HybridModularOptimizer)
    optimizer.initialize_modular_parameters()
    masters.copy_master_to_model()
    reference = copy.deepcopy(model)
    actions = model.policy.sample(*obs)[0]
    actor = torch.compile(model.policy.evaluate_actions)
    critic = torch.compile(model.critic)
    logprob, entropy = actor(*obs, actions)
    values = critic(*obs)
    loss = -logprob.mean() - 0.001 * entropy.mean() + values.square().mean()
    loss.backward()

    # A reference full gather also checks the custom sparse CUDA backward.
    def tower_hidden(tower):
        ids, _ = encode_observation(*obs[:3])
        raw = F.embedding(ids, tower.embedding.weight).sum(-2)
        return tower.hidden(raw)

    actor_hidden = tower_hidden(reference.policy.tower)
    _, mask = encode_observation(*obs[:3])
    logits = reference.policy.logits_from_cache(
        actor_hidden, reference.policy.moves(actor_hidden), mask, obs[3]
    )
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    ref_value = reference.critic.value_from_cache(tower_hidden(reference.critic.tower), obs[3])
    (
        -distribution.log_prob(actions).mean()
        - 0.001 * distribution.entropy().mean()
        + ref_value.square().mean()
    ).backward()
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-3, atol=2e-5)
    masters.copy_gradients_from_model()
    assert masters.first_nonfinite_gradient() is None
    optimizer.step()
    masters.copy_master_to_model()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    runtime = NNUEInference(model.policy, model.critic)
    with torch.no_grad():
        for step in range(20):
            obs[1][:, step % GROUPS] = obs[1][:, step % GROUPS].roll(1, -1)
            cached, values = runtime.forward(*obs)
            torch.testing.assert_close(cached, model.policy(*obs), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(values, model.critic(*obs), rtol=2e-5, atol=2e-5)
