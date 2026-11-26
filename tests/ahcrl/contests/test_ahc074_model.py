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
    VISIBLE_FEATURE_INDEX,
    VISIBLE_FEATURE_OFFSET,
    encode_active_observation,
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
    order = (
        torch.stack([torch.randperm(PAPERS) for _ in range(2 * GROUPS)])
        .reshape(2, GROUPS, PAPERS)
        .byte()
    )
    target = torch.randint(0, 256, (2, GROUPS), dtype=torch.uint8)
    return order, target, torch.zeros(2, 4), torch.tensor([[3], [5]], dtype=torch.uint8)


def test_features_visibility_and_local_mask(observation: Observation) -> None:
    order, target, *_ = observation
    features, legal = encode_observation(order, target)
    assert features.shape == (2, GROUPS, ACTIVE_FEATURES)
    assert features.min() >= 0 and features.max() < FEATURE_COUNT
    for b in range(2):
        for g in range(GROUPS):
            covered = 0
            expected = torch.zeros(PAPERS, PAPERS, dtype=torch.bool)
            owners = [-1] * 8
            colors = [0] * 8
            for rank, k_ in enumerate(order[b, g]):
                k = int(k_)
                opaque = min(255, (1 << (k + 1)) - 1)
                black = (1 << k) - 1
                exposed = opaque & ~covered
                if exposed:
                    expected[k] = True
                    expected[k, rank] = False
                for j in range(8):
                    if exposed & (1 << j):
                        owners[j], colors[j] = k, (black >> j) & 1
                covered |= opaque
            torch.testing.assert_close(legal[b, g].reshape(PAPERS, PAPERS), expected)
            for j in range(8):
                wanted = (int(target[b, g]) >> j) & 1
                index = (
                    VISIBLE_FEATURE_OFFSET + ((j * 2 + wanted) * PAPERS + owners[j]) * 2 + colors[j]
                )
                assert features[b, g, VISIBLE_FEATURE_INDEX + j] == index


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
    _, legal = encode_active_observation(*observation[:2], observation[3])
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
    with pytest.raises(ValueError, match="staircase_local_nnue_v1"):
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
        assert updates == [2]
        runtime.forward(*observation)
        assert updates == [2]
        moved = tuple(t.clone() for t in observation)
        moved[0][0, 3] = moved[0][0, 3].roll(3)
        moved[2][:, 1] += 0.1
        runtime.forward(*moved)
        assert updates[-1] == 1
        for step in range(60):
            moved[0][step % 2, int(moved[3][step % 2, 0])] = moved[0][
                step % 2, int(moved[3][step % 2, 0])
            ].roll(1)
            if step % 7 == 0:
                moved[1][step % 2, int(moved[3][step % 2, 0])] ^= 3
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
        ids, _ = (
            encode_active_observation(*obs[:2], obs[3])
            if tower is reference.policy.tower
            else encode_observation(*obs[:2])
        )
        raw = F.embedding(ids, tower.embedding.weight).sum(-2)
        return tower.hidden(raw)

    actor_hidden = tower_hidden(reference.policy.tower)
    _, mask = encode_active_observation(*obs[:2], obs[3])
    logits = reference.policy.logits_from_cache(
        actor_hidden, reference.policy.moves(actor_hidden), mask, obs[2]
    )
    distribution = torch.distributions.Categorical(logits=logits, validate_args=False)
    ref_value = reference.critic.value_from_cache(
        tower_hidden(reference.critic.tower), obs[2], obs[3]
    )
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
            obs[0][:, step % GROUPS] = obs[0][:, step % GROUPS].roll(1, -1)
            cached, values = runtime.forward(*obs)
            torch.testing.assert_close(cached, model.policy(*obs), rtol=2e-5, atol=2e-5)
            torch.testing.assert_close(values, model.critic(*obs), rtol=2e-5, atol=2e-5)


def test_policy_only_scores_the_active_group_and_is_group_permutation_invariant(
    observation: Observation,
) -> None:
    model = PPOModel(16, 8).eval()
    runtime = NNUEInference(model.policy, model.critic)
    with torch.no_grad():
        expected = model.policy(*observation)
        changed = tuple(x.clone() for x in observation)
        changed[0][0, 0] = changed[0][0, 0].roll(1)  # active group is 3
        changed[1][0, 0] ^= 255
        torch.testing.assert_close(model.policy(*changed)[0], expected[0])
        permutation = torch.tensor([7, 6, 5, 4, 3, 2, 1, 0])
        permuted = (
            observation[0][:, permutation],
            observation[1][:, permutation],
            observation[2],
            7 - observation[3],
        )
        torch.testing.assert_close(model.policy(*permuted), expected)
        runtime.forward(*observation)
        for group in range(GROUPS):
            changed[3].fill_(group)
            cached, values = runtime.forward(*changed)
            torch.testing.assert_close(cached, model.policy(*changed), atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(values, model.critic(*changed), atol=2e-5, rtol=2e-5)
