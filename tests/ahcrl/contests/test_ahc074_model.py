from __future__ import annotations

import pytest
import torch

from ahcrl.contests.ahc074.encoder import K, move_displays
from ahcrl.contests.ahc074.evaluate import Observation
from ahcrl.contests.ahc074.model import PPOModel
from ahcrl.contests.ahc074.train_ppo import DEFAULT_CONFIG
from ahcrl.training import FP32MasterWeights, HybridModularOptimizer, build_optimizer


@pytest.fixture
def observation() -> Observation:
    torch.manual_seed(9)
    torch.set_num_threads(1)
    plates = torch.randint(0, 3, (2, K, 64), dtype=torch.uint8)
    # Include background-only windows to test default-white display.
    plates[:, :, 0] = 0
    positions = torch.stack([torch.randperm(K), torch.randperm(K)])
    target = torch.randint(0, 2, (2, 64), dtype=torch.uint8)
    return plates, positions, target, torch.zeros(2, 4)


def test_exact_candidate_displays(observation: Observation) -> None:
    plates, positions, _, _ = observation
    selected = torch.tensor([positions[0].argmin(), positions[1].argsort()[57]])
    displays, exposed, _ = move_displays(plates, positions, selected)
    for batch in range(2):
        original = positions[batch].argsort().tolist()
        for depth in range(K):
            order = original.copy()
            paper = int(selected[batch])
            order.remove(paper)
            order.insert(depth, paper)
            covered = torch.zeros(64, dtype=torch.bool)
            black = covered.clone()
            selected_exposure = covered.clone()
            for k in order:
                visible = (plates[batch, k] != 0) & ~covered
                black |= visible & (plates[batch, k] == 2)
                if k == paper:
                    selected_exposure = visible
                covered |= plates[batch, k] != 0
            assert torch.equal(displays[batch, depth], black)
            assert torch.equal(exposed[batch, depth], selected_exposure)


def test_sampling_logprob_and_parameter_separation(observation: Observation) -> None:
    model = PPOModel()
    assert not (
        {id(p) for p in model.policy.parameters()} & {id(p) for p in model.critic.parameters()}
    )
    with torch.no_grad():
        actions, sampled = model.policy.sample(*observation)
    computed, entropy = model.policy.evaluate_actions(*observation, actions)
    torch.testing.assert_close(sampled, computed)
    assert torch.isfinite(entropy).all()
    computed.sum().backward()
    assert all(p.grad is None for p in model.critic.parameters())
    model.zero_grad(set_to_none=True)
    model.critic(*observation).sum().backward()
    assert all(p.grad is None for p in model.policy.parameters())
    # Greedy evaluation must not invoke the critic.
    model.critic.register_forward_pre_hook(lambda *_: pytest.fail("critic invoked"))
    model.policy.sample(*observation, temperature=0.0)


def test_finish_and_hidden_papers(observation: Observation) -> None:
    model = PPOModel()
    plates, positions, target, global_features = observation
    plates[:, :, :] = 1  # Only the front paper is exposed.
    logits, _, _ = model.policy.context(plates, positions, target, global_features)
    assert torch.equal(torch.isfinite(logits[:, :K]), positions == 0)
    logprob, entropy = model.policy.evaluate_actions(*observation, torch.full((2,), K * K))
    torch.testing.assert_close(logprob, torch.log_softmax(logits, -1)[:, K])
    assert torch.isfinite(entropy).all()


def test_modula_and_compiled_backward(observation: Observation) -> None:
    model = PPOModel()
    masters = FP32MasterWeights(model)
    optimizer = build_optimizer(model=model, master_weights=masters, config=DEFAULT_CONFIG)
    assert isinstance(optimizer, HybridModularOptimizer)
    optimizer.initialize_modular_parameters()
    masters.copy_master_to_model()
    actions = model.policy.sample(*observation)[0]
    # Actual Inductor backward, including critic FP32 max pooling.
    actor = torch.compile(model.policy.evaluate_actions)
    critic = torch.compile(model.critic)
    logprob, entropy = actor(*observation, actions)
    values = critic(*observation)
    loss = -logprob.mean() - 0.001 * entropy.mean() + values.square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    masters.copy_gradients_from_model()
    assert masters.first_nonfinite_gradient() is None
    optimizer.step()
    masters.copy_master_to_model()
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert optimizer.lr == 0.0005
    assert optimizer.weight_decay == 0.0
