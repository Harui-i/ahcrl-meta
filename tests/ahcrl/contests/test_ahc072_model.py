from typing import Any, cast

import pytest
import torch

from ahcrl.contests.ahc072.encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    MAX_BOARD_SIZE,
    MAX_STACK_HEIGHT,
)
from ahcrl.contests.ahc072.model import (
    ARCHITECTURE,
    PPOModel,
    _Critic,
    _GridCellTokenEmbedding,
)
from ahcrl.contests.ahc072.train_ppo import (
    _action_logprob,
    _policy_distributions,
    _policy_entropy,
    _source_distribution,
)
from ahcrl.nn.modula import build_modula_parameter_specs


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Inductor required")
def test_compiled_bf16_critic_has_finite_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    from jaxtyping import config

    # The test import hook adds Python runtime checks that Dynamo cannot trace.
    monkeypatch.setattr(config, "jaxtyping_disable", True)
    torch.manual_seed(72)
    model = _Critic(channels=64, spatial_blocks=2).to(device="cuda", dtype=torch.bfloat16)
    compiled = torch.compile(model, options={"triton.cudagraphs": False}, fullgraph=True)
    floor = torch.ones(4, 20, 20, dtype=torch.uint8, device="cuda")
    nests = torch.zeros_like(floor)
    nests[:, 5, 6] = 2
    stacks = torch.zeros(4, 8, 20, 20, dtype=torch.uint8, device="cuda")
    stacks[:, :3, 5, 5] = torch.tensor([1, 2, 3], device="cuda", dtype=torch.uint8)
    mask = torch.zeros(4, ACTION_COUNT, dtype=torch.uint8, device="cuda")
    for walls in (False, True):
        if walls:
            floor[:, 12:] = 0
            stacks[1] = 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            expected = model(floor, nests, stacks, mask)
        model.zero_grad(set_to_none=True)
        torch.compiler.cudagraph_mark_step_begin()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = compiled(floor, nests, stacks, mask)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.05)
        actual.float().square().mean().backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_ahc072_model_outputs_policy_and_value() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    floor = torch.zeros(1, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    floor[:, :12, :12] = 1
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(1, MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    stacks[0, 0, 5, 5] = 1  # color 0 is encoded as one; zero denotes an empty slot.
    action_mask = torch.zeros(1, ACTION_COUNT, dtype=torch.uint8)
    source = 5 * MAX_BOARD_SIZE + 5
    action_mask[0, source * ACTIONS_PER_SOURCE : source * ACTIONS_PER_SOURCE + 4] = 1

    source_ids = torch.tensor([source])
    (source_logits, conditional_logits), values = model(
        floor, nests, stacks, action_mask, source_ids
    )

    assert source_logits.shape == (1, MAX_BOARD_SIZE * MAX_BOARD_SIZE)
    assert conditional_logits.shape == (1, ACTIONS_PER_SOURCE)
    torch.testing.assert_close(
        model.source_logits(floor, nests, stacks, action_mask), source_logits
    )
    assert values.shape == (1,)
    assert torch.isfinite(source_logits).all()
    assert torch.isfinite(conditional_logits).all()
    assert torch.isfinite(values).all()


def test_autoregressive_policy_respects_source_and_conditional_masks() -> None:
    source_logits = torch.tensor([[0.0, 2.0] + [0.0] * 398])
    conditional_logits = torch.zeros(1, ACTIONS_PER_SOURCE)
    conditional_logits[0, 1] = 3.0
    mask = torch.zeros(1, ACTION_COUNT, dtype=torch.bool)
    mask[0, 0] = True
    mask[0, ACTIONS_PER_SOURCE + 1] = True
    distributions = _policy_distributions(
        (source_logits, conditional_logits), mask, torch.tensor([1])
    )

    assert distributions[0].probs[0, 2:].sum() == 0
    assert distributions[1].probs[0, 1] == 1
    actions = torch.tensor([ACTIONS_PER_SOURCE + 1])
    expected = distributions[0].log_prob(torch.tensor([1]))
    torch.testing.assert_close(_action_logprob(distributions, actions), expected)
    torch.testing.assert_close(_policy_entropy(distributions), distributions[0].entropy())


def test_selected_source_policy_logprob_backpropagates() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    floor = torch.ones(2, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(2, MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE, dtype=torch.uint8)
    stacks[:, 0, 5, 5] = 1
    mask = torch.zeros(2, ACTION_COUNT, dtype=torch.uint8)
    sources = torch.tensor([5 * MAX_BOARD_SIZE + 5, 5 * MAX_BOARD_SIZE + 5])
    mask[:, sources[0] * ACTIONS_PER_SOURCE : (sources[0] + 1) * ACTIONS_PER_SOURCE] = 1
    source_logits = model.source_logits(floor, nests, stacks, mask)
    sampled_sources = _source_distribution(source_logits, mask.bool()).sample()
    assert torch.equal(sampled_sources, sources)
    logits = model.policy_logits(floor, nests, stacks, mask, sampled_sources)
    distributions = _policy_distributions(logits, mask.bool(), sampled_sources)
    actions = sampled_sources * ACTIONS_PER_SOURCE + 1
    loss = -_action_logprob(distributions, actions).mean()
    loss.backward()
    assert model.policy.source_head[0].weight.grad is not None
    parameters = dict(model.policy.head.named_parameters())
    assert parameters["query_input.0.weight"].grad is not None
    assert parameters["source_bias.weight"].grad is not None


def test_action_history_adapter_preserves_initial_logits_and_learns() -> None:
    kwargs = {
        "architecture": ARCHITECTURE,
        "channels": 8,
        "spatial_blocks": 1,
        "attention_blocks": 1,
        "attention_heads": 2,
    }
    old = PPOModel(**kwargs)
    history_model = PPOModel(**kwargs, history_length=8)
    missing, unexpected = history_model.load_state_dict(old.state_dict(), strict=False)
    assert missing and all(name.startswith("policy.history_attention.") for name in missing)
    assert not unexpected
    floor = torch.ones(1, 20, 20, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    stacks = torch.zeros(1, 8, 20, 20, dtype=torch.uint8)
    mask = torch.ones(1, ACTION_COUNT, dtype=torch.uint8)
    source = torch.zeros(1, dtype=torch.long)
    history = torch.tensor([[42, 17, -1, -1, -1, -1, -1, -1]], dtype=torch.int32)

    old_logits, old_value = old(floor, nests, stacks, mask, source)
    new_logits, new_value = history_model(floor, nests, stacks, mask, source, history)
    for actual, expected in zip(new_logits, old_logits, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(new_value, old_value, rtol=0, atol=0)

    policy = cast(Any, history_model.policy)
    new_logits[0][0, 0].backward()
    assert policy.history_attention.output.weight.grad is not None
    assert policy.history_attention.output.weight.grad.abs().sum() > 0
    with torch.no_grad():
        policy.history_attention.output.weight.add_(
            policy.history_attention.output.weight.grad, alpha=0.01
        )
    history_model.zero_grad(set_to_none=True)
    changed_logits = history_model.policy_logits(floor, nests, stacks, mask, source, history)
    changed_logits[0][0, 0].backward()
    assert policy.history_attention.source.weight.grad is not None
    assert policy.history_attention.source.weight.grad.abs().sum() > 0


def test_suffix_dot_context_joint_logits_and_shared_gradients() -> None:
    from ahcrl.contests.ahc072.train_supervised import _action_mask

    model = PPOModel(
        architecture=ARCHITECTURE,
        channels=8,
        blocks=1,
        attention_blocks=1,
        attention_heads=2,
        history_length=8,
    )
    floor = torch.ones(2, 20, 20, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    nests[:, 5, 6] = 2
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    stacks[0, :3, 5, 5] = torch.tensor([1, 2, 3], dtype=torch.uint8)
    stacks[1, 0, 5, 5] = 4
    mask = _action_mask(floor, stacks)
    sources = torch.tensor([105, 105])
    history = torch.full((2, 8), -1, dtype=torch.long)
    context = model.actor_context(floor, nests, stacks, mask, history)
    direct = model.policy_logits(floor, nests, stacks, mask, sources, history)
    cached = model.policy_logits_from_context(floor, sources, context)
    for a, b in zip(direct, cached, strict=True):
        torch.testing.assert_close(a, b)
    rows, actions, joint = model.joint_action_log_probs(
        floor, nests, stacks, mask, history, context_override=context, action_chunk_size=128
    )
    distributions = _policy_distributions(direct, mask.bool(), sources)
    expected = (
        distributions[0].log_prob(sources)[rows]
        + distributions[1].logits[rows, actions % ACTIONS_PER_SOURCE]
    )
    torch.testing.assert_close(joint, expected)
    (-joint.mean()).backward()
    for name in (
        "policy.encoder.slime_embedding.weight",
        "policy.head.query.weight",
        "policy.head.key.weight",
        "policy.head.source_bias.weight",
    ):
        grad = dict(model.named_parameters())[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
    encoder = model.policy.encoder
    assert encoder.sequence_channels == 8
    cell_input = model.policy.cell_token_input
    assert isinstance(cell_input, _GridCellTokenEmbedding)
    specs = build_modula_parameter_specs(model)
    assert len(specs) == len(list(model.parameters()))
    assert len({spec.name for spec in specs}) == len(specs)
    assert model.value.encoder.goal_relative is not None
    for parameter in encoder.goal_relative.parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    assert model.value.encoder.goal_distance is not None
    for module in (encoder.goal_distance, encoder.cell_goal_distance):
        for parameter in module.parameters():
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0
    from ahcrl.contests.ahc072.model import _CandidateActionBias

    bias = model.policy.candidate_bias
    assert isinstance(bias, _CandidateActionBias)
    for parameter in bias.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    grad = bias.numeric_input.weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_suffix_source_bias_survives_zero_destination_keys() -> None:
    from ahcrl.contests.ahc072.model import _SuffixDotActionHead

    head = _SuffixDotActionHead(8, 16)
    cells = torch.randn(2, 400, 8)
    suffix = torch.randn(2, 8, 16)
    sources = torch.tensor([105, 210])
    logits = head(cells, suffix, sources, torch.zeros_like(cells))
    retained = cast(torch.Tensor, head.retained)
    for k in range(8):
        group = logits[:, retained.eq(k)]
        torch.testing.assert_close(group, group[:, :1].expand_as(group))
    logits.sum().backward()
    assert head.source_bias.weight.grad is not None
    assert head.source_bias.weight.grad.abs().sum() > 0


def test_local_context_fusion_keeps_local_path_when_context_is_constant() -> None:
    from ahcrl.contests.ahc072.model import _LocalContextFusion

    fusion = _LocalContextFusion(8)
    local = torch.randn(2, 3, 8, requires_grad=True)
    context = torch.zeros_like(local)
    output = fusion(local, context)
    changed = fusion(local.flip(-1), context)
    assert not torch.allclose(output, changed)
    output.square().sum().backward()
    assert local.grad is not None and local.grad.abs().sum() > 0
    assert fusion.project.weight.grad is not None
    assert fusion.local_norm.weight.grad is not None


def test_bfs_maze_distances_reachability_and_cache() -> None:
    from ahcrl.contests.ahc072.bfs import (
        UNREACHABLE,
        _board_distances,
        bfs_distances,
        distance_features,
    )

    floor = torch.ones(1, 5, 5, dtype=torch.uint8)
    floor[:, :4, 2] = 0
    floor[:, 0, 0] = 1
    floor[:, 0, 1] = 0
    floor[:, 1, 0] = 0
    nests = torch.zeros_like(floor)
    nests[:, 0, 3] = 1
    nests[:, 0, 0] = 2  # isolated by walls
    _board_distances.cache_clear()
    distances = bfs_distances(floor, nests)
    assert distances[0, 0, 2, 1] == 8  # Manhattan distance is only 4
    assert distances[0, 0, 0, 0] == UNREACHABLE
    assert distances[0, 1, 0, 0] == 0
    assert distances[0, 2].eq(UNREACHABLE).all()  # missing nest
    features = distance_features(distances)
    assert features[0, 0, 2, 1, 0] == 8 / 20
    assert features[0, 0, 0, 0].eq(0).all()
    torch.testing.assert_close(bfs_distances(floor, nests), distances)
    assert _board_distances.cache_info().hits == 1
    nests[:, 0, 3] = 3
    assert bfs_distances(floor, nests)[0, 0].eq(UNREACHABLE).all()


def test_candidate_return_counts_match_simulated_reversal_and_popping() -> None:
    import random

    from ahcrl.contests.ahc072.model import _CandidateActionBias

    rng = random.Random(0)
    cases = [
        ([2, 2, 1, 1], [3, 1], 2, 2, 1),
        ([1, 2], [], 0, 0, 1),
        ([2, 1], [], 0, 0, 1),
        ([1] * 8, [], 0, 0, 1),
        ([2, 2, 3], [4], 2, 2, 0),
    ]
    for _ in range(200):
        height = rng.randint(1, 8)
        keep = rng.randrange(height)
        destination_height = rng.randrange(9 - (height - keep))
        cases.append(
            (
                [rng.randint(1, 4) for _ in range(height)],
                [rng.randint(1, 4) for _ in range(destination_height)],
                keep,
                rng.randrange(5),
                rng.randrange(5),
            )
        )
    batch = len(cases)
    stacks = torch.zeros(batch, 8, 400, dtype=torch.uint8)
    nests = torch.zeros(batch, 400, dtype=torch.uint8)
    expected = []
    for row, (source, landing, keep, source_goal, destination_goal) in enumerate(cases):
        stacks[row, : len(source), 105] = torch.tensor(source, dtype=torch.uint8)
        stacks[row, : len(landing), 106] = torch.tensor(landing, dtype=torch.uint8)
        nests[row, 105], nests[row, 106] = source_goal, destination_goal
        post_source = source[:keep]
        post_destination = landing + list(reversed(source[keep:]))
        counts = []
        for tower, goal in ((post_source, source_goal), (post_destination, destination_goal)):
            before = len(tower)
            while tower and tower[-1] == goal:
                tower.pop()
            counts.append(before - len(tower))
        expected.append(counts)
    sources = torch.full((batch, 1), 105)
    retained = torch.tensor([c[2] for c in cases])[:, None]
    destinations = torch.full((batch, 1), 106)
    actual = _CandidateActionBias.return_counts(stacks, nests, sources, retained, destinations)
    torch.testing.assert_close(actual[:, 0], torch.tensor(expected))
    assert actual.dtype == torch.int64
    assert actual[0, 0].tolist() == [2, 3]
    assert actual[3, 0].tolist() == [0, 8]

    bias = _CandidateActionBias(8, 16)
    distances = torch.zeros(batch, 12, 400, dtype=torch.int16)
    numeric = bias.numeric_features(
        sources,
        retained,
        torch.zeros_like(sources),
        torch.ones_like(sources),
        distances,
        nests,
        stacks,
    )
    torch.testing.assert_close(numeric[..., 15:17], actual.float() / 8)
    assert numeric[..., 17:].eq(0).all()


def test_bf16_policy_and_value_without_autocast() -> None:
    from ahcrl.contests.ahc072.train_supervised import _action_mask

    model = PPOModel(
        channels=8, blocks=1, attention_blocks=1, attention_heads=2, history_length=8
    ).to(dtype=torch.bfloat16)
    floor = torch.ones(2, 20, 20, dtype=torch.uint8)
    nests = torch.zeros_like(floor)
    nests[:, 5, 6] = 2
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    stacks[:, :3, 5, 5] = torch.tensor([1, 2, 3], dtype=torch.uint8)
    history = torch.full((2, 8), -1, dtype=torch.int32)
    history[1, 0] = 105 * ACTIONS_PER_SOURCE + 3
    logits, values = model(
        floor, nests, stacks, _action_mask(floor, stacks), torch.tensor([105, 105]), history
    )
    assert all(torch.isfinite(t).all() for t in (*logits, values))
    (logits[0].float().sum() + logits[1].float().sum() + values.float().sum()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
