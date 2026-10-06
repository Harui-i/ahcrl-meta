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
    GRID_TOWER_ATTENTION_ARCHITECTURE,
    POOLING_MODES,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    _BoardEncoder,
    _GridCellTokenEmbedding,
)
from ahcrl.contests.ahc072.train_ppo import (
    _action_logprob,
    _policy_distributions,
    _policy_entropy,
    _source_distribution,
)
from ahcrl.nn.modula import build_modula_parameter_specs


@pytest.mark.parametrize("stage", ("tower", "cell", "spatial"))
@pytest.mark.parametrize("pooling", POOLING_MODES)
@pytest.mark.parametrize("direct", (False, True))
def test_encoder_specs_cover_shared_parameters_once(stage: str, pooling: str, direct: bool) -> None:
    encoder = _BoardEncoder(
        channels=8, blocks=1, pooling=pooling, top_passthrough=direct, bottom_passthrough=direct
    )
    encoder.retain_feature_stage(stage)
    expected = {name for name, parameter in encoder.named_parameters() if parameter.requires_grad}
    specs = build_modula_parameter_specs(encoder)
    assert {spec.name for spec in specs} == expected
    assert len(specs) == len(expected)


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
    assert parameters["condition_input.0.weight"].grad is not None
    assert parameters["readout.1.weight"].grad is not None


def test_action_head_maps_destination_and_retained_height_to_action_order() -> None:
    model = PPOModel(channels=8, spatial_blocks=1)
    source = torch.tensor([5 * MAX_BOARD_SIZE + 5])
    destinations = model.policy.head._destination_ids(source)[0][0]
    retained = cast(torch.Tensor, model.policy.head.retained)

    # k=0 allows one step in each direction, followed by k=1 with lengths 1 and 2.
    assert destinations[:4].tolist() == [
        4 * MAX_BOARD_SIZE + 5,
        6 * MAX_BOARD_SIZE + 5,
        5 * MAX_BOARD_SIZE + 4,
        5 * MAX_BOARD_SIZE + 6,
    ]
    assert retained[:4].tolist() == [0, 0, 0, 0]
    assert destinations[4:6].tolist() == [4 * MAX_BOARD_SIZE + 5, 3 * MAX_BOARD_SIZE + 5]
    assert retained[4:6].tolist() == [1, 1]


def test_tower_attention_forward_backward_and_empty_board() -> None:
    model = PPOModel(
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    )
    assert len(build_modula_parameter_specs(model)) == len(list(model.named_parameters()))

    floor = torch.zeros(2, 20, 20, dtype=torch.uint8)
    floor[:, :12, :12] = 1
    nests = torch.zeros_like(floor)
    nests[:, 0, 1] = 1
    nests[:, 1, 0] = 2
    nests[:, 1, 1] = 3
    nests[:, 1, 2] = 4
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    stacks[0, 0, 5, 5] = 1
    stacks[0, 0, 6, 6] = 2
    mask = torch.zeros(2, ACTION_COUNT, dtype=torch.uint8)
    source = torch.tensor([5 * 20 + 5, 0])
    mask[0, source[0] * ACTIONS_PER_SOURCE + 1] = 1

    (source_logits, action_logits), values = model(floor, nests, stacks, mask, source)
    assert source_logits.shape == (2, 400)
    assert action_logits.shape == (2, ACTIONS_PER_SOURCE)
    assert values.shape == (2,)
    assert torch.isfinite(source_logits).all()
    assert torch.isfinite(action_logits).all()
    assert torch.isfinite(values).all()
    torch.testing.assert_close(model.source_logits(floor, nests, stacks, mask), source_logits)
    (source_logits.sum() + action_logits.sum() + values.sum()).backward()
    parameters = dict(model.named_parameters())
    assert parameters["policy.attention.layers.0.attention.query.weight"].grad is not None
    assert parameters["policy.head.readout.0.weight"].grad is not None
    assert parameters["policy.source_head.0.weight"].grad is not None

    empty_logits, empty_action = model.policy_logits(
        floor[:1], nests[:1], torch.zeros_like(stacks[:1]), torch.zeros_like(mask[:1]), source[1:]
    )
    assert torch.isfinite(empty_logits).all()
    assert torch.isfinite(empty_action).all()


@pytest.mark.parametrize("board_size", (12, 20))
def test_grid_tower_attention_tokenizes_every_board_cell(board_size: int) -> None:
    model = PPOModel(
        architecture=GRID_TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    )
    floor = torch.zeros(1, 20, 20, dtype=torch.uint8)
    floor[:, :board_size, :board_size] = 1
    nests = torch.zeros_like(floor)
    nests[0, 0, 1] = 1
    stacks = torch.zeros(1, 8, 20, 20, dtype=torch.uint8)
    stacks[0, 0, 5, 5] = 1
    mask = torch.zeros(1, ACTION_COUNT, dtype=torch.uint8)
    source_id = 5 * 20 + 5
    mask[0, source_id * ACTIONS_PER_SOURCE] = 1

    inputs = {}

    def capture_tokens(_module, args):
        inputs["tokens"] = args[0]
        inputs["valid"] = args[1]

    policy = cast(Any, model.policy)
    hook = policy.attention.register_forward_pre_hook(capture_tokens)
    try:
        (source_logits, action_logits), values = model(
            floor, nests, stacks, mask, torch.tensor([source_id])
        )
    finally:
        hook.remove()

    assert inputs["tokens"].shape == (1, 413, 8)  # 400 cells + 12 nests + global
    assert inputs["valid"][:, :400].all()  # walls and padded cells remain explicit tokens
    assert source_logits.shape == (1, 400)
    assert action_logits.shape == (1, ACTIONS_PER_SOURCE)
    assert values.shape == (1,)
    (source_logits.sum() + action_logits.sum() + values.sum()).backward()
    assert policy.attention.layers[0].attention.query.weight.grad is not None


def test_tower_attention_action_order_matches_cnn() -> None:
    cnn = PPOModel(channels=8, spatial_blocks=1)
    tower = PPOModel(
        architecture=TOWER_ATTENTION_ARCHITECTURE,
        channels=8,
        spatial_blocks=1,
        attention_blocks=1,
        attention_heads=2,
    )
    source = torch.tensor([5 * 20 + 5])
    tower_destinations = tower.policy.head._destination_ids(source)
    cnn_destinations, cnn_valid = cnn.policy.head._destination_ids(source)
    torch.testing.assert_close(tower_destinations, cnn_destinations)
    assert cnn_valid.all()
    torch.testing.assert_close(tower.policy.head.retained, cnn.policy.head.retained)


def test_action_history_adapter_preserves_initial_logits_and_learns() -> None:
    kwargs = {
        "architecture": GRID_TOWER_ATTENTION_ARCHITECTURE,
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


def test_goal_relative_suffixes_follow_colors_and_ignore_padding() -> None:
    encoder = _BoardEncoder(8, 1, sequence_channels=8, top_passthrough=False, goal_relative=True)
    colors = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0]])
    nests = torch.zeros(1, 20, 20, dtype=torch.uint8)
    nests[0, 3, 4], nests[0, 5, 8], nests[0, 7, 4] = 1, 2, 3
    deltas = encoder.sequence_goal_deltas(
        encoder.goal_positions(nests), colors, torch.tensor([105])
    )
    torch.testing.assert_close(deltas[0, :3], torch.tensor([[-2, -1], [0, 3], [2, -1]]))
    actual = encoder.reversed_suffixes(colors, torch.tensor([3]), deltas)
    reference = torch.tensor([[3, 2, 1, 0, 0, 0, 0, 0], [3, 2, 0, 0, 0, 0, 0, 0]])
    positions = encoder.goal_positions(nests).expand(2, -1, -1)
    expected_deltas = encoder.sequence_goal_deltas(positions, reference, torch.tensor([105, 105]))
    expected = encoder.encode_sequence(reference, reference.ne(0), expected_deltas)
    torch.testing.assert_close(actual[0, :2], expected)
    changed = expected_deltas.clone()
    changed[reference.eq(0)] = 1000
    torch.testing.assert_close(
        expected, encoder.encode_sequence(reference, reference.ne(0), changed)
    )
    assert actual[0, 3:].eq(0).all()
    tower = encoder.forward_features(
        torch.ones_like(nests),
        nests,
        colors.T.reshape(1, 8, 1, 1).expand(1, 8, 20, 20),
        stage="tower",
    )[0]
    torch.testing.assert_close(tower[:, 105], encoder.encode_sequence(colors, colors.ne(0), deltas))
    moved_positions = positions + torch.tensor([1, 2])
    torch.testing.assert_close(
        expected_deltas,
        encoder.sequence_goal_deltas(moved_positions, reference, torch.tensor([127, 127])),
    )


def test_suffix_encoder_reverses_groups_and_resets_levels() -> None:
    encoder = _BoardEncoder(8, 1, sequence_channels=8, top_passthrough=False)
    colors = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0], [4, 0, 0, 0, 0, 0, 0, 0]])
    actual = encoder.reversed_suffixes(colors, torch.tensor([3, 1]))
    reference = torch.tensor(
        [
            [3, 2, 1, 0, 0, 0, 0, 0],
            [3, 2, 0, 0, 0, 0, 0, 0],
            [3, 0, 0, 0, 0, 0, 0, 0],
            [4, 0, 0, 0, 0, 0, 0, 0],
        ]
    )
    expected = encoder.encode_sequence(reference, reference.ne(0))
    torch.testing.assert_close(actual[0, :3], expected[:3])
    torch.testing.assert_close(actual[1, 0], expected[3])
    assert actual[0, 3:].eq(0).all() and actual[1, 1:].eq(0).all()


@pytest.mark.parametrize(
    "architecture",
    [
        "cell_stack_sequence_v7_suffix_dot",
        "cell_stack_sequence_v8_suffix_dot_local_fusion",
        "cell_stack_sequence_v9_suffix_goal_relative",
        "cell_stack_sequence_v10_suffix_goal_bfs",
        "cell_stack_sequence_v11_candidate_motion",
        "cell_stack_sequence_v12_candidate_motion_nest",
        "cell_stack_sequence_v13_candidate_motion_distance",
        "cell_stack_sequence_v14_candidate_motion_distance_nest",
        "cell_stack_sequence_v15_candidate_motion_distance_returns",
    ],
)
def test_suffix_dot_context_joint_logits_and_shared_gradients(architecture: str) -> None:
    from ahcrl.contests.ahc072.train_supervised import _action_mask

    model = PPOModel(
        architecture=architecture,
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
    assert encoder.sequence_channels == 8 and not encoder.top_passthrough
    cell_input = model.policy.cell_token_input
    assert isinstance(cell_input, _GridCellTokenEmbedding) and not cell_input.top_context
    specs = build_modula_parameter_specs(model)
    assert len(specs) == len(list(model.parameters()))
    assert len({spec.name for spec in specs}) == len(specs)
    if architecture in {
        "cell_stack_sequence_v9_suffix_goal_relative",
        "cell_stack_sequence_v10_suffix_goal_bfs",
        "cell_stack_sequence_v11_candidate_motion",
        "cell_stack_sequence_v12_candidate_motion_nest",
        "cell_stack_sequence_v13_candidate_motion_distance",
        "cell_stack_sequence_v14_candidate_motion_distance_nest",
        "cell_stack_sequence_v15_candidate_motion_distance_returns",
    }:
        assert model.value.encoder.goal_relative is not None
        assert encoder.goal_relative is not None
        for parameter in encoder.goal_relative.parameters():
            assert parameter.grad is not None and parameter.grad.abs().sum() > 0

    if architecture == "cell_stack_sequence_v10_suffix_goal_bfs":
        assert model.value.encoder.goal_distance is not None
        for module in (encoder.goal_distance, encoder.cell_goal_distance):
            assert module is not None
            for parameter in module.parameters():
                assert parameter.grad is not None and parameter.grad.abs().sum() > 0

    if "candidate_motion" in architecture:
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


def test_bfs_sequence_suffix_reversal_matches_board_encoding() -> None:
    from ahcrl.contests.ahc072.model import _BoardEncoder

    encoder = _BoardEncoder(
        8, 1, sequence_channels=8, top_passthrough=False, goal_relative=True, goal_bfs=True
    )
    colors = torch.tensor([[1, 2, 3, 0, 0, 0, 0, 0]])
    heights = torch.tensor([3])
    deltas = torch.randn(1, 8, 2)
    distances = torch.tensor([[5, 12, 400, 0, 0, 0, 0, 0]])
    actual = encoder.reversed_suffixes(colors, heights, deltas, distances)
    reversed_colors = torch.tensor([[3, 2, 1, 0, 0, 0, 0, 0]])
    valid = torch.tensor([[True, True, True, False, False, False, False, False]])
    reversed_deltas = deltas.clone()
    reversed_deltas[:, :3] = deltas[:, :3].flip(1)
    expected = encoder.encode_sequence(
        reversed_colors, valid, reversed_deltas, torch.tensor([[400, 12, 5, 0, 0, 0, 0, 0]])
    )
    torch.testing.assert_close(actual[:, 0], expected)
    actual.sum().backward()
    for module in (encoder.goal_distance, encoder.goal_relative):
        assert module is not None
        assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())


def test_candidate_features_ablation_sign_and_nest_endpoints() -> None:
    from ahcrl.contests.ahc072.model import CANDIDATE_ARCHITECTURES, _CandidateActionBias

    distances = torch.full((1, 12, 400), 400, dtype=torch.int16)
    distances[0, 0, 105] = 3
    distances[0, 0, 106] = 2
    distances[0, 1, 105] = 4
    distances[0, 1, 106] = 5
    nests = torch.zeros(1, 400, dtype=torch.uint8)
    nests[0, 105] = 1
    nests[0, 106] = 2
    modules = []
    for mode in CANDIDATE_ARCHITECTURES[:4]:
        torch.manual_seed(123)
        module = _CandidateActionBias(8, 16, mode)
        modules.append(module)
        values = module.numeric_features(
            torch.tensor([[105]]),
            torch.tensor([[2]]),
            torch.tensor([[0]]),
            torch.tensor([[1]]),
            distances,
            nests,
        )[0, 0]
        torch.testing.assert_close(values[:3], torch.tensor([2 / 8, 0, 1 / 20]))
        if module.use_distance:
            torch.testing.assert_close(values[3:5], torch.tensor([-1 / 20, 1 / 20]))
            assert values[5:15].eq(0).all()  # absent nests have zero delta
        else:
            assert values[3:15].eq(0).all()
        if module.use_nest:
            assert values[15] == 1  # source is nest of color 1
            assert values[28] == 1  # destination is nest of color 2
            assert values[15:].sum() == 2
        else:
            assert values[15:].eq(0).all()
    for module in modules[1:]:
        for key, value in modules[0].state_dict().items():
            torch.testing.assert_close(module.state_dict()[key], value)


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

    bias = _CandidateActionBias(8, 16, "cell_stack_sequence_v15_candidate_motion_distance_returns")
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
    assert bias.use_distance and not bias.use_nest
