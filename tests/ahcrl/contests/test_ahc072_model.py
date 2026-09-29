from typing import cast

import pytest
import torch

from ahcrl.contests.ahc072.encoder import (
    ACTION_COUNT,
    ACTIONS_PER_SOURCE,
    MAX_BOARD_SIZE,
    MAX_STACK_HEIGHT,
)
from ahcrl.contests.ahc072.model import (
    CNN_ARCHITECTURE,
    POOLING_MODES,
    TOWER_ATTENTION_ARCHITECTURE,
    PPOModel,
    _BoardEncoder,
)
from ahcrl.contests.ahc072.train_ppo import (
    _action_logprob,
    _policy_distributions,
    _policy_entropy,
    _source_distribution,
)
from ahcrl.nn.modula import (
    ModularLinear,
    ModularReadoutLinear,
    build_modula_parameter_specs,
    module_to_modula_graph,
    validate_modula_graph,
)


@pytest.mark.parametrize("architecture", (CNN_ARCHITECTURE, TOWER_ATTENTION_ARCHITECTURE))
def test_logit_heads_allocate_independently(architecture: str) -> None:
    model = PPOModel(channels=8, blocks=1, attention_heads=2, architecture=architecture)
    before = {spec.name: spec.target_norm for spec in build_modula_parameter_specs(model)}
    # A more sensitive conditional head must not act as a downstream layer of
    # the source head. Their shared features and the conditional head's own
    # upstream layers need a smaller step.
    cast(ModularReadoutLinear, model.policy.head.readout[-1]).sensitivity = 16.0
    after = {spec.name: spec.target_norm for spec in build_modula_parameter_specs(model)}
    for name in before:
        if name.startswith(("policy.source_head.", "value.")):
            assert after[name] == pytest.approx(before[name])
        elif not name.startswith("policy.head."):
            assert after[name] == pytest.approx(before[name] * 2.0 / 3.0)


def test_encoder_global_branch_does_not_suppress_cell_branch_updates() -> None:
    encoder = _BoardEncoder(channels=8, blocks=1)
    before = module_to_modula_graph(encoder).allocate()
    cast(ModularLinear, encoder.global_encoder[0]).sensitivity = 2.0
    after = module_to_modula_graph(encoder).allocate()
    for name in before:
        if not name.startswith("global_encoder."):
            assert after[name] == pytest.approx(before[name])


@pytest.mark.parametrize("stage", ("tower", "cell", "spatial"))
@pytest.mark.parametrize("pooling", POOLING_MODES)
@pytest.mark.parametrize("direct", (False, True))
def test_encoder_graph_covers_shared_parameters_once(
    stage: str, pooling: str, direct: bool
) -> None:
    encoder = _BoardEncoder(
        channels=8, blocks=1, pooling=pooling, top_passthrough=direct, bottom_passthrough=direct
    )
    encoder.retain_feature_stage(stage)
    graph = module_to_modula_graph(encoder, "encoder")
    # allocate() rejects duplicate atoms, including repeated color embeddings
    # used for the sequence, top lookup, and bottom lookup.
    allocations = graph.allocate()
    expected = {f"encoder.{name}" for name, _ in encoder.named_parameters()}
    assert set(allocations) == expected
    assert all(value > 0 for value in allocations.values())
    specs = build_modula_parameter_specs(encoder)
    assert len(specs) == len(expected)
    assert validate_modula_graph(graph) > 0


def test_direct_color_lookups_share_embedding_mass_and_reduce_upstream_step() -> None:
    encoder = _BoardEncoder(channels=8, blocks=1, top_passthrough=False)
    encoder.retain_feature_stage("tower")
    before = module_to_modula_graph(encoder)
    encoder.top_passthrough = True
    after = module_to_modula_graph(encoder)
    assert after.mass == before.mass
    before_allocations = before.allocate()
    after_allocations = after.allocate()
    for name in ("slime_embedding.weight", "level_embedding.weight"):
        assert after_allocations[name] == pytest.approx(before_allocations[name] * 2.0 / 3.0)
    for name in before_allocations:
        if name.startswith("stack_sequence."):
            assert after_allocations[name] == pytest.approx(before_allocations[name])


def test_cell_attention_ppo_reuses_supervised_encoder_and_backpropagates() -> None:
    from ahcrl.contests.ahc072.encoder_supervised import EncoderNetwork
    from ahcrl.contests.ahc072.train_encoder_supervised import DEFAULT_CONFIG

    config = dict(
        DEFAULT_CONFIG,
        model_channels=8,
        model_blocks=1,
        model_context="attention",
        model_attention_blocks=1,
        model_attention_heads=2,
    )
    supervised = EncoderNetwork(config)
    model = PPOModel(
        channels=8, spatial_blocks=1, context="attention", attention_blocks=1, attention_heads=2
    )
    model.policy.encoder.load_state_dict(supervised.encoder.state_dict(), strict=True)
    model.value.encoder.load_state_dict(supervised.encoder.state_dict(), strict=True)
    floor = torch.zeros(2, 20, 20, dtype=torch.uint8)
    floor[:, :12, :12] = 1
    nests = torch.zeros_like(floor)
    nests[:, 0, 1] = 1
    stacks = torch.zeros(2, 8, 20, 20, dtype=torch.uint8)
    stacks[:, 0, 5, 5] = 1
    mask = torch.zeros(2, ACTION_COUNT, dtype=torch.uint8)
    source = 5 * 20 + 5
    mask[:, source * ACTIONS_PER_SOURCE : source * ACTIONS_PER_SOURCE + 4] = 1
    expected = supervised.encoder.forward_features(floor, nests, stacks)[0]
    actual = model.policy.encoder.forward_features(floor, nests, stacks, action_mask=mask)[0]
    torch.testing.assert_close(actual, expected)
    source_logits, conditional_logits = model.policy_logits(
        floor, nests, stacks, mask, torch.full((2,), source)
    )
    values = model.value_predictions(floor, nests, stacks, mask)
    assert source_logits.shape == (2, 400)
    assert conditional_logits.shape == (2, ACTIONS_PER_SOURCE)
    assert values.shape == (2,)
    (
        source_logits.square().mean() + conditional_logits.square().mean() + values.square().mean()
    ).backward()
    for encoder in (model.policy.encoder, model.value.encoder):
        gradient = dict(encoder.named_parameters())["context.layers.0.attention.query.weight"].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.norm() > 0
    specs = build_modula_parameter_specs(model)
    assert {spec.name for spec in specs} == {
        name for name, p in model.named_parameters() if p.requires_grad
    }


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
    assert validate_modula_graph(model.modula_graph()) > 0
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
