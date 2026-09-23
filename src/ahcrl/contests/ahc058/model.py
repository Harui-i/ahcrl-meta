"""AHC058 PPO policy/value networks built from Modula-compatible layers."""

import torch
from torch import nn

from ahcrl.contests.ahc058.encoder import ACTION_COUNT, NUM_FEATURES
from ahcrl.nn.modula import (
    ModulaGraphNode,
    ModularLinear,
    ModularReadoutLinear,
    ModularSequential,
    module_to_modula_graph,
    validate_modula_graph,
)


class _MLP(nn.Module):
    def __init__(self, channels: int, blocks: int, output: int, *, readout: bool = False) -> None:
        super().__init__()
        layers: list[nn.Module] = [ModularLinear(NUM_FEATURES, channels), nn.GELU()]
        for _ in range(blocks):
            layers.extend((ModularLinear(channels, channels), nn.GELU()))
        layers.append(
            ModularReadoutLinear(channels, output, bias=False)
            if readout
            else ModularLinear(channels, output)
        )
        self.layers = ModularSequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class PPOModel(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 2) -> None:
        super().__init__()
        self.policy = _MLP(channels, blocks, ACTION_COUNT, readout=True)
        self.value = _MLP(channels, blocks, 1, readout=True)
        validate_modula_graph(self.modula_graph())

    def modula_graph(self) -> ModulaGraphNode:
        return ModulaGraphNode(
            "parallel",
            (
                module_to_modula_graph(self.policy, "policy"),
                module_to_modula_graph(self.value, "value"),
            ),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.policy(x), self.value(x).squeeze(-1)

    def policy_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy(x)

    def value_predictions(self, x: torch.Tensor) -> torch.Tensor:
        return self.value(x).squeeze(-1)
