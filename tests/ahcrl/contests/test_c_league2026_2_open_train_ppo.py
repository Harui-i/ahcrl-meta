import argparse

import torch

from ahcrl.contests.c_league2026_2_open.train_ppo import _bf16_autocast, parse_args


def test_bf16_amp_is_enabled_by_default_and_can_be_disabled() -> None:
    assert parse_args([]).amp_bf16 is True
    assert parse_args(["--no-amp-bf16"]).amp_bf16 is False


def test_bf16_autocast_is_disabled_for_cpu() -> None:
    context = _bf16_autocast(argparse.Namespace(amp_bf16=True), torch.device("cpu"))

    assert context._enabled is False
