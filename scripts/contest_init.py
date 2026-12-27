"""Initialize the common layout for a new AtCoder Heuristic Contest."""

# The generated TOML, C++, and README templates intentionally contain long lines.
# ruff: noqa: E501

from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
VALID_TEMPLATES = ("grid", "set", "mlp")


def normalize_contest(value: str) -> tuple[str, str]:
    normalized = value.strip().lower()
    match = re.fullmatch(r"(?:ahc[-_]?)?(\d{1,3})", normalized)
    if match is not None:
        number_text = f"{int(match.group(1)):03d}"
        return f"ahc{number_text}", f"ahc-{number_text}"

    if re.fullmatch(r"[a-z][a-z0-9-]*", normalized) is None:
        raise ValueError(f"invalid contest name: {value!r}; use e.g. ahc068 or c-league2026-2-open")
    return normalized.replace("-", "_"), normalized


def rust_type_stem(slug: str) -> str:
    """Return a PascalCase Rust identifier based on a normalized contest slug."""
    return "".join(part[:1].upper() + part[1:] for part in slug.split("_"))


def render(template: str, *, slug: str, directory: str) -> str:
    type_stem = rust_type_stem(slug)
    factory_name = f"{type_stem}Factory"
    env_name = f"{type_stem}Env"
    return (
        template.replace("__SLUG__", slug)
        .replace("__UPPER_SLUG__", slug.upper())
        .replace("__DIRECTORY__", directory)
        .replace("__FACTORY__", factory_name)
        .replace("__ENV__", env_name)
    )


def write_if_missing(path: Path, content: str, created: list[Path]) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    created.append(path)


def download_tools(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "ahcrl-meta contest-init"})
    with urllib.request.urlopen(request, timeout=60) as response:
        archive = response.read()

    root = destination.resolve()
    tools_root = (destination / "tools").resolve()
    with zipfile.ZipFile(io.BytesIO(archive)) as zip_file:
        members = zip_file.infolist()
        has_tools_prefix = any(
            PurePosixPath(member.filename).parts[:1] == ("tools",) for member in members
        )
        for member in members:
            relative = PurePosixPath(member.filename)
            if not relative.parts:
                continue
            if has_tools_prefix:
                if relative.parts[0] != "tools":
                    continue
                output = destination.joinpath(*relative.parts)
            else:
                output = destination.joinpath("tools", *relative.parts)
            try:
                output.resolve().relative_to(tools_root if not has_tools_prefix else root)
            except ValueError as error:
                raise RuntimeError(f"unsafe path in tools archive: {member.filename}") from error

            if member.is_dir():
                output.mkdir(parents=True, exist_ok=True)
                continue
            if output.exists():
                continue

            output.parent.mkdir(parents=True, exist_ok=True)
            with zip_file.open(member) as source, output.open("wb") as target:
                shutil.copyfileobj(source, target)


def setup_official_tools(contest_root: Path, *, num_seeds: int = 100) -> None:
    """Build official tools in release mode and generate local test inputs if missing."""
    tools_dir = contest_root / "tools"
    manifest = tools_dir / "Cargo.toml"
    if not manifest.exists():
        raise FileNotFoundError(f"official tools Cargo.toml not found: {manifest}")
    subprocess.run(
        ["cargo", "build", "--release", "--manifest-path", str(manifest)],
        check=True,
    )
    gen_bin = tools_dir / "target" / "release" / "gen"
    first_input = tools_dir / "in" / "0000.txt"
    if gen_bin.exists() and not first_input.exists():
        seeds_path = tools_dir / "seeds.txt"
        if not seeds_path.exists():
            seeds_path.write_text(
                "".join(f"{seed}\n" for seed in range(num_seeds)),
                encoding="utf-8",
            )
        subprocess.run(
            [str(gen_bin), str(seeds_path)],
            cwd=str(tools_dir),
            check=True,
        )


def _encoder_template(template: str) -> str:
    if template == "set":
        return '''"""Contest-specific observation layout (Set / Entity Transformer template)."""

from __future__ import annotations

import torch

# TODO: Update these dimensions to match rl-tools/src/lib.rs and eval/main.cpp.
NUM_TOKENS = 16
TOKEN_DIM = 8
GLOBAL_DIM = 4
PER_TOKEN_ACTIONS = 1
GLOBAL_ACTIONS = 1
ACTION_COUNT = NUM_TOKENS * PER_TOKEN_ACTIONS + GLOBAL_ACTIONS
OBS_KEYS: tuple[str, ...] = ("tokens", "global") if GLOBAL_DIM > 0 else ("tokens",)
MASK_KEY = "action_mask"


def example_inputs(batch_size: int = 1) -> tuple[torch.Tensor, ...]:
    tokens = torch.zeros((batch_size, NUM_TOKENS, TOKEN_DIM), dtype=torch.float32)
    if GLOBAL_DIM > 0:
        global_feat = torch.zeros((batch_size, GLOBAL_DIM), dtype=torch.float32)
        return (tokens, global_feat)
    return (tokens,)
'''
    if template == "mlp":
        return '''"""Contest-specific observation layout (Residual-MLP template)."""

from __future__ import annotations

import torch

# TODO: Update these dimensions to match rl-tools/src/lib.rs and eval/main.cpp.
OBS_DIM = 32
ACTION_COUNT = 8
OBS_KEYS: tuple[str, ...] = ("obs",)
MASK_KEY = "action_mask"


def example_inputs(batch_size: int = 1) -> tuple[torch.Tensor, ...]:
    return (torch.zeros((batch_size, OBS_DIM), dtype=torch.float32),)
'''
    return '''"""Contest-specific observation layout (2D Grid ConvNeXt template)."""

from __future__ import annotations

import torch

# TODO: Update these dimensions to match rl-tools/src/lib.rs and eval/main.cpp.
BOARD_CHANNELS = 4
BOARD_HEIGHT = 16
BOARD_WIDTH = 16
GLOBAL_DIM = 4
PER_CELL_ACTIONS = 1
GLOBAL_ACTIONS = 0
ACTION_COUNT = PER_CELL_ACTIONS * BOARD_HEIGHT * BOARD_WIDTH + GLOBAL_ACTIONS
OBS_KEYS: tuple[str, ...] = ("board", "global") if GLOBAL_DIM > 0 else ("board",)
MASK_KEY = "action_mask"


def example_inputs(batch_size: int = 1) -> tuple[torch.Tensor, ...]:
    board = torch.zeros(
        (batch_size, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH), dtype=torch.float32
    )
    if GLOBAL_DIM > 0:
        global_feat = torch.zeros((batch_size, GLOBAL_DIM), dtype=torch.float32)
        return (board, global_feat)
    return (board,)
'''


def _model_template(template: str) -> str:
    if template == "set":
        return '''"""Contest-specific Actor-Critic model (Set Transformer template)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ahcrl.nn import SetTransformerActorCritic

from .encoder import (
    GLOBAL_ACTIONS,
    GLOBAL_DIM,
    OBS_KEYS,
    PER_TOKEN_ACTIONS,
    TOKEN_DIM,
)


class PPOModel(SetTransformerActorCritic):
    def __init__(
        self,
        channels: int = 64,
        blocks: int = 2,
        heads: int = 4,
    ) -> None:
        super().__init__(
            token_dim=TOKEN_DIM,
            channels=channels,
            blocks=blocks,
            num_heads=heads,
            per_token_actions=PER_TOKEN_ACTIONS,
            global_actions=GLOBAL_ACTIONS,
            global_dim=GLOBAL_DIM,
            obs_keys=OBS_KEYS,
        )


def build_model(config: Mapping[str, Any]) -> PPOModel:
    return PPOModel(
        channels=int(config.get("model_channels", 64)),
        blocks=int(config.get("model_blocks", 2)),
        heads=int(config.get("model_heads", 4)),
    )
'''
    if template == "mlp":
        return '''"""Contest-specific Actor-Critic model (Residual-MLP template)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ahcrl.nn import MLPActorCritic

from .encoder import ACTION_COUNT, OBS_DIM, OBS_KEYS


class PPOModel(MLPActorCritic):
    def __init__(self, channels: int = 128, blocks: int = 2) -> None:
        super().__init__(
            obs_dim=OBS_DIM,
            action_dim=ACTION_COUNT,
            channels=channels,
            blocks=blocks,
            obs_keys=OBS_KEYS,
        )


def build_model(config: Mapping[str, Any]) -> PPOModel:
    return PPOModel(
        channels=int(config.get("model_channels", 128)),
        blocks=int(config.get("model_blocks", 2)),
    )
'''
    return '''"""Contest-specific Actor-Critic model (2D Grid ConvNeXt template).

To switch architecture during a contest, swap the base class with
``SetTransformerActorCritic`` or ``MLPActorCritic`` from ``ahcrl.nn``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ahcrl.nn import GridActorCritic

from .encoder import (
    BOARD_CHANNELS,
    BOARD_HEIGHT,
    BOARD_WIDTH,
    GLOBAL_ACTIONS,
    GLOBAL_DIM,
    OBS_KEYS,
    PER_CELL_ACTIONS,
)


class PPOModel(GridActorCritic):
    def __init__(
        self,
        channels: int = 64,
        blocks: int = 4,
        *,
        global_context: bool = False,
        grid_attention: bool = False,
    ) -> None:
        super().__init__(
            board_channels=BOARD_CHANNELS,
            height=BOARD_HEIGHT,
            width=BOARD_WIDTH,
            channels=channels,
            blocks=blocks,
            per_cell_actions=PER_CELL_ACTIONS,
            global_actions=GLOBAL_ACTIONS,
            global_dim=GLOBAL_DIM,
            global_context=global_context,
            grid_attention=grid_attention,
            obs_keys=OBS_KEYS,
        )


def build_model(config: Mapping[str, Any]) -> PPOModel:
    return PPOModel(
        channels=int(config.get("model_channels", 64)),
        blocks=int(config.get("model_blocks", 4)),
        global_context=bool(config.get("model_global_context", False)),
        grid_attention=bool(config.get("model_grid_attention", False)),
    )
'''


def _train_ppo_template(slug: str, directory: str, template: str) -> str:
    extra_model_defaults = (
        '    "model_heads": 4,\n'
        if template == "set"
        else '    "model_global_context": False,\n    "model_grid_attention": False,\n'
        if template == "grid"
        else ""
    )
    return render(
        f'''"""__UPPER_SLUG__ PPO-EWMA training entry point."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ahcrl.training import run_ppo

from .encoder import MASK_KEY, OBS_KEYS
from .model import PPOModel, build_model

ROOT = Path(__file__).resolve().parents[4]
RL_TOOLS_MANIFEST = ROOT / "contests" / "__DIRECTORY__" / "rl-tools" / "Cargo.toml"

CONTEST_DEFAULTS: dict[str, Any] = {{
    "artifact_dir": ROOT / "contests/__DIRECTORY__/artifacts/ppo",
    "wandb_project": "ahcrl-meta-__SLUG__",
    "model_channels": {128 if template == "mlp" else 64},
    "model_blocks": {2 if template in ("set", "mlp") else 4},
{extra_model_defaults}}}


def create_model(args: argparse.Namespace) -> PPOModel:
    return build_model(vars(args))


def main(argv: list[str] | None = None) -> Path:
    return run_ppo(
        model_factory=create_model,
        manifest_path=RL_TOOLS_MANIFEST,
        contest_defaults=CONTEST_DEFAULTS,
        obs_keys=OBS_KEYS,
        mask_key=MASK_KEY,
        cwd=ROOT,
        argv=argv,
    )


if __name__ == "__main__":
    main()
''',
        slug=slug,
        directory=directory,
    )


def _rust_env_template(slug: str, directory: str, template: str) -> str:
    if template == "set":
        spec_body = """        EnvSpec::new(
            vec![
                TensorSpec::f32("tokens", [NUM_TOKENS, TOKEN_DIM]),
                TensorSpec::f32("global", [GLOBAL_DIM]),
                TensorSpec::u8("action_mask", [ACTION_COUNT]),
            ],
            Vec::new(),
        )"""
        consts = """const NUM_TOKENS: usize = 16;
const TOKEN_DIM: usize = 8;
const GLOBAL_DIM: usize = 4;
const ACTION_COUNT: usize = NUM_TOKENS + 1;"""
        obs_arms = """            "tokens" => {
                let values = vec![0.0_f32; NUM_TOKENS * TOKEN_DIM];
                write_f32_slice(&values, destination)
            }
            "global" => {
                let values = vec![0.0_f32; GLOBAL_DIM];
                write_f32_slice(&values, destination)
            }
            "action_mask" => write_bool_iter((0..ACTION_COUNT).map(|_| true), destination),"""
        imports = "use ahcrl_env_core::{\n    write_bool_iter, write_f32_slice, ContestEnv, EnvFactory, EnvSpec, StepOutcome, TensorSpec,\n};"
    elif template == "mlp":
        spec_body = """        EnvSpec::new(
            vec![
                TensorSpec::f32("obs", [OBS_DIM]),
                TensorSpec::u8("action_mask", [ACTION_COUNT]),
            ],
            Vec::new(),
        )"""
        consts = """const OBS_DIM: usize = 32;
const ACTION_COUNT: usize = 8;"""
        obs_arms = """            "obs" => {
                let values = vec![0.0_f32; OBS_DIM];
                write_f32_slice(&values, destination)
            }
            "action_mask" => write_bool_iter((0..ACTION_COUNT).map(|_| true), destination),"""
        imports = "use ahcrl_env_core::{\n    write_bool_iter, write_f32_slice, ContestEnv, EnvFactory, EnvSpec, StepOutcome, TensorSpec,\n};"
    else:
        spec_body = """        EnvSpec::new(
            vec![
                TensorSpec::f32("board", [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH]),
                TensorSpec::f32("global", [GLOBAL_DIM]),
                TensorSpec::u8("action_mask", [ACTION_COUNT]),
            ],
            Vec::new(),
        )"""
        consts = """const BOARD_CHANNELS: usize = 4;
const BOARD_HEIGHT: usize = 16;
const BOARD_WIDTH: usize = 16;
const GLOBAL_DIM: usize = 4;
const ACTION_COUNT: usize = BOARD_HEIGHT * BOARD_WIDTH;"""
        obs_arms = """            "board" => {
                let values = vec![0.0_f32; BOARD_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH];
                write_f32_slice(&values, destination)
            }
            "global" => {
                let values = vec![0.0_f32; GLOBAL_DIM];
                write_f32_slice(&values, destination)
            }
            "action_mask" => write_bool_iter((0..ACTION_COUNT).map(|_| true), destination),"""
        imports = "use ahcrl_env_core::{\n    write_bool_iter, write_f32_slice, ContestEnv, EnvFactory, EnvSpec, StepOutcome, TensorSpec,\n};"

    return render(
        f"""{imports}
use serde::Deserialize;
use serde_json::Value;

// TODO: Keep these constants synchronized with src/ahcrl/contests/__SLUG__/encoder.py.
{consts}

/// Python に提供するコンテスト固有環境の factory。
pub struct __FACTORY__ {{
    config: __ENV__Config,
}}

/// 1問の環境。公式 simulator の状態をここに保持する。
pub struct __ENV__ {{
    _seed: u64,
    // TODO: input: tools::Input, state: tools::State,
}}

/// Python 側から渡すコンテスト固有設定。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct __ENV__Config {{}}

impl EnvFactory for __FACTORY__ {{
    type Env = __ENV__;

    fn from_config(config: Value) -> Result<Self, String> {{
        let config = serde_json::from_value(config).map_err(|error| error.to_string())?;
        Ok(Self {{ config }})
    }}

    fn spec(&self) -> EnvSpec {{
{spec_body}
    }}

    fn create(&self, seed: u64) -> Result<Self::Env, String> {{
        __ENV__::from_seed(seed, &self.config)
    }}
}}

impl __ENV__ {{
    /// seed から公式入力を生成して1問の環境を作る。
    pub fn from_seed(seed: u64, _config: &__ENV__Config) -> Result<Self, String> {{
        // TODO: `tools::gen(seed)` と公式 simulator の `new` を呼び、状態を初期化する。
        Ok(Self {{ _seed: seed }})
    }}
}}

impl ContestEnv for __ENV__ {{
    fn validate_action(&self, action: u32) -> Result<(), String> {{
        if (action as usize) >= ACTION_COUNT {{
            return Err(format!("action {{action}} out of range [0, {{ACTION_COUNT}})"));
        }}
        // TODO: 合法手チェックを実装する。
        Ok(())
    }}

    fn initial_outcome(&self) -> StepOutcome {{
        StepOutcome {{
            reward: 0.0,
            done: false,
            score: 0,
        }}
    }}

    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {{
        self.validate_action(action)?;
        // TODO: 公式 simulator を1ターン進める
        Err("TODO: 公式 simulator を1ターン進める".to_owned())
    }}

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {{
        match name {{
{obs_arms}
            _ => Err(format!("unknown observation: {{name}}")),
        }}
    }}

    fn write_metric(&self, name: &str, _destination: &mut [u8]) -> Result<(), String> {{
        Err(format!("unknown metric: {{name}}"))
    }}
}}

#[cfg(test)]
mod tests {{
    use super::*;

    #[test]
    fn spec_and_initial_observations_match_declared_sizes() {{
        let factory = __FACTORY__::from_config(Value::Object(Default::default())).unwrap();
        let spec = factory.spec();
        spec.validate().unwrap();
        let env = factory.create(0).unwrap();
        for tensor in &spec.observations {{
            let mut buffer = vec![0_u8; tensor.bytes_per_env().unwrap()];
            env.write_observation(&tensor.name, &mut buffer).unwrap();
        }}
    }}
}}
""",
        slug=slug,
        directory=directory,
    )


def _export_script_template(slug: str, directory: str, template: str, interactive: bool) -> str:
    if template == "set":
        obs_cpp = """constexpr int NUM_TOKENS = 16;
constexpr int TOKEN_DIM = 8;
constexpr int GLOBAL_DIM = 4;
constexpr int ACTION_COUNT = NUM_TOKENS + 1;"""
        encode_cpp = """    std::vector<float> tokens = std::vector<float>(NUM_TOKENS * TOKEN_DIM, 0.0f);
    std::vector<float> global_feat = std::vector<float>(GLOBAL_DIM, 0.0f);
    std::vector<uint8_t> mask = std::vector<uint8_t>(ACTION_COUNT, 1);

    void encode() {
        // TODO: Fill tokens, global_feat, and mask identically to rl-tools/src/lib.rs.
    }

    torch::Tensor forward(torch::jit::Module& model) {
        auto t = ahcrl_rt::as_tensor(tokens, {1, NUM_TOKENS, TOKEN_DIM}, torch::kFloat32);
        if constexpr (GLOBAL_DIM > 0) {
            auto g = ahcrl_rt::as_tensor(global_feat, {1, GLOBAL_DIM}, torch::kFloat32);
            return model.forward({t, g}).toTensor();
        }
        return model.forward({t}).toTensor();
    }"""
    elif template == "mlp":
        obs_cpp = """constexpr int OBS_DIM = 32;
constexpr int ACTION_COUNT = 8;"""
        encode_cpp = """    std::vector<float> obs = std::vector<float>(OBS_DIM, 0.0f);
    std::vector<uint8_t> mask = std::vector<uint8_t>(ACTION_COUNT, 1);

    void encode() {
        // TODO: Fill obs and mask identically to rl-tools/src/lib.rs.
    }

    torch::Tensor forward(torch::jit::Module& model) {
        auto x = ahcrl_rt::as_tensor(obs, {1, OBS_DIM}, torch::kFloat32);
        return model.forward({x}).toTensor();
    }"""
    else:
        obs_cpp = """constexpr int BOARD_CHANNELS = 4;
constexpr int BOARD_HEIGHT = 16;
constexpr int BOARD_WIDTH = 16;
constexpr int GLOBAL_DIM = 4;
constexpr int ACTION_COUNT = BOARD_HEIGHT * BOARD_WIDTH;"""
        encode_cpp = """    std::vector<float> board = std::vector<float>(BOARD_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH, 0.0f);
    std::vector<float> global_feat = std::vector<float>(GLOBAL_DIM, 0.0f);
    std::vector<uint8_t> mask = std::vector<uint8_t>(ACTION_COUNT, 1);

    void encode() {
        // TODO: Fill board, global_feat, and mask identically to rl-tools/src/lib.rs.
    }

    torch::Tensor forward(torch::jit::Module& model) {
        auto b = ahcrl_rt::as_tensor(board, {1, BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH}, torch::kFloat32);
        if constexpr (GLOBAL_DIM > 0) {
            auto g = ahcrl_rt::as_tensor(global_feat, {1, GLOBAL_DIM}, torch::kFloat32);
            return model.forward({b, g}).toTensor();
        }
        return model.forward({b}).toTensor();
    }"""

    if interactive:
        main_body = """int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    torch::NoGradGuard guard;

    auto model = ahcrl_rt::load_model(MODEL_DATA);
    std::mt19937 rng(SEED);
    State state;
    if (!state.read_input()) return 0;

    for (int turn = 0; turn < MAX_TURNS && !state.done(); ++turn) {
        state.encode();
        auto logits = state.forward(model);
        int action = ahcrl_rt::select_action(logits, state.mask.data(), ACTION_COUNT, TEMPERATURE, rng);
        if (action < 0) break;
        state.emit_and_read_response(action);
    }
    return 0;
}"""
        state_extra = """    void emit_and_read_response(int action) {
        // TODO: Print the action with `<< '\\n' << std::flush` and read judge feedback.
        (void)action;
    }"""
    else:
        main_body = """int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    at::set_num_threads(1);
    at::set_num_interop_threads(1);
    torch::NoGradGuard guard;

    ahcrl_rt::Timer timer;
    auto model = ahcrl_rt::load_model(MODEL_DATA);
    std::mt19937 rng(SEED);
    State initial;
    if (!initial.read_input()) return 0;

    State best = initial;
    bool has_best = false;
    for (int trial = 0; trial < MAX_TRIALS; ++trial) {
        if (has_best && timer.elapsed_sec() >= TIME_BUDGET_SEC) break;
        State state = initial;
        double temp = (trial == 0 && GREEDY_FIRST) ? 0.0 : TEMPERATURE;
        bool timed_out = false;
        for (int turn = 0; turn < MAX_TURNS && !state.done(); ++turn) {
            if (has_best && timer.elapsed_sec() >= TIME_BUDGET_SEC) {
                timed_out = true;
                break;
            }
            state.encode();
            auto logits = state.forward(model);
            int action = ahcrl_rt::select_action(logits, state.mask.data(), ACTION_COUNT, temp, rng);
            if (action < 0) break;
            state.apply(action);
        }
        if (timed_out) break;
        if (!has_best || state.is_better_than(best)) {
            best = std::move(state);
            has_best = true;
        }
        if (TEMPERATURE <= 0.0) break;
    }
    best.print_output();
    return 0;
}"""
        state_extra = """    void apply(int action) {
        // TODO: Update state and record action identically to rl-tools/src/lib.rs.
        (void)action;
    }
    long long score() const {
        // TODO: Compute exact contest score (used for Best-of-N selection).
        return 0;
    }
    bool is_better_than(const State& other) const {
        return score() > other.score();  // Flip to < for minimization problems.
    }
    void print_output() const {
        // TODO: Print recorded actions to stdout.
    }"""

    return render(
        f'''"""Export __UPPER_SLUG__ policy as a self-contained Q4/FP32 LibTorch C++ submission."""
# ruff: noqa: E501

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from ahcrl.contests.__SLUG__.encoder import MASK_KEY, OBS_KEYS, example_inputs
from ahcrl.contests.__SLUG__.model import build_model
from ahcrl.envs import RustVecEnv, cargo_server_command
from ahcrl.export import (
    ATCODER_SOURCE_LIMIT_BYTES,
    check_score_parity,
    export_q4_torchscript,
    export_torchscript,
    find_latest_checkpoint,
    load_policy_from_checkpoint,
    quantize_policy_q4,
    render_submission,
    run_preflight,
)

ROOT = Path(__file__).resolve().parents[3]
CONTEST_DIR = ROOT / "contests" / "__DIRECTORY__"
ARTIFACT_DIR = CONTEST_DIR / "artifacts" / "ppo"
DEFAULT_OUTPUT = CONTEST_DIR / "eval" / "main.cpp"
DEFAULT_BINARY = CONTEST_DIR / "eval" / "a.out"
RL_TOOLS_MANIFEST = CONTEST_DIR / "rl-tools" / "Cargo.toml"
BUILD_SCRIPT = ROOT / "scripts" / "build_cpp.sh"

CPP_TEMPLATE = r"""// Generated __UPPER_SLUG__ LibTorch C++ submission.
#include <ATen/Parallel.h>
#include <torch/csrc/jit/passes/freeze_module.h>
#include <torch/script.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

@AHCRL_RUNTIME@

namespace {{
{obs_cpp}
constexpr int MAX_TURNS = @MAX_TURNS@;
constexpr int MAX_TRIALS = @MAX_TRIALS@;
constexpr bool GREEDY_FIRST = true;
constexpr double TEMPERATURE = @TEMPERATURE@;
constexpr double TIME_BUDGET_SEC = @TIME_BUDGET_SEC@;
constexpr uint32_t SEED = @SEED@u;

const std::string MODEL_DATA =
@MODEL_DATA@
;

struct State {{
{encode_cpp}

    bool read_input() {{
        // TODO: Read problem input from std::cin.
        return false;
    }}
    bool done() const {{
        // TODO: Return true when episode is finished.
        return true;
    }}
{state_extra}
}};

}}  // namespace

{main_body}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--latest", action="store_true", help="prefer checkpoint_latest.pt over best")
    parser.add_argument("--fp32", action="store_true", help="embed FP32 TorchScript instead of Q4")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--max-trials", type=int, default=1)
    parser.add_argument("--time-budget", type=float, default=1.7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preflight", action="store_true", help="check size & CPU speed before training")
    parser.add_argument("--compile", action="store_true", help="compile output C++ via scripts/build_cpp.sh")
    parser.add_argument("--check-parity", action="store_true", help="compare RustVecEnv vs C++ on seeds 0..2")
    args = parser.parse_args()

    if args.preflight and args.checkpoint is None:
        policy = build_model({{}}).policy.eval()
        report = run_preflight(policy, example_inputs(), expected_turns=args.max_turns)
        print(report.format_summary(expected_turns=args.max_turns))
        return

    checkpoint = args.checkpoint or find_latest_checkpoint(ARTIFACT_DIR, prefer_best=not args.latest)
    policy, _config = load_policy_from_checkpoint(checkpoint, build_model)
    inputs = example_inputs()
    if args.preflight:
        report = run_preflight(policy, inputs, expected_turns=args.max_turns)
        print(report.format_summary(expected_turns=args.max_turns))

    model_bytes = (
        export_torchscript(policy, inputs) if args.fp32 else export_q4_torchscript(policy, inputs)
    )
    source = render_submission(
        CPP_TEMPLATE,
        model_bytes,
        {{
            "MAX_TURNS": str(args.max_turns),
            "MAX_TRIALS": str(args.max_trials),
            "TEMPERATURE": repr(args.temperature),
            "TIME_BUDGET_SEC": repr(args.time_budget),
            "SEED": str(args.seed),
        }},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source, encoding="utf-8")
    cpp_bytes = len(source.encode("utf-8"))
    pct = 100.0 * cpp_bytes / ATCODER_SOURCE_LIMIT_BYTES
    print(f"checkpoint={{checkpoint}}")
    print(f"model_bytes={{len(model_bytes):,}} cpp_bytes={{cpp_bytes:,}} ({{pct:.1f}}% of 512KiB)")
    print(f"output={{args.output}}")

    if args.compile or args.check_parity:
        subprocess.run([str(BUILD_SCRIPT), str(args.output), str(DEFAULT_BINARY)], check=True)
        print(f"compiled={{DEFAULT_BINARY}}")

    if args.check_parity:
        def make_env(num_envs: int, seed_start: int, seed_stride: int) -> RustVecEnv:
            return RustVecEnv(
                cargo_server_command(RL_TOOLS_MANIFEST),
                num_envs,
                seed_start=seed_start,
                seed_stride=seed_stride,
                cwd=ROOT,
            )

        parity_policy = policy if args.fp32 else quantize_policy_q4(policy)
        parity = check_score_parity(
            policy=parity_policy,
            make_env=make_env,
            obs_keys=OBS_KEYS,
            mask_key=MASK_KEY,
            cpp_binary=DEFAULT_BINARY,
            tools_dir=CONTEST_DIR / "tools",
            interactive={interactive!r},
        )
        print(parity.format_report())
        if not parity.all_match:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
''',
        slug=slug,
        directory=directory,
    )


def _pahcer_config_template(slug: str, directory: str, interactive: bool) -> str:
    if interactive:
        test_steps = """[[test.test_steps]]
program = "../tools/target/release/tester"
args = ["./a.out"]
stdin = "../tools/in/{SEED04}.txt"
stdout = "../tools/out/{SEED04}.txt"
stderr = "../tools/err/{SEED04}.txt"
measure_time = true
"""
    else:
        test_steps = """[[test.test_steps]]
program = "./a.out"
stdin = "../tools/in/{SEED04}.txt"
stdout = "../tools/out/{SEED04}.txt"
stderr = "../tools/err/{SEED04}.txt"
measure_time = true

[[test.test_steps]]
program = "./target/release/vis"
args = ["./in/{SEED04}.txt", "./out/{SEED04}.txt"]
current_dir = "../tools"
measure_time = false
"""
    return render(
        f"""[general]
version = "0.3.1"

[problem]
problem_name = "__SLUG__"
objective = "Max"
score_regex = '(?m)^\\s*Score\\s*=\\s*(?P<score>-?\\d+)\\s*$'

[test]
start_seed = 0
end_seed = 100
threads = 0
out_dir = "./pahcer"

[[test.compile_steps]]
program = "cargo"
args = ["build", "--release", "--manifest-path", "../tools/Cargo.toml"]

[[test.compile_steps]]
program = "../../../scripts/build_cpp.sh"
args = ["main.cpp", "a.out"]

{test_steps}""",
        slug=slug,
        directory=directory,
    )


def starter_files(
    slug: str,
    directory: str,
    *,
    template: str = "grid",
    interactive: bool = False,
) -> dict[str, str]:
    if template not in VALID_TEMPLATES:
        raise ValueError(f"template must be one of {VALID_TEMPLATES}, got {template!r}")
    default_channels = 128 if template == "mlp" else 64
    default_blocks = 2 if template in ("set", "mlp") else 4
    files = {
        f"contests/{directory}/AGENTS.md": f"""# {slug.upper()}

問題文とコンテスト固有の制約を確認してから実装する。
""",
        f"contests/{directory}/README.md": render(
            """# __UPPER_SLUG__

短期AHC (4h) 向け作業ディレクトリ。

- コンテスト: https://atcoder.jp/contests/__SLUG__
- 問題文: [problem_ja.md](problem_ja.md) / [problem_en.md](problem_en.md)
- 公式tools: `tools/`（取得後は原則編集しない）
- Rust RL環境: `rl-tools/`（`ahcrl-env-core` protocolを実装する）
- PPO設定: `configs/`（`ppo_smoke.toml` / `ppo_fast.toml` / `ppo_train.toml`）
- 提出Export・検証: `scripts/export_submit.py`
- Pahcer設定: `eval/pahcer_config.toml`

## 4h 実行チェックリスト

1. 公式tools取得 & ビルド & seed 0..99生成:
   ```bash
   make contest-tools __SLUG__ TOOLS_URL="https://..."
   ```
2. `rl-tools/src/lib.rs` に公式 simulator・行動・観測・報酬を実装し、`make contest-fast CONTEST=__DIRECTORY__` を通す。
3. `src/ahcrl/contests/__SLUG__/encoder.py` と `model.py` の次元を合わせ、学習前にサイズとCPU速度を検査:
   ```bash
   uv run python contests/__DIRECTORY__/scripts/export_submit.py --preflight --max-turns 100
   ```
4. Smoke 学習で全パイプライン疎通を確認:
   ```bash
   uv run python -m ahcrl.contests.__SLUG__.train_ppo --config contests/__DIRECTORY__/configs/ppo_smoke.toml
   ```
5. `scripts/export_submit.py` 内の C++ `State`（入出力・遷移・観測）を実装し、Rust↔C++ パリティ確認:
   ```bash
   uv run python contests/__DIRECTORY__/scripts/export_submit.py --compile --check-parity
   ```
6. 本番学習 (`ppo_fast.toml` -> `ppo_train.toml`) を回しつつ、`cd contests/__DIRECTORY__/eval && pahcer run` で100ケース評価＆提出。

## 公式toolsとの境界

`tools/` は公式スナップショットであり、状態遷移・採点・入力生成の再実装先ではない。RL環境は `rl-tools/` に置く。
公式状態の非公開フィールドを読む必要があるときだけ、`tools/src/rl_bridge.rs` と `tools/src/lib.rs` の `pub mod rl_bridge;` を追加してよい。bridge は読み取り専用のviewだけを公開し、状態遷移は必ず公式の `apply` / `step` を呼ぶ。
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/problem_ja.md": "# 問題文（日本語）\n\nTODO: AtCoderの問題文を保存する。\n",
        f"contests/{directory}/problem_en.md": "# Problem Statement (English)\n\nTODO: AtCoder の英語問題文を保存する。\n",
        f"contests/{directory}/configs/ppo_smoke.toml": render(
            """[training]
env_workers = 0
num_envs = 4
total_steps = 512
rollout_steps = 32
seed_start = 0
seed_stride = 1
device = "cpu"
compile = false
amp_bf16 = false
optimizer = "modula"
weight_decay = 0.0
modula_momentum = 0.95
modula_nesterov = false
modula_initialize = true
modula_project = false
modula_diagnostics_interval = 10
artifact_dir = "contests/__DIRECTORY__/artifacts/ppo"
checkpoint_interval_updates = 2

[ppo]
lr = 0.0005
gamma = 0.99
gae_lambda = 0.95
clip = 0.2
epochs = 1
minibatch_size = 64
entropy_coef = 0.001
value_coef = 0.5
max_grad_norm = 0.5
target_kl = 0.03
max_abs_log_ratio = 20.0
proximal_ewma = true
proximal_ewma_com = 256.0
reward_scale = true

[evaluation]
enabled = true
seed_start = 1000000
seed_num = 2
seed_stride = 1
num_envs = 2
temperature = 0.0
interval_updates = 2
objective = "max"

[wandb]
enabled = false
project = "ahcrl-meta-__SLUG__"
name = "__SLUG__-ppo-ewma-smoke-com256"
tags = ["__SLUG__", "ppo-ewma", "ewma", "smoke"]

[model]
channels = 32
blocks = 2
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/configs/ppo_fast.toml": render(
            f"""[training]
env_workers = 0
num_envs = 128
total_steps = 5000000
rollout_steps = 64
seed_start = 0
seed_stride = 1
device = "cuda"
compile = true
amp_bf16 = true
optimizer = "modula"
weight_decay = 0.0
modula_momentum = 0.95
modula_nesterov = false
modula_initialize = true
modula_project = false
modula_diagnostics_interval = 50
artifact_dir = "contests/__DIRECTORY__/artifacts/ppo"
checkpoint_interval_updates = 20

[ppo]
lr = 0.0005
gamma = 0.99
gae_lambda = 0.95
clip = 0.2
epochs = 1
minibatch_size = 1024
entropy_coef = 0.001
value_coef = 0.5
max_grad_norm = 0.5
target_kl = 0.03
max_abs_log_ratio = 20.0
proximal_ewma = true
proximal_ewma_com = 256.0
reward_scale = true

[evaluation]
enabled = true
seed_start = 1000000
seed_num = 16
seed_stride = 1
num_envs = 16
temperature = 0.0
interval_updates = 20
objective = "max"

[wandb]
enabled = true
project = "ahcrl-meta-__SLUG__"
name = "__SLUG__-ppo-ewma-fast-com256"
tags = ["__SLUG__", "ppo-ewma", "ewma", "modula", "fast"]

[model]
channels = {default_channels}
blocks = {default_blocks}
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/configs/ppo_train.toml": render(
            f"""[training]
env_workers = 0
num_envs = 256
total_steps = 30000000
rollout_steps = 128
seed_start = 0
seed_stride = 1
device = "cuda"
compile = true
amp_bf16 = true
optimizer = "modula"
weight_decay = 0.0
modula_momentum = 0.95
modula_nesterov = false
modula_initialize = true
modula_project = false
modula_diagnostics_interval = 100
artifact_dir = "contests/__DIRECTORY__/artifacts/ppo"
checkpoint_interval_updates = 40

[ppo]
lr = 0.0005
gamma = 0.99
gae_lambda = 0.95
clip = 0.2
epochs = 1
minibatch_size = 2048
entropy_coef = 0.001
value_coef = 0.5
max_grad_norm = 0.5
target_kl = 0.03
max_abs_log_ratio = 20.0
proximal_ewma = true
proximal_ewma_com = 256.0
reward_scale = true

[evaluation]
enabled = true
seed_start = 1000000
seed_num = 32
seed_stride = 1
num_envs = 32
temperature = 0.0
interval_updates = 40
objective = "max"

[wandb]
enabled = true
project = "ahcrl-meta-__SLUG__"
name = "__SLUG__-ppo-ewma-com256"
tags = ["__SLUG__", "ppo-ewma", "ewma", "modula"]

[model]
channels = {default_channels}
blocks = {default_blocks}
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/eval/.gitignore": "a.out\npahcer/\n",
        f"contests/{directory}/eval/main.cpp": """// Generated TorchScript submission will replace this file.
#include <iostream>

int main() {
    // Empty output is a valid pipeline smoke test; run scripts/export_submit.py to generate solver.
    return 0;
}
""",
        f"contests/{directory}/eval/pahcer_config.toml": _pahcer_config_template(
            slug, directory, interactive
        ),
        f"src/ahcrl/contests/{slug}/__init__.py": "",
        f"src/ahcrl/contests/{slug}/encoder.py": _encoder_template(template),
        f"src/ahcrl/contests/{slug}/model.py": _model_template(template),
        f"src/ahcrl/contests/{slug}/train_ppo.py": _train_ppo_template(slug, directory, template),
        f"contests/{directory}/scripts/README.md": """# Scripts

`export_submit.py` は共通の `ahcrl.export`（Q4+TorchScript・プリフライト検査・パリティ検証）を使う。

```bash
# 学習前サイズ＆CPU速度チェック
uv run python scripts/export_submit.py --preflight --max-turns 100

# Export + C++ビルド + Rust↔C++パリティ確認
uv run python scripts/export_submit.py --compile --check-parity
```
""",
        f"contests/{directory}/scripts/export_submit.py": _export_script_template(
            slug, directory, template, interactive
        ),
        f"contests/{directory}/rl-tools/Cargo.toml": render(
            """[package]
name = "__SLUG__-rl-tools"
version = "0.1.0"
edition = "2021"

[dependencies]
ahcrl-env-core = { path = "../../../crates/ahcrl-env-core" }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
tools = { path = "../tools" }

[profile.dev]
overflow-checks = false

[profile.test]
overflow-checks = false
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/rl-tools/src/lib.rs": _rust_env_template(slug, directory, template),
        f"contests/{directory}/rl-tools/src/bin/rl_env.rs": render(
            """use __SLUG___rl_tools::__FACTORY__;

fn main() {
    ahcrl_env_core::server_main::<__FACTORY__>();
}
""",
            slug=slug,
            directory=directory,
        ),
        f"contests/{directory}/rust-toolchain.toml": """[toolchain]
channel = "stable"
profile = "minimal"
""",
        f"contests/{directory}/rl-tools/IMPLEMENTATION.md": """# RL環境の実装順

`rl-tools/src/lib.rs` は「公式toolsをRL用プロトコルへ接続する層」である。公式の状態遷移・入力生成・採点をコピーして実装しない。

1. 公式toolsで `Input`、入力生成関数、状態型、状態遷移関数（`apply` / `step` など）、採点関数を探す。
2. `AhcXXXEnv::from_seed` で公式 generator から `Input` を作り、公式状態型を初期化する。固定入力で検証したい場合は `new(input)` も追加する。
3. 行動を `u32` の連番に割り当て、`validate_action` で範囲と合法性を確認する。action mask は `action_mask: U8[action_count]` にする。
4. `step` は公式の状態遷移を一度だけ呼び、直前・直後の公式 score/cost から reward を作る。終了条件も公式のターン数・完了判定に合わせる。
5. 特徴量エンジニアリングは極力 PyTorch 側 (`model.py`) に寄せ、Rust ↔ C++ 間の観測は最小限の生状態にする。書き込みは `write_u8_slice` / `write_bool_iter` / `write_f32_slice` / `write_f16_slice` を使う。
6. 複数 observation が同じ中間特徴を使う場合は、`prepare_observation(&mut self)` で1回だけ計算してcacheする。
7. 少数seedの軌跡について、RL環境の最終scoreと公式 scorer のscoreが一致するテストを書く。

## 公式toolsをどこまで編集してよいか

原則は無編集。状態の必要な値が private で読めない場合だけ、次の最小差分を入れる。

```rust
// tools/src/lib.rs
pub mod rl_bridge;
```

```rust
// tools/src/rl_bridge.rs
// 公式Stateの private field を借用で公開する StateView と state_view を置く。
// 状態変更用の関数は追加しない。
```
""",
    }
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "contest", help="AtCoder contest ID, for example ahc076 or c-league2026-2-open"
    )
    parser.add_argument(
        "--tools-url",
        default=None,
        help="explicit official tools zip URL; tools are not downloaded by default",
    )
    parser.add_argument(
        "--template",
        choices=VALID_TEMPLATES,
        default="grid",
        help="starter NN/observation template: grid (ConvNeXt), set (Transformer), or mlp",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="configure pahcer and C++ export template for an interactive problem (tester)",
    )
    parser.add_argument(
        "--setup-tools",
        action="store_true",
        help="build official tools in release mode and generate seeds 0..99 after download",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        slug, directory = normalize_contest(args.contest)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    contest_root = ROOT / "contests" / directory
    package_root = ROOT / "src" / "ahcrl" / "contests" / slug
    created: list[Path] = []

    for relative_path, content in starter_files(
        slug, directory, template=args.template, interactive=args.interactive
    ).items():
        write_if_missing(ROOT / relative_path, content, created)

    for path in (
        contest_root / "tools",
        contest_root / "tools" / "in",
        contest_root / "tools" / "out",
        contest_root / "tools" / "err",
        contest_root / "artifacts" / "ppo",
        contest_root / "eval" / "pahcer",
        package_root,
    ):
        path.mkdir(parents=True, exist_ok=True)

    tools_url = args.tools_url
    tools_manifest = contest_root / "tools" / "Cargo.toml"
    if tools_manifest.exists():
        print(f"official tools: already present at {contest_root / 'tools'}")
    elif tools_url is None:
        print(
            f"official tools: not downloaded; place the official snapshot in "
            f"{contest_root / 'tools'} or pass --tools-url URL"
        )
    else:
        try:
            download_tools(tools_url, contest_root)
            print(f"official tools: downloaded from {tools_url}")
        except (OSError, RuntimeError, urllib.error.URLError, zipfile.BadZipFile) as error:
            print(f"official tools: download failed: {error}", file=sys.stderr)
            print(f"  URL: {tools_url}", file=sys.stderr)
            print(f"  destination: {contest_root / 'tools'}", file=sys.stderr)

    if args.setup_tools and tools_manifest.exists():
        setup_official_tools(contest_root)
        print(f"official tools: built and generated inputs under {contest_root / 'tools' / 'in'}")

    print(f"initialized: {contest_root} (template={args.template}, interactive={args.interactive})")
    if created:
        print(f"created files: {len(created)}")
    else:
        print("created files: 0 (existing files were preserved)")
    if not args.setup_tools:
        print(f"next: make contest-tools {slug} TOOLS_URL=<official_tools_zip_url>")
    print(f"next: make contest-fast CONTEST={directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
