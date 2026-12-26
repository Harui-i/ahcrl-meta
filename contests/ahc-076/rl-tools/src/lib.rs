use ahcrl_env_core::{
    write_bool_iter, write_f32_slice, ContestEnv, EnvFactory, EnvSpec, StepOutcome, TensorSpec,
};
use serde::Deserialize;
use serde_json::Value;

// TODO: Keep these constants synchronized with src/ahcrl/contests/ahc076/encoder.py.
const BOARD_CHANNELS: usize = 4;
const BOARD_HEIGHT: usize = 16;
const BOARD_WIDTH: usize = 16;
const GLOBAL_DIM: usize = 4;
const ACTION_COUNT: usize = BOARD_HEIGHT * BOARD_WIDTH;

/// Python に提供するコンテスト固有環境の factory。
pub struct Ahc076Factory {
    config: Ahc076EnvConfig,
}

/// 1問の環境。公式 simulator の状態をここに保持する。
pub struct Ahc076Env {
    _seed: u64,
    // TODO: input: tools::Input, state: tools::State,
}

/// Python 側から渡すコンテスト固有設定。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc076EnvConfig {}

impl EnvFactory for Ahc076Factory {
    type Env = Ahc076Env;

    fn from_config(config: Value) -> Result<Self, String> {
        let config = serde_json::from_value(config).map_err(|error| error.to_string())?;
        Ok(Self { config })
    }

    fn spec(&self) -> EnvSpec {
        EnvSpec::new(
            vec![
                TensorSpec::f32("board", [BOARD_CHANNELS, BOARD_HEIGHT, BOARD_WIDTH]),
                TensorSpec::f32("global", [GLOBAL_DIM]),
                TensorSpec::u8("action_mask", [ACTION_COUNT]),
            ],
            Vec::new(),
        )
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        Ahc076Env::from_seed(seed, &self.config)
    }
}

impl Ahc076Env {
    /// seed から公式入力を生成して1問の環境を作る。
    pub fn from_seed(seed: u64, _config: &Ahc076EnvConfig) -> Result<Self, String> {
        // TODO: `tools::gen(seed)` と公式 simulator の `new` を呼び、状態を初期化する。
        Ok(Self { _seed: seed })
    }
}

impl ContestEnv for Ahc076Env {
    fn validate_action(&self, action: u32) -> Result<(), String> {
        if (action as usize) >= ACTION_COUNT {
            return Err(format!("action {action} out of range [0, {ACTION_COUNT})"));
        }
        // TODO: 合法手チェックを実装する。
        Ok(())
    }

    fn initial_outcome(&self) -> StepOutcome {
        StepOutcome {
            reward: 0.0,
            done: false,
            score: 0,
        }
    }

    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
        self.validate_action(action)?;
        // TODO: 公式 simulator を1ターン進める
        Err("TODO: 公式 simulator を1ターン進める".to_owned())
    }

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "board" => {
                let values = vec![0.0_f32; BOARD_CHANNELS * BOARD_HEIGHT * BOARD_WIDTH];
                write_f32_slice(&values, destination)
            }
            "global" => {
                let values = vec![0.0_f32; GLOBAL_DIM];
                write_f32_slice(&values, destination)
            }
            "action_mask" => write_bool_iter((0..ACTION_COUNT).map(|_| true), destination),
            _ => Err(format!("unknown observation: {name}")),
        }
    }

    fn write_metric(&self, name: &str, _destination: &mut [u8]) -> Result<(), String> {
        Err(format!("unknown metric: {name}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_and_initial_observations_match_declared_sizes() {
        let factory = Ahc076Factory::from_config(Value::Object(Default::default())).unwrap();
        let spec = factory.spec();
        spec.validate().unwrap();
        let env = factory.create(0).unwrap();
        for tensor in &spec.observations {
            let mut buffer = vec![0_u8; tensor.bytes_per_env().unwrap()];
            env.write_observation(&tensor.name, &mut buffer).unwrap();
        }
    }
}
