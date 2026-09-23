use ahcrl_env_core::{ContestEnv, EnvFactory, EnvSpec, StepOutcome};
use serde::Deserialize;
use serde_json::Value;

/// Python に提供するコンテスト固有環境の factory。
pub struct Ahc058Factory {
    config: Ahc058EnvConfig,
}

/// 1問の環境。公式 simulator の状態をここに保持する。
pub struct Ahc058Env {
    _seed: u64,
}

/// Python 側から渡すコンテスト固有設定。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc058EnvConfig {}

impl EnvFactory for Ahc058Factory {
    type Env = Ahc058Env;

    fn from_config(config: Value) -> Result<Self, String> {
        // TODO: 設定項目を追加したら、ここで deserialize と検証を行う。
        let config = serde_json::from_value(config).map_err(|error| error.to_string())?;
        Ok(Self { config })
    }

    fn spec(&self) -> EnvSpec {
        // TODO: Python と共有する observation / metric の TensorSpec を返す。
        panic!("TODO: コンテスト環境の仕様を定義する")
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        Ahc058Env::from_seed(seed, &self.config)
    }
}

impl Ahc058Env {
    /// seed から公式入力を生成して1問の環境を作る。
    pub fn from_seed(seed: u64, _config: &Ahc058EnvConfig) -> Result<Self, String> {
        // TODO: `tools::gen(seed)` と公式 simulator の `new` を呼び、状態を初期化する。
        Ok(Self { _seed: seed })
    }
}

impl ContestEnv for Ahc058Env {
    fn validate_action(&self, _action: u32) -> Result<(), String> {
        Err("TODO: コンテストの action を検証する".to_owned())
    }

    fn initial_outcome(&self) -> StepOutcome {
        StepOutcome {
            reward: 0.0,
            done: false,
            score: 0,
        }
    }

    fn step(&mut self, _action: u32) -> Result<StepOutcome, String> {
        Err("TODO: 公式 simulator を1ターン進める".to_owned())
    }

    fn write_observation(&self, _name: &str, _destination: &mut [u8]) -> Result<(), String> {
        Err("TODO: 観測 tensor を書き込む".to_owned())
    }

    fn write_metric(&self, _name: &str, _destination: &mut [u8]) -> Result<(), String> {
        Err("TODO: metric tensor を書き込む".to_owned())
    }
}
