use ahcrl_env_core::{ContestEnv, EnvFactory, EnvSpec, StepOutcome};
use serde::Deserialize;
use serde_json::Value;

/// Python に提供するコンテスト固有環境の factory。
pub struct CLeague20262OpenFactory {
    config: CLeague20262OpenEnvConfig,
}

/// 1問の環境。公式 simulator の状態をここに保持する。
pub struct CLeague20262OpenEnv {
    _seed: u64,
}

/// Python 側から渡すコンテスト固有設定。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CLeague20262OpenEnvConfig {}

impl EnvFactory for CLeague20262OpenFactory {
    type Env = CLeague20262OpenEnv;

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
        CLeague20262OpenEnv::from_seed(seed, &self.config)
    }
}

impl CLeague20262OpenEnv {
    /// seed から公式入力を生成して1問の環境を作る。
    pub fn from_seed(seed: u64, _config: &CLeague20262OpenEnvConfig) -> Result<Self, String> {
        // TODO: `tools::gen(seed)` と公式 simulator の `new` を呼び、状態を初期化する。
        Ok(Self { _seed: seed })
    }
}

impl ContestEnv for CLeague20262OpenEnv {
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
