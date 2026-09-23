use ahcrl_env_core::{ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome, TensorSpec};
use serde::Deserialize;
use serde_json::Value;

const N: usize = 30;
const DIRECTION_ACTION_COUNT: usize = 4 * N;
const TERMINATE_ACTION: u32 = DIRECTION_ACTION_COUNT as u32;
const ACTION_COUNT: usize = DIRECTION_ACTION_COUNT + 1;
const MAX_STEPS: usize = N * N;

/// Python に提供するコンテスト固有環境の factory。
pub struct CLeague20262OpenFactory {
    config: CLeague20262OpenEnvConfig,
}

/// 1問の環境。状態遷移と採点は公式 tools の型をそのまま使う。
pub struct CLeague20262OpenEnv {
    input: tools::Input,
    state: tools::State,
    steps: usize,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct CLeague20262OpenEnvConfig {}

impl EnvFactory for CLeague20262OpenFactory {
    type Env = CLeague20262OpenEnv;

    fn from_config(config: Value) -> Result<Self, String> {
        let config = serde_json::from_value(config).map_err(|error| error.to_string())?;
        Ok(Self { config })
    }

    fn spec(&self) -> EnvSpec {
        EnvSpec {
            protocol_version: ahcrl_env_core::PROTOCOL_VERSION,
            observations: vec![
                TensorSpec {
                    name: "target".to_owned(),
                    dtype: DType::U8,
                    shape: vec![N, N],
                },
                TensorSpec {
                    name: "occupied".to_owned(),
                    dtype: DType::U8,
                    shape: vec![N, N],
                },
                TensorSpec {
                    name: "action_mask".to_owned(),
                    dtype: DType::U8,
                    shape: vec![ACTION_COUNT],
                },
            ],
            metrics: Vec::new(),
        }
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        CLeague20262OpenEnv::from_seed(seed, &self.config)
    }
}

impl CLeague20262OpenEnv {
    pub fn from_seed(seed: u64, _config: &CLeague20262OpenEnvConfig) -> Result<Self, String> {
        let input = tools::generate(seed, &tools::GenOption::default());
        let state = tools::State::new(&input);
        Ok(Self {
            input,
            state,
            steps: 0,
        })
    }

    fn operation(action: u32) -> Result<tools::Operation, String> {
        let action = usize::try_from(action).map_err(|_| "action is out of range".to_owned())?;
        if action >= DIRECTION_ACTION_COUNT {
            return Err(format!("action must be less than {DIRECTION_ACTION_COUNT}"));
        }
        Ok(tools::Operation {
            d: action / N,
            k: action % N,
        })
    }

    fn entrance_empty(&self, operation: tools::Operation) -> bool {
        match operation.d {
            0 => !self.state.occupied[operation.k][0],
            1 => !self.state.occupied[operation.k][N - 1],
            2 => !self.state.occupied[0][operation.k],
            3 => !self.state.occupied[N - 1][operation.k],
            _ => false,
        }
    }

    fn has_legal_action(&self) -> bool {
        (0..DIRECTION_ACTION_COUNT).any(|action| {
            Self::operation(action as u32)
                .map(|operation| self.entrance_empty(operation))
                .unwrap_or(false)
        })
    }

    fn write_u8(values: impl Iterator<Item = bool>, destination: &mut [u8]) -> Result<(), String> {
        let values: Vec<u8> = values.map(u8::from).collect();
        if destination.len() != values.len() {
            return Err(format!(
                "expected {} bytes, got {}",
                values.len(),
                destination.len()
            ));
        }
        destination.copy_from_slice(&values);
        Ok(())
    }
}

impl ContestEnv for CLeague20262OpenEnv {
    fn validate_action(&self, action: u32) -> Result<(), String> {
        if action == TERMINATE_ACTION {
            return Ok(());
        }
        let operation = Self::operation(action)?;
        if !self.entrance_empty(operation) {
            return Err("the selected entrance is occupied".to_owned());
        }
        Ok(())
    }

    fn initial_outcome(&self) -> StepOutcome {
        StepOutcome {
            reward: 0.0,
            done: false,
            score: self.state.score(&self.input),
        }
    }

    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
        self.validate_action(action)?;
        let before = self.state.score(&self.input);
        if action == TERMINATE_ACTION {
            return Ok(StepOutcome {
                reward: 0.0,
                done: true,
                score: before,
            });
        }
        self.state.apply(Self::operation(action)?)?;
        self.steps += 1;
        let score = self.state.score(&self.input);
        Ok(StepOutcome {
            reward: (score - before) as f32,
            done: self.steps >= MAX_STEPS || !self.has_legal_action(),
            score,
        })
    }

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "target" => Self::write_u8(self.input.target.iter().flatten().copied(), destination),
            "occupied" => {
                Self::write_u8(self.state.occupied.iter().flatten().copied(), destination)
            }
            "action_mask" => Self::write_u8(
                (0..ACTION_COUNT).map(|action| {
                    if action as u32 == TERMINATE_ACTION {
                        return true;
                    }
                    Self::operation(action as u32)
                        .map(|operation| self.entrance_empty(operation))
                        .unwrap_or(false)
                }),
                destination,
            ),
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
    fn terminate_action_finishes_without_changing_score() {
        let mut env = CLeague20262OpenEnv::from_seed(0, &Default::default()).unwrap();
        let initial_score = env.initial_outcome().score;
        let outcome = env.step(TERMINATE_ACTION).unwrap();
        assert!(outcome.done);
        assert_eq!(outcome.reward, 0.0);
        assert_eq!(outcome.score, initial_score);
    }

    #[test]
    fn terminate_action_is_always_masked_in() {
        let env = CLeague20262OpenEnv::from_seed(0, &Default::default()).unwrap();
        let mut mask = vec![0_u8; ACTION_COUNT];
        env.write_observation("action_mask", &mut mask).unwrap();
        assert_eq!(mask[TERMINATE_ACTION as usize], 1);
    }
}
