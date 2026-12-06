use ahcrl_env_core::{
    write_f32_slice, ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome, TensorSpec,
    PROTOCOL_VERSION,
};
use serde::Deserialize;
use serde_json::Value;
use tools::{gen, Input};

pub const LEVELS: usize = 4;
pub const MACHINES: usize = 10;
pub const UPGRADE_ACTIONS: usize = LEVELS * MACHINES;
pub const ACTION_COUNT: usize = UPGRADE_ACTIONS + 1;
pub const FEATURE_COUNT: usize = 4;
pub const OBS_SIZE: usize = LEVELS * MACHINES * FEATURE_COUNT + 4;
const NOOP: u32 = UPGRADE_ACTIONS as u32;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc058EnvConfig {}

pub struct Ahc058Factory {
    _config: Ahc058EnvConfig,
}

pub struct Ahc058Env {
    input: Input,
    apples: u128,
    counts: [[u128; MACHINES]; LEVELS],
    powers: [[u128; MACHINES]; LEVELS],
    turn: usize,
    done: bool,
}

impl EnvFactory for Ahc058Factory {
    type Env = Ahc058Env;

    fn from_config(config: Value) -> Result<Self, String> {
        let config = serde_json::from_value(config).map_err(|error| error.to_string())?;
        Ok(Self { _config: config })
    }

    fn spec(&self) -> EnvSpec {
        EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations: vec![
                TensorSpec {
                    name: "features".into(),
                    dtype: DType::F32,
                    shape: vec![OBS_SIZE],
                },
                TensorSpec {
                    name: "mask".into(),
                    dtype: DType::U8,
                    shape: vec![ACTION_COUNT],
                },
            ],
            metrics: vec![TensorSpec {
                name: "turn_fraction".into(),
                dtype: DType::F32,
                shape: vec![],
            }],
        }
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        Ok(Ahc058Env::new(gen(seed)))
    }
}

impl Ahc058Env {
    pub fn new(input: Input) -> Self {
        Self {
            apples: input.K as u128,
            input,
            counts: [[1; MACHINES]; LEVELS],
            powers: [[0; MACHINES]; LEVELS],
            turn: 0,
            done: false,
        }
    }

    fn log_apples(&self) -> f64 {
        (self.apples.max(1) as f64).log2()
    }

    fn score(&self) -> i64 {
        (100_000.0 * self.log_apples())
            .round()
            .clamp(0.0, i64::MAX as f64) as i64
    }

    fn mask(&self) -> [u8; ACTION_COUNT] {
        let mut mask = [0; ACTION_COUNT];
        if !self.done {
            mask[NOOP as usize] = 1;
            for level in 0..LEVELS {
                for id in 0..MACHINES {
                    let cost = self.input.C[level][id] as u128 * (self.powers[level][id] + 1);
                    mask[level * MACHINES + id] = u8::from(cost <= self.apples);
                }
            }
        }
        mask
    }

    fn features(&self) -> Vec<f32> {
        let mut values = vec![0.0; OBS_SIZE];
        for level in 0..LEVELS {
            for id in 0..MACHINES {
                let offset = (level * MACHINES + id) * FEATURE_COUNT;
                let next_cost =
                    (self.input.C[level][id] as u128).saturating_mul(self.powers[level][id] + 1);
                values[offset] = ((next_cost.max(1) as f64).log10() / 15.0).clamp(0.0, 1.0) as f32;
                values[offset + 1] =
                    (((self.powers[level][id] as f64) + 1.0).log2() / 9.0).clamp(0.0, 1.0) as f32;
                values[offset + 2] =
                    ((self.counts[level][id].max(1) as f64).log10() / 20.0).clamp(0.0, 1.0) as f32;
                values[offset + 3] = if level == 0 {
                    ((self.input.A[id] as f32).log10() / 2.0).clamp(0.0, 1.0)
                } else {
                    0.0
                };
            }
        }
        let production = (0..MACHINES).fold(0_u128, |acc, id| {
            acc.saturating_add(
                (self.input.A[id] as u128)
                    .saturating_mul(self.counts[0][id])
                    .saturating_mul(self.powers[0][id]),
            )
        });
        let base = LEVELS * MACHINES * FEATURE_COUNT;
        values[base] = (self.log_apples() as f32 / 128.0).clamp(0.0, 1.0);
        values[base + 1] = (self.turn as f32 / self.input.T.max(1) as f32).clamp(0.0, 1.0);
        values[base + 2] = (((production as f64) + 1.0).log2() as f32 / 128.0).clamp(0.0, 1.0);
        values[base + 3] = ((self.apples.max(1) as f64).log10() as f32 / 38.0).clamp(0.0, 1.0);
        values
    }
}

impl ContestEnv for Ahc058Env {
    fn validate_action(&self, action: u32) -> Result<(), String> {
        if action as usize >= ACTION_COUNT {
            return Err(format!("action {action} is out of range"));
        }
        if self.mask()[action as usize] == 0 {
            return Err(format!("action {action} is not affordable"));
        }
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
        let before = self.log_apples();
        if action != NOOP {
            let level = action as usize / MACHINES;
            let id = action as usize % MACHINES;
            let cost = self.input.C[level][id] as u128 * (self.powers[level][id] + 1);
            self.apples -= cost;
            self.powers[level][id] += 1;
        }
        for level in 0..LEVELS {
            for id in 0..MACHINES {
                if level == 0 {
                    let produced =
                        self.input.A[id] as u128 * self.counts[level][id] * self.powers[level][id];
                    self.apples = self.apples.saturating_add(produced);
                } else {
                    let produced = self.counts[level][id].saturating_mul(self.powers[level][id]);
                    self.counts[level - 1][id] =
                        self.counts[level - 1][id].saturating_add(produced);
                }
            }
        }
        self.turn += 1;
        self.done = self.turn >= self.input.T;
        let score = if self.done { self.score() } else { 0 };
        Ok(StepOutcome {
            reward: (self.log_apples() - before) as f32,
            done: self.done,
            score,
        })
    }

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "features" => write_f32_slice(&self.features(), destination),
            "mask" => {
                let mask = self.mask();
                if destination.len() != mask.len() {
                    return Err("mask destination has wrong length".into());
                }
                destination.copy_from_slice(&mask);
                Ok(())
            }
            _ => Err(format!("unknown observation {name}")),
        }
    }

    fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "turn_fraction" => {
                write_f32_slice(&[self.turn as f32 / self.input.T as f32], destination)
            }
            _ => Err(format!("unknown metric {name}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tools::{compute_score, Action, Output};

    #[test]
    fn cumulative_dense_reward_matches_official_score() {
        let mut costs = vec![vec![1_000_000_i64; MACHINES]; LEVELS];
        costs[0][0] = 1;
        let input = Input {
            N: MACHINES,
            L: LEVELS,
            T: 6,
            K: 1,
            A: [2_i64; MACHINES].to_vec(),
            C: costs,
        };
        let mut env = Ahc058Env::new(input);
        let mut actions = Vec::new();
        let mut total_reward = 0.0_f64;
        for _ in 0..6 {
            let action = if env.mask()[0] == 1 { 0 } else { NOOP };
            let outcome = env.step(action).unwrap();
            total_reward += outcome.reward as f64;
            actions.push(if action == NOOP {
                Action::Nothing
            } else {
                Action::Upgrade(0, 0)
            });
        }
        let (official_score, error) = compute_score(&env.input, &Output { actions });
        assert!(error.is_empty(), "{error}");
        assert_eq!(env.score(), official_score);
        assert!((total_reward * 100_000.0 - official_score as f64).abs() < 0.5);
    }

    #[test]
    fn features_are_bounded_and_distinguish_zero_and_one_power() {
        let mut env = Ahc058Env::new(gen(0));
        let before = env.features();
        assert_eq!(before.len(), OBS_SIZE);
        assert!(before
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert_eq!(before[1], 0.0);

        env.step(0).unwrap();
        let after = env.features();
        assert!(after
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        assert!(after[1] > before[1]);
        assert!(after[0] > before[0]);

        env.apples = u128::MAX;
        let huge = env.features();
        assert!(huge
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
    }
}
