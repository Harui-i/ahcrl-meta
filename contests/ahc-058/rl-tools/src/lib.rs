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
pub const FEATURE_COUNT: usize = 16;
pub const GLOBAL_FEATURE_COUNT: usize = 7;
pub const OBS_SIZE: usize = LEVELS * MACHINES * FEATURE_COUNT + GLOBAL_FEATURE_COUNT;
const NOOP: u32 = UPGRADE_ACTIONS as u32;

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc058EnvConfig {
    pub seed_group_size: u64,
}

pub struct Ahc058Factory {
    config: Ahc058EnvConfig,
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
        Ok(Self { config })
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
        // Callers using seed_group_size > 1 must align seed_start to a multiple of
        // seed_group_size with seed_stride == 1 so each consecutive group shares one input.
        let group = self.config.seed_group_size.max(1);
        Ok(Ahc058Env::new(gen(seed / group)))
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
        let production = (0..MACHINES).fold(0_u128, |acc, id| {
            acc.saturating_add(
                (self.input.A[id] as u128)
                    .saturating_mul(self.counts[0][id])
                    .saturating_mul(self.powers[0][id]),
            )
        });
        let prod_f = (production.max(1)) as f64;
        let apples_f = (self.apples.max(1)) as f64;
        let log10_apples = apples_f.log10();
        let remaining = self.input.T.saturating_sub(self.turn) as f64;
        let comb_vals = [
            if remaining >= 1.0 { remaining } else { 0.0 },
            if remaining >= 2.0 {
                remaining * (remaining - 1.0) / 2.0
            } else {
                0.0
            },
            if remaining >= 3.0 {
                remaining * (remaining - 1.0) * (remaining - 2.0) / 6.0
            } else {
                0.0
            },
            if remaining >= 4.0 {
                remaining * (remaining - 1.0) * (remaining - 2.0) * (remaining - 3.0) / 24.0
            } else {
                0.0
            },
        ];
        let comb_log10 = comb_vals.map(|val| if val > 0.0 { val.log10() } else { -10.0 });
        let mut s_proj = apples_f;
        for id in 0..MACHINES {
            let a_f = self.input.A[id] as f64;
            let p0 = self.powers[0][id] as f64;
            let p1 = self.powers[1][id] as f64;
            let p2 = self.powers[2][id] as f64;
            let p3 = self.powers[3][id] as f64;
            let b0 = self.counts[0][id] as f64;
            let b1 = self.counts[1][id] as f64;
            let b2 = self.counts[2][id] as f64;
            let b3 = self.counts[3][id] as f64;
            s_proj += a_f * p0 * b0 * comb_vals[0];
            s_proj += a_f * p0 * p1 * b1 * comb_vals[1];
            s_proj += a_f * p0 * p1 * p2 * b2 * comb_vals[2];
            s_proj += a_f * p0 * p1 * p2 * p3 * b3 * comb_vals[3];
        }
        let s_proj_safe = s_proj.max(1.0);
        let log10_s_proj = s_proj_safe.log10();

        let mut log10_gains = [[-10.0_f64; LEVELS]; MACHINES];
        let mut max_log10_gain = -10.0_f64;
        for (id, machine_gains) in log10_gains.iter_mut().enumerate() {
            let log10_a = (self.input.A[id].max(1) as f64).log10();
            let mut prefix_power_log10 = 0.0_f64;
            for (level, (&level_comb_log10, slot)) in
                comb_log10.iter().zip(machine_gains.iter_mut()).enumerate()
            {
                let log10_count = (self.counts[level][id].max(1) as f64).log10();
                let log10_gain = if remaining > level as f64 {
                    log10_a + prefix_power_log10 + log10_count + level_comb_log10
                } else {
                    -10.0
                };
                *slot = log10_gain;
                if log10_gain > max_log10_gain {
                    max_log10_gain = log10_gain;
                }
                prefix_power_log10 += (self.powers[level][id].max(1) as f64).log10();
            }
        }

        let max_a = self.input.A.iter().copied().max().unwrap_or(1).max(1) as f64;
        for (id, machine_gains) in log10_gains.iter().enumerate() {
            let log10_a = (self.input.A[id].max(1) as f64).log10();
            let a_ratio = (self.input.A[id].max(1) as f64 / max_a).clamp(0.0, 1.0);
            for (level, &log10_gain) in machine_gains.iter().enumerate() {
                let offset = (level * MACHINES + id) * FEATURE_COUNT;
                let next_cost =
                    (self.input.C[level][id] as u128).saturating_mul(self.powers[level][id] + 1);
                let log10_cost = (next_cost.max(1) as f64).log10();
                let log10_count = (self.counts[level][id].max(1) as f64).log10();
                let affordable = next_cost <= self.apples;
                let cost_frac = if affordable {
                    (next_cost as f64 / apples_f).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let power_rel = if level == 0 {
                    a_ratio
                } else {
                    (self.powers[level][id] as f64 / (self.powers[level - 1][id] as f64 + 1.0))
                        .clamp(0.0, 1.0)
                };
                let wait_turns = if affordable {
                    0.0
                } else {
                    let deficit = (next_cost - self.apples) as f64;
                    ((1.0 + deficit / prod_f).log2() / 10.0).clamp(0.0, 1.0)
                };
                let growth_rate = if level == 0 {
                    let rate = (self.input.A[id] as f64)
                        * (self.counts[0][id] as f64)
                        * (self.powers[0][id] as f64)
                        / apples_f;
                    ((1.0 + rate).log2() / 8.0).clamp(0.0, 1.0)
                } else {
                    let prev_cnt = (self.counts[level - 1][id].max(1)) as f64;
                    let rate = (self.counts[level][id] as f64) * (self.powers[level][id] as f64)
                        / prev_cnt;
                    ((1.0 + rate).log2() / 8.0).clamp(0.0, 1.0)
                };
                let log10_base_cost = (self.input.C[level][id].max(1) as f64).log10();
                values[offset] = (log10_cost / 20.0).clamp(0.0, 1.0) as f32;
                values[offset + 1] =
                    (((self.powers[level][id] as f64) + 1.0).log2() / 9.0).clamp(0.0, 1.0) as f32;
                values[offset + 2] = (log10_count / 25.0).clamp(0.0, 1.0) as f32;
                values[offset + 3] = if affordable { 1.0 } else { 0.0 };
                values[offset + 4] =
                    (((log10_cost - log10_apples) / 10.0) + 0.5).clamp(0.0, 1.0) as f32;
                values[offset + 5] = wait_turns as f32;
                values[offset + 6] =
                    ((log10_gain - log10_cost + 2.0) / 14.0).clamp(0.0, 1.0) as f32;
                values[offset + 7] =
                    ((log10_gain - log10_apples + 4.0) / 16.0).clamp(0.0, 1.0) as f32;
                values[offset + 8] = if level == 0 {
                    (log10_a / 2.0).clamp(0.0, 1.0) as f32
                } else if self.powers[level][id] > 0 {
                    1.0
                } else {
                    0.0
                };
                values[offset + 9] =
                    ((log10_gain - max_log10_gain) / 4.0 + 1.0).clamp(0.0, 1.0) as f32;
                values[offset + 10] = growth_rate as f32;
                values[offset + 11] = (log10_base_cost / 13.0).clamp(0.0, 1.0) as f32;
                values[offset + 12] = cost_frac as f32;
                values[offset + 13] = power_rel as f32;
                values[offset + 14] =
                    ((log10_gain - log10_s_proj + 4.0) / 6.0).clamp(0.0, 1.0) as f32;
                values[offset + 15] =
                    ((log10_cost - log10_s_proj + 6.0) / 8.0).clamp(0.0, 1.0) as f32;
            }
        }
        let base = LEVELS * MACHINES * FEATURE_COUNT;
        values[base] = (self.log_apples() as f32 / 128.0).clamp(0.0, 1.0);
        values[base + 1] = (self.turn as f32 / self.input.T.max(1) as f32).clamp(0.0, 1.0);
        values[base + 2] = (((production as f64) + 1.0).log2() as f32 / 128.0).clamp(0.0, 1.0);
        values[base + 3] = (log10_apples as f32 / 38.0).clamp(0.0, 1.0);
        values[base + 4] = ((remaining + 1.0).log2() / 9.0).clamp(0.0, 1.0) as f32;
        values[base + 5] = ((1.0 + apples_f / prod_f).log2() / 10.0).clamp(0.0, 1.0) as f32;
        values[base + 6] = (s_proj_safe.log2() / 128.0).clamp(0.0, 1.0) as f32;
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
