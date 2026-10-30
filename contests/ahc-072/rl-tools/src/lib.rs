pub mod insertion_teacher;

use ahcrl_env_core::{
    write_f32_slice, ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome, TensorSpec,
    VisualizerData, PROTOCOL_VERSION,
};
use serde::Deserialize;
use serde_json::Value;
use tools::{generate, GenOption, Input, Operation, State};

pub const MAX_BOARD_SIZE: usize = 20;
pub const MAX_STACK_HEIGHT: usize = 8;
pub const ACTIONS_PER_SOURCE: usize = 4 * MAX_STACK_HEIGHT * (MAX_STACK_HEIGHT + 1) / 2;
pub const ACTION_COUNT: usize = MAX_BOARD_SIZE * MAX_BOARD_SIZE * ACTIONS_PER_SOURCE;
pub const MAX_OFFICIAL_STEPS: usize = 100_000;

const FLOOR_OBSERVATION: &str = "floor";
const NESTS_OBSERVATION: &str = "nests";
const STACKS_OBSERVATION: &str = "stacks";
const ACTION_MASK_OBSERVATION: &str = "action_mask";
const REMAINING_METRIC: &str = "remaining_slimes";
const RECEIVED_METRIC: &str = "received_slimes";
const TURNS_METRIC: &str = "turns";

/// Python に提供するコンテスト固有環境の factory。
pub struct Ahc072Factory {
    config: Ahc072EnvConfig,
}

/// Python 側から渡すコンテスト固有設定。
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc072EnvConfig {
    pub fixed_n: Option<usize>,
    pub fixed_k: Option<usize>,
    pub fixed_rho: Option<f64>,
    pub fixed_beta: Option<f64>,
    pub max_operations: Option<usize>,
}

impl Ahc072EnvConfig {
    fn validate(&self) -> Result<(), String> {
        if let Some(max_operations) = self.max_operations {
            if !(1..=MAX_OFFICIAL_STEPS).contains(&max_operations) {
                return Err(format!(
                    "max_operations must be in 1..={MAX_OFFICIAL_STEPS}, got {max_operations}"
                ));
            }
        }
        if let Some(n) = self.fixed_n {
            if !(12..=MAX_BOARD_SIZE).contains(&n) {
                return Err(format!("fixed_n must be in 12..={MAX_BOARD_SIZE}, got {n}"));
            }
        }
        if let Some(k) = self.fixed_k {
            if !(4..=12).contains(&k) {
                return Err(format!("fixed_k must be in 4..=12, got {k}"));
            }
        }
        if let Some(rho) = self.fixed_rho {
            if !rho.is_finite() || !(0.12..0.65).contains(&rho) {
                return Err(format!("fixed_rho must be in [0.12, 0.65), got {rho}"));
            }
        }
        if let Some(beta) = self.fixed_beta {
            if !beta.is_finite() || !(0.0..0.40).contains(&beta) {
                return Err(format!("fixed_beta must be in [0.0, 0.40), got {beta}"));
            }
        }
        Ok(())
    }

    fn generator_options(&self) -> GenOption {
        GenOption {
            n: self.fixed_n,
            k: self.fixed_k,
            rho: self.fixed_rho,
            beta: self.fixed_beta,
        }
    }
}

impl EnvFactory for Ahc072Factory {
    type Env = Ahc072Env;

    fn from_config(config: Value) -> Result<Self, String> {
        let config: Ahc072EnvConfig =
            serde_json::from_value(config).map_err(|error| error.to_string())?;
        config.validate()?;
        Ok(Self { config })
    }

    fn spec(&self) -> EnvSpec {
        EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations: vec![
                TensorSpec {
                    name: FLOOR_OBSERVATION.to_owned(),
                    dtype: DType::U8,
                    shape: vec![MAX_BOARD_SIZE, MAX_BOARD_SIZE],
                },
                TensorSpec {
                    name: NESTS_OBSERVATION.to_owned(),
                    dtype: DType::U8,
                    shape: vec![MAX_BOARD_SIZE, MAX_BOARD_SIZE],
                },
                TensorSpec {
                    name: STACKS_OBSERVATION.to_owned(),
                    dtype: DType::U8,
                    shape: vec![MAX_STACK_HEIGHT, MAX_BOARD_SIZE, MAX_BOARD_SIZE],
                },
                TensorSpec {
                    name: ACTION_MASK_OBSERVATION.to_owned(),
                    dtype: DType::U8,
                    shape: vec![ACTION_COUNT],
                },
            ],
            metrics: vec![
                metric_spec(REMAINING_METRIC),
                metric_spec(RECEIVED_METRIC),
                metric_spec(TURNS_METRIC),
            ],
        }
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        Ahc072Env::new(
            generate(seed, &self.config.generator_options()),
            self.config.max_operations.unwrap_or(MAX_OFFICIAL_STEPS),
        )
    }
}

fn metric_spec(name: &str) -> TensorSpec {
    TensorSpec {
        name: name.to_owned(),
        dtype: DType::F32,
        shape: vec![],
    }
}

/// 1問の環境。状態遷移と採点は公式toolsの実装を使う。
pub struct Ahc072Env {
    input: Input,
    state: State,
    actions: Vec<Operation>,
    max_operations: usize,
    done: bool,
}

impl Ahc072Env {
    pub fn from_seed(seed: u64, config: &Ahc072EnvConfig) -> Result<Self, String> {
        config.validate()?;
        Self::new(
            generate(seed, &config.generator_options()),
            config.max_operations.unwrap_or(MAX_OFFICIAL_STEPS),
        )
    }

    pub fn new(input: Input, max_operations: usize) -> Result<Self, String> {
        if !(1..=MAX_OFFICIAL_STEPS).contains(&max_operations) {
            return Err(format!(
                "max_operations must be in 1..={MAX_OFFICIAL_STEPS}, got {max_operations}"
            ));
        }
        if input.n > MAX_BOARD_SIZE {
            return Err(format!(
                "board size {} exceeds supported maximum {MAX_BOARD_SIZE}",
                input.n
            ));
        }
        let state = State::new(&input);
        let mut env = Self {
            input,
            state,
            actions: Vec::new(),
            max_operations,
            done: false,
        };
        env.done = env.remaining_slimes() == 0 || !env.has_legal_action();
        Ok(env)
    }

    /// Action IDs encode (source cell, retained height, direction, jump length).
    pub fn encode_action(source: usize, retained: usize, direction: usize, length: usize) -> u32 {
        let retained_offset = 2 * retained * (retained + 1);
        let parameters = retained_offset + direction * (retained + 1) + length - 1;
        (source * ACTIONS_PER_SOURCE + parameters) as u32
    }

    pub fn decode_action(action: u32) -> Result<Operation, String> {
        if action as usize >= ACTION_COUNT {
            return Err(format!("action {action} is outside 0..{ACTION_COUNT}"));
        }
        let value = action as usize;
        let source = value / ACTIONS_PER_SOURCE;
        let parameters = value % ACTIONS_PER_SOURCE;
        let retained = (0..MAX_STACK_HEIGHT)
            .find(|&height| {
                let start = 2 * height * (height + 1);
                let end = 2 * (height + 1) * (height + 2);
                (start..end).contains(&parameters)
            })
            .ok_or_else(|| format!("action {action} has invalid parameters"))?;
        let local = parameters - 2 * retained * (retained + 1);
        let direction = local / (retained + 1);
        let length = local % (retained + 1) + 1;
        Ok(Operation {
            p: source,
            k: retained,
            d: direction,
            l: length,
        })
    }

    pub fn legal_action_mask(&self) -> Vec<u8> {
        let mut mask = vec![0; ACTION_COUNT];
        self.write_legal_action_mask(&mut mask);
        mask
    }

    fn write_legal_action_mask(&self, mask: &mut [u8]) {
        mask.fill(0);
        self.visit_legal_actions(|action| mask[action] = 1);
    }

    fn visit_legal_actions(&self, mut visit: impl FnMut(usize)) {
        if self.done {
            return;
        }
        for row in 0..self.input.n {
            for col in 0..self.input.n {
                let source = row * self.input.n + col;
                let padded_source = row * MAX_BOARD_SIZE + col;
                let height = self.state.stacks[source].len();
                for retained in 0..height {
                    for direction in 0..4 {
                        for length in 1..=retained + 1 {
                            if self.is_legal_operation(source, retained, direction, length) {
                                let action =
                                    Self::encode_action(padded_source, retained, direction, length);
                                visit(action as usize);
                            }
                        }
                    }
                }
            }
        }
    }

    fn remaining_slimes(&self) -> usize {
        remaining_slimes(&self.input, &self.state)
    }

    fn has_legal_action(&self) -> bool {
        for source in 0..self.input.n * self.input.n {
            let height = self.state.stacks[source].len();
            for retained in 0..height {
                for direction in 0..4 {
                    for length in 1..=retained + 1 {
                        if self.is_legal_operation(source, retained, direction, length) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn is_legal_operation(
        &self,
        source: usize,
        retained: usize,
        direction: usize,
        length: usize,
    ) -> bool {
        let source_height = self.state.stacks[source].len();
        if retained >= source_height || length > retained + 1 {
            return false;
        }
        let mut landing = source;
        for distance in 1..=length {
            let Some(next) = tools::neighbor(self.input.n, source, direction, distance) else {
                return false;
            };
            if !self.input.floor[next] {
                return false;
            }
            landing = next;
        }
        self.state.stacks[landing].len() + source_height - retained <= MAX_STACK_HEIGHT
    }

    fn write_board(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        let board_area = MAX_BOARD_SIZE * MAX_BOARD_SIZE;
        match name {
            FLOOR_OBSERVATION => {
                require_len(name, destination, board_area)?;
                destination.fill(0);
                for row in 0..self.input.n {
                    for col in 0..self.input.n {
                        let source = row * self.input.n + col;
                        destination[row * MAX_BOARD_SIZE + col] =
                            u8::from(self.input.floor[source]);
                    }
                }
            }
            NESTS_OBSERVATION => {
                require_len(name, destination, board_area)?;
                destination.fill(0);
                for (color, &position) in self.input.plates.iter().enumerate() {
                    let row = position / self.input.n;
                    let col = position % self.input.n;
                    destination[row * MAX_BOARD_SIZE + col] = color as u8 + 1;
                }
            }
            STACKS_OBSERVATION => {
                require_len(name, destination, MAX_STACK_HEIGHT * board_area)?;
                destination.fill(0);
                for row in 0..self.input.n {
                    for col in 0..self.input.n {
                        let source = row * self.input.n + col;
                        for (level, &color) in self.state.stacks[source].iter().enumerate() {
                            destination[level * board_area + row * MAX_BOARD_SIZE + col] =
                                color as u8;
                        }
                    }
                }
            }
            _ => return Err(format!("unknown observation tensor: {name}")),
        }
        Ok(())
    }

    fn write_action_mask(&self, destination: &mut [u8]) -> Result<(), String> {
        require_len(ACTION_MASK_OBSERVATION, destination, ACTION_COUNT)?;
        self.write_legal_action_mask(destination);
        Ok(())
    }
}

impl ContestEnv for Ahc072Env {
    fn write_packed_observation(
        &self,
        name: &str,
        elements: usize,
        destination: &mut [u8],
    ) -> Result<(), String> {
        if name != ACTION_MASK_OBSERVATION || elements != ACTION_COUNT {
            return Err(format!("unsupported packed observation: {name}"));
        }
        require_len(name, destination, ACTION_COUNT.div_ceil(8))?;
        destination.fill(0);
        self.visit_legal_actions(|action| destination[action / 8] |= 1 << (action % 8));
        Ok(())
    }
    fn fork_for_search(&self) -> Result<Self, String> {
        Ok(Self {
            input: self.input.clone(),
            state: self.state.clone(),
            actions: Vec::new(),
            max_operations: self.max_operations,
            done: self.done,
        })
    }
    fn validate_action(&self, action: u32) -> Result<(), String> {
        if self.done {
            return Err("episode is already done".to_owned());
        }
        let mut operation = Self::decode_action(action)?;
        let row = operation.p / MAX_BOARD_SIZE;
        let col = operation.p % MAX_BOARD_SIZE;
        if row >= self.input.n || col >= self.input.n {
            return Err("source is outside the board".to_owned());
        }
        operation.p = row * self.input.n + col;
        if operation.k >= self.state.stacks[operation.p].len() {
            return Err("source is empty or retained height is not below stack height".to_owned());
        }
        if operation.l > operation.k + 1 {
            return Err("jump length exceeds retained height + 1".to_owned());
        }
        let mut landing = operation.p;
        for distance in 1..=operation.l {
            landing = tools::neighbor(self.input.n, operation.p, operation.d, distance)
                .ok_or_else(|| "jump leaves board".to_owned())?;
            if !self.input.floor[landing] {
                return Err("jump crosses a wall".to_owned());
            }
        }
        if self.state.stacks[landing].len() + self.state.stacks[operation.p].len() - operation.k
            > MAX_STACK_HEIGHT
        {
            return Err("landing height exceeds 8 before receiving".to_owned());
        }
        Ok(())
    }

    fn initial_outcome(&self) -> StepOutcome {
        StepOutcome {
            reward: 0.0,
            done: self.done,
            score: self.state.score(&self.input),
        }
    }

    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
        self.validate_action(action)?;
        let previous_score = self.state.score(&self.input);
        let mut operation = Self::decode_action(action)?;
        operation.p = (operation.p / MAX_BOARD_SIZE) * self.input.n + operation.p % MAX_BOARD_SIZE;
        self.state.apply(&self.input, &operation)?;
        self.actions.push(operation);
        let remaining = self.remaining_slimes();
        self.done =
            remaining == 0 || self.state.t >= self.max_operations || !self.has_legal_action();
        let score = self.state.score(&self.input);
        Ok(StepOutcome {
            reward: (previous_score - score) as f32 / 100_000.0,
            done: self.done,
            score,
        })
    }

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            FLOOR_OBSERVATION | NESTS_OBSERVATION | STACKS_OBSERVATION => {
                self.write_board(name, destination)
            }
            ACTION_MASK_OBSERVATION => self.write_action_mask(destination),
            _ => Err(format!("unknown observation tensor: {name}")),
        }
    }

    fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        let value = match name {
            REMAINING_METRIC => self.remaining_slimes() as f32,
            RECEIVED_METRIC => self.state.received.iter().sum::<usize>() as f32,
            TURNS_METRIC => self.state.t as f32,
            _ => return Err(format!("unknown metric tensor: {name}")),
        };
        write_f32_slice(&[value], destination)
    }

    fn visualizer_data(&self) -> Result<VisualizerData, String> {
        let mut output = String::new();
        for operation in &self.actions {
            let row = operation.p / self.input.n;
            let col = operation.p % self.input.n;
            let direction = b"UDLR"[operation.d] as char;
            output.push_str(&format!(
                "{row} {col} {} {direction} {}\n",
                operation.k, operation.l
            ));
        }
        Ok(VisualizerData {
            input: self.input.to_string(),
            output,
        })
    }
}

fn require_len(name: &str, destination: &[u8], expected: usize) -> Result<(), String> {
    if destination.len() == expected {
        Ok(())
    } else {
        Err(format!(
            "tensor {name} needs {expected} bytes, got {}",
            destination.len()
        ))
    }
}

fn remaining_slimes(input: &Input, state: &State) -> usize {
    input.b.iter().sum::<usize>() - state.received.iter().sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_encoding_round_trips() {
        for source in [0, 1, 217, MAX_BOARD_SIZE * MAX_BOARD_SIZE - 1] {
            for retained in 0..MAX_STACK_HEIGHT {
                for direction in 0..4 {
                    for length in 1..=retained + 1 {
                        let action = Ahc072Env::encode_action(source, retained, direction, length);
                        let operation = Ahc072Env::decode_action(action).unwrap();
                        assert_eq!(operation.p, source);
                        assert_eq!(operation.k, retained);
                        assert_eq!(operation.d, direction);
                        assert_eq!(operation.l, length);
                    }
                }
            }
        }
    }

    #[test]
    fn generated_environment_has_consistent_specs_and_mask() {
        let factory = Ahc072Factory::from_config(Value::Object(Default::default())).unwrap();
        let env = factory.create(1).unwrap();
        let mask = env.legal_action_mask();
        assert_eq!(mask.len(), ACTION_COUNT);
        for (action, &is_legal) in mask.iter().enumerate() {
            assert_eq!(is_legal == 1, env.validate_action(action as u32).is_ok());
        }
        assert!(mask.contains(&1));
        assert_eq!(env.state.score(&env.input), env.initial_outcome().score);
        let mut floor = vec![0; MAX_BOARD_SIZE * MAX_BOARD_SIZE];
        env.write_observation(FLOOR_OBSERVATION, &mut floor)
            .unwrap();
        assert!(floor.contains(&1));
    }

    #[test]
    fn stack_observation_matches_teacher_color_ids() {
        let env = Ahc072Env::from_seed(1, &Ahc072EnvConfig::default()).unwrap();
        let board_area = MAX_BOARD_SIZE * MAX_BOARD_SIZE;
        let mut stacks = vec![0; MAX_STACK_HEIGHT * board_area];
        env.write_observation(STACKS_OBSERVATION, &mut stacks)
            .unwrap();

        for row in 0..env.input.n {
            for col in 0..env.input.n {
                let source = row * env.input.n + col;
                let observation_cell = row * MAX_BOARD_SIZE + col;
                for (level, &color) in env.state.stacks[source].iter().enumerate() {
                    assert_eq!(stacks[level * board_area + observation_cell], color as u8);
                }
                for level in env.state.stacks[source].len()..MAX_STACK_HEIGHT {
                    assert_eq!(stacks[level * board_area + observation_cell], 0);
                }
            }
        }
    }

    #[test]
    fn env_step_matches_official_score_transition() {
        let mut env = Ahc072Env::from_seed(1, &Ahc072EnvConfig::default()).unwrap();
        let action = env
            .legal_action_mask()
            .iter()
            .position(|&is_legal| is_legal == 1)
            .unwrap() as u32;
        let before = env.state.score(&env.input);
        let outcome = env.step(action).unwrap();
        assert_eq!(outcome.score, env.state.score(&env.input));
        assert_eq!(outcome.reward, (before - outcome.score) as f32 / 100_000.0);
        assert_eq!(env.state.t, 1);
    }

    #[test]
    fn configured_operation_limit_ends_episode() {
        let config = Ahc072EnvConfig {
            max_operations: Some(1),
            ..Ahc072EnvConfig::default()
        };
        let mut env = Ahc072Env::from_seed(1, &config).unwrap();
        let action = env
            .legal_action_mask()
            .iter()
            .position(|&is_legal| is_legal == 1)
            .unwrap() as u32;
        assert!(env.step(action).unwrap().done);
    }

    #[test]
    fn invalid_generator_configuration_is_rejected() {
        let config = serde_json::json!({"fixed_n": 11});
        assert!(Ahc072Factory::from_config(config).is_err());
        let config = serde_json::json!({"max_operations": 100_001});
        assert!(Ahc072Factory::from_config(config).is_err());
    }
}
