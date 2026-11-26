pub mod teacher;

use ahcrl_env_core::{
    write_f32_slice, write_i64_slice, ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome,
    TensorSpec, VisualizerData, PROTOCOL_VERSION,
};
use serde::Deserialize;
use serde_json::Value;
use tools::{Action, Input, State};

pub const N: usize = 64;
pub const K: usize = 192;
pub const GROUPS: usize = 8;
pub const LOCAL: usize = 9;
pub const USED: usize = GROUPS * LOCAL;
/// Finish the active group; after group 7, finish the official order.
pub const FINISH: u32 = (LOCAL * LOCAL) as u32;

fn group_of(k: usize) -> usize {
    k / LOCAL
}
fn local_of(k: usize) -> usize {
    k % LOCAL
}
fn paper_id(group: usize, local: usize) -> usize {
    group * LOCAL + local
}
pub fn encode_move(order: &[usize], k: usize, d: usize) -> u32 {
    assert!(k < USED);
    let group = group_of(k);
    let depth = order
        .iter()
        .copied()
        .filter(|&p| p != k)
        .take(d)
        .filter(|&p| group_of(p) == group)
        .count();
    (local_of(k) * LOCAL + depth) as u32
}

pub struct Ahc074Factory {
    config: Ahc074EnvConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc074EnvConfig {
    pub design_iterations: usize,
    pub design_beam_depth: usize,
    pub shaping_coef: f32,
    pub max_moves_per_order: usize,
}
impl Default for Ahc074EnvConfig {
    fn default() -> Self {
        Self {
            design_iterations: 40_000,
            design_beam_depth: 4,
            shaping_coef: 1.0,
            max_moves_per_order: 2 * K,
        }
    }
}
impl Ahc074EnvConfig {
    fn validate(&self) -> Result<(), String> {
        if self.design_beam_depth > 4 {
            return Err("design_beam_depth must be in 0..=4".into());
        }
        if !self.shaping_coef.is_finite() || self.shaping_coef < 0.0 {
            return Err("shaping_coef must be finite and nonnegative".into());
        }
        if !(1..=2 * K).contains(&self.max_moves_per_order) {
            return Err("max_moves_per_order must be in 1..=384".into());
        }
        Ok(())
    }
}

pub struct Ahc074Env {
    input: Input,
    state: State,
    design: teacher::Design,
    config: Ahc074EnvConfig,
    active_group: usize,
    order_moves: usize,
    inference_calls: usize,
    order_output: Vec<(usize, usize)>,
    output: String,
}

fn spec(name: &str, dtype: DType, shape: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        dtype,
        shape: shape.into(),
    }
}
impl EnvFactory for Ahc074Factory {
    type Env = Ahc074Env;
    fn from_config(value: Value) -> Result<Self, String> {
        let config: Ahc074EnvConfig = serde_json::from_value(value).map_err(|e| e.to_string())?;
        config.validate()?;
        Ok(Self { config })
    }
    fn spec(&self) -> EnvSpec {
        EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations: vec![
                spec("order", DType::U8, &[GROUPS, LOCAL]),
                spec("target", DType::U8, &[GROUPS]),
                spec("global", DType::F32, &[4]),
                spec("group", DType::U8, &[1]),
            ],
            metrics: vec![spec("counts", DType::I64, &[4])],
        }
    }
    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        Ahc074Env::from_seed(seed, &self.config)
    }
}
impl Ahc074Env {
    pub fn from_seed(seed: u64, config: &Ahc074EnvConfig) -> Result<Self, String> {
        Self::new(tools::generate(seed, &tools::GenOption::default()), config)
    }
    pub fn new(input: Input, config: &Ahc074EnvConfig) -> Result<Self, String> {
        config.validate()?;
        if input.N != N || input.K != K || input.P != 256 || input.R != 1024 {
            return Err("AHC074 requires N=64 K=192 P=256 R=1024".into());
        }
        let mut env = Self {
            state: State::new(&input),
            design: teacher::Design::new(
                &input,
                config.design_iterations,
                config.design_beam_depth,
            ),
            input,
            config: config.clone(),
            active_group: 0,
            order_moves: 0,
            inference_calls: 0,
            order_output: vec![],
            output: String::new(),
        };
        for p in env.design.plates() {
            let text: String = (0..N)
                .map(|j| {
                    if p.opaque & (1 << j) == 0 {
                        '.'
                    } else if p.black & (1 << j) == 0 {
                        '0'
                    } else {
                        '1'
                    }
                })
                .collect();
            env.output.push_str(&format!("{text}\n"));
            env.apply(Action::Design(p))?;
        }
        Ok(env)
    }
    pub fn teacher_plan(&self) -> Vec<u32> {
        let mut order = self.state.order.clone();
        teacher::plan(&self.design, &order, self.target())
            .into_iter()
            .filter(|&(k, _)| group_of(k) == self.active_group)
            .map(|(k, d)| {
                let action = encode_move(&order, k, d);
                let pos = order.iter().position(|&p| p == k).unwrap();
                order.remove(pos);
                order.insert(d, k);
                action
            })
            .chain(std::iter::once(FINISH))
            .collect()
    }
    pub fn decode_move(&self, action: u32) -> Result<(usize, usize), String> {
        if action >= FINISH {
            return Err("move action out of range".into());
        }
        let group = self.active_group;
        let paper = paper_id(group, action as usize / LOCAL % LOCAL);
        let depth = action as usize % LOCAL;
        let ranks: Vec<usize> = self
            .state
            .order
            .iter()
            .copied()
            .filter(|&p| p != paper)
            .enumerate()
            .filter(|&(_, p)| group_of(p) == group)
            .map(|(rank, _)| rank)
            .collect();
        let d = if depth == 0 {
            ranks[0]
        } else {
            ranks[depth - 1] + 1
        };
        Ok((paper, d))
    }
    pub fn completed_orders(&self) -> usize {
        self.state.completed
    }
    pub fn design(&self) -> &teacher::Design {
        &self.design
    }
    fn write_global(&self, destination: &mut [u8]) -> Result<(), String> {
        write_f32_slice(
            &[
                self.state.completed as f32 / self.input.R as f32,
                self.order_moves as f32 / (2 * K) as f32,
                if self.done() {
                    0.0
                } else {
                    self.mismatch() as f32 / N as f32
                },
                self.config
                    .max_moves_per_order
                    .saturating_sub(self.order_moves) as f32
                    / (2 * K) as f32,
            ],
            destination,
        )
    }
    fn apply(&mut self, action: Action) -> Result<(), String> {
        self.state.apply(&self.input, &action)?;
        Ok(())
    }
    fn done(&self) -> bool {
        self.state.completed == self.input.R
    }
    fn target(&self) -> u64 {
        if self.done() {
            0
        } else {
            tools::mask(
                &self.input.A[self.input.requests[self.state.completed]],
                b'1',
            )
        }
    }
    fn mismatch(&self) -> u32 {
        (self.state.display().0 ^ self.target()).count_ones()
    }
    fn potential(&self) -> f32 {
        if self.done() {
            0.0
        } else {
            -(self.mismatch() as f32)
        }
    }
    fn cost(&self) -> i64 {
        tools::score(K, self.state.mistakes, self.state.moves)
    }
    fn finish(&mut self) -> Result<(), String> {
        self.output
            .push_str(&format!("{}\n", self.order_output.len()));
        for (k, d) in self.order_output.drain(..) {
            self.output.push_str(&format!("{k} {d}\n"));
        }
        self.apply(Action::Finish)?;
        self.order_moves = 0;
        self.active_group = 0;
        Ok(())
    }
    fn outcome(&self, reward: f32) -> StepOutcome {
        StepOutcome {
            reward,
            done: self.done(),
            score: self.cost(),
        }
    }
}
impl ContestEnv for Ahc074Env {
    fn validate_action(&self, action: u32) -> Result<(), String> {
        if self.done() {
            return Err("episode is done".into());
        }
        if action == FINISH {
            return Ok(());
        }
        if action > FINISH {
            return Err("action out of range".into());
        }
        let (k, _) = self.decode_move(action)?;
        if self.state.display().1[k] == 0 {
            return Err("paper is not visible".into());
        }
        Ok(())
    }
    fn initial_outcome(&self) -> StepOutcome {
        self.outcome(0.0)
    }
    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
        self.validate_action(action)?;
        let before = self.cost();
        let phi = self.potential();
        self.inference_calls += 1;
        if action == FINISH {
            if self.active_group + 1 == GROUPS {
                self.finish()?;
            } else {
                self.active_group += 1;
            }
        } else {
            let (k, d) = self.decode_move(action)?;
            self.apply(Action::Move(k, d))?;
            self.order_output.push((k, d));
            self.order_moves += 1;
            if self.order_moves >= self.config.max_moves_per_order {
                self.finish()?;
            }
        }
        let reward =
            -(self.cost() - before) as f32 + self.config.shaping_coef * (self.potential() - phi);
        Ok(self.outcome(reward))
    }
    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "order" => {
                if destination.len() != GROUPS * LOCAL {
                    return Err("order size mismatch".into());
                }
                let mut counts = [0; GROUPS];
                for &k in self.state.order.iter().filter(|&&k| k < USED) {
                    let g = group_of(k);
                    destination[g * LOCAL + counts[g]] = local_of(k) as u8;
                    counts[g] += 1;
                }
                Ok(())
            }
            "target" => {
                if destination.len() != GROUPS {
                    return Err("target size mismatch".into());
                }
                let target = self.target();
                for (g, value) in destination.iter_mut().enumerate() {
                    *value = self.design.label(target, g);
                }
                Ok(())
            }
            "global" => self.write_global(destination),
            "group" => {
                if destination.len() != 1 {
                    return Err("group size mismatch".into());
                }
                destination[0] = self.active_group as u8;
                Ok(())
            }
            _ => Err(format!("unknown observation: {name}")),
        }
    }
    fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        if name != "counts" {
            return Err("unknown metric".into());
        }
        write_i64_slice(
            &[
                self.state.mistakes as i64,
                self.state.moves as i64,
                self.state.completed as i64,
                self.inference_calls as i64,
            ],
            destination,
        )
    }
    fn visualizer_data(&self) -> Result<VisualizerData, String> {
        if !self.done() {
            return Err("visualizer output requires completed episode".into());
        }
        Ok(VisualizerData {
            input: self.input.to_string(),
            output: self.output.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Ahc074EnvConfig {
        Ahc074EnvConfig {
            design_iterations: 32,
            design_beam_depth: 0,
            ..Default::default()
        }
    }
    #[test]
    fn teacher_episodes_are_legal_bounded_and_match_official_score() {
        for seed in 0..3 {
            let mut env = Ahc074Env::from_seed(seed, &config()).unwrap();
            let phi = env.potential();
            let mut reward = 0.0;
            while !env.done() {
                let completed = env.completed_orders();
                let plan = env.teacher_plan();
                assert!(!plan.is_empty() && plan.len() <= 9);
                for action in plan {
                    if env.completed_orders() != completed {
                        break;
                    }
                    reward += env.step(action).unwrap().reward;
                }
            }
            assert_eq!(env.state.mistakes, 0);
            assert_eq!(reward, -env.cost() as f32 - phi);
            let out = tools::parse_output(&env.input, &env.output).unwrap();
            assert_eq!(tools::evaluate(&env.input, &out).verdict(), &Ok(env.cost()));
        }
    }
    #[test]
    fn legality_limit_finish_and_action_roundtrip() {
        let config = Ahc074EnvConfig {
            max_moves_per_order: 1,
            shaping_coef: 0.0,
            ..config()
        };
        let mut env = Ahc074Env::from_seed(1, &config).unwrap();
        assert!(env.validate_action(FINISH + 1).is_err());
        for action in 0..FINISH {
            let (k, d) = env.decode_move(action).unwrap();
            assert_eq!(encode_move(&env.state.order, k, d), action);
        }
        let hidden = (0..LOCAL).find(|&k| env.state.display().1[k] == 0).unwrap();
        assert!(env
            .validate_action(encode_move(&env.state.order, hidden, 0))
            .is_err());
        let action = env.teacher_plan()[0];
        env.step(action).unwrap();
        assert!(env.completed_orders() >= 1);
        env.step(FINISH).unwrap();
        assert_eq!(env.active_group, 1);
        assert_eq!(env.completed_orders(), 1);
    }
    #[test]
    fn group_schedule_is_enforced_for_any_policy() {
        let mut env = Ahc074Env::from_seed(0, &config()).unwrap();
        assert!(env.validate_action(FINISH + 1).is_err());
        for group in 0..GROUPS {
            assert_eq!(env.active_group, group);
            assert_eq!(env.completed_orders(), 0);
            let (paper, _) = env.decode_move(0).unwrap();
            assert_eq!(group_of(paper), group);
            env.step(FINISH).unwrap();
        }
        assert_eq!(env.completed_orders(), 1);
        assert_eq!(env.active_group, 0);
        assert_eq!(env.state.moves, 0); // Group stops are not official paper moves.
    }
    #[test]
    fn design_is_reproducible_and_does_not_read_future_requests() {
        let a = Ahc074Env::from_seed(3, &config()).unwrap();
        let mut input = a.input.clone();
        input.requests[1..].fill(0);
        let b = Ahc074Env::new(input, &config()).unwrap();
        assert_eq!(a.design, b.design);
        assert!(a.state.plates[USED..].iter().all(|p| p.opaque == 0));
        let factory = Ahc074Factory::from_config(serde_json::json!({})).unwrap();
        for tensor in factory.spec().observations {
            let mut x = vec![0; tensor.bytes_per_env().unwrap()];
            let mut y = x.clone();
            a.write_observation(&tensor.name, &mut x).unwrap();
            b.write_observation(&tensor.name, &mut y).unwrap();
            assert_eq!(x, y);
        }
    }
}
