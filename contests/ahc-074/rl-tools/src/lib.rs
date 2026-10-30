use ahcrl_env_core::{
    write_f32_slice, write_i64_slice, ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome,
    TensorSpec, VisualizerData, PROTOCOL_VERSION,
};
use serde::Deserialize;
use serde_json::Value;
use tools::{Action, Input, Plate, State};

pub const N: usize = 64;
pub const K: usize = 192;
pub const FINISH: u32 = (K * K) as u32;

pub struct Ahc074Factory {
    config: Ahc074EnvConfig,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc074EnvConfig {
    pub paper_design: String,
    pub shaping_coef: f32,
    pub max_moves_per_order: usize,
}
impl Default for Ahc074EnvConfig {
    fn default() -> Self {
        Self {
            paper_design: "frequent_four".into(),
            shaping_coef: 1.0,
            max_moves_per_order: 2 * K,
        }
    }
}
impl Ahc074EnvConfig {
    fn validate(&self) -> Result<(), String> {
        if !matches!(self.paper_design.as_str(), "frequent_four" | "basic") {
            return Err("unknown paper_design".into());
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

/// Paper IDs are initial stack positions: optional block papers, then bit papers.
pub fn design(input: &Input, name: &str) -> Vec<Plate> {
    let mut plates = Vec::with_capacity(K);
    for group in 0..16 {
        let mut counts = [0_usize; 16];
        for a in &input.A {
            let bits = tools::mask(a, b'1');
            counts[((bits >> (group * 4)) & 15) as usize] += 1;
        }
        let mut patterns: Vec<usize> = (0..16).collect();
        patterns.sort_by_key(|&p| (std::cmp::Reverse(counts[p]), p));
        for &p in &patterns[..4] {
            plates.push(Plate {
                opaque: if name == "basic" {
                    0
                } else {
                    15 << (group * 4)
                },
                black: if name == "basic" {
                    0
                } else {
                    (p as u64) << (group * 4)
                },
            });
        }
    }
    for j in 0..N {
        for color in 0..2 {
            plates.push(Plate {
                opaque: 1 << j,
                black: (color as u64) << j,
            });
        }
    }
    plates
}

pub struct Ahc074Env {
    input: Input,
    state: State,
    config: Ahc074EnvConfig,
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
                spec("plates", DType::U8, &[K, N]),
                spec("positions", DType::I64, &[K]),
                spec("target", DType::U8, &[N]),
                spec("global", DType::F32, &[4]),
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
            input,
            config: config.clone(),
            order_moves: 0,
            inference_calls: 0,
            order_output: vec![],
            output: String::new(),
        };
        for p in design(&env.input, &config.paper_design) {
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
        env.finish_matching()?;
        Ok(env)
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
        Ok(())
    }
    fn finish_matching(&mut self) -> Result<(), String> {
        while !self.done() && self.mismatch() == 0 {
            self.finish()?;
        }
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
        let k = action as usize / K;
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
            self.finish()?;
        } else {
            let (k, d) = (action as usize / K, action as usize % K);
            self.apply(Action::Move(k, d))?;
            self.order_output.push((k, d));
            self.order_moves += 1;
            if self.mismatch() == 0 || self.order_moves >= self.config.max_moves_per_order {
                self.finish()?;
            }
        }
        self.finish_matching()?;
        let reward =
            -(self.cost() - before) as f32 + self.config.shaping_coef * (self.potential() - phi);
        Ok(self.outcome(reward))
    }
    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        match name {
            "plates" => {
                if destination.len() != K * N {
                    return Err("plates size mismatch".into());
                }
                for (k, p) in self.state.plates.iter().enumerate() {
                    for j in 0..N {
                        destination[k * N + j] = if p.opaque & (1 << j) == 0 {
                            0
                        } else {
                            1 + u8::from(p.black & (1 << j) != 0)
                        };
                    }
                }
                Ok(())
            }
            "positions" => {
                let mut positions = vec![0; K];
                for (pos, &k) in self.state.order.iter().enumerate() {
                    positions[k] = pos as i64;
                }
                write_i64_slice(&positions, destination)
            }
            "target" => {
                if destination.len() != N {
                    return Err("target size mismatch".into());
                }
                for (j, value) in destination.iter_mut().enumerate() {
                    *value = ((self.target() >> j) & 1) as u8;
                }
                Ok(())
            }
            "global" => write_f32_slice(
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
            ),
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
    fn baseline(env: &Ahc074Env) -> u32 {
        let (display, exposed) = env.state.display();
        if let Some(k) = (0..64).find(|&k| exposed[k] != 0) {
            return (k * K + K - 1) as u32;
        }
        let j = (display ^ env.target()).trailing_zeros() as usize;
        let k = (64 + 2 * j..66 + 2 * j).find(|&k| exposed[k] != 0).unwrap();
        (k * K + K - 1) as u32
    }
    #[test]
    fn baseline_reaches_all_targets_and_official_score_matches() {
        for name in ["basic", "frequent_four"] {
            let config = Ahc074EnvConfig {
                paper_design: name.into(),
                ..Default::default()
            };
            let mut env = Ahc074Env::from_seed(0, &config).unwrap();
            let initial_phi = env.potential();
            let mut reward = 0.0;
            let mut previous = env.state.completed;
            let mut order_steps = 0;
            while !env.done() {
                reward += env.step(baseline(&env)).unwrap().reward;
                order_steps += 1;
                if env.state.completed != previous {
                    assert!(order_steps <= 128);
                    previous = env.state.completed;
                    order_steps = 0;
                }
            }
            assert_eq!(env.state.mistakes, 0);
            assert_eq!(reward, -env.cost() as f32 - initial_phi);
            let out = tools::parse_output(&env.input, &env.output).unwrap();
            assert_eq!(tools::evaluate(&env.input, &out).verdict(), &Ok(env.cost()));
        }
    }
    #[test]
    fn legality_limit_finish_and_continuity() {
        let config = Ahc074EnvConfig {
            max_moves_per_order: 1,
            shaping_coef: 0.0,
            ..Default::default()
        };
        let mut env = Ahc074Env::from_seed(1, &config).unwrap();
        assert!(env.validate_action(FINISH + 1).is_err());
        let hidden = env.state.display().1.iter().position(|&e| e == 0).unwrap();
        assert!(env.validate_action((hidden * K) as u32).is_err());
        let visible = env.state.display().1.iter().position(|&e| e != 0).unwrap();
        let result = env.step((visible * K + K - 1) as u32).unwrap();
        assert_eq!(result.reward, -385.0);
        assert_eq!(env.state.completed, 1);
        assert_eq!(env.state.order[K - 1], visible);
        assert!(!result.done);
        env.step(FINISH).unwrap();
        assert_eq!(env.state.completed, 2);
    }
    #[test]
    fn future_requests_do_not_change_observation() {
        let a = Ahc074Env::from_seed(3, &Default::default()).unwrap();
        let mut input = a.input.clone();
        input.requests[1..].fill(0);
        let b = Ahc074Env::new(input, &Default::default()).unwrap();
        let factory = Ahc074Factory::from_config(serde_json::json!({})).unwrap();
        for tensor in factory.spec().observations {
            let mut x = vec![0; tensor.bytes_per_env().unwrap()];
            let mut y = x.clone();
            a.write_observation(&tensor.name, &mut x).unwrap();
            b.write_observation(&tensor.name, &mut y).unwrap();
            assert_eq!(x, y);
        }
    }
    #[test]
    fn design_ties_and_paper_coverage() {
        let input = tools::generate(7, &Default::default());
        let plates = design(&input, "frequent_four");
        assert_eq!(plates.len(), K);
        for j in 0..N {
            assert_eq!(plates[64 + 2 * j].opaque, 1 << j);
            assert_eq!(plates[65 + 2 * j].black, 1 << j);
        }
        let mut tied = input;
        tied.A = (0..256).map(|i| format!("{:064b}", i)).collect();
        let p = design(&tied, "frequent_four");
        assert_eq!(p[0].black, 0);
        assert_eq!(p[1].black, 1);
    }
}
