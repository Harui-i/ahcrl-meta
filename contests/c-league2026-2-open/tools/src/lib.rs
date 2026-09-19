use rand::prelude::*;
use std::ops::RangeBounds;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    pub n: usize,
    pub target: Vec<Vec<bool>>,
}

impl std::fmt::Display for Input {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "{}", self.n)?;
        for row in &self.target {
            for &cell in row {
                write!(f, "{}", if cell { 'o' } else { '.' })?;
            }
            writeln!(f)?;
        }
        Ok(())
    }
}

pub fn parse_input(text: &str) -> Input {
    let mut tokens = text.split_whitespace();
    let n = tokens.next().unwrap().parse().unwrap();
    let target = (0..n)
        .map(|_| tokens.next().unwrap().chars().map(|c| c == 'o').collect())
        .collect();
    Input { n, target }
}

fn abbreviate(s: &str) -> String {
    if s.chars().count() <= 40 {
        s.to_owned()
    } else {
        format!("{}...", s.chars().take(40).collect::<String>())
    }
}

fn read<T: Copy + PartialOrd + std::fmt::Display + std::str::FromStr, R: RangeBounds<T>>(
    token: Option<&str>,
    range: R,
) -> Result<T, String> {
    let Some(token) = token else {
        return Err("Unexpected EOF".to_owned());
    };
    let Ok(value) = token.parse::<T>() else {
        return Err(format!("Parse error: {}", abbreviate(token)));
    };
    if range.contains(&value) {
        Ok(value)
    } else {
        Err(format!("Out of range: {}", abbreviate(token)))
    }
}

#[derive(Clone, Debug, Default)]
pub struct GenOption {}

impl GenOption {
    pub fn set_i32(&mut self, name: &str, _value: i32) -> Result<(), String> {
        Err(format!("Unknown generator option: {}", name))
    }
}

pub fn generate(seed: u64, _option: &GenOption) -> Input {
    let mut rng = rand_chacha::ChaCha20Rng::seed_from_u64(seed);
    let n = 30;
    let p = rng.random_range(0.35..=0.65);
    let target = (0..n)
        .map(|_| (0..n).map(|_| rng.random_bool(p)).collect())
        .collect();
    Input { n, target }
}

#[derive(Clone, Copy, Debug)]
pub struct Operation {
    pub d: usize,
    pub k: usize,
}

#[derive(Clone, Debug)]
pub struct Output {
    pub operations: Vec<Operation>,
}

pub fn parse_output(input: &Input, text: &str) -> Result<Output, String> {
    let mut tokens = text.split_whitespace();
    let mut operations = Vec::new();
    while let Some(token) = tokens.next() {
        if operations.len() == input.n * input.n {
            return Err(format!(
                "Too many operations (maximum {})",
                input.n * input.n
            ));
        }
        let d = read(Some(token), 0..4)?;
        let k = read(tokens.next(), 0..input.n)?;
        operations.push(Operation { d, k });
    }
    Ok(Output { operations })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct State {
    pub occupied: Vec<Vec<bool>>,
}

impl State {
    pub fn new(input: &Input) -> Self {
        Self {
            occupied: vec![vec![false; input.n]; input.n],
        }
    }

    pub fn apply(&mut self, op: Operation) -> Result<(usize, usize), String> {
        let n = self.occupied.len();
        let (mut i, mut j, di, dj) = match op.d {
            0 => (op.k, 0, 0, 1),
            1 => (op.k, n - 1, 0, -1),
            2 => (0, op.k, 1, 0),
            3 => (n - 1, op.k, -1, 0),
            _ => return Err("Invalid direction".to_owned()),
        };
        if self.occupied[i][j] {
            return Err(format!("Entrance ({}, {}) is occupied", i, j));
        }
        loop {
            let ni = i as i32 + di;
            let nj = j as i32 + dj;
            if ni < 0 || nj < 0 || ni >= n as i32 || nj >= n as i32 {
                break;
            }
            let (ni, nj) = (ni as usize, nj as usize);
            if self.occupied[ni][nj] {
                break;
            }
            (i, j) = (ni, nj);
        }
        self.occupied[i][j] = true;
        Ok((i, j))
    }

    pub fn penalties(&self, input: &Input) -> (usize, usize) {
        let (mut empty, mut extra) = (0, 0);
        for i in 0..input.n {
            for j in 0..input.n {
                if input.target[i][j] && !self.occupied[i][j] {
                    empty += 1;
                } else if !input.target[i][j] && self.occupied[i][j] {
                    extra += 1;
                }
            }
        }
        (empty, extra)
    }

    pub fn score(&self, input: &Input) -> i64 {
        let (empty, extra) = self.penalties(input);
        (input.n * input.n - empty - extra + 1) as i64
    }
}

pub struct Evaluation {
    verdict: Result<i64, String>,
}

impl Evaluation {
    pub fn verdict(&self) -> &Result<i64, String> {
        &self.verdict
    }
}

pub fn evaluate(input: &Input, out: &Output) -> Evaluation {
    let mut state = State::new(input);
    for (t, &op) in out.operations.iter().enumerate() {
        if let Err(error) = state.apply(op) {
            return Evaluation {
                verdict: Err(format!("Operation {}: {}", t, error)),
            };
        }
    }
    Evaluation {
        verdict: Ok(state.score(input)),
    }
}

pub mod vis;
