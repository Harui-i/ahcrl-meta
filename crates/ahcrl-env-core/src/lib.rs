use std::collections::HashSet;
use std::fs::OpenOptions;
use std::io::{self, BufRead, Write};
use std::path::Path;

use memmap2::{MmapMut, MmapOptions};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PROTOCOL_VERSION: u32 = 4;

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DType {
    F16,
    F32,
    I64,
    U8,
}

impl DType {
    pub const fn item_size(self) -> usize {
        match self {
            Self::F16 => std::mem::size_of::<u16>(),
            Self::F32 => std::mem::size_of::<f32>(),
            Self::I64 => std::mem::size_of::<i64>(),
            Self::U8 => std::mem::size_of::<u8>(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, dtype: DType, shape: impl Into<Vec<usize>>) -> Self {
        Self {
            name: name.into(),
            dtype,
            shape: shape.into(),
        }
    }

    pub fn u8(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self::new(name, DType::U8, shape)
    }

    pub fn f32(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self::new(name, DType::F32, shape)
    }

    pub fn f16(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self::new(name, DType::F16, shape)
    }

    pub fn i64(name: impl Into<String>, shape: impl Into<Vec<usize>>) -> Self {
        Self::new(name, DType::I64, shape)
    }

    pub fn elements_per_env(&self) -> Result<usize, String> {
        self.shape.iter().try_fold(1_usize, |size, &dimension| {
            if dimension == 0 {
                return Err(format!("tensor {} has a zero dimension", self.name));
            }
            size.checked_mul(dimension)
                .ok_or_else(|| format!("tensor {} is too large", self.name))
        })
    }

    pub fn bytes_per_env(&self) -> Result<usize, String> {
        self.elements_per_env()?
            .checked_mul(self.dtype.item_size())
            .ok_or_else(|| format!("tensor {} is too large", self.name))
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct EnvSpec {
    pub protocol_version: u32,
    pub observations: Vec<TensorSpec>,
    pub metrics: Vec<TensorSpec>,
}

impl EnvSpec {
    pub fn new(observations: Vec<TensorSpec>, metrics: Vec<TensorSpec>) -> Self {
        Self {
            protocol_version: PROTOCOL_VERSION,
            observations,
            metrics,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.protocol_version != PROTOCOL_VERSION {
            return Err(format!(
                "unsupported protocol version {}, expected {}",
                self.protocol_version, PROTOCOL_VERSION
            ));
        }
        if self.observations.is_empty() {
            return Err("at least one observation tensor is required".to_owned());
        }
        let mut names = HashSet::new();
        for tensor in self.observations.iter().chain(&self.metrics) {
            if tensor.name.is_empty() {
                return Err("tensor names must not be empty".to_owned());
            }
            if matches!(tensor.name.as_str(), "reward" | "done" | "score") {
                return Err(format!("tensor name {} is reserved", tensor.name));
            }
            if !names.insert(tensor.name.clone()) {
                return Err(format!("duplicate tensor name {}", tensor.name));
            }
            tensor.bytes_per_env()?;
        }
        Ok(())
    }

    pub fn batch_bytes(&self, num_envs: usize) -> Result<usize, String> {
        let tensor_bytes =
            self.observations
                .iter()
                .chain(&self.metrics)
                .try_fold(0_usize, |total, tensor| {
                    let size = tensor
                        .bytes_per_env()?
                        .checked_mul(num_envs)
                        .ok_or_else(|| "batch is too large".to_owned())?;
                    total
                        .checked_add(size)
                        .ok_or_else(|| "batch is too large".to_owned())
                })?;
        let required_bytes = num_envs
            .checked_mul(std::mem::size_of::<f32>() + 1 + std::mem::size_of::<i64>())
            .ok_or_else(|| "batch is too large".to_owned())?;
        tensor_bytes
            .checked_add(required_bytes)
            .ok_or_else(|| "batch is too large".to_owned())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOutcome {
    pub reward: f32,
    pub done: bool,
    pub score: i64,
}

pub trait ContestEnv: Send {
    /// Independent scratch state for tree search; normal environments need not support it.
    fn fork_for_search(&self) -> Result<Self, String>
    where
        Self: Sized,
    {
        Err("tree search is unsupported for this environment".to_owned())
    }
    fn validate_action(&self, action: u32) -> Result<(), String>;
    /// Returns the values reported immediately after constructing or resetting this environment.
    fn initial_outcome(&self) -> StepOutcome;
    /// Advances the environment once and returns the values reported for this transition.
    fn step(&mut self, action: u32) -> Result<StepOutcome, String>;
    /// Prepares any cached data shared by this environment's observation tensors.
    fn prepare_observation(&mut self) -> Result<(), String> {
        Ok(())
    }
    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String>;
    /// Pack a U8 boolean observation into little-endian bits for search IPC.
    fn write_packed_observation(
        &self,
        name: &str,
        elements: usize,
        destination: &mut [u8],
    ) -> Result<(), String> {
        if destination.len() != elements.div_ceil(8) {
            return Err("packed observation size mismatch".to_owned());
        }
        let mut mask = vec![0_u8; elements];
        self.write_observation(name, &mut mask)?;
        destination.fill(0);
        for (index, &legal) in mask.iter().enumerate() {
            destination[index / 8] |= u8::from(legal != 0) << (index % 8);
        }
        Ok(())
    }
    fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String>;

    fn visualizer_data(&self) -> Result<VisualizerData, String> {
        Err("visualizer data is unsupported for this environment".to_owned())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct VisualizerData {
    pub input: String,
    pub output: String,
}

pub trait EnvFactory: Send + Sync + Sized {
    type Env: ContestEnv;

    fn from_config(config: Value) -> Result<Self, String>;
    fn spec(&self) -> EnvSpec;
    fn create(&self, seed: u64) -> Result<Self::Env, String>;
}

pub struct VecEnvServer<F: EnvFactory> {
    factory: F,
    spec: EnvSpec,
    num_envs: usize,
    envs: Vec<F::Env>,
    outcomes: Vec<StepOutcome>,
    pool: ThreadPool,
    batch_size: usize,
    batch_buffer: Vec<u8>,
    layouts: Vec<TensorLayout>,
    outcome_offset: usize,
}

#[derive(Clone)]
struct TensorLayout {
    tensor: TensorSpec,
    metric: bool,
    offset: usize,
    bytes_per_env: usize,
}

impl<F: EnvFactory> VecEnvServer<F> {
    pub fn new(factory: F, num_envs: usize) -> Result<Self, String> {
        Self::new_with_workers(factory, num_envs, 0)
    }

    pub fn new_with_workers(factory: F, num_envs: usize, workers: usize) -> Result<Self, String> {
        if num_envs == 0 {
            return Err("num_envs must be positive".to_owned());
        }
        let spec = factory.spec();
        spec.validate()?;
        let batch_size = spec.batch_bytes(num_envs)?;
        let mut layouts = Vec::with_capacity(spec.observations.len() + spec.metrics.len());
        let mut offset = 0;
        for tensor in &spec.observations {
            let bytes_per_env = tensor.bytes_per_env()?;
            layouts.push(TensorLayout {
                tensor: tensor.clone(),
                metric: false,
                offset,
                bytes_per_env,
            });
            offset += bytes_per_env * num_envs;
        }
        let outcome_offset = offset;
        offset += num_envs * (std::mem::size_of::<f32>() + 1 + std::mem::size_of::<i64>());
        for tensor in &spec.metrics {
            let bytes_per_env = tensor.bytes_per_env()?;
            layouts.push(TensorLayout {
                tensor: tensor.clone(),
                metric: true,
                offset,
                bytes_per_env,
            });
            offset += bytes_per_env * num_envs;
        }
        debug_assert_eq!(offset, batch_size);
        let workers = worker_count(workers, num_envs);
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .map_err(|error| format!("failed to create environment worker pool: {error}"))?;
        Ok(Self {
            factory,
            spec,
            num_envs,
            envs: Vec::new(),
            outcomes: Vec::new(),
            pool,
            batch_size,
            batch_buffer: vec![0; batch_size],
            layouts,
            outcome_offset,
        })
    }

    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    pub fn reset_all(&mut self, seed_start: u64, seed_stride: u64) -> Result<(), String> {
        let seeds = (0..self.num_envs)
            .map(|env_id| seed_for(seed_start, seed_stride, env_id))
            .collect::<Result<Vec<_>, _>>()?;
        let replacements = self.pool.install(|| {
            seeds
                .par_iter()
                .enumerate()
                .map(|(env_id, &seed)| {
                    self.factory
                        .create(seed)
                        .map(|env| (env.initial_outcome(), env))
                        .map_err(|error| format!("env {env_id}: {error}"))
                })
                .collect::<Vec<_>>()
        });
        let replacements = collect_ordered(replacements)?;
        self.outcomes = replacements.iter().map(|(outcome, _)| *outcome).collect();
        self.envs = replacements.into_iter().map(|(_, env)| env).collect();
        Ok(())
    }

    pub fn reset_mask(
        &mut self,
        mask: &[u8],
        seed_start: u64,
        seed_stride: u64,
    ) -> Result<(), String> {
        self.require_initialized()?;
        if mask.len() != self.num_envs {
            return Err(format!(
                "reset mask length must be {}, got {}",
                self.num_envs,
                mask.len()
            ));
        }
        if let Some(value) = mask.iter().find(|&&value| value > 1) {
            return Err(format!("reset mask contains invalid byte {value}"));
        }
        let reset_ids = mask
            .iter()
            .enumerate()
            .filter_map(|(env_id, &reset)| (reset != 0).then_some(env_id))
            .collect::<Vec<_>>();
        let seeds = reset_ids
            .iter()
            .map(|&env_id| seed_for(seed_start, seed_stride, env_id))
            .collect::<Result<Vec<_>, _>>()?;
        let replacements = self.pool.install(|| {
            reset_ids
                .par_iter()
                .zip(seeds.par_iter())
                .map(|(&env_id, &seed)| {
                    self.factory
                        .create(seed)
                        .map(|env| (env_id, env.initial_outcome(), env))
                        .map_err(|error| format!("env {env_id}: {error}"))
                })
                .collect::<Vec<_>>()
        });
        let replacements = collect_ordered(replacements)?;
        for (env_id, outcome, replacement) in replacements {
            self.envs[env_id] = replacement;
            self.outcomes[env_id] = outcome;
        }
        Ok(())
    }

    pub fn validate_actions(&mut self, actions: &[u32]) -> Result<(), String> {
        self.require_initialized()?;
        if actions.len() != self.num_envs {
            return Err(format!(
                "action count must be {}, got {}",
                self.num_envs,
                actions.len()
            ));
        }
        let results = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .enumerate()
                .map(|(env_id, (env, &action))| {
                    env.validate_action(action)
                        .map_err(|error| format!("env {env_id}: {error}"))
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(results).map(|_| ())
    }

    pub fn step(&mut self, actions: &[u32]) -> Result<(), String> {
        self.validate_actions(actions)?;
        self.step_validated(actions)
    }

    fn step_validated(&mut self, actions: &[u32]) -> Result<(), String> {
        let results = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(self.outcomes.par_iter_mut())
                .zip(actions.par_iter())
                .enumerate()
                .map(|(env_id, ((env, outcome), &action))| {
                    env.step(action)
                        .map(|next_outcome| *outcome = next_outcome)
                        .map_err(|error| format!("internal step failure in env {env_id}: {error}"))
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(results).map(|_| ())
    }

    /// Advance only the environments selected by `mask`.
    ///
    /// This is primarily useful for finite evaluation batches: environments that
    /// have already finished can remain in the batch without requiring a reset.
    pub fn step_mask(&mut self, mask: &[u8], actions: &[u32]) -> Result<(), String> {
        self.require_initialized()?;
        if mask.len() != self.num_envs {
            return Err(format!(
                "step mask length must be {}, got {}",
                self.num_envs,
                mask.len()
            ));
        }
        if actions.len() != self.num_envs {
            return Err(format!(
                "action count must be {}, got {}",
                self.num_envs,
                actions.len()
            ));
        }
        if let Some(value) = mask.iter().find(|&&value| value > 1) {
            return Err(format!("step mask contains invalid byte {value}"));
        }
        let validation = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(mask.par_iter())
                .zip(actions.par_iter())
                .enumerate()
                .map(|(env_id, ((env, &selected), &action))| {
                    (selected == 0).then_some(()).map_or_else(
                        || {
                            env.validate_action(action)
                                .map_err(|error| format!("env {env_id}: {error}"))
                        },
                        Ok,
                    )
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(validation)?;
        let results = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(self.outcomes.par_iter_mut())
                .zip(mask.par_iter())
                .zip(actions.par_iter())
                .enumerate()
                .map(|(env_id, (((env, outcome), &selected), &action))| {
                    if selected != 0 {
                        env.step(action)
                            .map(|next_outcome| *outcome = next_outcome)
                            .map_err(|error| {
                                format!("internal step failure in env {env_id}: {error}")
                            })
                    } else {
                        Ok(())
                    }
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(results).map(|_| ())
    }

    pub fn visualizer_data(&self) -> Result<Vec<VisualizerData>, String> {
        self.require_initialized()?;
        self.envs
            .iter()
            .enumerate()
            .map(|(env_id, env)| {
                env.visualizer_data()
                    .map_err(|error| format!("env {env_id}: {error}"))
            })
            .collect()
    }

    /// Encode into the server-owned fixed buffer and return its stable view.
    pub fn encode_batch(&mut self) -> Result<&[u8], String> {
        let mut output = std::mem::take(&mut self.batch_buffer);
        let result = self.encode_batch_into(&mut output);
        self.batch_buffer = output;
        result.map(|()| self.batch_buffer.as_slice())
    }

    /// Encode one batch into an exact-size caller-provided destination.
    pub fn encode_batch_into(&mut self, destination: &mut [u8]) -> Result<(), String> {
        self.require_initialized()?;
        if destination.len() != self.batch_size {
            return Err(format!(
                "batch destination has {} bytes, expected {}",
                destination.len(),
                self.batch_size
            ));
        }
        self.prepare_observations()?;
        self.encode_batch_into_prepared(destination)
    }

    fn encode_batch_into_prepared(&mut self, destination: &mut [u8]) -> Result<(), String> {
        for index in 0..self.layouts.len() {
            self.encode_layout(index, destination)?;
        }
        self.encode_outcomes(destination);
        Ok(())
    }

    fn prepare_observations(&mut self) -> Result<(), String> {
        let results = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .enumerate()
                .map(|(env_id, env)| {
                    env.prepare_observation().map_err(|error| {
                        format!("failed to prepare observation for env {env_id}: {error}")
                    })
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(results).map(|_| ())
    }

    fn encode_layout(&mut self, index: usize, output: &mut [u8]) -> Result<(), String> {
        let layout = &self.layouts[index];
        let bytes_per_env = layout.bytes_per_env;
        let offset = layout.offset;
        let size = bytes_per_env * self.num_envs;
        let end = offset + size;
        let destination = output
            .get_mut(offset..end)
            .ok_or_else(|| "batch destination is too small".to_owned())?;
        let results = self.pool.install(|| {
            self.envs
                .par_iter_mut()
                .zip(destination.par_chunks_mut(bytes_per_env))
                .enumerate()
                .map(|(env_id, (env, destination))| {
                    let result = if layout.metric {
                        env.write_metric(&layout.tensor.name, destination)
                    } else {
                        env.write_observation(&layout.tensor.name, destination)
                    };
                    result.map_err(|error| {
                        format!(
                            "failed to encode {} for env {env_id}: {error}",
                            layout.tensor.name
                        )
                    })
                })
                .collect::<Vec<_>>()
        });
        collect_ordered(results).map(|_| ())
    }

    fn encode_outcomes(&self, output: &mut [u8]) {
        let reward_start = self.outcome_offset;
        let reward_end = reward_start + self.num_envs * std::mem::size_of::<f32>();
        let reward_output = &mut output[reward_start..reward_end];
        let outcomes = &self.outcomes;
        self.pool.install(|| {
            reward_output
                .par_chunks_mut(std::mem::size_of::<f32>())
                .zip(outcomes.par_iter())
                .for_each(|(destination, outcome)| {
                    destination.copy_from_slice(&outcome.reward.to_le_bytes())
                });
        });
        let done_start = reward_end;
        let done_end = done_start + self.num_envs;
        let done_output = &mut output[done_start..done_end];
        self.pool.install(|| {
            done_output
                .par_iter_mut()
                .zip(outcomes.par_iter())
                .for_each(|(destination, outcome)| *destination = u8::from(outcome.done));
        });
        let score_start = done_end;
        let score_end = score_start + self.num_envs * std::mem::size_of::<i64>();
        let score_output = &mut output[score_start..score_end];
        self.pool.install(|| {
            score_output
                .par_chunks_mut(std::mem::size_of::<i64>())
                .zip(outcomes.par_iter())
                .for_each(|(destination, outcome)| {
                    destination.copy_from_slice(&outcome.score.to_le_bytes())
                });
        });
    }

    fn require_initialized(&self) -> Result<(), String> {
        if self.envs.len() != self.num_envs {
            Err("environment has not been reset".to_owned())
        } else {
            Ok(())
        }
    }
}

fn worker_count(requested_workers: usize, num_envs: usize) -> usize {
    let available = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    let desired = if requested_workers == 0 {
        available
    } else {
        requested_workers
    };
    desired.min(num_envs).max(1)
}

fn collect_ordered<T>(results: Vec<Result<T, String>>) -> Result<Vec<T>, String> {
    results.into_iter().collect()
}

fn seed_for(seed_start: u64, seed_stride: u64, env_id: usize) -> Result<u64, String> {
    let offset = seed_stride
        .checked_mul(env_id as u64)
        .ok_or_else(|| "seed overflow".to_owned())?;
    seed_start
        .checked_add(offset)
        .ok_or_else(|| "seed overflow".to_owned())
}

#[derive(Deserialize)]
struct InitRequest {
    protocol_version: u32,
    num_envs: usize,
    env_workers: usize,
    config: Value,
}

pub fn run_server<F: EnvFactory>() -> Result<(), String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    run_server_with_io::<F, _, _>(stdin.lock(), stdout.lock())
}

pub fn server_main<F: EnvFactory>() {
    if let Err(error) = run_server::<F>() {
        eprintln!("ahcrl env server failed: {error}");
        std::process::exit(1);
    }
}

pub fn run_server_with_io<F, R, W>(mut reader: R, mut writer: W) -> Result<(), String>
where
    F: EnvFactory,
    R: BufRead,
    W: Write,
{
    let mut server: Option<VecEnvServer<F>> = None;
    let mut shared_batch: Option<MmapMut> = None;
    let mut generation = 0_u64;
    let mut search_nodes: Vec<F::Env> = Vec::new();
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|error| format!("failed to read command: {error}"))?;
        if read == 0 {
            return if server.is_some() {
                Err("stdin closed before QUIT".to_owned())
            } else {
                Err("stdin closed before INIT".to_owned())
            };
        }
        let line = line.trim_end_matches(['\r', '\n']);
        let mut parts = line.split_whitespace();
        let command = parts.next().unwrap_or_default();
        match command {
            "SEARCH_BEGIN" => {
                let Some(server) = server.as_ref() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                server.require_initialized()?;
                match server
                    .envs
                    .iter()
                    .map(ContestEnv::fork_for_search)
                    .collect()
                {
                    Ok(nodes) => search_nodes = nodes,
                    Err(error) => {
                        send_error(&mut writer, &error)?;
                        continue;
                    }
                }
                writeln!(writer, "OK_SEARCH_BEGIN {}", search_nodes.len())
                    .and_then(|()| writer.flush())
                    .map_err(|error| error.to_string())?;
            }
            "SEARCH_END" => {
                search_nodes.clear();
                writer
                    .write_all(b"OK_SEARCH_END\n")
                    .and_then(|()| writer.flush())
                    .map_err(|error| error.to_string())?;
            }
            "SEARCH_EXPAND" | "SEARCH_EXPAND_PACKED" => {
                let packed = command == "SEARCH_EXPAND_PACKED";
                let Some(count) = parse_single_usize(parts).filter(|&count| count > 0) else {
                    send_error(&mut writer, "SEARCH_EXPAND requires a positive row count")?;
                    continue;
                };
                let Some(server) = server.as_ref() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let mut payload = vec![0_u8; count.checked_mul(8).ok_or("search batch too large")?];
                reader
                    .read_exact(&mut payload)
                    .map_err(|error| error.to_string())?;
                let requests: Vec<(usize, u32)> = payload
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|row| {
                        (
                            u32::from_le_bytes(row[..4].try_into().unwrap()) as usize,
                            u32::from_le_bytes(row[4..].try_into().unwrap()),
                        )
                    })
                    .collect();
                if requests
                    .iter()
                    .any(|&(parent, _)| parent >= search_nodes.len())
                {
                    send_error(&mut writer, "invalid search parent handle")?;
                    continue;
                }
                let forks = requests
                    .iter()
                    .map(|&(parent, action)| {
                        search_nodes[parent]
                            .fork_for_search()
                            .map(|env| (env, action))
                    })
                    .collect::<Vec<_>>();
                let results = server.pool.install(|| {
                    forks
                        .into_par_iter()
                        .map(|fork| {
                            let (mut env, action) = fork?;
                            env.validate_action(action)?;
                            let outcome = env.step(action)?;
                            env.prepare_observation()?;
                            Ok((env, outcome))
                        })
                        .collect::<Vec<Result<_, String>>>()
                });
                let mut expanded = match collect_ordered(results) {
                    Ok(expanded) => expanded,
                    Err(error) => {
                        send_error(&mut writer, &error)?;
                        continue;
                    }
                };
                let packed_mask = |spec: &TensorSpec| {
                    packed
                        && spec.dtype == DType::U8
                        && matches!(spec.name.as_str(), "action_mask" | "mask")
                };
                let mut batch_size = server.spec.batch_bytes(count)?;
                for spec in &server.spec.observations {
                    if packed_mask(spec) {
                        let size = spec.bytes_per_env()?;
                        batch_size -= (size - size.div_ceil(8)) * count;
                    }
                }
                let mut bytes = vec![0_u8; batch_size];
                let mut offset = 0;
                for spec in &server.spec.observations {
                    let size = spec.bytes_per_env()?;
                    if packed_mask(spec) {
                        let packed_size = size.div_ceil(8);
                        let output = &mut bytes[offset..offset + packed_size * count];
                        let results = server.pool.install(|| {
                            expanded
                                .par_iter_mut()
                                .zip(output.par_chunks_mut(packed_size))
                                .map(|((env, _), destination)| {
                                    env.write_packed_observation(&spec.name, size, destination)
                                })
                                .collect::<Vec<_>>()
                        });
                        collect_ordered(results)?;
                        offset += packed_size * count;
                        continue;
                    }
                    let output = &mut bytes[offset..offset + size * count];
                    let results = server.pool.install(|| {
                        expanded
                            .par_iter_mut()
                            .zip(output.par_chunks_mut(size))
                            .map(|((env, _), destination)| {
                                env.write_observation(&spec.name, destination)
                            })
                            .collect::<Vec<_>>()
                    });
                    collect_ordered(results)?;
                    offset += size * count;
                }
                for (_, outcome) in &expanded {
                    bytes[offset..offset + 4].copy_from_slice(&outcome.reward.to_le_bytes());
                    offset += 4;
                }
                for (_, outcome) in &expanded {
                    bytes[offset] = u8::from(outcome.done);
                    offset += 1;
                }
                for (_, outcome) in &expanded {
                    bytes[offset..offset + 8].copy_from_slice(&outcome.score.to_le_bytes());
                    offset += 8;
                }
                for spec in &server.spec.metrics {
                    let size = spec.bytes_per_env()?;
                    for (env, _) in &expanded {
                        env.write_metric(&spec.name, &mut bytes[offset..offset + size])?;
                        offset += size;
                    }
                }
                writeln!(
                    writer,
                    "{} {} {}",
                    if packed {
                        "OK_SEARCH_PACKED"
                    } else {
                        "OK_SEARCH_BATCH"
                    },
                    search_nodes.len(),
                    bytes.len()
                )
                .and_then(|()| writer.write_all(&bytes))
                .and_then(|()| writer.write_all(b"\n"))
                .and_then(|()| writer.flush())
                .map_err(|error| error.to_string())?;
                search_nodes.extend(expanded.into_iter().map(|(env, _)| env));
            }
            "INIT" => {
                if server.is_some() {
                    send_error(&mut writer, "INIT may only be sent once")?;
                    continue;
                }
                let Some(length) = parse_single_usize(parts) else {
                    send_error(&mut writer, "INIT requires one JSON byte length")?;
                    continue;
                };
                let mut json = vec![0_u8; length];
                reader
                    .read_exact(&mut json)
                    .map_err(|error| format!("failed to read INIT payload: {error}"))?;
                let request: InitRequest = match serde_json::from_slice(&json) {
                    Ok(request) => request,
                    Err(error) => {
                        send_error(&mut writer, &format!("invalid INIT JSON: {error}"))?;
                        continue;
                    }
                };
                if request.protocol_version != PROTOCOL_VERSION {
                    send_error(
                        &mut writer,
                        &format!(
                            "unsupported protocol version {}, expected {}",
                            request.protocol_version, PROTOCOL_VERSION
                        ),
                    )?;
                    continue;
                }
                let factory = match F::from_config(request.config) {
                    Ok(factory) => factory,
                    Err(error) => {
                        send_error(&mut writer, &format!("invalid config: {error}"))?;
                        continue;
                    }
                };
                let new_server = match VecEnvServer::new_with_workers(
                    factory,
                    request.num_envs,
                    request.env_workers,
                ) {
                    Ok(server) => server,
                    Err(error) => {
                        send_error(&mut writer, &error)?;
                        continue;
                    }
                };
                let spec_json = serde_json::to_vec(new_server.spec())
                    .map_err(|error| format!("failed to serialize schema: {error}"))?;
                writeln!(writer, "OK_SPEC {}", spec_json.len())
                    .map_err(|error| format!("failed to write schema header: {error}"))?;
                writer
                    .write_all(&spec_json)
                    .map_err(|error| format!("failed to write schema: {error}"))?;
                writer
                    .write_all(b"\n")
                    .map_err(|error| format!("failed to terminate schema: {error}"))?;
                writer
                    .flush()
                    .map_err(|error| format!("failed to flush schema: {error}"))?;
                server = Some(new_server);
                shared_batch = None;
                generation = 0;
            }
            "BIND_SHM" => {
                let Some((path_length, size)) = parse_two_usize(parts) else {
                    send_error(
                        &mut writer,
                        "BIND_SHM requires path byte length and exact size",
                    )?;
                    continue;
                };
                let Some(server) = server.as_ref() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                if size != server.batch_size {
                    send_error(
                        &mut writer,
                        &format!(
                            "shared memory size {size} does not match {}",
                            server.batch_size
                        ),
                    )?;
                    continue;
                }
                let mut path_bytes = vec![0_u8; path_length];
                reader
                    .read_exact(&mut path_bytes)
                    .map_err(|error| format!("failed to read BIND_SHM path: {error}"))?;
                let mut terminator = [0_u8; 1];
                reader
                    .read_exact(&mut terminator)
                    .map_err(|error| format!("failed to read BIND_SHM terminator: {error}"))?;
                if terminator[0] != b'\n' {
                    send_error(&mut writer, "BIND_SHM path must be newline terminated")?;
                    continue;
                }
                let path = match String::from_utf8(path_bytes) {
                    Ok(path) if !path.is_empty() => path,
                    _ => {
                        send_error(&mut writer, "BIND_SHM path must be valid UTF-8")?;
                        continue;
                    }
                };
                if Path::new(&path).parent() != Some(Path::new("/dev/shm")) {
                    send_error(&mut writer, "BIND_SHM path must be directly under /dev/shm")?;
                    continue;
                }
                let file = match OpenOptions::new().read(true).write(true).open(&path) {
                    Ok(file) => file,
                    Err(error) => {
                        send_error(
                            &mut writer,
                            &format!("failed to open shared memory path: {error}"),
                        )?;
                        continue;
                    }
                };
                let metadata = match file.metadata() {
                    Ok(metadata) => metadata,
                    Err(error) => {
                        send_error(
                            &mut writer,
                            &format!("failed to stat shared memory path: {error}"),
                        )?;
                        continue;
                    }
                };
                if metadata.len() != size as u64 {
                    send_error(
                        &mut writer,
                        &format!(
                            "shared memory file has {} bytes, expected {size}",
                            metadata.len()
                        ),
                    )?;
                    continue;
                }
                let mapping = unsafe {
                    MmapOptions::new()
                        .len(size)
                        .map_mut(&file)
                        .map_err(|error| format!("failed to mmap shared memory path: {error}"))?
                };
                shared_batch = Some(mapping);
                generation = 0;
                writer
                    .write_all(b"OK_SHM\n")
                    .and_then(|()| writer.flush())
                    .map_err(|error| format!("failed to write shared memory ACK: {error}"))?;
            }
            "RESET_ALL" => {
                let Some((seed_start, seed_stride)) = parse_two_u64(parts) else {
                    send_error(&mut writer, "RESET_ALL requires seed_start and seed_stride")?;
                    continue;
                };
                let Some(server) = server.as_mut() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let Some(shared_batch) = shared_batch.as_mut() else {
                    send_error(&mut writer, "BIND_SHM must be completed before RESET_ALL")?;
                    continue;
                };
                if let Err(error) = server.reset_all(seed_start, seed_stride) {
                    send_error(&mut writer, &error)?;
                    continue;
                }
                write_batch(server, shared_batch, &mut generation, &mut writer)?;
            }
            "RESET_MASK" => {
                let Some((seed_start, seed_stride)) = parse_two_u64(parts) else {
                    send_error(
                        &mut writer,
                        "RESET_MASK requires seed_start and seed_stride",
                    )?;
                    continue;
                };
                let Some(server) = server.as_mut() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let Some(shared_batch) = shared_batch.as_mut() else {
                    send_error(&mut writer, "BIND_SHM must be completed before RESET_MASK")?;
                    continue;
                };
                let mut mask = vec![0_u8; server.num_envs];
                reader
                    .read_exact(&mut mask)
                    .map_err(|error| format!("failed to read reset mask: {error}"))?;
                if let Err(error) = server.reset_mask(&mask, seed_start, seed_stride) {
                    send_error(&mut writer, &error)?;
                    continue;
                }
                write_batch(server, shared_batch, &mut generation, &mut writer)?;
            }
            "STEP" => {
                if parts.next().is_some() {
                    send_error(&mut writer, "STEP takes no arguments")?;
                    continue;
                }
                let Some(server) = server.as_mut() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let Some(shared_batch) = shared_batch.as_mut() else {
                    send_error(&mut writer, "BIND_SHM must be completed before STEP")?;
                    continue;
                };
                let mut bytes = vec![0_u8; server.num_envs * std::mem::size_of::<u32>()];
                reader
                    .read_exact(&mut bytes)
                    .map_err(|error| format!("failed to read actions: {error}"))?;
                let (action_bytes, remainder) = bytes.as_chunks::<4>();
                debug_assert!(remainder.is_empty());
                let actions = action_bytes
                    .iter()
                    .map(|&chunk| u32::from_le_bytes(chunk))
                    .collect::<Vec<_>>();
                if let Err(error) = server.validate_actions(&actions) {
                    send_error(&mut writer, &error)?;
                    continue;
                }
                server.step_validated(&actions)?;
                write_batch(server, shared_batch, &mut generation, &mut writer)?;
            }
            "STEP_MASK" => {
                if parts.next().is_some() {
                    send_error(&mut writer, "STEP_MASK takes no arguments")?;
                    continue;
                }
                let Some(server) = server.as_mut() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let Some(shared_batch) = shared_batch.as_mut() else {
                    send_error(&mut writer, "BIND_SHM must be completed before STEP_MASK")?;
                    continue;
                };
                let mut mask = vec![0_u8; server.num_envs];
                reader
                    .read_exact(&mut mask)
                    .map_err(|error| format!("failed to read step mask: {error}"))?;
                let mut bytes = vec![0_u8; server.num_envs * std::mem::size_of::<u32>()];
                reader
                    .read_exact(&mut bytes)
                    .map_err(|error| format!("failed to read actions: {error}"))?;
                let (action_bytes, remainder) = bytes.as_chunks::<4>();
                debug_assert!(remainder.is_empty());
                let actions = action_bytes
                    .iter()
                    .map(|&chunk| u32::from_le_bytes(chunk))
                    .collect::<Vec<_>>();
                if let Err(error) = server.step_mask(&mask, &actions) {
                    send_error(&mut writer, &error)?;
                    continue;
                }
                write_batch(server, shared_batch, &mut generation, &mut writer)?;
            }
            "VISUALIZER_DATA" => {
                if parts.next().is_some() {
                    send_error(&mut writer, "VISUALIZER_DATA takes no arguments")?;
                    continue;
                }
                let Some(server) = server.as_ref() else {
                    send_error(&mut writer, "INIT must be sent first")?;
                    continue;
                };
                let data = match server.visualizer_data() {
                    Ok(data) => data,
                    Err(error) => {
                        send_error(&mut writer, &error)?;
                        continue;
                    }
                };
                let payload = serde_json::to_vec(&data)
                    .map_err(|error| format!("failed to serialize visualizer data: {error}"))?;
                writeln!(writer, "OK_VISUALIZER_DATA {}", payload.len())
                    .map_err(|error| format!("failed to write visualizer data header: {error}"))?;
                writer
                    .write_all(&payload)
                    .and_then(|()| writer.write_all(b"\n"))
                    .and_then(|()| writer.flush())
                    .map_err(|error| format!("failed to write visualizer data: {error}"))?;
            }
            "QUIT" => {
                if parts.next().is_some() {
                    send_error(&mut writer, "QUIT takes no arguments")?;
                    continue;
                }
                writer
                    .write_all(b"OK_QUIT\n")
                    .map_err(|error| format!("failed to write QUIT response: {error}"))?;
                writer
                    .flush()
                    .map_err(|error| format!("failed to flush QUIT response: {error}"))?;
                return Ok(());
            }
            _ => {
                send_error(&mut writer, &format!("unknown command {command:?}"))?;
            }
        }
    }
}

fn parse_single_usize<'a>(mut parts: impl Iterator<Item = &'a str>) -> Option<usize> {
    let value = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(value)
}

fn parse_two_usize<'a>(mut parts: impl Iterator<Item = &'a str>) -> Option<(usize, usize)> {
    let first = parts.next()?.parse().ok()?;
    let second = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((first, second))
}

fn parse_two_u64<'a>(mut parts: impl Iterator<Item = &'a str>) -> Option<(u64, u64)> {
    let first = parts.next()?.parse().ok()?;
    let second = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((first, second))
}

fn send_error(writer: &mut impl Write, error: &str) -> Result<(), String> {
    let message = error.replace(['\r', '\n'], " ");
    writeln!(writer, "ERR {message}")
        .and_then(|()| writer.flush())
        .map_err(|io_error| format!("failed to write error response: {io_error}"))
}

fn write_batch<F: EnvFactory>(
    server: &mut VecEnvServer<F>,
    shared_batch: &mut MmapMut,
    generation: &mut u64,
    writer: &mut impl Write,
) -> Result<(), String> {
    server.encode_batch_into(&mut shared_batch[..])?;
    *generation = generation
        .checked_add(1)
        .ok_or_else(|| "batch generation overflow".to_owned())?;
    writeln!(writer, "OK_BATCH {}", *generation)
        .map_err(|error| format!("failed to write batch header: {error}"))?;
    writer
        .flush()
        .map_err(|error| format!("failed to finish batch header: {error}"))
}

pub fn write_u8_slice(values: &[u8], destination: &mut [u8]) -> Result<(), String> {
    if destination.len() != values.len() {
        return Err(format!(
            "destination has {} bytes, expected {}",
            destination.len(),
            values.len()
        ));
    }
    destination.copy_from_slice(values);
    Ok(())
}

pub fn write_bool_slice(values: &[bool], destination: &mut [u8]) -> Result<(), String> {
    write_bool_iter(values.iter().copied(), destination)
}

pub fn write_bool_iter(
    values: impl IntoIterator<Item = bool>,
    destination: &mut [u8],
) -> Result<(), String> {
    let mut written = 0_usize;
    for value in values {
        if written >= destination.len() {
            return Err(format!(
                "bool iterator exceeded destination length {}",
                destination.len()
            ));
        }
        destination[written] = u8::from(value);
        written += 1;
    }
    if written != destination.len() {
        return Err(format!(
            "destination has {} bytes, expected {written}",
            destination.len()
        ));
    }
    Ok(())
}

pub fn write_f32_slice(values: &[f32], destination: &mut [u8]) -> Result<(), String> {
    write_numeric_slice(values, destination, f32::to_le_bytes)
}

pub fn write_f16_slice(values: &[f32], destination: &mut [u8]) -> Result<(), String> {
    write_numeric_slice(values, destination, |value| {
        f32_to_f16_bits(value).to_le_bytes()
    })
}

pub fn write_i64_slice(values: &[i64], destination: &mut [u8]) -> Result<(), String> {
    write_numeric_slice(values, destination, i64::to_le_bytes)
}

fn write_numeric_slice<T, const N: usize>(
    values: &[T],
    destination: &mut [u8],
    to_bytes: impl Fn(T) -> [u8; N],
) -> Result<(), String>
where
    T: Copy,
{
    let expected = values
        .len()
        .checked_mul(N)
        .ok_or_else(|| "numeric slice is too large".to_owned())?;
    if destination.len() != expected {
        return Err(format!(
            "destination has {} bytes, expected {expected}",
            destination.len()
        ));
    }
    let (chunks, remainder) = destination.as_chunks_mut::<N>();
    debug_assert!(remainder.is_empty());
    for (&value, chunk) in values.iter().zip(chunks) {
        chunk.copy_from_slice(&to_bytes(value));
    }
    Ok(())
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | if mantissa == 0 { 0x7c00 } else { 0x7e00 };
    }
    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mantissa_with_hidden = mantissa | 0x80_0000;
        let shift = 14 - half_exp;
        let mut half = (mantissa_with_hidden >> shift) as u16;
        if (mantissa_with_hidden >> (shift - 1)) & 1 != 0 {
            half = half.wrapping_add(1);
        }
        return sign | half;
    }
    let mut half = sign | ((half_exp as u16) << 10) | (mantissa >> 13) as u16;
    if mantissa & 0x1000 != 0 {
        half = half.wrapping_add(1);
    }
    half
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct DummyEnv {
        value: u32,
    }

    impl ContestEnv for DummyEnv {
        fn validate_action(&self, action: u32) -> Result<(), String> {
            if action <= 2 {
                Ok(())
            } else {
                Err(format!("invalid action {action}"))
            }
        }

        fn initial_outcome(&self) -> StepOutcome {
            StepOutcome {
                reward: 0.0,
                done: false,
                score: self.value as i64,
            }
        }

        fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
            self.value += action;
            Ok(StepOutcome {
                reward: action as f32,
                done: false,
                score: self.value as i64,
            })
        }

        fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
            if name != "value" || destination.len() != 4 {
                return Err("unexpected observation".to_owned());
            }
            destination.copy_from_slice(&(self.value as f32).to_le_bytes());
            Ok(())
        }

        fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
            if name != "double" || destination.len() != 8 {
                return Err("unexpected metric".to_owned());
            }
            destination.copy_from_slice(&(2 * self.value as i64).to_le_bytes());
            Ok(())
        }
    }

    struct DummyFactory;

    impl EnvFactory for DummyFactory {
        type Env = DummyEnv;

        fn from_config(_config: Value) -> Result<Self, String> {
            Ok(Self)
        }

        fn spec(&self) -> EnvSpec {
            EnvSpec {
                protocol_version: PROTOCOL_VERSION,
                observations: vec![TensorSpec {
                    name: "value".to_owned(),
                    dtype: DType::F32,
                    shape: vec![1],
                }],
                metrics: vec![TensorSpec {
                    name: "double".to_owned(),
                    dtype: DType::I64,
                    shape: vec![1],
                }],
            }
        }

        fn create(&self, seed: u64) -> Result<Self::Env, String> {
            Ok(DummyEnv { value: seed as u32 })
        }
    }

    #[derive(Clone)]
    struct ProbeEnv {
        inner: DummyEnv,
        in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        max_in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        prepared: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ContestEnv for ProbeEnv {
        fn validate_action(&self, action: u32) -> Result<(), String> {
            self.inner.validate_action(action)
        }

        fn initial_outcome(&self) -> StepOutcome {
            self.inner.initial_outcome()
        }

        fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
            let in_flight = self
                .in_flight
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                + 1;
            self.max_in_flight
                .fetch_max(in_flight, std::sync::atomic::Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(10));
            self.in_flight
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.step(action)
        }

        fn prepare_observation(&mut self) -> Result<(), String> {
            self.prepared
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }

        fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
            self.inner.write_observation(name, destination)
        }

        fn write_metric(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
            self.inner.write_metric(name, destination)
        }
    }

    struct ProbeFactory {
        in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        max_in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        prepared: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl ProbeFactory {
        fn new() -> Self {
            Self {
                in_flight: Default::default(),
                max_in_flight: Default::default(),
                prepared: Default::default(),
            }
        }
    }

    impl EnvFactory for ProbeFactory {
        type Env = ProbeEnv;

        fn from_config(_config: Value) -> Result<Self, String> {
            Ok(Self::new())
        }

        fn spec(&self) -> EnvSpec {
            DummyFactory.spec()
        }

        fn create(&self, seed: u64) -> Result<Self::Env, String> {
            Ok(ProbeEnv {
                inner: DummyEnv { value: seed as u32 },
                in_flight: self.in_flight.clone(),
                max_in_flight: self.max_in_flight.clone(),
                prepared: self.prepared.clone(),
            })
        }
    }

    fn create_shared_file(size: usize) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let path = std::path::PathBuf::from(format!(
            "/dev/shm/ahcrl-env-core-test-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&path)
            .unwrap();
        file.set_len(size as u64).unwrap();
        path
    }

    #[test]
    fn reset_mask_preserves_unselected_slots() {
        let mut server = VecEnvServer::new(DummyFactory, 3).unwrap();
        server.reset_all(10, 2).unwrap();
        server.reset_mask(&[0, 1, 0], 100, 3).unwrap();
        assert_eq!(server.envs[0].value, 10);
        assert_eq!(server.envs[1].value, 103);
        assert_eq!(server.envs[2].value, 14);
        assert_eq!(
            server.outcomes,
            vec![
                StepOutcome {
                    reward: 0.0,
                    done: false,
                    score: 10
                },
                StepOutcome {
                    reward: 0.0,
                    done: false,
                    score: 103
                },
                StepOutcome {
                    reward: 0.0,
                    done: false,
                    score: 14
                },
            ]
        );
    }

    #[test]
    fn invalid_batch_does_not_mutate_any_slot() {
        let mut server = VecEnvServer::new(DummyFactory, 2).unwrap();
        server.reset_all(5, 1).unwrap();
        assert!(server.step(&[1, 9]).is_err());
        assert_eq!(server.envs[0].value, 5);
        assert_eq!(server.envs[1].value, 6);
    }

    #[test]
    fn step_mask_skips_unselected_slots_without_validating_their_actions() {
        let mut server = VecEnvServer::new(DummyFactory, 2).unwrap();
        server.reset_all(5, 1).unwrap();
        server.step_mask(&[1, 0], &[2, 99]).unwrap();
        assert_eq!(server.envs[0].value, 7);
        assert_eq!(server.envs[1].value, 6);
        assert_eq!(
            server.outcomes,
            vec![
                StepOutcome {
                    reward: 2.0,
                    done: false,
                    score: 7
                },
                StepOutcome {
                    reward: 0.0,
                    done: false,
                    score: 6
                },
            ]
        );
    }

    #[test]
    fn schema_rejects_duplicate_and_reserved_names() {
        let duplicate = EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations: vec![TensorSpec {
                name: "same".to_owned(),
                dtype: DType::U8,
                shape: vec![1],
            }],
            metrics: vec![TensorSpec {
                name: "same".to_owned(),
                dtype: DType::U8,
                shape: vec![1],
            }],
        };
        assert!(duplicate.validate().is_err());

        let reserved = EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations: vec![TensorSpec {
                name: "reward".to_owned(),
                dtype: DType::F32,
                shape: vec![1],
            }],
            metrics: vec![],
        };
        assert!(reserved.validate().is_err());
    }

    #[test]
    fn encoded_batch_uses_declared_field_order_and_little_endian_values() {
        let mut server = VecEnvServer::new(DummyFactory, 2).unwrap();
        server.reset_all(3, 1).unwrap();
        let batch = server.encode_batch().unwrap();
        let mut expected = Vec::new();
        expected.extend_from_slice(&3.0_f32.to_le_bytes());
        expected.extend_from_slice(&4.0_f32.to_le_bytes());
        expected.extend_from_slice(&0.0_f32.to_le_bytes());
        expected.extend_from_slice(&0.0_f32.to_le_bytes());
        expected.extend_from_slice(&[0, 0]);
        expected.extend_from_slice(&3_i64.to_le_bytes());
        expected.extend_from_slice(&4_i64.to_le_bytes());
        expected.extend_from_slice(&6_i64.to_le_bytes());
        expected.extend_from_slice(&8_i64.to_le_bytes());
        assert_eq!(batch, expected);
    }

    #[test]
    fn parallel_workers_preserve_slot_order_and_batch_bytes() {
        let mut serial = VecEnvServer::new_with_workers(DummyFactory, 4, 1).unwrap();
        let mut parallel = VecEnvServer::new_with_workers(DummyFactory, 4, 4).unwrap();
        serial.reset_all(10, 3).unwrap();
        parallel.reset_all(10, 3).unwrap();
        let actions = [1, 2, 1, 2];
        serial.step(&actions).unwrap();
        parallel.step(&actions).unwrap();

        assert_eq!(serial.outcomes, parallel.outcomes);
        assert_eq!(
            serial.encode_batch().unwrap(),
            parallel.encode_batch().unwrap()
        );
    }

    #[test]
    fn worker_count_controls_step_concurrency() {
        let serial_factory = ProbeFactory::new();
        let serial_max = serial_factory.max_in_flight.clone();
        let mut serial = VecEnvServer::new_with_workers(serial_factory, 4, 1).unwrap();
        serial.reset_all(0, 1).unwrap();
        serial.step(&[1, 1, 1, 1]).unwrap();
        assert_eq!(serial_max.load(std::sync::atomic::Ordering::SeqCst), 1);

        let parallel_factory = ProbeFactory::new();
        let parallel_max = parallel_factory.max_in_flight.clone();
        let mut parallel = VecEnvServer::new_with_workers(parallel_factory, 4, 4).unwrap();
        parallel.reset_all(0, 1).unwrap();
        parallel.step(&[1, 1, 1, 1]).unwrap();
        assert!(parallel_max.load(std::sync::atomic::Ordering::SeqCst) > 1);
    }

    #[test]
    fn f16_writer_uses_little_endian_half_precision_bits() {
        let mut destination = [0_u8; 6];
        write_f16_slice(&[1.0, -2.0, f32::INFINITY], &mut destination).unwrap();
        assert_eq!(destination, [0x00, 0x3c, 0x00, 0xc0, 0x00, 0x7c]);
    }

    #[test]
    fn prepare_observation_runs_once_per_environment_per_batch() {
        let factory = ProbeFactory::new();
        let prepared = factory.prepared.clone();
        let mut server = VecEnvServer::new_with_workers(factory, 3, 3).unwrap();
        server.reset_all(0, 1).unwrap();
        server.encode_batch().unwrap();
        assert_eq!(prepared.load(std::sync::atomic::Ordering::SeqCst), 3);
    }

    #[test]
    fn fixed_batch_buffer_is_reused_and_direct_destination_matches() {
        let mut server = VecEnvServer::new(DummyFactory, 2).unwrap();
        server.reset_all(3, 1).unwrap();
        let (pointer, expected) = {
            let batch = server.encode_batch().unwrap();
            (batch.as_ptr(), batch.to_vec())
        };
        let mut destination = vec![0_u8; expected.len()];
        server.encode_batch_into(&mut destination).unwrap();
        assert_eq!(destination, expected);
        let (second_pointer, second) = {
            let batch = server.encode_batch().unwrap();
            (batch.as_ptr(), batch.to_vec())
        };
        assert_eq!(pointer, second_pointer);
        assert_eq!(second, expected);

        let shared_path = create_shared_file(expected.len());
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shared_path)
            .unwrap();
        let mut mapping = unsafe {
            MmapOptions::new()
                .len(expected.len())
                .map_mut(&file)
                .unwrap()
        };
        server.encode_batch_into(&mut mapping[..]).unwrap();
        assert_eq!(&mapping[..], expected.as_slice());
        drop(mapping);
        drop(file);
        std::fs::remove_file(shared_path).unwrap();
    }

    #[test]
    fn protocol_handles_init_reset_step_and_quit() {
        let init = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "num_envs": 2,
            "env_workers": 1,
            "config": {},
        });
        let init = serde_json::to_vec(&init).unwrap();
        let batch_size = DummyFactory.spec().batch_bytes(2).unwrap();
        let shared_path = create_shared_file(batch_size);
        let path = shared_path.to_str().unwrap().as_bytes().to_vec();
        let mut input = format!("INIT {}\n", init.len()).into_bytes();
        input.extend_from_slice(&init);
        input.extend_from_slice(format!("BIND_SHM {} {}\n", path.len(), batch_size).as_bytes());
        input.extend_from_slice(&path);
        input.push(b'\n');
        input.extend_from_slice(b"RESET_ALL 7 1\nSTEP\n");
        input.extend_from_slice(&1_u32.to_le_bytes());
        input.extend_from_slice(&2_u32.to_le_bytes());
        input.extend_from_slice(b"QUIT\n");
        let mut output = Vec::new();
        run_server_with_io::<DummyFactory, _, _>(io::Cursor::new(input), &mut output).unwrap();
        std::fs::remove_file(shared_path).unwrap();
        let output = String::from_utf8_lossy(&output);
        assert!(output.starts_with("OK_SPEC "));
        assert_eq!(output.matches("OK_BATCH ").count(), 2);
        assert!(!output.contains("END"));
        assert!(output.ends_with("OK_QUIT\n"));
    }

    #[test]
    fn protocol_rejects_truncated_action_payload() {
        let init = serde_json::json!({
            "protocol_version": PROTOCOL_VERSION,
            "num_envs": 2,
            "env_workers": 1,
            "config": {},
        });
        let init = serde_json::to_vec(&init).unwrap();
        let batch_size = DummyFactory.spec().batch_bytes(2).unwrap();
        let shared_path = create_shared_file(batch_size);
        let path = shared_path.to_str().unwrap().as_bytes().to_vec();
        let mut input = format!("INIT {}\n", init.len()).into_bytes();
        input.extend_from_slice(&init);
        input.extend_from_slice(format!("BIND_SHM {} {}\n", path.len(), batch_size).as_bytes());
        input.extend_from_slice(&path);
        input.push(b'\n');
        input.extend_from_slice(b"RESET_ALL 7 1\nSTEP\n");
        input.extend_from_slice(&1_u32.to_le_bytes());
        let error =
            run_server_with_io::<DummyFactory, _, _>(io::Cursor::new(input), &mut Vec::new())
                .unwrap_err();
        std::fs::remove_file(shared_path).unwrap();
        assert!(error.contains("failed to read actions"));
    }

    #[test]
    fn tensor_spec_and_u8_bool_write_helpers_validate_lengths() {
        let spec = EnvSpec::new(
            vec![
                TensorSpec::u8("board", [2, 3]),
                TensorSpec::f32("feat", [4]),
                TensorSpec::f16("half", [2]),
                TensorSpec::i64("ids", [1]),
            ],
            Vec::new(),
        );
        spec.validate().unwrap();
        assert_eq!(spec.protocol_version, PROTOCOL_VERSION);

        let mut bytes = [0_u8; 3];
        write_u8_slice(&[1, 2, 3], &mut bytes).unwrap();
        assert_eq!(bytes, [1, 2, 3]);
        assert!(write_u8_slice(&[1, 2], &mut bytes).is_err());

        write_bool_slice(&[true, false, true], &mut bytes).unwrap();
        assert_eq!(bytes, [1, 0, 1]);
        assert!(write_bool_iter([true, false], &mut bytes).is_err());
        assert!(write_bool_iter([true, false, true, false], &mut bytes).is_err());
    }
}
