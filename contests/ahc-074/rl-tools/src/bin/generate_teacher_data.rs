use ahc074_rl_tools::{Ahc074Env, Ahc074EnvConfig, GROUPS, LOCAL};
use ahcrl_env_core::ContestEnv;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

fn write_episode(
    w: &mut BufWriter<File>,
    seed: u64,
    config: &Ahc074EnvConfig,
) -> Result<(u32, u32), Box<dyn std::error::Error>> {
    let mut env = Ahc074Env::from_seed(seed, config)?;
    w.write_all(&seed.to_le_bytes())?;
    let count_offset = w.stream_position()?;
    w.write_all(&0_u32.to_le_bytes())?;
    w.write_all(&env.design().windows)?;
    w.write_all(&env.design().flips)?;
    let mut count = 0_u32;
    let mut order = [0; GROUPS * LOCAL];
    let mut target = [0; GROUPS];
    let mut global = [0; 16];
    let mut group = [0; 1];
    while !env.initial_outcome().done {
        let completed = env.completed_orders();
        let plan = env.teacher_plan();
        if plan.is_empty() {
            return Err("nonterminal teacher plan is empty".into());
        }
        for action in plan {
            if env.completed_orders() != completed {
                break;
            }
            env.write_observation("order", &mut order)?;
            env.write_observation("target", &mut target)?;
            env.write_observation("global", &mut global)?;
            env.write_observation("group", &mut group)?;
            w.write_all(&order)?;
            w.write_all(&target)?;
            w.write_all(&global)?;
            w.write_all(&group)?;
            w.write_all(&(action as u16).to_le_bytes())?;
            env.step(action)?;
            count += 1;
        }
    }
    let mut counts = [0; 32];
    env.write_metric("counts", &mut counts)?;
    if i64::from_le_bytes(counts[..8].try_into()?) != 0 {
        return Err("teacher made a mistake".into());
    }
    // Validate the exact emitted trajectory against the official parser/scorer.
    let data = env.visualizer_data()?;
    let input = tools::parse_input(&data.input);
    let output = tools::parse_output(&input, &data.output)?;
    let moves = i64::from_le_bytes(counts[8..16].try_into()?);
    if tools::evaluate(&input, &output).verdict() != &Ok(moves) {
        return Err("official score mismatch".into());
    }
    let end = w.stream_position()?;
    w.seek(SeekFrom::Start(count_offset))?;
    w.write_all(&count.to_le_bytes())?;
    w.seek(SeekFrom::Start(end))?;
    Ok((count, moves as u32))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut seed_start = 0_u64;
    let mut num_seeds = 100_u64;
    let mut config = Ahc074EnvConfig::default();
    let mut output = PathBuf::from("contests/ahc-074/artifacts/teacher.bin");
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        match key.as_str() {
            "--seed-start" => seed_start = value.parse()?,
            "--num-seeds" => num_seeds = value.parse()?,
            "--design-iterations" => config.design_iterations = value.parse()?,
            "--design-beam-depth" => config.design_beam_depth = value.parse()?,
            "--output" => output = value.into(),
            _ => return Err(format!("unknown option: {key}").into()),
        }
    }
    if num_seeds == 0 || seed_start.checked_add(num_seeds - 1).is_none() {
        return Err("invalid seed range".into());
    }
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    // Publish only complete datasets. An interrupted run leaves a .partial file.
    let partial = output.with_extension("partial");
    let mut w = BufWriter::new(File::create(&partial)?);
    w.write_all(b"A74TD004")?;
    w.write_all(&num_seeds.to_le_bytes())?;
    w.write_all(&(config.design_iterations as u64).to_le_bytes())?;
    w.write_all(&(config.design_beam_depth as u64).to_le_bytes())?;
    let started = Instant::now();
    let mut total = 0_u64;
    let mut costs = Vec::new();
    for offset in 0..num_seeds {
        let (count, moves) = write_episode(&mut w, seed_start + offset, &config)?;
        total += count as u64;
        costs.push(moves);
        eprintln!("episodes={}/{} actions={total}", offset + 1, num_seeds);
    }
    w.flush()?;
    drop(w);
    fs::rename(partial, &output)?;
    let metadata = serde_json::json!({
        "format": "A74TD004", "algorithm": "staircase_table", "algorithm_version": 1,
        "supervision": "fixed_group_order",
        "design_iterations": config.design_iterations, "design_beam_depth": config.design_beam_depth, "seed_start": seed_start,
        "episodes": num_seeds, "actions": total, "costs": costs,
        "mistakes": 0, "elapsed_seconds": started.elapsed().as_secs_f64(),
    });
    fs::write(
        format!("{}.json", output.display()),
        format!("{metadata:#}\n"),
    )?;
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
