use ahc074_rl_tools::{Ahc074Env, Ahc074EnvConfig, K, N};
use ahcrl_env_core::ContestEnv;
use std::fs::{self, File};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::time::Instant;

fn write_episode(
    w: &mut BufWriter<File>,
    seed: u64,
    config: &Ahc074EnvConfig,
) -> Result<u32, Box<dyn std::error::Error>> {
    let mut env = Ahc074Env::from_seed(seed, config)?;
    w.write_all(&seed.to_le_bytes())?;
    let count_offset = w.stream_position()?;
    w.write_all(&0_u32.to_le_bytes())?;
    let mut plates = vec![0; K * N];
    env.write_teacher_observation("plates", &mut plates)?;
    w.write_all(&plates)?;
    let mut count = 0_u32;
    let mut positions = vec![0; K * 8];
    let mut target = [0; N];
    let mut global = [0; 16];
    while !env.initial_outcome().done {
        let order = env.completed_orders();
        let plan = env.teacher_plan();
        if plan.is_empty() {
            return Err("nonterminal teacher plan is empty".into());
        }
        for action in plan {
            if env.completed_orders() != order {
                break;
            }
            env.write_teacher_observation("positions", &mut positions)?;
            for position in positions.as_chunks::<8>().0 {
                w.write_all(&[i64::from_le_bytes(*position) as u8])?;
            }
            env.write_teacher_observation("target", &mut target)?;
            env.write_teacher_observation("global", &mut global)?;
            w.write_all(&target)?;
            w.write_all(&global)?;
            let (k, d) = env.decode_move(action)?;
            let raw_action = (k * K + d) as u32;
            w.write_all(&raw_action.to_le_bytes())?;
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
    if tools::evaluate(&input, &output).verdict() != &Ok(count as i64) {
        return Err("official score mismatch".into());
    }
    let end = w.stream_position()?;
    w.seek(SeekFrom::Start(count_offset))?;
    w.write_all(&count.to_le_bytes())?;
    w.seek(SeekFrom::Start(end))?;
    Ok(count)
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
            "--paper-design" => config.paper_design = value,
            "--output" => output = value.into(),
            _ => return Err(format!("unknown option: {key}").into()),
        }
    }
    if num_seeds == 0 || seed_start.checked_add(num_seeds - 1).is_none() {
        return Err("invalid seed range".into());
    }
    if !matches!(config.paper_design.as_str(), "frequent_four" | "basic") {
        return Err("unknown paper design".into());
    }
    if let Some(parent) = output.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    // Publish only complete datasets. An interrupted run leaves a .partial file.
    let partial = output.with_extension("partial");
    let mut w = BufWriter::new(File::create(&partial)?);
    w.write_all(b"A74TD001")?;
    w.write_all(&num_seeds.to_le_bytes())?;
    w.write_all(&[u8::from(config.paper_design == "frequent_four")])?;
    let started = Instant::now();
    let mut total = 0_u64;
    let mut costs = Vec::new();
    for offset in 0..num_seeds {
        let count = write_episode(&mut w, seed_start + offset, &config)?;
        total += count as u64;
        costs.push(count);
        eprintln!("episodes={}/{} actions={total}", offset + 1, num_seeds);
    }
    w.flush()?;
    drop(w);
    fs::rename(partial, &output)?;
    let metadata = serde_json::json!({
        "format": "A74TD001", "algorithm": "group_subset_bfs_v1",
        "paper_design": config.paper_design, "seed_start": seed_start,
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
