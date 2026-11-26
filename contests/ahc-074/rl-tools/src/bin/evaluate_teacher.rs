//! Officially scored teacher evaluation, without writing training samples.
use ahc074_rl_tools::{Ahc074Env, Ahc074EnvConfig};
use ahcrl_env_core::ContestEnv;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut start = 1_000_000_u64;
    let mut count = 4_u64;
    let mut stride = 1_u64;
    let mut config = Ahc074EnvConfig::default();
    let mut output = PathBuf::from("contests/ahc-074/artifacts/teacher_evaluation");
    let mut args = std::env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        match key.as_str() {
            "--seed-start" => start = value.parse()?,
            "--num-seeds" => count = value.parse()?,
            "--seed-stride" => stride = value.parse()?,
            "--design-iterations" => config.design_iterations = value.parse()?,
            "--design-beam-depth" => config.design_beam_depth = value.parse()?,
            "--output-dir" => output = value.into(),
            _ => return Err(format!("unknown option: {key}").into()),
        }
    }
    if count == 0
        || stride == 0
        || (count - 1)
            .checked_mul(stride)
            .and_then(|n| start.checked_add(n))
            .is_none()
    {
        return Err("invalid seed range".into());
    }
    std::fs::create_dir_all(&output)?;
    let mut records = Vec::new();
    for i in 0..count {
        let seed = start + i * stride;
        let now = Instant::now();
        let mut env = Ahc074Env::from_seed(seed, &config)?;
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
                env.step(action)?;
            }
        }
        let seconds = now.elapsed().as_secs_f64();
        let data = env.visualizer_data()?;
        let input = tools::parse_input(&data.input);
        let parsed = tools::parse_output(&input, &data.output)?;
        let score = tools::evaluate(&input, &parsed).verdict().clone()?;
        if parsed.state.mistakes != 0 || score != env.initial_outcome().score {
            return Err("teacher/official score mismatch or mistake".into());
        }
        std::fs::write(output.join(format!("{seed}.in.txt")), data.input)?;
        std::fs::write(output.join(format!("{seed}.out.txt")), data.output)?;
        records.push(
            serde_json::json!({"seed": seed, "score": score, "moves": parsed.state.moves,
            "mistakes": parsed.state.mistakes, "seconds": seconds,
            "moves_per_order": parsed.state.moves as f64 / input.R as f64}),
        );
    }
    let mean = records
        .iter()
        .map(|r| r["score"].as_i64().unwrap() as f64)
        .sum::<f64>()
        / count as f64;
    let record = serde_json::json!({"teacher": "staircase_table", "design_iterations": config.design_iterations, "design_beam_depth": config.design_beam_depth,
        "moves_per_order_mean": mean / 1024.0, "seed_start": start,
        "seed_stride": stride, "num_seeds": count, "score_mean": mean, "seeds": records});
    std::fs::write(output.join("evaluation.json"), format!("{record:#}\n"))?;
    writeln!(std::io::stdout(), "{record}")?;
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
