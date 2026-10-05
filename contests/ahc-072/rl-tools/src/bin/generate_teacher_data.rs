use std::env;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

use ahc072_rl_tools::{insertion_teacher, Ahc072Env, MAX_BOARD_SIZE, MAX_STACK_HEIGHT};
use tools::{generate, GenOption, Input, State};

const MAGIC: &[u8; 8] = b"A72TD001";
const BOARD_AREA: usize = MAX_BOARD_SIZE * MAX_BOARD_SIZE;
const STACK_BYTES: usize = BOARD_AREA * MAX_STACK_HEIGHT;

struct Options {
    seed_start: u64,
    num_seeds: u64,
    steps: Option<u64>,
    output: PathBuf,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        seed_start: 1,
        num_seeds: 1_000,
        steps: None,
        output: PathBuf::from("teacher_data.bin"),
    };
    let mut explicit_num_seeds = false;
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        let value = args.next().ok_or(format!("missing value for {option}"))?;
        match option.as_str() {
            "--seed-start" => {
                options.seed_start = value.parse().map_err(|_| "invalid seed-start")?
            }
            "--num-seeds" => {
                options.num_seeds = value.parse().map_err(|_| "invalid num-seeds")?;
                explicit_num_seeds = true;
            }
            "--steps" => options.steps = Some(value.parse().map_err(|_| "invalid steps")?),
            "--output" => options.output = PathBuf::from(value),
            _ => return Err(format!("unknown option: {option}")),
        }
    }
    if options.steps == Some(0) {
        return Err("steps must be positive".to_owned());
    }
    if options.steps.is_some() && !explicit_num_seeds {
        options.num_seeds = u64::MAX.saturating_sub(options.seed_start).max(1);
    }
    if options.num_seeds == 0 {
        return Err("num-seeds must be positive".to_owned());
    }
    options
        .seed_start
        .checked_add(options.num_seeds - 1)
        .ok_or("seed range overflows u64")?;
    Ok(options)
}

fn write_snapshot(
    writer: &mut BufWriter<File>,
    input: &Input,
    state: &State,
) -> Result<(), String> {
    let mut stacks = [0_u8; STACK_BYTES];
    for position in 0..input.n * input.n {
        let cell = (position / input.n) * MAX_BOARD_SIZE + position % input.n;
        for (level, &color) in state.stacks[position].iter().enumerate() {
            stacks[level * BOARD_AREA + cell] = color as u8;
        }
    }
    writer.write_all(&stacks).map_err(|error| error.to_string())
}

fn write_episode(writer: &mut BufWriter<File>, seed: u64) -> Result<u32, String> {
    let input = generate(seed, &GenOption::default());
    let mut state = State::new(&input);
    let operations = insertion_teacher::plan(&input)?;
    let mut floor = [0_u8; BOARD_AREA];
    let mut nests = [0_u8; BOARD_AREA];
    for position in 0..input.n * input.n {
        floor[(position / input.n) * MAX_BOARD_SIZE + position % input.n] =
            u8::from(input.floor[position]);
    }
    for (color, &position) in input.plates.iter().enumerate() {
        nests[(position / input.n) * MAX_BOARD_SIZE + position % input.n] = color as u8 + 1;
    }
    writer
        .write_all(&seed.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&[input.n as u8, input.k as u8])
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&floor)
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&nests)
        .map_err(|error| error.to_string())?;
    let count_offset = writer
        .stream_position()
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&0_u32.to_le_bytes())
        .map_err(|error| error.to_string())?;

    let count = operations.len() as u32;
    for operation in operations {
        write_snapshot(writer, &input, &state)?;
        let padded_source = (operation.p / input.n) * MAX_BOARD_SIZE + operation.p % input.n;
        let action = Ahc072Env::encode_action(padded_source, operation.k, operation.d, operation.l);
        writer
            .write_all(&action.to_le_bytes())
            .map_err(|error| error.to_string())?;
        state.apply(&input, &operation)?;
    }
    if state.stacks.iter().any(|tower| !tower.is_empty()) {
        return Err(format!(
            "seed {seed}: teacher schedule did not return every slime"
        ));
    }
    let end = writer
        .stream_position()
        .map_err(|error| error.to_string())?;
    writer
        .seek(SeekFrom::Start(count_offset))
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&count.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .seek(SeekFrom::Start(end))
        .map_err(|error| error.to_string())?;
    Ok(count)
}

fn run() -> Result<(), String> {
    let options = parse_args()?;
    if let Some(parent) = options
        .output
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent).map_err(|error| error.to_string())?;
    }
    let mut writer =
        BufWriter::new(File::create(&options.output).map_err(|error| error.to_string())?);
    writer.write_all(MAGIC).map_err(|error| error.to_string())?;
    writer
        .write_all(&options.num_seeds.to_le_bytes())
        .map_err(|error| error.to_string())?;
    let mut total = 0_u64;
    let mut episodes = 0_u64;
    for offset in 0..options.num_seeds {
        total += u64::from(write_episode(&mut writer, options.seed_start + offset)?);
        episodes += 1;
        let reached = options.steps.is_some_and(|steps| total >= steps);
        if episodes.is_multiple_of(100) || episodes == options.num_seeds || reached {
            if let Some(steps) = options.steps {
                eprintln!("episodes={episodes} actions={total}/{steps}");
            } else {
                eprintln!("episodes={episodes}/{} actions={total}", options.num_seeds);
            }
        }
        if reached {
            break;
        }
    }
    writer
        .seek(SeekFrom::Start(8))
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&episodes.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer.flush().map_err(|error| error.to_string())?;
    if options.steps.is_some_and(|steps| total < steps) {
        return Err(format!(
            "seed limit reached before requested steps: actions={total}"
        ));
    }
    let metadata = serde_json::json!({
        "format": "ahc072_insertion_teacher_data_v1",
        "algorithm": "rulebase2_ride_sharing_insertion",
        "seed_start": options.seed_start,
        "episodes": episodes,
        "steps": total,
        "requested_steps": options.steps,
        "complete_episodes": true,
    });
    let metadata_path = PathBuf::from(format!("{}.json", options.output.display()));
    std::fs::write(metadata_path, format!("{metadata:#}\n")).map_err(|error| error.to_string())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episode_snapshots_and_actions_replay_with_the_official_simulator() {
        let path = env::temp_dir().join(format!("ahc072-teacher-{}.bin", std::process::id()));
        let seed = 1;
        let mut writer = BufWriter::new(File::create(&path).unwrap());
        let count = write_episode(&mut writer, seed).unwrap() as usize;
        writer.flush().unwrap();
        drop(writer);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let input = generate(seed, &GenOption::default());
        let mut state = State::new(&input);
        let header = 8 + 2 + 2 * BOARD_AREA + 4;
        assert_eq!(u64::from_le_bytes(bytes[..8].try_into().unwrap()), seed);
        assert_eq!(&bytes[8..10], &[input.n as u8, input.k as u8]);
        assert_eq!(
            u32::from_le_bytes(bytes[header - 4..header].try_into().unwrap()) as usize,
            count
        );
        assert_eq!(bytes.len(), header + count * (STACK_BYTES + 4));
        for position in 0..BOARD_AREA {
            let row = position / MAX_BOARD_SIZE;
            let column = position % MAX_BOARD_SIZE;
            let cell = row * input.n + column;
            let valid = row < input.n && column < input.n;
            assert_eq!(bytes[10 + position], u8::from(valid && input.floor[cell]));
            let nest = if valid {
                input
                    .plates
                    .iter()
                    .position(|&p| p == cell)
                    .map_or(0, |c| c as u8 + 1)
            } else {
                0
            };
            assert_eq!(bytes[10 + BOARD_AREA + position], nest);
        }
        for sample in bytes[header..].as_chunks::<{ STACK_BYTES + 4 }>().0 {
            for level in 0..MAX_STACK_HEIGHT {
                for position in 0..BOARD_AREA {
                    let row = position / MAX_BOARD_SIZE;
                    let column = position % MAX_BOARD_SIZE;
                    let expected = if row < input.n && column < input.n {
                        state.stacks[row * input.n + column]
                            .get(level)
                            .copied()
                            .unwrap_or(0)
                    } else {
                        0
                    };
                    assert_eq!(sample[level * BOARD_AREA + position], expected as u8);
                }
            }
            let action = u32::from_le_bytes(sample[STACK_BYTES..].try_into().unwrap());
            let mut operation = Ahc072Env::decode_action(action).unwrap();
            operation.p = (operation.p / MAX_BOARD_SIZE) * input.n + operation.p % MAX_BOARD_SIZE;
            state.apply(&input, &operation).unwrap();
        }
        assert_eq!(state.received, input.b);
        assert!(state.stacks.iter().all(Vec::is_empty));
    }
}
