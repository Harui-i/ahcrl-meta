use std::collections::VecDeque;
use std::env;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

use ahc072_rl_tools::{Ahc072Env, MAX_BOARD_SIZE, MAX_OFFICIAL_STEPS, MAX_STACK_HEIGHT};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use tools::{generate, neighbor, GenOption, Input, Operation, State};

const MAGIC: &[u8; 8] = b"A72TD001";
const BOARD_AREA: usize = MAX_BOARD_SIZE * MAX_BOARD_SIZE;
const STACK_BYTES: usize = BOARD_AREA * MAX_STACK_HEIGHT;

struct Options {
    seed_start: u64,
    num_seeds: u64,
    output: PathBuf,
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options {
        seed_start: 1,
        num_seeds: 1_000,
        output: PathBuf::from("teacher_data.bin"),
    };
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        let value = args.next().ok_or(format!("missing value for {option}"))?;
        match option.as_str() {
            "--seed-start" => {
                options.seed_start = value.parse().map_err(|_| "invalid seed-start")?
            }
            "--num-seeds" => options.num_seeds = value.parse().map_err(|_| "invalid num-seeds")?,
            "--output" => options.output = PathBuf::from(value),
            _ => return Err(format!("unknown option: {option}")),
        }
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

/// The selected top slime is the only moving slime. Once it leaves `start`, all
/// other stacks are fixed; a search node therefore needs only its current cell.
fn shortest_home_path(input: &Input, state: &State, start: usize) -> Option<Vec<Operation>> {
    let stack = &state.stacks[start];
    let &color = stack.last()?;
    let home = input.plates[color - 1];
    let mut base_heights: Vec<usize> = state.stacks.iter().map(Vec::len).collect();
    base_heights[start] -= 1;
    if let Some(nest) = input.plates.iter().position(|&position| position == start) {
        let mut remaining = &stack[..stack.len() - 1];
        while remaining.last() == Some(&(nest + 1)) {
            remaining = &remaining[..remaining.len() - 1];
            base_heights[start] -= 1;
        }
    }

    let mut parent: Vec<Option<(usize, Operation)>> = vec![None; input.n * input.n];
    let mut seen = vec![false; input.n * input.n];
    let mut queue = VecDeque::from([start]);
    seen[start] = true;
    while let Some(position) = queue.pop_front() {
        let height = if position == start {
            stack.len()
        } else {
            base_heights[position] + 1
        };
        let retained = height - 1;
        for direction in 0..4 {
            for length in 1..=height {
                let mut destination = None;
                let mut clear = true;
                for distance in 1..=length {
                    let Some(next) = neighbor(input.n, position, direction, distance) else {
                        clear = false;
                        break;
                    };
                    if !input.floor[next] {
                        clear = false;
                        break;
                    }
                    destination = Some(next);
                }
                if !clear {
                    continue;
                }
                let Some(next) = destination else { continue };
                if seen[next] || base_heights[next] >= MAX_STACK_HEIGHT {
                    continue;
                }
                seen[next] = true;
                parent[next] = Some((
                    position,
                    Operation {
                        p: position,
                        k: retained,
                        d: direction,
                        l: length,
                    },
                ));
                if next == home {
                    let mut path = Vec::new();
                    let mut cursor = home;
                    while cursor != start {
                        let (previous, operation) = parent[cursor].clone()?;
                        path.push(operation);
                        cursor = previous;
                    }
                    path.reverse();
                    return Some(path);
                }
                queue.push_back(next);
            }
        }
    }
    None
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
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA72D_A7A5_91E5_1234);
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

    let mut count = 0_u32;
    while (count as usize) < MAX_OFFICIAL_STEPS {
        let mut candidates: Vec<usize> = state
            .stacks
            .iter()
            .enumerate()
            .filter_map(|(position, stack)| (!stack.is_empty()).then_some(position))
            .collect();
        candidates.shuffle(&mut rng);
        let path = candidates
            .into_iter()
            .filter_map(|position| shortest_home_path(&input, &state, position))
            .find(|path| path.len() <= MAX_OFFICIAL_STEPS - count as usize);
        let Some(path) = path else { break };
        for operation in path {
            write_snapshot(writer, &input, &state)?;
            let padded_source = (operation.p / input.n) * MAX_BOARD_SIZE + operation.p % input.n;
            let action =
                Ahc072Env::encode_action(padded_source, operation.k, operation.d, operation.l);
            writer
                .write_all(&action.to_le_bytes())
                .map_err(|error| error.to_string())?;
            state.apply(&input, &operation)?;
            count += 1;
        }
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
    for offset in 0..options.num_seeds {
        total += u64::from(write_episode(&mut writer, options.seed_start + offset)?);
        if (offset + 1) % 100 == 0 || offset + 1 == options.num_seeds {
            eprintln!(
                "episodes={}/{} actions={total}",
                offset + 1,
                options.num_seeds
            );
        }
    }
    writer.flush().map_err(|error| error.to_string())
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

    fn simple_input() -> Input {
        let n = 12;
        let mut floor = vec![true; n * n];
        floor[1] = false;
        let mut a = vec![0; n * n];
        a[0] = 1;
        Input {
            n,
            k: 1,
            floor,
            a,
            plates: vec![2],
            b: vec![1],
        }
    }

    #[test]
    fn bfs_uses_legal_shortest_route_around_wall() {
        let input = simple_input();
        let mut state = State::new(&input);
        let path = shortest_home_path(&input, &state, 0).unwrap();
        assert_eq!(path.len(), 4);
        for operation in path {
            state.apply(&input, &operation).unwrap();
        }
        assert_eq!(state.received, vec![1]);
    }

    #[test]
    fn bfs_uses_tower_jump_when_shorter() {
        let mut input = simple_input();
        input.floor[1] = true;
        input.a[0] = 0;
        input.b[0] = 2;
        let mut state = State::new(&input);
        state.stacks[0] = vec![1, 1];
        let path = shortest_home_path(&input, &state, 0).unwrap();
        assert_eq!(path.len(), 1);
        assert_eq!(path[0].l, 2);
        state.apply(&input, &path[0]).unwrap();
        assert_eq!(state.received, vec![1]);
    }
}
