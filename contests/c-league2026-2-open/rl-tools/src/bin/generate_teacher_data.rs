use std::env;
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;

const N: usize = 30;
const PACKED_BOARD_BYTES: usize = (N * N).div_ceil(8);
const ACTION_COUNT: usize = 4 * N + 1;
const MAGIC: &[u8; 8] = b"CL2TD001";

struct Options {
    seed_start: u64,
    num_seeds: u64,
    output: PathBuf,
}

fn parse_args() -> Result<Options, String> {
    let mut seed_start = 0_u64;
    let mut num_seeds = 1_000_u64;
    let mut output = PathBuf::from("teacher_data.bin");
    let mut args = env::args().skip(1);
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        match option.as_str() {
            "--seed-start" => {
                seed_start = value
                    .parse()
                    .map_err(|_| "--seed-start must be a non-negative integer".to_owned())?;
            }
            "--num-seeds" => {
                num_seeds = value
                    .parse()
                    .map_err(|_| "--num-seeds must be a positive integer".to_owned())?;
            }
            "--output" => output = PathBuf::from(value),
            _ => return Err(format!("unknown option: {option}")),
        }
    }
    if num_seeds == 0 {
        return Err("--num-seeds must be positive".to_owned());
    }
    seed_start
        .checked_add(num_seeds - 1)
        .ok_or_else(|| "seed range overflows u64".to_owned())?;
    Ok(Options {
        seed_start,
        num_seeds,
        output,
    })
}

fn pack_board(board: &[Vec<bool>]) -> [u8; PACKED_BOARD_BYTES] {
    let mut packed = [0_u8; PACKED_BOARD_BYTES];
    for (index, value) in board.iter().flatten().enumerate() {
        if *value {
            packed[index / 8] |= 1 << (index % 8);
        }
    }
    packed
}

fn teacher_actions(target: &[Vec<bool>]) -> Vec<tools::Operation> {
    let mut occupied = [[false; N]; N];
    let mut actions = Vec::new();
    for i in 0..N {
        for j in 0..N {
            if (i == 0 || occupied[i - 1][j]) && target[i][j] {
                actions.push(tools::Operation { d: 3, k: j });
                occupied[i][j] = true;
            } else if (j == 0 || occupied[i][j - 1]) && target[i][j] {
                actions.push(tools::Operation { d: 1, k: i });
                occupied[i][j] = true;
            } else if (i < 1 || j < 1 || occupied[i - 1][j - 1]) && target[i][j] {
                actions.push(tools::Operation { d: 3, k: j - 1 });
                actions.push(tools::Operation { d: 1, k: i });
                occupied[i][j - 1] = true;
                occupied[i][j] = true;
            } else if (i < 2 || occupied[i - 2][j]) && target[i][j] {
                actions.push(tools::Operation { d: 3, k: j });
                actions.push(tools::Operation { d: 3, k: j });
                occupied[i - 1][j] = true;
                occupied[i][j] = true;
            } else if (j < 2 || occupied[i][j - 2]) && target[i][j] {
                actions.push(tools::Operation { d: 1, k: i });
                actions.push(tools::Operation { d: 1, k: i });
                occupied[i][j - 1] = true;
                occupied[i][j] = true;
            } else if (i < 2 || j < 1 || occupied[i - 2][j - 1]) && target[i][j] {
                actions.push(tools::Operation { d: 3, k: j - 1 });
                actions.push(tools::Operation { d: 3, k: j - 1 });
                actions.push(tools::Operation { d: 1, k: i });
                occupied[i - 1][j - 1] = true;
                occupied[i][j - 1] = true;
                occupied[i][j] = true;
            }
        }
    }
    actions
}

fn write_episode(writer: &mut BufWriter<File>, seed: u64) -> Result<usize, String> {
    let input = tools::generate(seed, &tools::GenOption::default());
    let actions = teacher_actions(&input.target);
    if actions.len() > N * N {
        return Err(format!("teacher produced too many actions for seed {seed}"));
    }

    writer
        .write_all(&seed.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&pack_board(&input.target))
        .map_err(|error| error.to_string())?;
    writer
        .write_all(&(actions.len() as u16).to_le_bytes())
        .map_err(|error| error.to_string())?;

    let mut state = tools::State::new(&input);
    for (index, action) in actions.iter().enumerate() {
        let action_id = action.d * N + action.k;
        if action_id >= ACTION_COUNT - 1 {
            return Err(format!(
                "teacher action out of range for seed {seed}: {action_id}"
            ));
        }
        writer
            .write_all(&pack_board(&state.occupied))
            .map_err(|error| error.to_string())?;
        writer
            .write_all(&[action_id as u8])
            .map_err(|error| error.to_string())?;
        state.apply(*action).map_err(|error| {
            format!("teacher generated illegal action {index} for seed {seed}: {error}")
        })?;
    }
    Ok(actions.len())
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
    let file = File::create(&options.output).map_err(|error| error.to_string())?;
    let mut writer = BufWriter::new(file);
    writer.write_all(MAGIC).map_err(|error| error.to_string())?;
    writer
        .write_all(&options.num_seeds.to_le_bytes())
        .map_err(|error| error.to_string())?;

    let mut total_actions = 0_usize;
    for offset in 0..options.num_seeds {
        let seed = options.seed_start + offset;
        total_actions += write_episode(&mut writer, seed)?;
        if (offset + 1) % 100 == 0 || offset + 1 == options.num_seeds {
            eprintln!(
                "generated episodes={}/{} actions={}",
                offset + 1,
                options.num_seeds,
                total_actions
            );
        }
    }
    writer.flush().map_err(|error| error.to_string())?;
    writer
        .get_mut()
        .seek(SeekFrom::Start(0))
        .map_err(|error| error.to_string())?;
    writer.write_all(MAGIC).map_err(|error| error.to_string())?;
    writer
        .write_all(&options.num_seeds.to_le_bytes())
        .map_err(|error| error.to_string())?;
    writer.flush().map_err(|error| error.to_string())?;
    eprintln!("saved {}", options.output.display());
    Ok(())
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
    fn teacher_trajectory_uses_only_legal_official_operations() {
        for seed in 0..10 {
            let input = tools::generate(seed, &tools::GenOption::default());
            let mut state = tools::State::new(&input);
            for (index, action) in teacher_actions(&input.target).iter().enumerate() {
                assert!(
                    state.apply(*action).is_ok(),
                    "illegal teacher action {index} for seed {seed}"
                );
            }
        }
    }

    #[test]
    fn packed_board_keeps_all_board_bits() {
        let mut board = vec![vec![false; N]; N];
        board[0][0] = true;
        board[N - 1][N - 1] = true;
        let packed = pack_board(&board);
        assert_eq!(packed[0] & 1, 1);
        let last_bit = N * N - 1;
        assert_eq!(
            packed[last_bit / 8] & (1 << (last_bit % 8)),
            1 << (last_bit % 8)
        );
    }
}
