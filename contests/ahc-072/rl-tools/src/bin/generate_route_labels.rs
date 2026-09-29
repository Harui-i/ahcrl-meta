//! Exact single-top-slime routing labels for a deterministic subset of teacher snapshots.
use std::collections::VecDeque;
use std::env;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

const AREA: usize = 400;
const IGNORE: u16 = u16::MAX;
const UNREACHABLE: u16 = 400;
const MAGIC: &[u8; 8] = b"A72RT001";

fn neighbor(p: usize, d: usize, length: usize, n: usize) -> Option<usize> {
    let (r, c) = (p / 20, p % 20);
    let (r, c) = match d {
        0 => (r.checked_sub(length)?, c),
        1 => (r.checked_add(length)?, c),
        2 => (r, c.checked_sub(length)?),
        3 => (r, c.checked_add(length)?),
        _ => unreachable!(),
    };
    (r < n && c < n).then_some(r * 20 + c)
}

/// Other slimes remain fixed. A mover on cell p can jump up to base_height[p]+1.
/// A shortest path never revisits its source, so source departure/automatic homing
/// only changes an already-excluded cell. Start jump range is its original height.
fn labels(n: usize, floor: &[u8], nests: &[u8], stacks: &[u8]) -> ([u16; AREA], [u32; AREA]) {
    let heights: Vec<usize> = (0..AREA)
        .map(|p| (0..8).filter(|&h| stacks[h * AREA + p] != 0).count())
        .collect();
    let mut homes = [usize::MAX; 13];
    for (p, &color) in nests.iter().enumerate() {
        if color != 0 {
            homes[color as usize] = p;
        }
    }
    let mut edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); AREA];
    for p in 0..AREA {
        if p / 20 >= n || p % 20 >= n || floor[p] == 0 {
            continue;
        }
        for d in 0..4 {
            for length in 1..=(heights[p] + 1).min(8) {
                let Some(q) = neighbor(p, d, length, n) else {
                    break;
                };
                if floor[q] == 0 {
                    break;
                }
                if heights[q] < 8 {
                    edges[p].push((q, d * 8 + length - 1));
                }
            }
        }
    }
    let mut distances = [IGNORE; AREA];
    let mut first = [0; AREA];
    for start in 0..AREA {
        let h = heights[start];
        if h == 0 || floor[start] == 0 {
            continue;
        }
        let home = homes[stacks[(h - 1) * AREA + start] as usize];
        assert_ne!(home, usize::MAX, "top slime has no matching nest");
        if start == home {
            distances[start] = 0;
            continue;
        }
        let mut dist = [IGNORE; AREA];
        let mut masks = [0_u32; AREA];
        dist[start] = 0;
        let mut queue = VecDeque::from([start]);
        while let Some(p) = queue.pop_front() {
            if dist[p] >= dist[home] {
                break;
            }
            for &(q, action) in &edges[p] {
                if q == start || (p == start && action % 8 + 1 > h) {
                    continue;
                }
                let next_distance = dist[p] + 1;
                let mask = if p == start {
                    1_u32 << action
                } else {
                    masks[p]
                };
                if dist[q] == IGNORE {
                    dist[q] = next_distance;
                    masks[q] = mask;
                    queue.push_back(q);
                } else if dist[q] == next_distance {
                    masks[q] |= mask;
                }
            }
        }
        distances[start] = if dist[home] == IGNORE {
            UNREACHABLE
        } else {
            dist[home]
        };
        first[start] = masks[home];
    }
    (distances, first)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut dataset = PathBuf::new();
    let mut output = PathBuf::new();
    let mut cap = 64_usize;
    let mut threads = 8_usize;
    let mut args = env::args().skip(1);
    while let Some(key) = args.next() {
        let value = args.next().ok_or("missing option value")?;
        match key.as_str() {
            "--dataset" => dataset = value.into(),
            "--output" => output = value.into(),
            "--samples-per-episode" => cap = value.parse()?,
            "--threads" => threads = value.parse()?,
            _ => return Err(format!("unknown option {key}").into()),
        }
    }
    if cap == 0 || threads == 0 {
        return Err("cap and threads must be positive".into());
    }
    let mut reader = BufReader::new(File::open(dataset)?);
    let mut header = [0; 16];
    reader.read_exact(&mut header)?;
    if &header[..8] != b"A72TD001" {
        return Err("invalid teacher header".into());
    }
    let episodes = u64::from_le_bytes(header[8..].try_into()?);
    let mut writer = BufWriter::new(File::create(output)?);
    writer.write_all(MAGIC)?;
    writer.write_all(&0_u64.to_le_bytes())?;
    let mut total = 0_u64;
    let mut original_index = 0_u64;
    let mut histogram = [0_u64; 401];
    let mut multiple_first = 0_u64;
    for episode in 0..episodes {
        let mut board = [0; 814];
        reader.read_exact(&mut board)?;
        let n = board[8] as usize;
        if !(12..=20).contains(&n) {
            return Err("invalid board size".into());
        }
        let count = u32::from_le_bytes(board[810..814].try_into()?) as usize;
        let start_offset = reader.stream_position()?;
        let keep = cap.min(count);
        let mut snapshots = Vec::with_capacity(keep);
        for i in 0..keep {
            let index = if keep == 1 {
                0
            } else {
                i * (count - 1) / (keep - 1)
            };
            reader.seek(SeekFrom::Start(start_offset + index as u64 * 3204))?;
            let mut stacks = [0; 3200];
            reader.read_exact(&mut stacks)?;
            snapshots.push((original_index + index as u64, stacks));
        }
        let mut records = Vec::new();
        std::thread::scope(|scope| {
            let handles: Vec<_> = snapshots
                .chunks(keep.div_ceil(threads).max(1))
                .map(|chunk| {
                    let board = &board;
                    scope.spawn(move || {
                        chunk
                            .iter()
                            .map(|(index, stacks)| {
                                let (distance, mask) =
                                    labels(n, &board[10..410], &board[410..810], stacks);
                                (*index, distance, mask)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for handle in handles {
                records.extend(handle.join().expect("label worker panicked"));
            }
        });
        for (index, distance, mask) in records {
            writer.write_all(&index.to_le_bytes())?;
            for d in distance {
                writer.write_all(&d.to_le_bytes())?;
                if d != IGNORE {
                    histogram[d as usize] += 1;
                }
            }
            for m in mask {
                writer.write_all(&m.to_le_bytes())?;
                if m.count_ones() > 1 {
                    multiple_first += 1;
                }
            }
        }
        total += keep as u64;
        original_index += count as u64;
        reader.seek(SeekFrom::Start(start_offset + count as u64 * 3204))?;
        if (episode + 1) % 100 == 0 {
            eprintln!("episodes={}/{} snapshots={total}", episode + 1, episodes);
        }
    }
    writer.seek(SeekFrom::Start(8))?;
    writer.write_all(&total.to_le_bytes())?;
    writer.flush()?;
    println!(
        "{}",
        serde_json::json!({"samples":total,"distance_counts":histogram.to_vec(),"multiple_optimal_first_moves":multiple_first,"direction_order":["U","D","L","R"]})
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> ([u8; AREA], [u8; AREA], [u8; 3200]) {
        let mut floor = [0; AREA];
        for r in 0..12 {
            for c in 0..12 {
                floor[r * 20 + c] = 1;
            }
        }
        (floor, [0; AREA], [0; 3200])
    }
    #[test]
    fn all_shortest_first_directions_are_kept() {
        let (floor, mut nests, mut stacks) = fixture();
        nests[21] = 1;
        stacks[0] = 1;
        let (distance, masks) = labels(12, &floor, &nests, &stacks);
        assert_eq!(distance[0], 2);
        assert_eq!(masks[0], (1 << 8) | (1 << 24));
        assert_eq!(distance[2], IGNORE);
    }
    #[test]
    fn tower_shortcut_and_initial_jump_range() {
        let (floor, mut nests, mut stacks) = fixture();
        nests[4] = 1;
        nests[40] = 2;
        stacks[0] = 1;
        stacks[1] = 2;
        stacks[401] = 2;
        let (distance, masks) = labels(12, &floor, &nests, &stacks);
        assert_eq!(distance[0], 2);
        assert_eq!(masks[0], 1 << 24);
        // The original tower height is 2, not the hypothetical height 3.
        nests[3] = 2;
        nests[40] = 0;
        let (distance, masks) = labels(12, &floor, &nests, &stacks);
        assert_eq!(distance[1], 1);
        assert_eq!(masks[1], 1 << 25);
    }
    #[test]
    fn walls_and_full_destinations_block_routes() {
        let (mut floor, mut nests, mut stacks) = fixture();
        floor.fill(0);
        floor[0] = 1;
        floor[1] = 1;
        nests[1] = 1;
        nests[0] = 2;
        stacks[0] = 1;
        for h in 0..8 {
            stacks[h * AREA + 1] = 2;
        }
        let (distance, masks) = labels(12, &floor, &nests, &stacks);
        assert_eq!(distance[0], UNREACHABLE);
        assert_eq!(masks[0], 0);
        floor[1] = 0;
        stacks[1] = 0;
        let (distance, _) = labels(12, &floor, &nests, &stacks);
        assert_eq!(distance[0], UNREACHABLE);
    }

    #[test]
    fn labels_match_official_simulator_search_on_mixed_towers() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;
        use tools::{Input, Operation, State};
        let mut rng = ChaCha8Rng::seed_from_u64(72);
        for _ in 0..5 {
            let n = 12;
            let mut input = Input {
                n,
                k: 2,
                floor: (0..n * n).map(|_| rng.random_bool(0.8)).collect(),
                a: vec![0; n * n],
                plates: vec![0, n * n - 1],
                b: vec![0; 2],
            };
            input.floor[0] = true;
            input.floor[n * n - 1] = true;
            let mut state = State::new(&input);
            for p in 0..n * n {
                if input.floor[p] && rng.random_bool(0.25) {
                    state.stacks[p] = (0..rng.random_range(1..=8))
                        .map(|_| rng.random_range(1..=2))
                        .collect();
                }
            }
            // Start in a settled state; no matching top slime remains on a nest.
            for (color, &home) in input.plates.iter().enumerate() {
                while state.stacks[home].last() == Some(&(color + 1)) {
                    state.stacks[home].pop();
                }
            }
            let (mut floor, mut nests, mut stacks) = fixture();
            floor.fill(0);
            for p in 0..n * n {
                let padded = p / n * 20 + p % n;
                floor[padded] = u8::from(input.floor[p]);
                for (h, &color) in state.stacks[p].iter().enumerate() {
                    stacks[h * AREA + padded] = color as u8;
                }
            }
            for (color, &home) in input.plates.iter().enumerate() {
                nests[home / n * 20 + home % n] = (color + 1) as u8;
            }
            let (distance, first) = labels(n, &floor, &nests, &stacks);
            for start in (0..n * n).filter(|&p| !state.stacks[p].is_empty()).take(4) {
                let color = *state.stacks[start].last().unwrap();
                let home = input.plates[color - 1];
                let mut best = UNREACHABLE;
                let mut optimal = 0;
                for d in 0..4 {
                    for length in 1..=state.stacks[start].len() {
                        let op = Operation {
                            p: start,
                            k: state.stacks[start].len() - 1,
                            d,
                            l: length,
                        };
                        let mut initial = state.clone();
                        if initial.apply(&input, &op).is_err() {
                            continue;
                        }
                        let landing = tools::neighbor(n, start, d, length).unwrap();
                        let mut found = None;
                        let mut seen = vec![false; n * n];
                        seen[start] = true;
                        seen[landing] = true;
                        let mut queue = VecDeque::from([(landing, initial, 1_u16)]);
                        while let Some((p, current, steps)) = queue.pop_front() {
                            if p == home {
                                found = Some(steps);
                                break;
                            }
                            for direction in 0..4 {
                                for jump in 1..=current.stacks[p].len() {
                                    let op = Operation {
                                        p,
                                        k: current.stacks[p].len() - 1,
                                        d: direction,
                                        l: jump,
                                    };
                                    let mut next = current.clone();
                                    if next.apply(&input, &op).is_err() {
                                        continue;
                                    }
                                    let q = tools::neighbor(n, p, direction, jump).unwrap();
                                    if !seen[q] {
                                        seen[q] = true;
                                        queue.push_back((q, next, steps + 1));
                                    }
                                }
                            }
                        }
                        if let Some(steps) = found {
                            let bit = 1 << (d * 8 + length - 1);
                            if steps < best {
                                best = steps;
                                optimal = bit;
                            } else if steps == best {
                                optimal |= bit;
                            }
                        }
                    }
                }
                let padded = start / n * 20 + start % n;
                assert_eq!(distance[padded], best);
                assert_eq!(first[padded], optimal);
            }
        }
    }
}
