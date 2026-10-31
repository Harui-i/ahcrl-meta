//! Bounded subset BFS over the at most eight incompatible papers in each
//! independent four-window group. Compatible bit papers are never removed.
use crate::{K, N};
use tools::Plate;

pub fn paper_text(p: &Plate) -> String {
    (0..N)
        .map(|j| match (p.opaque >> j & 1, p.black >> j & 1) {
            (0, _) => '.',
            (_, 0) => '0',
            _ => '1',
        })
        .collect()
}

/// Returns legal moves using only the current target (no future requests).
/// Each paper is removed at most once per order: <= 128 moves in total.
pub fn plan(plates: &[Plate], order: &[usize], target: u64) -> Vec<(usize, usize)> {
    let mut order = order.to_vec();
    let mut moves = Vec::new();
    for group in 0..16 {
        let mask = 15_u64 << (4 * group);
        let local: Vec<usize> = order
            .iter()
            .copied()
            .filter(|&k| plates[k].opaque & mask != 0)
            .collect();
        let bad: Vec<usize> = local
            .iter()
            .copied()
            .filter(|&k| (plates[k].black ^ target) & plates[k].opaque != 0)
            .collect();
        assert!(bad.len() <= 8);
        let mut bad_bit = [0_usize; K];
        for (i, &k) in bad.iter().enumerate() {
            bad_bit[k] = 1 << i;
        }
        let count = 1 << bad.len();
        let mut parent = vec![usize::MAX; count];
        let mut via = vec![0; count];
        let mut queue = Vec::with_capacity(count);
        queue.push(0);
        parent[0] = 0;
        let mut head = 0;
        let goal = loop {
            let removed = queue[head];
            head += 1;
            let (mut covered, mut display) = (0, 0);
            let mut visible_bad = Vec::new();
            for &k in &local {
                if removed & bad_bit[k] != 0 {
                    continue;
                }
                let p = &plates[k];
                let exposed = p.opaque & !covered;
                if exposed != 0 && bad_bit[k] != 0 {
                    visible_bad.push(k);
                }
                display |= exposed & p.black;
                covered |= p.opaque;
            }
            // Correct single-bit papers remain, so removed papers at the tail
            // cannot affect the display or visibility of remaining papers.
            assert_eq!(covered & mask, mask);
            if (display ^ target) & mask == 0 {
                break removed;
            }
            for k in visible_bad {
                let next = removed | bad_bit[k];
                if parent[next] == usize::MAX {
                    parent[next] = removed;
                    via[next] = k;
                    queue.push(next);
                }
            }
            assert!(
                head < queue.len(),
                "correct bit papers guarantee reachability"
            );
        };
        let mut selected = Vec::new();
        let mut node = goal;
        while node != 0 {
            selected.push(via[node]);
            node = parent[node];
        }
        for k in selected.into_iter().rev() {
            let pos = order.iter().position(|&v| v == k).unwrap();
            order.remove(pos);
            // Earliest global depth equivalent to the back of this group.
            // Other groups' relative order (and display) is unchanged.
            let d = order
                .iter()
                .rposition(|&v| plates[v].opaque & mask != 0)
                .unwrap()
                + 1;
            order.insert(d, k);
            moves.push((k, d));
        }
    }
    moves
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::design;
    use tools::{Action, State};

    #[test]
    fn complete_episodes_are_legal_bounded_and_match_official_score() {
        for name in ["frequent_four", "basic"] {
            for seed in 0..3 {
                let input = tools::generate(seed, &Default::default());
                let plates = design(&input, name);
                let mut state = State::new(&input);
                let mut output = String::new();
                for p in &plates {
                    output.push_str(&format!("{}\n", paper_text(p)));
                    state.apply(&input, &Action::Design(p.clone())).unwrap();
                }
                for &request in &input.requests {
                    let target = tools::mask(&input.A[request], b'1');
                    let moves = plan(&plates, &state.order, target);
                    assert!(moves.len() <= 128);
                    output.push_str(&format!("{}\n", moves.len()));
                    for (k, d) in moves {
                        state.apply(&input, &Action::Move(k, d)).unwrap();
                        output.push_str(&format!("{k} {d}\n"));
                    }
                    assert_eq!(state.display().0, target);
                    state.apply(&input, &Action::Finish).unwrap();
                }
                assert_eq!(state.mistakes, 0);
                let output = tools::parse_output(&input, &output).unwrap();
                assert_eq!(
                    tools::evaluate(&input, &output).verdict(),
                    &Ok(state.moves as i64)
                );
            }
        }
    }
}
