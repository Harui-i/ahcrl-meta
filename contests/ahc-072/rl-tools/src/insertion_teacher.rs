//! Nearest-first, zero/one-cost ride-sharing insertion, matching eval/rulebase2.cpp.
//! All tower transitions use the official simulator. There is no time cutoff.

use std::collections::VecDeque;

use tools::{neighbor, Input, Operation, State};

use crate::{MAX_OFFICIAL_STEPS, MAX_STACK_HEIGHT};

struct Interval {
    cell: usize,
    begin: usize,
    end: usize,
    tower: Vec<usize>,
}

struct Timeline {
    intervals: Vec<Interval>,
    by_cell: Vec<Vec<usize>>,
}

impl Timeline {
    fn at(&self, cell: usize, time: usize) -> usize {
        let ids = &self.by_cell[cell];
        ids[ids.partition_point(|&id| self.intervals[id].begin <= time) - 1]
    }
}

#[derive(Clone)]
enum Transition {
    Start,
    Added { time: usize, operation: Operation },
    Existing { time: usize, retained: usize },
}

#[derive(Clone)]
struct Label {
    interval: Option<usize>,
    z: usize,
    time: usize,
    cost: usize,
    parent: Option<usize>,
    transition: Transition,
    alive: bool,
}

struct Search {
    labels: Vec<Label>,
    frontier: Vec<[Vec<usize>; MAX_STACK_HEIGHT]>,
    queue: VecDeque<usize>,
}

fn normalize(tower: &[usize], mut z: usize, color: usize) -> usize {
    while z < tower.len() && tower[z] == color {
        z += 1;
    }
    z
}

impl Search {
    fn enqueue(&mut self, mut label: Label, timeline: &Timeline, color: usize) {
        if let Some(interval) = label.interval {
            let tower = &timeline.intervals[interval].tower;
            if tower.len() >= MAX_STACK_HEIGHT {
                return;
            }
            label.z = normalize(tower, label.z, color);
            let bucket = &mut self.frontier[interval][label.z];
            // Retain Pareto arrivals: fewer jumps at a later time can miss a ride.
            if bucket.iter().any(|&id| {
                let old = &self.labels[id];
                old.alive && old.cost <= label.cost && old.time <= label.time
            }) {
                return;
            }
            for &id in bucket.iter() {
                let old = &mut self.labels[id];
                if old.cost >= label.cost && old.time >= label.time {
                    old.alive = false;
                }
            }
            bucket.push(self.labels.len());
        }
        let id = self.labels.len();
        let zero = label
            .parent
            .is_some_and(|parent| label.cost == self.labels[parent].cost);
        self.labels.push(label);
        if zero {
            self.queue.push_front(id);
        } else {
            self.queue.push_back(id);
        }
    }
}

struct Planner<'a> {
    input: &'a Input,
    inserted: Vec<bool>,
    rays: Vec<[Vec<usize>; 4]>,
    schedule: Vec<Operation>,
}

impl<'a> Planner<'a> {
    fn new(input: &'a Input) -> Self {
        let cells = input.n * input.n;
        let mut rays: Vec<[Vec<usize>; 4]> = (0..cells)
            .map(|_| std::array::from_fn(|_| Vec::new()))
            .collect();
        for (cell, directions) in rays.iter_mut().enumerate() {
            if !input.floor[cell] {
                continue;
            }
            for (direction, ray) in directions.iter_mut().enumerate() {
                for length in 1..=MAX_STACK_HEIGHT {
                    let Some(target) = neighbor(input.n, cell, direction, length) else {
                        break;
                    };
                    if !input.floor[target] {
                        break;
                    }
                    ray.push(target);
                }
            }
        }
        Self {
            input,
            inserted: vec![false; cells],
            rays,
            schedule: Vec::new(),
        }
    }

    fn timeline(&self) -> Result<Timeline, String> {
        let mut base_input = self.input.clone();
        for (cell, color) in base_input.a.iter_mut().enumerate() {
            if !self.inserted[cell] {
                *color = 0;
            }
        }
        let mut state = State::new(&base_input);
        let mut timeline = Timeline {
            intervals: Vec::new(),
            by_cell: vec![Vec::new(); self.input.n * self.input.n],
        };
        for (cell, tower) in state.stacks.iter().enumerate() {
            timeline.by_cell[cell].push(timeline.intervals.len());
            timeline.intervals.push(Interval {
                cell,
                begin: 0,
                end: self.schedule.len(),
                tower: tower.clone(),
            });
        }
        for (time, operation) in self.schedule.iter().enumerate() {
            state.apply(self.input, operation)?;
            let target = self.rays[operation.p][operation.d][operation.l - 1];
            for cell in [operation.p, target] {
                let previous = *timeline.by_cell[cell].last().unwrap();
                timeline.intervals[previous].end = time;
                timeline.by_cell[cell].push(timeline.intervals.len());
                timeline.intervals.push(Interval {
                    cell,
                    begin: time + 1,
                    end: self.schedule.len(),
                    tower: state.stacks[cell].clone(),
                });
            }
        }
        if state.stacks.iter().any(|tower| !tower.is_empty()) {
            return Err("base insertion schedule did not return every slime".into());
        }
        Ok(timeline)
    }

    /// Simulate the existing event with one extra slime. Track its slot through
    /// reversal; official absorption only removes a suffix, so the slot survives
    /// exactly when it is below the resulting height. Then remove the extra
    /// slime and compare with the original schedule to forbid blocked returns.
    fn follow_event(
        &self,
        timeline: &Timeline,
        label: &Label,
        color: usize,
        slot: usize,
        stays: bool,
        scratch: &mut State,
    ) -> Option<Label> {
        let interval = &timeline.intervals[label.interval?];
        let time = interval.end;
        let mut operation = self.schedule[time].clone();
        let source = operation.p;
        let target = self.rays[source][operation.d][operation.l - 1];
        let from = &timeline.intervals[timeline.at(source, time)].tower;
        let to = &timeline.intervals[timeline.at(target, time)].tower;
        scratch.stacks[source].clone_from(from);
        scratch.stacks[target].clone_from(to);
        scratch.stacks[interval.cell].insert(slot, color);
        let (next_cell, next_z) = if interval.cell == source {
            if stays {
                operation.k += 1;
                (source, slot)
            } else {
                (target, to.len() + from.len() - slot)
            }
        } else {
            (target, slot)
        };
        scratch.apply(self.input, &operation).ok()?;
        let survived = next_z < scratch.stacks[next_cell].len();
        if survived {
            scratch.stacks[next_cell].remove(next_z);
        }
        for cell in [source, target] {
            if scratch.stacks[cell] != timeline.intervals[timeline.at(cell, time + 1)].tower {
                return None;
            }
        }
        Some(Label {
            interval: survived.then(|| timeline.at(next_cell, time + 1)),
            z: next_z,
            time: time + 1,
            cost: label.cost,
            parent: None,
            transition: Transition::Existing {
                time,
                retained: operation.k,
            },
            alive: true,
        })
    }

    fn insert(&self, cell: usize) -> Result<Vec<Operation>, String> {
        let color = self.input.a[cell];
        let home = self.input.plates[color - 1];
        let timeline = self.timeline()?;
        let mut search = Search {
            labels: Vec::new(),
            frontier: (0..timeline.intervals.len())
                .map(|_| std::array::from_fn(|_| Vec::new()))
                .collect(),
            queue: VecDeque::new(),
        };
        search.enqueue(
            Label {
                interval: Some(timeline.at(cell, 0)),
                z: 0,
                time: 0,
                cost: 0,
                parent: None,
                transition: Transition::Start,
                alive: true,
            },
            &timeline,
            color,
        );
        // Only endpoints participate in apply; their towers are overwritten on
        // every transition. Reuse storage instead of cloning the whole board.
        let mut scratch = State {
            stacks: vec![Vec::new(); self.input.n * self.input.n],
            received: vec![0; self.input.k],
            t: 0,
        };
        let mut goal = None;
        while let Some(id) = search.queue.pop_front() {
            let label = search.labels[id].clone();
            if !label.alive {
                continue;
            }
            let Some(interval_id) = label.interval else {
                goal = Some(id);
                break;
            };
            let interval = &timeline.intervals[interval_id];
            let cell = interval.cell;
            let height = interval.tower.len();
            let mut low = label.z;
            while low > 0 && interval.tower[low - 1] == color {
                low -= 1;
            }
            if interval.end < self.schedule.len() {
                let operation = &self.schedule[interval.end];
                let slots = if cell == operation.p {
                    vec![
                        (low, true, low <= operation.k),
                        (label.z, false, label.z >= operation.k),
                    ]
                } else {
                    vec![(label.z, false, true)]
                };
                for (slot, stays, allowed) in slots {
                    if !allowed {
                        continue;
                    }
                    if let Some(mut next) =
                        self.follow_event(&timeline, &label, color, slot, stays, &mut scratch)
                    {
                        next.parent = Some(id);
                        search.enqueue(next, &timeline, color);
                    }
                }
            }
            if label.z != height {
                continue;
            }
            for (direction, ray) in self.rays[cell].iter().enumerate() {
                for (offset, &target) in ray.iter().take(height + 1).enumerate() {
                    let ids = &timeline.by_cell[target];
                    let first =
                        ids.partition_point(|&i| timeline.intervals[i].begin <= label.time) - 1;
                    for &destination_id in &ids[first..] {
                        let destination = &timeline.intervals[destination_id];
                        let time = label.time.max(destination.begin);
                        if time > interval.end {
                            break;
                        }
                        if destination.tower.len() >= MAX_STACK_HEIGHT {
                            continue;
                        }
                        search.enqueue(
                            Label {
                                interval: (target != home).then_some(destination_id),
                                z: destination.tower.len(),
                                time,
                                cost: label.cost + 1,
                                parent: Some(id),
                                transition: Transition::Added {
                                    time,
                                    operation: Operation {
                                        p: cell,
                                        k: height,
                                        d: direction,
                                        l: offset + 1,
                                    },
                                },
                                alive: true,
                            },
                            &timeline,
                            color,
                        );
                    }
                }
            }
        }
        let goal = goal.ok_or_else(|| format!("insertion path not found for cell {cell}"))?;
        let mut path = Vec::new();
        let mut cursor = goal;
        while let Some(parent) = search.labels[cursor].parent {
            path.push(cursor);
            cursor = parent;
        }
        let mut before = vec![Vec::new(); self.schedule.len() + 1];
        let mut updated = self.schedule.clone();
        for &id in path.iter().rev() {
            match &search.labels[id].transition {
                Transition::Added { time, operation } => before[*time].push(operation.clone()),
                Transition::Existing { time, retained } => updated[*time].k = *retained,
                Transition::Start => unreachable!(),
            }
        }
        let mut result = Vec::with_capacity(self.schedule.len() + search.labels[goal].cost);
        for (time, added) in before.into_iter().enumerate() {
            result.extend(added);
            if let Some(operation) = updated.get(time) {
                result.push(operation.clone());
            }
        }
        Ok(result)
    }

    fn order(&self) -> Vec<usize> {
        let mut distances = vec![vec![usize::MAX; self.input.n * self.input.n]; self.input.k];
        for (color, &home) in self.input.plates.iter().enumerate() {
            distances[color][home] = 0;
            let mut queue = VecDeque::from([home]);
            while let Some(cell) = queue.pop_front() {
                for ray in &self.rays[cell] {
                    if let Some(&next) = ray.first() {
                        if distances[color][next] == usize::MAX {
                            distances[color][next] = distances[color][cell] + 1;
                            queue.push_back(next);
                        }
                    }
                }
            }
        }
        let mut order: Vec<usize> = (0..self.input.a.len())
            .filter(|&cell| self.input.a[cell] != 0)
            .collect();
        order.sort_by_key(|&cell| {
            let color = self.input.a[cell] - 1;
            (distances[color][cell], self.input.b[color])
        });
        order
    }
}

/// Plan the entire episode before collecting snapshots, then replay these
/// operations through State::apply using the original, complete initial board.
pub fn plan(input: &Input) -> Result<Vec<Operation>, String> {
    let mut planner = Planner::new(input);
    for cell in planner.order() {
        planner.schedule = planner.insert(cell)?;
        planner.inserted[cell] = true;
    }
    if planner.schedule.len() > MAX_OFFICIAL_STEPS {
        return Err("insertion schedule exceeds the official operation limit".into());
    }
    Ok(planner.schedule)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line_input() -> Input {
        let n = 12;
        let mut floor = vec![false; n * n];
        floor[..7].fill(true);
        let mut a = vec![0; n * n];
        a[0] = 2;
        a[1..5].fill(1);
        Input {
            n,
            k: 2,
            floor,
            a,
            plates: vec![6, 5],
            b: vec![4, 1],
        }
    }

    #[test]
    fn insertion_returns_every_slime_using_supports_and_group_rides() {
        let input = line_input();
        let operations = plan(&input).unwrap();
        let mut state = State::new(&input);
        let mut grouped = false;
        for operation in &operations {
            grouped |= state.stacks[operation.p].len() - operation.k > 1;
            state.apply(&input, operation).unwrap();
        }
        assert_eq!(state.received, input.b);
        assert!(operations.iter().any(|operation| operation.l >= 2));
        assert!(grouped);
        assert!(operations.len() < 4 + 5 + 3 + 2 + 1);
    }

    #[test]
    fn normalization_exchanges_identical_slimes_without_crossing_other_colors() {
        let tower = [2, 1, 1, 3, 1];
        assert_eq!(normalize(&tower, 1, 1), 3);
        assert_eq!(normalize(&tower, 2, 1), 3);
        assert_eq!(normalize(&tower, 3, 1), 3);
        assert_eq!(normalize(&tower, 4, 1), 5);
    }

    #[test]
    fn insertion_routes_around_walls() {
        let mut input = line_input();
        input.floor.fill(true);
        input.floor[1] = false;
        input.a.fill(0);
        input.a[0] = 1;
        input.k = 1;
        input.plates = vec![2];
        input.b = vec![1];
        let operations = plan(&input).unwrap();
        assert_eq!(operations.len(), 4);
        let mut state = State::new(&input);
        for operation in &operations {
            state.apply(&input, operation).unwrap();
        }
        assert_eq!(state.received, input.b);
    }
}
