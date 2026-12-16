//! AHC061 adapter for the shared vector-environment protocol.

use ahcrl_env_core::{
    ContestEnv, DType, EnvFactory, EnvSpec, StepOutcome, TensorSpec, PROTOCOL_VERSION,
};
use serde::Deserialize;
use serde_json::Value;

use crate::vec_env::{EnvSlot, DEFAULT_PF_PARTICLES};

const BOARD_SIZE: usize = 10;
const MAX_PLAYERS: usize = 8;
const MAX_LEVEL: usize = 5;
const ORACLE_PARAMS_PER_PLAYER: usize = 5;
const PLAYER_AGG_FEATURES: usize = 4;
const NUM_PLANES: usize = 154;
const NUM_SPATIAL_PLANES: usize = 64;
const NUM_SCALARS: usize = 87;
const ACTION_FEATURE_DIM: usize = 17;
const SPATIAL_LEGAL_MASK: usize = 23;
const SPATIAL_COMP_START: usize = 24;
const SPATIAL_REACH_START: usize = SPATIAL_COMP_START + MAX_PLAYERS;
const SPATIAL_NEXT_GREEDY_START: usize = SPATIAL_REACH_START + MAX_PLAYERS;
const SPATIAL_DIST_OWNER_START: usize = SPATIAL_NEXT_GREEDY_START + MAX_PLAYERS;
const SPATIAL_DIST_COMP_START: usize = SPATIAL_DIST_OWNER_START + MAX_PLAYERS;
const SCALAR_TURN: usize = 0;
const SCALAR_M: usize = 1;
const SCALAR_U: usize = 2;
const SCALAR_SCORE_RATIO: usize = 3;
const SCALAR_SCORE_DIFF: usize = 4;
const SCALAR_PLAYER_SCORE_START: usize = 5;
const SCALAR_ORACLE_PARAM_START: usize = SCALAR_PLAYER_SCORE_START + MAX_PLAYERS;
const SCALAR_POS0_X_NORM: usize =
    SCALAR_ORACLE_PARAM_START + MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER;
const SCALAR_POS0_Y_NORM: usize = SCALAR_POS0_X_NORM + 1;
const SCALAR_PLAYER_AGG_START: usize = SCALAR_POS0_Y_NORM + 1;
const PLANE_M: usize = 24;
const PLANE_U: usize = 25;
const PLANE_SCORE_RATIO: usize = 26;
const PLANE_SCORE_DIFF: usize = 27;
const PLANE_LEGAL_MASK: usize = 28;
const PLANE_PLAYER_SCORE_START: usize = 29;
const PLANE_ORACLE_PARAM_START: usize = PLANE_PLAYER_SCORE_START + MAX_PLAYERS;
const PLANE_COMP_START: usize = PLANE_ORACLE_PARAM_START + MAX_PLAYERS * ORACLE_PARAMS_PER_PLAYER;
const PLANE_REACH_START: usize = PLANE_COMP_START + MAX_PLAYERS;
const PLANE_NEXT_GREEDY_START: usize = PLANE_REACH_START + MAX_PLAYERS;
const PLANE_DIST_OWNER_START: usize = PLANE_NEXT_GREEDY_START + MAX_PLAYERS;
const PLANE_DIST_COMP_START: usize = PLANE_DIST_OWNER_START + MAX_PLAYERS;
const PLANE_DIST_CENTER: usize = PLANE_DIST_COMP_START + MAX_PLAYERS;
const PLANE_X_NORM: usize = PLANE_DIST_CENTER + 1;
const PLANE_Y_NORM: usize = PLANE_X_NORM + 1;
const PLANE_POS0_X_NORM: usize = PLANE_Y_NORM + 1;
const PLANE_POS0_Y_NORM: usize = PLANE_POS0_X_NORM + 1;
const PLANE_PLAYER_AGG_START: usize = PLANE_POS0_Y_NORM + 1;
const PLAYER_AGG_OWNER_LEVEL_SUM: usize = 0;
const PLAYER_AGG_OWNER_LEVEL_VALUE_SUM: usize = 1;
const PLAYER_AGG_COMP_LEVEL_SUM: usize = 2;
const PLAYER_AGG_COMP_LEVEL_VALUE_SUM: usize = 3;
const BOARD_CELLS: usize = BOARD_SIZE * BOARD_SIZE;
const ALL_BOARD_BITS: u128 = (1_u128 << BOARD_CELLS) - 1;
const LEFT_EDGE_BITS: u128 = col_bits(0);
const RIGHT_EDGE_BITS: u128 = col_bits(BOARD_SIZE - 1);

type BoolBoard = [bool; BOARD_CELLS];
type FloatBoard = [f32; BOARD_CELLS];

const fn col_bits(col: usize) -> u128 {
    let mut bits = 0_u128;
    let mut row = 0_usize;
    while row < BOARD_SIZE {
        bits |= 1_u128 << (row * BOARD_SIZE + col);
        row += 1;
    }
    bits
}

fn plane_idx(plane: usize, x: usize, y: usize) -> usize {
    plane * BOARD_SIZE * BOARD_SIZE + x * BOARD_SIZE + y
}

fn set_plane_idx(plane_bytes: &mut [u8], idx: usize, value: f32) {
    let bits = f32_to_f16_bits(value).to_le_bytes();
    let offset = idx * std::mem::size_of::<u16>();
    plane_bytes[offset..offset + 2].copy_from_slice(&bits);
}

fn set_plane(plane_bytes: &mut [u8], plane: usize, x: usize, y: usize, value: f32) {
    set_plane_idx(plane_bytes, plane_idx(plane, x, y), value);
}

fn fill_plane(plane_bytes: &mut [u8], plane: usize, value: f32) {
    let bits = f32_to_f16_bits(value).to_le_bytes();
    let start = plane * BOARD_SIZE * BOARD_SIZE * std::mem::size_of::<u16>();
    let end = start + BOARD_SIZE * BOARD_SIZE * std::mem::size_of::<u16>();
    let (chunks, remainder) = plane_bytes[start..end].as_chunks_mut::<2>();
    debug_assert!(remainder.is_empty());
    for chunk in chunks {
        chunk.copy_from_slice(&bits);
    }
}

fn set_scalar(scalar_bytes: &mut [u8], idx: usize, value: f32) {
    let bits = f32_to_f16_bits(value).to_le_bytes();
    let offset = idx * std::mem::size_of::<u16>();
    scalar_bytes[offset..offset + 2].copy_from_slice(&bits);
}

fn neighbor_bits(bits: u128) -> u128 {
    (((bits & !RIGHT_EDGE_BITS) << 1)
        | ((bits & !LEFT_EDGE_BITS) >> 1)
        | (bits << BOARD_SIZE)
        | (bits >> BOARD_SIZE))
        & ALL_BOARD_BITS
}

fn flood_component(start_bit: u128, passable: u128) -> u128 {
    let mut visited = start_bit & passable;
    loop {
        let next = visited | (neighbor_bits(visited) & passable);
        if next == visited {
            return visited;
        }
        visited = next;
    }
}

fn bitboard_to_mask(bits: u128) -> BoolBoard {
    let mut mask = [false; BOARD_CELLS];
    let mut rest = bits;
    while rest != 0 {
        let idx = rest.trailing_zeros() as usize;
        mask[idx] = true;
        rest &= rest - 1;
    }
    mask
}

fn bitboard_to_candidates(bits: u128) -> Vec<(usize, usize)> {
    let mut candidates = Vec::with_capacity(bits.count_ones() as usize);
    let mut rest = bits;
    while rest != 0 {
        let idx = rest.trailing_zeros() as usize;
        candidates.push((idx / BOARD_SIZE, idx % BOARD_SIZE));
        rest &= rest - 1;
    }
    candidates
}

fn connected_component_mask_from_bits(start: (usize, usize), owner_bits: u128) -> BoolBoard {
    let start_bit = 1_u128 << (start.0 * BOARD_SIZE + start.1);
    bitboard_to_mask(flood_component(start_bit, owner_bits))
}

fn reach_mask_and_candidates_from_bits(
    start: (usize, usize),
    owner_bits: u128,
    occupied_other_bits: u128,
) -> (BoolBoard, Vec<(usize, usize)>) {
    let start_bit = 1_u128 << (start.0 * BOARD_SIZE + start.1);
    let own_component = flood_component(start_bit, owner_bits);
    let reachable = if own_component == 0 {
        start_bit
    } else {
        own_component | neighbor_bits(own_component)
    } & !occupied_other_bits
        & ALL_BOARD_BITS;
    (
        bitboard_to_mask(reachable),
        bitboard_to_candidates(reachable),
    )
}

fn dist_to_sources(sources: &BoolBoard) -> FloatBoard {
    const INF: i32 = 1 << 20;
    let mut dist = [INF; BOARD_CELLS];
    let mut has_source = false;
    for idx in 0..BOARD_CELLS {
        if sources[idx] {
            dist[idx] = 0;
            has_source = true;
        }
    }
    if !has_source {
        return [1.0; BOARD_CELLS];
    }

    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            let idx = x * BOARD_SIZE + y;
            let mut d = dist[idx];
            if x > 0 {
                d = d.min(dist[(x - 1) * BOARD_SIZE + y] + 1);
            }
            if y > 0 {
                d = d.min(dist[x * BOARD_SIZE + y - 1] + 1);
            }
            dist[idx] = d;
        }
    }
    for x in (0..BOARD_SIZE).rev() {
        for y in (0..BOARD_SIZE).rev() {
            let idx = x * BOARD_SIZE + y;
            let mut d = dist[idx];
            if x + 1 < BOARD_SIZE {
                d = d.min(dist[(x + 1) * BOARD_SIZE + y] + 1);
            }
            if y + 1 < BOARD_SIZE {
                d = d.min(dist[x * BOARD_SIZE + y + 1] + 1);
            }
            dist[idx] = d;
        }
    }

    let mut out = [0.0_f32; BOARD_CELLS];
    for idx in 0..BOARD_CELLS {
        let d = dist[idx];
        out[idx] = if d >= INF { 1.0 } else { d as f32 / 18.0 };
    }
    out
}

pub(crate) struct EncodedSlot {
    pub(crate) compact: bool,
    pub(crate) plane_bytes: Vec<u8>,
    pub(crate) scalar_bytes: Vec<u8>,
    pub(crate) action_feature_bytes: Vec<u8>,
    pub(crate) critic_oracle_bytes: Vec<u8>,
    pub(crate) mask: [u8; BOARD_CELLS],
}

impl EncodedSlot {
    pub(crate) fn new(compact: bool) -> Self {
        let plane_count = if compact {
            NUM_SPATIAL_PLANES
        } else {
            NUM_PLANES
        };
        Self {
            compact,
            plane_bytes: vec![0_u8; plane_count * BOARD_CELLS * std::mem::size_of::<u16>()],
            scalar_bytes: vec![
                0_u8;
                if compact {
                    NUM_SCALARS * std::mem::size_of::<u16>()
                } else {
                    0
                }
            ],
            action_feature_bytes: vec![
                0_u8;
                ACTION_FEATURE_DIM * BOARD_CELLS * std::mem::size_of::<u16>()
            ],
            critic_oracle_bytes: vec![
                0_u8;
                MAX_PLAYERS
                    * ORACLE_PARAMS_PER_PLAYER
                    * std::mem::size_of::<u16>()
            ],
            mask: [0_u8; BOARD_CELLS],
        }
    }
}

pub(crate) fn encode_slot_into(slot: &EnvSlot, out: &mut EncodedSlot) {
    let compact = out.compact;
    out.plane_bytes.fill(0);
    out.scalar_bytes.fill(0);
    out.action_feature_bytes.fill(0);
    out.critic_oracle_bytes.fill(0);
    out.mask.fill(0);

    let plane_bytes = &mut out.plane_bytes;
    let scalar_bytes = &mut out.scalar_bytes;
    let action_feature_bytes = &mut out.action_feature_bytes;
    let critic_oracle_bytes = &mut out.critic_oracle_bytes;

    let mut value_sum = 0.0_f32;
    let mut scores = [0.0_f32; MAX_PLAYERS];
    let mut owner_bits = [0_u128; MAX_PLAYERS];

    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            let value = slot.input.V[x][y] as f32;
            value_sum += value;
            let owner = slot.state.owner[x][y];
            if owner >= 0 {
                let player = owner as usize;
                scores[player] += value * slot.state.level[x][y] as f32;
                owner_bits[player] |= 1_u128 << (x * BOARD_SIZE + y);
            }
        }
    }
    let mean_value = (value_sum / (BOARD_SIZE * BOARD_SIZE) as f32).max(1.0);
    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            set_plane(plane_bytes, 0, x, y, slot.input.V[x][y] as f32 / mean_value);
        }
    }

    let mut player_map = [0_usize; MAX_PLAYERS];
    player_map[0] = 0;
    let mut enemy_order = [0_usize; MAX_PLAYERS];
    let num_enemies = slot.input.M.saturating_sub(1);
    for (idx, item) in enemy_order.iter_mut().take(num_enemies).enumerate() {
        *item = idx + 1;
    }
    enemy_order[..num_enemies].sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    for (rank, &player) in enemy_order[..num_enemies].iter().enumerate() {
        player_map[player] = rank + 1;
    }

    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            let owner = slot.state.owner[x][y];
            let mapped_owner = if owner < 0 {
                1
            } else {
                player_map[owner as usize] + 2
            };
            set_plane(plane_bytes, mapped_owner, x, y, 1.0);
        }
    }

    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            let level = slot.state.level[x][y];
            if (1..=MAX_LEVEL).contains(&level) {
                set_plane(plane_bytes, 9 + level, x, y, 1.0);
            }
        }
    }

    for (player, &mapped_player) in player_map[..slot.input.M].iter().enumerate() {
        let (x, y) = slot.state.pos[player];
        if mapped_player < MAX_PLAYERS && x < BOARD_SIZE && y < BOARD_SIZE {
            set_plane(plane_bytes, 15 + mapped_player, x, y, 1.0);
        }
    }

    let turn_val = (100.0 - slot.turn as f32) / 100.0;
    let m_val = slot.input.M as f32 / MAX_PLAYERS as f32;
    let u_val = slot.input.U as f32 / MAX_LEVEL as f32;
    let player0_score = scores[0];
    let max_ai_score = scores[1..slot.input.M]
        .iter()
        .fold(0.0_f32, |acc, &score| acc.max(score));
    let total_capacity = (value_sum * slot.input.U.max(1) as f32).max(1.0);
    let score_ratio = player0_score / max_ai_score.max(1.0);
    let score_diff = (player0_score - max_ai_score) / total_capacity;

    if compact {
        set_scalar(scalar_bytes, SCALAR_TURN, turn_val);
        set_scalar(scalar_bytes, SCALAR_M, m_val);
        set_scalar(scalar_bytes, SCALAR_U, u_val);
        set_scalar(scalar_bytes, SCALAR_SCORE_RATIO, score_ratio);
        set_scalar(scalar_bytes, SCALAR_SCORE_DIFF, score_diff);
    } else {
        fill_plane(plane_bytes, 23, turn_val);
        fill_plane(plane_bytes, PLANE_M, m_val);
        fill_plane(plane_bytes, PLANE_U, u_val);
        fill_plane(plane_bytes, PLANE_SCORE_RATIO, score_ratio);
        fill_plane(plane_bytes, PLANE_SCORE_DIFF, score_diff);
    }

    let occupied_pos_bits =
        slot.state
            .pos
            .iter()
            .enumerate()
            .fold(0_u128, |bits, (player, &(x, y))| {
                if player < slot.input.M {
                    bits | (1_u128 << (x * BOARD_SIZE + y))
                } else {
                    bits
                }
            });
    let comp_masks = (0..slot.input.M)
        .map(|player| {
            connected_component_mask_from_bits(slot.state.pos[player], owner_bits[player])
        })
        .collect::<Vec<_>>();
    let reach = (0..slot.input.M)
        .map(|player| {
            let pos_bit =
                1_u128 << (slot.state.pos[player].0 * BOARD_SIZE + slot.state.pos[player].1);
            let occupied_other_bits = occupied_pos_bits & !pos_bit;
            reach_mask_and_candidates_from_bits(
                slot.state.pos[player],
                owner_bits[player],
                occupied_other_bits,
            )
        })
        .collect::<Vec<_>>();
    let mut next_move_planes = Vec::with_capacity(slot.input.M);
    for (player, reach_entry) in reach.iter().enumerate() {
        if player == 0 {
            let mut plane = [0.0_f32; BOARD_CELLS];
            for (idx, &ok) in reach_entry.0.iter().enumerate() {
                plane[idx] = if ok { 1.0 } else { 0.0 };
            }
            next_move_planes.push(plane);
        } else {
            next_move_planes.push(
                slot.pfilters[player - 1].predictive_distribution_board100_for_candidates(
                    &slot.input,
                    &slot.state,
                    player,
                    &reach_entry.1,
                ),
            );
        }
    }

    for (idx, &ok) in reach[0].0.iter().enumerate() {
        out.mask[idx] = if ok { 1 } else { 0 };
    }
    let legal_mask_plane = if compact {
        SPATIAL_LEGAL_MASK
    } else {
        PLANE_LEGAL_MASK
    };
    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            set_plane(
                plane_bytes,
                legal_mask_plane,
                x,
                y,
                out.mask[x * BOARD_SIZE + y] as f32,
            );
        }
    }

    let posterior_means = slot
        .pfilters
        .iter()
        .map(|pf| pf.posterior_mean())
        .collect::<Vec<_>>();
    for player in 0..slot.input.M {
        let mapped_player = player_map[player];
        if mapped_player < MAX_PLAYERS {
            let norm_score = scores[player] / total_capacity;
            if compact {
                set_scalar(
                    scalar_bytes,
                    SCALAR_PLAYER_SCORE_START + mapped_player,
                    norm_score,
                );
            } else {
                fill_plane(
                    plane_bytes,
                    PLANE_PLAYER_SCORE_START + mapped_player,
                    norm_score,
                );
            }
            let param_start = if compact {
                SCALAR_ORACLE_PARAM_START + mapped_player * ORACLE_PARAMS_PER_PLAYER
            } else {
                PLANE_ORACLE_PARAM_START + mapped_player * ORACLE_PARAMS_PER_PLAYER
            };
            for param_idx in 0..ORACLE_PARAMS_PER_PLAYER {
                let posterior_value = if player > 0 {
                    let mean = posterior_means[player - 1];
                    (match param_idx {
                        0 => mean.wa,
                        1 => mean.wb,
                        2 => mean.wc,
                        3 => mean.wd,
                        4 => mean.eps,
                        _ => 0.0,
                    }) as f32
                } else {
                    0.0
                };
                let oracle_value = if player > 0 {
                    match param_idx {
                        0 => slot.input.wa[player - 1],
                        1 => slot.input.wb[player - 1],
                        2 => slot.input.wc[player - 1],
                        3 => slot.input.wd[player - 1],
                        4 => slot.input.eps[player - 1],
                        _ => 0.0,
                    }
                } else {
                    0.0
                };
                if compact {
                    set_scalar(scalar_bytes, param_start + param_idx, posterior_value);
                } else {
                    fill_plane(plane_bytes, param_start + param_idx, posterior_value);
                }
                let feature_idx = mapped_player * ORACLE_PARAMS_PER_PLAYER + param_idx;
                let feature_offset = feature_idx * std::mem::size_of::<u16>();
                critic_oracle_bytes[feature_offset..feature_offset + 2]
                    .copy_from_slice(&f32_to_f16_bits(oracle_value as f32).to_le_bytes());
            }
        }
    }

    let comp_start = if compact {
        SPATIAL_COMP_START
    } else {
        PLANE_COMP_START
    };
    let reach_start = if compact {
        SPATIAL_REACH_START
    } else {
        PLANE_REACH_START
    };
    let next_greedy_start = if compact {
        SPATIAL_NEXT_GREEDY_START
    } else {
        PLANE_NEXT_GREEDY_START
    };
    let dist_owner_start = if compact {
        SPATIAL_DIST_OWNER_START
    } else {
        PLANE_DIST_OWNER_START
    };
    let dist_comp_start = if compact {
        SPATIAL_DIST_COMP_START
    } else {
        PLANE_DIST_COMP_START
    };

    for player in 0..slot.input.M {
        let mapped_player = player_map[player];
        if mapped_player >= MAX_PLAYERS {
            continue;
        }
        for idx in 0..BOARD_SIZE * BOARD_SIZE {
            let x = idx / BOARD_SIZE;
            let y = idx % BOARD_SIZE;
            set_plane(
                plane_bytes,
                comp_start + mapped_player,
                x,
                y,
                comp_masks[player][idx] as u8 as f32,
            );
            set_plane(
                plane_bytes,
                reach_start + mapped_player,
                x,
                y,
                reach[player].0[idx] as u8 as f32,
            );
            set_plane(
                plane_bytes,
                next_greedy_start + mapped_player,
                x,
                y,
                next_move_planes[player][idx],
            );
        }

        let mut owner_source = [false; BOARD_CELLS];
        for x in 0..BOARD_SIZE {
            for y in 0..BOARD_SIZE {
                owner_source[x * BOARD_SIZE + y] = slot.state.owner[x][y] == player as i32;
            }
        }
        let dist_owner = dist_to_sources(&owner_source);
        let dist_comp = dist_to_sources(&comp_masks[player]);
        for idx in 0..BOARD_SIZE * BOARD_SIZE {
            let x = idx / BOARD_SIZE;
            let y = idx % BOARD_SIZE;
            set_plane(
                plane_bytes,
                dist_owner_start + mapped_player,
                x,
                y,
                dist_owner[idx],
            );
            set_plane(
                plane_bytes,
                dist_comp_start + mapped_player,
                x,
                y,
                dist_comp[idx],
            );
        }

        let mut owner_level_sum = 0.0_f32;
        let mut owner_level_value_sum = 0.0_f32;
        let mut comp_level_sum = 0.0_f32;
        let mut comp_level_value_sum = 0.0_f32;
        for (idx, &in_component) in comp_masks[player].iter().enumerate() {
            let x = idx / BOARD_SIZE;
            let y = idx % BOARD_SIZE;
            let level = slot.state.level[x][y] as f32;
            let level_value = level * slot.input.V[x][y] as f32;
            if slot.state.owner[x][y] == player as i32 {
                owner_level_sum += level;
                owner_level_value_sum += level_value;
            }
            if in_component {
                comp_level_sum += level;
                comp_level_value_sum += level_value;
            }
        }

        let level_capacity = (BOARD_SIZE * BOARD_SIZE * slot.input.U.max(1)) as f32;
        if compact {
            let agg_start = SCALAR_PLAYER_AGG_START + mapped_player * PLAYER_AGG_FEATURES;
            set_scalar(
                scalar_bytes,
                agg_start + PLAYER_AGG_OWNER_LEVEL_SUM,
                owner_level_sum / level_capacity.max(1.0),
            );
            set_scalar(
                scalar_bytes,
                agg_start + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM,
                owner_level_value_sum / total_capacity,
            );
            set_scalar(
                scalar_bytes,
                agg_start + PLAYER_AGG_COMP_LEVEL_SUM,
                comp_level_sum / level_capacity.max(1.0),
            );
            set_scalar(
                scalar_bytes,
                agg_start + PLAYER_AGG_COMP_LEVEL_VALUE_SUM,
                comp_level_value_sum / total_capacity,
            );
        } else {
            let agg_start = PLANE_PLAYER_AGG_START + mapped_player * PLAYER_AGG_FEATURES;
            fill_plane(
                plane_bytes,
                agg_start + PLAYER_AGG_OWNER_LEVEL_SUM,
                owner_level_sum / level_capacity.max(1.0),
            );
            fill_plane(
                plane_bytes,
                agg_start + PLAYER_AGG_OWNER_LEVEL_VALUE_SUM,
                owner_level_value_sum / total_capacity,
            );
            fill_plane(
                plane_bytes,
                agg_start + PLAYER_AGG_COMP_LEVEL_SUM,
                comp_level_sum / level_capacity.max(1.0),
            );
            fill_plane(
                plane_bytes,
                agg_start + PLAYER_AGG_COMP_LEVEL_VALUE_SUM,
                comp_level_value_sum / total_capacity,
            );
        }
    }

    let (pos0_x, pos0_y) = slot.state.pos[0];
    let inv_board_span = 1.0_f32 / (BOARD_SIZE - 1) as f32;
    if compact {
        set_scalar(
            scalar_bytes,
            SCALAR_POS0_X_NORM,
            pos0_x as f32 * inv_board_span,
        );
        set_scalar(
            scalar_bytes,
            SCALAR_POS0_Y_NORM,
            pos0_y as f32 * inv_board_span,
        );
    } else {
        for x in 0..BOARD_SIZE {
            for y in 0..BOARD_SIZE {
                let dx = (x as f32 - 4.5).abs();
                let dy = (y as f32 - 4.5).abs();
                set_plane(plane_bytes, PLANE_DIST_CENTER, x, y, (dx + dy) / 9.0);
                set_plane(plane_bytes, PLANE_X_NORM, x, y, x as f32 * inv_board_span);
                set_plane(plane_bytes, PLANE_Y_NORM, x, y, y as f32 * inv_board_span);
                set_plane(
                    plane_bytes,
                    PLANE_POS0_X_NORM,
                    x,
                    y,
                    pos0_x as f32 * inv_board_span,
                );
                set_plane(
                    plane_bytes,
                    PLANE_POS0_Y_NORM,
                    x,
                    y,
                    pos0_y as f32 * inv_board_span,
                );
            }
        }
    }

    let top1_player = if num_enemies > 0 { enemy_order[0] } else { 0 };
    let second_ai_score = if num_enemies > 1 {
        scores[enemy_order[1]]
    } else {
        0.0_f32
    };
    let cur_official = (1.0_f32 + player0_score / max_ai_score.max(1.0)).log2();
    let inv_u = 1.0_f32 / slot.input.U.max(1) as f32;
    let inv_4mean = 1.0_f32 / (4.0_f32 * mean_value);
    for x in 0..BOARD_SIZE {
        for y in 0..BOARD_SIZE {
            let idx = x * BOARD_SIZE + y;
            if out.mask[idx] == 0 {
                continue;
            }
            let owner = slot.state.owner[x][y];
            let level = slot.state.level[x][y];
            let value = slot.input.V[x][y] as f32;

            let (
                delta_s0_raw,
                delta_s_enemy_raw,
                is_expand_empty,
                is_upgrade_own,
                is_wasted_move,
                is_capture_lv1,
                is_bounce_attack,
                next_level,
            ) = if owner == -1 {
                (
                    value, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 1,
                )
            } else if owner == 0 {
                if level < slot.input.U {
                    (
                        value,
                        0.0_f32,
                        0.0_f32,
                        1.0_f32,
                        0.0_f32,
                        0.0_f32,
                        0.0_f32,
                        level + 1,
                    )
                } else {
                    (
                        0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 0.0_f32, level,
                    )
                }
            } else if level == 1 {
                (value, value, 0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, 0.0_f32, 1)
            } else {
                (
                    0.0_f32,
                    value,
                    0.0_f32,
                    0.0_f32,
                    0.0_f32,
                    0.0_f32,
                    1.0_f32,
                    level - 1,
                )
            };

            let is_top1_owner = top1_player > 0 && owner == top1_player as i32;
            let delta_s_top1_raw = if is_top1_owner {
                delta_s_enemy_raw
            } else {
                0.0_f32
            };
            let new_max_ai = if is_top1_owner {
                (max_ai_score - delta_s_top1_raw).max(second_ai_score)
            } else {
                max_ai_score
            };
            let new_official =
                (1.0_f32 + (player0_score + delta_s0_raw) / new_max_ai.max(1.0)).log2();
            let delta_official = new_official - cur_official;

            let mut p_none = 1.0_f32;
            for enemy_plane in next_move_planes.iter().skip(1) {
                p_none *= 1.0_f32 - enemy_plane[idx].clamp(0.0, 1.0);
            }
            let p_any = 1.0_f32 - p_none;
            let p_top1 = if top1_player > 0 {
                next_move_planes[top1_player][idx]
            } else {
                0.0_f32
            };
            let p_collision_fail = if owner != 0 { p_any } else { 0.0_f32 };
            let p_defend_own = if owner == 0 { p_any } else { 0.0_f32 };

            let dist_pos0 = (x.abs_diff(pos0_x) + y.abs_diff(pos0_y)) as f32 / 18.0_f32;
            let mut adj_unowned_val = 0.0_f32;
            let mut adj_own_cnt = 0.0_f32;
            const DIRS: [(isize, isize); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
            for (dx, dy) in DIRS {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                if nx >= 0 && nx < BOARD_SIZE as isize && ny >= 0 && ny < BOARD_SIZE as isize {
                    let ux = nx as usize;
                    let uy = ny as usize;
                    if slot.state.owner[ux][uy] == 0 {
                        adj_own_cnt += 1.0_f32;
                    } else {
                        adj_unowned_val += slot.input.V[ux][uy] as f32;
                    }
                }
            }

            let features = [
                delta_official,
                delta_s0_raw / total_capacity,
                delta_s_top1_raw / total_capacity,
                delta_s_enemy_raw / total_capacity,
                is_expand_empty,
                is_upgrade_own,
                is_wasted_move,
                is_capture_lv1,
                is_bounce_attack,
                next_level as f32 * inv_u,
                p_any,
                p_top1,
                p_collision_fail,
                p_defend_own,
                dist_pos0,
                adj_unowned_val * inv_4mean,
                adj_own_cnt * 0.25_f32,
            ];
            for (feat_idx, &feat_val) in features.iter().enumerate() {
                set_plane(action_feature_bytes, feat_idx, x, y, feat_val);
            }
        }
    }
}

fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;

    if exp == 0xff {
        if mant == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00;
    }

    let half_exp = exp - 127 + 15;
    if half_exp >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            return sign;
        }
        let mantissa = mant | 0x800000;
        let shift = (14 - half_exp) as u32;
        let mut half_mant = (mantissa >> shift) as u16;
        let round_bit = 1_u32 << (shift - 1);
        if (mantissa & round_bit) != 0 {
            half_mant = half_mant.wrapping_add(1);
        }
        return sign | half_mant;
    }

    let mut half = sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16);
    if (mant & 0x00001000) != 0 {
        half = half.wrapping_add(1);
    }
    half
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Ahc061Config {
    pub fixed_m: Option<usize>,
    pub fixed_u: Option<usize>,
    pub pf_particles: usize,
    pub seed_group_size: u64,
    pub compact_obs: bool,
}

impl Default for Ahc061Config {
    fn default() -> Self {
        Self {
            fixed_m: None,
            fixed_u: None,
            pf_particles: DEFAULT_PF_PARTICLES,
            seed_group_size: 1,
            compact_obs: false,
        }
    }
}

impl Ahc061Config {
    fn validate(&self) -> Result<(), String> {
        if self.pf_particles == 0 {
            return Err("pf_particles must be positive".to_owned());
        }
        if self.seed_group_size == 0 {
            return Err("seed_group_size must be positive".to_owned());
        }
        if let Some(m) = self.fixed_m {
            if !(2..=MAX_PLAYERS).contains(&m) {
                return Err(format!("fixed_m must be in 2..={MAX_PLAYERS}, got {m}"));
            }
        }
        if let Some(u) = self.fixed_u {
            if !(1..=MAX_LEVEL).contains(&u) {
                return Err(format!("fixed_u must be in 1..={MAX_LEVEL}, got {u}"));
            }
        }
        Ok(())
    }
}

pub struct Ahc061Factory {
    config: Ahc061Config,
}

impl EnvFactory for Ahc061Factory {
    type Env = EnvSlot;

    fn from_config(config: Value) -> Result<Self, String> {
        let config: Ahc061Config =
            serde_json::from_value(config).map_err(|error| error.to_string())?;
        config.validate()?;
        Ok(Self { config })
    }

    fn spec(&self) -> EnvSpec {
        let mut observations = if self.config.compact_obs {
            vec![
                TensorSpec {
                    name: "spatial_planes".to_owned(),
                    dtype: DType::F16,
                    shape: vec![NUM_SPATIAL_PLANES, BOARD_SIZE, BOARD_SIZE],
                },
                TensorSpec {
                    name: "scalars".to_owned(),
                    dtype: DType::F16,
                    shape: vec![NUM_SCALARS],
                },
            ]
        } else {
            vec![TensorSpec {
                name: "planes".to_owned(),
                dtype: DType::F16,
                shape: vec![NUM_PLANES, BOARD_SIZE, BOARD_SIZE],
            }]
        };
        observations.extend([
            TensorSpec {
                name: "action_features".to_owned(),
                dtype: DType::F16,
                shape: vec![ACTION_FEATURE_DIM, BOARD_SIZE, BOARD_SIZE],
            },
            TensorSpec {
                name: "mask".to_owned(),
                dtype: DType::U8,
                shape: vec![BOARD_CELLS],
            },
            TensorSpec {
                name: "critic_oracle".to_owned(),
                dtype: DType::F16,
                shape: vec![MAX_PLAYERS, ORACLE_PARAMS_PER_PLAYER],
            },
        ]);
        EnvSpec {
            protocol_version: PROTOCOL_VERSION,
            observations,
            metrics: vec![],
        }
    }

    fn create(&self, seed: u64) -> Result<Self::Env, String> {
        // Callers using seed_group_size > 1 must align seed_start to a multiple of
        // seed_group_size with seed_stride == 1 so each consecutive group shares one input.
        let group = self.config.seed_group_size.max(1);
        Ok(EnvSlot::from_seed_with_options(
            seed / group,
            self.config.fixed_m,
            self.config.fixed_u,
            self.config.pf_particles,
            self.config.compact_obs,
        ))
    }
}

impl ContestEnv for EnvSlot {
    fn fork_for_search(&self) -> Result<Self, String> {
        Ok(self.fork_for_pf_search())
    }

    fn validate_action(&self, action: u32) -> Result<(), String> {
        let action = action as usize;
        if self.done {
            return Err("cannot step a finished environment".to_owned());
        }
        let is_legal = if let Some(encoded) = self.encoded.as_ref() {
            action < BOARD_CELLS && encoded.mask[action] != 0
        } else {
            action < BOARD_CELLS && self.mask()[action]
        };
        if !is_legal {
            return Err(format!("invalid action {action}"));
        }
        Ok(())
    }

    fn initial_outcome(&self) -> StepOutcome {
        StepOutcome {
            reward: 0.0,
            done: self.done,
            score: self.score(),
        }
    }

    fn step(&mut self, action: u32) -> Result<StepOutcome, String> {
        self.validate_action(action)?;
        self.step_action_index(action as usize)?;
        Ok(StepOutcome {
            reward: self.reward as f32,
            done: self.done,
            score: self.score(),
        })
    }

    fn prepare_observation(&mut self) -> Result<(), String> {
        self.refresh_encoded();
        Ok(())
    }

    fn write_observation(&self, name: &str, destination: &mut [u8]) -> Result<(), String> {
        let encoded = self
            .encoded
            .as_ref()
            .expect("observation cache is initialized");
        match name {
            "planes" | "spatial_planes" => {
                if destination.len() != encoded.plane_bytes.len() {
                    return Err(format!(
                        "{name} destination has {} bytes, expected {}",
                        destination.len(),
                        encoded.plane_bytes.len()
                    ));
                }
                destination.copy_from_slice(&encoded.plane_bytes);
                Ok(())
            }
            "scalars" => {
                if destination.len() != encoded.scalar_bytes.len() {
                    return Err(format!(
                        "scalars destination has {} bytes, expected {}",
                        destination.len(),
                        encoded.scalar_bytes.len()
                    ));
                }
                destination.copy_from_slice(&encoded.scalar_bytes);
                Ok(())
            }
            "action_features" => {
                if destination.len() != encoded.action_feature_bytes.len() {
                    return Err(format!(
                        "action_features destination has {} bytes, expected {}",
                        destination.len(),
                        encoded.action_feature_bytes.len()
                    ));
                }
                destination.copy_from_slice(&encoded.action_feature_bytes);
                Ok(())
            }
            "mask" => {
                if destination.len() != BOARD_CELLS {
                    return Err(format!(
                        "mask destination has {} bytes, expected {BOARD_CELLS}",
                        destination.len()
                    ));
                }
                destination.copy_from_slice(&encoded.mask);
                Ok(())
            }
            "critic_oracle" => {
                if destination.len() != encoded.critic_oracle_bytes.len() {
                    return Err(format!(
                        "critic_oracle destination has {} bytes, expected {}",
                        destination.len(),
                        encoded.critic_oracle_bytes.len()
                    ));
                }
                destination.copy_from_slice(&encoded.critic_oracle_bytes);
                Ok(())
            }
            _ => Err(format!("unknown observation {name}")),
        }
    }

    fn write_metric(&self, name: &str, _destination: &mut [u8]) -> Result<(), String> {
        Err(format!("unknown metric {name}"))
    }
}
