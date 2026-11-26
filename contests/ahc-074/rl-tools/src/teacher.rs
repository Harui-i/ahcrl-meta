//! Staircase teacher imported from the supplied reference solution.
//! The compressed policy is opaque: its generating algorithm is not available.
//! Design search uses fixed work budgets so dataset and rollout designs agree.
#![allow(clippy::needless_range_loop)]
use crate::{K, N};
use std::collections::HashMap;
use std::sync::OnceLock;
use tools::{Input, Plate};
const B: usize = 8;
const M: usize = 9;
const NT: usize = 256;
const GROUPS: usize = 8;
const ENTRY: usize = 5;
const BLOB_RAW_LEN: usize = 2954380;
const LZ_LEN: usize = 441928;
const CODE_BITS: [u8; 256] = [
    3, 4, 7, 4, 8, 8, 9, 5, 8, 9, 10, 8, 9, 9, 10, 3, 8, 9, 10, 9, 10, 11, 11, 8, 10, 10, 11, 10,
    11, 11, 11, 6, 9, 10, 10, 10, 11, 11, 11, 10, 11, 11, 11, 11, 11, 12, 12, 7, 8, 9, 10, 9, 10,
    10, 11, 9, 11, 11, 11, 10, 11, 11, 11, 6, 8, 10, 10, 11, 10, 11, 11, 11, 10, 11, 11, 12, 11,
    11, 12, 9, 10, 11, 11, 11, 10, 10, 11, 11, 10, 12, 11, 12, 11, 12, 11, 10, 9, 10, 11, 11, 10,
    11, 11, 11, 10, 11, 11, 11, 11, 10, 11, 9, 8, 8, 10, 8, 8, 10, 10, 9, 10, 11, 11, 10, 11, 10,
    11, 6, 8, 9, 10, 10, 9, 11, 11, 11, 11, 12, 12, 12, 11, 12, 12, 9, 10, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 11, 12, 11, 12, 12, 9, 10, 11, 11, 12, 11, 12, 12, 12, 11, 12, 10, 12, 11, 12, 12,
    10, 9, 9, 11, 11, 11, 11, 10, 11, 11, 12, 12, 12, 11, 12, 11, 10, 9, 10, 11, 11, 10, 11, 11,
    11, 10, 12, 12, 12, 11, 12, 12, 10, 10, 11, 11, 11, 11, 11, 11, 12, 10, 12, 11, 11, 11, 12, 11,
    10, 9, 11, 11, 12, 10, 11, 11, 11, 10, 11, 11, 12, 11, 12, 11, 10, 7, 8, 9, 7, 7, 8, 8, 7, 9,
    7, 8, 7, 8, 8, 9, 2,
];
const PACKED: &str = include_str!("staircase_policy.b64");

fn b64(s: &str) -> Vec<u8> {
    let mut o = Vec::new();
    let mut acc = 0u32;
    let mut n = 0;
    for b in s.bytes() {
        let x = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => continue,
            _ => continue,
        };
        acc = (acc << 6) | x as u32;
        n += 6;
        if n >= 8 {
            n -= 8;
            o.push((acc >> n) as u8);
            acc &= (1 << n) - 1;
        }
    }
    o
}
fn huff_decode(src: &[u8]) -> Vec<u8> {
    let max = *CODE_BITS.iter().max().unwrap() as usize;
    let mut counts = vec![0usize; max + 1];
    for &x in &CODE_BITS {
        if x > 0 {
            counts[x as usize] += 1;
        }
    }
    let mut first = vec![0usize; max + 1];
    let mut code = 0usize;
    for l in 1..=max {
        code = (code + counts[l - 1]) << 1;
        first[l] = code;
    }
    let mut syms = Vec::new();
    for l in 1..=max {
        for s in 0..256 {
            if CODE_BITS[s] as usize == l {
                syms.push(s as u8);
            }
        }
    }
    let mut out = Vec::with_capacity(LZ_LEN);
    let mut pos = 0usize;
    while out.len() < LZ_LEN {
        assert!(pos < src.len() * 8, "truncated Huffman payload");
        let mut c = 0usize;
        let mut found = false;
        for l in 1..=max {
            let bit = (src[pos / 8] >> (7 - pos % 8)) & 1;
            pos += 1;
            c = (c << 1) | bit as usize;
            if c >= first[l] && c - first[l] < counts[l] {
                out.push(
                    syms[(first[l] + (c - first[l])).checked_sub(first[l]).unwrap()
                        + (0..l).map(|q| counts[q]).sum::<usize>()],
                );
                found = true;
                break;
            }
        }
        assert!(found, "invalid Huffman code");
    }
    assert_eq!(out.len(), LZ_LEN);
    out
}
fn lz_decode(src: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(BLOB_RAW_LEN);
    let mut i = 0;
    while o.len() < BLOB_RAW_LEN {
        assert!(i < src.len(), "truncated LZ stream");
        let c = src[i];
        i += 1;
        for bit in 0..8 {
            if o.len() >= BLOB_RAW_LEN {
                break;
            }
            if c >> bit & 1 != 0 {
                assert!(i < src.len(), "truncated LZ literal");
                o.push(src[i]);
                i += 1;
            } else {
                assert!(i + 1 < src.len(), "truncated LZ match");
                let v = u16::from_le_bytes([src[i], src[i + 1]]) as usize;
                i += 2;
                let off = (v >> 4) + 1;
                let len = (v & 15) + 3;
                assert!(off <= o.len(), "invalid LZ offset");
                assert!(len <= BLOB_RAW_LEN - o.len(), "LZ output overflow");
                for _ in 0..len {
                    let x = o[o.len() - off];
                    o.push(x);
                }
            }
        }
    }
    assert_eq!(i, src.len(), "trailing LZ payload");
    assert_eq!(o.len(), BLOB_RAW_LEN);
    o
}
fn decode() -> (Vec<u8>, Vec<[u8; M]>) {
    let raw = lz_decode(&huff_decode(&b64(PACKED)));
    let ns = raw.len() / (NT * 4 + M);
    let ne = ns * NT;
    assert_eq!(raw.len(), ns * (NT * 4 + M));
    let mut tab = vec![0; ne * 5];
    for i in 0..ne {
        let mask = u16::from_le_bytes([raw[2 * ne + i], raw[3 * ne + i]]);
        tab[i * 5] = raw[i];
        tab[i * 5 + 1] = raw[ne + i];
        tab[i * 5 + 2] = mask.count_ones() as u8;
        tab[i * 5 + 3] = mask as u8;
        tab[i * 5 + 4] = (mask >> 8) as u8;
    }
    let ps = raw[ne * 4..].as_chunks::<M>().0.to_vec();
    (tab, ps)
}
fn reconstruct(p: [u8; M], q: &[u8; M], todo: u16, acts: &mut Vec<u8>) -> bool {
    if todo == 0 {
        return p == *q;
    }
    let mut visible = 0u16;
    for b in 0..M - 1 {
        for &k in &p {
            if k as usize >= b {
                visible |= 1 << k;
                break;
            }
        }
    }
    for k in 0..M as u8 {
        if (visible & todo) >> k & 1 == 0 {
            continue;
        }
        let rem = todo ^ (1 << k);
        let from = p.iter().position(|&x| x == k).unwrap();
        for d in 0..M {
            if d == from {
                continue;
            }
            let mut a = p;
            if from < d {
                for i in from..d {
                    a[i] = a[i + 1]
                }
            } else {
                for i in (d + 1..=from).rev() {
                    a[i] = a[i - 1]
                }
            }
            a[d] = k;
            let mut qi = 0;
            let mut ok = true;
            for &x in &a {
                if rem >> x & 1 != 0 {
                    continue;
                }
                while rem >> q[qi] & 1 != 0 {
                    qi += 1
                }
                if x != q[qi] {
                    ok = false;
                    break;
                }
                qi += 1;
            }
            if !ok {
                continue;
            }
            acts.push(k * M as u8 + d as u8);
            if reconstruct(a, q, rem, acts) {
                return true;
            }
            acts.pop();
        }
    }
    false
}
fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 7;
    *s ^= *s >> 9;
    *s
}
fn score(
    g: usize,
    windows: &[usize],
    flips: &[u8],
    barcodes: &[Vec<u8>],
    requests: &[usize],
    tab: &[u16],
) -> f64 {
    let mut labels = [0usize; 256];
    for i in 0..barcodes.len() {
        let mut t = 0;
        for b in 0..B {
            t |= (((barcodes[i][windows[g * B + b]] - b'0') ^ flips[g * B + b]) as usize) << b;
        }
        assert!(t < NT);
        labels[i] = t;
    }
    let mut st = 0usize;
    let mut cost = 0usize;
    for &r in requests {
        let v = tab[st * NT + labels[r]] as usize;
        cost += v >> 12;
        st = v & 4095;
    }
    cost as f64 / requests.len() as f64
}
fn score_pair(
    ga: usize,
    gb: usize,
    windows: &[usize],
    flips: &[u8],
    barcodes: &[Vec<u8>],
    requests: &[usize],
    tab: &[u16],
) -> (f64, f64) {
    let mut la = [0usize; 256];
    let mut lb = [0usize; 256];
    for i in 0..barcodes.len() {
        for b in 0..B {
            la[i] |=
                (((barcodes[i][windows[ga * B + b]] - b'0') ^ flips[ga * B + b]) as usize) << b;
            lb[i] |=
                (((barcodes[i][windows[gb * B + b]] - b'0') ^ flips[gb * B + b]) as usize) << b;
        }
    }
    let (mut a, mut b, mut ca, mut cb) = (0usize, 0usize, 0usize, 0usize);
    for &r in requests {
        let va = tab[a * NT + la[r]] as usize;
        let vb = tab[b * NT + lb[r]] as usize;
        ca += va >> 12;
        cb += vb >> 12;
        a = va & 4095;
        b = vb & 4095;
    }
    (
        ca as f64 / requests.len() as f64,
        cb as f64 / requests.len() as f64,
    )
}
fn evaluate_keys(keys: &[u64], columns: &[[u8; 256]], requests: &[usize], tab: &[u16]) -> Vec<u32> {
    let mut result = Vec::with_capacity(keys.len());
    for batch in keys.chunks(8) {
        let mut labels = [[0usize; 256]; 8];
        for (i, &key) in batch.iter().enumerate() {
            for b in 0..8 {
                let token = ((key >> (7 * b)) & 127) as usize;
                for r in 0..256 {
                    labels[i][r] |= (columns[token][r] as usize) << b;
                }
            }
        }
        let mut states = [0usize; 8];
        let mut costs = [0u32; 8];
        for &r in requests {
            for i in 0..8 {
                let v = tab[states[i] * 256 + labels[i][r]] as usize;
                states[i] = v & 4095;
                costs[i] += (v >> 12) as u32;
            }
        }
        result.extend_from_slice(&costs[..batch.len()]);
    }
    result
}
fn global_beam(w: &mut [usize], f: &mut [u8], barcodes: &[Vec<u8>], tab: &[u16], depth: usize) {
    let mut requests = (0..32768).map(|i| i % 256).collect::<Vec<_>>();
    let mut rs = 987324981u64;
    for i in (1..requests.len()).rev() {
        let j = rng(&mut rs) as usize % (i + 1);
        requests.swap(i, j);
    }
    let requests = requests.as_slice();
    let width = 4;
    let mut columns = vec![[0u8; 256]; 128];
    for t in 0..128 {
        for r in 0..256 {
            columns[t][r] = (barcodes[r][t / 2] - b'0') ^ (t as u8 & 1);
        }
    }
    let mut initial = [0u64; 8];
    for g in 0..8 {
        for b in 0..8 {
            initial[g] |= ((w[g * 8 + b] * 2 + f[g * 8 + b] as usize) as u64) << (7 * b);
        }
    }
    let values = evaluate_keys(&initial, &columns, requests, tab);
    let mut cache = initial
        .iter()
        .copied()
        .zip(values)
        .collect::<std::collections::HashMap<u64, u32>>();
    let start = initial.iter().map(|k| cache[k]).sum::<u32>();
    let mut best = (start, initial);
    let mut beam = vec![best];
    let mut seen = std::collections::HashSet::new();
    seen.insert(initial);
    for _ in 0..depth {
        let parents = beam;
        let mut children = Vec::new();
        let mut missing = Vec::new();
        for &(cost, p) in &parents {
            for a in 0..64 {
                let ga = a / 8;
                let ia = a % 8;
                for b in a..64 {
                    let gb = b / 8;
                    let ib = b % 8;
                    let mut child = p;
                    if a == b {
                        child[ga] ^= 1u64 << (7 * ia);
                    } else {
                        let v = ((p[ga] >> (7 * ia)) ^ (p[gb] >> (7 * ib))) & 127;
                        child[ga] ^= v << (7 * ia);
                        child[gb] ^= v << (7 * ib);
                    }
                    if !seen.insert(child) {
                        continue;
                    }
                    let unchanged = cost - cache[&p[ga]] - if ga != gb { cache[&p[gb]] } else { 0 };
                    for g in [ga, gb] {
                        if let std::collections::hash_map::Entry::Vacant(e) = cache.entry(child[g])
                        {
                            e.insert(u32::MAX);
                            missing.push(child[g]);
                        }
                    }
                    children.push((unchanged, child, ga, gb));
                }
            }
        }
        for (k, v) in missing
            .iter()
            .copied()
            .zip(evaluate_keys(&missing, &columns, requests, tab))
        {
            cache.insert(k, v);
        }
        let mut next = children
            .into_iter()
            .map(|(v, p, a, b)| (v + cache[&p[a]] + if a != b { cache[&p[b]] } else { 0 }, p))
            .collect::<Vec<_>>();
        for &x in &next {
            if x.0 < best.0 {
                best = x;
            }
        }
        next.sort_unstable();
        next.truncate(width);
        beam = next;
    }
    for g in 0..8 {
        for b in 0..8 {
            let t = ((best.1[g] >> (7 * b)) & 127) as usize;
            w[g * 8 + b] = t / 2;
            f[g * 8 + b] = (t & 1) as u8;
        }
    }
}

struct Policy {
    transitions: Vec<u8>,
    permutations: Vec<[u8; M]>,
    states: HashMap<[u8; M], usize>,
    scores: Vec<u16>,
}
fn policy() -> &'static Policy {
    static POLICY: OnceLock<Policy> = OnceLock::new();
    POLICY.get_or_init(|| {
        let (transitions, permutations) = decode();
        let scores = transitions
            .as_chunks::<ENTRY>()
            .0
            .iter()
            .map(|e| u16::from_le_bytes([e[0], e[1]]) | ((e[2] as u16) << 12))
            .collect();
        let states = permutations
            .iter()
            .copied()
            .enumerate()
            .map(|(i, p)| (p, i))
            .collect();
        Policy {
            transitions,
            permutations,
            states,
            scores,
        }
    })
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Design {
    pub windows: [u8; N],
    pub flips: [u8; N],
}
impl Design {
    pub fn new(input: &Input, iterations: usize, beam_depth: usize) -> Self {
        let barcodes = input
            .A
            .iter()
            .map(|s| s.as_bytes().to_vec())
            .collect::<Vec<_>>();
        Self::optimize(&barcodes, iterations, beam_depth)
    }
    fn optimize(barcodes: &[Vec<u8>], iterations: usize, beam_depth: usize) -> Self {
        let mut rngstate = 734298136u64;
        let mut requests = Vec::with_capacity(4096);
        for i in 0..256 {
            for _ in 0..32 {
                requests.push(i);
            }
        }
        for i in (1..requests.len()).rev() {
            let j = (rng(&mut rngstate) as usize) % (i + 1);
            requests.swap(i, j);
        }
        let mut windows = (0..N).collect::<Vec<_>>();
        let mut flips = vec![0u8; N];
        let mut scores = (0..GROUPS)
            .map(|g| score(g, &windows, &flips, barcodes, &requests, &policy().scores))
            .collect::<Vec<_>>();
        let mut best = scores.iter().sum::<f64>();
        let (mut bestw, mut bestf) = (windows.clone(), flips.clone());
        for it in 0..iterations {
            let a = (rng(&mut rngstate) as usize) % 64;
            let b = (rng(&mut rngstate) as usize) % 64;
            let flip = rng(&mut rngstate).is_multiple_of(8);
            if flip {
                flips[a] ^= 1;
            } else {
                windows.swap(a, b);
                flips.swap(a, b);
            }
            let ga = a / B;
            let gb = if flip { ga } else { b / B };
            let (sa, sb) = if ga == gb {
                (
                    score(ga, &windows, &flips, barcodes, &requests, &policy().scores),
                    0.,
                )
            } else {
                score_pair(
                    ga,
                    gb,
                    &windows,
                    &flips,
                    barcodes,
                    &requests,
                    &policy().scores,
                )
            };
            let old = scores[ga] + if ga == gb { 0. } else { scores[gb] };
            let d = sa + sb - old;
            let temp = 0.01 * (1. - it as f64 / iterations as f64) + 0.0001;
            let u = ((rng(&mut rngstate) % 1_000_000 + 1) as f64) / 1_000_001.;
            if d <= 0. || u < (-d / temp).exp() {
                scores[ga] = sa;
                if ga != gb {
                    scores[gb] = sb;
                }
                let total = scores.iter().sum::<f64>();
                if total < best {
                    best = total;
                    bestw.clone_from(&windows);
                    bestf.clone_from(&flips);
                }
            } else if flip {
                flips[a] ^= 1;
            } else {
                windows.swap(a, b);
                flips.swap(a, b);
            }
        }
        windows = bestw;
        flips = bestf;
        global_beam(
            &mut windows,
            &mut flips,
            barcodes,
            &policy().scores,
            beam_depth,
        );

        Self {
            windows: windows
                .into_iter()
                .map(|w| w as u8)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap(),
            flips: flips.try_into().unwrap(),
        }
    }
    pub fn label(&self, target: u64, group: usize) -> u8 {
        let mut result = 0;
        for bit in 0..B {
            let i = group * B + bit;
            result |= ((((target >> self.windows[i]) & 1) as u8) ^ self.flips[i]) << bit;
        }
        result
    }
    pub fn plates(&self) -> Vec<Plate> {
        (0..K)
            .map(|sheet| {
                let mut p = Plate {
                    opaque: 0,
                    black: 0,
                };
                if sheet < GROUPS * M {
                    let g = sheet / M;
                    let row = sheet % M;
                    for bit in 0..B {
                        if bit <= row {
                            let i = g * B + bit;
                            let color = u8::from(bit < row) ^ self.flips[i];
                            p.opaque |= 1 << self.windows[i];
                            p.black |= (color as u64) << self.windows[i];
                        }
                    }
                }
                p
            })
            .collect()
    }
}
pub fn paper_text(p: &Plate) -> String {
    (0..N)
        .map(|j| match (p.opaque >> j & 1, p.black >> j & 1) {
            (0, _) => '.',
            (_, 0) => '0',
            _ => '1',
        })
        .collect()
}
/// Table policy, reconstructed into visible-paper moves in official coordinates.
pub fn plan(design: &Design, order: &[usize], target: u64) -> Vec<(usize, usize)> {
    let policy = policy();
    let mut order = order.to_vec();
    let mut ops = Vec::new();
    for g in 0..GROUPS {
        let p: [u8; M] = order
            .iter()
            .copied()
            .filter(|&k| k < GROUPS * M && k / M == g)
            .map(|k| (k % M) as u8)
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let state = policy.states[&p];
        let off = (state * NT + design.label(target, g) as usize) * ENTRY;
        let entry = &policy.transitions[off..off + ENTRY];
        let next = u16::from_le_bytes([entry[0], entry[1]]) as usize;
        let mask = u16::from_le_bytes([entry[3], entry[4]]);
        let mut acts = Vec::new();
        assert!(reconstruct(p, &policy.permutations[next], mask, &mut acts));
        assert_eq!(acts.len(), entry[2] as usize);
        for a in acts {
            let sheet = g * M + (a / M as u8) as usize;
            let depth = (a % M as u8) as usize;
            let from = order.iter().position(|&k| k == sheet).unwrap();
            order.remove(from);
            let mut ranks = order
                .iter()
                .enumerate()
                .filter(|&(_, &k)| k < GROUPS * M && k / M == g)
                .map(|(i, _)| i);
            let dest = if depth == M - 1 {
                ranks.next_back().unwrap() + 1
            } else {
                ranks.nth(depth).unwrap()
            };
            order.insert(dest, sheet);
            ops.push((sheet, dest));
        }
    }
    ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressed_policy_transitions_display_every_requested_target() {
        let p = policy();
        assert_eq!(p.permutations.len(), 2860);
        let displays: Vec<u8> = p
            .permutations
            .iter()
            .map(|order| {
                let mut sorted = *order;
                sorted.sort_unstable();
                assert_eq!(sorted, std::array::from_fn(|k| k as u8));
                (0..B).fold(0, |display, bit| {
                    let owner = *order.iter().find(|&&k| k as usize >= bit).unwrap();
                    display | (u8::from(owner as usize > bit) << bit)
                })
            })
            .collect();
        assert_eq!(p.states.len(), p.permutations.len());
        for (i, e) in p.transitions.as_chunks::<ENTRY>().0.iter().enumerate() {
            let next = u16::from_le_bytes([e[0], e[1]]) as usize;
            let mask = u16::from_le_bytes([e[3], e[4]]);
            assert_eq!(displays[next], (i % NT) as u8);
            assert!(e[2] <= 8 && mask < (1 << M));
        }
    }
}
