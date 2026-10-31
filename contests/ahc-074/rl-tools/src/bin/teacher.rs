//! Reactive executable: never reads requests before emitting the fixed design.
use ahc074_rl_tools::{design, teacher, K, N};
use std::io::{self, BufRead, Write};
use tools::Input;

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let name = std::env::args().nth(1).unwrap_or("frequent_four".into());
    if !matches!(name.as_str(), "basic" | "frequent_four") {
        return Err("expected paper design: basic or frequent_four".into());
    }
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let header = lines.next().ok_or("missing header")??;
    let dims: Vec<usize> = header
        .split_whitespace()
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if dims != [N, K, 256, 1024] {
        return Err("unexpected input dimensions".into());
    }
    let mut patterns = Vec::new();
    for _ in 0..dims[2] {
        patterns.push(lines.next().ok_or("missing barcode")??);
    }
    let input = Input {
        N,
        K,
        P: dims[2],
        R: dims[3],
        A: patterns,
        requests: vec![],
    };
    let plates = design(&input, &name);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for p in &plates {
        writeln!(out, "{}", teacher::paper_text(p))?;
    }
    out.flush()?;
    let mut order: Vec<usize> = (0..K).collect();
    for _ in 0..input.R {
        let request: i32 = lines.next().ok_or("missing request")??.trim().parse()?;
        if request == -1 {
            return Ok(());
        }
        let target = tools::mask(
            input.A.get(request as usize).ok_or("invalid request")?,
            b'1',
        );
        let moves = teacher::plan(&plates, &order, target);
        writeln!(out, "{}", moves.len())?;
        for (k, d) in moves {
            let pos = order.iter().position(|&v| v == k).unwrap();
            order.remove(pos);
            order.insert(d, k);
            writeln!(out, "{k} {d}")?;
        }
        out.flush()?;
    }
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
