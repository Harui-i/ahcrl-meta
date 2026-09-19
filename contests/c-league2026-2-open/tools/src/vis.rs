use super::*;
use svg::node::element::{
    Circle, Definitions, Group, LinearGradient, Path, Rectangle, Stop, Style, Text, Title,
};

#[derive(Clone, Debug)]
pub struct VisOption {
    pub t: usize,
}

impl Default for VisOption {
    fn default() -> Self {
        Self { t: usize::MAX }
    }
}

impl VisOption {
    pub fn set_bool(&mut self, name: &str, _value: bool) -> Result<(), String> {
        Err(format!("Unknown visualizer option: {}", name))
    }
    pub fn set_i32(&mut self, name: &str, _value: i32) -> Result<(), String> {
        Err(format!("Unknown visualizer option: {}", name))
    }
    pub fn set_string(&mut self, name: &str, _value: &str) -> Result<(), String> {
        Err(format!("Unknown visualizer option: {}", name))
    }
}

pub struct VisData {
    output: Output,
    evaluation: Evaluation,
}

impl VisData {
    pub fn new(input: &Input, output: Output) -> Self {
        let evaluation = evaluate(input, &output);
        Self { output, evaluation }
    }
    pub fn verdict(&self) -> &Result<i64, String> {
        self.evaluation.verdict()
    }
}

pub fn get_max_turn(_input: &Input, data: &VisData, _option: &VisOption) -> usize {
    data.output.operations.len()
}

pub struct Frame {
    pub state: State,
    pub verdict: Result<i64, String>,
    pub last: Option<(Operation, (usize, usize))>,
    pub t: usize,
}

pub fn frame(input: &Input, data: &VisData, t: usize) -> Frame {
    let t = t.min(data.output.operations.len());
    let mut state = State::new(input);
    let mut last = None;
    let mut error = None;
    for (index, &op) in data.output.operations[..t].iter().enumerate() {
        match state.apply(op) {
            Ok(cell) => last = Some((op, cell)),
            Err(e) => {
                error = Some(format!("Operation {}: {}", index, e));
                break;
            }
        }
    }
    let verdict = if t == data.output.operations.len() {
        data.verdict().clone()
    } else if let Some(e) = error {
        Err(e)
    } else {
        Ok(state.score(input))
    };
    Frame {
        state,
        verdict,
        last,
        t,
    }
}

fn group(title: String) -> Group {
    Group::new().add(Title::new(title))
}

fn text_left(x: f64, y: f64, s: String, size: usize) -> Text {
    Text::new(s)
        .set("x", x)
        .set("y", y)
        .set("font-size", size)
        .set("fill", "#172b3a")
        .set("style", "text-anchor:start")
}

fn error_text(x: f64, y: f64, s: String) -> Text {
    text_left(x, y, s, 15)
        .set("fill", "#c53030")
        .set("style", "text-anchor:start;user-select:text;cursor:text")
}

fn info_line(items: &[String]) -> Group {
    let mut g = Group::new().set("style", "user-select:text;cursor:text");
    for (i, s) in items.iter().enumerate() {
        let x = 22.0 + 192.0 * i as f64;
        let accent = ["#64748b", "#0f8b78", "#5b8bb7", "#cf7867"][i];
        g = g.add(
            Rectangle::new()
                .set("x", x)
                .set("y", 23)
                .set("width", 180)
                .set("height", 66)
                .set("rx", 12)
                .set("fill", "#dce5eb"),
        );
        g = g.add(
            Rectangle::new()
                .set("x", x)
                .set("y", 20)
                .set("width", 180)
                .set("height", 66)
                .set("rx", 12)
                .set("fill", "white")
                .set("stroke", "#e0e8ed"),
        );
        g = g.add(
            Rectangle::new()
                .set("x", x + 14.0)
                .set("y", 35)
                .set("width", 3)
                .set("height", 32)
                .set("rx", 1.5)
                .set("fill", accent),
        );
        g = g.add(text_left(x + 28.0, 53.0, s.clone(), 20).set("font-weight", 600));
    }
    g
}

fn piece_gradient(id: &str, light: &str, dark: &str) -> LinearGradient {
    LinearGradient::new()
        .set("id", id)
        .set("x1", "0%")
        .set("y1", "0%")
        .set("x2", "70%")
        .set("y2", "100%")
        .add(Stop::new().set("offset", "0%").set("stop-color", light))
        .add(Stop::new().set("offset", "100%").set("stop-color", dark))
}

fn draw(input: &Input, shown: &Frame) -> String {
    let (empty, extra) = shown.state.penalties(input);
    let mut doc = svg::Document::new()
        .set("id", "vis")
        .set("width", 800)
        .set("height", 900)
        .set("viewBox", (0, 0, 800, 900))
        .set("style", "background-color:#f2f6f8")
        .add(Rectangle::new().set("width", 800).set("height", 900).set("fill", "#f2f6f8"))
        .add(Definitions::new()
            .add(piece_gradient("piece-good", "#51cfad", "#087d69"))
            .add(piece_gradient("piece-extra", "#f7a391", "#c34f46")))
        .add(Style::new(
            "text {text-anchor:middle;dominant-baseline:central;font-family:system-ui,sans-serif;font-variant-numeric:tabular-nums;} .insert-button:hover rect {fill:#d4eee8;stroke:#48ac99;} .insert-button:hover text {fill:#087d69;}",
        ))
        .add(info_line(&[
            format!("t = {}", shown.t),
            match &shown.verdict {
                Ok(s) => format!("score = {}", s),
                Err(_) => "score = 0".to_owned(),
            },
            format!("E = {}", empty),
            format!("B = {}", extra),
        ]));
    if let Err(error) = &shown.verdict {
        doc = doc.add(error_text(22.0, 105.0, error.clone()));
    }
    let cell = 660.0 / input.n as f64;
    let (left, top) = (70.0, 170.0);
    doc = doc.add(
        Rectangle::new()
            .set("x", 58)
            .set("y", 163)
            .set("width", 684)
            .set("height", 684)
            .set("rx", 16)
            .set("fill", "#d3dfe5"),
    );
    doc = doc.add(
        Rectangle::new()
            .set("x", 58)
            .set("y", 158)
            .set("width", 684)
            .set("height", 684)
            .set("rx", 16)
            .set("fill", "#ffffff")
            .set("stroke", "#d4e0e7"),
    );
    doc = doc.add(
        Rectangle::new()
            .set("x", left)
            .set("y", top)
            .set("width", 660)
            .set("height", 660)
            .set("fill", "#dbe6ec"),
    );
    for k in 0..input.n {
        doc = doc.add(
            Text::new(k.to_string())
                .set("x", left + (k as f64 + 0.5) * cell)
                .set("y", top - 18.0)
                .set("font-size", 11),
        );
        doc = doc.add(
            Text::new(k.to_string())
                .set("x", left - 22.0)
                .set("y", top + (k as f64 + 0.5) * cell)
                .set("font-size", 11),
        );
    }
    for i in 0..input.n {
        for j in 0..input.n {
            let target = input.target[i][j];
            let occupied = shown.state.occupied[i][j];
            let x = left + j as f64 * cell;
            let y = top + i as f64 * cell;
            let mut g = group(format!(
                "({}, {})\nTarget: {}\nOccupied: {}",
                i, j, target, occupied
            ));
            g = g.add(
                Rectangle::new()
                    .set("x", x + 0.45)
                    .set("y", y + 0.45)
                    .set("width", cell - 0.9)
                    .set("height", cell - 0.9)
                    .set("rx", 1.8)
                    .set("fill", if target { "#cee3f1" } else { "#f9fbfc" })
                    .set("stroke", "none"),
            );
            if occupied {
                g = g.add(
                    Circle::new()
                        .set("cx", x + cell / 2.0)
                        .set("cy", y + cell / 2.0 + 1.3)
                        .set("r", cell * 0.35)
                        .set("fill", "#40586b")
                        .set("opacity", 0.2),
                );
                g = g.add(
                    Circle::new()
                        .set("cx", x + cell / 2.0)
                        .set("cy", y + cell / 2.0)
                        .set("r", cell * 0.34)
                        .set("stroke", if target { "#087d69" } else { "#bf584e" })
                        .set("stroke-width", 0.7)
                        .set(
                            "fill",
                            if target {
                                "url(#piece-good)"
                            } else {
                                "url(#piece-extra)"
                            },
                        ),
                );
            }
            doc = doc.add(g);
        }
    }
    for d in 0..4 {
        for k in 0..input.n {
            let (x, y, w, h, symbol) = match d {
                0 => (17.0, top + k as f64 * cell + 1.0, 24.0, cell - 2.0, "›"),
                1 => (753.0, top + k as f64 * cell + 1.0, 24.0, cell - 2.0, "‹"),
                2 => (left + k as f64 * cell + 1.0, 122.0, cell - 2.0, 22.0, "⌄"),
                _ => (left + k as f64 * cell + 1.0, 853.0, cell - 2.0, 22.0, "⌃"),
            };
            doc = doc.add(
                group(format!("Insert: {} {}", d, k))
                    .set("class", "insert-button")
                    .set("data-direction", d)
                    .set("data-index", k)
                    .set("style", "cursor:pointer")
                    .add(
                        Rectangle::new()
                            .set("x", x)
                            .set("y", y)
                            .set("width", w)
                            .set("height", h)
                            .set("rx", 5)
                            .set("fill", "#ffffff")
                            .set("stroke", "#d3dfe5"),
                    )
                    .add(
                        Text::new(symbol)
                            .set("x", x + w / 2.0)
                            .set("y", y + h / 2.0)
                            .set("font-size", 16)
                            .set("fill", "#526575")
                            .set("pointer-events", "none"),
                    ),
            );
        }
    }
    if let Some((op, (i, j))) = shown.last {
        let x = left + (j as f64 + 0.5) * cell;
        let y = top + (i as f64 + 0.5) * cell;
        let (sx, sy, dx, dy) = match op.d {
            0 => (left - 10.0, y, 1.0, 0.0),
            1 => (left + 670.0, y, -1.0, 0.0),
            2 => (x, top - 10.0, 0.0, 1.0),
            _ => (x, top + 670.0, 0.0, -1.0),
        };
        let path = format!(
            "M{} {}L{} {}M{} {}L{} {}L{} {}",
            sx,
            sy,
            x,
            y,
            x - dx * 7.0 + dy * 4.0,
            y - dy * 7.0 - dx * 4.0,
            x,
            y,
            x - dx * 7.0 - dy * 4.0,
            y - dy * 7.0 + dx * 4.0
        );
        doc = doc.add(
            Group::new()
                .set("pointer-events", "none")
                .add(
                    Path::new()
                        .set("d", path)
                        .set("fill", "none")
                        .set("stroke", "#7c3aed")
                        .set("stroke-width", 2)
                        .set("stroke-linecap", "round")
                        .set("opacity", 0.7),
                )
                .add(
                    Circle::new()
                        .set("cx", x)
                        .set("cy", y)
                        .set("r", cell * 0.43)
                        .set("fill", "none")
                        .set("stroke", "#7c3aed")
                        .set("stroke-width", 2),
                ),
        );
    }
    doc.to_string()
}

pub struct VisResult {
    pub svg: String,
}

pub fn vis(input: &Input, data: &VisData, option: &VisOption) -> VisResult {
    VisResult {
        svg: draw(input, &frame(input, data, option.t)),
    }
}

pub fn draw_parse_error(input: &Input, error: &str, _option: &VisOption) -> String {
    draw(
        input,
        &Frame {
            state: State::new(input),
            verdict: Err(error.to_owned()),
            last: None,
            t: 0,
        },
    )
}
