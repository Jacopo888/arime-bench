//! The puzzles in play order, rebuilt from the log of every move sent so far.
//!
//! What a player sees depends only on the complete lines of the log, which never change once written.
//! Parallel or interrupted calls therefore cannot buy information that the log does not charge for.

use crate::json::parse_json;
use crate::protocol::{action_json, parse_action_json};
use crate::ring::{Episode, MAX_PROBES, MAX_TIME};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

pub const STATE_DIR: &str = "/var/lib/play";
pub const PUZZLES: u64 = 10;
/// Tries for one move, the first included. After that the puzzle is lost.
pub const MAX_ATTEMPTS: u32 = 2;
const MAX_MOVE_CHARS: usize = 1000;

pub struct Outcome {
    pub solved: bool,
    pub score: f64,
    pub time_used: u32,
    pub probes_used: u8,
    pub forfeited: bool,
}

pub struct Session {
    seed: u64,
    episode: Episode,
    history: Vec<String>,
    attempts: u32,
    rejected: Option<String>,
    illegal: u32,
    outcomes: Vec<Outcome>,
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' | '\\' => out.extend(['\\', c]),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Adds one move to the log, always as a single line.
pub fn append_move(dir: &Path, text: &str) -> io::Result<()> {
    let line: String = text
        .chars()
        .take(MAX_MOVE_CHARS)
        .map(|c| if c.is_control() { ' ' } else { c })
        .chain(['\n'])
        .collect();
    OpenOptions::new()
        .append(true)
        .open(dir.join("moves.log"))?
        .write_all(line.as_bytes())
}

impl Session {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            episode: Episode::new(seed),
            history: Vec::new(),
            attempts: 0,
            rejected: None,
            illegal: 0,
            outcomes: Vec::new(),
        }
    }

    pub fn load(dir: &Path) -> io::Result<Self> {
        let seed = fs::read_to_string(dir.join("seed"))?
            .trim()
            .parse()
            .map_err(io::Error::other)?;
        let log = String::from_utf8_lossy(&fs::read(dir.join("moves.log"))?).into_owned();
        let mut session = Self::new(seed);
        for line in log.split_inclusive('\n').filter(|l| l.ends_with('\n')) {
            session.play(line.trim_end_matches('\n'));
        }
        Ok(session)
    }

    pub fn done(&self) -> bool {
        self.outcomes.len() as u64 == PUZZLES
    }

    pub fn play(&mut self, text: &str) {
        if self.done() {
            return;
        }
        let played = parse_action_json(text).and_then(|action| {
            let sent = action_json(&action);
            Ok((sent, self.episode.step(action)?))
        });
        match played {
            Ok((sent, result)) => {
                self.attempts = 0;
                self.rejected = None;
                self.history
                    .push(format!("{{\"move\":{sent},\"result\":{result}}}"));
            }
            Err(_) => {
                self.attempts += 1;
                self.illegal += 1;
                let error = match parse_json(text.trim()) {
                    Ok(_) => "this is not a legal move",
                    Err(_) => "this could not be read as one JSON object",
                };
                self.rejected = Some(format!(
                    "{{\"move\":{},\"error\":\"{error}\"}}",
                    quote(text)
                ));
            }
        }
        let forfeited = self.attempts == MAX_ATTEMPTS;
        if self.episode.done || forfeited {
            self.outcomes.push(Outcome {
                solved: self.episode.solved,
                score: self.episode.score,
                time_used: self.episode.time_used,
                probes_used: self.episode.probes_used,
                forfeited,
            });
            self.episode = Episode::new(self.seed.wrapping_add(self.outcomes.len() as u64));
            self.history.clear();
            self.attempts = 0;
            self.rejected = None;
        }
    }

    /// Everything the player may know, so that no memory of earlier turns is needed.
    pub fn observation(&self) -> String {
        let mut out = format!("{{\"done\":{}", self.done());
        if let Some(last) = self.outcomes.last() {
            out += &format!(
                ",\"previous_puzzle\":{{\"puzzle\":{},\"solved\":{},\"score\":{:.3},\"forfeited\":{}}}",
                self.outcomes.len(),
                last.solved,
                last.score,
                last.forfeited
            );
        }
        if !self.done() {
            let exclusions: Vec<String> = self
                .episode
                .puzzle
                .starting_exclusions
                .iter()
                .map(|(s, k)| format!("{{\"sector\":{s},\"not_kind\":\"{}\"}}", k.as_str()))
                .collect();
            out += &format!(
                ",\"puzzle\":{},\"puzzles\":{PUZZLES},\"time_used\":{},\"max_time\":{MAX_TIME},\"probes_used\":{},\"max_probes\":{MAX_PROBES},\"starting_exclusions\":[{}],\"history\":[{}],\"attempts_left\":{}",
                self.outcomes.len() + 1,
                self.episode.time_used,
                self.episode.probes_used,
                exclusions.join(","),
                self.history.join(","),
                MAX_ATTEMPTS - self.attempts
            );
            if let Some(rejected) = &self.rejected {
                out += &format!(",\"rejected\":{rejected}");
            }
        }
        out + "}"
    }

    /// For the verifier only: scores and answers. Unfinished puzzles count as zero.
    pub fn report(&self) -> String {
        let finished = self.outcomes.len();
        let solved = self.outcomes.iter().filter(|o| o.solved).count();
        let solve_rate = solved as f64 / PUZZLES as f64;
        // An empty floating-point `sum` is -0.0, hence the folds from zero.
        let total =
            |f: &dyn Fn(&Outcome) -> f64| self.outcomes.iter().map(f).fold(0.0, |a, b| a + b);
        let reward = total(&|o| o.score) / PUZZLES as f64;
        let mean = |f: fn(&Outcome) -> u32| total(&|o| f64::from(f(o))) / finished.max(1) as f64;
        let puzzles: Vec<String> = (0..PUZZLES)
            .map(|i| {
                let (s, l, r) = Episode::new(self.seed.wrapping_add(i))
                    .puzzle
                    .board
                    .phantom_solution();
                let played = self.outcomes.get(i as usize).map_or(String::new(), |o| {
                    format!(
                        ",\"solved\":{},\"score\":{:.6},\"time_used\":{},\"probes_used\":{},\"forfeited\":{}",
                        o.solved, o.score, o.time_used, o.probes_used, o.forfeited
                    )
                });
                format!(
                    "{{\"puzzle\":{},\"answer\":{{\"type\":\"locate\",\"sector\":{s},\"left\":\"{}\",\"right\":\"{}\"}}{played}}}",
                    i + 1,
                    l.as_str(),
                    r.as_str()
                )
            })
            .collect();
        format!(
            "{{\"reward\":{reward:.6},\"passed\":{},\"puzzles\":{PUZZLES},\"finished\":{finished},\"solve_rate\":{solve_rate:.4},\"avg_time_used\":{:.2},\"avg_probes_used\":{:.2},\"total_illegal\":{},\"forfeited\":{},\"details\":[{}]}}",
            solve_rate >= 0.90,
            mean(|o| o.time_used),
            mean(|o| u32::from(o.probes_used)),
            self.illegal,
            self.outcomes.iter().filter(|o| o.forfeited).count(),
            puzzles.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AUDIT: &str = "{\"type\":\"audit\"}";

    fn answer(seed: u64) -> String {
        let (sector, left, right) = Episode::new(seed).puzzle.board.phantom_solution();
        action_json(&crate::ring::Action::Locate {
            sector,
            left,
            right,
        })
    }

    fn state_dir(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("ring_play_{name}_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("seed"), "77\n").unwrap();
        fs::write(dir.join("moves.log"), "").unwrap();
        dir
    }

    #[test]
    fn right_answers_score_one_and_unfinished_puzzles_zero() {
        let mut s = Session::new(77);
        for i in 0..PUZZLES - 1 {
            s.play(&answer(77 + i));
        }
        assert!(!s.done() && s.report().contains("\"reward\":0.900000"));
        assert!(Session::new(77)
            .report()
            .starts_with("{\"reward\":0.000000,"));
        s.play(&answer(77 + PUZZLES - 1));
        assert!(s.done() && s.report().contains("\"reward\":1.000000,\"passed\":true"));
        assert!(s.observation().starts_with("{\"done\":true"));
    }

    #[test]
    fn a_rejected_move_gets_one_more_try_and_costs_no_time() {
        let mut s = Session::new(77);
        s.play(AUDIT);
        s.play(AUDIT);
        assert!(s.observation().contains(
            "\"attempts_left\":1,\"rejected\":{\"move\":\"{\\\"type\\\":\\\"audit\\\"}\""
        ));
        assert!(s.observation().contains("\"time_used\":2"));
        s.play("{\"type\":\"research\",\"topic\":0}");
        assert!(s.observation().contains("\"attempts_left\":2"));
        s.play("no move");
        assert!(s
            .observation()
            .contains("could not be read as one JSON object"));
        s.play("{\"type\":\"probe\",\"sector\":11}");
        assert!(s.outcomes[0].forfeited && s.outcomes[0].score == 0.0);
        assert!(s.observation().contains("\"puzzle\":2,"));
    }

    #[test]
    fn the_log_alone_rebuilds_the_session() {
        let dir = state_dir("replay");
        let mut direct = Session::new(77);
        for text in [AUDIT, "{\n \"type\": \"probe\",\n \"sector\": 3\n}", "x"] {
            append_move(&dir, text).unwrap();
            direct.play(text);
        }
        assert_eq!(
            Session::load(&dir).unwrap().observation(),
            direct.observation()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn a_line_cut_short_is_never_shown_as_played() {
        let dir = state_dir("cut");
        fs::write(dir.join("moves.log"), "{\"type\":\"probe\",\"sector\":3}").unwrap();
        let before = Session::load(&dir).unwrap().observation();
        assert_eq!(before, Session::new(77).observation());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn damaged_moves_are_rejected_and_never_break_the_game() {
        let mut rng = crate::rng::Rng64::new(5);
        let alphabet: Vec<char> = "{}[]\":,\\-0189eutfnl é\u{1F600}".chars().collect();
        let right = answer(77);
        for _ in 0..20_000 {
            let mut text: Vec<char> = right.chars().collect();
            for _ in 0..=rng.gen_range(3) {
                let at = rng.gen_range(text.len());
                text[at] = alphabet[rng.gen_range(alphabet.len())];
            }
            text.truncate(rng.gen_range(text.len() + 1));
            let text: String = text.into_iter().collect();
            let _ = (parse_action_json(&text), quote(&text));
        }
        for text in [
            "",
            " ",
            "{",
            "\"",
            "\"\\",
            "-",
            "[[[[",
            "{\"type\":",
            "{\"type\":\"\\u12",
        ] {
            Session::new(77).play(text);
        }
    }

    #[test]
    fn observations_never_carry_the_answer_or_the_seed() {
        let mut s = Session::new(987_654_321);
        s.play(AUDIT);
        let seen = s.observation();
        assert!(!seen.contains("987654321") && !seen.contains("answer"));
    }
}
