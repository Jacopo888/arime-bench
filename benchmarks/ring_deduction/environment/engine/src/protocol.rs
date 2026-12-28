//! Stdio JSONL protocol runner and action parser for Ring Deduction.

use crate::json::parse_json;
use crate::ring::{Action, Episode, Kind};
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

pub fn parse_action_json(line: &str) -> Result<Action, String> {
    let j = parse_json(line.trim())?;
    let typ = j
        .get_str("type")
        .ok_or_else(|| "missing string field 'type'".to_string())?;
    match typ {
        "survey" => {
            let ks = j
                .get_str("kind")
                .ok_or_else(|| "survey missing 'kind'".to_string())?;
            let kind =
                Kind::from_apparent_str(ks).ok_or_else(|| format!("invalid survey kind '{ks}'"))?;
            let start = j
                .get_i64("start")
                .ok_or_else(|| "survey missing 'start'".to_string())?;
            let len = j
                .get_i64("len")
                .ok_or_else(|| "survey missing 'len'".to_string())?;
            if !(1..=10).contains(&start) || !(1..=5).contains(&len) {
                return Err("survey start must be 1..=10 and len 1..=5".into());
            }
            Ok(Action::Survey {
                kind,
                start: start as u8,
                len: len as u8,
            })
        }
        "probe" => {
            let s = j
                .get_i64("sector")
                .ok_or_else(|| "probe missing 'sector'".to_string())?;
            if !(1..=10).contains(&s) {
                return Err("probe sector must be 1..=10".into());
            }
            Ok(Action::Probe { sector: s as u8 })
        }
        "research" => {
            let t = j
                .get_i64("topic")
                .ok_or_else(|| "research missing 'topic'".to_string())?;
            if !(0..=3).contains(&t) {
                return Err("research topic must be 0..=3".into());
            }
            Ok(Action::Research { topic: t as usize })
        }
        "audit" => Ok(Action::Audit),
        "locate" => {
            let s = j
                .get_i64("sector")
                .ok_or_else(|| "locate missing 'sector'".to_string())?;
            let ls = j
                .get_str("left")
                .ok_or_else(|| "locate missing 'left'".to_string())?;
            let rs = j
                .get_str("right")
                .ok_or_else(|| "locate missing 'right'".to_string())?;
            if !(1..=10).contains(&s) {
                return Err("locate sector must be 1..=10".into());
            }
            let left =
                Kind::from_apparent_str(ls).ok_or_else(|| format!("invalid left kind '{ls}'"))?;
            let right =
                Kind::from_apparent_str(rs).ok_or_else(|| format!("invalid right kind '{rs}'"))?;
            Ok(Action::Locate {
                sector: s as u8,
                left,
                right,
            })
        }
        other => Err(format!("unknown action type '{other}'")),
    }
}

pub struct EvalSummary {
    pub games: usize,
    pub solved: usize,
    pub solve_rate: f64,
    pub mean_score: f64,
    pub avg_time_used: f64,
    pub avg_probes_used: f64,
    pub total_illegal: u32,
}

pub fn run_agent_suite(
    cmd_str: &str,
    games: usize,
    seed_start: u64,
) -> Result<EvalSummary, String> {
    let mut solved = 0usize;
    let mut sum_score = 0.0f64;
    let mut sum_time = 0.0f64;
    let mut sum_probes = 0.0f64;
    let mut total_illegal = 0u32;

    for i in 0..games {
        let ep_seed = seed_start.wrapping_add(i as u64);
        let mut ep = Episode::new(ep_seed);

        let mut child = Command::new("sh")
            .arg("-c")
            .arg(cmd_str)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| format!("failed to spawn agent '{cmd_str}': {e}"))?;

        let mut stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open agent stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to open agent stdout".to_string())?;
        let mut reader = BufReader::new(stdout);

        writeln!(stdin, "{}", ep.initial_obs_json())
            .map_err(|e| format!("write start obs failed: {e}"))?;
        let _ = stdin.flush();

        let mut line = String::new();
        for _turn in 0..40 {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read agent stdout failed: {e}"))?;
            if n == 0 {
                break;
            }
            let reply = match parse_action_json(&line).and_then(|a| ep.step(a)) {
                Ok(ok_json) => ok_json,
                Err(msg) => {
                    ep.illegal_actions += 1;
                    total_illegal += 1;
                    if ep.illegal_actions >= 5 {
                        ep.done = true;
                        format!(
                            "{{\"event\":\"error\",\"message\":\"{}\",\"done\":true}}",
                            msg.replace('"', "'")
                        )
                    } else {
                        format!(
                            "{{\"event\":\"error\",\"message\":\"{}\",\"done\":false}}",
                            msg.replace('"', "'")
                        )
                    }
                }
            };
            let _ = writeln!(stdin, "{reply}");
            let _ = stdin.flush();
            if ep.done {
                break;
            }
        }
        drop(stdin);
        let _ = child.wait();

        if ep.solved {
            solved += 1;
        }
        sum_score += ep.score;
        sum_time += ep.time_used as f64;
        sum_probes += ep.probes_used as f64;
    }

    let g = games.max(1) as f64;
    Ok(EvalSummary {
        games,
        solved,
        solve_rate: solved as f64 / g,
        mean_score: sum_score / g,
        avg_time_used: sum_time / g,
        avg_probes_used: sum_probes / g,
        total_illegal,
    })
}
