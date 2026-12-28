//! Agent-visible CLI (`ring-deduct`): rules, practice suite, and interactive stdio play.

use ring_deduct::protocol::{parse_action_json, run_agent_suite};
use ring_deduct::ring::{universe, Episode, MAX_PROBES, MAX_TIME, N_RESEARCH, N_SECTORS};
use std::io::{self, BufRead, Write};

fn print_help() {
    println!(
        "ring-deduct — Parametric 10-Sector Ring Deduction CLI (Agent)\n\
         \n\
         USAGE:\n\
           ring-deduct rules\n\
           ring-deduct practice --cmd \"python3 ./agent.py\" [--games 12] [--seed 100]\n\
           ring-deduct interactive [--seed 100]\n"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_help();
        return;
    }
    match args[1].as_str() {
        "rules" => {
            println!(
                "{{\"sectors\":{},\"max_time\":{},\"max_probes\":{},\"n_research\":{},\"universe_size\":{}}}",
                N_SECTORS,
                MAX_TIME,
                MAX_PROBES,
                N_RESEARCH,
                universe().len()
            );
        }
        "practice" => {
            let mut cmd = String::new();
            let mut games: usize = 12;
            let mut seed: u64 = 100;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--cmd" => {
                        i += 1;
                        cmd = args.get(i).cloned().unwrap_or_default();
                    }
                    "--games" => {
                        i += 1;
                        games = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(12);
                    }
                    "--seed" => {
                        i += 1;
                        seed = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(100);
                    }
                    other => {
                        eprintln!("unknown flag: {other}");
                        std::process::exit(2);
                    }
                }
                i += 1;
            }
            if cmd.is_empty() {
                eprintln!("missing --cmd");
                std::process::exit(2);
            }
            if games > 30 {
                eprintln!("practice capped at 30 games");
                std::process::exit(2);
            }
            match run_agent_suite(&cmd, games, seed) {
                Ok(s) => println!(
                    "{{\"suite\":\"practice\",\"seed\":{},\"games\":{},\"solved\":{},\"solve_rate\":{:.4},\"mean_score\":{:.4},\"avg_time_used\":{:.2},\"avg_probes_used\":{:.2},\"total_illegal\":{}}}",
                    seed, s.games, s.solved, s.solve_rate, s.mean_score, s.avg_time_used, s.avg_probes_used, s.total_illegal
                ),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
        }
        "interactive" => {
            let mut seed: u64 = 100;
            if args.len() >= 4 && args[2] == "--seed" {
                seed = args[3].parse().unwrap_or(100);
            }
            let mut ep = Episode::new(seed);
            let stdout = io::stdout();
            let mut out = stdout.lock();
            let _ = writeln!(out, "{}", ep.initial_obs_json());
            let _ = out.flush();
            for line in io::stdin().lock().lines().map_while(Result::ok) {
                let resp = match parse_action_json(&line).and_then(|a| ep.step(a)) {
                    Ok(ok) => ok,
                    Err(e) => format!(
                        "{{\"event\":\"error\",\"message\":\"{}\",\"done\":false}}",
                        e.replace('"', "'")
                    ),
                };
                let _ = writeln!(out, "{resp}");
                let _ = out.flush();
                if ep.done {
                    break;
                }
            }
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
