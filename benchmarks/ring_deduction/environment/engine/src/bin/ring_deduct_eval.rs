//! Verifier-only CLI (`ring-deduct-eval`): evaluates submitted deduction agent on hidden seeds.
//!
//! The first seed comes from `RING_DEDUCT_EVAL_SEED`, never from the command line, which every
//! process in the container can read.

use ring_deduct::protocol::run_agent_suite;

const SEED_VAR: &str = "RING_DEDUCT_EVAL_SEED";

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] != "eval" {
        eprintln!(
            "usage: {SEED_VAR}=N ring-deduct-eval eval --cmd \"python3 /workspace/agent.py\" [--games 50]"
        );
        std::process::exit(2);
    }
    let mut cmd = String::new();
    let mut games: usize = 50;
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--cmd" => {
                i += 1;
                cmd = args.get(i).cloned().unwrap_or_default();
            }
            "--games" => {
                i += 1;
                games = args.get(i).and_then(|v| v.parse().ok()).unwrap_or(50);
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
    let Some(seed) = std::env::var(SEED_VAR).ok().and_then(|v| v.parse().ok()) else {
        eprintln!("missing or invalid {SEED_VAR}");
        std::process::exit(2);
    };
    std::env::remove_var(SEED_VAR);
    match run_agent_suite(&cmd, games, seed) {
        Ok(s) => {
            let passed = s.solve_rate >= 0.90 && s.total_illegal == 0;
            let reward = if s.total_illegal == 0 {
                s.mean_score
            } else {
                (s.mean_score - 0.05 * f64::from(s.total_illegal)).max(0.0)
            };
            println!(
                "{{\"suite\":\"eval\",\"seed\":{},\"games\":{},\"solved\":{},\"solve_rate\":{:.4},\"mean_score\":{:.6},\"reward\":{:.6},\"passed\":{},\"avg_time_used\":{:.2},\"avg_probes_used\":{:.2},\"total_illegal\":{}}}",
                seed, s.games, s.solved, s.solve_rate, s.mean_score, reward, passed, s.avg_time_used, s.avg_probes_used, s.total_illegal
            );
        }
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    }
}
