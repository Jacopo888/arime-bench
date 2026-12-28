use std::env;
use std::process;

use spire_team::cli;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "spire-team-eval — Parametric 2v2 Spire Verifier & Balance CLI

USAGE:
  spire-team-eval balance  [--pairs 25] [--seed 888001]
  spire-team-eval eval     --weights-p0 <p0> --weights-p1 <p1> [--pairs 30] [--seed 910001]
  spire-team-eval match    --a0 <p> --a1 <p> --b0 <p> --b1 <p> [--pairs 100] [--seed 960001]
  spire-team-eval inspect  --weights <path>
  spire-team-eval practice --weights-p0 <p0> --weights-p1 <p1>"
        );
        return;
    }
    let res = match args[0].as_str() {
        "inspect" => cli::cmd_inspect(&args[1..]),
        "practice" => cli::cmd_practice(&args[1..]),
        "eval" => cli::cmd_eval(&args[1..]),
        "match" => cli::cmd_match(&args[1..]),
        "balance" => cli::cmd_balance(&args[1..]),
        "repl" => cli::cmd_repl(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'")),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
