use std::env;
use std::process;

use spire_team::cli;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "spire-team — Parametric 2v2 Spire CLI (Agent)

USAGE:
  spire-team inspect  --weights <path> [--board-w 7 --win-height 5 --units 2 --terrain ridges]
  spire-team practice --weights-p0 <p0> --weights-p1 <p1> [--opponents random,greedy] [--games 20] [--seed 100] [--trace]
  spire-team match    --a0 <p> --a1 <p> --b0 <p> --b1 <p> [--pairs 50] [--seed 960001]"
        );
        return;
    }
    let res = match args[0].as_str() {
        "inspect" => cli::cmd_inspect(&args[1..]),
        "practice" => cli::cmd_practice(&args[1..]),
        "match" => cli::cmd_match(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'")),
    };
    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
