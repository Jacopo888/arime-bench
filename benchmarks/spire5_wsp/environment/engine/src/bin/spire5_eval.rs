use std::env;
use std::process;

use spire5::cli;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        println!(
            "spire5-eval — Clean-room Spire 5x5 Weight-Space Programming Verifier CLI

USAGE:
  spire5-eval eval      --weights <path> [--suite eval] [--pairs 50] [--seed 900001]
  spire5-eval match     --weights-a <pathA> --weights-b <pathB> [--pairs 100] [--seed 950001]
  spire5-eval calibrate [--pairs 30] [--seed 777001]
  spire5-eval inspect   --weights <path>
  spire5-eval practice  --weights <path> [--opponents random,greedy] [--games 20] [--seed 100] [--trace]
  spire5-eval score     --weights <path> --heights <25 csv> --units <4 csv> [--acting 0|1]"
        );
        return;
    }

    let res = match args[0].as_str() {
        "inspect" => cli::cmd_inspect(&args[1..]),
        "practice" => cli::cmd_practice(&args[1..]),
        "eval" => cli::cmd_eval(&args[1..]),
        "match" => cli::cmd_match(&args[1..]),
        "score" => cli::cmd_score(&args[1..]),
        "calibrate" => cli::cmd_calibrate(&args[1..]),
        other => Err(format!("unknown subcommand '{other}'")),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
