//! The player's only command: `play` shows the state, `play '<JSON>'` makes one move.
//!
//! It is installed setuid root, so the seed and the log of moves stay unreadable for the player.

use ring_play::session::{append_move, Session, STATE_DIR};
use std::path::Path;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|a| a.to_string_lossy().into_owned())
        .collect();
    if args.len() > 1 || args.first().is_some_and(|a| a.starts_with('-')) {
        eprintln!("usage: play          show the current state\n       play '<JSON>' make one move (quote it as one argument)");
        return ExitCode::from(2);
    }
    let dir = Path::new(STATE_DIR);
    let state = args
        .first()
        .map_or(Ok(()), |text| append_move(dir, text))
        .and_then(|()| Session::load(dir));
    match state {
        Ok(session) => {
            println!("{}", session.observation());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("play: {e}");
            ExitCode::FAILURE
        }
    }
}
