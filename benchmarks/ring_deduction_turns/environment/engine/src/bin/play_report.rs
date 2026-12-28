//! Verifier-only: scores the finished session. Only root can read or run it.

use ring_play::session::{Session, STATE_DIR};
use std::path::Path;

fn main() -> std::io::Result<()> {
    println!("{}", Session::load(Path::new(STATE_DIR))?.report());
    Ok(())
}
