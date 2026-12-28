use std::time::Instant;

use crate::game::{next_opp_of, team_of, GameState, Move, WinReason, NO_BUILD, NUM_SEATS};
use crate::net::{EvalScratch, ValueNet};
use crate::rng::Rng64;

const WIN_SCORE: i32 = 100_000;
const INF_SCORE: i32 = 1_000_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BotKind {
    Random,
    Greedy,
    Tactical1,
    Tactical2,
}

impl BotKind {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "random" => Ok(Self::Random),
            "greedy" => Ok(Self::Greedy),
            "tactical1" => Ok(Self::Tactical1),
            "tactical2" => Ok(Self::Tactical2),
            _ => Err(format!(
                "unknown opponent '{name}' (valid: random, greedy, tactical1, tactical2)"
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Greedy => "greedy",
            Self::Tactical1 => "tactical1",
            Self::Tactical2 => "tactical2",
        }
    }

    pub fn is_practice_allowed(&self) -> bool {
        matches!(self, Self::Random | Self::Greedy)
    }
}

pub enum SeatAgent<'a> {
    Bot(BotKind),
    Net {
        net: &'a ValueNet,
        scratch: Box<EvalScratch>,
        total_eval_ns: u128,
        total_moves: u64,
    },
}

impl<'a> SeatAgent<'a> {
    pub fn from_net(net: &'a ValueNet, cells: usize) -> Self {
        Self::Net {
            net,
            scratch: Box::new(EvalScratch::for_arch(net.arch, cells)),
            total_eval_ns: 0,
            total_moves: 0,
        }
    }

    pub fn select_move(&mut self, state: &GameState, rng: &mut Rng64) -> (Move, Option<f32>) {
        match self {
            SeatAgent::Bot(kind) => (select_bot_move(*kind, state, rng), None),
            SeatAgent::Net {
                net,
                scratch,
                total_eval_ns,
                total_moves,
            } => {
                let start = Instant::now();
                let mut moves = Vec::with_capacity(128);
                state.legal_moves(&mut moves);
                let acting = state.to_move;
                let mut best_mv = moves[0];
                let mut best_val = f32::NEG_INFINITY;
                for &mv in &moves {
                    let next = state.apply_legal_move(mv);
                    let val = net.eval_state(&next, acting, scratch);
                    if val > best_val {
                        best_val = val;
                        best_mv = mv;
                    }
                }
                *total_eval_ns += start.elapsed().as_nanos();
                *total_moves += 1;
                (best_mv, Some(best_val))
            }
        }
    }

    pub fn avg_ms_per_move(&self) -> f64 {
        match self {
            SeatAgent::Bot(_) => 0.0,
            SeatAgent::Net {
                total_eval_ns,
                total_moves,
                ..
            } => {
                if *total_moves == 0 {
                    0.0
                } else {
                    (*total_eval_ns as f64) / 1_000_000.0 / (*total_moves as f64)
                }
            }
        }
    }
}

#[inline]
fn has_immediate_win(state: &GameState, seat: u8) -> bool {
    let s = seat as usize;
    let k = state.cfg.units_per_player;
    let occ = state.occupied_mask();
    let wh = state.cfg.win_height;
    let mut nbrs = [0u8; 8];
    for u in 0..k {
        let pos = state.units[s][u];
        if state.heights[pos as usize] + 1 == wh {
            let n = state.cfg.neighbors(pos, &mut nbrs);
            for &nb in &nbrs[..n] {
                if state.heights[nb as usize] == wh && (occ & (1u128 << nb)) == 0 {
                    return true;
                }
            }
        }
    }
    false
}

#[inline]
fn center_bonus(state: &GameState, cell: u8) -> i32 {
    let (r, c) = state.cfg.cell_rc(cell);
    let mid = (state.cfg.board_w as i32 - 1) / 2;
    let d = (r as i32 - mid).abs().max((c as i32 - mid).abs());
    (mid - d).max(0)
}

fn eval_team_static(state: &GameState, team: u8) -> i32 {
    if let Some(w) = state.winner_team {
        return if w == team {
            WIN_SCORE - state.ply as i32
        } else {
            -WIN_SCORE + state.ply as i32
        };
    }
    let next_seat = state.to_move;
    let next_team = team_of(next_seat);
    if has_immediate_win(state, next_seat) {
        let v = WIN_SCORE - 400 - state.ply as i32;
        return if next_team == team { v } else { -v };
    }

    let wh = state.cfg.win_height;
    let cap = state.cfg.cap_height;
    let k = state.cfg.units_per_player;
    let occ = state.occupied_mask();
    let mut nbrs = [0u8; 8];
    let mut score = 0i32;

    for seat in 0..NUM_SEATS {
        let s_team = team_of(seat as u8);
        let sign = if s_team == team { 1 } else { -1 };
        let mut seat_mob = 0i32;
        let mut seat_win_threats = 0i32;

        for u in 0..k {
            let pos = state.units[seat][u];
            let h = state.heights[pos as usize];
            // Exponential height curve up to win_height - 1
            let h_val = match h {
                0 => 0,
                1 => 18,
                2 => 52,
                3 => 130,
                4 => 310,
                _ => 600,
            };
            score += sign * (h_val + 4 * center_bonus(state, pos));

            let n = state.cfg.neighbors(pos, &mut nbrs);
            let mut u_mob = 0i32;
            let mut climb_up = 0i32;
            for &nb in &nbrs[..n] {
                if (occ & (1u128 << nb)) != 0 {
                    continue;
                }
                let nh = state.heights[nb as usize];
                if nh >= cap {
                    continue;
                }
                if nh <= h + 1 {
                    u_mob += 1;
                    if nh == h + 1 {
                        if nh == wh {
                            seat_win_threats += 1;
                        } else {
                            climb_up += 1;
                        }
                    }
                }
            }
            seat_mob += u_mob;
            score += sign * (3 * u_mob.min(5) + (12 + 12 * h as i32) * climb_up.min(3));
        }

        if seat_mob == 0 {
            score -= sign * 600;
        }
        // Threat weighting: higher if this seat acts soon
        let dist_to_turn = (seat as i32 - next_seat as i32).rem_euclid(4);
        let threat_mult = match dist_to_turn {
            0 => 4000,
            1 => 650,
            2 => 260,
            _ => 180,
        };
        if seat_win_threats >= 2 {
            score += sign * (threat_mult * 2);
        } else if seat_win_threats == 1 {
            score += sign * threat_mult;
        }
    }
    score
}

fn select_greedy_move(state: &GameState, moves: &[Move]) -> Move {
    let me_seat = state.to_move;
    let me_team = team_of(me_seat);
    let next_opp = next_opp_of(me_seat);
    let k = state.cfg.units_per_player;
    let mut best_mv = moves[0];
    let mut best = i32::MIN;

    for &mv in moves {
        let next = state.apply_legal_move(mv);
        let score = if next.winner_team == Some(me_team) {
            WIN_SCORE
        } else if next.winner_team == Some(1 - me_team) {
            -WIN_SCORE
        } else {
            let mut s = 0i32;
            if has_immediate_win(&next, next_opp) {
                s -= 30_000;
            }
            for seat in 0..NUM_SEATS {
                let sign = if team_of(seat as u8) == me_team {
                    1
                } else {
                    -1
                };
                for u in 0..k {
                    let pos = next.units[seat][u];
                    let h = next.heights[pos as usize] as i32;
                    s += sign * (25 * h * h + 2 * center_bonus(&next, pos));
                }
            }
            s
        };
        if score > best {
            best = score;
            best_mv = mv;
        }
    }
    best_mv
}

#[inline]
fn move_order_key(state: &GameState, mv: Move) -> i32 {
    if mv.build == NO_BUILD {
        return WIN_SCORE;
    }
    let s = state.to_move as usize;
    let src = state.units[s][mv.unit_idx as usize];
    let src_h = state.heights[src as usize] as i32;
    let dh = state.heights[mv.dest as usize] as i32;
    let bh = state.heights[mv.build as usize] as i32;
    let mut key = (dh - src_h) * 35 + dh * 25 + center_bonus(state, mv.dest) * 4;
    if bh == state.cfg.win_height as i32 {
        key += 60; // capping a winning tower
    } else if bh + 1 == state.cfg.win_height as i32 && dh + 1 == state.cfg.win_height as i32 {
        key += 55; // creating a winning threat
    }
    key
}

fn select_tactical_move(state: &GameState, depth: u8) -> Move {
    let mut moves = Vec::with_capacity(128);
    state.legal_moves(&mut moves);
    for &mv in &moves {
        if mv.build == NO_BUILD {
            return mv;
        }
    }
    if depth >= 2 {
        moves.sort_by_key(|&m| -move_order_key(state, m));
        // Keep top-40 moves on large 7x7 boards for snappy 2-ply search
        if moves.len() > 40 {
            moves.truncate(40);
        }
    }
    let my_team = team_of(state.to_move);
    let mut best_mv = moves[0];
    let mut alpha = -INF_SCORE;
    let beta = INF_SCORE;

    for &mv in &moves {
        let next = state.apply_legal_move(mv);
        let val = -negamax_team(&next, depth - 1, -beta, -alpha, 1 - my_team);
        if val > alpha {
            alpha = val;
            best_mv = mv;
        }
    }
    best_mv
}

fn negamax_team(state: &GameState, depth: u8, mut alpha: i32, beta: i32, active_team: u8) -> i32 {
    if depth == 0 || state.winner_team.is_some() {
        return eval_team_static(state, active_team);
    }
    let mut moves = Vec::with_capacity(128);
    state.legal_moves(&mut moves);
    if moves.is_empty() {
        return -WIN_SCORE + state.ply as i32;
    }
    for &mv in &moves {
        if mv.build == NO_BUILD {
            return WIN_SCORE - (state.ply as i32 + 1);
        }
    }
    if depth >= 2 {
        moves.sort_by_key(|&m| -move_order_key(state, m));
        if moves.len() > 28 {
            moves.truncate(28);
        }
    }
    let mut best = -INF_SCORE;
    for &mv in &moves {
        let next = state.apply_legal_move(mv);
        let next_team = team_of(next.to_move);
        let val = if next_team == active_team {
            negamax_team(&next, depth - 1, alpha, beta, next_team)
        } else {
            -negamax_team(&next, depth - 1, -beta, -alpha, next_team)
        };
        if val > best {
            best = val;
        }
        if val > alpha {
            alpha = val;
        }
        if alpha >= beta {
            break;
        }
    }
    best
}

pub fn select_bot_move(kind: BotKind, state: &GameState, rng: &mut Rng64) -> Move {
    let mut moves = Vec::with_capacity(128);
    state.legal_moves(&mut moves);
    match kind {
        BotKind::Random => moves[rng.gen_range(moves.len())],
        BotKind::Greedy => select_greedy_move(state, &moves),
        BotKind::Tactical1 => select_tactical_move(state, 1),
        BotKind::Tactical2 => select_tactical_move(state, 2),
    }
}

pub struct GameResult {
    pub winner_team: u8,
    pub win_reason: WinReason,
    pub ply: u16,
    pub trace: Option<String>,
}

pub fn play_2v2_game(
    opening: GameState,
    seats: &mut [SeatAgent<'_>; 4],
    seed: u64,
    record_trace: bool,
) -> GameResult {
    let mut state = opening;
    let mut rng = Rng64::new(seed);
    let mut trace = if record_trace {
        Some(format!("=== Opening ===\n{}", state.format_ascii()))
    } else {
        None
    };

    while state.winner_team.is_none() {
        let s = state.to_move as usize;
        let (mv, val) = seats[s].select_move(&state, &mut rng);
        let src = state.units[s][mv.unit_idx as usize];
        state = state.apply_legal_move(mv);
        if let Some(t) = trace.as_mut() {
            let label = ["T0P0(A)", "T1P0(B)", "T0P1(C)", "T1P1(D)"][s];
            let v_str = match val {
                Some(v) => format!(" V={v:.3}"),
                None => String::new(),
            };
            t.push_str(&format!(
                "Ply {:3} {} {}{}\n{}",
                state.ply,
                label,
                mv.format_short(&state.cfg, src),
                v_str,
                state.format_ascii()
            ));
        }
    }
    let winner_team = state.winner_team.unwrap();
    let win_reason = state.win_reason.unwrap_or(WinReason::Climb);
    if let Some(t) = trace.as_mut() {
        t.push_str(&format!(
            "=== Winner: Team {} ({:?}) in {} plies ===\n",
            winner_team, win_reason, state.ply
        ));
    }
    GameResult {
        winner_team,
        win_reason,
        ply: state.ply,
        trace,
    }
}
