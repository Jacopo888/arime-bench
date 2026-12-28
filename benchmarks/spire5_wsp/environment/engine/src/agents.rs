use std::time::Instant;

use crate::game::{
    GameState, Move, ADJ_LEN, ADJ_LIST, BOARD_CELLS, CAP_HEIGHT, NO_BUILD, UNITS_PER_PLAYER,
    WIN_HEIGHT,
};
use crate::net::{EvalScratch, ValueNet};
use crate::rng::Rng64;

/// Centrality table: `(2,2) = 4`, inner ring = 2, edges = 1, corners = 0.
const CENTER_BONUS: [i32; BOARD_CELLS] = [
    0, 1, 1, 1, 0, 1, 2, 2, 2, 1, 1, 2, 4, 2, 1, 1, 2, 2, 2, 1, 0, 1, 1, 1, 0,
];

const WIN_SCORE: i32 = 100_000;
const INF_SCORE: i32 = 1_000_000;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BotKind {
    Random,
    Greedy,
    Minimax1,
    Minimax2,
    Minimax3,
}

impl BotKind {
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "random" => Ok(BotKind::Random),
            "greedy" => Ok(BotKind::Greedy),
            "minimax1" => Ok(BotKind::Minimax1),
            "minimax2" => Ok(BotKind::Minimax2),
            "minimax3" => Ok(BotKind::Minimax3),
            _ => Err(format!(
                "unknown opponent '{name}' (valid: random, greedy, minimax1, minimax2, minimax3)"
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            BotKind::Random => "random",
            BotKind::Greedy => "greedy",
            BotKind::Minimax1 => "minimax1",
            BotKind::Minimax2 => "minimax2",
            BotKind::Minimax3 => "minimax3",
        }
    }

    pub fn is_practice_allowed(&self) -> bool {
        matches!(self, BotKind::Random | BotKind::Greedy)
    }
}

pub enum Agent<'a> {
    Bot(BotKind),
    Net {
        net: &'a ValueNet,
        scratch: Box<EvalScratch>,
        total_eval_ns: u128,
        total_moves: u64,
    },
}

impl<'a> Agent<'a> {
    pub fn from_net(net: &'a ValueNet) -> Self {
        Self::Net {
            net,
            scratch: Box::new(EvalScratch::for_arch(net.arch)),
            total_eval_ns: 0,
            total_moves: 0,
        }
    }

    pub fn select_move(&mut self, state: &GameState, rng: &mut Rng64) -> (Move, Option<f32>) {
        match self {
            Agent::Bot(kind) => (select_bot_move(*kind, state, rng), None),
            Agent::Net {
                net,
                scratch,
                total_eval_ns,
                total_moves,
            } => {
                let start = Instant::now();
                let mut moves = Vec::with_capacity(96);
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
            Agent::Bot(_) => 0.0,
            Agent::Net {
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

pub fn select_bot_move(kind: BotKind, state: &GameState, rng: &mut Rng64) -> Move {
    let mut moves = Vec::with_capacity(96);
    state.legal_moves(&mut moves);
    debug_assert!(!moves.is_empty());

    match kind {
        BotKind::Random => moves[rng.gen_range(moves.len())],
        BotKind::Greedy => select_greedy_move(state, &moves),
        BotKind::Minimax1 => select_minimax_move(state, 1),
        BotKind::Minimax2 => select_minimax_move(state, 2),
        BotKind::Minimax3 => select_minimax_move(state, 3),
    }
}

/// Simple 1-ply greedy heuristic: takes immediate wins, avoids obvious 1-ply losses, maximizes height difference.
fn select_greedy_move(state: &GameState, moves: &[Move]) -> Move {
    let me = state.to_move;
    let opp = 1 - me;
    let mut best_mv = moves[0];
    let mut best_score = i32::MIN;

    for &mv in moves {
        let next = state.apply_legal_move(mv);
        let score = if next.outcome == Some(me) {
            WIN_SCORE
        } else if next.outcome == Some(opp) {
            -WIN_SCORE
        } else {
            let mut s = 0i32;
            if has_immediate_win_threat(&next, opp) {
                s -= 25_000;
            }
            let my_h = (next.heights[next.units[me as usize][0] as usize]
                + next.heights[next.units[me as usize][1] as usize]) as i32;
            let opp_h = (next.heights[next.units[opp as usize][0] as usize]
                + next.heights[next.units[opp as usize][1] as usize])
                as i32;
            let my_max = next.heights[next.units[me as usize][0] as usize]
                .max(next.heights[next.units[me as usize][1] as usize])
                as i32;
            let opp_max = next.heights[next.units[opp as usize][0] as usize]
                .max(next.heights[next.units[opp as usize][1] as usize])
                as i32;
            let my_ctr = CENTER_BONUS[next.units[me as usize][0] as usize]
                + CENTER_BONUS[next.units[me as usize][1] as usize];
            s += 30 * (my_h - opp_h) + 15 * (my_max - opp_max) + 2 * my_ctr;
            s
        };
        if score > best_score {
            best_score = score;
            best_mv = mv;
        }
    }
    best_mv
}

/// True iff `player` has a unit on height 2 adjacent to an unoccupied height-3 cell.
#[inline]
fn has_immediate_win_threat(state: &GameState, player: u8) -> bool {
    let p = player as usize;
    let occ = state.occupied_mask();
    for u in 0..UNITS_PER_PLAYER {
        let pos = state.units[p][u] as usize;
        if state.heights[pos] == WIN_HEIGHT - 1 {
            let len = ADJ_LEN[pos] as usize;
            for &nbr in &ADJ_LIST[pos][..len] {
                if state.heights[nbr as usize] == WIN_HEIGHT && (occ & (1u32 << nbr)) == 0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Strong tactical + positional static evaluator from the perspective of `state.to_move`.
fn eval_static_for_to_move(state: &GameState) -> i32 {
    let me = state.to_move;
    let opp = 1 - me;

    if let Some(winner) = state.outcome {
        return if winner == me {
            WIN_SCORE - state.ply as i32
        } else {
            -WIN_SCORE + state.ply as i32
        };
    }

    // Side to move has immediate winning step onto height 3!
    if has_immediate_win_threat(state, me) {
        return WIN_SCORE - 500 - state.ply as i32;
    }

    let occ = state.occupied_mask();
    let mut score = 0i32;

    // Evaluate both players' units: height, climbable steps, threats, mobility, centrality.
    let height_val = [0i32, 22, 95, 400, 0];
    let mut my_total_mob = 0i32;
    let mut opp_total_mob = 0i32;
    let mut opp_h3_threats = 0i32;
    let mut opp_max_unit_h3 = 0i32;

    for &player in &[me, opp] {
        let sign = if player == me { 1 } else { -1 };
        let p = player as usize;
        let mut p_mob = 0i32;

        for u in 0..UNITS_PER_PLAYER {
            let pos = state.units[p][u] as usize;
            let h = state.heights[pos];
            score += sign * height_val[h as usize];
            score += sign * (6 * CENTER_BONUS[pos]);

            let len = ADJ_LEN[pos] as usize;
            let mut unit_mob = 0i32;
            let mut climb_1 = 0i32;
            let mut climb_2 = 0i32;
            let mut adj_h3 = 0i32;
            let mut adj_h2 = 0i32;

            for &nbr in &ADJ_LIST[pos][..len] {
                if (occ & (1u32 << nbr)) != 0 {
                    continue;
                }
                let nh = state.heights[nbr as usize];
                if nh >= CAP_HEIGHT {
                    continue;
                }
                if nh <= h + 1 {
                    unit_mob += 1;
                    if h == 0 && nh == 1 {
                        climb_1 += 1;
                    } else if h == 1 && nh == 2 {
                        climb_2 += 1;
                    } else if h == 2 && nh == 3 {
                        adj_h3 += 1;
                    } else if h == 2 && nh == 2 {
                        adj_h2 += 1;
                    }
                }
            }

            if unit_mob == 0 {
                score -= sign * 80; // pinned unit
            } else {
                score += sign * (4 * unit_mob.min(5));
            }
            score += sign * (8 * climb_1.min(3));
            score += sign * (28 * climb_2.min(3));
            score += sign * (18 * adj_h2.min(3));

            if player == opp {
                opp_h3_threats += adj_h3;
                if adj_h3 > opp_max_unit_h3 {
                    opp_max_unit_h3 = adj_h3;
                }
            }
            p_mob += unit_mob;
        }
        if player == me {
            my_total_mob = p_mob;
        } else {
            opp_total_mob = p_mob;
        }
    }

    if my_total_mob == 0 {
        return -WIN_SCORE + state.ply as i32;
    }
    if opp_total_mob == 0 {
        score += 180;
    }

    // If opponent (non-mover) has >= 2 distinct h3 threats on a single h2 unit (unstoppable fork!),
    // side-to-move can cap at most 1 cell this turn (unless side-to-move can win or step onto h3, already checked).
    if opp_max_unit_h3 >= 2 {
        score -= 4000;
    } else if opp_h3_threats >= 2 {
        score -= 2200;
    } else if opp_h3_threats == 1 {
        score -= 140;
    }

    // Small tempo advantage for moving next
    score + 12
}

/// Heuristic move ordering score for fast alpha-beta pruning.
#[inline]
fn move_order_key(state: &GameState, mv: Move) -> i32 {
    if mv.build == NO_BUILD {
        return 100_000;
    }
    let p = state.to_move as usize;
    let src = state.units[p][mv.unit_idx as usize] as usize;
    let src_h = state.heights[src] as i32;
    let dest_h = state.heights[mv.dest as usize] as i32;
    let b_h = state.heights[mv.build as usize] as i32;
    let mut key = (dest_h - src_h) * 40 + dest_h * 30 + CENTER_BONUS[mv.dest as usize] * 5;
    // Prefer capping an opponent threat (building 3 -> 4) or building 2 -> 3 next to our h2 unit.
    if b_h == 3 {
        key += 55;
    } else if b_h == 2 && dest_h == 2 {
        key += 45;
    } else if b_h == 1 && dest_h == 1 {
        key += 20;
    }
    key
}

fn select_minimax_move(state: &GameState, depth: u8) -> Move {
    let mut moves = Vec::with_capacity(96);
    state.legal_moves(&mut moves);
    debug_assert!(!moves.is_empty());

    // Quick win check
    for &mv in &moves {
        if mv.build == NO_BUILD {
            return mv;
        }
    }

    if depth > 1 {
        moves.sort_by_key(|&m| -move_order_key(state, m));
    }

    let mut best_mv = moves[0];
    let mut alpha = -INF_SCORE;
    let beta = INF_SCORE;

    for &mv in &moves {
        let next = state.apply_legal_move(mv);
        let val = -negamax(&next, depth - 1, -beta, -alpha);
        if val > alpha {
            alpha = val;
            best_mv = mv;
        }
    }
    best_mv
}

fn negamax(state: &GameState, depth: u8, mut alpha: i32, beta: i32) -> i32 {
    if depth == 0 || state.outcome.is_some() {
        return eval_static_for_to_move(state);
    }
    let mut moves = Vec::with_capacity(96);
    state.legal_moves(&mut moves);
    if moves.is_empty() {
        return -WIN_SCORE + state.ply as i32;
    }
    // Immediate win cutoff
    for &mv in &moves {
        if mv.build == NO_BUILD {
            return WIN_SCORE - (state.ply as i32 + 1);
        }
    }
    if depth >= 2 {
        moves.sort_by_key(|&m| -move_order_key(state, m));
    }

    let mut best = -INF_SCORE;
    for &mv in &moves {
        let next = state.apply_legal_move(mv);
        let val = -negamax(&next, depth - 1, -beta, -alpha);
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

pub struct GameResult {
    pub winner: u8,
    pub ply: u16,
    pub trace: Option<String>,
}

pub fn play_game(
    opening: GameState,
    p0: &mut Agent<'_>,
    p1: &mut Agent<'_>,
    seed: u64,
    record_trace: bool,
) -> GameResult {
    let mut state = opening;
    let mut rng = Rng64::new(seed);
    let mut trace = if record_trace {
        let mut s = String::new();
        s.push_str("=== Opening ===\n");
        s.push_str(&state.format_ascii());
        Some(s)
    } else {
        None
    };

    while state.outcome.is_none() {
        let acting = state.to_move;
        let (mv, val_opt) = if acting == 0 {
            p0.select_move(&state, &mut rng)
        } else {
            p1.select_move(&state, &mut rng)
        };
        let src = state.units[acting as usize][mv.unit_idx as usize];
        state = state.apply_legal_move(mv);

        if let Some(ref mut log) = trace {
            let p_label = if acting == 0 { "P0(A)" } else { "P1(B)" };
            let val_str = match val_opt {
                Some(v) => format!(" V={v:.3}"),
                None => String::new(),
            };
            log.push_str(&format!(
                "Ply {:>2} {} {}{}\n",
                state.ply,
                p_label,
                mv.format_short(src),
                val_str
            ));
            log.push_str(&state.format_ascii());
        }
    }

    let winner = state.outcome.expect("game must have a winner");
    if let Some(ref mut log) = trace {
        log.push_str(&format!(
            "=== Winner: P{} in {} plies ===\n",
            winner, state.ply
        ));
    }
    GameResult {
        winner,
        ply: state.ply,
        trace,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_beats_random_decisively() {
        let mut wins = 0usize;
        let pairs = 15;
        for i in 0..pairs {
            let opening = GameState::generate_opening(1234, i as u64);
            let mut g = Agent::Bot(BotKind::Greedy);
            let mut r = Agent::Bot(BotKind::Random);
            let res0 = play_game(opening, &mut g, &mut r, 5000 + i as u64 * 2, false);
            if res0.winner == 0 {
                wins += 1;
            }
            let res1 = play_game(opening, &mut r, &mut g, 5000 + i as u64 * 2 + 1, false);
            if res1.winner == 1 {
                wins += 1;
            }
        }
        assert!(wins >= 25, "greedy only won {wins}/30 vs random");
    }

    #[test]
    fn minimax2_beats_greedy() {
        let mut wins = 0usize;
        let pairs = 10;
        for i in 0..pairs {
            let opening = GameState::generate_opening(4321, i as u64);
            let mut m2 = Agent::Bot(BotKind::Minimax2);
            let mut g = Agent::Bot(BotKind::Greedy);
            let res0 = play_game(opening, &mut m2, &mut g, 6000 + i as u64 * 2, false);
            if res0.winner == 0 {
                wins += 1;
            }
            let res1 = play_game(opening, &mut g, &mut m2, 6000 + i as u64 * 2 + 1, false);
            if res1.winner == 1 {
                wins += 1;
            }
        }
        assert!(wins >= 15, "minimax2 only won {wins}/20 vs greedy");
    }
}
