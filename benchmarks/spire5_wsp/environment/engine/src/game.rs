use crate::rng::Rng64;

pub const BOARD_W: usize = 5;
pub const BOARD_CELLS: usize = BOARD_W * BOARD_W;
pub const WIN_HEIGHT: u8 = 3;
pub const CAP_HEIGHT: u8 = 4;
pub const UNITS_PER_PLAYER: usize = 2;
pub const NUM_PLAYERS: usize = 2;
pub const NO_BUILD: u8 = 255;

/// Precomputed sorted 8-neighbor adjacency lists for every cell in `0..25`.
pub const ADJ_LIST: [[u8; 8]; BOARD_CELLS] = build_adj_list();
pub const ADJ_LEN: [u8; BOARD_CELLS] = build_adj_len();
pub const ADJ_MASK: [u32; BOARD_CELLS] = build_adj_mask();

const fn build_adj_list() -> [[u8; 8]; BOARD_CELLS] {
    let mut table = [[0u8; 8]; BOARD_CELLS];
    let mut idx = 0usize;
    while idx < BOARD_CELLS {
        let r = (idx / BOARD_W) as isize;
        let c = (idx % BOARD_W) as isize;
        let mut count = 0usize;
        let mut dr = -1isize;
        while dr <= 1 {
            let mut dc = -1isize;
            while dc <= 1 {
                if dr != 0 || dc != 0 {
                    let nr = r + dr;
                    let nc = c + dc;
                    if nr >= 0 && nr < BOARD_W as isize && nc >= 0 && nc < BOARD_W as isize {
                        table[idx][count] = (nr as usize * BOARD_W + nc as usize) as u8;
                        count += 1;
                    }
                }
                dc += 1;
            }
            dr += 1;
        }
        idx += 1;
    }
    table
}

const fn build_adj_len() -> [u8; BOARD_CELLS] {
    let mut lens = [0u8; BOARD_CELLS];
    let mut idx = 0usize;
    while idx < BOARD_CELLS {
        let r = (idx / BOARD_W) as isize;
        let c = (idx % BOARD_W) as isize;
        let mut count = 0u8;
        let mut dr = -1isize;
        while dr <= 1 {
            let mut dc = -1isize;
            while dc <= 1 {
                if dr != 0 || dc != 0 {
                    let nr = r + dr;
                    let nc = c + dc;
                    if nr >= 0 && nr < BOARD_W as isize && nc >= 0 && nc < BOARD_W as isize {
                        count += 1;
                    }
                }
                dc += 1;
            }
            dr += 1;
        }
        lens[idx] = count;
        idx += 1;
    }
    lens
}

const fn build_adj_mask() -> [u32; BOARD_CELLS] {
    let mut masks = [0u32; BOARD_CELLS];
    let mut idx = 0usize;
    while idx < BOARD_CELLS {
        let len = ADJ_LEN[idx] as usize;
        let mut mask = 0u32;
        let mut k = 0usize;
        while k < len {
            mask |= 1u32 << ADJ_LIST[idx][k];
            k += 1;
        }
        masks[idx] = mask;
        idx += 1;
    }
    masks
}

#[inline]
pub fn is_adjacent(a: u8, b: u8) -> bool {
    (a as usize) < BOARD_CELLS
        && (b as usize) < BOARD_CELLS
        && (ADJ_MASK[a as usize] & (1u32 << b)) != 0
}

#[inline]
pub fn cell_rc(cell: u8) -> (usize, usize) {
    (cell as usize / BOARD_W, cell as usize % BOARD_W)
}

#[inline]
pub fn rc_cell(r: usize, c: usize) -> u8 {
    (r * BOARD_W + c) as u8
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub unit_idx: u8,
    pub dest: u8,
    pub build: u8, // 0..25, or NO_BUILD (255) for an immediate winning move
}

impl Move {
    pub fn format_short(&self, src: u8) -> String {
        let (sr, sc) = cell_rc(src);
        let (dr, dc) = cell_rc(self.dest);
        if self.build == NO_BUILD {
            format!("u{}:({sr},{sc})->({dr},{dc})[WIN]", self.unit_idx)
        } else {
            let (br, bc) = cell_rc(self.build);
            format!("u{}:({sr},{sc})->({dr},{dc})+b({br},{bc})", self.unit_idx)
        }
    }
}

/// Optional full placement setup phase: Player 0 places 2 units, then Player 1 places 2 units.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SetupState {
    pub placed: [Option<u8>; 4], // [P0_u0, P0_u1, P1_u0, P1_u1]
    pub count: usize,
}

impl Default for SetupState {
    fn default() -> Self {
        Self::new()
    }
}

impl SetupState {
    pub fn new() -> Self {
        Self {
            placed: [None; 4],
            count: 0,
        }
    }

    pub fn current_player(&self) -> Option<u8> {
        match self.count {
            0 | 1 => Some(0),
            2 | 3 => Some(1),
            _ => None,
        }
    }

    pub fn place(&mut self, cell: u8) -> Result<Option<GameState>, String> {
        if self.count >= 4 {
            return Err("setup already complete".to_string());
        }
        if (cell as usize) >= BOARD_CELLS {
            return Err(format!("cell {cell} out of range 0..25"));
        }
        if self.placed[..self.count].contains(&Some(cell)) {
            return Err(format!("cell {cell} already occupied"));
        }
        self.placed[self.count] = Some(cell);
        self.count += 1;
        if self.count == 4 {
            let p0 = [self.placed[0].unwrap(), self.placed[1].unwrap()];
            let p1 = [self.placed[2].unwrap(), self.placed[3].unwrap()];
            Ok(Some(GameState::from_opening(p0, p1)?))
        } else {
            Ok(None)
        }
    }
}

/// Flat, owned, Copy Spire 5x5 game state.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    pub heights: [u8; BOARD_CELLS],
    pub units: [[u8; UNITS_PER_PLAYER]; NUM_PLAYERS],
    pub to_move: u8,
    pub ply: u16,
    pub outcome: Option<u8>, // Some(0) or Some(1)
}

impl GameState {
    pub fn from_opening(p0_units: [u8; 2], p1_units: [u8; 2]) -> Result<Self, String> {
        Self::from_custom([0u8; BOARD_CELLS], [p0_units, p1_units], 0)
    }

    pub fn from_custom(
        heights: [u8; BOARD_CELLS],
        units: [[u8; 2]; 2],
        to_move: u8,
    ) -> Result<Self, String> {
        if to_move > 1 {
            return Err(format!("invalid to_move {to_move}"));
        }
        for (i, &h) in heights.iter().enumerate() {
            if h > CAP_HEIGHT {
                return Err(format!("cell {i} height {h} exceeds cap {CAP_HEIGHT}"));
            }
        }
        let mut occ = 0u32;
        for (p, player_units) in units.iter().enumerate() {
            for (u, &cell) in player_units.iter().enumerate() {
                if (cell as usize) >= BOARD_CELLS {
                    return Err(format!("unit ({p},{u}) cell {cell} out of bounds"));
                }
                if heights[cell as usize] >= CAP_HEIGHT {
                    return Err(format!("unit ({p},{u}) placed on capped cell {cell}"));
                }
                let bit = 1u32 << cell;
                if occ & bit != 0 {
                    return Err(format!("duplicate unit placement on cell {cell}"));
                }
                occ |= bit;
            }
        }
        let mut state = Self {
            heights,
            units,
            to_move,
            ply: 0,
            outcome: None,
        };
        if !state.has_any_legal_move() {
            state.outcome = Some(1 - state.to_move);
        }
        Ok(state)
    }

    /// Deterministic balanced pre-placed opening generator (4 distinct cells on an all-zero board).
    pub fn generate_opening(seed: u64, opening_idx: u64) -> Self {
        let mix = seed
            .wrapping_add(opening_idx.wrapping_mul(0xD1B5_4A32_D192_ED03))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut rng = Rng64::new(mix);
        let mut cells = [0u8; BOARD_CELLS];
        for (i, slot) in cells.iter_mut().enumerate() {
            *slot = i as u8;
        }
        for i in 0..4 {
            let j = i + rng.gen_range(BOARD_CELLS - i);
            cells.swap(i, j);
        }
        let mut p0 = [cells[0], cells[1]];
        let mut p1 = [cells[2], cells[3]];
        p0.sort_unstable();
        p1.sort_unstable();
        Self {
            heights: [0u8; BOARD_CELLS],
            units: [p0, p1],
            to_move: 0,
            ply: 0,
            outcome: None,
        }
    }

    #[inline]
    pub fn occupied_mask(&self) -> u32 {
        (1u32 << self.units[0][0])
            | (1u32 << self.units[0][1])
            | (1u32 << self.units[1][0])
            | (1u32 << self.units[1][1])
    }

    #[inline]
    pub fn total_height(&self) -> u16 {
        self.heights.iter().map(|&h| h as u16).sum()
    }

    /// Fast mobility check without allocation.
    #[inline]
    pub fn has_any_legal_move(&self) -> bool {
        if self.outcome.is_some() {
            return false;
        }
        let p = self.to_move as usize;
        let occ = self.occupied_mask();
        for u in 0..UNITS_PER_PLAYER {
            let src = self.units[p][u] as usize;
            let max_dest_h = self.heights[src] + 1;
            let len = ADJ_LEN[src] as usize;
            let nbrs = &ADJ_LIST[src][..len];
            for &dest in nbrs {
                if (occ & (1u32 << dest)) == 0 {
                    let dh = self.heights[dest as usize];
                    if dh < CAP_HEIGHT && dh <= max_dest_h {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// Generates all legal moves in strict canonical order `(src, dest, build)`.
    pub fn legal_moves(&self, out: &mut Vec<Move>) {
        out.clear();
        if self.outcome.is_some() {
            return;
        }
        let p = self.to_move as usize;
        let occ = self.occupied_mask();
        let unit_order = if self.units[p][0] <= self.units[p][1] {
            [0u8, 1u8]
        } else {
            [1u8, 0u8]
        };

        for u in unit_order {
            let src = self.units[p][u as usize];
            let src_h = self.heights[src as usize];
            let max_dest_h = src_h + 1;
            let src_len = ADJ_LEN[src as usize] as usize;
            let src_nbrs = &ADJ_LIST[src as usize][..src_len];

            for &dest in src_nbrs {
                if (occ & (1u32 << dest)) != 0 {
                    continue;
                }
                let dest_h = self.heights[dest as usize];
                if dest_h >= CAP_HEIGHT || dest_h > max_dest_h {
                    continue;
                }
                if src_h < WIN_HEIGHT && dest_h == WIN_HEIGHT {
                    out.push(Move {
                        unit_idx: u,
                        dest,
                        build: NO_BUILD,
                    });
                    continue;
                }
                let new_occ = (occ & !(1u32 << src)) | (1u32 << dest);
                let dest_len = ADJ_LEN[dest as usize] as usize;
                let dest_nbrs = &ADJ_LIST[dest as usize][..dest_len];
                for &b in dest_nbrs {
                    if (new_occ & (1u32 << b)) == 0 && self.heights[b as usize] < CAP_HEIGHT {
                        out.push(Move {
                            unit_idx: u,
                            dest,
                            build: b,
                        });
                    }
                }
            }
        }
    }

    /// Fast unchecked move application for already-generated legal moves.
    #[inline]
    pub fn apply_legal_move(&self, mv: Move) -> Self {
        let mut next = *self;
        let p = self.to_move as usize;
        let u = mv.unit_idx as usize;
        let src = next.units[p][u];
        let src_h = next.heights[src as usize];
        let dest_h = next.heights[mv.dest as usize];

        next.units[p][u] = mv.dest;
        next.ply = next.ply.wrapping_add(1);
        next.to_move = 1 - self.to_move;

        if src_h < WIN_HEIGHT && dest_h == WIN_HEIGHT {
            next.outcome = Some(self.to_move);
            return next;
        }

        debug_assert!(mv.build != NO_BUILD);
        next.heights[mv.build as usize] += 1;

        if !next.has_any_legal_move() {
            next.outcome = Some(self.to_move);
        }
        next
    }

    /// Fully validated move step (never panics on invalid moves).
    pub fn step(&self, mv: Move) -> Result<Self, String> {
        if self.outcome.is_some() {
            return Err("game already terminated".to_string());
        }
        if (mv.unit_idx as usize) >= UNITS_PER_PLAYER {
            return Err(format!("invalid unit_idx {}", mv.unit_idx));
        }
        if (mv.dest as usize) >= BOARD_CELLS {
            return Err(format!("dest cell {} out of bounds", mv.dest));
        }
        let p = self.to_move as usize;
        let src = self.units[p][mv.unit_idx as usize];
        if !is_adjacent(src, mv.dest) {
            return Err(format!("dest {} not adjacent to src {}", mv.dest, src));
        }
        let occ = self.occupied_mask();
        if (occ & (1u32 << mv.dest)) != 0 {
            return Err(format!("dest {} is occupied", mv.dest));
        }
        let src_h = self.heights[src as usize];
        let dest_h = self.heights[mv.dest as usize];
        if dest_h >= CAP_HEIGHT {
            return Err(format!("dest {} is capped", mv.dest));
        }
        if dest_h > src_h + 1 {
            return Err(format!(
                "cannot climb from height {src_h} to height {dest_h}"
            ));
        }
        let is_win = src_h < WIN_HEIGHT && dest_h == WIN_HEIGHT;
        if is_win {
            if mv.build != NO_BUILD {
                return Err("winning move must not include a build".to_string());
            }
            return Ok(self.apply_legal_move(mv));
        }
        if (mv.build as usize) >= BOARD_CELLS {
            return Err(format!("build cell {} out of bounds", mv.build));
        }
        if !is_adjacent(mv.dest, mv.build) {
            return Err(format!(
                "build {} not adjacent to dest {}",
                mv.build, mv.dest
            ));
        }
        let new_occ = (occ & !(1u32 << src)) | (1u32 << mv.dest);
        if (new_occ & (1u32 << mv.build)) != 0 {
            return Err(format!("build {} is occupied", mv.build));
        }
        if self.heights[mv.build as usize] >= CAP_HEIGHT {
            return Err(format!("build {} is already capped", mv.build));
        }
        Ok(self.apply_legal_move(mv))
    }

    /// Readable 5x5 ASCII board visualization (`A0/A1` for Player 0, `B0/B1` for Player 1).
    pub fn format_ascii(&self) -> String {
        let mut s = String::new();
        s.push_str("     c0   c1   c2   c3   c4\n");
        for r in 0..BOARD_W {
            s.push_str(&format!("r{r} "));
            for c in 0..BOARD_W {
                let cell = rc_cell(r, c);
                let h = self.heights[cell as usize];
                let tag = if cell == self.units[0][0] {
                    "A0"
                } else if cell == self.units[0][1] {
                    "A1"
                } else if cell == self.units[1][0] {
                    "B0"
                } else if cell == self.units[1][1] {
                    "B1"
                } else if h == CAP_HEIGHT {
                    "##"
                } else {
                    ".."
                };
                s.push_str(&format!(" {h}{tag} "));
            }
            s.push('\n');
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn setup_phase_places_four_distinct_units() {
        let mut setup = SetupState::new();
        assert_eq!(setup.current_player(), Some(0));
        assert!(setup.place(6).unwrap().is_none());
        assert_eq!(setup.current_player(), Some(0));
        assert!(setup.place(6).is_err()); // duplicate
        assert!(setup.place(18).unwrap().is_none());
        assert_eq!(setup.current_player(), Some(1));
        assert!(setup.place(8).unwrap().is_none());
        assert_eq!(setup.current_player(), Some(1));
        let gs = setup.place(16).unwrap().unwrap();
        assert_eq!(gs.units, [[6, 18], [8, 16]]);
        assert_eq!(gs.to_move, 0);
        assert_eq!(gs.outcome, None);
    }

    #[test]
    fn win_on_step_to_height_3_before_build() {
        let mut heights = [0u8; BOARD_CELLS];
        heights[6] = 2; // (1,1)
        heights[7] = 3; // (1,2)
        let gs = GameState::from_custom(heights, [[6, 0], [20, 24]], 0).unwrap();
        let mut moves = Vec::new();
        gs.legal_moves(&mut moves);
        let win_mv = moves
            .iter()
            .copied()
            .find(|m| m.unit_idx == 0 && m.dest == 7)
            .expect("winning move must be legal");
        assert_eq!(win_mv.build, NO_BUILD);
        let next = gs.step(win_mv).unwrap();
        assert_eq!(next.outcome, Some(0));
        // No build occurred on winning move.
        assert_eq!(next.total_height(), gs.total_height());
        assert_eq!(next.units[0][0], 7);
    }

    #[test]
    fn cannot_climb_two_levels_but_can_descend_any_levels() {
        let mut heights = [0u8; BOARD_CELLS];
        heights[6] = 0; // P0 u0 at (1,1)
        heights[7] = 2; // cannot climb 0 -> 2
        heights[12] = 2; // P0 u1 at (2,2), can descend 2 -> 0
        let gs = GameState::from_custom(heights, [[6, 12], [20, 24]], 0).unwrap();
        let illegal = Move {
            unit_idx: 0,
            dest: 7,
            build: 6,
        };
        assert!(gs.step(illegal).is_err());

        let descend = Move {
            unit_idx: 1,
            dest: 11, // height 0
            build: 12,
        };
        let next = gs.step(descend).unwrap();
        assert_eq!(next.units[0][1], 11);
        assert_eq!(next.heights[12], 3);
    }

    #[test]
    fn loss_when_trapped_by_caps_and_high_walls() {
        // P1 units at corners (0,0)=0 and (0,4)=4, both surrounded by height 2 (from height 0 -> unclimbable)
        let mut heights = [0u8; BOARD_CELLS];
        for &c in &[1, 5, 6, 3, 8, 9] {
            heights[c] = 4;
        }
        let gs = GameState::from_custom(heights, [[12, 13], [0, 4]], 1).unwrap();
        assert_eq!(gs.outcome, Some(0));
    }

    #[test]
    fn src_always_buildable_after_non_winning_move() {
        // Surround (0,0) and (0,1) with caps everywhere else: moving 0->1 can ALWAYS build on 0.
        let mut heights = [4u8; BOARD_CELLS];
        heights[0] = 0;
        heights[1] = 0;
        heights[20] = 0;
        heights[21] = 0;
        heights[24] = 0;
        let gs = GameState::from_custom(heights, [[0, 20], [21, 24]], 0).unwrap();
        let mut moves = Vec::new();
        gs.legal_moves(&mut moves);
        assert!(moves.contains(&Move {
            unit_idx: 0,
            dest: 1,
            build: 0
        }));
    }

    #[test]
    fn random_fuzzer_invariants_and_strict_termination() {
        let mut rng = Rng64::new(0xC0FF_EE42);
        let mut moves = Vec::with_capacity(128);
        for game_idx in 0..300u64 {
            let mut state = GameState::generate_opening(999, game_idx);
            let mut prev_h = 0u16;
            while state.outcome.is_none() {
                state.legal_moves(&mut moves);
                assert!(!moves.is_empty(), "non-terminal state had zero legal moves");
                // Canonical ordering invariant: strictly ascending (src, dest, build)
                let p = state.to_move as usize;
                for pair in moves.windows(2) {
                    let k0 = (
                        state.units[p][pair[0].unit_idx as usize],
                        pair[0].dest,
                        pair[0].build,
                    );
                    let k1 = (
                        state.units[p][pair[1].unit_idx as usize],
                        pair[1].dest,
                        pair[1].build,
                    );
                    assert!(k0 < k1, "moves not strictly canonical: {k0:?} vs {k1:?}");
                }
                let mv = moves[rng.gen_range(moves.len())];
                let next_fast = state.apply_legal_move(mv);
                let next_checked = state.step(mv).expect("generated move must pass step()");
                assert_eq!(next_fast, next_checked);

                let new_h = next_fast.total_height();
                if mv.build == NO_BUILD {
                    assert_eq!(new_h, prev_h);
                    assert_eq!(next_fast.outcome, Some(state.to_move));
                } else {
                    assert_eq!(new_h, prev_h + 1);
                }
                prev_h = new_h;
                state = next_fast;
                assert!(state.ply <= 92, "game exceeded 92-ply upper bound");
            }
            assert!(matches!(state.outcome, Some(0) | Some(1)));
        }
    }
}
