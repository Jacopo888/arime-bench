use crate::rng::Rng64;

pub const MAX_W: usize = 9;
pub const MAX_CELLS: usize = MAX_W * MAX_W;
pub const NUM_SEATS: usize = 4; // Seat 0 (T0P0), Seat 1 (T1P0), Seat 2 (T0P1), Seat 3 (T1P1)
pub const MAX_UNITS_PER_SEAT: usize = 2;
pub const NO_BUILD: u8 = 255;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TerrainPreset {
    Flat,
    SteppedCenter,
    Pillars,
    Ridges,
}

impl TerrainPreset {
    pub fn from_name(s: &str) -> Result<Self, String> {
        match s {
            "flat" => Ok(Self::Flat),
            "stepped_center" => Ok(Self::SteppedCenter),
            "pillars" => Ok(Self::Pillars),
            "ridges" => Ok(Self::Ridges),
            _ => Err(format!(
                "unknown terrain '{s}' (valid: flat, stepped_center, pillars, ridges)"
            )),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Flat => "flat",
            Self::SteppedCenter => "stepped_center",
            Self::Pillars => "pillars",
            Self::Ridges => "ridges",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BoardConfig {
    pub board_w: usize,          // 5..=9 (default 7)
    pub win_height: u8,          // 3..=6 (default 5)
    pub cap_height: u8,          // win_height + 1 (default 6)
    pub units_per_player: usize, // 1 or 2 (default 2)
    pub terrain: TerrainPreset,  // default Pillars / SteppedCenter
}

impl Default for BoardConfig {
    fn default() -> Self {
        Self {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 2,
            terrain: TerrainPreset::Ridges,
        }
    }
}

impl BoardConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !(5..=MAX_W).contains(&self.board_w) {
            return Err(format!("board_w {} out of range 5..={MAX_W}", self.board_w));
        }
        if !(3..=6).contains(&self.win_height) {
            return Err(format!("win_height {} out of range 3..=6", self.win_height));
        }
        if self.cap_height != self.win_height + 1 {
            return Err(format!(
                "cap_height {} must equal win_height + 1 ({})",
                self.cap_height,
                self.win_height + 1
            ));
        }
        if !(1..=MAX_UNITS_PER_SEAT).contains(&self.units_per_player) {
            return Err(format!(
                "units_per_player {} out of range 1..={MAX_UNITS_PER_SEAT}",
                self.units_per_player
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn cells(&self) -> usize {
        self.board_w * self.board_w
    }

    /// Raw input channels for frozen 1-ply Value-Net:
    /// `0..=cap_height` (one-hot heights) + `[my_units, partner_units, next_opp_units, far_opp_units]`.
    #[inline]
    pub fn in_channels(&self) -> usize {
        (self.cap_height as usize + 1) + 4
    }

    #[inline]
    pub fn rc_cell(&self, r: usize, c: usize) -> u8 {
        (r * self.board_w + c) as u8
    }

    #[inline]
    pub fn cell_rc(&self, cell: u8) -> (usize, usize) {
        (cell as usize / self.board_w, cell as usize % self.board_w)
    }

    pub fn neighbors(&self, cell: u8, out: &mut [u8; 8]) -> usize {
        let (r, c) = self.cell_rc(cell);
        let w = self.board_w as isize;
        let mut n = 0usize;
        for dr in -1isize..=1 {
            for dc in -1isize..=1 {
                if dr == 0 && dc == 0 {
                    continue;
                }
                let nr = r as isize + dr;
                let nc = c as isize + dc;
                if nr >= 0 && nr < w && nc >= 0 && nc < w {
                    out[n] = (nr as usize * self.board_w + nc as usize) as u8;
                    n += 1;
                }
            }
        }
        n
    }

    /// Rotationally symmetric initial terrain for balanced 2v2 pacing on larger boards.
    pub fn initial_heights(&self) -> [u8; MAX_CELLS] {
        let mut h = [0u8; MAX_CELLS];
        let w = self.board_w;
        let mid = w / 2;
        let mid_h = (self.win_height.saturating_sub(3)).min(2); // 0 for h3, 1 for h4, 2 for h5+
        match self.terrain {
            TerrainPreset::Flat => {}
            TerrainPreset::SteppedCenter => {
                // Symmetric stepped pyramid centered at (mid, mid)
                for r in 0..w {
                    for c in 0..w {
                        let dist = r.abs_diff(mid).max(c.abs_diff(mid));
                        let idx = r * w + c;
                        if dist == 0 {
                            h[idx] = (mid_h + 1).min(self.win_height - 2);
                        } else if dist == 1 {
                            h[idx] = mid_h.max(1).min(self.win_height - 2);
                        } else if dist == 2 && w >= 7 && (r == mid || c == mid) {
                            h[idx] = 1;
                        }
                    }
                }
            }
            TerrainPreset::Pillars => {
                // Central permanent cap obstacle (splits lanes & prevents single-tower tunnel vision)
                // plus 4 symmetric elevated focal terraces around the inner quadrants.
                if w >= 6 {
                    h[mid * w + mid] = self.cap_height;
                }
                let off = if w >= 7 { 2 } else { 1 };
                let terrace = (self.win_height.saturating_sub(3)).clamp(1, 2);
                let coords = [
                    (mid - off, mid - off),
                    (mid - off, mid + off),
                    (mid + off, mid - off),
                    (mid + off, mid + off),
                ];
                for (r, c) in coords {
                    h[r * w + c] = terrace;
                }
                // Stepped 1-height approach rings on orthogonal mid-axes
                for &(r, c) in &[
                    (mid - 1, mid),
                    (mid + 1, mid),
                    (mid, mid - 1),
                    (mid, mid + 1),
                ] {
                    if h[r * w + c] == 0 {
                        h[r * w + c] = 1;
                    }
                }
            }
            TerrainPreset::Ridges => {
                // Four corner caps + two symmetric elevated central ridges
                for &(r, c) in &[(0, 0), (0, w - 1), (w - 1, 0), (w - 1, w - 1)] {
                    h[r * w + c] = self.cap_height;
                }
                let ridge_h = (self.win_height.saturating_sub(3)).clamp(1, 2);
                for c in 1..(w - 1) {
                    h[mid * w + c] = if c == mid { ridge_h } else { 1 };
                }
            }
        }
        h
    }
}

#[inline]
pub fn team_of(seat: u8) -> u8 {
    seat & 1
}

#[inline]
pub fn partner_of(seat: u8) -> u8 {
    (seat + 2) & 3
}

#[inline]
pub fn next_opp_of(seat: u8) -> u8 {
    (seat + 1) & 3
}

#[inline]
pub fn far_opp_of(seat: u8) -> u8 {
    (seat + 3) & 3
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Move {
    pub unit_idx: u8,
    pub dest: u8,
    pub build: u8, // 0..cells, or NO_BUILD (255) on immediate win
}

impl Move {
    pub fn format_short(&self, cfg: &BoardConfig, src: u8) -> String {
        let (sr, sc) = cfg.cell_rc(src);
        let (dr, dc) = cfg.cell_rc(self.dest);
        if self.build == NO_BUILD {
            format!("u{}:({sr},{sc})->({dr},{dc})[WIN]", self.unit_idx)
        } else {
            let (br, bc) = cfg.cell_rc(self.build);
            format!("u{}:({sr},{sc})->({dr},{dc})+b({br},{bc})", self.unit_idx)
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WinReason {
    Climb,
    Immobilized,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GameState {
    pub cfg: BoardConfig,
    pub heights: [u8; MAX_CELLS],
    pub units: [[u8; MAX_UNITS_PER_SEAT]; NUM_SEATS],
    pub to_move: u8, // 0..4
    pub ply: u16,
    pub winner_team: Option<u8>, // Some(0) or Some(1)
    pub win_reason: Option<WinReason>,
}

impl GameState {
    /// Generates a 180-degree rotationally symmetric opening so Team 0 and Team 1 start
    /// on geometrically identical squares (heights == 0 or 1, never capped).
    pub fn generate_opening(cfg: BoardConfig, seed: u64, opening_idx: u64) -> Self {
        let heights = cfg.initial_heights();
        let cells = cfg.cells();
        let mix = seed
            .wrapping_add(opening_idx.wrapping_mul(0xD1B5_4A32_D192_ED03))
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut rng = Rng64::new(mix);

        // Collect all unordered antipodal pairs (c, cells - 1 - c) where both cells are open & <= 1
        let mut pairs: Vec<(u8, u8)> = Vec::with_capacity(cells / 2);
        for c in 0..(cells / 2) {
            let opp = cells - 1 - c;
            if heights[c] <= 1 && heights[opp] <= 1 {
                pairs.push((c as u8, opp as u8));
            }
        }
        // Shuffle pairs deterministically
        for i in 0..pairs.len() {
            let j = i + rng.gen_range(pairs.len() - i);
            pairs.swap(i, j);
        }

        let k = cfg.units_per_player;
        let mut units = [[0u8; MAX_UNITS_PER_SEAT]; NUM_SEATS];
        let mut p_idx = 0usize;
        // Seat 0 & Seat 1 get antipodal pairs; Seat 2 & Seat 3 get antipodal pairs
        for &(s0, s1) in &[(0usize, 1usize), (2usize, 3usize)] {
            for u in 0..k {
                let (a, b) = pairs[p_idx];
                p_idx += 1;
                if rng.gen_range(2) == 0 {
                    units[s0][u] = a;
                    units[s1][u] = b;
                } else {
                    units[s0][u] = b;
                    units[s1][u] = a;
                }
            }
            if k == 2 {
                units[s0].sort_unstable();
                units[s1].sort_unstable();
            }
        }

        Self {
            cfg,
            heights,
            units,
            to_move: 0,
            ply: 0,
            winner_team: None,
            win_reason: None,
        }
    }

    #[inline]
    pub fn occupied_mask(&self) -> u128 {
        let k = self.cfg.units_per_player;
        let mut mask = 0u128;
        for seat_units in self.units.iter().take(NUM_SEATS) {
            for &cell in seat_units.iter().take(k) {
                mask |= 1u128 << cell;
            }
        }
        mask
    }

    #[inline]
    pub fn total_height(&self) -> u32 {
        let cells = self.cfg.cells();
        self.heights[..cells].iter().map(|&h| h as u32).sum()
    }

    #[inline]
    pub fn has_any_legal_move(&self) -> bool {
        if self.winner_team.is_some() {
            return false;
        }
        let s = self.to_move as usize;
        let k = self.cfg.units_per_player;
        let occ = self.occupied_mask();
        let mut nbrs = [0u8; 8];
        for u in 0..k {
            let src = self.units[s][u];
            let max_dh = self.heights[src as usize] + 1;
            let n = self.cfg.neighbors(src, &mut nbrs);
            for &dest in &nbrs[..n] {
                if (occ & (1u128 << dest)) == 0 {
                    let dh = self.heights[dest as usize];
                    if dh < self.cfg.cap_height && dh <= max_dh {
                        return true;
                    }
                }
            }
        }
        false
    }

    pub fn legal_moves(&self, out: &mut Vec<Move>) {
        out.clear();
        if self.winner_team.is_some() {
            return;
        }
        let s = self.to_move as usize;
        let k = self.cfg.units_per_player;
        let occ = self.occupied_mask();
        let unit_order: [u8; 2] = if k == 1 {
            [0, 0]
        } else if self.units[s][0] <= self.units[s][1] {
            [0, 1]
        } else {
            [1, 0]
        };

        let mut src_nbrs = [0u8; 8];
        let mut dst_nbrs = [0u8; 8];

        for &u in &unit_order[..k] {
            let src = self.units[s][u as usize];
            let src_h = self.heights[src as usize];
            let max_dh = src_h + 1;
            let sn = self.cfg.neighbors(src, &mut src_nbrs);
            for &dest in &src_nbrs[..sn] {
                if (occ & (1u128 << dest)) != 0 {
                    continue;
                }
                let dh = self.heights[dest as usize];
                if dh >= self.cfg.cap_height || dh > max_dh {
                    continue;
                }
                if src_h < self.cfg.win_height && dh == self.cfg.win_height {
                    out.push(Move {
                        unit_idx: u,
                        dest,
                        build: NO_BUILD,
                    });
                    continue;
                }
                let new_occ = (occ & !(1u128 << src)) | (1u128 << dest);
                let dn = self.cfg.neighbors(dest, &mut dst_nbrs);
                for &b in &dst_nbrs[..dn] {
                    if (new_occ & (1u128 << b)) == 0
                        && self.heights[b as usize] < self.cfg.cap_height
                    {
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

    #[inline]
    pub fn apply_legal_move(&self, mv: Move) -> Self {
        let mut next = *self;
        let s = self.to_move as usize;
        let u = mv.unit_idx as usize;
        let src = next.units[s][u];
        let src_h = next.heights[src as usize];
        let dh = next.heights[mv.dest as usize];

        next.units[s][u] = mv.dest;
        next.ply = next.ply.wrapping_add(1);
        next.to_move = (self.to_move + 1) & 3;

        if src_h < self.cfg.win_height && dh == self.cfg.win_height {
            next.winner_team = Some(team_of(self.to_move));
            next.win_reason = Some(WinReason::Climb);
            return next;
        }

        debug_assert!(mv.build != NO_BUILD);
        next.heights[mv.build as usize] += 1;

        if !next.has_any_legal_move() {
            // Next player cannot move -> next player's team loses immediately
            next.winner_team = Some(1 - team_of(next.to_move));
            next.win_reason = Some(WinReason::Immobilized);
        }
        next
    }

    pub fn step(&self, mv: Move) -> Result<Self, String> {
        if self.winner_team.is_some() {
            return Err("game already terminated".to_string());
        }
        let mut legal = Vec::with_capacity(128);
        self.legal_moves(&mut legal);
        if !legal.contains(&mv) {
            return Err(format!("illegal move {:?}", mv));
        }
        Ok(self.apply_legal_move(mv))
    }

    /// Readable ASCII board (`A0`/`A1` = Team 0 P0, `a0`/`a1` = Team 0 P1; `B0`/`B1` = Team 1 P0, `b0`/`b1` = Team 1 P1).
    pub fn format_ascii(&self) -> String {
        let w = self.cfg.board_w;
        let k = self.cfg.units_per_player;
        let mut s = String::from("    ");
        for c in 0..w {
            s.push_str(&format!("  c{c}  "));
        }
        s.push('\n');
        let tags: [[&str; 2]; 4] = [["A0", "A1"], ["B0", "B1"], ["C0", "C1"], ["D0", "D1"]];
        for r in 0..w {
            s.push_str(&format!("r{r}  "));
            for c in 0..w {
                let cell = self.cfg.rc_cell(r, c);
                let h = self.heights[cell as usize];
                let mut tag = if h == self.cfg.cap_height { "##" } else { ".." };
                'outer: for seat in 0..NUM_SEATS {
                    for u in 0..k {
                        if self.units[seat][u] == cell {
                            tag = tags[seat][u];
                            break 'outer;
                        }
                    }
                }
                s.push_str(&format!(" {h}{tag}  "));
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
    fn random_fuzzer_7x7_h5_terminates_cleanly() {
        let cfg = BoardConfig::default();
        cfg.validate().unwrap();
        let mut rng = Rng64::new(42);
        let mut moves = Vec::with_capacity(128);
        for idx in 0..60u64 {
            let mut gs = GameState::generate_opening(cfg, 1234, idx);
            let mut prev_h = gs.total_height();
            while gs.winner_team.is_none() {
                gs.legal_moves(&mut moves);
                assert!(!moves.is_empty());
                let mv = moves[rng.gen_range(moves.len())];
                let next = gs.apply_legal_move(mv);
                if mv.build == NO_BUILD {
                    assert_eq!(next.total_height(), prev_h);
                    assert_eq!(next.winner_team, Some(team_of(gs.to_move)));
                } else {
                    assert_eq!(next.total_height(), prev_h + 1);
                }
                prev_h = next.total_height();
                gs = next;
                assert!(gs.ply <= (cfg.cells() as u16) * (cfg.cap_height as u16));
            }
        }
    }
}
