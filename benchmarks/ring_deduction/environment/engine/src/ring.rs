//! Original 10-sector cyclic Ring Deduction finite model, puzzle generator, and game state.
//!
//! 10 cyclic sectors (1..=10, sector 10 adjacent to sector 1):
//! - Relay (3): all 3 lie within some contiguous 4-sector band.
//! - Node (2): cyclic distance between the 2 Nodes is in {2, 3, 4} (non-adjacent, non-opposite).
//! - Fault (2): every Fault is adjacent to at least one true Empty sector.
//! - Phantom (1): never adjacent to any Relay; appears as Empty to surveys and probes.
//! - Empty (2): remaining 2 sectors (apparent Empty = Empty | Phantom = 3 sectors).

use crate::rng::Rng64;
use std::sync::OnceLock;

pub const N_SECTORS: u8 = 10;
pub const MAX_TIME: u32 = 18;
pub const MAX_PROBES: u8 = 2;
pub const N_RESEARCH: usize = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
#[repr(usize)]
pub enum Kind {
    Relay = 0,
    Node = 1,
    Fault = 2,
    Empty = 3,
    Phantom = 4,
}

pub const APPARENT_KINDS: [Kind; 4] = [Kind::Relay, Kind::Node, Kind::Fault, Kind::Empty];
pub const SOLID_KINDS: [Kind; 3] = [Kind::Relay, Kind::Node, Kind::Fault];

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Kind::Relay => "relay",
            Kind::Node => "node",
            Kind::Fault => "fault",
            Kind::Empty => "empty",
            Kind::Phantom => "phantom",
        }
    }

    pub fn from_apparent_str(s: &str) -> Option<Kind> {
        match s {
            "relay" => Some(Kind::Relay),
            "node" => Some(Kind::Node),
            "fault" => Some(Kind::Fault),
            "empty" => Some(Kind::Empty),
            _ => None,
        }
    }
}

#[inline]
pub fn bit(sector: u8) -> u16 {
    1u16 << (sector - 1)
}

#[inline]
pub fn all_mask() -> u16 {
    (1u16 << N_SECTORS) - 1
}

#[inline]
pub fn rot(mask: u16, k: u8) -> u16 {
    let shift = k % N_SECTORS;
    if shift == 0 {
        mask & all_mask()
    } else {
        ((mask << shift) & all_mask()) | (mask >> (N_SECTORS - shift))
    }
}

#[inline]
pub fn near(mask: u16) -> u16 {
    rot(mask, 1) | rot(mask, N_SECTORS - 1)
}

#[inline]
pub fn within(mask: u16, dist: u8) -> u16 {
    let mut out = mask & all_mask();
    for d in 1..=dist {
        out |= rot(mask, d) | rot(mask, N_SECTORS - d);
    }
    out
}

#[inline]
pub fn opposite(mask: u16) -> u16 {
    rot(mask, N_SECTORS / 2)
}

#[inline]
pub fn arc_mask(start: u8, len: u8) -> u16 {
    let base = (1u16 << len) - 1;
    rot(base, start - 1)
}

#[inline]
pub fn left_sector(s: u8) -> u8 {
    if s == 1 {
        N_SECTORS
    } else {
        s - 1
    }
}

#[inline]
pub fn right_sector(s: u8) -> u8 {
    if s == N_SECTORS {
        1
    } else {
        s + 1
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Board {
    pub masks: [u16; 5],
}

impl Board {
    pub fn mask(self, k: Kind) -> u16 {
        self.masks[k as usize]
    }

    pub fn apparent_mask(self, k: Kind) -> u16 {
        if k == Kind::Empty {
            self.mask(Kind::Empty) | self.mask(Kind::Phantom)
        } else {
            self.mask(k)
        }
    }

    pub fn true_at(self, s: u8) -> Kind {
        let b = bit(s);
        for k in [
            Kind::Relay,
            Kind::Node,
            Kind::Fault,
            Kind::Empty,
            Kind::Phantom,
        ] {
            if self.mask(k) & b != 0 {
                return k;
            }
        }
        Kind::Empty
    }

    pub fn apparent_at(self, s: u8) -> Kind {
        match self.true_at(s) {
            Kind::Phantom => Kind::Empty,
            other => other,
        }
    }

    pub fn phantom_sector(self) -> u8 {
        self.mask(Kind::Phantom).trailing_zeros() as u8 + 1
    }

    pub fn phantom_solution(self) -> (u8, Kind, Kind) {
        let p = self.phantom_sector();
        (
            p,
            self.true_at(left_sector(p)),
            self.true_at(right_sector(p)),
        )
    }

    pub fn survey_count(self, k: Kind, start: u8, len: u8) -> u32 {
        (self.apparent_mask(k) & arc_mask(start, len)).count_ones()
    }

    pub fn valid(self) -> bool {
        let r = self.mask(Kind::Relay);
        let n = self.mask(Kind::Node);
        let f = self.mask(Kind::Fault);
        let e = self.mask(Kind::Empty);
        let p = self.mask(Kind::Phantom);
        if (r | n | f | e | p) != all_mask()
            || (r.count_ones() + n.count_ones() + f.count_ones() + e.count_ones() + p.count_ones())
                != u32::from(N_SECTORS)
        {
            return false;
        }
        if r.count_ones() != 3 || n.count_ones() != 2 || f.count_ones() != 2 || p.count_ones() != 1
        {
            return false;
        }
        // Rule 1: all 3 Relays lie within some contiguous 4-sector band.
        let relay_ok = (1..=N_SECTORS).any(|s| r & !arc_mask(s, 4) == 0);
        // Rule 2: 2 Nodes are neither adjacent nor diametrically opposite.
        let node_ok = (n & near(n) == 0) && (n & opposite(n) == 0);
        // Rule 3: every Fault is adjacent to at least one true Empty.
        let fault_ok = f & !near(e) == 0;
        // Rule 4: Phantom is not adjacent to any Relay.
        let phantom_ok = p & near(r) == 0;
        relay_ok && node_ok && fault_ok && phantom_ok
    }
}

pub fn universe() -> &'static [Board] {
    static CACHE: OnceLock<Vec<Board>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let mut relay_masks: Vec<u16> = Vec::new();
        for s in 1..=N_SECTORS {
            let band: Vec<u8> = (0..4).map(|k| ((s - 1 + k) % N_SECTORS) + 1).collect();
            for skip in 0..4 {
                let mut m = 0u16;
                for (i, &sec) in band.iter().enumerate() {
                    if i != skip {
                        m |= bit(sec);
                    }
                }
                if !relay_masks.contains(&m) {
                    relay_masks.push(m);
                }
            }
        }
        relay_masks.sort_unstable();

        let mut out = Vec::new();
        for &r_m in &relay_masks {
            let rem1 = all_mask() ^ r_m;
            let rem1_s: Vec<u8> = (1..=N_SECTORS).filter(|&s| rem1 & bit(s) != 0).collect();
            for i in 0..rem1_s.len() {
                for j in (i + 1)..rem1_s.len() {
                    let n_m = bit(rem1_s[i]) | bit(rem1_s[j]);
                    if (n_m & near(n_m) != 0) || (n_m & opposite(n_m) != 0) {
                        continue;
                    }
                    let rem2 = rem1 ^ n_m;
                    for p in 1..=N_SECTORS {
                        let p_m = bit(p);
                        if rem2 & p_m == 0 || (p_m & near(r_m) != 0) {
                            continue;
                        }
                        let rem3 = rem2 ^ p_m;
                        let rem3_s: Vec<u8> =
                            (1..=N_SECTORS).filter(|&s| rem3 & bit(s) != 0).collect();
                        for a in 0..rem3_s.len() {
                            for b in (a + 1)..rem3_s.len() {
                                let f_m = bit(rem3_s[a]) | bit(rem3_s[b]);
                                let e_m = rem3 ^ f_m;
                                if f_m & !near(e_m) != 0 {
                                    continue;
                                }
                                let board = Board {
                                    masks: [r_m, n_m, f_m, e_m, p_m],
                                };
                                debug_assert!(board.valid());
                                out.push(board);
                            }
                        }
                    }
                }
            }
        }
        out
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ClueKind {
    NoneWithin,
    EveryWithin,
    SomeOpposite,
    NoneOpposite,
}

impl ClueKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ClueKind::NoneWithin => "none_within",
            ClueKind::EveryWithin => "every_within",
            ClueKind::SomeOpposite => "some_opposite",
            ClueKind::NoneOpposite => "none_opposite",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Clue {
    pub rel: ClueKind,
    pub a: Kind,
    pub b: Kind,
    pub dist: u8,
}

impl Clue {
    pub fn holds(self, board: Board) -> bool {
        let ma = board.mask(self.a);
        let mb = board.mask(self.b);
        match self.rel {
            ClueKind::NoneWithin => (ma & within(mb, self.dist)) == 0,
            ClueKind::EveryWithin => (ma & !within(mb, self.dist)) == 0,
            ClueKind::SomeOpposite => (ma & opposite(mb)) != 0,
            ClueKind::NoneOpposite => (ma & opposite(mb)) == 0,
        }
    }

    pub fn to_json(self) -> String {
        format!(
            "{{\"rel\":\"{}\",\"a\":\"{}\",\"b\":\"{}\",\"dist\":{}}}",
            self.rel.as_str(),
            self.a.as_str(),
            self.b.as_str(),
            self.dist
        )
    }
}

#[derive(Clone, Debug)]
pub struct Puzzle {
    pub seed: u64,
    pub board: Board,
    pub starting_exclusions: Vec<(u8, Kind)>,
    pub research: [Clue; N_RESEARCH],
    pub audit: Clue,
}

fn candidate_research_clues() -> Vec<Clue> {
    let mut out = Vec::new();
    for a in SOLID_KINDS {
        for b in SOLID_KINDS {
            if a == b {
                continue;
            }
            for dist in [1u8, 2] {
                out.push(Clue {
                    rel: ClueKind::NoneWithin,
                    a,
                    b,
                    dist,
                });
                out.push(Clue {
                    rel: ClueKind::EveryWithin,
                    a,
                    b,
                    dist,
                });
            }
            out.push(Clue {
                rel: ClueKind::SomeOpposite,
                a,
                b,
                dist: 5,
            });
            out.push(Clue {
                rel: ClueKind::NoneOpposite,
                a,
                b,
                dist: 5,
            });
        }
    }
    out
}

fn candidate_audit_clues() -> Vec<Clue> {
    let mut out = Vec::new();
    for b in [Kind::Relay, Kind::Node, Kind::Fault, Kind::Empty] {
        for dist in [1u8, 2] {
            out.push(Clue {
                rel: ClueKind::NoneWithin,
                a: Kind::Phantom,
                b,
                dist,
            });
            out.push(Clue {
                rel: ClueKind::EveryWithin,
                a: Kind::Phantom,
                b,
                dist,
            });
        }
        out.push(Clue {
            rel: ClueKind::SomeOpposite,
            a: Kind::Phantom,
            b,
            dist: 5,
        });
        out.push(Clue {
            rel: ClueKind::NoneOpposite,
            a: Kind::Phantom,
            b,
            dist: 5,
        });
    }
    out
}

fn phantom_candidates_after_apparent(board: Board, audit: Clue) -> Vec<u8> {
    let r = board.mask(Kind::Relay);
    let n = board.mask(Kind::Node);
    let f = board.mask(Kind::Fault);
    let vac = board.apparent_mask(Kind::Empty);
    universe()
        .iter()
        .filter(|cand| {
            cand.mask(Kind::Relay) == r
                && cand.mask(Kind::Node) == n
                && cand.mask(Kind::Fault) == f
                && cand.apparent_mask(Kind::Empty) == vac
                && audit.holds(**cand)
        })
        .map(|cand| cand.phantom_sector())
        .collect()
}

pub fn generate_puzzle(seed: u64) -> Puzzle {
    let uni = universe();
    let res_pool = candidate_research_clues();
    let aud_pool = candidate_audit_clues();
    let mut rng = Rng64::new(seed);

    for _attempt in 0..512 {
        let board = uni[rng.gen_range(uni.len())];

        // Pick 4 informative, non-trivial research clues that hold on `board`.
        let mut valid_res: Vec<Clue> = res_pool
            .iter()
            .copied()
            .filter(|c| {
                if !c.holds(board) {
                    return false;
                }
                let sup = uni.iter().filter(|b| c.holds(**b)).count();
                sup >= 60 && sup <= uni.len() - 60
            })
            .collect();
        if valid_res.len() < N_RESEARCH {
            continue;
        }
        rng.shuffle(&mut valid_res);

        // Pick an audit clue about Phantom that guarantees a UNIQUE Phantom given apparent board + audit.
        let mut valid_aud: Vec<Clue> = aud_pool
            .iter()
            .copied()
            .filter(|c| {
                if !c.holds(board) {
                    return false;
                }
                let sup = uni.iter().filter(|b| c.holds(**b)).count();
                sup >= 80
                    && sup <= uni.len() - 80
                    && phantom_candidates_after_apparent(board, *c).len() == 1
            })
            .collect();
        if valid_aud.is_empty() {
            continue;
        }
        rng.shuffle(&mut valid_aud);

        // Pick 3 starting negative exclusions `(sector, not_kind)` from solid classes.
        let mut negs: Vec<(u8, Kind)> = Vec::new();
        for s in 1..=N_SECTORS {
            let actual = board.apparent_at(s);
            for k in SOLID_KINDS {
                if k != actual {
                    negs.push((s, k));
                }
            }
        }
        rng.shuffle(&mut negs);
        let mut chosen_negs: Vec<(u8, Kind)> = Vec::new();
        let mut used_sectors = 0u16;
        for (s, k) in negs {
            if used_sectors & bit(s) == 0 {
                used_sectors |= bit(s);
                chosen_negs.push((s, k));
                if chosen_negs.len() == 3 {
                    break;
                }
            }
        }

        return Puzzle {
            seed,
            board,
            starting_exclusions: chosen_negs,
            research: [valid_res[0], valid_res[1], valid_res[2], valid_res[3]],
            audit: valid_aud[0],
        };
    }
    unreachable!("failed to sample valid 10-sector puzzle for seed {seed}");
}

pub fn survey_cost(len: u8) -> u32 {
    match len {
        1 | 2 => 4,
        3 | 4 => 3,
        5 => 2,
        _ => 99,
    }
}

#[derive(Clone, Debug)]
pub enum Action {
    Survey { kind: Kind, start: u8, len: u8 },
    Probe { sector: u8 },
    Research { topic: usize },
    Audit,
    Locate { sector: u8, left: Kind, right: Kind },
}

#[derive(Clone, Debug)]
pub struct Episode {
    pub puzzle: Puzzle,
    pub time_used: u32,
    pub probes_used: u8,
    pub research_unlocked: [bool; N_RESEARCH],
    pub audit_unlocked: bool,
    pub done: bool,
    pub solved: bool,
    pub score: f64,
    pub illegal_actions: u32,
}

impl Episode {
    pub fn new(seed: u64) -> Self {
        Self {
            puzzle: generate_puzzle(seed),
            time_used: 0,
            probes_used: 0,
            research_unlocked: [false; N_RESEARCH],
            audit_unlocked: false,
            done: false,
            solved: false,
            score: 0.0,
            illegal_actions: 0,
        }
    }

    pub fn initial_obs_json(&self) -> String {
        let excl: Vec<String> = self
            .puzzle
            .starting_exclusions
            .iter()
            .map(|(s, k)| format!("{{\"sector\":{s},\"not_kind\":\"{}\"}}", k.as_str()))
            .collect();
        format!(
            "{{\"event\":\"start\",\"sectors\":{},\"max_time\":{},\"max_probes\":{},\"n_research\":{},\"time_used\":0,\"probes_used\":0,\"starting_exclusions\":[{}]}}",
            N_SECTORS,
            MAX_TIME,
            MAX_PROBES,
            N_RESEARCH,
            excl.join(",")
        )
    }

    pub fn step(&mut self, action: Action) -> Result<String, String> {
        if self.done {
            return Err("episode already finished".into());
        }
        match action {
            Action::Survey { kind, start, len } => {
                if kind == Kind::Phantom {
                    return Err("cannot survey phantom directly".into());
                }
                if !(1..=N_SECTORS).contains(&start) || !(1..=5).contains(&len) {
                    return Err("survey requires start in 1..=10 and len in 1..=5".into());
                }
                let cost = survey_cost(len);
                if self.time_used + cost > MAX_TIME {
                    return Err(format!(
                        "survey cost {cost} exceeds remaining time {}",
                        MAX_TIME - self.time_used
                    ));
                }
                self.time_used += cost;
                let count = self.puzzle.board.survey_count(kind, start, len);
                Ok(format!(
                    "{{\"event\":\"result\",\"action\":\"survey\",\"kind\":\"{}\",\"start\":{},\"len\":{},\"count\":{},\"cost\":{},\"time_used\":{},\"probes_used\":{},\"done\":false}}",
                    kind.as_str(),
                    start,
                    len,
                    count,
                    cost,
                    self.time_used,
                    self.probes_used
                ))
            }
            Action::Probe { sector } => {
                if !(1..=N_SECTORS).contains(&sector) {
                    return Err("probe sector must be in 1..=10".into());
                }
                if self.probes_used >= MAX_PROBES {
                    return Err("maximum probes (2) already used".into());
                }
                let cost = 4;
                if self.time_used + cost > MAX_TIME {
                    return Err(format!(
                        "probe cost {cost} exceeds remaining time {}",
                        MAX_TIME - self.time_used
                    ));
                }
                self.time_used += cost;
                self.probes_used += 1;
                let apparent = self.puzzle.board.apparent_at(sector);
                Ok(format!(
                    "{{\"event\":\"result\",\"action\":\"probe\",\"sector\":{},\"apparent_kind\":\"{}\",\"cost\":{},\"time_used\":{},\"probes_used\":{},\"done\":false}}",
                    sector,
                    apparent.as_str(),
                    cost,
                    self.time_used,
                    self.probes_used
                ))
            }
            Action::Research { topic } => {
                if topic >= N_RESEARCH {
                    return Err("research topic must be in 0..=3".into());
                }
                if self.research_unlocked[topic] {
                    return Err(format!("research topic {topic} already unlocked"));
                }
                let cost = 1;
                if self.time_used + cost > MAX_TIME {
                    return Err("not enough time remaining for research".into());
                }
                self.time_used += cost;
                self.research_unlocked[topic] = true;
                let clue = self.puzzle.research[topic];
                Ok(format!(
                    "{{\"event\":\"result\",\"action\":\"research\",\"topic\":{},\"clue\":{},\"cost\":1,\"time_used\":{},\"probes_used\":{},\"done\":false}}",
                    topic,
                    clue.to_json(),
                    self.time_used,
                    self.probes_used
                ))
            }
            Action::Audit => {
                if self.audit_unlocked {
                    return Err("audit already unlocked".into());
                }
                let cost = 2;
                if self.time_used + cost > MAX_TIME {
                    return Err("not enough time remaining for audit (cost 2)".into());
                }
                self.time_used += cost;
                self.audit_unlocked = true;
                let clue = self.puzzle.audit;
                Ok(format!(
                    "{{\"event\":\"result\",\"action\":\"audit\",\"clue\":{},\"cost\":2,\"time_used\":{},\"probes_used\":{},\"done\":false}}",
                    clue.to_json(),
                    self.time_used,
                    self.probes_used
                ))
            }
            Action::Locate {
                sector,
                left,
                right,
            } => {
                if !(1..=N_SECTORS).contains(&sector) {
                    return Err("locate sector must be in 1..=10".into());
                }
                let (true_p, true_l, true_r) = self.puzzle.board.phantom_solution();
                self.done = true;
                self.solved = sector == true_p && left == true_l && right == true_r;
                if self.solved {
                    let eff =
                        ((MAX_TIME.saturating_sub(self.time_used)) as f64 / 14.0).clamp(0.0, 1.0);
                    self.score = 0.65 + 0.35 * eff;
                } else {
                    self.score = 0.0;
                }
                Ok(format!(
                    "{{\"event\":\"done\",\"action\":\"locate\",\"solved\":{},\"score\":{:.6},\"time_used\":{},\"probes_used\":{},\"done\":true}}",
                    self.solved, self.score, self.time_used, self.probes_used
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn universe_size_and_validity() {
        let u = universe();
        assert_eq!(u.len(), 1180);
        assert!(u.iter().all(|b| b.valid()));
    }

    #[test]
    fn generated_puzzles_always_unique_with_audit() {
        for seed in 100..250 {
            let p = generate_puzzle(seed);
            assert!(p.board.valid());
            assert_eq!(p.starting_exclusions.len(), 3);
            for c in p.research {
                assert!(c.holds(p.board));
            }
            assert!(p.audit.holds(p.board));
            assert_eq!(phantom_candidates_after_apparent(p.board, p.audit).len(), 1);
        }
    }

    #[test]
    fn deterministic_generation_identical() {
        let p1 = generate_puzzle(920001);
        let p2 = generate_puzzle(920001);
        assert_eq!(p1.board, p2.board);
        assert_eq!(p1.starting_exclusions, p2.starting_exclusions);
        assert_eq!(p1.research, p2.research);
        assert_eq!(p1.audit, p2.audit);
    }

    #[test]
    fn locate_scoring_and_illegal_guard() {
        let mut ep = Episode::new(100);
        assert!(ep.step(Action::Research { topic: 9 }).is_err());
        let (p, l, r) = ep.puzzle.board.phantom_solution();
        let out = ep
            .step(Action::Locate {
                sector: p,
                left: l,
                right: r,
            })
            .unwrap();
        assert!(ep.done && ep.solved);
        assert!((ep.score - 1.0).abs() < 1e-6);
        assert!(out.contains("\"solved\":true"));
    }
}
