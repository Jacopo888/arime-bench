use crate::agents::{play_2v2_game, BotKind, SeatAgent};
use crate::game::{BoardConfig, GameState, Move, TerrainPreset, WinReason, NO_BUILD, NUM_SEATS};
use crate::json::escape_json_str;
use crate::net::ValueNet;
use std::io::{self, BufRead, Write};

fn parse_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *i += 1;
    Ok(args[*i].clone())
}

fn parse_cfg_flag(args: &[String], i: &mut usize, cfg: &mut BoardConfig) -> Result<bool, String> {
    match args[*i].as_str() {
        "--board-w" => {
            let v = parse_flag_value(args, i, "--board-w")?;
            cfg.board_w = v.parse().map_err(|_| format!("invalid --board-w '{v}'"))?;
            Ok(true)
        }
        "--win-height" => {
            let v = parse_flag_value(args, i, "--win-height")?;
            cfg.win_height = v
                .parse()
                .map_err(|_| format!("invalid --win-height '{v}'"))?;
            cfg.cap_height = cfg.win_height + 1;
            Ok(true)
        }
        "--units" => {
            let v = parse_flag_value(args, i, "--units")?;
            cfg.units_per_player = v.parse().map_err(|_| format!("invalid --units '{v}'"))?;
            Ok(true)
        }
        "--terrain" => {
            let v = parse_flag_value(args, i, "--terrain")?;
            cfg.terrain = TerrainPreset::from_name(&v)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut cfg = BoardConfig::default();
    let mut weights_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        if parse_cfg_flag(args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--weights" => weights_path = Some(parse_flag_value(args, &mut i, "--weights")?),
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    cfg.validate()?;
    let path = weights_path.ok_or("missing --weights")?;
    let net = ValueNet::from_file(&path, &cfg)?;
    let stats = net.inspect(&cfg)?;
    println!(
        "{{\n  \"valid\": true,\n  \"version\": \"spire_team_v1\",\n  \"config\": {{\"board_w\": {}, \"win_height\": {}, \"cap_height\": {}, \"units_per_player\": {}, \"terrain\": \"{}\", \"in_channels\": {}}},\n  \"arch\": {{\"in_channels\": {}, \"c1\": {}, \"c2\": {}, \"hidden\": {}}},\n  \"params\": {},\n  \"flops_per_eval\": {},\n  \"raw_bytes\": {},\n  \"lzma_bytes\": {},\n  \"weight_std\": {:.8}\n}}",
        cfg.board_w,
        cfg.win_height,
        cfg.cap_height,
        cfg.units_per_player,
        cfg.terrain.name(),
        cfg.in_channels(),
        stats.arch.in_channels,
        stats.arch.c1,
        stats.arch.c2,
        stats.arch.hidden,
        stats.params,
        stats.flops_per_eval,
        stats.raw_bytes,
        stats.lzma_bytes,
        stats.weight_std
    );
    Ok(())
}

/// Practice openings use seeds below this bound; the hidden suite lies outside it.
const PRACTICE_SEED_LIMIT: u64 = 100_000;

pub fn cmd_practice(args: &[String]) -> Result<(), String> {
    let mut cfg = BoardConfig::default();
    let mut p0_path: Option<String> = None;
    let mut p1_path: Option<String> = None;
    let mut opp_str = "random,greedy".to_string();
    let mut games: usize = 20;
    let mut seed: u64 = 100;
    let mut trace = false;

    let mut i = 0;
    while i < args.len() {
        if parse_cfg_flag(args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--weights-p0" => p0_path = Some(parse_flag_value(args, &mut i, "--weights-p0")?),
            "--weights-p1" => p1_path = Some(parse_flag_value(args, &mut i, "--weights-p1")?),
            "--weights" => {
                let p = parse_flag_value(args, &mut i, "--weights")?;
                p0_path = Some(p.clone());
                p1_path = Some(p);
            }
            "--opponents" => opp_str = parse_flag_value(args, &mut i, "--opponents")?,
            "--games" => {
                let v = parse_flag_value(args, &mut i, "--games")?;
                games = v.parse().map_err(|_| format!("invalid --games '{v}'"))?;
            }
            "--seed" => {
                let v = parse_flag_value(args, &mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--trace" => trace = true,
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    cfg.validate()?;
    if seed >= PRACTICE_SEED_LIMIT {
        return Err(format!(
            "practice seeds must stay within 0..={}",
            PRACTICE_SEED_LIMIT - 1
        ));
    }
    let n0 = ValueNet::from_file(&p0_path.ok_or("missing --weights-p0")?, &cfg)?;
    let n1 = ValueNet::from_file(&p1_path.ok_or("missing --weights-p1")?, &cfg)?;
    let s0 = n0.inspect(&cfg)?;
    let s1 = n1.inspect(&cfg)?;

    let mut bots = Vec::new();
    for part in opp_str.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let kind = BotKind::from_name(t)?;
        if !kind.is_practice_allowed() {
            return Err(format!(
                "opponent '{}' is reserved for hidden evaluation; practice allows: random, greedy",
                kind.name()
            ));
        }
        bots.push(kind);
    }

    println!(
        "Spire 2v2 Practice | {}x{} h={} units={} terrain={} | team_params={} team_lzma_bytes={}",
        cfg.board_w,
        cfg.board_w,
        cfg.win_height,
        cfg.units_per_player,
        cfg.terrain.name(),
        s0.params + s1.params,
        s0.lzma_bytes + s1.lzma_bytes
    );

    let cells = cfg.cells();
    for (oidx, kind) in bots.iter().copied().enumerate() {
        let mut wins = 0usize;
        let mut total_plies = 0u64;
        let opp_seed = seed.wrapping_add((oidx as u64 + 1) * 10_000);
        for g in 0..games {
            let opening = GameState::generate_opening(cfg, opp_seed, (g / 2) as u64);
            let swap = (g % 2) == 1;
            let mut seats = if !swap {
                [
                    SeatAgent::from_net(&n0, cells),
                    SeatAgent::Bot(kind),
                    SeatAgent::from_net(&n1, cells),
                    SeatAgent::Bot(kind),
                ]
            } else {
                [
                    SeatAgent::Bot(kind),
                    SeatAgent::from_net(&n0, cells),
                    SeatAgent::Bot(kind),
                    SeatAgent::from_net(&n1, cells),
                ]
            };
            let res = play_2v2_game(
                opening,
                &mut seats,
                opp_seed.wrapping_add(g as u64 * 97 + 1),
                trace && g == 0,
            );
            let won = (!swap && res.winner_team == 0) || (swap && res.winner_team == 1);
            if won {
                wins += 1;
            }
            total_plies += res.ply as u64;
            if let Some(tr) = res.trace {
                println!("{tr}");
            }
        }
        println!(
            "  vs {:<8}: {:>3}/{:<3} wins ({:>5.1}%), avg_ply={:.1}",
            kind.name(),
            wins,
            games,
            (wins as f64 / games as f64) * 100.0,
            total_plies as f64 / games as f64
        );
    }
    Ok(())
}

fn elo_delta_and_ci(wins: usize, games: usize) -> (f64, f64, f64) {
    let n = games as f64;
    let p = ((wins as f64) + 0.5) / (n + 1.0);
    let delta = -400.0 * ((1.0 / p) - 1.0).log10();
    let z = 1.96f64;
    let phat = wins as f64 / n;
    let denom = 1.0 + z * z / n;
    let center = (phat + z * z / (2.0 * n)) / denom;
    let half = (z / denom) * ((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n))).sqrt();
    let lo = (center - half).clamp(0.5 / (n + 1.0), 1.0 - 0.5 / (n + 1.0));
    let hi = (center + half).clamp(0.5 / (n + 1.0), 1.0 - 0.5 / (n + 1.0));
    (
        delta,
        -400.0 * ((1.0 / lo) - 1.0).log10(),
        -400.0 * ((1.0 / hi) - 1.0).log10(),
    )
}

pub fn cmd_match(args: &[String]) -> Result<(), String> {
    let mut cfg = BoardConfig::default();
    let mut a0: Option<String> = None;
    let mut a1: Option<String> = None;
    let mut b0: Option<String> = None;
    let mut b1: Option<String> = None;
    let mut pairs: usize = 100;
    let mut seed: u64 = 960_001;

    let mut i = 0;
    while i < args.len() {
        if parse_cfg_flag(args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--a0" => a0 = Some(parse_flag_value(args, &mut i, "--a0")?),
            "--a1" => a1 = Some(parse_flag_value(args, &mut i, "--a1")?),
            "--b0" => b0 = Some(parse_flag_value(args, &mut i, "--b0")?),
            "--b1" => b1 = Some(parse_flag_value(args, &mut i, "--b1")?),
            "--pairs" => {
                let v = parse_flag_value(args, &mut i, "--pairs")?;
                pairs = v.parse().map_err(|_| format!("invalid --pairs '{v}'"))?;
            }
            "--seed" => {
                let v = parse_flag_value(args, &mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    cfg.validate()?;
    let pa0 = a0.ok_or("missing --a0")?;
    let pa1 = a1.ok_or("missing --a1")?;
    let pb0 = b0.ok_or("missing --b0")?;
    let pb1 = b1.ok_or("missing --b1")?;

    let na0 = ValueNet::from_file(&pa0, &cfg)?;
    let na1 = ValueNet::from_file(&pa1, &cfg)?;
    let nb0 = ValueNet::from_file(&pb0, &cfg)?;
    let nb1 = ValueNet::from_file(&pb1, &cfg)?;
    let sa0 = na0.inspect(&cfg)?;
    let sa1 = na1.inspect(&cfg)?;
    let sb0 = nb0.inspect(&cfg)?;
    let sb1 = nb1.inspect(&cfg)?;

    let cells = cfg.cells();
    let mut wins_a_t0 = 0usize;
    let mut wins_a_t1 = 0usize;
    let mut climb_wins = 0usize;
    let mut total_plies = 0u64;

    for idx in 0..pairs {
        let opening = GameState::generate_opening(cfg, seed, idx as u64);
        // Game 1: A = Team 0, B = Team 1
        let mut s1 = [
            SeatAgent::from_net(&na0, cells),
            SeatAgent::from_net(&nb0, cells),
            SeatAgent::from_net(&na1, cells),
            SeatAgent::from_net(&nb1, cells),
        ];
        let r1 = play_2v2_game(opening, &mut s1, seed + idx as u64 * 2 + 1, false);
        if r1.winner_team == 0 {
            wins_a_t0 += 1;
        }
        if r1.win_reason == WinReason::Climb {
            climb_wins += 1;
        }
        total_plies += r1.ply as u64;

        // Game 2: B = Team 0, A = Team 1
        let mut s2 = [
            SeatAgent::from_net(&nb0, cells),
            SeatAgent::from_net(&na0, cells),
            SeatAgent::from_net(&nb1, cells),
            SeatAgent::from_net(&na1, cells),
        ];
        let r2 = play_2v2_game(opening, &mut s2, seed + idx as u64 * 2 + 2, false);
        if r2.winner_team == 1 {
            wins_a_t1 += 1;
        }
        if r2.win_reason == WinReason::Climb {
            climb_wins += 1;
        }
        total_plies += r2.ply as u64;
    }

    let games = 2 * pairs;
    let wins_a = wins_a_t0 + wins_a_t1;
    let wins_b = games - wins_a;
    let (elo, lo, hi) = elo_delta_and_ci(wins_a, games);
    println!(
        "{{\n  \"config\": {{\"board_w\": {}, \"win_height\": {}, \"units_per_player\": {}, \"terrain\": \"{}\"}},\n  \"games\": {},\n  \"wins_team_a\": {},\n  \"wins_team_b\": {},\n  \"wins_a_as_t0\": {},\n  \"wins_a_as_t1\": {},\n  \"win_rate_a\": {:.6},\n  \"climb_win_rate\": {:.4},\n  \"avg_ply\": {:.2},\n  \"elo_delta_a_minus_b\": {:.2},\n  \"elo_delta_ci95\": [{:.2}, {:.2}],\n  \"team_a\": {{\"a0\": {}, \"a1\": {}, \"total_params\": {}, \"total_lzma_bytes\": {}}},\n  \"team_b\": {{\"b0\": {}, \"b1\": {}, \"total_params\": {}, \"total_lzma_bytes\": {}}}\n}}",
        cfg.board_w,
        cfg.win_height,
        cfg.units_per_player,
        cfg.terrain.name(),
        games,
        wins_a,
        wins_b,
        wins_a_t0,
        wins_a_t1,
        wins_a as f64 / games as f64,
        climb_wins as f64 / games as f64,
        total_plies as f64 / games as f64,
        elo,
        lo,
        hi,
        escape_json_str(&pa0),
        escape_json_str(&pa1),
        sa0.params + sa1.params,
        sa0.lzma_bytes + sa1.lzma_bytes,
        escape_json_str(&pb0),
        escape_json_str(&pb1),
        sb0.params + sb1.params,
        sb0.lzma_bytes + sb1.lzma_bytes
    );
    Ok(())
}

pub fn cmd_eval(args: &[String]) -> Result<(), String> {
    let mut cfg = BoardConfig::default();
    let mut p0_path: Option<String> = None;
    let mut p1_path: Option<String> = None;
    let mut pairs: usize = 30;
    let mut seed: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        if parse_cfg_flag(args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--weights-p0" => p0_path = Some(parse_flag_value(args, &mut i, "--weights-p0")?),
            "--weights-p1" => p1_path = Some(parse_flag_value(args, &mut i, "--weights-p1")?),
            "--pairs" => {
                let v = parse_flag_value(args, &mut i, "--pairs")?;
                pairs = v.parse().map_err(|_| format!("invalid --pairs '{v}'"))?;
            }
            "--seed" => {
                let v = parse_flag_value(args, &mut i, "--seed")?;
                seed = Some(v.parse().map_err(|_| format!("invalid --seed '{v}'"))?);
            }
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    cfg.validate()?;
    let seed = seed.ok_or("missing required --seed")?;
    let path0 = p0_path.ok_or("missing --weights-p0")?;
    let path1 = p1_path.ok_or("missing --weights-p1")?;
    let n0 = ValueNet::from_file(&path0, &cfg)?;
    let n1 = ValueNet::from_file(&path1, &cfg)?;
    let s0 = n0.inspect(&cfg)?;
    let s1 = n1.inspect(&cfg)?;
    let cells = cfg.cells();

    let bots = [
        BotKind::Random,
        BotKind::Greedy,
        BotKind::Tactical1,
        BotKind::Tactical2,
    ];
    let mut opp_json = String::new();
    let mut wrs = [0.0f64; 4];

    for (bidx, kind) in bots.iter().copied().enumerate() {
        let mut w_t0 = 0usize;
        let mut w_t1 = 0usize;
        let mut plies = 0u64;
        let bseed = seed + (bidx as u64 + 1) * 100_003;
        for idx in 0..pairs {
            let opening = GameState::generate_opening(cfg, bseed, idx as u64);
            let mut g1 = [
                SeatAgent::from_net(&n0, cells),
                SeatAgent::Bot(kind),
                SeatAgent::from_net(&n1, cells),
                SeatAgent::Bot(kind),
            ];
            let r1 = play_2v2_game(opening, &mut g1, bseed + idx as u64 * 2 + 1, false);
            if r1.winner_team == 0 {
                w_t0 += 1;
            }
            plies += r1.ply as u64;

            let mut g2 = [
                SeatAgent::Bot(kind),
                SeatAgent::from_net(&n0, cells),
                SeatAgent::Bot(kind),
                SeatAgent::from_net(&n1, cells),
            ];
            let r2 = play_2v2_game(opening, &mut g2, bseed + idx as u64 * 2 + 2, false);
            if r2.winner_team == 1 {
                w_t1 += 1;
            }
            plies += r2.ply as u64;
        }
        let gtot = 2 * pairs;
        let w = w_t0 + w_t1;
        let wr = w as f64 / gtot as f64;
        wrs[bidx] = wr;
        if bidx > 0 {
            opp_json.push_str(",\n");
        }
        opp_json.push_str(&format!(
            "    \"{}\": {{\"games\": {}, \"wins\": {}, \"wins_t0\": {}, \"wins_t1\": {}, \"win_rate\": {:.4}, \"avg_ply\": {:.1}}}",
            kind.name(),
            gtot,
            w,
            w_t0,
            w_t1,
            wr,
            plies as f64 / gtot as f64
        ));
    }

    // Perturbation audit on both partner nets
    let p0_pert = n0.perturbed(seed ^ 0xA5A5_1111, 0.5);
    let p1_pert = n1.perturbed(seed ^ 0x5A5A_2222, 0.5);
    let ppairs = pairs.min(15);
    let mut pw = 0usize;
    for idx in 0..ppairs {
        let opening = GameState::generate_opening(cfg, seed + 777_001, idx as u64);
        let mut g1 = [
            SeatAgent::from_net(&p0_pert, cells),
            SeatAgent::Bot(BotKind::Greedy),
            SeatAgent::from_net(&p1_pert, cells),
            SeatAgent::Bot(BotKind::Greedy),
        ];
        if play_2v2_game(opening, &mut g1, seed + idx as u64 * 2 + 1, false).winner_team == 0 {
            pw += 1;
        }
        let mut g2 = [
            SeatAgent::Bot(BotKind::Greedy),
            SeatAgent::from_net(&p0_pert, cells),
            SeatAgent::Bot(BotKind::Greedy),
            SeatAgent::from_net(&p1_pert, cells),
        ];
        if play_2v2_game(opening, &mut g2, seed + idx as u64 * 2 + 2, false).winner_team == 1 {
            pw += 1;
        }
    }
    let pert_wr_greedy = pw as f64 / (2 * ppairs) as f64;
    let drop_greedy = wrs[1] - pert_wr_greedy;
    let passed = s0.weight_std > 1e-6 && s1.weight_std > 1e-6 && drop_greedy >= 0.15;

    let score = 0.10 * wrs[0] + 0.20 * wrs[1] + 0.35 * wrs[2] + 0.35 * wrs[3];
    println!(
        "{{\n  \"config\": {{\"board_w\": {}, \"win_height\": {}, \"units_per_player\": {}, \"terrain\": \"{}\"}},\n  \"p0\": {{\"params\": {}, \"lzma_bytes\": {}, \"arch\": [{},{},{}]}},\n  \"p1\": {{\"params\": {}, \"lzma_bytes\": {}, \"arch\": [{},{},{}]}},\n  \"team_params\": {},\n  \"team_lzma_bytes\": {},\n  \"perturbation_drop_greedy\": {:.4},\n  \"perturbation_passed\": {},\n  \"strength_score\": {:.4},\n  \"opponents\": {{\n{}\n  }}\n}}",
        cfg.board_w,
        cfg.win_height,
        cfg.units_per_player,
        cfg.terrain.name(),
        s0.params,
        s0.lzma_bytes,
        s0.arch.c1,
        s0.arch.c2,
        s0.arch.hidden,
        s1.params,
        s1.lzma_bytes,
        s1.arch.c1,
        s1.arch.c2,
        s1.arch.hidden,
        s0.params + s1.params,
        s0.lzma_bytes + s1.lzma_bytes,
        drop_greedy,
        passed,
        score,
        opp_json
    );
    Ok(())
}

pub fn cmd_balance(args: &[String]) -> Result<(), String> {
    let mut pairs: usize = 25;
    let mut seed: u64 = 888_001;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pairs" => {
                let v = parse_flag_value(args, &mut i, "--pairs")?;
                pairs = v.parse().map_err(|_| format!("invalid --pairs '{v}'"))?;
            }
            "--seed" => {
                let v = parse_flag_value(args, &mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }

    let configs = [
        BoardConfig {
            board_w: 6,
            win_height: 4,
            cap_height: 5,
            units_per_player: 2,
            terrain: TerrainPreset::Pillars,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 1,
            terrain: TerrainPreset::Flat,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 1,
            terrain: TerrainPreset::Pillars,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 2,
            terrain: TerrainPreset::Flat,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 2,
            terrain: TerrainPreset::SteppedCenter,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 2,
            terrain: TerrainPreset::Pillars,
        },
        BoardConfig {
            board_w: 7,
            win_height: 5,
            cap_height: 6,
            units_per_player: 2,
            terrain: TerrainPreset::Ridges,
        },
    ];

    println!(
        "2v2 Parametric Balance Sweep ({pairs} pairs = {} games/matchup):",
        2 * pairs
    );
    for (ci, cfg) in configs.iter().copied().enumerate() {
        cfg.validate()?;
        // 1. Self-play Greedy vs Greedy -> measures first-team advantage, avg ply, climb vs trap %
        let mut t0_wins = 0usize;
        let mut climb = 0usize;
        let mut plies = 0u64;
        for idx in 0..(2 * pairs) {
            let op = GameState::generate_opening(cfg, seed + ci as u64 * 1000, idx as u64);
            let mut s = [
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Greedy),
            ];
            let r = play_2v2_game(op, &mut s, seed + idx as u64 + 1, false);
            if r.winner_team == 0 {
                t0_wins += 1;
            }
            if r.win_reason == WinReason::Climb {
                climb += 1;
            }
            plies += r.ply as u64;
        }
        let n = 2 * pairs;
        // 1b. Skilled self-play: Tactical1 vs Tactical1 -> true first-team bias
        let mut t0_tac = 0usize;
        for idx in 0..n {
            let op = GameState::generate_opening(cfg, seed + 25_000 + ci as u64 * 1000, idx as u64);
            let mut s = [
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Tactical1),
            ];
            let r = play_2v2_game(op, &mut s, seed + idx as u64 + 1, false);
            if r.winner_team == 0 {
                t0_tac += 1;
            }
        }
        // 2. Skill separation: Tactical1 vs Greedy (swapped)
        let mut tac_wins = 0usize;
        let mut tac_plies = 0u64;
        for idx in 0..pairs {
            let op = GameState::generate_opening(cfg, seed + 50_000 + ci as u64 * 1000, idx as u64);
            let mut s1 = [
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Greedy),
            ];
            let r1 = play_2v2_game(op, &mut s1, seed + idx as u64 * 2 + 1, false);
            if r1.winner_team == 0 {
                tac_wins += 1;
            }
            tac_plies += r1.ply as u64;

            let mut s2 = [
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Tactical1),
                SeatAgent::Bot(BotKind::Greedy),
                SeatAgent::Bot(BotKind::Tactical1),
            ];
            let r2 = play_2v2_game(op, &mut s2, seed + idx as u64 * 2 + 2, false);
            if r2.winner_team == 1 {
                tac_wins += 1;
            }
            tac_plies += r2.ply as u64;
        }
        println!(
            "  {}x{} h={} u={} {:<14} | T0_greedy={:>5.1}% | T0_tac1={:>5.1}% | avg_ply={:>5.1} | climb={:>5.1}% | tac1_vs_greedy={:>5.1}% (ply={:>4.1})",
            cfg.board_w,
            cfg.board_w,
            cfg.win_height,
            cfg.units_per_player,
            cfg.terrain.name(),
            t0_wins as f64 / n as f64 * 100.0,
            t0_tac as f64 / n as f64 * 100.0,
            plies as f64 / n as f64,
            climb as f64 / n as f64 * 100.0,
            tac_wins as f64 / n as f64 * 100.0,
            tac_plies as f64 / n as f64,
        );
    }
    Ok(())
}

fn state_to_json(gs: &GameState, ok: bool, err: Option<&str>) -> String {
    let w = gs.cfg.board_w;
    let k = gs.cfg.units_per_player;
    let mut heights_s = String::from("[");
    for r in 0..w {
        if r > 0 {
            heights_s.push(',');
        }
        heights_s.push('[');
        for c in 0..w {
            if c > 0 {
                heights_s.push(',');
            }
            heights_s.push_str(&gs.heights[r * w + c].to_string());
        }
        heights_s.push(']');
    }
    heights_s.push(']');

    let mut units_s = String::from("[");
    for seat in 0..NUM_SEATS {
        if seat > 0 {
            units_s.push(',');
        }
        units_s.push('[');
        for u in 0..k {
            if u > 0 {
                units_s.push(',');
            }
            let (ur, uc) = gs.cfg.cell_rc(gs.units[seat][u]);
            units_s.push_str(&format!("[{ur},{uc}]"));
        }
        units_s.push(']');
    }
    units_s.push(']');

    let mut legal = Vec::with_capacity(128);
    if gs.winner_team.is_none() {
        gs.legal_moves(&mut legal);
    }
    let mut legal_s = String::from("[");
    for (idx, mv) in legal.iter().enumerate() {
        if idx > 0 {
            legal_s.push(',');
        }
        let (dr, dc) = gs.cfg.cell_rc(mv.dest);
        if mv.build == NO_BUILD {
            legal_s.push_str(&format!("[{},{dr},{dc},-1,-1]", mv.unit_idx));
        } else {
            let (br, bc) = gs.cfg.cell_rc(mv.build);
            legal_s.push_str(&format!("[{},{dr},{dc},{br},{bc}]", mv.unit_idx));
        }
    }
    legal_s.push(']');

    let winner_s = match gs.winner_team {
        Some(t) => t.to_string(),
        None => "null".to_string(),
    };
    let reason_s = match gs.win_reason {
        Some(WinReason::Climb) => "\"climb\"",
        Some(WinReason::Immobilized) => "\"immobilized\"",
        None => "null",
    };
    let err_s = match err {
        Some(e) => escape_json_str(e),
        None => "null".to_string(),
    };

    format!(
        "{{\"ok\":{},\"error\":{},\"ply\":{},\"to_move\":{},\"team\":{},\"winner_team\":{},\"win_reason\":{},\"board_w\":{},\"win_height\":{},\"cap_height\":{},\"heights\":{},\"units\":{},\"legal_count\":{},\"legal_moves\":{},\"ascii\":{}}}",
        ok,
        err_s,
        gs.ply,
        gs.to_move,
        gs.to_move & 1,
        winner_s,
        reason_s,
        gs.cfg.board_w,
        gs.cfg.win_height,
        gs.cfg.cap_height,
        heights_s,
        units_s,
        legal.len(),
        legal_s,
        escape_json_str(&gs.format_ascii())
    )
}

/// Interactive line-oriented JSON referee for Direct 2v2 LLM play.
/// Commands on stdin: `step <unit_idx> <dest_r> <dest_c> <build_r> <build_c>` (use `-1 -1` for win move), `state`, `quit`.
pub fn cmd_repl(args: &[String]) -> Result<(), String> {
    let mut cfg = BoardConfig::default();
    let mut seed: u64 = 777_001;
    let mut opening_idx: u64 = 0;
    let mut i = 0;
    while i < args.len() {
        if parse_cfg_flag(args, &mut i, &mut cfg)? {
            i += 1;
            continue;
        }
        match args[i].as_str() {
            "--seed" => {
                let v = parse_flag_value(args, &mut i, "--seed")?;
                seed = v.parse().map_err(|_| format!("invalid --seed '{v}'"))?;
            }
            "--opening-idx" => {
                let v = parse_flag_value(args, &mut i, "--opening-idx")?;
                opening_idx = v
                    .parse()
                    .map_err(|_| format!("invalid --opening-idx '{v}'"))?;
            }
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    cfg.validate()?;
    let mut gs = GameState::generate_opening(cfg, seed, opening_idx);
    let mut out = io::stdout().lock();
    writeln!(out, "{}", state_to_json(&gs, true, None)).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.is_empty() {
            continue;
        }
        match parts[0] {
            "quit" => break,
            "state" => {
                writeln!(out, "{}", state_to_json(&gs, true, None)).map_err(|e| e.to_string())?;
            }
            "step" => {
                if parts.len() != 6 {
                    writeln!(
                        out,
                        "{}",
                        state_to_json(&gs, false, Some("expected: step u dr dc br bc"))
                    )
                    .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let parse_i = |s: &str| s.parse::<i32>().ok();
                let (Some(u), Some(dr), Some(dc), Some(br), Some(bc)) = (
                    parse_i(parts[1]),
                    parse_i(parts[2]),
                    parse_i(parts[3]),
                    parse_i(parts[4]),
                    parse_i(parts[5]),
                ) else {
                    writeln!(
                        out,
                        "{}",
                        state_to_json(&gs, false, Some("non-integer move coordinates"))
                    )
                    .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let w = gs.cfg.board_w as i32;
                if u < 0
                    || u >= gs.cfg.units_per_player as i32
                    || dr < 0
                    || dr >= w
                    || dc < 0
                    || dc >= w
                {
                    writeln!(
                        out,
                        "{}",
                        state_to_json(&gs, false, Some("unit or destination out of bounds"))
                    )
                    .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let build = if br == -1 && bc == -1 {
                    NO_BUILD
                } else if br >= 0 && br < w && bc >= 0 && bc < w {
                    gs.cfg.rc_cell(br as usize, bc as usize)
                } else {
                    writeln!(
                        out,
                        "{}",
                        state_to_json(&gs, false, Some("build coordinates out of bounds"))
                    )
                    .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let mv = Move {
                    unit_idx: u as u8,
                    dest: gs.cfg.rc_cell(dr as usize, dc as usize),
                    build,
                };
                match gs.step(mv) {
                    Ok(next) => {
                        gs = next;
                        writeln!(out, "{}", state_to_json(&gs, true, None))
                            .map_err(|e| e.to_string())?;
                    }
                    Err(e) => {
                        writeln!(out, "{}", state_to_json(&gs, false, Some(&e)))
                            .map_err(|e| e.to_string())?;
                    }
                }
            }
            other => {
                writeln!(
                    out,
                    "{}",
                    state_to_json(&gs, false, Some(&format!("unknown command '{other}'")))
                )
                .map_err(|e| e.to_string())?;
            }
        }
        out.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn practice_refuses_seeds_outside_its_range() {
        let err = |seed: &str| cmd_practice(&args(&["--seed", seed])).unwrap_err();
        assert!(err("99999").contains("missing"));
        assert!(err("100000").contains("practice seeds"));
        assert!(err("18446744073709551615").contains("practice seeds"));
    }

    #[test]
    fn eval_requires_an_explicit_seed() {
        assert_eq!(cmd_eval(&args(&[])).unwrap_err(), "missing required --seed");
    }
}
