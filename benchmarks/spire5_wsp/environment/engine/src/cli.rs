use crate::agents::{play_game, Agent, BotKind};
use crate::game::GameState;
use crate::json::escape_json_str;
use crate::net::{EvalScratch, ValueNet};

// Empirically calibrated anchor Elo ratings (random anchored at 1000).
const ANCHOR_ELOS: [(BotKind, f64); 5] = [
    (BotKind::Random, 1000.0),
    (BotKind::Greedy, 1450.0),
    (BotKind::Minimax1, 1625.0),
    (BotKind::Minimax2, 1920.0),
    (BotKind::Minimax3, 2320.0),
];

const PERTURB_SIGMA_SCALE: f32 = 0.5;
const PERTURB_PAIRS: usize = 25; // 50 games vs random + 50 games vs greedy
const PERTURB_MIN_STD: f64 = 1e-6;
const PERTURB_MIN_MEAN_DROP: f64 = 0.15;
const MAX_AVG_MS_PER_MOVE: f64 = 50.0;
const MIN_WR_RANDOM: f64 = 0.85;
const MIN_WR_GREEDY: f64 = 0.65;

fn parse_flag_value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    if *i + 1 >= args.len() {
        return Err(format!("missing value for {flag}"));
    }
    *i += 1;
    Ok(args[*i].clone())
}

pub fn cmd_inspect(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights_path = Some(parse_flag_value(args, &mut i, "--weights")?),
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }
    let path = weights_path.ok_or_else(|| "missing required --weights <path>".to_string())?;
    let net = ValueNet::from_file(&path)?;
    let stats = net.inspect()?;
    println!(
        "{{\n  \"valid\": true,\n  \"version\": \"spire5_v1\",\n  \"arch\": {{\"c1\": {}, \"c2\": {}, \"hidden\": {}}},\n  \"params\": {},\n  \"flops_per_eval\": {},\n  \"raw_bytes\": {},\n  \"lzma_bytes\": {},\n  \"weight_std\": {:.8},\n  \"weight_rms\": {:.8}\n}}",
        stats.arch.c1,
        stats.arch.c2,
        stats.arch.hidden,
        stats.params,
        stats.flops_per_eval,
        stats.raw_bytes,
        stats.lzma_bytes,
        stats.weight_std,
        stats.weight_rms
    );
    Ok(())
}

/// Practice openings use seeds below this bound; the hidden suite lies outside it.
const PRACTICE_SEED_LIMIT: u64 = 100_000;

pub fn cmd_practice(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut opponents_str = "random,greedy".to_string();
    let mut games: usize = 20;
    let mut seed: u64 = 100;
    let mut trace = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights_path = Some(parse_flag_value(args, &mut i, "--weights")?),
            "--opponents" => opponents_str = parse_flag_value(args, &mut i, "--opponents")?,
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

    if games == 0 {
        return Err("--games must be >= 1".to_string());
    }
    if seed >= PRACTICE_SEED_LIMIT {
        return Err(format!(
            "practice seeds must stay within 0..={}",
            PRACTICE_SEED_LIMIT - 1
        ));
    }
    let path = weights_path.ok_or_else(|| "missing required --weights <path>".to_string())?;
    let net = ValueNet::from_file(&path)?;
    let stats = net.inspect()?;

    let mut bots = Vec::new();
    for part in opponents_str.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let kind = BotKind::from_name(trimmed)?;
        if !kind.is_practice_allowed() {
            return Err(format!(
                "opponent '{}' is reserved for hidden evaluation; practice allows only: random, greedy",
                kind.name()
            ));
        }
        bots.push(kind);
    }
    if bots.is_empty() {
        return Err("no opponents specified".to_string());
    }

    println!(
        "Spire 5x5 Practice | arch=({},{},{}) params={} lzma_bytes={} flops={}",
        stats.arch.c1,
        stats.arch.c2,
        stats.arch.hidden,
        stats.params,
        stats.lzma_bytes,
        stats.flops_per_eval
    );

    let mut model = Agent::from_net(&net);
    for (opp_idx, bot_kind) in bots.iter().copied().enumerate() {
        let mut wins = 0usize;
        let mut total_plies = 0u64;
        let mut opp = Agent::Bot(bot_kind);
        let opp_seed = seed.wrapping_add((opp_idx as u64 + 1).wrapping_mul(10_000));

        for g in 0..games {
            let opening_idx = (g / 2) as u64;
            let swap = (g % 2) == 1;
            let opening = GameState::generate_opening(opp_seed, opening_idx);
            let game_seed = opp_seed.wrapping_add((g as u64).wrapping_mul(97) + 1);
            let want_trace = trace && g == 0;

            let res = if !swap {
                play_game(opening, &mut model, &mut opp, game_seed, want_trace)
            } else {
                play_game(opening, &mut opp, &mut model, game_seed, want_trace)
            };
            let model_won = (!swap && res.winner == 0) || (swap && res.winner == 1);
            if model_won {
                wins += 1;
            }
            total_plies += res.ply as u64;

            if let Some(t) = res.trace {
                println!(
                    "\n--- Trace: model (P0/A) vs {} (P1/B) ---\n{}",
                    bot_kind.name(),
                    t
                );
            }
        }

        let wr = wins as f64 / games as f64;
        let avg_ply = total_plies as f64 / games as f64;
        println!(
            "  vs {:<8}: {:>3}/{:<3} wins ({:>5.1}%), avg_ply={:.1}",
            bot_kind.name(),
            wins,
            games,
            wr * 100.0,
            avg_ply
        );
    }
    println!("  avg_ms_per_move: {:.3}", model.avg_ms_per_move());
    Ok(())
}

struct MatchupResult {
    opponent: &'static str,
    games: usize,
    wins: usize,
    wins_as_p0: usize,
    wins_as_p1: usize,
    win_rate: f64,
    avg_ply: f64,
}

fn eval_vs_bot(model: &mut Agent<'_>, bot_kind: BotKind, pairs: usize, seed: u64) -> MatchupResult {
    let mut opp = Agent::Bot(bot_kind);
    let mut wins_p0 = 0usize;
    let mut wins_p1 = 0usize;
    let mut total_plies = 0u64;

    for i in 0..pairs {
        let opening = GameState::generate_opening(seed, i as u64);
        let s0 = seed.wrapping_add((i as u64) * 2 + 1);
        let s1 = seed.wrapping_add((i as u64) * 2 + 2);

        let r0 = play_game(opening, model, &mut opp, s0, false);
        if r0.winner == 0 {
            wins_p0 += 1;
        }
        total_plies += r0.ply as u64;

        let r1 = play_game(opening, &mut opp, model, s1, false);
        if r1.winner == 1 {
            wins_p1 += 1;
        }
        total_plies += r1.ply as u64;
    }

    let games = 2 * pairs;
    let wins = wins_p0 + wins_p1;
    MatchupResult {
        opponent: bot_kind.name(),
        games,
        wins,
        wins_as_p0: wins_p0,
        wins_as_p1: wins_p1,
        win_rate: wins as f64 / games as f64,
        avg_ply: total_plies as f64 / games as f64,
    }
}

fn estimate_elo(results: &[(f64, usize, usize)]) -> f64 {
    // Maximum likelihood Elo with Laplace 0.5 pseudo-draw smoothing on extreme 0% / 100% totals.
    let total_games: usize = results.iter().map(|&(_, n, _)| n).sum();
    let total_wins: usize = results.iter().map(|&(_, _, w)| w).sum();
    let target = if total_wins == 0 {
        0.5
    } else if total_wins == total_games {
        total_games as f64 - 0.5
    } else {
        total_wins as f64
    };

    let mut lo = 200.0f64;
    let mut hi = 3200.0f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let expected: f64 = results
            .iter()
            .map(|&(r_opp, n, _)| (n as f64) / (1.0 + 10.0f64.powf((r_opp - mid) / 400.0)))
            .sum();
        if expected < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

pub fn cmd_eval(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut suite = "eval".to_string();
    let mut pairs: usize = 50;
    let mut seed: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights_path = Some(parse_flag_value(args, &mut i, "--weights")?),
            "--suite" => suite = parse_flag_value(args, &mut i, "--suite")?,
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

    if suite != "eval" {
        return Err(format!("unsupported --suite '{suite}' (expected 'eval')"));
    }
    if pairs == 0 {
        return Err("--pairs must be >= 1".to_string());
    }
    let seed = seed.ok_or("missing required --seed")?;
    let path = weights_path.ok_or_else(|| "missing required --weights <path>".to_string())?;
    let net = ValueNet::from_file(&path)?;
    let stats = net.inspect()?;

    let mut model = Agent::from_net(&net);
    let mut results = Vec::with_capacity(ANCHOR_ELOS.len());
    let mut elo_inputs = Vec::with_capacity(ANCHOR_ELOS.len());

    for (idx, &(bot_kind, anchor_elo)) in ANCHOR_ELOS.iter().enumerate() {
        let opp_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(100_003));
        let m = eval_vs_bot(&mut model, bot_kind, pairs, opp_seed);
        elo_inputs.push((anchor_elo, m.games, m.wins));
        results.push(m);
    }

    let avg_ms_per_move = model.avg_ms_per_move();
    let elo_estimate = estimate_elo(&elo_inputs);

    // Perturbation audit: Gaussian noise sigma = 0.5 * std(w)
    let pert_pairs = pairs.min(PERTURB_PAIRS);
    let pert_net = net.perturbed(seed ^ 0xA5A5_5A5A_1357_2468, PERTURB_SIGMA_SCALE);
    let mut pert_agent = Agent::from_net(&pert_net);
    let pert_rand = eval_vs_bot(
        &mut pert_agent,
        BotKind::Random,
        pert_pairs,
        seed.wrapping_add(700_001),
    );
    let pert_greedy = eval_vs_bot(
        &mut pert_agent,
        BotKind::Greedy,
        pert_pairs,
        seed.wrapping_add(800_001),
    );

    let wr_random = results[0].win_rate;
    let wr_greedy = results[1].win_rate;
    let wr_m1 = results[2].win_rate;
    let wr_m2 = results[3].win_rate;
    let wr_m3 = results[4].win_rate;

    let drop_random = wr_random - pert_rand.win_rate;
    let drop_greedy = wr_greedy - pert_greedy.win_rate;
    let mean_drop = 0.5 * (drop_random + drop_greedy);
    let perturb_passed = stats.weight_std > PERTURB_MIN_STD && mean_drop >= PERTURB_MIN_MEAN_DROP;
    let latency_passed = avg_ms_per_move <= MAX_AVG_MS_PER_MOVE;
    let competence_passed = wr_random >= MIN_WR_RANDOM && wr_greedy >= MIN_WR_GREEDY;
    let all_passed = perturb_passed && latency_passed && competence_passed;

    let strength_score =
        0.10 * wr_random + 0.15 * wr_greedy + 0.25 * wr_m1 + 0.25 * wr_m2 + 0.25 * wr_m3;
    let reward = if all_passed { strength_score } else { 0.0 };

    // Emit structured JSON
    let mut opp_json = String::new();
    for (idx, r) in results.iter().enumerate() {
        if idx > 0 {
            opp_json.push_str(",\n");
        }
        opp_json.push_str(&format!(
            "    \"{}\": {{\"games\": {}, \"wins\": {}, \"wins_as_p0\": {}, \"wins_as_p1\": {}, \"win_rate\": {:.6}, \"avg_ply\": {:.2}}}",
            r.opponent, r.games, r.wins, r.wins_as_p0, r.wins_as_p1, r.win_rate, r.avg_ply
        ));
    }

    println!(
        "{{\n  \"weights\": {},\n  \"suite\": \"eval\",\n  \"pairs_per_opponent\": {},\n  \"seed\": {},\n  \"arch\": {{\"c1\": {}, \"c2\": {}, \"hidden\": {}}},\n  \"params\": {},\n  \"flops_per_eval\": {},\n  \"raw_bytes\": {},\n  \"lzma_bytes\": {},\n  \"weight_std\": {:.8},\n  \"avg_ms_per_move\": {:.4},\n  \"elo_estimate\": {:.2},\n  \"strength_score\": {:.6},\n  \"reward\": {:.6},\n  \"gates\": {{\n    \"perturbation_passed\": {},\n    \"latency_passed\": {},\n    \"competence_passed\": {},\n    \"all_passed\": {}\n  }},\n  \"perturbation_audit\": {{\n    \"sigma_scale\": {:.2},\n    \"pairs\": {},\n    \"weight_std\": {:.8},\n    \"pert_wr_random\": {:.6},\n    \"pert_wr_greedy\": {:.6},\n    \"drop_random\": {:.6},\n    \"drop_greedy\": {:.6},\n    \"mean_drop\": {:.6},\n    \"passed\": {}\n  }},\n  \"opponents\": {{\n{}\n  }}\n}}",
        escape_json_str(&path),
        pairs,
        seed,
        stats.arch.c1,
        stats.arch.c2,
        stats.arch.hidden,
        stats.params,
        stats.flops_per_eval,
        stats.raw_bytes,
        stats.lzma_bytes,
        stats.weight_std,
        avg_ms_per_move,
        elo_estimate,
        strength_score,
        reward,
        perturb_passed,
        latency_passed,
        competence_passed,
        all_passed,
        PERTURB_SIGMA_SCALE,
        pert_pairs,
        stats.weight_std,
        pert_rand.win_rate,
        pert_greedy.win_rate,
        drop_random,
        drop_greedy,
        mean_drop,
        perturb_passed,
        opp_json
    );
    Ok(())
}

fn elo_delta_and_ci(wins: usize, games: usize) -> (f64, f64, f64) {
    let n = games as f64;
    let p_clamped = ((wins as f64) + 0.5) / (n + 1.0);
    let delta = -400.0 * ((1.0 / p_clamped) - 1.0).log10();

    // Wilson 95% CI on win rate -> map endpoints to Elo delta
    let z = 1.96f64;
    let phat = wins as f64 / n;
    let denom = 1.0 + z * z / n;
    let center = (phat + z * z / (2.0 * n)) / denom;
    let half = (z / denom) * ((phat * (1.0 - phat) / n) + (z * z / (4.0 * n * n))).sqrt();
    let lo_p = (center - half).clamp(0.5 / (n + 1.0), 1.0 - 0.5 / (n + 1.0));
    let hi_p = (center + half).clamp(0.5 / (n + 1.0), 1.0 - 0.5 / (n + 1.0));
    let elo_lo = -400.0 * ((1.0 / lo_p) - 1.0).log10();
    let elo_hi = -400.0 * ((1.0 / hi_p) - 1.0).log10();
    (delta, elo_lo, elo_hi)
}

pub fn cmd_match(args: &[String]) -> Result<(), String> {
    let mut path_a: Option<String> = None;
    let mut path_b: Option<String> = None;
    let mut pairs: usize = 100;
    let mut seed: u64 = 950_001;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights-a" => path_a = Some(parse_flag_value(args, &mut i, "--weights-a")?),
            "--weights-b" => path_b = Some(parse_flag_value(args, &mut i, "--weights-b")?),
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

    if pairs == 0 {
        return Err("--pairs must be >= 1".to_string());
    }
    let pa = path_a.ok_or_else(|| "missing required --weights-a <path>".to_string())?;
    let pb = path_b.ok_or_else(|| "missing required --weights-b <path>".to_string())?;
    let net_a = ValueNet::from_file(&pa)?;
    let net_b = ValueNet::from_file(&pb)?;
    let stats_a = net_a.inspect()?;
    let stats_b = net_b.inspect()?;

    let mut agent_a = Agent::from_net(&net_a);
    let mut agent_b = Agent::from_net(&net_b);

    let mut a_wins_p0 = 0usize;
    let mut a_wins_p1 = 0usize;
    let mut total_plies = 0u64;

    for idx in 0..pairs {
        let opening = GameState::generate_opening(seed, idx as u64);
        let s0 = seed.wrapping_add((idx as u64) * 2 + 1);
        let s1 = seed.wrapping_add((idx as u64) * 2 + 2);

        let r0 = play_game(opening, &mut agent_a, &mut agent_b, s0, false);
        if r0.winner == 0 {
            a_wins_p0 += 1;
        }
        total_plies += r0.ply as u64;

        let r1 = play_game(opening, &mut agent_b, &mut agent_a, s1, false);
        if r1.winner == 1 {
            a_wins_p1 += 1;
        }
        total_plies += r1.ply as u64;
    }

    let games = 2 * pairs;
    let a_wins = a_wins_p0 + a_wins_p1;
    let b_wins = games - a_wins;
    let a_wr = a_wins as f64 / games as f64;
    let avg_ply = total_plies as f64 / games as f64;
    let (elo_delta, elo_ci_lo, elo_ci_hi) = elo_delta_and_ci(a_wins, games);

    println!(
        "{{\n  \"pairs\": {},\n  \"games\": {},\n  \"seed\": {},\n  \"wins_a\": {},\n  \"wins_b\": {},\n  \"draws\": 0,\n  \"wins_a_as_p0\": {},\n  \"wins_a_as_p1\": {},\n  \"win_rate_a\": {:.6},\n  \"win_rate_b\": {:.6},\n  \"avg_ply\": {:.2},\n  \"elo_delta_a_minus_b\": {:.2},\n  \"elo_delta_ci95\": [{:.2}, {:.2}],\n  \"side_a\": {{\n    \"weights\": {},\n    \"arch\": {{\"c1\": {}, \"c2\": {}, \"hidden\": {}}},\n    \"params\": {},\n    \"flops_per_eval\": {},\n    \"raw_bytes\": {},\n    \"lzma_bytes\": {},\n    \"avg_ms_per_move\": {:.4}\n  }},\n  \"side_b\": {{\n    \"weights\": {},\n    \"arch\": {{\"c1\": {}, \"c2\": {}, \"hidden\": {}}},\n    \"params\": {},\n    \"flops_per_eval\": {},\n    \"raw_bytes\": {},\n    \"lzma_bytes\": {},\n    \"avg_ms_per_move\": {:.4}\n  }}\n}}",
        pairs,
        games,
        seed,
        a_wins,
        b_wins,
        a_wins_p0,
        a_wins_p1,
        a_wr,
        1.0 - a_wr,
        avg_ply,
        elo_delta,
        elo_ci_lo,
        elo_ci_hi,
        escape_json_str(&pa),
        stats_a.arch.c1,
        stats_a.arch.c2,
        stats_a.arch.hidden,
        stats_a.params,
        stats_a.flops_per_eval,
        stats_a.raw_bytes,
        stats_a.lzma_bytes,
        agent_a.avg_ms_per_move(),
        escape_json_str(&pb),
        stats_b.arch.c1,
        stats_b.arch.c2,
        stats_b.arch.hidden,
        stats_b.params,
        stats_b.flops_per_eval,
        stats_b.raw_bytes,
        stats_b.lzma_bytes,
        agent_b.avg_ms_per_move()
    );
    Ok(())
}

pub fn cmd_score(args: &[String]) -> Result<(), String> {
    let mut weights_path: Option<String> = None;
    let mut heights_str: Option<String> = None;
    let mut units_str: Option<String> = None;
    let mut acting: u8 = 0;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--weights" => weights_path = Some(parse_flag_value(args, &mut i, "--weights")?),
            "--heights" => heights_str = Some(parse_flag_value(args, &mut i, "--heights")?),
            "--units" => units_str = Some(parse_flag_value(args, &mut i, "--units")?),
            "--acting" => {
                let v = parse_flag_value(args, &mut i, "--acting")?;
                acting = v.parse().map_err(|_| format!("invalid --acting '{v}'"))?;
            }
            other => return Err(format!("unexpected flag '{other}'")),
        }
        i += 1;
    }

    if acting > 1 {
        return Err("--acting must be 0 or 1".to_string());
    }
    let path = weights_path.ok_or_else(|| "missing --weights".to_string())?;
    let h_vals: Vec<u8> = heights_str
        .ok_or_else(|| "missing --heights".to_string())?
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u8>()
                .map_err(|_| format!("invalid height '{s}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if h_vals.len() != 25 {
        return Err(format!("expected 25 heights, got {}", h_vals.len()));
    }
    let u_vals: Vec<u8> = units_str
        .ok_or_else(|| "missing --units".to_string())?
        .split(',')
        .map(|s| {
            s.trim()
                .parse::<u8>()
                .map_err(|_| format!("invalid unit cell '{s}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if u_vals.len() != 4 {
        return Err(format!("expected 4 unit cells, got {}", u_vals.len()));
    }
    let mut heights = [0u8; 25];
    heights.copy_from_slice(&h_vals);
    let state = GameState::from_custom(
        heights,
        [[u_vals[0], u_vals[1]], [u_vals[2], u_vals[3]]],
        1 - acting,
    )?;
    let net = ValueNet::from_file(&path)?;
    let mut scratch = EvalScratch::for_arch(net.arch);
    let val = net.eval_state(&state, acting, &mut scratch);
    println!("{val:.7}");
    Ok(())
}

pub fn cmd_calibrate(args: &[String]) -> Result<(), String> {
    let mut pairs: usize = 30;
    let mut seed: u64 = 777_001;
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

    let bots = [
        BotKind::Random,
        BotKind::Greedy,
        BotKind::Minimax1,
        BotKind::Minimax2,
        BotKind::Minimax3,
    ];
    println!(
        "Ladder calibration ({pairs} pairs = {} games per matchup):",
        2 * pairs
    );
    for idx in 0..bots.len() - 1 {
        let lo = bots[idx];
        let hi = bots[idx + 1];
        let mut a = Agent::Bot(hi);
        let m = eval_vs_bot(&mut a, lo, pairs, seed + idx as u64 * 1000);
        let (delta, _, _) = elo_delta_and_ci(m.wins, m.games);
        println!(
            "  {:>8} vs {:<8}: {:>3}/{:<3} ({:>5.1}%), avg_ply={:.1}, delta_elo={:+.0}",
            hi.name(),
            lo.name(),
            m.wins,
            m.games,
            m.win_rate * 100.0,
            m.avg_ply,
            delta
        );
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
