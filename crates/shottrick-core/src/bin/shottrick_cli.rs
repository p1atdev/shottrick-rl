//! Interactive CLI for playing PGST manually and running single-thread SPS benchmarks.

use std::io::{self, Write};
use std::time::Instant;

use shottrick_core::{
    Action, FemmeTrick, GameConfig, GameState, NUM_ACTIONS, NUM_GLASSES, Outcome, PRESET_NAMES,
    Phase, RngState, TrickKind, action_mask, effective_abv_for_slot, effective_trick_level, reset,
    step_id,
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut preset: Option<String> = None;
    let mut config_path: Option<String> = None;
    let mut seed: u64 = 42;
    let mut bench_steps: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --preset requires a value");
                    std::process::exit(1);
                };
                preset = Some(val.clone());
                i += 1;
            }
            "--config" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --config requires a path");
                    std::process::exit(1);
                };
                config_path = Some(val.clone());
                i += 1;
            }
            "--seed" => {
                let Some(val) = args.get(i + 1) else {
                    eprintln!("Error: --seed requires an integer");
                    std::process::exit(1);
                };
                seed = val.parse().unwrap_or_else(|_| {
                    eprintln!("Error: invalid --seed value '{val}'");
                    std::process::exit(1);
                });
                i += 1;
            }
            "--bench" => {
                if let Some(next) = args.get(i + 1)
                    && !next.starts_with("--")
                {
                    let n = next.parse().unwrap_or_else(|_| {
                        eprintln!("Error: invalid --bench step count '{next}'");
                        std::process::exit(1);
                    });
                    bench_steps = Some(n);
                    i += 1;
                } else {
                    bench_steps = Some(1_000_000);
                }
            }
            "--help" | "-h" => {
                print_help();
                return;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                print_help();
                std::process::exit(1);
            }
        }
        i += 1;
    }

    let mut cfg = match (&config_path, &preset) {
        (Some(path), p) => GameConfig::from_file(path, p.as_deref()),
        (None, Some(p)) => GameConfig::preset(p),
        (None, None) => Ok(GameConfig::default()),
    }
    .unwrap_or_else(|e| {
        eprintln!("Config error: {e}");
        std::process::exit(1);
    });

    if let Some(target_steps) = bench_steps {
        run_bench(&cfg, seed, target_steps);
        return;
    }

    // For human interactive play, show every decision phase explicitly if desired.
    cfg.match_rules.auto_skip_trivial_phases = false;
    run_interactive(&cfg, seed);
}

fn print_help() {
    let presets = PRESET_NAMES.join("|");
    println!(
        "shottrick-cli — PUKEY GODDESS SHOT TRICK Engine CLI\n\
         Usage:\n\
         \tshottrick-cli [--preset {presets}] [--config path] [--seed N]\n\
         \tshottrick-cli --bench [NUM_STEPS] [--preset ...]\n"
    );
}

fn run_bench(cfg: &GameConfig, seed: u64, target_steps: usize) {
    let mut actor_rng = RngState::seed_from_u64(seed ^ 0x5555_AAAA);
    let mut ep = 0u64;
    let mut state = reset(cfg, seed);
    let mut wins = 0usize;
    let mut losses = 0usize;
    let mut draws = 0usize;
    let mut truncs = 0usize;
    let mut overkills = 0usize;

    let start = Instant::now();
    for _ in 0..target_steps {
        let mask = action_mask(&state, cfg);
        let mut legal = [0usize; NUM_ACTIONS];
        let mut n = 0usize;
        for (id, &ok) in mask.iter().enumerate() {
            if ok {
                legal[n] = id;
                n += 1;
            }
        }
        let act = legal[actor_rng.gen_range_usize(n)];
        let res = step_id(&mut state, cfg, act).expect("benchmark step failed");
        if res.terminated || res.truncated {
            if res.truncated {
                truncs += 1;
            } else {
                match res.outcome {
                    Outcome::Win => {
                        wins += 1;
                        if res.overkill {
                            overkills += 1;
                        }
                    }
                    Outcome::Loss => losses += 1,
                    Outcome::Draw => draws += 1,
                    Outcome::Ongoing => {}
                }
            }
            ep += 1;
            state = reset(cfg, seed.wrapping_add(ep));
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    let sps = (target_steps as f64) / elapsed;
    println!(
        "Benchmark: {target_steps} steps in {elapsed:.3}s => {sps:.0} steps/sec (single-thread)\n\
         Episodes: {ep} | Win: {wins} (OK: {overkills}) | Loss: {losses} | Draw: {draws} | Trunc: {truncs}"
    );
}

fn run_interactive(cfg: &GameConfig, seed: u64) {
    let mut state = reset(cfg, seed);
    println!("=== PUKEY GODDESS SHOT TRICK (shottrick-core CLI) ===");
    println!("Seed: {seed} | Enter action number or 'q' to quit.\n");

    let stdin = io::stdin();
    let mut line = String::new();

    while state.phase != Phase::Terminal {
        render_state(&state, cfg);
        let mask = action_mask(&state, cfg);
        let mut legal_ids = Vec::new();
        println!("Legal actions:");
        for (id, &ok) in mask.iter().enumerate() {
            if ok {
                let act = Action::from_id(id).unwrap();
                println!("  [{id:2}] {}", format_action(act, &state, cfg));
                legal_ids.push(id);
            }
        }

        print!("> ");
        io::stdout().flush().unwrap();
        line.clear();
        if stdin.read_line(&mut line).is_err() {
            break;
        }
        let trimmed = line.trim();
        if trimmed == "q" || trimmed == "quit" {
            println!("Bye!");
            return;
        }
        match trimmed.parse::<usize>() {
            Ok(id) if legal_ids.contains(&id) => {
                let res = step_id(&mut state, cfg, id).unwrap();
                println!(
                    "-> reward={:+.3}, coin_delta={:+}, phase={:?}\n",
                    res.reward, res.coin_delta, state.phase
                );
            }
            _ => println!("Invalid choice. Pick one of: {legal_ids:?}\n"),
        }
    }

    render_state(&state, cfg);
    println!(
        "=== MATCH FINISHED: {:?} (overkill={}) in {} turns / {} steps ===",
        state.outcome, state.overkill, state.turn, state.steps
    );
}

fn render_state(state: &GameState, cfg: &GameConfig) {
    if state.last_turn_summary.valid {
        let s = state.last_turn_summary;
        println!(
            "[Last Turn {}] Player drank {} (delta {:+}, kiss {:+}) | Femme drank {} (delta {:+}) | Bell={:?} LastCall={} BlessingPen={}",
            s.turn,
            s.player_glasses_count,
            s.player_delta,
            s.kiss_transfer,
            s.femme_glasses_count,
            s.femme_delta,
            s.bell_succeeded,
            s.last_call_saved_femme,
            s.femme_blessing_penalized
        );
    }
    if cfg.showdown.enabled {
        println!(
            "Showdown Round {}/{} | Candles: {} | Turn {} | Phase: {:?} | Coins: {} | FemmeCounter: {}/{}",
            state.round,
            cfg.showdown.total_rounds,
            state.lives,
            state.turn,
            state.phase,
            state.coins,
            state.femme_drink_counter,
            cfg.femme.drinks_per_trick
        );
    } else {
        println!(
            "Turn {} | Phase: {:?} | Coins: {} | FemmeCounter: {}/{}",
            state.turn,
            state.phase,
            state.coins,
            state.femme_drink_counter,
            cfg.femme.drinks_per_trick
        );
    }
    println!(
        "  Player: {:3}/{:3} | Femme: {:3}/{:3} (OK >= {})",
        state.player_intox,
        state.player_limit,
        state.femme_intox,
        state.femme_limit,
        state.femme_limit + cfg.match_rules.overkill_margin
    );

    if !state.proposed_femme_tricks.is_empty() {
        let names: Vec<_> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| state.proposed_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        println!(
            "  Proposed Femme Tricks: {:?} (restricted={:?})",
            names, state.restricted_trick
        );
    }
    if !state.active_femme_tricks.is_empty() {
        let names: Vec<_> = FemmeTrick::ALL
            .iter()
            .filter(|&&ft| state.active_femme_tricks.contains(ft))
            .map(|ft| ft.name())
            .collect();
        println!(
            "  Active Femme Tricks:   {:?} (restricted={:?}, astaquila_abv={})",
            names, state.restricted_trick, state.astaquila_abv
        );
    }

    let obs_phase = state.observable_phase();
    if !matches!(
        obs_phase,
        Phase::FemmeTrickDecision | Phase::RoundTransition | Phase::Terminal
    ) {
        println!(
            "  Offered Bottles: {:?}",
            state.offered_bottles.map(|b| b.name())
        );
    }
    if matches!(
        obs_phase,
        Phase::TrickPhase | Phase::PickOneGlass | Phase::PickTwoGlasses | Phase::SmashGlass
    ) {
        print!("  Glasses: ");
        for g in 0..NUM_GLASSES {
            let slot = state.glasses[g];
            if slot.current_revealed {
                let abv = effective_abv_for_slot(
                    slot.current_bottle,
                    slot.blessing_mult,
                    slot.rule_mult_applies,
                    state,
                    cfg,
                );
                print!(
                    "[G{}: {} (x{}, eff {:+})] ",
                    g,
                    slot.current_bottle.name(),
                    slot.blessing_mult,
                    abv
                );
            } else {
                print!("[G{}: ??? (x{})] ", g, slot.blessing_mult);
            }
        }
        println!();
    }

    print!(
        "  Hand ({}/{}): ",
        state.total_hand(),
        cfg.match_rules.max_hand_size
    );
    for t in TrickKind::ALL {
        let c = state.active_hand[t.index()];
        if c > 0 {
            let lv = effective_trick_level(state, cfg, t);
            print!("{}x{}(Lv{}) ", t.name(), c, lv);
        }
    }
    if state.total_livers() > 0 {
        print!(
            "DevilLiverx{}(-{}) ",
            state.total_livers(),
            state.liver_current_reduce(cfg)
        );
    }
    if state.total_bad_buzz() > 0 {
        print!(
            "BadBuzzx{}(+{}) ",
            state.total_bad_buzz(),
            state.bad_buzz_current_add(cfg)
        );
    }
    println!();
}

fn format_action(act: Action, state: &GameState, cfg: &GameConfig) -> String {
    match act {
        Action::ChangeFemmeTrick => {
            format!(
                "ChangeFemmeTrick (cost {} coins)",
                cfg.economy.femme_trick_change_cost
            )
        }
        Action::ChangeBottles => {
            format!(
                "ChangeBottles (cost {} coins)",
                state.current_bottle_change_cost(cfg)
            )
        }
        Action::PickTwoGlasses(p) => {
            let (a, b, _) = Action::two_glass_pair(p);
            format!("PickTwoGlasses(G{a} + G{b})")
        }
        _ => format!("{act:?}"),
    }
}
