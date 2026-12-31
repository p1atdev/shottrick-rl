//! Configuration structs and TOML/preset loading for PGST.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::types::{BottleKind, NUM_BASE_BOTTLES, NUM_TRICKS, TrickKind};

fn default_true() -> bool {
    true
}

fn default_one() -> i32 {
    1
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FemmeAiMode {
    UniformRandom,
    #[serde(alias = "heuristic")]
    PublicHeuristic,
    Omniscient,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MatchRulesConfig {
    pub player_limit: i32,
    pub femme_limit: i32,
    #[serde(default)]
    pub player_limit_min: i32,
    #[serde(default)]
    pub player_limit_max: i32,
    #[serde(default)]
    pub femme_limit_min: i32,
    #[serde(default)]
    pub femme_limit_max: i32,
    #[serde(default)]
    pub femme_limit_log_uniform: bool,
    pub initial_coins: i32,
    pub max_coins: i32,
    pub initial_hand_size: u8,
    pub max_hand_size: u8,
    pub max_turns: u16,
    pub max_steps_per_episode: u16,
    pub max_tricks_per_turn: u8,
    pub overkill_margin: i32,
    pub last_call_reset_margin: i32,
    pub femme_blessing_limit_penalty: i32,
    pub femme_blessing_breakthrough_exempt: bool,
    pub femme_lethal_before_blessing_penalty: bool,
    pub max_glass_abv: i32,
    pub clamp_intox_zero: bool,
    pub clamp_liver_drink_zero: bool,
    pub cap_abv_after_rule_mult: bool,
    #[serde(default = "default_true")]
    pub rule_mult_only_initial_glasses: bool,
    pub can_discard_bad_buzz: bool,
    pub water_blessable: bool,
    #[serde(default = "default_true")]
    pub blessing_reveals_glass: bool,
    pub two_hand_halve_round_up: bool,
    pub decree_affects_pukey_kiss: bool,
    pub bad_buzz_affects_water: bool,
    pub bell_resolve_before_pick: bool,
    pub heaven_hell_reveals_original: bool,
    pub heaven_hell_resets_blessing: bool,
    pub brain_fog_affects_pukey_kiss: bool,
    pub pukey_kiss_wipe_after_draw: bool,
    pub pukey_kiss_clears_passives: bool,
    #[serde(default = "default_true")]
    pub pukey_kiss_ends_trick_phase: bool,
    pub resetting_shot_requires_other_card: bool,
    pub auto_skip_trivial_phases: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FemmeConfig {
    pub tricks_enabled: bool,
    pub drinks_per_trick: u8,
    pub max_active_tricks: u8,
    pub ai_mode: FemmeAiMode,
    pub chaser_guaranteed_one: bool,
    pub spirytus_guaranteed_one: bool,
    pub astaquila_guaranteed_one: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EconomyConfig {
    pub free_bottle_changes_per_match: u8,
    #[serde(default = "default_true")]
    pub free_bottle_changes_reset_each_turn: bool,
    pub bottle_change_cost: i32,
    pub bottle_change_cost_step: i32,
    pub femme_trick_change_cost: i32,
    pub max_changes_per_phase: u8,
    pub trick_tax_cost: i32,
    pub win_coin_reward: i32,
    pub draw_coin_reward: i32,
    pub overkill_coin_reward: i32,
    pub discard_coin_reward: i32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DrinksConfig {
    pub hellquila: i32,
    pub belphemide: i32,
    pub sata_vodka: i32,
    pub mamontlow: i32,
    pub belzebabon: i32,
    pub luciferbuxan: i32,
    pub leviavitt: i32,
    pub asmolet: i32,
    pub water: i32,
    pub hell_spirytus: i32,
    #[serde(default = "default_one")]
    pub hellmoth: i32,
    pub drink_weights: [f32; NUM_BASE_BOTTLES],
    pub allow_duplicate_bottles: bool,
    pub hell_spirytus_draws_card: bool,
}

impl DrinksConfig {
    #[inline]
    pub(crate) fn base_abv(&self, bottle: BottleKind) -> i32 {
        match bottle {
            BottleKind::Hellquila => self.hellquila,
            BottleKind::Belphemide => self.belphemide,
            BottleKind::SataVodka => self.sata_vodka,
            BottleKind::Mamontlow => self.mamontlow,
            BottleKind::Belzebabon => self.belzebabon,
            BottleKind::Luciferbuxan => self.luciferbuxan,
            BottleKind::Leviavitt => self.leviavitt,
            BottleKind::Asmolet => self.asmolet,
            BottleKind::Water => self.water,
            BottleKind::HellSpirytus => self.hell_spirytus,
            BottleKind::Hellmoth => self.hellmoth,
            BottleKind::Astaquila => 0, // Dynamic snapshot used from GameState::astaquila_abv via engine::base_abv_for
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TricksConfig {
    pub unlocked_max_levels: [u8; NUM_TRICKS],
    pub check_req: [i32; 4],
    pub two_hand_req: [i32; 4],
    pub cool_off_req: [i32; 4],
    pub blessing_req: [i32; 4],
    pub bell_req: [i32; 4],
    pub breakthrough_req: [i32; 4],
    pub doping_req: [i32; 4],
    pub heaven_hell_req: [i32; 4],
    pub resetting_req: [i32; 4],
    pub pukey_kiss_limit_offset: [i32; 4],

    pub check_extra_reveal_prob: [f32; 4],
    pub two_hand_halve_prob: [f32; 4],
    pub cool_off_intox_reduce: [i32; 4],
    pub cool_off_limit_reduce: [i32; 4],
    pub blessing_multiplier: [u8; 4],
    pub bell_success_prob: [f32; 4],
    pub breakthrough_check_prob: [f32; 4],
    pub breakthrough_check_count: [u8; 4],
    pub doping_liver_reduce: [i32; 4],
    pub doping_liver_turns: u8,
    pub heaven_hell_skill_prob: [f32; 4],
    pub pukey_kiss_kept_checks: [u8; 4],
    pub resetting_check_prob: [f32; 4],
    pub bad_buzz_delta: i32,
    pub bad_buzz_turns: u8,
    pub brain_fog_req_add: i32,
}

impl TricksConfig {
    #[inline]
    pub fn req_for_level(&self, trick: TrickKind, lv_idx: usize, player_limit: i32) -> i32 {
        match trick {
            TrickKind::Check => self.check_req[lv_idx],
            TrickKind::TwoHand => self.two_hand_req[lv_idx],
            TrickKind::CoolOff => self.cool_off_req[lv_idx],
            TrickKind::Blessing => self.blessing_req[lv_idx],
            TrickKind::BellOfConfusion => self.bell_req[lv_idx],
            TrickKind::Breakthrough => self.breakthrough_req[lv_idx],
            TrickKind::Doping => self.doping_req[lv_idx],
            TrickKind::HeavenHell => self.heaven_hell_req[lv_idx],
            TrickKind::PukeyKiss => (player_limit - self.pukey_kiss_limit_offset[lv_idx]).max(1),
            TrickKind::ResettingShot => self.resetting_req[lv_idx],
        }
    }

    #[inline]
    pub fn has_any_unlocked(&self) -> bool {
        self.unlocked_max_levels.iter().any(|&lv| lv > 0)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RewardsConfig {
    pub win: f32,
    pub loss: f32,
    pub draw: f32,
    pub overkill_bonus: f32,
    pub optional_action_penalty: f32,
    pub turn_penalty: f32,
    pub coin_delta_weight: f32,
    #[serde(default)]
    pub permanent_limit_loss_penalty: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObservationConfig {
    pub include_bayesian_features: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShowdownConfig {
    pub enabled: bool,
    pub total_rounds: u16,
    pub initial_lives: u8,
    pub femme_limit_start: i32,
    pub femme_limit_end: i32,
    pub skip_5_cost: i32,
    pub skip_10_cost: i32,
    pub round_progress_reward: f32,
    pub life_lost_penalty: f32,
    pub reset_player_limit_each_round: bool,
    #[serde(default = "default_true")]
    pub reset_femme_blessing_limit_each_round: bool,
    #[serde(default)]
    pub start_round_min: u16,
    #[serde(default)]
    pub start_round_max: u16,
}

impl ShowdownConfig {
    #[inline]
    pub fn femme_limit_for_round(&self, round: u16) -> i32 {
        if self.total_rounds <= 1 {
            return self.femme_limit_start;
        }
        let r = (round.clamp(1, self.total_rounds) - 1) as i64;
        let denom = (self.total_rounds - 1) as i64;
        let span = (self.femme_limit_end as i64) - (self.femme_limit_start as i64);
        (self.femme_limit_start as i64 + (span * r) / denom) as i32
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GameConfig {
    pub match_rules: MatchRulesConfig,
    pub femme: FemmeConfig,
    pub economy: EconomyConfig,
    pub drinks: DrinksConfig,
    pub tricks: TricksConfig,
    pub rewards: RewardsConfig,
    pub observation: ObservationConfig,
    pub showdown: ShowdownConfig,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct MatchRulesOverride {
    player_limit: Option<i32>,
    femme_limit: Option<i32>,
    player_limit_min: Option<i32>,
    player_limit_max: Option<i32>,
    femme_limit_min: Option<i32>,
    femme_limit_max: Option<i32>,
    femme_limit_log_uniform: Option<bool>,
    initial_coins: Option<i32>,
    max_coins: Option<i32>,
    initial_hand_size: Option<u8>,
    max_hand_size: Option<u8>,
    max_turns: Option<u16>,
    max_steps_per_episode: Option<u16>,
    max_tricks_per_turn: Option<u8>,
    overkill_margin: Option<i32>,
    last_call_reset_margin: Option<i32>,
    femme_blessing_limit_penalty: Option<i32>,
    femme_blessing_breakthrough_exempt: Option<bool>,
    femme_lethal_before_blessing_penalty: Option<bool>,
    max_glass_abv: Option<i32>,
    clamp_intox_zero: Option<bool>,
    clamp_liver_drink_zero: Option<bool>,
    cap_abv_after_rule_mult: Option<bool>,
    rule_mult_only_initial_glasses: Option<bool>,
    can_discard_bad_buzz: Option<bool>,
    water_blessable: Option<bool>,
    blessing_reveals_glass: Option<bool>,
    two_hand_halve_round_up: Option<bool>,
    decree_affects_pukey_kiss: Option<bool>,
    bad_buzz_affects_water: Option<bool>,
    bell_resolve_before_pick: Option<bool>,
    heaven_hell_reveals_original: Option<bool>,
    heaven_hell_resets_blessing: Option<bool>,
    brain_fog_affects_pukey_kiss: Option<bool>,
    pukey_kiss_wipe_after_draw: Option<bool>,
    pukey_kiss_clears_passives: Option<bool>,
    pukey_kiss_ends_trick_phase: Option<bool>,
    resetting_shot_requires_other_card: Option<bool>,
    auto_skip_trivial_phases: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FemmeOverride {
    tricks_enabled: Option<bool>,
    drinks_per_trick: Option<u8>,
    max_active_tricks: Option<u8>,
    ai_mode: Option<FemmeAiMode>,
    chaser_guaranteed_one: Option<bool>,
    spirytus_guaranteed_one: Option<bool>,
    astaquila_guaranteed_one: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct EconomyOverride {
    free_bottle_changes_per_match: Option<u8>,
    free_bottle_changes_reset_each_turn: Option<bool>,
    bottle_change_cost: Option<i32>,
    bottle_change_cost_step: Option<i32>,
    femme_trick_change_cost: Option<i32>,
    max_changes_per_phase: Option<u8>,
    trick_tax_cost: Option<i32>,
    win_coin_reward: Option<i32>,
    draw_coin_reward: Option<i32>,
    overkill_coin_reward: Option<i32>,
    discard_coin_reward: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct DrinksOverride {
    hellquila: Option<i32>,
    belphemide: Option<i32>,
    sata_vodka: Option<i32>,
    mamontlow: Option<i32>,
    belzebabon: Option<i32>,
    luciferbuxan: Option<i32>,
    leviavitt: Option<i32>,
    asmolet: Option<i32>,
    water: Option<i32>,
    hell_spirytus: Option<i32>,
    hellmoth: Option<i32>,
    drink_weights: Option<[f32; NUM_BASE_BOTTLES]>,
    allow_duplicate_bottles: Option<bool>,
    hell_spirytus_draws_card: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct TricksOverride {
    unlocked_max_levels: Option<[u8; NUM_TRICKS]>,
    check_req: Option<[i32; 4]>,
    two_hand_req: Option<[i32; 4]>,
    cool_off_req: Option<[i32; 4]>,
    blessing_req: Option<[i32; 4]>,
    bell_req: Option<[i32; 4]>,
    breakthrough_req: Option<[i32; 4]>,
    doping_req: Option<[i32; 4]>,
    heaven_hell_req: Option<[i32; 4]>,
    resetting_req: Option<[i32; 4]>,
    pukey_kiss_limit_offset: Option<[i32; 4]>,
    check_extra_reveal_prob: Option<[f32; 4]>,
    two_hand_halve_prob: Option<[f32; 4]>,
    cool_off_intox_reduce: Option<[i32; 4]>,
    cool_off_limit_reduce: Option<[i32; 4]>,
    blessing_multiplier: Option<[u8; 4]>,
    bell_success_prob: Option<[f32; 4]>,
    breakthrough_check_prob: Option<[f32; 4]>,
    breakthrough_check_count: Option<[u8; 4]>,
    doping_liver_reduce: Option<[i32; 4]>,
    doping_liver_turns: Option<u8>,
    heaven_hell_skill_prob: Option<[f32; 4]>,
    pukey_kiss_kept_checks: Option<[u8; 4]>,
    resetting_check_prob: Option<[f32; 4]>,
    bad_buzz_delta: Option<i32>,
    bad_buzz_turns: Option<u8>,
    brain_fog_req_add: Option<i32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct RewardsOverride {
    win: Option<f32>,
    loss: Option<f32>,
    draw: Option<f32>,
    overkill_bonus: Option<f32>,
    optional_action_penalty: Option<f32>,
    turn_penalty: Option<f32>,
    coin_delta_weight: Option<f32>,
    permanent_limit_loss_penalty: Option<f32>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ObservationOverride {
    include_bayesian_features: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct ShowdownOverride {
    enabled: Option<bool>,
    total_rounds: Option<u16>,
    initial_lives: Option<u8>,
    femme_limit_start: Option<i32>,
    femme_limit_end: Option<i32>,
    skip_5_cost: Option<i32>,
    skip_10_cost: Option<i32>,
    round_progress_reward: Option<f32>,
    life_lost_penalty: Option<f32>,
    reset_player_limit_each_round: Option<bool>,
    reset_femme_blessing_limit_each_round: Option<bool>,
    start_round_min: Option<u16>,
    start_round_max: Option<u16>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct PresetOverride {
    match_rules: Option<MatchRulesOverride>,
    femme: Option<FemmeOverride>,
    economy: Option<EconomyOverride>,
    drinks: Option<DrinksOverride>,
    tricks: Option<TricksOverride>,
    rewards: Option<RewardsOverride>,
    observation: Option<ObservationOverride>,
    showdown: Option<ShowdownOverride>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConfigFile {
    match_rules: MatchRulesConfig,
    femme: FemmeConfig,
    economy: EconomyConfig,
    drinks: DrinksConfig,
    tricks: TricksConfig,
    rewards: RewardsConfig,
    observation: ObservationConfig,
    showdown: ShowdownConfig,
    #[serde(default)]
    presets: BTreeMap<String, PresetOverride>,
}

pub const DEFAULT_CONFIG_TOML: &str = include_str!("../../../specs/default_config.toml");

pub const PRESET_NAMES: &[&str] = &[
    "stage1_basic",
    "stage2_full_tricks",
    "stage3_full_battle",
    "stage4_99_showdowns",
    "early_battle",
    "straight_final",
    "strong_final",
    "showdown_r99",
    "asymmetric_dr",
];

impl Default for GameConfig {
    fn default() -> Self {
        Self::from_toml_str(DEFAULT_CONFIG_TOML, None)
            .expect("embedded default_config.toml must be valid")
    }
}

impl GameConfig {
    pub fn preset(name: &str) -> Result<Self, String> {
        Self::from_toml_str(DEFAULT_CONFIG_TOML, Some(name))
    }

    pub fn from_file(path: impl AsRef<Path>, preset: Option<&str>) -> Result<Self, String> {
        let text = std::fs::read_to_string(path.as_ref())
            .map_err(|e| format!("failed to read config {:?}: {e}", path.as_ref()))?;
        Self::from_toml_str(&text, preset)
    }

    pub fn from_toml_str(toml_str: &str, preset: Option<&str>) -> Result<Self, String> {
        let file: ConfigFile =
            toml::from_str(toml_str).map_err(|e| format!("failed to parse TOML config: {e}"))?;
        let mut cfg = GameConfig {
            match_rules: file.match_rules,
            femme: file.femme,
            economy: file.economy,
            drinks: file.drinks,
            tricks: file.tricks,
            rewards: file.rewards,
            observation: file.observation,
            showdown: file.showdown,
        };
        if let Some(name) = preset {
            let ov = file
                .presets
                .get(name)
                .ok_or_else(|| format!("unknown preset '{name}'"))?;
            cfg.apply_override(ov);
        }
        cfg.validate()?;
        Ok(cfg)
    }

    fn apply_override(&mut self, ov: &PresetOverride) {
        if let Some(m) = &ov.match_rules {
            macro_rules! set_opt {
                ($field:ident) => {
                    if let Some(v) = m.$field {
                        self.match_rules.$field = v;
                    }
                };
            }
            set_opt!(player_limit);
            set_opt!(femme_limit);
            set_opt!(player_limit_min);
            set_opt!(player_limit_max);
            set_opt!(femme_limit_min);
            set_opt!(femme_limit_max);
            set_opt!(femme_limit_log_uniform);
            set_opt!(initial_coins);
            set_opt!(max_coins);
            set_opt!(initial_hand_size);
            set_opt!(max_hand_size);
            set_opt!(max_turns);
            set_opt!(max_steps_per_episode);
            set_opt!(max_tricks_per_turn);
            set_opt!(overkill_margin);
            set_opt!(last_call_reset_margin);
            set_opt!(femme_blessing_limit_penalty);
            set_opt!(femme_blessing_breakthrough_exempt);
            set_opt!(femme_lethal_before_blessing_penalty);
            set_opt!(max_glass_abv);
            set_opt!(clamp_intox_zero);
            set_opt!(clamp_liver_drink_zero);
            set_opt!(cap_abv_after_rule_mult);
            set_opt!(rule_mult_only_initial_glasses);
            set_opt!(can_discard_bad_buzz);
            set_opt!(water_blessable);
            set_opt!(blessing_reveals_glass);
            set_opt!(two_hand_halve_round_up);
            set_opt!(decree_affects_pukey_kiss);
            set_opt!(bad_buzz_affects_water);
            set_opt!(bell_resolve_before_pick);
            set_opt!(heaven_hell_reveals_original);
            set_opt!(heaven_hell_resets_blessing);
            set_opt!(brain_fog_affects_pukey_kiss);
            set_opt!(pukey_kiss_wipe_after_draw);
            set_opt!(pukey_kiss_clears_passives);
            set_opt!(pukey_kiss_ends_trick_phase);
            set_opt!(resetting_shot_requires_other_card);
            set_opt!(auto_skip_trivial_phases);
        }
        if let Some(f) = &ov.femme {
            if let Some(v) = f.tricks_enabled {
                self.femme.tricks_enabled = v;
            }
            if let Some(v) = f.drinks_per_trick {
                self.femme.drinks_per_trick = v;
            }
            if let Some(v) = f.max_active_tricks {
                self.femme.max_active_tricks = v;
            }
            if let Some(v) = f.ai_mode {
                self.femme.ai_mode = v;
            }
            if let Some(v) = f.chaser_guaranteed_one {
                self.femme.chaser_guaranteed_one = v;
            }
            if let Some(v) = f.spirytus_guaranteed_one {
                self.femme.spirytus_guaranteed_one = v;
            }
            if let Some(v) = f.astaquila_guaranteed_one {
                self.femme.astaquila_guaranteed_one = v;
            }
        }
        if let Some(e) = &ov.economy {
            if let Some(v) = e.free_bottle_changes_per_match {
                self.economy.free_bottle_changes_per_match = v;
            }
            if let Some(v) = e.free_bottle_changes_reset_each_turn {
                self.economy.free_bottle_changes_reset_each_turn = v;
            }
            if let Some(v) = e.bottle_change_cost {
                self.economy.bottle_change_cost = v;
            }
            if let Some(v) = e.bottle_change_cost_step {
                self.economy.bottle_change_cost_step = v;
            }
            if let Some(v) = e.femme_trick_change_cost {
                self.economy.femme_trick_change_cost = v;
            }
            if let Some(v) = e.max_changes_per_phase {
                self.economy.max_changes_per_phase = v;
            }
            if let Some(v) = e.trick_tax_cost {
                self.economy.trick_tax_cost = v;
            }
            if let Some(v) = e.win_coin_reward {
                self.economy.win_coin_reward = v;
            }
            if let Some(v) = e.draw_coin_reward {
                self.economy.draw_coin_reward = v;
            }
            if let Some(v) = e.overkill_coin_reward {
                self.economy.overkill_coin_reward = v;
            }
            if let Some(v) = e.discard_coin_reward {
                self.economy.discard_coin_reward = v;
            }
        }
        if let Some(d) = &ov.drinks {
            macro_rules! set_opt {
                ($field:ident) => {
                    if let Some(v) = d.$field {
                        self.drinks.$field = v;
                    }
                };
            }
            set_opt!(hellquila);
            set_opt!(belphemide);
            set_opt!(sata_vodka);
            set_opt!(mamontlow);
            set_opt!(belzebabon);
            set_opt!(luciferbuxan);
            set_opt!(leviavitt);
            set_opt!(asmolet);
            set_opt!(water);
            set_opt!(hell_spirytus);
            set_opt!(hellmoth);
            set_opt!(drink_weights);
            set_opt!(allow_duplicate_bottles);
            set_opt!(hell_spirytus_draws_card);
        }
        if let Some(t) = &ov.tricks {
            macro_rules! set_opt {
                ($field:ident) => {
                    if let Some(v) = t.$field {
                        self.tricks.$field = v;
                    }
                };
            }
            set_opt!(unlocked_max_levels);
            set_opt!(check_req);
            set_opt!(two_hand_req);
            set_opt!(cool_off_req);
            set_opt!(blessing_req);
            set_opt!(bell_req);
            set_opt!(breakthrough_req);
            set_opt!(doping_req);
            set_opt!(heaven_hell_req);
            set_opt!(resetting_req);
            set_opt!(pukey_kiss_limit_offset);
            set_opt!(check_extra_reveal_prob);
            set_opt!(two_hand_halve_prob);
            set_opt!(cool_off_intox_reduce);
            set_opt!(cool_off_limit_reduce);
            set_opt!(blessing_multiplier);
            set_opt!(bell_success_prob);
            set_opt!(breakthrough_check_prob);
            set_opt!(breakthrough_check_count);
            set_opt!(doping_liver_reduce);
            set_opt!(doping_liver_turns);
            set_opt!(heaven_hell_skill_prob);
            set_opt!(pukey_kiss_kept_checks);
            set_opt!(resetting_check_prob);
            set_opt!(bad_buzz_delta);
            set_opt!(bad_buzz_turns);
            set_opt!(brain_fog_req_add);
        }
        if let Some(r) = &ov.rewards {
            if let Some(v) = r.win {
                self.rewards.win = v;
            }
            if let Some(v) = r.loss {
                self.rewards.loss = v;
            }
            if let Some(v) = r.draw {
                self.rewards.draw = v;
            }
            if let Some(v) = r.overkill_bonus {
                self.rewards.overkill_bonus = v;
            }
            if let Some(v) = r.optional_action_penalty {
                self.rewards.optional_action_penalty = v;
            }
            if let Some(v) = r.turn_penalty {
                self.rewards.turn_penalty = v;
            }
            if let Some(v) = r.coin_delta_weight {
                self.rewards.coin_delta_weight = v;
            }
            if let Some(v) = r.permanent_limit_loss_penalty {
                self.rewards.permanent_limit_loss_penalty = v;
            }
        }
        if let Some(o) = &ov.observation
            && let Some(v) = o.include_bayesian_features
        {
            self.observation.include_bayesian_features = v;
        }
        if let Some(s) = &ov.showdown {
            macro_rules! set_opt {
                ($field:ident) => {
                    if let Some(v) = s.$field {
                        self.showdown.$field = v;
                    }
                };
            }
            set_opt!(enabled);
            set_opt!(total_rounds);
            set_opt!(initial_lives);
            set_opt!(femme_limit_start);
            set_opt!(femme_limit_end);
            set_opt!(skip_5_cost);
            set_opt!(skip_10_cost);
            set_opt!(round_progress_reward);
            set_opt!(life_lost_penalty);
            set_opt!(reset_player_limit_each_round);
            set_opt!(reset_femme_blessing_limit_each_round);
            set_opt!(start_round_min);
            set_opt!(start_round_max);
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let m = &self.match_rules;
        if m.player_limit <= 0 {
            return Err("player_limit must be > 0".into());
        }
        if m.femme_limit <= 0 {
            return Err("femme_limit must be > 0".into());
        }
        for (min_name, max_name, lo, hi) in [
            ("player_limit_min", "player_limit_max", m.player_limit_min, m.player_limit_max),
            ("femme_limit_min", "femme_limit_max", m.femme_limit_min, m.femme_limit_max),
        ] {
            if lo < 0 || hi < 0 {
                return Err(format!("{min_name} and {max_name} must be >= 0"));
            }
            if (lo == 0) != (hi == 0) {
                return Err(format!("{min_name} and {max_name} must either both be 0 or both be > 0"));
            }
            if lo > 0 && lo > hi {
                return Err(format!("{min_name} ({lo}) must be <= {max_name} ({hi})"));
            }
        }
        if m.max_coins < 0 || m.initial_coins < 0 {
            return Err("max_coins and initial_coins must be >= 0".into());
        }
        if m.max_hand_size == 0 {
            return Err("max_hand_size must be > 0".into());
        }
        if m.initial_hand_size > m.max_hand_size {
            return Err("initial_hand_size must be <= max_hand_size".into());
        }
        if m.max_turns == 0 || m.max_steps_per_episode == 0 {
            return Err("max_turns and max_steps_per_episode must be > 0".into());
        }
        if m.max_glass_abv <= 0 || m.max_glass_abv > u8::MAX as i32 {
            return Err("max_glass_abv must be in 1..=255".into());
        }
        if m.overkill_margin < 0 {
            return Err("overkill_margin must be >= 0".into());
        }
        if m.last_call_reset_margin <= 0 {
            return Err("last_call_reset_margin must be >= 1".into());
        }
        if m.femme_blessing_limit_penalty < 0 {
            return Err("femme_blessing_limit_penalty must be >= 0".into());
        }

        if self.femme.drinks_per_trick == 0 {
            return Err("drinks_per_trick must be > 0".into());
        }
        if self.femme.max_active_tricks == 0 || self.femme.max_active_tricks > 2 {
            return Err("max_active_tricks must be 1 or 2".into());
        }

        let e = &self.economy;
        for (name, val) in [
            ("bottle_change_cost", e.bottle_change_cost),
            ("bottle_change_cost_step", e.bottle_change_cost_step),
            ("femme_trick_change_cost", e.femme_trick_change_cost),
            ("trick_tax_cost", e.trick_tax_cost),
            ("win_coin_reward", e.win_coin_reward),
            ("draw_coin_reward", e.draw_coin_reward),
            ("overkill_coin_reward", e.overkill_coin_reward),
            ("discard_coin_reward", e.discard_coin_reward),
        ] {
            if val < 0 {
                return Err(format!("economy.{name} must be >= 0"));
            }
        }

        if !self.drinks.drink_weights.iter().any(|&w| w > 0.0) {
            return Err("at least one drink_weight must be > 0".into());
        }
        if self
            .drinks
            .drink_weights
            .iter()
            .any(|&w| !w.is_finite() || w < 0.0)
        {
            return Err("drink_weights must be finite and >= 0".into());
        }

        let t = &self.tricks;
        if t.unlocked_max_levels.iter().any(|&lv| lv > 4) {
            return Err("unlocked_max_levels entries must be in 0..=4".into());
        }
        if t.blessing_multiplier.contains(&0) {
            return Err("blessing_multiplier entries must be >= 1".into());
        }
        if t.doping_liver_reduce.iter().any(|&r| r <= 0) {
            return Err("doping_liver_reduce entries must be >= 1".into());
        }
        if t.cool_off_intox_reduce.iter().any(|&r| r < 0)
            || t.cool_off_limit_reduce.iter().any(|&r| r < 0)
        {
            return Err("cool_off_intox_reduce and cool_off_limit_reduce must be >= 0".into());
        }
        if t.bad_buzz_delta < 0 || t.brain_fog_req_add < 0 {
            return Err("bad_buzz_delta and brain_fog_req_add must be >= 0".into());
        }
        if t.doping_liver_turns == 0 || t.doping_liver_turns > 2 {
            return Err("doping_liver_turns must be in 1..=2".into());
        }
        if t.bad_buzz_turns > 2 {
            return Err("bad_buzz_turns must be in 0..=2 (0 = permanent)".into());
        }
        for (name, arr) in [
            ("check_req", &t.check_req),
            ("two_hand_req", &t.two_hand_req),
            ("cool_off_req", &t.cool_off_req),
            ("blessing_req", &t.blessing_req),
            ("bell_req", &t.bell_req),
            ("breakthrough_req", &t.breakthrough_req),
            ("doping_req", &t.doping_req),
            ("heaven_hell_req", &t.heaven_hell_req),
            ("resetting_req", &t.resetting_req),
        ] {
            if arr.windows(2).any(|w| w[0] > w[1]) {
                return Err(format!("{name} must be non-decreasing across Lv1..Lv4"));
            }
        }
        if t.pukey_kiss_limit_offset.windows(2).any(|w| w[0] < w[1]) {
            return Err("pukey_kiss_limit_offset must be non-increasing across Lv1..Lv4".into());
        }
        for (name, arr) in [
            ("check_extra_reveal_prob", &t.check_extra_reveal_prob),
            ("two_hand_halve_prob", &t.two_hand_halve_prob),
            ("bell_success_prob", &t.bell_success_prob),
            ("breakthrough_check_prob", &t.breakthrough_check_prob),
            ("heaven_hell_skill_prob", &t.heaven_hell_skill_prob),
            ("resetting_check_prob", &t.resetting_check_prob),
        ] {
            if arr.iter().any(|&p| !p.is_finite() || !(0.0..=1.0).contains(&p)) {
                return Err(format!("{name} entries must be in [0.0, 1.0]"));
            }
        }

        let r = &self.rewards;
        for (name, val) in [
            ("win", r.win),
            ("loss", r.loss),
            ("draw", r.draw),
            ("overkill_bonus", r.overkill_bonus),
            ("optional_action_penalty", r.optional_action_penalty),
            ("turn_penalty", r.turn_penalty),
            ("coin_delta_weight", r.coin_delta_weight),
            ("permanent_limit_loss_penalty", r.permanent_limit_loss_penalty),
        ] {
            if !val.is_finite() {
                return Err(format!("rewards.{name} must be finite"));
            }
        }
        if r.permanent_limit_loss_penalty > 0.0 {
            return Err("rewards.permanent_limit_loss_penalty must be <= 0.0".into());
        }
        let s = &self.showdown;
        if s.total_rounds == 0 {
            return Err("showdown.total_rounds must be >= 1".into());
        }
        if s.femme_limit_start <= 0 || s.femme_limit_end <= 0 {
            return Err("showdown.femme_limit_start and femme_limit_end must be > 0".into());
        }
        if s.skip_5_cost < 0 || s.skip_10_cost < 0 {
            return Err("showdown.skip_5_cost and skip_10_cost must be >= 0".into());
        }
        if s.skip_10_cost < s.skip_5_cost {
            return Err("showdown.skip_10_cost must be >= skip_5_cost".into());
        }
        if !s.round_progress_reward.is_finite() || !s.life_lost_penalty.is_finite() {
            return Err("showdown rewards must be finite".into());
        }
        if (s.start_round_min == 0) != (s.start_round_max == 0) {
            return Err("showdown.start_round_min and start_round_max must either both be 0 or both be > 0".into());
        }
        if s.start_round_min > 0
            && (s.start_round_min > s.start_round_max || s.start_round_max > s.total_rounds)
        {
            return Err(format!(
                "showdown.start_round range ({}..={}) must satisfy 1 <= min <= max <= total_rounds ({})",
                s.start_round_min, s.start_round_max, s.total_rounds
            ));
        }
        Ok(())
    }
}
