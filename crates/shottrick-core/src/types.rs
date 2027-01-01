//! Core domain enums, bitmasks, glass slots, and action definitions for PGST.

use serde::{Deserialize, Serialize};
use std::fmt;

pub const NUM_BOTTLES: usize = 12;
pub const NUM_BASE_BOTTLES: usize = 11; // IDs 0..=10 (excludes dynamic Astaquila)
pub const NUM_TRICKS: usize = 10;
pub const NUM_FEMME_TRICKS: usize = 15;
pub const NUM_GLASSES: usize = 3;
pub const NUM_ACTIONS: usize = 48;

#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BottleKind {
    #[default]
    Hellquila = 0,
    Belphemide = 1,
    SataVodka = 2,
    Mamontlow = 3,
    Belzebabon = 4,
    Luciferbuxan = 5,
    Leviavitt = 6,
    Asmolet = 7,
    Water = 8,
    HellSpirytus = 9,
    Hellmoth = 10,
    Astaquila = 11,
}

impl BottleKind {
    pub const ALL: [BottleKind; NUM_BOTTLES] = [
        Self::Hellquila,
        Self::Belphemide,
        Self::SataVodka,
        Self::Mamontlow,
        Self::Belzebabon,
        Self::Luciferbuxan,
        Self::Leviavitt,
        Self::Asmolet,
        Self::Water,
        Self::HellSpirytus,
        Self::Hellmoth,
        Self::Astaquila,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < NUM_BOTTLES {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Hellquila => "Hellquila",
            Self::Belphemide => "Belphemide",
            Self::SataVodka => "SataVodka",
            Self::Mamontlow => "Mamontlow",
            Self::Belzebabon => "Belzebabon",
            Self::Luciferbuxan => "Luciferbuxan",
            Self::Leviavitt => "Leviavitt",
            Self::Asmolet => "Asmolet",
            Self::Water => "Water",
            Self::HellSpirytus => "HellSpirytus",
            Self::Hellmoth => "Hellmoth",
            Self::Astaquila => "Astaquila",
        }
    }
}

impl fmt::Display for BottleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrickKind {
    Check = 0,
    TwoHand = 1,
    CoolOff = 2,
    Blessing = 3,
    BellOfConfusion = 4,
    Breakthrough = 5,
    Doping = 6,
    HeavenHell = 7,
    PukeyKiss = 8,
    ResettingShot = 9,
}

impl TrickKind {
    pub const ALL: [TrickKind; NUM_TRICKS] = [
        Self::Check,
        Self::TwoHand,
        Self::CoolOff,
        Self::Blessing,
        Self::BellOfConfusion,
        Self::Breakthrough,
        Self::Doping,
        Self::HeavenHell,
        Self::PukeyKiss,
        Self::ResettingShot,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < NUM_TRICKS {
            Some(Self::ALL[idx])
        } else {
            None
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Check => "Check",
            Self::TwoHand => "TwoHand",
            Self::CoolOff => "CoolOff",
            Self::Blessing => "Blessing",
            Self::BellOfConfusion => "BellOfConfusion",
            Self::Breakthrough => "Breakthrough",
            Self::Doping => "Doping",
            Self::HeavenHell => "HeavenHell",
            Self::PukeyKiss => "PukeyKiss",
            Self::ResettingShot => "ResettingShot",
        }
    }
}

impl fmt::Display for TrickKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FemmeTrick {
    Double = 0,
    Triple = 1,
    BrainFog = 2,
    LastCall = 3,
    Decree = 4,
    TrickTax = 5,
    FemmeBlessing = 6,
    Hangover = 7,
    HellSpirytus = 8,
    WaterChaser = 9,
    Armageddon = 10,
    SuddenDeath = 11,
    Restriction = 12,
    ChaosTrick = 13,
    Astaquila = 14,
}

impl FemmeTrick {
    pub const ALL: [FemmeTrick; NUM_FEMME_TRICKS] = [
        Self::Double,
        Self::Triple,
        Self::BrainFog,
        Self::LastCall,
        Self::Decree,
        Self::TrickTax,
        Self::FemmeBlessing,
        Self::Hangover,
        Self::HellSpirytus,
        Self::WaterChaser,
        Self::Armageddon,
        Self::SuddenDeath,
        Self::Restriction,
        Self::ChaosTrick,
        Self::Astaquila,
    ];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Double => "Double",
            Self::Triple => "Triple",
            Self::BrainFog => "BrainFog",
            Self::LastCall => "LastCall",
            Self::Decree => "Decree",
            Self::TrickTax => "TrickTax",
            Self::FemmeBlessing => "FemmeBlessing",
            Self::Hangover => "Hangover",
            Self::HellSpirytus => "HellSpirytus",
            Self::WaterChaser => "WaterChaser",
            Self::Armageddon => "Armageddon",
            Self::SuddenDeath => "SuddenDeath",
            Self::Restriction => "Restriction",
            Self::ChaosTrick => "ChaosTrick",
            Self::Astaquila => "Astaquila",
        }
    }
}

impl fmt::Display for FemmeTrick {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Compact 2-byte bitset of active or proposed `FemmeTrick`s.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FemmeTrickSet(pub u16);

impl FemmeTrickSet {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, trick: FemmeTrick) -> bool {
        (self.0 & trick.bit()) != 0
    }

    #[inline]
    pub fn insert(&mut self, trick: FemmeTrick) {
        self.0 |= trick.bit();
    }

    #[inline]
    pub fn clear(&mut self) {
        self.0 = 0;
    }

    #[inline]
    pub const fn len(self) -> u32 {
        self.0.count_ones()
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Phase {
    FemmeTrickDecision = 0,
    BottleDecision = 1,
    TrickPhase = 2,
    PickOneGlass = 3,
    PickTwoGlasses = 4,
    SmashGlass = 5,
    DiscardExcess = 6,
    RoundTransition = 7,
    Terminal = 8,
}

impl Phase {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Outcome {
    Ongoing = 0,
    Win = 1,
    Loss = 2,
    Draw = 3,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct GlassSlot {
    pub original_bottle: BottleKind,
    pub original_revealed: bool,
    pub current_bottle: BottleKind,
    /// Revealed to the player (by private `Check` or table-public `Heaven & Hell`).
    pub current_revealed: bool,
    /// Revealed publicly on the table (by `Heaven & Hell`), observable by Femme's `PublicHeuristic` AI.
    pub publicly_revealed: bool,
    /// Clamped at `max_glass_abv` (99) to prevent overflow while preserving exact ABV semantics.
    pub blessing_mult: u8,
    /// Whether turn-start rule multipliers (Double / Triple) apply to this glass.
    /// True for initially poured glasses; cleared when replaced by Heaven & Hell
    /// if `cfg.match_rules.rule_mult_only_initial_glasses` is true.
    pub rule_mult_applies: bool,
}

impl Default for GlassSlot {
    fn default() -> Self {
        Self {
            original_bottle: BottleKind::Hellquila,
            original_revealed: false,
            current_bottle: BottleKind::Hellquila,
            current_revealed: false,
            publicly_revealed: false,
            blessing_mult: 1,
            rule_mult_applies: true,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    AcceptFemmeTrick,
    ChangeFemmeTrick,
    AcceptBottles,
    ChangeBottles,
    EndTrickPhase,
    PlayCheck(u8),
    PlayBlessing(u8),
    PlayHeavenHellWater(u8),
    PlayHeavenHellSpirytus(u8),
    PlayTwoHand,
    PlayCoolOff,
    PlayBellOfConfusion,
    PlayBreakthrough,
    PlayDoping,
    PlayPukeyKiss,
    PlayResettingShot,
    PickGlass(u8),
    PickTwoGlasses(u8), // 0 => (0,1), 1 => (0,2), 2 => (1,2)
    SmashGlass(u8),
    DiscardTrick(TrickKind),
    DiscardDevilLiver,
    DiscardBadBuzz,
    NextRound,
    Skip5Rounds,
    Skip10Rounds,
}

impl Action {
    pub const fn to_id(self) -> usize {
        match self {
            Self::AcceptFemmeTrick => 0,
            Self::ChangeFemmeTrick => 1,
            Self::AcceptBottles => 2,
            Self::ChangeBottles => 3,
            Self::EndTrickPhase => 4,
            Self::PlayCheck(g) => 5 + (g as usize),
            Self::PlayBlessing(g) => 8 + (g as usize),
            Self::PlayHeavenHellWater(g) => 11 + (g as usize),
            Self::PlayHeavenHellSpirytus(g) => 14 + (g as usize),
            Self::PlayTwoHand => 17,
            Self::PlayCoolOff => 18,
            Self::PlayBellOfConfusion => 19,
            Self::PlayBreakthrough => 20,
            Self::PlayDoping => 21,
            Self::PlayPukeyKiss => 22,
            Self::PlayResettingShot => 23,
            Self::PickGlass(g) => 24 + (g as usize),
            Self::PickTwoGlasses(p) => 27 + (p as usize),
            Self::SmashGlass(g) => 30 + (g as usize),
            Self::DiscardTrick(t) => 33 + t.index(),
            Self::DiscardDevilLiver => 43,
            Self::DiscardBadBuzz => 44,
            Self::NextRound => 45,
            Self::Skip5Rounds => 46,
            Self::Skip10Rounds => 47,
        }
    }

    pub const fn from_id(id: usize) -> Option<Self> {
        match id {
            0 => Some(Self::AcceptFemmeTrick),
            1 => Some(Self::ChangeFemmeTrick),
            2 => Some(Self::AcceptBottles),
            3 => Some(Self::ChangeBottles),
            4 => Some(Self::EndTrickPhase),
            5..=7 => Some(Self::PlayCheck((id - 5) as u8)),
            8..=10 => Some(Self::PlayBlessing((id - 8) as u8)),
            11..=13 => Some(Self::PlayHeavenHellWater((id - 11) as u8)),
            14..=16 => Some(Self::PlayHeavenHellSpirytus((id - 14) as u8)),
            17 => Some(Self::PlayTwoHand),
            18 => Some(Self::PlayCoolOff),
            19 => Some(Self::PlayBellOfConfusion),
            20 => Some(Self::PlayBreakthrough),
            21 => Some(Self::PlayDoping),
            22 => Some(Self::PlayPukeyKiss),
            23 => Some(Self::PlayResettingShot),
            24..=26 => Some(Self::PickGlass((id - 24) as u8)),
            27..=29 => Some(Self::PickTwoGlasses((id - 27) as u8)),
            30..=32 => Some(Self::SmashGlass((id - 30) as u8)),
            33..=42 => match TrickKind::from_index(id - 33) {
                Some(t) => Some(Self::DiscardTrick(t)),
                None => None,
            },
            43 => Some(Self::DiscardDevilLiver),
            44 => Some(Self::DiscardBadBuzz),
            45 => Some(Self::NextRound),
            46 => Some(Self::Skip5Rounds),
            47 => Some(Self::Skip10Rounds),
            _ => None,
        }
    }

    /// Maps `PickTwoGlasses(pair_idx)` into the two glass indices `(a, b)` and remaining glass `rem`.
    #[inline]
    pub const fn two_glass_pair(pair_idx: u8) -> (usize, usize, usize) {
        match pair_idx {
            0 => (0, 1, 2),
            1 => (0, 2, 1),
            _ => (1, 2, 0),
        }
    }

    /// True if this action is an optional non-advancing action subject to `optional_action_penalty` (H6).
    #[inline]
    pub const fn is_optional_non_advancing(self) -> bool {
        matches!(
            self,
            Self::ChangeFemmeTrick
                | Self::ChangeBottles
                | Self::PlayCheck(_)
                | Self::PlayBlessing(_)
                | Self::PlayHeavenHellWater(_)
                | Self::PlayHeavenHellSpirytus(_)
                | Self::PlayCoolOff
                | Self::PlayDoping
                | Self::PlayPukeyKiss
                | Self::PlayResettingShot
        )
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct StepResult {
    pub reward: f32,
    pub terminated: bool,
    pub truncated: bool,
    pub outcome: Outcome,
    pub overkill: bool,
    pub coin_delta: i32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum StepError {
    InvalidActionId(usize),
    IllegalAction { phase: Phase, action: Action },
    AlreadyTerminal,
}

impl fmt::Display for StepError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidActionId(id) => write!(f, "invalid action id: {id}"),
            Self::IllegalAction { phase, action } => {
                write!(f, "illegal action {action:?} in phase {phase:?}")
            }
            Self::AlreadyTerminal => write!(f, "cannot step a terminal game state"),
        }
    }
}

impl std::error::Error for StepError {}
