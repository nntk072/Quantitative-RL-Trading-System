//! Trade-setup categorical schema, candidate catalog, candidate-slot layout and decoders.
//!
//! The primary coordinate selects one of 109 categories (no-trade plus 108 executable setups
//! of idea, timeframe and direction). Candidate geometry addresses 217 slots: no-trade plus a
//! market and a limit hypothesis per executable setup. Eligibility is a binary mask of the
//! category catalog whose index zero (no-trade) is always eligible.

use crate::coordinates::{
    check_action, check_strict_signed, clip_signed, decode_tp_mode, unit_f32, unit_f64, ExitMode,
    ManagementMode, TpMode,
};
use crate::{DecisioningError, CANDIDATE_SLOT_COUNT, NO_TRADE_ID, TRADE_SETUP_CATEGORY_COUNT};

/// Version of the trade-setup overlay action layout without entry execution.
pub const TRADE_SETUP_ACTION_VERSION: &str = "trade-setup-overlay-action-v1";
/// Version of the trade-setup action layout with market or limit entry execution.
pub const TRADE_SETUP_EXECUTION_ACTION_VERSION: &str = "trade-setup-entry-execution-action-v2";
/// Version of the candidate catalog.
pub const TRADE_SETUP_SCHEMA_VERSION: &str = "trade-setup-candidate-v1";

/// Idea names in catalog order.
pub const IDEAS: [&str; 6] = [
    "po3",
    "order_block",
    "standard_deviation",
    "fvg_retest",
    "ifvg_retest",
    "ifvg_unretested",
];
/// Setup timeframes in catalog order.
pub const TIMEFRAMES: [&str; 9] = ["M1", "M3", "M5", "M10", "M15", "M30", "H1", "H4", "D1"];
/// Directions in catalog order: long, then short.
pub const DIRECTIONS: [i64; 2] = [1, -1];

/// Entry hypothesis of a candidate slot, and the order type of a decoded entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryType {
    Market,
    Limit,
}

impl EntryType {
    /// Canonical name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Market => "market",
            Self::Limit => "limit",
        }
    }
}

/// One catalog entry. No-trade has no idea, timeframe or direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Candidate {
    pub id: usize,
    pub idea: Option<&'static str>,
    pub timeframe: Option<&'static str>,
    pub direction: i64,
}

/// Returns the catalog entry for a category identifier.
pub fn candidate(id: usize) -> Result<Candidate, DecisioningError> {
    if id == NO_TRADE_ID {
        return Ok(Candidate {
            id,
            idea: None,
            timeframe: None,
            direction: 0,
        });
    }
    if id >= TRADE_SETUP_CATEGORY_COUNT {
        return Err(DecisioningError::UnknownCategory(id as i64));
    }
    let per_direction = IDEAS.len() * TIMEFRAMES.len();
    let offset = id - 1;
    let direction = DIRECTIONS[offset / per_direction];
    let within = offset % per_direction;
    Ok(Candidate {
        id,
        idea: Some(IDEAS[within / TIMEFRAMES.len()]),
        timeframe: Some(TIMEFRAMES[within % TIMEFRAMES.len()]),
        direction,
    })
}

/// Resolves an exact idea, timeframe (case-insensitive) and direction to its category.
pub fn candidate_id(
    idea: &str,
    timeframe: &str,
    direction: i64,
) -> Result<usize, DecisioningError> {
    let idea_index = IDEAS.iter().position(|name| *name == idea);
    let tf = timeframe.to_ascii_uppercase();
    let tf_index = TIMEFRAMES.iter().position(|name| *name == tf);
    let dir_index = DIRECTIONS.iter().position(|value| *value == direction);
    match (idea_index, tf_index, dir_index) {
        (Some(i), Some(t), Some(d)) => {
            Ok(1 + d * IDEAS.len() * TIMEFRAMES.len() + i * TIMEFRAMES.len() + t)
        }
        _ => Err(DecisioningError::UnknownSemantics),
    }
}

/// Central value of a category's equal-width interval in `[-1, 1]`.
pub fn candidate_center(id: usize) -> Result<f64, DecisioningError> {
    candidate(id)?;
    Ok(2.0 * (id as f64 + 0.5) / (TRADE_SETUP_CATEGORY_COUNT as f64) - 1.0)
}

/// Decodes a unit-range value to its category: `min(N - 1, int((v + 1) * 0.5 * N))`.
pub fn id_from_box(value: f64) -> Result<usize, DecisioningError> {
    if !value.is_finite() {
        return Err(DecisioningError::InvalidParameter(
            "trade setup action value must be finite",
        ));
    }
    if !(-1.0..=1.0).contains(&value) {
        return Err(DecisioningError::InvalidParameter(
            "trade setup action value must be in [-1, 1]",
        ));
    }
    let index = ((value + 1.0) * 0.5 * (TRADE_SETUP_CATEGORY_COUNT as f64)) as usize;
    Ok(index.min(TRADE_SETUP_CATEGORY_COUNT - 1))
}

/// Candidate-geometry slot of a setup and entry type: `1 + (id - 1) * 2 + entry_index`.
pub fn candidate_slot(id: usize, entry: EntryType) -> Result<usize, DecisioningError> {
    if id == NO_TRADE_ID || id >= TRADE_SETUP_CATEGORY_COUNT {
        return Err(DecisioningError::UnknownCategory(id as i64));
    }
    let entry_index = match entry {
        EntryType::Market => 0,
        EntryType::Limit => 1,
    };
    Ok(1 + (id - 1) * 2 + entry_index)
}

/// Setup and entry type of a candidate slot. Slot zero is no-trade.
pub fn slot_semantics(slot: i64) -> Result<(usize, EntryType), DecisioningError> {
    let index = usize::try_from(slot)
        .ok()
        .filter(|value| *value < CANDIDATE_SLOT_COUNT)
        .ok_or(DecisioningError::UnknownSlot(slot))?;
    if index == 0 {
        return Ok((NO_TRADE_ID, EntryType::Market));
    }
    let entry = if (index - 1) % 2 == 0 {
        EntryType::Market
    } else {
        EntryType::Limit
    };
    Ok(((index - 1) / 2 + 1, entry))
}

/// Validates an eligibility mask: binary values of the catalog length, with no-trade eligible.
pub fn validate_mask(mask: &[f32]) -> Result<(), DecisioningError> {
    if mask.len() != TRADE_SETUP_CATEGORY_COUNT {
        return Err(DecisioningError::InvalidMask(
            "length must equal the category count",
        ));
    }
    for value in mask {
        if !value.is_finite() {
            return Err(DecisioningError::InvalidMask("values must be finite"));
        }
        if *value != 0.0 && *value != 1.0 {
            return Err(DecisioningError::InvalidMask("values must be 0 or 1"));
        }
    }
    if mask[NO_TRADE_ID] != 1.0 {
        return Err(DecisioningError::InvalidMask("no-trade must be eligible"));
    }
    Ok(())
}

/// Eligibility mask of one feature row, derived from its per-candidate feature values.
///
/// `values[i]` is the feature of candidate `i + 1` in the catalog's `candidate_feature_columns`
/// order. The environment reads a category as eligible when its value is finite and positive;
/// a non-finite value is therefore ineligible, not an error. No-trade is always eligible.
pub fn mask_from_candidate_features(values: &[f64]) -> Result<Vec<f32>, DecisioningError> {
    if values.len() != TRADE_SETUP_CATEGORY_COUNT - 1 {
        return Err(DecisioningError::InvalidMask(
            "one feature value per candidate is required",
        ));
    }
    let mut mask = vec![0.0_f32; TRADE_SETUP_CATEGORY_COUNT];
    mask[NO_TRADE_ID] = 1.0;
    for (offset, value) in values.iter().enumerate() {
        if value.is_finite() && *value > 0.0 {
            mask[offset + 1] = 1.0;
        }
    }
    Ok(mask)
}

#[cfg(test)]
mod mask_tests {
    use super::*;

    #[test]
    fn feature_rows_yield_positive_finite_candidates_and_no_trade() {
        let mut values = [0.0_f64; TRADE_SETUP_CATEGORY_COUNT - 1];
        values[0] = 1.0;
        values[4] = f64::NAN;
        values[5] = -1.0;
        values[7] = 1.0;
        let mask = mask_from_candidate_features(&values).expect("width matches the catalog");
        assert_eq!(mask.len(), TRADE_SETUP_CATEGORY_COUNT);
        assert_eq!(mask[NO_TRADE_ID], 1.0);
        assert_eq!(mask[1], 1.0);
        assert_eq!(mask[5], 0.0, "NaN is not eligible");
        assert_eq!(mask[6], 0.0, "negative is not eligible");
        assert_eq!(mask[8], 1.0);
        validate_mask(&mask).expect("derived masks are valid");
    }

    #[test]
    fn a_row_without_positive_features_keeps_only_no_trade() {
        let mask = mask_from_candidate_features(&[0.0; TRADE_SETUP_CATEGORY_COUNT - 1])
            .expect("width matches the catalog");
        assert_eq!(mask.iter().filter(|value| **value == 1.0).count(), 1);
    }

    #[test]
    fn a_short_feature_row_is_refused() {
        assert!(matches!(
            mask_from_candidate_features(&[1.0; 3]),
            Err(DecisioningError::InvalidMask(_))
        ));
    }
}

/// Flags that select which coordinates a trade-setup schema carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TradeSetupFlags {
    pub has_sl_mode: bool,
    pub has_tp_mode: bool,
    pub has_multi_tp: bool,
    pub has_simplex: bool,
    pub has_entry_execution: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Slots {
    trade_setup: Option<usize>,
    stop: Option<usize>,
    risk: Option<usize>,
    target: Option<usize>,
    tp1: Option<usize>,
    tp2: Option<usize>,
    tp3: Option<usize>,
    sl_mode: Option<usize>,
    tp_mode: Option<usize>,
    z1: Option<usize>,
    z2: Option<usize>,
    entry_execution: Option<usize>,
    limit_offset: Option<usize>,
    limit_ttl: Option<usize>,
    exit: Option<usize>,
}

/// Ordered trade-setup action layout for one flag combination.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TradeSetupSchema {
    flags: TradeSetupFlags,
    names: Vec<&'static str>,
    slots: Slots,
}

impl TradeSetupSchema {
    /// Builds the layout in canonical coordinate order. Simplex requires multi-target.
    pub fn new(flags: TradeSetupFlags) -> Result<Self, DecisioningError> {
        if flags.has_simplex && !flags.has_multi_tp {
            return Err(DecisioningError::UnsupportedFlags(
                "simplex fractions require multi-TP targets",
            ));
        }
        let mut names: Vec<&'static str> = vec!["trade_setup", "stop", "risk"];
        if flags.has_multi_tp {
            names.extend(["tp1_sel", "tp2_sel", "tp3_sel"]);
        } else {
            names.push("target");
        }
        if flags.has_sl_mode {
            names.push("sl_mode");
        }
        if flags.has_tp_mode {
            names.push("tp_mode");
        }
        if flags.has_simplex {
            names.extend(["z1", "z2"]);
        }
        if flags.has_entry_execution {
            names.extend(["entry_execution", "limit_offset_atr", "limit_ttl_bars"]);
        }
        names.push("exit");
        let find = |wanted: &str| names.iter().position(|name| *name == wanted);
        let slots = Slots {
            trade_setup: find("trade_setup"),
            stop: find("stop"),
            risk: find("risk"),
            target: find("target"),
            tp1: find("tp1_sel"),
            tp2: find("tp2_sel"),
            tp3: find("tp3_sel"),
            sl_mode: find("sl_mode"),
            tp_mode: find("tp_mode"),
            z1: find("z1"),
            z2: find("z2"),
            entry_execution: find("entry_execution"),
            limit_offset: find("limit_offset_atr"),
            limit_ttl: find("limit_ttl_bars"),
            exit: find("exit"),
        };
        Ok(Self {
            flags,
            names,
            slots,
        })
    }

    /// Flags this layout was built from.
    pub fn flags(&self) -> TradeSetupFlags {
        self.flags
    }

    /// Ordered coordinate names.
    pub fn names(&self) -> &[&'static str] {
        &self.names
    }

    /// Number of coordinates.
    pub fn width(&self) -> usize {
        self.names.len()
    }

    /// Version identifier, which depends on whether entry execution is present.
    pub fn version(&self) -> &'static str {
        if self.flags.has_entry_execution {
            TRADE_SETUP_EXECUTION_ACTION_VERSION
        } else {
            TRADE_SETUP_ACTION_VERSION
        }
    }

    /// Stable key: `trade_setup:` followed by the underscore-joined coordinate names.
    pub fn key(&self) -> String {
        format!("trade_setup:{}", self.names.join("_"))
    }

    /// Canonical identity text: version, key, width and ordered names, newline separated.
    pub fn canonical(&self) -> String {
        format!(
            "{}\n{}\n{}\n{}",
            self.version(),
            self.key(),
            self.width(),
            self.names.join(",")
        )
    }

    /// Fingerprint of the canonical text.
    pub fn fingerprint(&self) -> u64 {
        crate::fnv1a64(self.canonical().as_bytes())
    }

    /// Refuses the schema when its fingerprint differs from the expected value.
    pub fn verify_fingerprint(&self, expected: u64) -> Result<(), DecisioningError> {
        let found = self.fingerprint();
        if found == expected {
            Ok(())
        } else {
            Err(DecisioningError::FingerprintMismatch { expected, found })
        }
    }
}

/// Entry-execution limits from the environment configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryLimits {
    /// Largest limit offset in ATR units.
    pub max_offset_atr: f64,
    /// Largest order lifetime in M1 bars.
    pub max_ttl_bars: i64,
}

/// Environment parameters that the trade-setup decoder reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TradeSetupParams {
    pub risk_frac_range: (f64, f64),
    pub allow_ema_exit: bool,
    pub default_sl_mode: ManagementMode,
    pub config_tp_mode: TpMode,
    pub allow_agent_tp_mode: bool,
    pub sl_mode_defer_threshold: f64,
    pub tp_mode_defer_threshold: f64,
    /// Required when the schema has entry-execution coordinates.
    pub entry_limits: Option<EntryLimits>,
}

/// Whether the decoded category is an executable, eligible setup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SetupStatus {
    NoTrade,
    /// A setup was chosen but its mask bit is off, so no trade is taken.
    Inactive,
    Active,
}

/// Decoded entry execution. Without entry-execution coordinates this is market, zero, one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EntryChoice {
    pub order_type: EntryType,
    pub limit_offset_atr: f64,
    pub ttl_bars: i64,
}

/// Strict stop, target and management decode (the `trade_setup.py` contract).
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryChoice {
    pub stop_anchor_fraction: f64,
    pub target_fraction: f64,
    pub target_selections: Option<[f64; 3]>,
    pub simplex_logits: Option<(f64, f64)>,
    pub exit_mode: ExitMode,
    pub sl_mode: ManagementMode,
    pub sl_mode_explicit: bool,
    pub tp_mode: TpMode,
    pub tp_mode_explicit: bool,
}

/// Decoded trade-setup action in the environment's `_selected_*` convention.
#[derive(Debug, Clone, PartialEq)]
pub struct TradeSetupChoice {
    pub candidate_id: usize,
    pub status: SetupStatus,
    /// `1` or `-1` for an active setup, `0` otherwise.
    pub direction: i64,
    /// Zero unless the setup is active.
    pub risk_frac: f64,
    pub entry: EntryChoice,
    pub stop_anchor_fraction: f64,
    pub target_fraction: f64,
    /// `[-1, -1, -1]` when the schema is not multi-target.
    pub target_selections: [f64; 3],
    /// `(0, 0)` when the schema has no simplex coordinates.
    pub simplex_logits: (f64, f64),
    pub exit_mode: ExitMode,
    pub sl_mode: ManagementMode,
    pub sl_mode_explicit: bool,
    pub tp_mode: TpMode,
    pub tp_mode_explicit: bool,
}

/// Strict entry-execution decode. Values must already lie in `[-1, 1]`.
pub fn decode_execution_choice(
    values: &[f64],
    schema: &TradeSetupSchema,
    max_offset_atr: f64,
    max_ttl_bars: i64,
) -> Result<EntryChoice, DecisioningError> {
    let (Some(entry), Some(offset_slot), Some(ttl_slot)) = (
        schema.slots.entry_execution,
        schema.slots.limit_offset,
        schema.slots.limit_ttl,
    ) else {
        return Err(DecisioningError::NoEntryExecution);
    };
    if !(max_offset_atr.is_finite() && max_offset_atr > 0.0) {
        return Err(DecisioningError::InvalidParameter(
            "max_limit_offset_atr must be finite and positive",
        ));
    }
    if max_ttl_bars < 1 {
        return Err(DecisioningError::InvalidParameter(
            "max_limit_ttl_bars must be a positive integer",
        ));
    }
    check_strict_signed(values, schema.width())?;
    let order_type = if values[entry] < 0.0 {
        EntryType::Market
    } else {
        EntryType::Limit
    };
    let unit_offset = unit_f64(values[offset_slot]);
    let unit_ttl = unit_f64(values[ttl_slot]);
    let ttl_bars = 1 + ((unit_ttl * max_ttl_bars as f64) as i64).min(max_ttl_bars - 1);
    Ok(EntryChoice {
        order_type,
        limit_offset_atr: unit_offset * max_offset_atr,
        ttl_bars,
    })
}

/// Strict stop, target and management decode. Values must already lie in `[-1, 1]`.
pub fn decode_geometry_choice(
    values: &[f64],
    schema: &TradeSetupSchema,
    allow_ema_exit: bool,
    default_sl_mode: ManagementMode,
    default_tp_mode: TpMode,
    sl_mode_defer_threshold: f64,
    tp_mode_defer_threshold: f64,
) -> Result<GeometryChoice, DecisioningError> {
    check_strict_signed(values, schema.width())?;
    let slot = |index: Option<usize>| index.ok_or(DecisioningError::InvalidParameter("slot"));
    let to_unit = |index: usize| unit_f64(values[index]);
    let s = schema.slots;

    let stop_anchor_fraction = values[slot(s.stop)?] + 1.0;
    let (target_selections, target_fraction) = if schema.flags.has_multi_tp {
        let selections = [
            to_unit(slot(s.tp1)?),
            to_unit(slot(s.tp2)?),
            to_unit(slot(s.tp3)?),
        ];
        (Some(selections), selections[2])
    } else {
        (None, to_unit(slot(s.target)?))
    };
    let simplex_logits = if schema.flags.has_simplex {
        Some((to_unit(slot(s.z1)?), to_unit(slot(s.z2)?)))
    } else {
        None
    };
    let exit_mode = if allow_ema_exit && to_unit(slot(s.exit)?) >= 0.5 {
        ExitMode::Ema21
    } else {
        ExitMode::Structural
    };
    let (sl_mode, sl_mode_explicit) = match s.sl_mode {
        Some(index) => {
            let unit = to_unit(index);
            if (unit - 0.5).abs() >= sl_mode_defer_threshold {
                (ManagementMode::from_unit(unit), true)
            } else {
                (default_sl_mode, false)
            }
        }
        None => (default_sl_mode, false),
    };
    let (tp_mode, tp_mode_explicit) = match s.tp_mode {
        Some(index) => decode_tp_mode(to_unit(index), default_tp_mode, tp_mode_defer_threshold),
        None => (default_tp_mode, false),
    };
    Ok(GeometryChoice {
        stop_anchor_fraction,
        target_fraction,
        target_selections,
        simplex_logits,
        exit_mode,
        sl_mode,
        sl_mode_explicit,
        tp_mode,
        tp_mode_explicit,
    })
}

/// Decodes one trade-setup action as the environment does.
///
/// Width is checked, then finiteness; finite values are clipped to `[-1, 1]`. The category is
/// eligible when it is no-trade or its mask bit is set. `mask` is `None` when no feature row
/// exists, which makes every executable setup inactive. Risk uses float32 unit arithmetic, as
/// the reference does; the stop, target and management coordinates use float64.
pub fn decode_action(
    schema: &TradeSetupSchema,
    action: &[f32],
    mask: Option<&[f32]>,
    params: &TradeSetupParams,
) -> Result<TradeSetupChoice, DecisioningError> {
    check_action(action, schema.width())?;
    if let Some(mask) = mask {
        validate_mask(mask)?;
    }
    let s = schema.slots;
    let raw: Vec<f64> = action
        .iter()
        .map(|value| f64::from(clip_signed(*value)))
        .collect();
    let trade_setup = s
        .trade_setup
        .ok_or(DecisioningError::InvalidParameter("trade_setup"))?;
    let candidate_id = id_from_box(raw[trade_setup])?;
    let status = if candidate_id == NO_TRADE_ID {
        SetupStatus::NoTrade
    } else if mask.is_some_and(|mask| mask[candidate_id] == 1.0) {
        SetupStatus::Active
    } else {
        SetupStatus::Inactive
    };
    let direction = match status {
        SetupStatus::Active => candidate(candidate_id)?.direction,
        _ => 0,
    };

    let entry = if s.entry_execution.is_some() {
        let limits = params
            .entry_limits
            .ok_or(DecisioningError::InvalidParameter("entry_limits"))?;
        decode_execution_choice(&raw, schema, limits.max_offset_atr, limits.max_ttl_bars)?
    } else {
        EntryChoice {
            order_type: EntryType::Market,
            limit_offset_atr: 0.0,
            ttl_bars: 1,
        }
    };

    let geometry = decode_geometry_choice(
        &raw,
        schema,
        params.allow_ema_exit,
        params.default_sl_mode,
        params.config_tp_mode,
        params.sl_mode_defer_threshold,
        params.tp_mode_defer_threshold,
    )?;

    let (r_lo, r_hi) = params.risk_frac_range;
    let risk = s.risk.ok_or(DecisioningError::InvalidParameter("risk"))?;
    let risk_frac = match status {
        SetupStatus::Active => {
            r_lo + f64::from(unit_f32(clip_signed(action[risk]))) * (r_hi - r_lo)
        }
        _ => 0.0,
    };

    // The reference re-derives the simplex logits and the exit from float32 unit values after
    // the geometry decode. Both can differ from the float64 geometry values at the 0.5 boundary.
    let simplex_logits = match (s.z1, s.z2) {
        (Some(z1), Some(z2)) => (
            f64::from(unit_f32(clip_signed(action[z1]))),
            f64::from(unit_f32(clip_signed(action[z2]))),
        ),
        _ => (0.0, 0.0),
    };
    let exit_mode = match s.exit {
        Some(index) if params.allow_ema_exit => {
            if f64::from(unit_f32(clip_signed(action[index]))) >= 0.5 {
                ExitMode::Ema21
            } else {
                ExitMode::Structural
            }
        }
        _ => ExitMode::Structural,
    };

    let (tp_mode, tp_mode_explicit) = if s.tp_mode.is_some() {
        (geometry.tp_mode, geometry.tp_mode_explicit)
    } else if params.allow_agent_tp_mode {
        (params.config_tp_mode, false)
    } else {
        (TpMode::Rr, false)
    };

    Ok(TradeSetupChoice {
        candidate_id,
        status,
        direction,
        risk_frac,
        entry,
        stop_anchor_fraction: geometry.stop_anchor_fraction,
        target_fraction: geometry.target_fraction,
        target_selections: geometry.target_selections.unwrap_or([-1.0, -1.0, -1.0]),
        simplex_logits,
        exit_mode,
        sl_mode: geometry.sl_mode,
        sl_mode_explicit: geometry.sl_mode_explicit,
        tp_mode,
        tp_mode_explicit,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_has_109_entries_and_ids_round_trip() {
        assert_eq!(candidate(NO_TRADE_ID).unwrap().direction, 0);
        for id in 1..TRADE_SETUP_CATEGORY_COUNT {
            let entry = candidate(id).unwrap();
            let resolved = candidate_id(
                entry.idea.unwrap(),
                entry.timeframe.unwrap(),
                entry.direction,
            );
            assert_eq!(resolved, Ok(id));
        }
        assert_eq!(candidate(1).unwrap().direction, 1);
        assert_eq!(candidate(55).unwrap().direction, -1);
        assert!(candidate(TRADE_SETUP_CATEGORY_COUNT).is_err());
    }

    #[test]
    fn slots_round_trip_and_slot_zero_is_no_trade() {
        assert_eq!(slot_semantics(0), Ok((NO_TRADE_ID, EntryType::Market)));
        for id in 1..TRADE_SETUP_CATEGORY_COUNT {
            for entry in [EntryType::Market, EntryType::Limit] {
                let slot = candidate_slot(id, entry).unwrap();
                assert_eq!(slot_semantics(slot as i64), Ok((id, entry)));
            }
        }
        assert!(slot_semantics(CANDIDATE_SLOT_COUNT as i64).is_err());
    }

    #[test]
    fn box_decoder_partitions_the_interval_and_refuses_bad_values() {
        for id in 0..TRADE_SETUP_CATEGORY_COUNT {
            assert_eq!(id_from_box(candidate_center(id).unwrap()), Ok(id));
        }
        assert_eq!(id_from_box(1.0), Ok(TRADE_SETUP_CATEGORY_COUNT - 1));
        assert!(id_from_box(f64::NAN).is_err());
        assert!(id_from_box(1.01).is_err());
    }

    #[test]
    fn masks_must_be_binary_with_no_trade_eligible() {
        let mut mask = vec![0.0_f32; TRADE_SETUP_CATEGORY_COUNT];
        assert!(validate_mask(&mask).is_err());
        mask[0] = 1.0;
        assert_eq!(validate_mask(&mask), Ok(()));
        mask[3] = 0.5;
        assert!(validate_mask(&mask).is_err());
        mask[3] = f32::NAN;
        assert!(validate_mask(&mask).is_err());
        assert!(validate_mask(&mask[1..]).is_err());
    }
}
