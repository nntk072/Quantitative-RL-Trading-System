//! Protective menus and geometry choice of `trading/orders/entries.py::place_strategy_order`.
//!
//! The port covers the stop menu (`trading/orders/stops.py::stop_menu`), the target menu
//! (`trading/orders/targets.py::target_menu` with its `collapse_levels`, `deviation_candidates` and
//! `suffixed_levels` helpers), the multi-target selection (`trading/orders/selection.py`) and the
//! geometry branches of `place_strategy_order`, with the reference's `_with_menus` provenance.
//!
//! The strategy is not ported. Its three reads are inputs ([`StrategySnapshot`]): the candidate
//! list, the optional `sl_reference` value and the optional `manipulation_filter` value. The
//! feature row is an ordered [`MenuRow`]; column order decides tie order and the names of merged
//! levels, so the row must keep the reference's column order.
//!
//! Failure policy: every `ValueError` of the reference is a refusal here, and so is a duplicate
//! column name, which the reference would read as a missing value. A confirmation stamp that is a
//! non-integral or out-of-range number is skipped as a target (fail closed), and a non-numeric stamp
//! on a selected target is refused.
//!
//! The stop audit `sl_candidate_audit` is ported: [`AuditRow`] records every level the stop menu
//! considered, with the reference's reasons, the selected flag and the schema provenance.
//!
//! Recorded divergences: `confirmed_at` is returned as exact epoch nanoseconds rather than an ISO string; a
//! `decision_at_ms` cell that is missing (None or NaN, which this cell model does not tell apart)
//! falls back to the row's index time, where the reference raises for NaN.
//!
//! The steps are pinned by `tests/fixtures/parity/native/decisioning/protective_menus_v1.json`, which the Python reference
//! generates in `tests/integration/parity/test_native_protective_menus_fixture.py`.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use crate::entry_levels::select_index;
use crate::event_identity::FeatureCell;
use crate::DecisioningError;

/// Canonical timeframe order of `trading/orders/timeframes.py`.
const TIMEFRAME_ORDER: [&str; 11] = [
    "M1", "M3", "M5", "M10", "M15", "M30", "H1", "H2", "H4", "D1", "W1",
];
/// Price tolerance of `collapse_levels` without a price increment.
const PRICE_TOLERANCE: f64 = 1e-4;
/// Standard-deviation ladder levels of `features/context/swing_retracement.py::SWING_LEVELS`,
/// with the `level_token` each one contributes to its column name.
const STANDARD_DEVIATION_LEVELS: [(f64, &str); 15] = [
    (1.0, "1"),
    (0.786, "0_786"),
    (0.707, "0_707"),
    (0.5, "0_5"),
    (0.0, "0"),
    (-0.5, "neg_0_5"),
    (-1.0, "neg_1"),
    (-1.5, "neg_1_5"),
    (-2.0, "neg_2"),
    (-2.25, "neg_2_25"),
    (-2.5, "neg_2_5"),
    (-3.0, "neg_3"),
    (-4.0, "neg_4"),
    (-6.0, "neg_6"),
    (-8.0, "neg_8"),
];

/// Candidate level in a menu: `(name, price)` for a stop or target, then the distance from entry.
type Menu = Vec<(String, f64, f64)>;

/// Shared column layout for [`MenuRow`], storing column order and lookup offsets once per schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColumnSchema {
    names: Vec<String>,
    position: HashMap<String, usize>,
}

impl ColumnSchema {
    /// Build a shared schema from ordered column names. Repeated names are refused.
    pub fn new(names: Vec<String>) -> Result<Self, DecisioningError> {
        let mut position = HashMap::with_capacity(names.len());
        for (index, name) in names.iter().enumerate() {
            if position.insert(name.clone(), index).is_some() {
                return Err(DecisioningError::InvalidCandidate(
                    "duplicate feature column",
                ));
            }
        }
        Ok(Self { names, position })
    }

    /// Ordered column names of this schema.
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// One feature row with its column order and the decision time of its index label.
#[derive(Debug, Clone, PartialEq)]
pub struct MenuRow {
    schema: Arc<ColumnSchema>,
    cells: Vec<FeatureCell>,
    decision_ns: Option<i64>,
}

impl MenuRow {
    /// Build a row from its columns in reference order. A repeated column name is refused.
    pub fn new(
        columns: Vec<(String, FeatureCell)>,
        decision_ns: Option<i64>,
    ) -> Result<Self, DecisioningError> {
        let mut names = Vec::with_capacity(columns.len());
        let mut cells = Vec::with_capacity(columns.len());
        for (name, cell) in columns {
            names.push(name);
            cells.push(cell);
        }
        let schema = Arc::new(ColumnSchema::new(names)?);
        Ok(Self {
            schema,
            cells,
            decision_ns,
        })
    }

    /// Build a row reusing a shared [`ColumnSchema`] without reallocating the column index map.
    pub fn from_schema(
        schema: Arc<ColumnSchema>,
        cells: Vec<FeatureCell>,
        decision_ns: Option<i64>,
    ) -> Result<Self, DecisioningError> {
        if cells.len() != schema.names.len() {
            return Err(DecisioningError::InvalidCandidate(
                "feature cell count must match schema column count",
            ));
        }
        Ok(Self {
            schema,
            cells,
            decision_ns,
        })
    }

    pub(crate) fn cell(&self, name: &str) -> Option<FeatureCell> {
        self.schema
            .position
            .get(name)
            .map(|&index| self.cells[index])
    }

    fn has(&self, name: &str) -> bool {
        self.schema.position.contains_key(name)
    }

    /// `finite_level`: a finite number, or `None` when the column is absent, missing or invalid.
    fn level(&self, name: &str) -> Option<f64> {
        match self.cell(name)? {
            FeatureCell::Number(value) if value.is_finite() => Some(value),
            _ => None,
        }
    }

    /// `_flag`: a finite level strictly above zero.
    fn flag(&self, name: &str) -> bool {
        self.level(name).is_some_and(|value| value > 0.0)
    }

    fn names(&self) -> impl Iterator<Item = &str> {
        self.schema.names.iter().map(String::as_str)
    }
}

/// The strategy reads of `place_strategy_order`, each recorded as its value.
#[derive(Debug, Clone, PartialEq)]
pub struct StrategySnapshot {
    /// `strategy.sl_candidates(direction=, row=)`, in the order the strategy yields them.
    pub sl_candidates: Vec<(String, f64)>,
    /// `strategy.sl_reference(direction=, row=)` when the strategy defines it and returns a value.
    pub sl_reference: Option<f64>,
    /// The same strategy method's value at the decision bar, whether or not it is the fallback candidate above. The
    /// entry records it as the stop reference when the placed stop is named `sl_reference` (Python `entry_sl_ref_price`,
    /// `positions/opening.py`). `None` when the strategy does not define it or returns no value.
    pub entry_reference: Option<f64>,
    /// `strategy.manipulation_filter` when set. An absent attribute reads as `"against"`.
    pub manipulation_filter: Option<String>,
}

/// One multi-target slot: disabled, a menu index (an integer) or a continuous value (a float).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TpSelection {
    /// The reference's `None`.
    Disabled,
    /// An integer menu index; a negative index disables the slot.
    Index(i64),
    /// A float: in `[0, 1]` it is a continuous position in the menu, above it a menu index.
    Fraction(f64),
}

/// The trade setup fields that `place_strategy_order` reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SetupRef {
    /// Setup idea, such as `standard_deviation`.
    pub idea: String,
    /// Setup timeframe, which becomes the entry timeframe floor.
    pub setup_timeframe: String,
}

/// Scalar and option parameters of `place_strategy_order`.
#[derive(Debug, Clone, PartialEq)]
pub struct OrderParams {
    pub direction: i64,
    pub entry_price: f64,
    pub min_dist: f64,
    pub sl_fraction: f64,
    pub tp_fraction: f64,
    /// `"ema_21"` selects the EMA exit; any other text selects the structural exit.
    pub exit_mode: String,
    pub buffer_pts: f64,
    pub max_tp_distance: f64,
    pub rr_bounds: Option<(f64, f64)>,
    pub htf: Vec<String>,
    pub entry_timeframe_floor: String,
    pub standard_deviation_timeframes: Option<Vec<String>>,
    pub tp_selections: Option<[TpSelection; 3]>,
    pub tp_z: Option<(f64, f64)>,
    pub allow_multi_tp: bool,
    pub allow_simplex: bool,
    pub target_front_run_pts: f64,
    pub price_increment: Option<f64>,
    pub ema_runner_fraction: f64,
    pub trade_setup: Option<SetupRef>,
}

/// Provenance of one target: the reference's `TargetReference`, with the stamp as nanoseconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetReference {
    pub name: String,
    pub timeframe: String,
    pub original_price: Option<f64>,
    pub adjusted_price: f64,
    pub confirmed_at_ns: Option<i64>,
    /// `"selected"` for a slot in the chosen exit, `"eligible"` otherwise.
    pub reason: &'static str,
    pub sources: Vec<String>,
    pub fallback_reason: Option<&'static str>,
}

/// Schema fields of an early schema-candidate rejection: the reference always records them, and a
/// missing stamp is `None`.
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaAuditFields {
    /// Upper-cased timeframe of the candidate column.
    pub timeframe: String,
    /// Pivot time in milliseconds, when present.
    pub pivot_time_ms: Option<f64>,
    /// Confirmation time in milliseconds, when present.
    pub confirmed_at_ms: Option<f64>,
    /// Age in bars, when present.
    pub age_bars: Option<f64>,
}

/// Provenance of an accepted schema candidate, attached to each audit row that names it.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidateProvenance {
    /// Upper-cased timeframe of the candidate column.
    pub timeframe: String,
    /// Pivot time in milliseconds.
    pub pivot_time_ms: f64,
    /// Confirmation time in milliseconds.
    pub confirmed_at_ms: f64,
    /// Age in bars.
    pub age_bars: f64,
}

/// One row of the reference's `sl_candidate_audit`. A key the reference sets only in some rows is
/// `None` or empty here, so an absent key and a present one are told apart.
#[derive(Debug, Clone, PartialEq)]
pub struct AuditRow {
    /// Level name; a merged level joins its names with `|`.
    pub name: String,
    /// The level before the buffer (the collapsed level for an evaluated stop).
    pub reference_price: f64,
    /// The stop price; NaN on a rejection that has no stop.
    pub stop_price: f64,
    /// The distance from entry; NaN on a rejection that has no stop.
    pub distance: f64,
    /// `eligible` or `rejected`.
    pub status: &'static str,
    /// The rejection reason, or `""` when eligible.
    pub reason: &'static str,
    /// Schema fields, on an early schema-candidate rejection only.
    pub schema: Option<SchemaAuditFields>,
    /// Standard-deviation timeframes, on a standard-deviation rejection only.
    pub timeframes: Option<Vec<String>>,
    /// The timeframe floor, on a floor rejection only.
    pub timeframe_floor: Option<String>,
    /// Whether this row is the chosen stop; set only when the menu is non-empty.
    pub selected: Option<bool>,
    /// Provenance of the schema candidates this row names; empty when there is none.
    pub provenance: Vec<CandidateProvenance>,
}

/// The reference's `OrderGeometry`. Index fields use the reference's `-1` for "none".
#[derive(Debug, Clone, PartialEq)]
pub struct OrderGeometry {
    pub sl_price: Option<f64>,
    pub tp_price: Option<f64>,
    pub sl_ref: String,
    pub tp_ref: String,
    pub sl_buffer: f64,
    pub planned_rr: Option<f64>,
    pub exit_mode: &'static str,
    pub manipulation: &'static str,
    pub n_sl: usize,
    pub n_tp: usize,
    pub rejected: bool,
    pub reject_kind: &'static str,
    pub sl_index: i64,
    pub tp_index: i64,
    pub sl_menu: Vec<(String, f64)>,
    pub tp_menu: Vec<(String, f64)>,
    pub tp1_price: Option<f64>,
    pub tp2_price: Option<f64>,
    pub tp3_price: Option<f64>,
    pub tp1_ref: String,
    pub tp2_ref: String,
    pub tp3_ref: String,
    pub tp_lot_fractions: Vec<f64>,
    pub tp_indices: [Option<usize>; 3],
    pub tp_references: Vec<TargetReference>,
    pub ema_runner_fraction: f64,
    pub sl_candidate_audit: Vec<AuditRow>,
}

impl OrderGeometry {
    /// The reference's constructor defaults, with the fields that every branch sets.
    fn shell(
        sl_buffer: f64,
        exit_mode: &'static str,
        manipulation: &'static str,
        n_sl: usize,
        n_tp: usize,
    ) -> Self {
        Self {
            sl_price: None,
            tp_price: None,
            sl_ref: String::new(),
            tp_ref: String::new(),
            sl_buffer,
            planned_rr: None,
            exit_mode,
            manipulation,
            n_sl,
            n_tp,
            rejected: false,
            reject_kind: "",
            sl_index: -1,
            tp_index: -1,
            sl_menu: Vec::new(),
            tp_menu: Vec::new(),
            tp1_price: None,
            tp2_price: None,
            tp3_price: None,
            tp1_ref: String::new(),
            tp2_ref: String::new(),
            tp3_ref: String::new(),
            tp_lot_fractions: Vec::new(),
            tp_indices: [None; 3],
            tp_references: Vec::new(),
            ema_runner_fraction: 0.0,
            sl_candidate_audit: Vec::new(),
        }
    }
}

fn check_increment(price_increment: f64) -> Result<(), DecisioningError> {
    if price_increment.is_finite() && price_increment > 0.0 {
        Ok(())
    } else {
        Err(DecisioningError::InvalidParameter(
            "price_increment must be finite and positive",
        ))
    }
}

fn upper(timeframe: &str) -> String {
    timeframe.to_ascii_uppercase()
}

fn timeframe_index(timeframe: &str) -> Result<usize, DecisioningError> {
    let upper = upper(timeframe);
    TIMEFRAME_ORDER
        .iter()
        .position(|known| *known == upper)
        .ok_or(DecisioningError::InvalidParameter("unknown timeframe"))
}

/// `source_timeframe`: the candle timeframe of a reference, or `""` for session and day levels,
/// which have no single candle timeframe. `entries.py` uses this for `TargetReference.timeframe`.
fn source_timeframe(reference_name: &str) -> &'static str {
    let head = reference_name.split('|').next().unwrap_or("");
    if head.is_empty() {
        return "";
    }
    if ["asian_", "london_", "prev_day_", "ctx_prev_week_"]
        .iter()
        .any(|prefix| head.starts_with(prefix))
    {
        return "";
    }
    reference_timeframe(reference_name)
}

/// `reference_timeframe`: the calendar or candle timeframe of a named reference.
fn reference_timeframe(reference_name: &str) -> &'static str {
    let head = reference_name.split('|').next().unwrap_or("");
    for timeframe in TIMEFRAME_ORDER {
        if head
            .strip_prefix(timeframe)
            .is_some_and(|rest| rest.starts_with('_'))
        {
            return timeframe;
        }
    }
    if ["prev_day_", "ctx_prev_day_", "yesterday_"]
        .iter()
        .any(|prefix| head.starts_with(prefix))
    {
        return "D1";
    }
    if ["lastweek_", "ctx_prev_week_"]
        .iter()
        .any(|prefix| head.starts_with(prefix))
    {
        return "W1";
    }
    if ["asian_", "london_"]
        .iter()
        .any(|prefix| head.starts_with(prefix))
    {
        return "D1";
    }
    "M1"
}

/// `_timeframe_rank_for_stop` and `reference_timeframe_index`: the rank of a reference's timeframe.
fn reference_rank(reference_name: &str) -> usize {
    let timeframe = reference_timeframe(reference_name);
    TIMEFRAME_ORDER
        .iter()
        .position(|known| *known == timeframe)
        .unwrap_or(0)
}

/// `manipulation_state`: `done` after the PO3 end, `against` during the manipulation, else `none`.
fn manipulation_state(row: &MenuRow) -> &'static str {
    if row.flag("po3_manipulation_end") {
        "done"
    } else if row.flag("po3_manipulation_active") {
        "against"
    } else {
        "none"
    }
}

/// `stop_buffer`: the buffer clamped at zero. `max(buffer, 0.0)` keeps NaN, as the reference does.
fn stop_buffer(buffer_pts: f64) -> f64 {
    if 0.0 > buffer_pts {
        0.0
    } else {
        buffer_pts
    }
}

/// `collapse_levels`: merges prices within `1e-4` (or on the same tick) and joins their names.
fn collapse_levels(items: &[(String, f64)], price_increment: Option<f64>) -> Vec<(String, f64)> {
    let mut groups: Vec<(String, f64)> = Vec::new();
    let mut keys: Vec<f64> = Vec::new();
    for (name, price) in items {
        let px = *price;
        if !px.is_finite() {
            continue;
        }
        let key = match price_increment {
            Some(increment) => (px / increment).round_ties_even(),
            None => px,
        };
        let mut merged = false;
        for index in 0..groups.len() {
            let same_level = match price_increment {
                Some(_) => key == keys[index],
                None => (px - groups[index].1).abs() <= PRICE_TOLERANCE,
            };
            if same_level {
                let already = groups[index].0.split('|').any(|part| part == name);
                if !already {
                    groups[index].0 = format!("{}|{}", groups[index].0, name);
                }
                merged = true;
                break;
            }
        }
        if !merged {
            groups.push((name.clone(), px));
            keys.push(key);
        }
    }
    groups
}

/// `_deviation_level_columns` with `deviation_candidates`: standard-deviation columns in column
/// order. Each column takes the first ladder level whose name it ends with, and only levels at or
/// above the minimum (`-4`, or `-8` for extreme extensions) are kept.
fn deviation_candidates(row: &MenuRow, allow_extreme_extension: bool) -> Vec<(String, f64)> {
    let minimum = if allow_extreme_extension { -8.0 } else { -4.0 };
    let mut out = Vec::new();
    for column in row.names() {
        for (level, token) in STANDARD_DEVIATION_LEVELS {
            let name = format!("standard_deviation_level_{token}_price");
            if column == name || column.ends_with(&format!("_{name}")) {
                if level >= minimum {
                    if let Some(value) = row.level(column) {
                        out.push((column.to_string(), value));
                    }
                }
                break;
            }
        }
    }
    out
}

/// `suffixed_levels`: finite values of columns equal to, or ending with `_` and, one of the suffixes.
fn suffixed_levels(row: &MenuRow, suffixes: &[&str]) -> Vec<(String, f64)> {
    let mut found = Vec::new();
    for column in row.names() {
        let matches = suffixes
            .iter()
            .any(|suffix| column == *suffix || column.ends_with(&format!("_{suffix}")));
        if matches {
            if let Some(value) = row.level(column) {
                found.push((column.to_string(), value));
            }
        }
    }
    found
}

/// The active flag that gates an order-block column: its stem without `_low` or `_high`, plus
/// `_active`.
fn active_name(column: &str) -> String {
    let base = column.strip_suffix("_low").unwrap_or(column);
    let base = base.strip_suffix("_high").unwrap_or(base);
    format!("{base}_active")
}

/// The decision time in milliseconds: the `decision_at_ms` column when present, else the row's
/// index label as nanoseconds floored to milliseconds.
fn decision_ms(row: &MenuRow) -> Result<Option<i64>, DecisioningError> {
    match row.cell("decision_at_ms") {
        Some(FeatureCell::Number(value)) if value.is_finite() => {
            let truncated = value.trunc();
            if !(-(2f64.powi(63))..2f64.powi(63)).contains(&truncated) {
                return Err(DecisioningError::InvalidCandidate(
                    "decision_at_ms is outside i64",
                ));
            }
            return Ok(Some(truncated as i64));
        }
        Some(FeatureCell::Number(_)) | Some(FeatureCell::Invalid) => {
            return Err(DecisioningError::InvalidCandidate(
                "decision_at_ms is not a finite number",
            ))
        }
        Some(FeatureCell::Missing) | None => {}
    }
    Ok(row
        .decision_ns
        .map(|nanoseconds| nanoseconds.div_euclid(1_000_000)))
}

/// A whole-nanosecond stamp carried in a float cell, or `None` when it is not one exactly.
fn exact_ns(value: f64) -> Option<i64> {
    let in_range = (-(2f64.powi(63))..2f64.powi(63)).contains(&value);
    if value.is_finite() && value.fract() == 0.0 && in_range {
        Some(value as i64)
    } else {
        None
    }
}

struct StopInputs<'a> {
    direction: i64,
    entry_price: f64,
    min_dist: f64,
    buffer: f64,
    manipulation: &'static str,
    htf: &'a [String],
    min_timeframe: &'a str,
    standard_deviation_timeframes: Option<&'a [String]>,
    price_increment: Option<f64>,
}

/// A rejection that has no stop price: the reference records NaN for the stop and the distance.
fn unpriced(name: &str, reference_price: f64, reason: &'static str) -> AuditRow {
    AuditRow {
        name: name.to_string(),
        reference_price,
        stop_price: f64::NAN,
        distance: f64::NAN,
        status: "rejected",
        reason,
        schema: None,
        timeframes: None,
        timeframe_floor: None,
        selected: None,
        provenance: Vec::new(),
    }
}

/// The reason a schema candidate is rejected, or `""` when it is accepted, in the reference's
/// order: the decision time, the provenance stamps, the age, then the confirmation order.
fn schema_reason(
    decision: Option<i64>,
    pivot: Option<f64>,
    confirmed: Option<f64>,
    age: Option<f64>,
) -> &'static str {
    let Some(decision) = decision else {
        return "missing_decision_time";
    };
    let (Some(pivot), Some(confirmed)) = (pivot, confirmed) else {
        return "missing_provenance";
    };
    let Some(_) = age.filter(|age| *age >= 0.0) else {
        return "invalid_age";
    };
    if pivot > confirmed || confirmed > decision as f64 {
        "unconfirmed_or_future_reference"
    } else {
        ""
    }
}

/// The rows of `before` whose name `after` no longer has, sorted by name, each with the first
/// level of that name in `before`: the reference's set difference of names.
fn dropped(before: &[(String, f64)], after: &[(String, f64)]) -> Vec<(String, f64)> {
    let kept: HashSet<&str> = after.iter().map(|(name, _)| name.as_str()).collect();
    let lost: BTreeSet<&str> = before
        .iter()
        .map(|(name, _)| name.as_str())
        .filter(|name| !kept.contains(name))
        .collect();
    lost.into_iter()
        .filter_map(|name| {
            before
                .iter()
                .find(|(candidate, _)| candidate == name)
                .map(|(_, level)| (name.to_string(), *level))
        })
        .collect()
}

/// `stop_menu`: the structural stops on the correct side and at least `min_dist` away, nearest
/// first, and the audit of every level it considered (`sl_candidate_audit`), in the reference's
/// order: the early rejections, the manipulation filter, then each remaining level's eligibility.
/// Each audited name carries the provenance of its schema candidates.
fn stop_menu(
    strategy: &StrategySnapshot,
    row: &MenuRow,
    input: &StopInputs,
) -> Result<(Menu, Vec<AuditRow>), DecisioningError> {
    let direction = input.direction;
    if direction != 1 && direction != -1 {
        return Err(DecisioningError::InvalidParameter(
            "direction must be -1 or 1",
        ));
    }
    if let Some(increment) = input.price_increment {
        check_increment(increment)?;
    }
    for timeframe in input.htf {
        timeframe_index(timeframe)?;
    }
    let long = direction == 1;
    let mut audit: Vec<AuditRow> = Vec::new();
    let mut candidate_meta: HashMap<String, CandidateProvenance> = HashMap::new();
    let mut raw: Vec<(String, f64)> = strategy.sl_candidates.clone();
    let sweep_name = if long {
        "sweep_low_wick"
    } else {
        "sweep_high_wick"
    };
    let sweep_flag = if long { "sweep_low" } else { "sweep_high" };
    let mut sweep_anchor: Option<(String, f64)> = if row.flag(sweep_flag) {
        row.level(sweep_name)
            .map(|value| (sweep_name.to_string(), value))
    } else {
        None
    };
    if raw.is_empty() {
        if let Some(reference) = strategy.sl_reference {
            if reference.is_finite() {
                raw.push(("sl_reference".to_string(), reference));
            }
        }
    }
    let swing = if long {
        "last_swing_low"
    } else {
        "last_swing_high"
    };
    let side = if long { "low" } else { "high" };
    let mut candidate_schema_active = false;
    for timeframe in input.htf {
        let tf_up = upper(timeframe);
        let prefix = format!("{tf_up}_swing_{side}_candidate_");
        let has_schema = (1..=3).any(|slot| row.has(&format!("{prefix}{slot}")));
        if has_schema {
            candidate_schema_active = true;
            let decision = decision_ms(row)?;
            for slot in 1..=3 {
                let name = format!("{prefix}{slot}");
                let Some(level) = row.level(&name) else {
                    continue;
                };
                let pivot = row.level(&format!("{name}_pivot_time_ms"));
                let confirmed = row.level(&format!("{name}_confirmed_at_ms"));
                let age = row.level(&format!("{name}_age_bars"));
                let reason = schema_reason(decision, pivot, confirmed, age);
                if !reason.is_empty() {
                    audit.push(AuditRow {
                        schema: Some(SchemaAuditFields {
                            timeframe: tf_up.clone(),
                            pivot_time_ms: pivot,
                            confirmed_at_ms: confirmed,
                            age_bars: age,
                        }),
                        ..unpriced(&name, level, reason)
                    });
                    continue;
                }
                raw.push((name.clone(), level));
                if let (Some(pivot_time_ms), Some(confirmed_at_ms), Some(age_bars)) =
                    (pivot, confirmed, age)
                {
                    candidate_meta.insert(
                        name,
                        CandidateProvenance {
                            timeframe: tf_up.clone(),
                            pivot_time_ms,
                            confirmed_at_ms,
                            age_bars,
                        },
                    );
                }
            }
        } else {
            let level = row
                .level(&format!("{tf_up}_{swing}"))
                .or_else(|| (tf_up == "M1").then(|| row.level(swing)).flatten());
            if let Some(level) = level {
                raw.push((format!("{tf_up}_{swing}"), level));
            }
            if tf_up == "M1" {
                for slot in 1..=24 {
                    if let Some(older) = row.level(&format!("swing_{side}_unswept_{slot}")) {
                        raw.push((format!("M1_swing_{side}_unswept_{slot}"), older));
                    }
                }
            }
        }
    }
    let side_names: [&str; 7] = if long {
        [
            "london_low",
            "asian_low",
            "prev_day_low",
            "ctx_prev_day_low",
            "ctx_prev_week_low",
            "yesterday_low",
            "lastweek_low",
        ]
    } else {
        [
            "london_high",
            "asian_high",
            "prev_day_high",
            "ctx_prev_day_high",
            "ctx_prev_week_high",
            "yesterday_high",
            "lastweek_high",
        ]
    };
    for name in side_names {
        if let Some(level) = row.level(name) {
            raw.push((name.to_string(), level));
        }
    }
    let ob_stem = if long { "ob_bull_low" } else { "ob_bear_high" };
    for column in row.names() {
        if (column == ob_stem || column.ends_with(&format!("_{ob_stem}")))
            && row.flag(&active_name(column))
        {
            if let Some(level) = row.level(column) {
                raw.push((column.to_string(), level));
            }
        }
    }
    raw.extend(deviation_candidates(row, false));
    // Only the level-1 standard-deviation stop is allowed; the others are refused.
    let is_deviation = |name: &str| name.contains("standard_deviation_level_");
    let is_level_one = |name: &str| {
        name == "standard_deviation_level_1_price"
            || name.ends_with("_standard_deviation_level_1_price")
    };
    for (name, level) in raw
        .iter()
        .filter(|(name, _)| is_deviation(name) && !is_level_one(name))
    {
        audit.push(unpriced(
            name,
            *level,
            "standard_deviation_stop_level_must_be_1",
        ));
    }
    raw.retain(|(name, _)| !is_deviation(name) || is_level_one(name));
    let minimum_rank = timeframe_index(input.min_timeframe)?;
    let normalized_floor = upper(input.min_timeframe);
    let sd_timeframes: Vec<String> = input
        .standard_deviation_timeframes
        .unwrap_or(&[])
        .iter()
        .map(|timeframe| upper(timeframe))
        .collect();
    if !sd_timeframes.is_empty() {
        let expected: Vec<String> = sd_timeframes
            .iter()
            .map(|timeframe| {
                if timeframe == "M1" {
                    "standard_deviation_level_1_price".to_string()
                } else {
                    format!("{timeframe}_standard_deviation_level_1_price")
                }
            })
            .collect();
        if let Some((name, level)) = sweep_anchor.take() {
            audit.push(AuditRow {
                timeframes: Some(sd_timeframes.clone()),
                ..unpriced(
                    &name,
                    level,
                    "standard_deviation_entry_requires_level_1_stop",
                )
            });
        }
        for (name, level) in raw.iter().filter(|(name, _)| !expected.contains(name)) {
            audit.push(AuditRow {
                timeframes: Some(sd_timeframes.clone()),
                ..unpriced(
                    name,
                    *level,
                    "standard_deviation_entry_requires_level_1_stop",
                )
            });
        }
        raw.retain(|(name, _)| expected.contains(name));
    }
    if let Some((name, level)) = sweep_anchor.clone() {
        if reference_rank(&name) < minimum_rank {
            audit.push(AuditRow {
                timeframe_floor: Some(normalized_floor.clone()),
                ..unpriced(&name, level, "below_entry_timeframe_floor")
            });
            sweep_anchor = None;
        }
    }
    if let Some(anchor) = sweep_anchor {
        // A live sweep is the invalidation event for this setup and replaces every other level.
        for (name, level) in raw.iter().filter(|(name, _)| *name != anchor.0) {
            audit.push(unpriced(name, *level, "active_sweep_wick_is_stop_anchor"));
        }
        raw = vec![anchor];
    }
    let smt_timeframes: Vec<String> = input.htf.iter().map(|timeframe| upper(timeframe)).collect();
    let smt_bullish = row.flag("smt_bullish")
        || smt_timeframes
            .iter()
            .any(|tf| row.flag(&format!("{tf}_smt_bullish")));
    let smt_bearish = row.flag("smt_bearish")
        || smt_timeframes
            .iter()
            .any(|tf| row.flag(&format!("{tf}_smt_bearish")));
    if (long && smt_bullish) || (!long && smt_bearish) {
        for item in &mut raw {
            if item.0 == swing {
                item.0 = "smt_swing".to_string();
            }
        }
    }
    let before_floor = raw.clone();
    if sd_timeframes.is_empty() {
        raw.retain(|(name, _)| reference_rank(name) >= minimum_rank);
    }
    for (name, level) in dropped(&before_floor, &raw) {
        audit.push(AuditRow {
            timeframe_floor: Some(normalized_floor.clone()),
            ..unpriced(&name, level, "below_entry_timeframe_floor")
        });
    }
    let manipulation_filter = strategy.manipulation_filter.as_deref().unwrap_or("against");
    let before_filter = raw.clone();
    if input.manipulation == "against" {
        if manipulation_filter == "against" {
            raw.retain(|(name, _)| !name.contains("ifvg") && !name.contains("fvg"));
        } else if manipulation_filter == "follow" {
            raw.retain(|(name, _)| name.contains("ifvg") || name.contains("fvg"));
        }
    }
    for (name, level) in dropped(&before_filter, &raw) {
        audit.push(unpriced(&name, level, "manipulation_filter"));
    }
    let collapse_increment = if candidate_schema_active {
        input.price_increment
    } else {
        None
    };
    let collapsed = collapse_levels(&raw, collapse_increment);
    let entry = input.entry_price;
    let mut menu: Menu = Vec::new();
    for (name, level) in collapsed {
        let mut stop = if long {
            level - input.buffer
        } else {
            level + input.buffer
        };
        if let Some(increment) = input.price_increment {
            let units = stop / increment;
            stop = if long {
                (units + 1e-10).floor() * increment
            } else {
                (units - 1e-10).ceil() * increment
            };
        }
        let distance = (entry - stop).abs();
        let reason = if (long && stop >= entry) || (!long && stop <= entry) {
            "wrong_side"
        } else if distance + 1e-12 < input.min_dist {
            "below_min_distance"
        } else {
            ""
        };
        audit.push(AuditRow {
            name: name.clone(),
            reference_price: level,
            stop_price: stop,
            distance,
            status: if reason.is_empty() {
                "eligible"
            } else {
                "rejected"
            },
            reason,
            schema: None,
            timeframes: None,
            timeframe_floor: None,
            selected: None,
            provenance: Vec::new(),
        });
        if reason.is_empty() {
            menu.push((name, stop, distance));
        }
    }
    menu.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal));
    for item in &mut audit {
        let provenance: Vec<CandidateProvenance> = item
            .name
            .split('|')
            .filter_map(|part| candidate_meta.get(part).cloned())
            .collect();
        if !provenance.is_empty() {
            item.provenance = provenance;
        }
    }
    Ok((menu, audit))
}

struct TargetInputs<'a> {
    direction: i64,
    entry_price: f64,
    stop_dist: f64,
    max_tp_distance: f64,
    rr_bounds: Option<(f64, f64)>,
    htf: &'a [String],
    front_run_pts: f64,
    price_increment: Option<f64>,
}

/// `target_menu`: take-profit levels beyond the stop distance and within the room cap, preferring
/// those inside the reward-risk window when any is inside it. Sorted nearest first.
fn target_menu(
    row: &MenuRow,
    input: &TargetInputs,
    source_prices: &mut HashMap<String, f64>,
) -> Result<Menu, DecisioningError> {
    let direction = input.direction;
    if direction != 1 && direction != -1 {
        return Err(DecisioningError::InvalidParameter(
            "direction must be -1 or 1",
        ));
    }
    if !(input.front_run_pts.is_finite() && input.front_run_pts >= 0.0) {
        return Err(DecisioningError::InvalidParameter(
            "front_run_pts must be finite and nonnegative",
        ));
    }
    if let Some(increment) = input.price_increment {
        check_increment(increment)?;
    }
    for timeframe in input.htf {
        timeframe_index(timeframe)?;
    }
    let long = direction == 1;
    let names: [&str; 6] = if long {
        [
            "last_swing_high",
            "asian_high",
            "london_high",
            "prev_day_high",
            "ctx_prev_week_high",
            "sweep_high_level",
        ]
    } else {
        [
            "last_swing_low",
            "asian_low",
            "london_low",
            "prev_day_low",
            "ctx_prev_week_low",
            "sweep_low_level",
        ]
    };
    let gap_suffixes: [&str; 2] = if long {
        ["ifvg_bear_low", "fvg_bear_low"]
    } else {
        ["ifvg_bull_high", "fvg_bull_high"]
    };
    let swing = if long {
        "last_swing_high"
    } else {
        "last_swing_low"
    };
    let ob_stem = if long { "ob_bear_high" } else { "ob_bull_low" };
    let mut raw: Vec<(String, f64)> = Vec::new();
    for name in names {
        if let Some(level) = row.level(name) {
            raw.push((name.to_string(), level));
        }
    }
    for timeframe in input.htf {
        let name = format!("{}_{swing}", upper(timeframe));
        if let Some(level) = row.level(&name) {
            raw.push((name, level));
        }
    }
    for column in row.names() {
        if (column == ob_stem || column.ends_with(&format!("_{ob_stem}")))
            && row.level(&active_name(column)) == Some(1.0)
        {
            if let Some(level) = row.level(column) {
                raw.push((column.to_string(), level));
            }
        }
    }
    raw.extend(suffixed_levels(row, &gap_suffixes));
    raw.extend(deviation_candidates(row, true));
    for (name, price) in &raw {
        source_prices.insert(name.clone(), *price);
    }
    let mut available: Vec<(String, f64)> = Vec::new();
    for (name, level) in raw {
        let keep = match row.cell(&format!("{name}_confirmed_at")) {
            None | Some(FeatureCell::Missing) => true,
            Some(FeatureCell::Invalid) => false,
            Some(FeatureCell::Number(value)) => match (row.decision_ns, exact_ns(value)) {
                (Some(decision), Some(confirmed)) => confirmed <= decision,
                _ => false,
            },
        };
        if keep {
            available.push((name, level));
        }
    }
    let room = input.max_tp_distance;
    let (rr_lo, rr_hi) = input
        .rr_bounds
        .unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    let entry = input.entry_price;
    let mut ranked: Vec<(String, f64, f64, bool)> = Vec::new();
    for (name, level) in collapse_levels(&available, None) {
        let mut level = level;
        if input.front_run_pts != 0.0 {
            level -= direction as f64 * input.front_run_pts;
        }
        if let Some(increment) = input.price_increment {
            let units = level / increment;
            level = if long {
                (units + 1e-10).floor() * increment
            } else {
                (units - 1e-10).ceil() * increment
            };
        }
        if (long && level <= entry) || (!long && level >= entry) {
            continue;
        }
        let distance = (level - entry).abs();
        if distance + 1e-12 < input.stop_dist {
            continue;
        }
        if room.is_finite() && distance > room + 1e-9 {
            continue;
        }
        let implied = if input.stop_dist > 1e-12 {
            distance / input.stop_dist
        } else {
            f64::INFINITY
        };
        let in_window = rr_lo - 1e-9 <= implied && implied <= rr_hi + 1e-9;
        ranked.push((name, level, distance, in_window));
    }
    let legal: Vec<&(String, f64, f64, bool)> = ranked.iter().filter(|item| item.3).collect();
    let mut menu: Menu = if legal.is_empty() {
        ranked
            .iter()
            .map(|(name, level, distance, _)| (name.clone(), *level, *distance))
            .collect()
    } else {
        legal
            .iter()
            .map(|(name, level, distance, _)| (name.clone(), *level, *distance))
            .collect()
    };
    if input.price_increment.is_some() || input.front_run_pts != 0.0 {
        let items: Vec<(String, f64)> = menu
            .iter()
            .map(|(name, level, _)| (name.clone(), *level))
            .collect();
        menu = collapse_levels(&items, None)
            .into_iter()
            .map(|(name, price)| {
                let distance = (price - entry).abs();
                (name, price, distance)
            })
            .collect();
    }
    menu.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal));
    Ok(menu)
}

/// `_decode_single_slot`: a disabled, negative or NaN slot is `None`; an index is clipped to the
/// menu. A float at or below one is a continuous position in the menu.
fn decode_slot(value: TpSelection, menu_size: usize) -> Option<usize> {
    match value {
        TpSelection::Disabled => None,
        TpSelection::Index(index) => {
            if index < 0 {
                None
            } else {
                Some((index as usize).min(menu_size - 1))
            }
        }
        TpSelection::Fraction(fraction) => {
            if fraction.is_nan() || fraction < 0.0 {
                None
            } else if fraction <= 1.0 {
                Some(((fraction * menu_size as f64).trunc() as usize).min(menu_size - 1))
            } else {
                Some((fraction.trunc() as usize).min(menu_size - 1))
            }
        }
    }
}

/// `decode_tp_selections`: slot-preserving menu indices, with TP3 required and the order fixed.
fn decode_tp_selections(raw: [TpSelection; 3], menu_size: usize) -> [Option<usize>; 3] {
    if menu_size == 0 {
        return [None; 3];
    }
    let mut s1 = decode_slot(raw[0], menu_size);
    let mut s2 = decode_slot(raw[1], menu_size);
    let mut s3 = decode_slot(raw[2], menu_size);
    if s1.is_none() && s2.is_none() && s3.is_none() {
        return [None, None, Some(0)];
    }
    if s3.is_none() {
        let mut candidates: Vec<(usize, usize)> = Vec::new();
        if let Some(value) = s1 {
            candidates.push((1, value));
        }
        if let Some(value) = s2 {
            candidates.push((2, value));
        }
        if let Some((slot, value)) = candidates
            .iter()
            .copied()
            .max_by_key(|(slot, value)| (*value, *slot))
        {
            s3 = Some(value);
            if slot == 1 {
                s1 = None;
                if s2.is_some_and(|other| other >= value) {
                    s2 = None;
                }
            } else {
                s2 = None;
                if s1.is_some_and(|other| other >= value) {
                    s1 = None;
                }
            }
        }
    }
    if let (Some(a), Some(b)) = (s1, s2) {
        if a == b {
            s1 = None;
        }
    }
    if let (Some(a), Some(b)) = (s2, s3) {
        if a == b {
            s2 = None;
        }
    }
    if let (Some(a), Some(b)) = (s1, s3) {
        if a == b {
            s1 = None;
        }
    }
    if let (Some(a), Some(b)) = (s1, s2) {
        if a >= b {
            s1 = None;
        }
    }
    if let (Some(a), Some(b)) = (s2, s3) {
        if a >= b {
            s2 = None;
        }
    }
    if let (Some(a), Some(b)) = (s1, s3) {
        if a >= b {
            s1 = None;
        }
    }
    if s3.is_none() {
        s3 = Some(0);
    }
    [s1, s2, s3]
}

/// `decode_tp_fractions`: a softmax over two logits and a zero third logit, restricted to the active
/// slots and renormalized. The result has one fraction per active slot, in slot order.
fn decode_tp_fractions(z1: f64, z2: f64, active: [bool; 3]) -> Vec<f64> {
    let mut m = z1;
    if z2 > m {
        m = z2;
    }
    if 0.0 > m {
        m = 0.0;
    }
    let e1 = (z1 - m).exp();
    let e2 = (z2 - m).exp();
    let e3 = (-m).exp();
    let denom = e1 + e2 + e3;
    let fractions = [e1 / denom, e2 / denom, e3 / denom];
    let kept: Vec<f64> = (0..3)
        .filter(|slot| active[*slot])
        .map(|slot| fractions[slot])
        .collect();
    if kept.is_empty() {
        return vec![1.0];
    }
    let total: f64 = kept.iter().sum();
    if total <= 1e-12 {
        let count = kept.len() as f64;
        return kept.iter().map(|_| 1.0 / count).collect();
    }
    kept.iter().map(|fraction| fraction / total).collect()
}

/// `_with_menus`: attaches both ladders and the per-target provenance.
#[derive(Clone, Copy)]
struct Provenance<'a> {
    row: Option<&'a MenuRow>,
    source: &'a HashMap<String, f64>,
    fallback: Option<&'static str>,
}

fn with_menus(
    mut geometry: OrderGeometry,
    stops: &[(String, f64, f64)],
    audit: &[AuditRow],
    targets: &[(String, f64, f64)],
    provenance: Provenance,
) -> Result<OrderGeometry, DecisioningError> {
    geometry.sl_candidate_audit = audit.to_vec();
    let mut selected: HashSet<usize> = geometry.tp_indices.iter().flatten().copied().collect();
    if selected.is_empty() && geometry.tp_index >= 0 && geometry.exit_mode != "ema_21" {
        selected.insert(geometry.tp_index as usize);
    }
    let mut references = Vec::with_capacity(targets.len());
    for (index, (name, price, _)) in targets.iter().enumerate() {
        let first = name.split('|').next().unwrap_or("");
        let confirmed_at_ns = match provenance
            .row
            .and_then(|row| row.cell(&format!("{first}_confirmed_at")))
        {
            None | Some(FeatureCell::Missing) => None,
            Some(FeatureCell::Number(value)) => Some(exact_ns(value).ok_or(
                DecisioningError::InvalidCandidate("confirmation stamp is not whole nanoseconds"),
            )?),
            Some(FeatureCell::Invalid) => {
                return Err(DecisioningError::InvalidCandidate(
                    "confirmation stamp is not a time",
                ))
            }
        };
        references.push(TargetReference {
            name: name.clone(),
            timeframe: source_timeframe(name).to_string(),
            original_price: provenance.source.get(first).copied(),
            adjusted_price: *price,
            confirmed_at_ns,
            reason: if selected.contains(&index) {
                "selected"
            } else {
                "eligible"
            },
            sources: name.split('|').map(str::to_string).collect(),
            fallback_reason: provenance.fallback,
        });
    }
    geometry.sl_menu = stops
        .iter()
        .map(|(name, price, _)| (name.clone(), *price))
        .collect();
    geometry.tp_menu = targets
        .iter()
        .map(|(name, price, _)| (name.clone(), *price))
        .collect();
    geometry.tp_references = references;
    Ok(geometry)
}

/// Selection triple of a multi-target call: the explicit selections, or the single fraction in
/// every slot.
fn selection_triple(params: &OrderParams) -> [TpSelection; 3] {
    params
        .tp_selections
        .unwrap_or([TpSelection::Fraction(params.tp_fraction); 3])
}

/// `place_strategy_order`: the stop menu, the target menu and the geometry branch that the
/// reference takes for the given exit mode and selections.
pub fn place_strategy_order(
    strategy: &StrategySnapshot,
    row: &MenuRow,
    params: &OrderParams,
) -> Result<OrderGeometry, DecisioningError> {
    place_strategy_order_with_stop_bands(strategy, row, params, None)
}

pub fn place_strategy_order_with_stop_bands(
    strategy: &StrategySnapshot,
    row: &MenuRow,
    params: &OrderParams,
    stop_bands: Option<&[(f64, Option<f64>)]>,
) -> Result<OrderGeometry, DecisioningError> {
    let mode: &'static str = if params.exit_mode == "ema_21" {
        "ema_21"
    } else {
        "structural"
    };
    let runner = params.ema_runner_fraction;
    if !(0.0..1.0).contains(&runner) {
        return Err(DecisioningError::InvalidParameter(
            "ema_runner_fraction must be in [0, 1)",
        ));
    }
    let (floor, sd_timeframes): (String, Option<Vec<String>>) = match &params.trade_setup {
        Some(setup) => (
            setup.setup_timeframe.clone(),
            (setup.idea == "standard_deviation").then(|| vec![setup.setup_timeframe.clone()]),
        ),
        None => (
            params.entry_timeframe_floor.clone(),
            params.standard_deviation_timeframes.clone(),
        ),
    };
    let state = manipulation_state(row);
    let buffer = stop_buffer(params.buffer_pts);
    let stop_inputs = StopInputs {
        direction: params.direction,
        entry_price: params.entry_price,
        min_dist: params.min_dist,
        buffer,
        manipulation: state,
        htf: &params.htf,
        min_timeframe: &floor,
        standard_deviation_timeframes: sd_timeframes.as_deref(),
        price_increment: params.price_increment,
    };
    let (mut stops, mut audit) = stop_menu(strategy, row, &stop_inputs)?;
    let no_source: HashMap<String, f64> = HashMap::new();
    if stops.is_empty() {
        let mut geometry = OrderGeometry::shell(buffer, mode, state, 0, 0);
        geometry.rejected = true;
        geometry.reject_kind = "sl";
        return with_menus(
            geometry,
            &stops,
            &audit,
            &[],
            Provenance {
                row: None,
                source: &no_source,
                fallback: None,
            },
        );
    }
    let anchor_dist = stops
        .iter()
        .find(|(name, _, _)| name == "sl_reference")
        .map_or(stops[0].2, |(_, _, distance)| *distance);
    if let Some(bands) = stop_bands {
        stops.retain(|(_, _, distance)| {
            bands
                .iter()
                .any(|&(lo, hi)| *distance >= lo && hi.is_none_or(|h| *distance < h))
        });
        if stops.is_empty() {
            let mut geometry = OrderGeometry::shell(buffer, mode, state, 0, 0);
            geometry.rejected = true;
            geometry.reject_kind = "pattern";
            return with_menus(
                geometry,
                &stops,
                &audit,
                &[],
                Provenance {
                    row: None,
                    source: &no_source,
                    fallback: None,
                },
            );
        }
    }
    let sl_at = if anchor_dist > 1e-12 {
        let desired = clip_nonnegative(params.sl_fraction) * anchor_dist;
        let mut best = 0usize;
        let mut best_key = (stops[0].2 - desired).abs();
        for (index, stop) in stops.iter().enumerate().skip(1) {
            let key = (stop.2 - desired).abs();
            if key < best_key {
                best = index;
                best_key = key;
            }
        }
        best
    } else {
        0
    };
    let (sl_name, sl_price, sl_dist) = stops[sl_at].clone();
    for item in &mut audit {
        item.selected = Some(item.status == "eligible" && item.name == sl_name);
    }
    let entry = params.entry_price;
    let mut source_prices: HashMap<String, f64> = HashMap::new();
    let target_inputs = TargetInputs {
        direction: params.direction,
        entry_price: entry,
        stop_dist: sl_dist,
        max_tp_distance: params.max_tp_distance,
        rr_bounds: params.rr_bounds,
        htf: &params.htf,
        front_run_pts: params.target_front_run_pts,
        price_increment: params.price_increment,
    };
    let targets = target_menu(row, &target_inputs, &mut source_prices)?;
    let mut fallback: Option<&'static str> = None;
    if let Some((lo, hi)) = params.rr_bounds {
        if !targets.is_empty()
            && sl_dist > 1e-12
            && !targets.iter().any(|(_, _, distance)| {
                let ratio = distance / sl_dist;
                lo <= ratio && ratio <= hi
            })
        {
            fallback = Some("no_structural_reference_within_rr_window");
        }
    }
    let provenance = Provenance {
        row: Some(row),
        source: &source_prices,
        fallback,
    };
    let silent = Provenance {
        row: None,
        source: &no_source,
        fallback: None,
    };
    let stop_count = stops.len();
    let target_count = targets.len();

    if mode == "ema_21" && runner > 0.0 {
        if row.level("ema_21").is_none() || targets.is_empty() {
            let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
            geometry.sl_price = Some(sl_price);
            geometry.sl_ref = sl_name;
            geometry.rejected = true;
            geometry.reject_kind = if targets.is_empty() {
                "tp"
            } else {
                "ema_runner_target"
            };
            geometry.sl_index = sl_at as i64;
            geometry.ema_runner_fraction = runner;
            return with_menus(geometry, &stops, &audit, &targets, provenance);
        }
        let slots = if params.allow_multi_tp || params.tp_selections.is_some() {
            decode_tp_selections(selection_triple(params), target_count)
        } else {
            [
                None,
                None,
                Some(select_index(params.tp_fraction, target_count)?),
            ]
        };
        let active: Vec<(usize, usize)> = slots
            .iter()
            .enumerate()
            .filter_map(|(slot, index)| index.map(|index| (slot, index)))
            .collect();
        if active.is_empty() {
            let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
            geometry.sl_price = Some(sl_price);
            geometry.sl_ref = sl_name;
            geometry.rejected = true;
            geometry.reject_kind = "tp";
            geometry.sl_index = sl_at as i64;
            geometry.ema_runner_fraction = runner;
            return with_menus(geometry, &stops, &audit, &targets, silent);
        }
        let fractions: Vec<f64> =
            if params.tp_z.is_some() && params.allow_simplex && active.len() > 1 {
                let (z1, z2) = params.tp_z.unwrap_or((0.0, 0.0));
                decode_tp_fractions(
                    z1,
                    z2,
                    [slots[0].is_some(), slots[1].is_some(), slots[2].is_some()],
                )
            } else {
                vec![1.0 / active.len() as f64; active.len()]
            }
            .into_iter()
            .map(|fraction| fraction * (1.0 - runner))
            .collect();
        let mut prices = [None; 3];
        let mut refs: [String; 3] = [String::new(), String::new(), String::new()];
        let mut indices = [None; 3];
        for (slot, index) in &active {
            let (name, price, _) = &targets[*index];
            prices[*slot] = Some(*price);
            refs[*slot] = name.clone();
            indices[*slot] = Some(*index);
        }
        let (first_name, first_price, first_distance) = targets[active[0].1].clone();
        let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
        geometry.sl_price = Some(sl_price);
        geometry.tp_price = Some(first_price);
        geometry.sl_ref = sl_name;
        geometry.tp_ref = first_name;
        geometry.planned_rr = (sl_dist > 1e-12).then(|| first_distance / sl_dist);
        geometry.sl_index = sl_at as i64;
        geometry.tp_index = active[0].1 as i64;
        geometry.tp1_price = prices[0];
        geometry.tp2_price = prices[1];
        geometry.tp3_price = prices[2];
        [geometry.tp1_ref, geometry.tp2_ref, geometry.tp3_ref] = refs;
        geometry.tp_lot_fractions = fractions;
        geometry.tp_indices = indices;
        geometry.ema_runner_fraction = runner;
        return with_menus(geometry, &stops, &audit, &targets, provenance);
    }

    if mode == "ema_21" {
        let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
        if row.level("ema_21").is_none() {
            geometry.rejected = true;
            geometry.reject_kind = "ema";
            return with_menus(geometry, &stops, &audit, &targets, provenance);
        }
        geometry.sl_price = Some(sl_price);
        geometry.sl_ref = sl_name;
        geometry.tp_ref = "ema_21".to_string();
        geometry.sl_index = sl_at as i64;
        return with_menus(geometry, &stops, &audit, &targets, provenance);
    }

    if targets.is_empty() {
        let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, 0);
        geometry.rejected = true;
        geometry.reject_kind = "tp";
        return with_menus(geometry, &stops, &audit, &[], silent);
    }

    if params.allow_multi_tp || params.tp_selections.is_some() {
        let slots = decode_tp_selections(selection_triple(params), target_count);
        let active_count = slots.iter().flatten().count();
        if active_count == 0 {
            let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, 0);
            geometry.rejected = true;
            geometry.reject_kind = "tp";
            return with_menus(geometry, &stops, &audit, &[], silent);
        }
        let mut names: [String; 3] = [String::new(), String::new(), String::new()];
        let mut prices: [Option<f64>; 3] = [None; 3];
        for (slot, index) in slots.iter().enumerate() {
            if let Some(index) = index {
                names[slot] = targets[*index].0.clone();
                prices[slot] = Some(targets[*index].1);
            }
        }
        let fractions: Vec<f64> =
            if let (Some((z1, z2)), true) = (params.tp_z, params.allow_simplex) {
                decode_tp_fractions(
                    z1,
                    z2,
                    [slots[0].is_some(), slots[1].is_some(), slots[2].is_some()],
                )
            } else {
                vec![1.0 / active_count as f64; active_count]
            };
        let nearest = slots.iter().flatten().next().copied().unwrap_or(0);
        let nearest_name = targets[nearest].0.clone();
        let nearest_price = targets[nearest].1;
        let nearest_distance = (nearest_price - entry).abs();
        let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
        geometry.sl_price = Some(sl_price);
        geometry.tp_price = Some(nearest_price);
        geometry.sl_ref = sl_name;
        geometry.tp_ref = nearest_name;
        geometry.planned_rr = (sl_dist > 1e-12).then(|| nearest_distance / sl_dist);
        geometry.sl_index = sl_at as i64;
        geometry.tp_index = nearest as i64;
        geometry.tp1_price = prices[0];
        geometry.tp2_price = prices[1];
        geometry.tp3_price = prices[2];
        [geometry.tp1_ref, geometry.tp2_ref, geometry.tp3_ref] = names;
        geometry.tp_lot_fractions = fractions;
        geometry.tp_indices = slots;
        return with_menus(geometry, &stops, &audit, &targets, provenance);
    }

    let tp_at = select_index(params.tp_fraction, target_count)?;
    let (tp_name, tp_price, tp_distance) = targets[tp_at].clone();
    if sl_dist == 0.0 {
        return Err(DecisioningError::InvalidCandidate("stop distance is zero"));
    }
    let mut geometry = OrderGeometry::shell(buffer, mode, state, stop_count, target_count);
    geometry.sl_price = Some(sl_price);
    geometry.tp_price = Some(tp_price);
    geometry.sl_ref = sl_name;
    geometry.tp_ref = tp_name.clone();
    geometry.planned_rr = Some(tp_distance / sl_dist);
    geometry.sl_index = sl_at as i64;
    geometry.tp_index = tp_at as i64;
    geometry.tp3_price = Some(tp_price);
    geometry.tp3_ref = tp_name;
    geometry.tp_lot_fractions = vec![1.0];
    geometry.tp_indices = [None, None, Some(tp_at)];
    with_menus(geometry, &stops, &audit, &targets, provenance)
}

/// `max(min(x, inf), 0)` as `np.clip(x, 0.0, inf)`: NaN stays NaN.
fn clip_nonnegative(value: f64) -> f64 {
    if value.is_nan() {
        value
    } else if value < 0.0 {
        0.0
    } else {
        value
    }
}

#[cfg(test)]
mod tests {
    use super::{ColumnSchema, MenuRow, STANDARD_DEVIATION_LEVELS, TIMEFRAME_ORDER};
    use crate::event_identity::FeatureCell;
    use serde_json::Value;
    use std::sync::Arc;

    const FIXTURE: &str =
        include_str!("../../../tests/fixtures/parity/native/decisioning/protective_menus_v1.json");

    #[test]
    fn shared_schema_menu_row_matches_direct_construction_and_rejects_width_mismatch() {
        let names = vec!["a".to_string(), "b".to_string()];
        let cells = vec![FeatureCell::Number(1.5), FeatureCell::Missing];
        let direct = MenuRow::new(
            vec![
                ("a".to_string(), FeatureCell::Number(1.5)),
                ("b".to_string(), FeatureCell::Missing),
            ],
            Some(42),
        )
        .expect("direct row");
        let schema = Arc::new(ColumnSchema::new(names).expect("schema"));
        let shared = MenuRow::from_schema(Arc::clone(&schema), cells, Some(42)).expect("shared");
        assert_eq!(shared, direct);
        assert!(MenuRow::from_schema(schema, vec![FeatureCell::Missing], None).is_err());
    }

    #[test]
    fn tables_match_the_reference_constants_in_the_fixture() {
        let document: Value = serde_json::from_str(FIXTURE).expect("valid JSON");
        let order: Vec<&str> = document["constants"]["timeframe_order"]
            .as_array()
            .expect("timeframe order")
            .iter()
            .map(|item| item.as_str().expect("timeframe"))
            .collect();
        assert_eq!(order, TIMEFRAME_ORDER);
        let levels = document["constants"]["standard_deviation_levels"]
            .as_array()
            .expect("levels");
        assert_eq!(levels.len(), STANDARD_DEVIATION_LEVELS.len());
        for (pair, (level, token)) in levels.iter().zip(STANDARD_DEVIATION_LEVELS) {
            assert_eq!(pair[0].as_f64(), Some(level));
            assert_eq!(
                pair[1].as_str(),
                Some(format!("standard_deviation_level_{token}_price").as_str())
            );
        }
    }
}
