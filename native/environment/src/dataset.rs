//! Immutable market dataset: bars, the observation feature matrix and optional session and day
//! identifiers. Shared between environments through an `Arc`; never mutated after construction.

use qrl_execution::{BarEvent, MarketEvent};

use crate::{fold, EnvError, FNV_OFFSET};

/// Digest word of a missing (non-finite) feature value.
const MISSING_WORD: u64 = 0x7ff8_0000_0000_0000;

/// Bars and feature rows aligned one to one.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    bars: Vec<BarEvent>,
    features: Vec<f64>,
    width: usize,
    session_ids: Option<Vec<i64>>,
    day_ids: Option<Vec<i64>>,
    ticks: Option<TickSeries>,
    news_blocked: Option<Vec<bool>>,
    entry_evidence: Option<Vec<EntryFlags>>,
    baseline_inputs: Option<Vec<crate::baseline_evidence::BaselineInputs>>,
    feature_names: Option<Vec<String>>,
    idea_active: Option<Vec<Option<(bool, bool)>>>,
    po3_flags: Option<Vec<crate::po3_direction::Po3Flags>>,
    po3_mode_inputs: Option<Vec<crate::po3_direction::Po3ModeInputs>>,
    distribution_rows: Option<Vec<crate::distribution::DistributionRow>>,
    structure_levels: Option<Vec<StructureLevels>>,
}

/// The structural levels of one bar that the strategies read: the PO3 manipulation low and high, the sweep levels
/// and the previous day's high and low, in price units (NaN when absent).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StructureLevels {
    pub po3_manipulation_low: f64,
    pub po3_manipulation_high: f64,
    pub sweep_low_level: f64,
    pub sweep_high_level: f64,
    pub prev_day_high: f64,
    pub prev_day_low: f64,
}

/// The per-bar setup evidence of the entry-state machine, supplied by the caller (the strategy's predicates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntryFlags {
    pub evidence_detected: bool,
    pub invalidated: bool,
    pub arm_condition: bool,
    pub retest_confirmed: bool,
    pub direction: i64,
}

/// The quote ticks of the dataset, in ticks (the bar prices' unit, fractional for the sub-tick quotes),
/// with non-decreasing timestamps. Used by the tick-execution exits.
#[derive(Debug, Clone, PartialEq)]
pub struct TickSeries {
    pub ts_ns: Vec<i64>,
    pub bid: Vec<f64>,
    pub ask: Vec<f64>,
}

impl TickSeries {
    /// Refuses misaligned arrays, decreasing timestamps and non-finite quotes.
    pub fn validate(&self) -> Result<(), EnvError> {
        if self.ts_ns.len() != self.bid.len() || self.ts_ns.len() != self.ask.len() {
            return Err(EnvError::InvalidDataset(
                "tick arrays must have equal length",
            ));
        }
        if self.ts_ns.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(EnvError::InvalidDataset(
                "tick timestamps must not decrease",
            ));
        }
        if self
            .bid
            .iter()
            .chain(self.ask.iter())
            .any(|quote| !quote.is_finite())
        {
            return Err(EnvError::InvalidDataset("tick quotes must be finite"));
        }
        Ok(())
    }
}

impl Dataset {
    /// Validates and builds a dataset. `features` is row-major with `width` channels per bar.
    ///
    /// Bars must be valid, strictly ordered by clock key and strictly increasing in time. Feature
    /// values may be non-finite: they are missing values, sanitised to zero in the observation
    /// (see `observation::sequence_window`). Session identifiers, when supplied, have one entry per
    /// bar.
    pub fn new(
        bars: Vec<BarEvent>,
        features: Vec<f64>,
        width: usize,
        session_ids: Option<Vec<i64>>,
    ) -> Result<Self, EnvError> {
        let rows = bars.len();
        if rows < 2 {
            return Err(EnvError::InvalidDataset("at least two bars are required"));
        }
        if width == 0 {
            return Err(EnvError::InvalidDataset("feature width must be positive"));
        }
        if features.len() != rows * width {
            return Err(EnvError::InvalidDataset(
                "feature matrix does not match bars x width",
            ));
        }
        if let Some(ids) = &session_ids {
            if ids.len() != rows {
                return Err(EnvError::InvalidDataset(
                    "session identifiers must cover every bar",
                ));
            }
        }
        for (index, bar) in bars.iter().enumerate() {
            MarketEvent::Bar(*bar)
                .validate()
                .map_err(|_| EnvError::InvalidDataset("bar fails the event invariants"))?;
            if index > 0 {
                let previous = &bars[index - 1];
                if bar.key <= previous.key || bar.key.time_ns <= previous.key.time_ns {
                    return Err(EnvError::InvalidDataset("bars must be strictly increasing"));
                }
            }
        }
        Ok(Self {
            bars,
            features,
            width,
            session_ids,
            day_ids: None,
            ticks: None,
            news_blocked: None,
            entry_evidence: None,
            baseline_inputs: None,
            feature_names: None,
            idea_active: None,
            po3_flags: None,
            po3_mode_inputs: None,
            distribution_rows: None,
            structure_levels: None,
        })
    }

    /// Attaches the news and spike guard mask, one flag per bar: true where new entries are blocked. The
    /// mask is computed by the reference function (`market_data/news/guard.py`, `news_block_mask`).
    pub fn with_news_mask(mut self, mask: Vec<bool>) -> Result<Self, EnvError> {
        if mask.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset("news mask must cover every bar"));
        }
        self.news_blocked = Some(mask);
        Ok(self)
    }

    /// Whether the news and spike guard blocks new entries at bar `index`. False without a mask.
    pub fn news_blocked(&self, index: usize) -> bool {
        self.news_blocked.as_ref().is_some_and(|mask| mask[index])
    }

    /// Attaches the per-bar entry evidence, one entry per bar.
    pub fn with_entry_evidence(mut self, flags: Vec<EntryFlags>) -> Result<Self, EnvError> {
        if flags.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "entry evidence must cover every bar",
            ));
        }
        self.entry_evidence = Some(flags);
        Ok(self)
    }

    /// The entry evidence of bar `index`, when attached.
    pub fn entry_evidence(&self, index: usize) -> Option<EntryFlags> {
        self.entry_evidence.as_ref().map(|flags| flags[index])
    }

    /// Attaches the feature column names, one per column of the feature matrix. With names, the native feature
    /// row of a bar can be built for the decisioning port (entry ideas).
    pub fn with_feature_names(mut self, names: Vec<String>) -> Result<Self, EnvError> {
        if names.len() != self.width {
            return Err(EnvError::InvalidDataset(
                "feature names must cover every feature column",
            ));
        }
        self.feature_names = Some(names);
        let mut pairs = Vec::with_capacity(self.bars.len());
        for index in 0..self.bars.len() {
            let pair = if let Some(row) = self.feature_map(index) {
                let long_ok = qrl_decisioning::entry_ideas::entry_idea_context(&row, 1);
                let short_ok = qrl_decisioning::entry_ideas::entry_idea_context(&row, -1);
                match (long_ok, short_ok) {
                    (Ok(long), Ok(short)) => {
                        Some((!long.ideas.is_empty(), !short.ideas.is_empty()))
                    }
                    _ => None,
                }
            } else {
                None
            };
            pairs.push(pair);
        }
        self.idea_active = Some(pairs);
        Ok(self)
    }

    /// Precomputed `(ideas_active_long, ideas_active_short)` for bar `index` when feature names
    /// are attached. Returns `None` without feature names, or `Some(Err(...))` if decisioning
    /// refused the bar's feature row.
    pub fn idea_active_pair(&self, index: usize) -> Option<Result<(bool, bool), EnvError>> {
        self.idea_active
            .as_ref()
            .map(|pairs| pairs[index].ok_or(EnvError::InvalidDataset("entry idea context refused")))
    }

    /// The decisioning feature row of bar `index`: each named column with its value (NaN is missing).
    /// `None` without feature names.
    pub fn feature_map(&self, index: usize) -> Option<qrl_decisioning::event_identity::FeatureRow> {
        use qrl_decisioning::event_identity::FeatureCell;
        let names = self.feature_names.as_ref()?;
        let start = index * self.width;
        let mut row = std::collections::HashMap::with_capacity(names.len());
        for (offset, name) in names.iter().enumerate() {
            let value = self.features[start + offset];
            let cell = if value.is_finite() {
                FeatureCell::Number(value)
            } else {
                FeatureCell::Missing
            };
            row.insert(name.clone(), vec![cell]);
        }
        Some(row)
    }

    /// Attaches the structural levels, one per bar.
    pub fn with_structure_levels(mut self, levels: Vec<StructureLevels>) -> Result<Self, EnvError> {
        if levels.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "structure levels must cover every bar",
            ));
        }
        self.structure_levels = Some(levels);
        Ok(self)
    }

    /// The structural levels of bar `index`, when attached.
    pub fn structure_levels(&self, index: usize) -> Option<StructureLevels> {
        self.structure_levels.as_ref().map(|levels| levels[index])
    }

    /// Attaches the distribution strategy's resolved column values, one per bar.
    pub fn with_distribution_rows(
        mut self,
        rows: Vec<crate::distribution::DistributionRow>,
    ) -> Result<Self, EnvError> {
        if rows.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "distribution rows must cover every bar",
            ));
        }
        self.distribution_rows = Some(rows);
        Ok(self)
    }

    /// The distribution strategy's row of bar `index`, when attached.
    pub fn distribution_row(&self, index: usize) -> Option<crate::distribution::DistributionRow> {
        self.distribution_rows.as_ref().map(|rows| rows[index])
    }

    /// Attaches the PO3/IFVG flags, one per bar. With them, the machine derives the PO3 evidence (the legacy
    /// strategy) instead of the baseline's.
    pub fn with_po3_flags(
        mut self,
        flags: Vec<crate::po3_direction::Po3Flags>,
    ) -> Result<Self, EnvError> {
        if flags.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset("PO3 flags must cover every bar"));
        }
        self.po3_flags = Some(flags);
        Ok(self)
    }

    /// The PO3/IFVG flags of bar `index`, when attached.
    pub fn po3_flags(&self, index: usize) -> Option<crate::po3_direction::Po3Flags> {
        self.po3_flags.as_ref().map(|flags| flags[index])
    }

    /// Attaches the non-legacy PO3 mode inputs, one per bar. Requires the PO3 flags to be attached.
    pub fn with_po3_mode_inputs(
        mut self,
        inputs: Vec<crate::po3_direction::Po3ModeInputs>,
    ) -> Result<Self, EnvError> {
        if self.po3_flags.is_none() {
            return Err(EnvError::InvalidDataset(
                "PO3 mode inputs need the PO3 flags",
            ));
        }
        if inputs.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "PO3 mode inputs must cover every bar",
            ));
        }
        self.po3_mode_inputs = Some(inputs);
        Ok(self)
    }

    /// The non-legacy PO3 mode inputs of bar `index`, when attached.
    pub fn po3_mode_inputs(&self, index: usize) -> Option<crate::po3_direction::Po3ModeInputs> {
        self.po3_mode_inputs.as_ref().map(|inputs| inputs[index])
    }

    /// Attaches the baseline evidence inputs, one per bar. The machine derives the evidence from them.
    pub fn with_baseline_inputs(
        mut self,
        inputs: Vec<crate::baseline_evidence::BaselineInputs>,
    ) -> Result<Self, EnvError> {
        if inputs.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "baseline inputs must cover every bar",
            ));
        }
        self.baseline_inputs = Some(inputs);
        Ok(self)
    }

    /// The baseline evidence inputs of bar `index`, when attached.
    pub fn baseline_inputs(
        &self,
        index: usize,
    ) -> Option<crate::baseline_evidence::BaselineInputs> {
        self.baseline_inputs.as_ref().map(|inputs| inputs[index])
    }

    /// Whether entry evidence is attached.
    pub fn has_entry_evidence(&self) -> bool {
        self.entry_evidence.is_some()
            || self.baseline_inputs.is_some()
            || self.po3_flags.is_some()
            || self.distribution_rows.is_some()
    }

    /// Attaches the quote ticks, validated once. The tick-execution exits read them.
    pub fn with_ticks(mut self, ticks: TickSeries) -> Result<Self, EnvError> {
        ticks.validate()?;
        self.ticks = Some(ticks);
        Ok(self)
    }

    /// The quote ticks, when the dataset carries them.
    pub fn ticks(&self) -> Option<&TickSeries> {
        self.ticks.as_ref()
    }

    /// Attaches day identifiers, one per bar, for the day-boundary account state. A day starts at a
    /// bar whose identifier differs from the previous bar's. The identifier rule is the caller's.
    pub fn with_day_ids(mut self, day_ids: Vec<i64>) -> Result<Self, EnvError> {
        if day_ids.len() != self.bars.len() {
            return Err(EnvError::InvalidDataset(
                "day identifiers must cover every bar",
            ));
        }
        self.day_ids = Some(day_ids);
        Ok(self)
    }

    /// Day identifier of the bar at `index`, when the dataset carries days.
    pub fn day_id(&self, index: usize) -> Option<i64> {
        self.day_ids.as_ref().map(|ids| ids[index])
    }

    /// Whether the dataset carries day identifiers.
    pub fn has_days(&self) -> bool {
        self.day_ids.is_some()
    }

    /// Whether a new day starts at bar `index` (false for the first bar and without days).
    pub fn starts_day(&self, index: usize) -> bool {
        match &self.day_ids {
            Some(ids) if index > 0 => ids[index] != ids[index - 1],
            _ => false,
        }
    }

    /// Whether bar `index` is the last bar of its day: the last bar of the data, or the bar before
    /// a day change. False without day identifiers.
    pub fn ends_day(&self, index: usize) -> bool {
        match &self.day_ids {
            Some(ids) => index + 1 == ids.len() || ids[index + 1] != ids[index],
            None => false,
        }
    }

    /// Number of bars.
    pub fn len(&self) -> usize {
        self.bars.len()
    }

    /// Whether the dataset is empty. Always false for a validated dataset.
    pub fn is_empty(&self) -> bool {
        self.bars.is_empty()
    }

    /// Feature channels per row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The bar at `index`.
    pub fn bar(&self, index: usize) -> &BarEvent {
        &self.bars[index]
    }

    /// The feature row of the bar at `index`.
    pub fn feature_row(&self, index: usize) -> &[f64] {
        &self.features[index * self.width..(index + 1) * self.width]
    }

    /// Session identifier of the bar at `index`, when the dataset carries sessions.
    pub fn session_id(&self, index: usize) -> Option<i64> {
        self.session_ids.as_ref().map(|ids| ids[index])
    }

    /// Whether the dataset carries session identifiers.
    pub fn has_sessions(&self) -> bool {
        self.session_ids.is_some()
    }

    /// Identity digest over bars, features and sessions. Recorded in snapshots.
    pub fn digest(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        hash = fold(hash, self.width as u64);
        for bar in &self.bars {
            hash = fold(hash, bar.key.time_ns as u64);
            hash = fold(hash, bar.key.seq);
            hash = fold(hash, bar.close_time_ns as u64);
            for value in [bar.open, bar.high, bar.low, bar.close] {
                hash = fold(hash, value as u64);
            }
            hash = fold(
                hash,
                bar.spread_ticks.map_or(u64::MAX, |spread| spread as u64),
            );
        }
        for value in &self.features {
            // Every non-finite value is a missing value: one canonical word, whatever its payload.
            let word = if value.is_finite() {
                value.to_bits()
            } else {
                MISSING_WORD
            };
            hash = fold(hash, word);
        }
        if let Some(flags) = &self.entry_evidence {
            for flag in flags {
                let word = u64::from(flag.evidence_detected)
                    | u64::from(flag.invalidated) << 1
                    | u64::from(flag.arm_condition) << 2
                    | u64::from(flag.retest_confirmed) << 3;
                hash = fold(hash, word);
                hash = fold(hash, flag.direction as u64);
            }
        }
        if let Some(levels) = &self.structure_levels {
            for level in levels {
                for value in [
                    level.po3_manipulation_low,
                    level.po3_manipulation_high,
                    level.sweep_low_level,
                    level.sweep_high_level,
                    level.prev_day_high,
                    level.prev_day_low,
                ] {
                    hash = fold(hash, value.to_bits());
                }
            }
        }
        if let Some(rows) = &self.distribution_rows {
            for row in rows {
                for value in [
                    row.po3_distribution,
                    row.po3_distribution_direction,
                    row.htf_day_bias,
                    row.po3_distribution_after_ifvg,
                    row.po3_ifvg_confirmed,
                    row.ifvg_bull_confirmed,
                    row.ifvg_bear_confirmed,
                    row.ifvg_retest_bull,
                    row.ifvg_retest_bear,
                    row.ifvg_bull_age,
                    row.ifvg_bear_age,
                ] {
                    hash = fold(hash, value.to_bits());
                }
            }
        }
        if let Some(flags) = &self.po3_flags {
            for flag in flags {
                let word = [
                    flag.dist_after_ifvg,
                    flag.dist_long,
                    flag.dist_short,
                    flag.ifvg_bull_active,
                    flag.ifvg_bear_active,
                    flag.ob_bull_retest,
                    flag.ob_bear_retest,
                    flag.sd_long,
                    flag.sd_short,
                    flag.fvg_retest_bull,
                    flag.ifvg_retest_bull,
                    flag.fvg_retest_bear,
                    flag.ifvg_retest_bear,
                    flag.fvg_bull_active,
                    flag.fvg_bear_active,
                ]
                .iter()
                .enumerate()
                .fold(0u64, |acc, (bit, on)| acc | (u64::from(*on) << bit));
                hash = fold(hash, word);
            }
        }
        if let Some(inputs) = &self.po3_mode_inputs {
            for input in inputs {
                let word = [
                    input.ifvg_confirmed,
                    input.after_ifvg,
                    input.ifvg_retest_bull,
                    input.ifvg_retest_bear,
                    input.age_ok_bull,
                    input.age_ok_bear,
                    input.fvg_retest_bull,
                    input.fvg_retest_bear,
                ]
                .iter()
                .enumerate()
                .fold(0u64, |acc, (bit, on)| acc | (u64::from(*on) << bit));
                hash = fold(hash, word);
                hash = fold(hash, input.distribution_direction.to_bits());
            }
        }
        if let Some(mask) = &self.news_blocked {
            for flag in mask {
                hash = fold(hash, u64::from(*flag));
            }
        }
        if let Some(series) = &self.ticks {
            for ts in &series.ts_ns {
                hash = fold(hash, *ts as u64);
            }
            for quote in series.bid.iter().chain(series.ask.iter()) {
                hash = fold(hash, quote.to_bits());
            }
        }
        if let Some(ids) = &self.session_ids {
            for id in ids {
                hash = fold(hash, *id as u64);
            }
        }
        // Day identifiers enter the digest only when present, so datasets without them keep their
        // digests.
        if let Some(ids) = &self.day_ids {
            hash = fold(hash, 0xDA1);
            for id in ids {
                hash = fold(hash, *id as u64);
            }
        }
        hash
    }
}
