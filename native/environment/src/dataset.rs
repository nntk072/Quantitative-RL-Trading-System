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
        })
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
