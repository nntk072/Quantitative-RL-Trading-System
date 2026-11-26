//! Immutable market dataset: bars, the observation feature matrix and optional session identifiers.
//! Shared between environments through an `Arc`; never mutated after construction.

use qrl_execution::{BarEvent, MarketEvent};

use crate::{fold, EnvError, FNV_OFFSET};

/// Bars and feature rows aligned one to one.
#[derive(Debug, Clone, PartialEq)]
pub struct Dataset {
    bars: Vec<BarEvent>,
    features: Vec<f64>,
    width: usize,
    session_ids: Option<Vec<i64>>,
}

impl Dataset {
    /// Validates and builds a dataset. `features` is row-major with `width` channels per bar.
    ///
    /// Bars must be valid, strictly ordered by clock key and strictly increasing in time. Features
    /// must be finite. Session identifiers, when supplied, have one entry per bar.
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
        if features.iter().any(|value| !value.is_finite()) {
            return Err(EnvError::InvalidDataset("feature values must be finite"));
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
        })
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
            hash = fold(hash, value.to_bits());
        }
        if let Some(ids) = &self.session_ids {
            for id in ids {
                hash = fold(hash, *id as u64);
            }
        }
        hash
    }
}
