//! Replay helpers: a tape is the ordered list of market events and submissions of one run.
//!
//! The same tape format is produced for the Python reference by
//! `tests/unit/native_execution/`, so a fixture pins both implementations on identical input.

use crate::engine::{EntryRequest, ExecutionEngine};
use crate::market::{MarketEvent, MarketEventSource};
use crate::ExecError;

/// One step of a tape: a market event, or a submission made after the preceding step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TapeItem {
    Market(MarketEvent),
    Submit(EntryRequest),
}

/// Applies every step of `items` in order and finishes the run.
pub fn replay(engine: &mut ExecutionEngine, items: &[TapeItem]) -> Result<(), ExecError> {
    for item in items {
        match item {
            TapeItem::Market(event) => engine.process(*event)?,
            TapeItem::Submit(request) => {
                engine.submit(request.clone())?;
            }
        }
    }
    engine.finish()
}

/// Pulls every event from `source` into the engine and finishes the run.
pub fn drain<S: MarketEventSource>(
    engine: &mut ExecutionEngine,
    source: &mut S,
) -> Result<(), ExecError> {
    while let Some(event) = source.next_event()? {
        engine.process(event)?;
    }
    engine.finish()
}
