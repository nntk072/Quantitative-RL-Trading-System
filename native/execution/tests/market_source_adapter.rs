//! Replays the adapter output committed by `tests/integration/parity/test_market_event_sources.py`.
//!
//! The Python MarketEventSource adapters (Arrow/Parquet and MT5 CSV) turn local inputs into
//! integer-tick bars in engine order. This test loads that committed output as `BarEvent`s, checks
//! every event against the representation invariants, and drains it through the same
//! `MarketEventSource` pull path and engine used by every other tape.

mod common;

use common::{fixture, int, parse_config};
use qrl_execution::market::{BarEvent, MarketEvent, MarketEventSource, SliceSource};
use qrl_execution::tape::drain;
use qrl_execution::{EventKey, ExecutionEngine};
use serde_json::Value;

const ADAPTER: &str =
    include_str!("../../../tests/fixtures/parity/native/execution/market_source_adapter_v1.json");

fn adapter() -> Value {
    serde_json::from_str(ADAPTER).expect("the committed adapter output is valid JSON")
}

fn bars(document: &Value) -> Vec<MarketEvent> {
    document["bars"]
        .as_array()
        .expect("bars is an array")
        .iter()
        .map(|bar| {
            MarketEvent::Bar(BarEvent {
                key: EventKey {
                    time_ns: int(bar, "time_ns"),
                    seq: bar["seq"].as_u64().expect("seq is an unsigned integer"),
                },
                close_time_ns: int(bar, "close_time_ns"),
                open: int(bar, "open"),
                high: int(bar, "high"),
                low: int(bar, "low"),
                close: int(bar, "close"),
                spread_ticks: None,
            })
        })
        .collect()
}

#[test]
fn committed_adapter_output_declares_the_execution_contract() {
    let document = adapter();
    assert_eq!(
        document["schema_version"].as_str(),
        Some("native_market_source_adapter.v1")
    );
    assert_eq!(
        document["semantics_version"].as_str(),
        Some(qrl_execution::EXECUTION_SEMANTICS_VERSION)
    );
    assert_eq!(document["source"].as_str(), Some("mt5_csv"));
    assert_eq!(bars(&document).len(), 4);
}

#[test]
fn every_adapter_bar_satisfies_the_event_invariants() {
    for event in bars(&adapter()) {
        event
            .validate()
            .unwrap_or_else(|error| panic!("adapter bar {event:?} is invalid: {error}"));
    }
}

#[test]
fn adapter_bars_are_pulled_in_engine_order_and_drain_through_the_engine() {
    let events = bars(&adapter());
    let keys: Vec<EventKey> = events.iter().map(MarketEvent::key).collect();
    assert!(
        keys.windows(2).all(|pair| pair[0] < pair[1]),
        "keys must be strictly increasing"
    );

    let mut source = SliceSource::new(events.clone());
    for expected in &events {
        assert_eq!(source.next_event().expect("pull succeeds"), Some(*expected));
    }
    assert_eq!(source.next_event().expect("pull succeeds"), None);

    let config = parse_config(&fixture()["cases"][0]["config"]);
    let mut engine = ExecutionEngine::new(config).expect("fixture config is valid");
    let mut source = SliceSource::new(events);
    drain(&mut engine, &mut source).expect("adapter output drains without error");
    assert!(engine.is_finished());
}
