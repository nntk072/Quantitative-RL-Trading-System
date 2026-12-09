//! Tick series of the dataset (NATIVE-ENVIRONMENT, tick-data input path, D-27). Refusals leave no dataset.

use qrl_environment::dataset::TickSeries;
use qrl_environment::{Dataset, EnvError};
use qrl_execution::{BarEvent, EventKey};

const BASE_NS: i64 = 1_736_000_000_000_000_000;
const MINUTE: i64 = 60_000_000_000;

fn bars(count: usize) -> Vec<BarEvent> {
    (0..count)
        .map(|i| {
            let time_ns = BASE_NS + i as i64 * MINUTE;
            BarEvent {
                key: EventKey { time_ns, seq: 0 },
                close_time_ns: time_ns + MINUTE,
                open: 80_000,
                high: 80_000,
                low: 80_000,
                close: 80_000,
                spread_ticks: Some(0),
            }
        })
        .collect()
}

fn dataset(count: usize) -> Dataset {
    Dataset::new(bars(count), vec![1.0; count], 1, None).expect("valid dataset")
}

fn series(ts: Vec<i64>, bid: Vec<f64>, ask: Vec<f64>) -> TickSeries {
    TickSeries {
        ts_ns: ts,
        bid,
        ask,
    }
}

#[test]
fn aligned_ticks_attach_and_read_back() {
    let ticks = series(
        vec![BASE_NS, BASE_NS + 1, BASE_NS + 2],
        vec![80_000.0, 79_999.5, 80_001.0],
        vec![80_000.5, 80_000.0, 80_001.5],
    );
    let attached = dataset(2)
        .with_ticks(ticks.clone())
        .expect("aligned ticks attach");
    assert_eq!(attached.ticks(), Some(&ticks));
}

#[test]
fn misaligned_or_unordered_or_non_finite_ticks_are_refused() {
    let misaligned = series(
        vec![BASE_NS, BASE_NS + 1],
        vec![80_000.0],
        vec![80_000.5, 80_001.0],
    );
    assert!(matches!(
        dataset(2).with_ticks(misaligned),
        Err(EnvError::InvalidDataset(_))
    ));
    let decreasing = series(
        vec![BASE_NS + 1, BASE_NS],
        vec![80_000.0, 80_000.0],
        vec![80_000.5, 80_000.5],
    );
    assert!(matches!(
        dataset(2).with_ticks(decreasing),
        Err(EnvError::InvalidDataset(_))
    ));
    let non_finite = series(vec![BASE_NS], vec![f64::NAN], vec![80_000.5]);
    assert!(matches!(
        dataset(2).with_ticks(non_finite),
        Err(EnvError::InvalidDataset(_))
    ));
}

#[test]
fn ticks_change_the_digest_and_their_absence_keeps_it() {
    let plain = dataset(2);
    assert!(plain.ticks().is_none());
    let with = dataset(2)
        .with_ticks(series(vec![BASE_NS], vec![80_000.0], vec![80_000.5]))
        .unwrap();
    assert_ne!(plain.digest(), with.digest());
    assert_eq!(plain.digest(), dataset(2).digest());
}
