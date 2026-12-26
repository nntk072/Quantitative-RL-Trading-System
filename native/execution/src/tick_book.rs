//! Integer tick book and the executable quote of an order (NATIVE-EXECUTION, D-89).
//!
//! The Python reference resolves a randomized fill with `market_data.loading.ticks.resolve_tick_execution`,
//! falling back to `nearest_tick_execution` when no tick is in time, and an uncapped wait only for forced
//! hard-risk liquidation (`simulation/environment/quotes/ticks.py`). The broker port in `qrl-broker-f64` does the
//! same on `f64` prices. This module does it on the integer price grid the engine uses, so the quote is exact.
//!
//! Latency is drawn by the caller: a shared generator (`sample_latency_ns`, Python's `self.np_random`) or the
//! event-keyed generator (`keyed_latency_ns`, Python's `event_keyed_execution_rng`). A zero bound draws nothing.

use crate::{ExecError, Quote};
use qrl_domain::numpy_random::NumpyGenerator;

/// Tick timestamps (nanoseconds, non-decreasing) with the bid and ask in integer ticks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TickBook {
    ts_ns: Vec<i64>,
    bid: Vec<i64>,
    ask: Vec<i64>,
}

/// The executable quote of one order: the tick it resolved to and the arrival it was resolved at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TickQuote {
    pub order_ns: i64,
    pub arrival_ns: i64,
    pub tick_ns: i64,
    pub quote: Quote,
    pub latency_ns: i64,
}

impl TickBook {
    /// Builds a book. Arrays must have equal length, timestamps must be non-decreasing, and each quote must have a
    /// positive bid with an ask at or above it.
    pub fn new(ts_ns: Vec<i64>, bid: Vec<i64>, ask: Vec<i64>) -> Result<Self, ExecError> {
        if ts_ns.len() != bid.len() || ts_ns.len() != ask.len() {
            return Err(ExecError::InvalidEvent("tick book arrays differ in length"));
        }
        if ts_ns.windows(2).any(|pair| pair[1] < pair[0]) {
            return Err(ExecError::InvalidEvent("tick book timestamps decrease"));
        }
        if bid
            .iter()
            .zip(&ask)
            .any(|(&bid, &ask)| bid <= 0 || ask < bid)
        {
            return Err(ExecError::InvalidEvent(
                "quote requires positive bid and ask >= bid",
            ));
        }
        Ok(Self { ts_ns, bid, ask })
    }

    /// Index of the first tick at or after `value` (`np.searchsorted(..., side="left")`).
    fn lower_bound(&self, value: i64) -> usize {
        self.ts_ns.partition_point(|&tick| tick < value)
    }

    fn quote_at(
        &self,
        index: usize,
        order_ns: i64,
        arrival_ns: i64,
        latency_ns: i64,
    ) -> Option<TickQuote> {
        let tick_ns = *self.ts_ns.get(index)?;
        Some(TickQuote {
            order_ns,
            arrival_ns,
            tick_ns,
            quote: Quote {
                bid: self.bid[index],
                ask: self.ask[index],
            },
            latency_ns,
        })
    }

    /// `resolve_tick_execution` after the latency: the first tick at or after arrival, if within the wait cap.
    /// `max_quote_wait_ns == None` is an uncapped wait.
    pub fn resolve(
        &self,
        order_ns: i64,
        latency_ns: i64,
        max_quote_wait_ns: Option<i64>,
    ) -> Option<TickQuote> {
        let arrival_ns = order_ns.checked_add(latency_ns)?;
        let index = self.lower_bound(arrival_ns);
        let quote = self.quote_at(index, order_ns, arrival_ns, latency_ns)?;
        if let Some(cap) = max_quote_wait_ns {
            if quote.tick_ns.checked_sub(arrival_ns)? > cap {
                return None;
            }
        }
        Some(quote)
    }

    /// `nearest_tick_execution`: the first tick at or after the order, within the gap cap (no latency).
    pub fn nearest(&self, order_ns: i64, max_gap_ns: i64) -> Option<TickQuote> {
        self.resolve(order_ns, 0, Some(max_gap_ns))
    }

    /// `_resolve_randomized_tick_quote` for one order, given its sampled latency: the resolver, then the nearest
    /// fallback when the wait is capped. `None` means no executable quote (the caller raises
    /// `TickExecutionUnavailable`). An uncapped wait never falls back.
    pub fn resolve_randomized(
        &self,
        order_ns: i64,
        latency_ns: i64,
        max_quote_wait_ns: Option<i64>,
    ) -> Option<TickQuote> {
        order_ns.checked_add(latency_ns)?;
        self.resolve(order_ns, latency_ns, max_quote_wait_ns)
            .or_else(|| max_quote_wait_ns.and_then(|cap| self.nearest(order_ns, cap)))
    }
}

/// The shared-stream latency: zero without a draw when the bound is zero, else a value in `[0, bound)`.
pub fn sample_latency_ns(
    max_latency_ns_exclusive: i64,
    rng: &mut NumpyGenerator,
) -> Result<i64, ExecError> {
    match max_latency_ns_exclusive {
        bound if bound < 0 => Err(ExecError::InvalidConfig(
            "latency bound must not be negative",
        )),
        0 => Ok(0),
        bound => Ok(rng.integers_below(bound as u64) as i64),
    }
}

/// The event-keyed latency: `event_keyed_execution_rng(seed, key).integers(0, bound)`, zero for a zero bound.
pub fn keyed_latency_ns(
    execution_seed: i64,
    event_key: &str,
    max_latency_ns_exclusive: i64,
) -> Result<i64, ExecError> {
    if max_latency_ns_exclusive < 0 {
        return Err(ExecError::InvalidConfig(
            "latency bound must not be negative",
        ));
    }
    Ok(
        qrl_domain::sha256::keyed_latency(
            execution_seed,
            event_key,
            max_latency_ns_exclusive as u64,
        ) as i64,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn book() -> TickBook {
        TickBook::new(vec![100, 200, 300], vec![10, 20, 30], vec![15, 25, 35]).expect("valid book")
    }

    #[test]
    fn a_latency_moves_the_arrival_to_the_next_tick() {
        let quote = book()
            .resolve(150, 60, Some(1_000))
            .expect("a tick follows arrival");
        assert_eq!(quote.arrival_ns, 210);
        assert_eq!(quote.tick_ns, 300);
        assert_eq!(quote.quote, Quote { bid: 30, ask: 35 });
    }

    #[test]
    fn an_overflowing_arrival_is_not_executable() {
        let ticks = TickBook::new(vec![i64::MAX], vec![10], vec![15]).expect("valid book");
        assert!(ticks.resolve(i64::MAX, 1, None).is_none());
    }

    #[test]
    fn an_overflowing_quote_wait_is_not_executable() {
        let ticks = TickBook::new(vec![i64::MAX], vec![10], vec![15]).expect("valid book");
        assert!(ticks.resolve(i64::MIN, 0, Some(i64::MAX)).is_none());
    }

    #[test]
    fn a_tick_further_than_the_wait_is_not_executable() {
        let sparse = TickBook::new(vec![100, 900], vec![10, 20], vec![15, 25]).expect("valid book");
        assert!(sparse.resolve(150, 0, Some(500)).is_none());
        assert!(sparse.nearest(150, 500).is_none());
    }

    #[test]
    fn an_uncapped_wait_takes_a_distant_tick_and_never_falls_back() {
        let sparse = TickBook::new(vec![100, 900], vec![10, 20], vec![15, 25]).expect("valid book");
        assert_eq!(sparse.resolve(150, 0, None).expect("uncapped").tick_ns, 900);
        // The sampled arrival (1150) is after every tick: an uncapped wait has no nearest fallback, so no quote.
        assert!(sparse.resolve_randomized(150, 1_000, None).is_none());
    }

    #[test]
    fn a_missed_latency_falls_back_to_the_nearest_tick_within_the_cap() {
        // Arrival at 350 is after every tick, so the resolver gives nothing and the nearest tick at or after
        // the order (100, a 50 ns gap) is used instead.
        let quote = book()
            .resolve_randomized(50, 300, Some(100))
            .expect("nearest fallback");
        assert_eq!(quote.tick_ns, 100);
        assert_eq!(quote.latency_ns, 0);
    }

    #[test]
    fn an_overflowing_arrival_does_not_use_the_nearest_fallback() {
        let ticks = TickBook::new(vec![i64::MAX], vec![10], vec![15]).expect("valid book");
        assert!(ticks.resolve_randomized(i64::MAX, 1, Some(1)).is_none());
    }

    #[test]
    fn a_negative_latency_bound_is_refused() {
        let mut rng = NumpyGenerator::from_entropy(1);
        assert!(sample_latency_ns(-1, &mut rng).is_err());
        assert!(keyed_latency_ns(7, "bar_fill:1", -1).is_err());
    }

    #[test]
    fn zero_bound_draws_nothing_and_is_zero_delay() {
        let mut rng = NumpyGenerator::from_entropy(1);
        let before = rng.raw_state();
        assert_eq!(sample_latency_ns(0, &mut rng), Ok(0));
        assert_eq!(rng.raw_state(), before);
        assert_eq!(keyed_latency_ns(7, "bar_fill:1", 0), Ok(0));
    }

    #[test]
    fn keyed_latency_matches_the_python_reference_draw() {
        // numpy: default_rng(int.from_bytes(sha256(b"7:bar_fill:1700000000000000000")[:16])).integers(0, 30_000_000)
        assert_eq!(
            keyed_latency_ns(7, "bar_fill:1700000000000000000", 30_000_000),
            Ok(12_256_717)
        );
        let ticks =
            TickBook::new(vec![0, 200_000_000], vec![1, 2], vec![3, 4]).expect("valid book");
        let latency =
            keyed_latency_ns(7, "bar_fill:1700000000000000000", 30_000_000).expect("latency");
        let quote = ticks
            .resolve(0, latency, None)
            .expect("a tick follows arrival");
        assert_eq!(quote.tick_ns, 200_000_000);
    }

    #[test]
    fn a_book_with_decreasing_time_or_mismatched_arrays_is_refused() {
        assert!(TickBook::new(vec![2, 1], vec![1, 1], vec![1, 1]).is_err());
        assert!(TickBook::new(vec![1, 2], vec![1], vec![1, 1]).is_err());
    }

    #[test]
    fn a_book_refuses_non_positive_or_crossed_quotes() {
        assert!(TickBook::new(vec![1], vec![0], vec![1]).is_err());
        assert!(TickBook::new(vec![1], vec![-1], vec![1]).is_err());
        assert!(TickBook::new(vec![1], vec![1], vec![-1]).is_err());
        assert!(TickBook::new(vec![1], vec![2], vec![1]).is_err());
    }

    #[test]
    fn a_book_accepts_locked_and_valid_quotes() {
        assert!(TickBook::new(vec![1], vec![5], vec![5]).is_ok());
        assert!(TickBook::new(vec![1, 2], vec![5, 6], vec![7, 8]).is_ok());
    }
}
