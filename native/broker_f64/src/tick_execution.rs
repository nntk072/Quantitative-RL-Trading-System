//! Tick execution quote of an order (NATIVE-BROKER-F64, D-50): `TradingEnv._resolve_randomized_tick_quote`
//! with `market_data.loading.ticks.resolve_tick_execution` and its `nearest_tick_execution` fallback.
//!
//! An order arrives after a sampled latency in `[0, max_latency)` nanoseconds (zero draws nothing, the production
//! default). The quote is the first tick at or after arrival, unless that tick is further away than the quote-wait
//! cap. When that gives no quote, the nearest tick at or after the order within the same cap is used. The sampled
//! latency comes from a [`NumpyGenerator`], so the draw matches numpy's `Generator.integers`.

use crate::tick_exit::TickBook;
use crate::{BrokerError, Quote};
use qrl_domain::numpy_random::NumpyGenerator;

/// The executable quote of one order and the arrival it was resolved at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickExecutionQuote {
    pub order_ns: i64,
    pub arrival_ns: i64,
    pub tick_ns: i64,
    pub quote: Quote,
    pub latency_ns: i64,
}

/// The sampled latency: zero without a draw when the bound is zero, else a value in `[0, bound)`.
pub fn sample_latency_ns(
    max_latency_ns_exclusive: i64,
    rng: &mut NumpyGenerator,
) -> Result<i64, BrokerError> {
    match max_latency_ns_exclusive {
        bound if bound < 0 => Err(BrokerError::InvalidLatency),
        0 => Ok(0),
        bound => Ok(rng.integers_below(bound as u64) as i64),
    }
}

/// `resolve_tick_execution` after the latency: the first tick at or after arrival, if within the wait cap.
pub fn resolve_tick_execution(
    book: &TickBook,
    order_ns: i64,
    latency_ns: i64,
    max_quote_wait_ns: i64,
) -> Option<TickExecutionQuote> {
    let arrival_ns = order_ns + latency_ns;
    let index = book.lower_bound(arrival_ns);
    let tick_ns = *book.ts_ns.get(index)?;
    if tick_ns - arrival_ns > max_quote_wait_ns {
        return None;
    }
    Some(TickExecutionQuote {
        order_ns,
        arrival_ns,
        tick_ns,
        quote: Quote {
            bid: book.bid[index],
            ask: book.ask[index],
        },
        latency_ns,
    })
}

/// `nearest_tick_execution`: the first tick at or after the order, within the gap cap (no latency).
pub fn nearest_tick_execution(
    book: &TickBook,
    order_ns: i64,
    max_gap_ns: i64,
) -> Option<TickExecutionQuote> {
    resolve_tick_execution(book, order_ns, 0, max_gap_ns)
}

/// `_resolve_randomized_tick_quote` for one order: sampled latency, the resolver, then the nearest fallback.
/// `None` means no executable quote within the cap (the caller raises `TickExecutionUnavailable`).
pub fn resolve_randomized_tick_quote(
    book: &TickBook,
    order_ns: i64,
    max_latency_ns_exclusive: i64,
    max_quote_wait_ns: i64,
    rng: &mut NumpyGenerator,
) -> Result<Option<TickExecutionQuote>, BrokerError> {
    let latency_ns = sample_latency_ns(max_latency_ns_exclusive, rng)?;
    Ok(
        resolve_tick_execution(book, order_ns, latency_ns, max_quote_wait_ns)
            .or_else(|| nearest_tick_execution(book, order_ns, max_quote_wait_ns)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sampled_latency_moves_the_arrival_to_the_next_tick() {
        let book = TickBook::new(
            vec![100, 200, 300],
            vec![1.0, 2.0, 3.0],
            vec![1.5, 2.5, 3.5],
        )
        .expect("valid book");
        let quote = resolve_tick_execution(&book, 150, 60, 1_000).expect("a tick follows arrival");
        assert_eq!(quote.arrival_ns, 210);
        assert_eq!(quote.tick_ns, 300);
        assert_eq!(quote.quote, Quote { bid: 3.0, ask: 3.5 });
    }

    #[test]
    fn a_tick_further_than_the_wait_is_not_executable() {
        let book =
            TickBook::new(vec![100, 900], vec![1.0, 2.0], vec![1.5, 2.5]).expect("valid book");
        assert!(resolve_tick_execution(&book, 150, 0, 500).is_none());
        assert!(nearest_tick_execution(&book, 150, 500).is_none());
    }

    #[test]
    fn a_negative_latency_bound_is_refused() {
        let mut rng = NumpyGenerator::from_entropy(1);
        assert_eq!(
            sample_latency_ns(-1, &mut rng),
            Err(BrokerError::InvalidLatency)
        );
    }
}
