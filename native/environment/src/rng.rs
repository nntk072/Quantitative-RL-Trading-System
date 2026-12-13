//! Independent per-episode random streams with explicit seed derivation.
//!
//! The deterministic kernel draws nothing; the streams exist so that a stochastic execution or
//! policy model added later cannot share state with another stream or depend on thread order.

/// A named stream of one episode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// Market-side randomness such as randomized fill latency.
    Market,
    /// Policy-side randomness such as exploration noise.
    Policy,
    /// Tie-breaking randomness.
    Tie,
}

impl Stream {
    const fn tag(self) -> u64 {
        match self {
            Stream::Market => 0x6d61_726b_6574_0001,
            Stream::Policy => 0x706f_6c69_6379_0002,
            Stream::Tie => 0x7469_6573_0000_0003,
        }
    }
}

/// SplitMix64 finalizer. Maps distinct inputs to well-mixed outputs.
pub const fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Seed of one stream of an episode. Depends only on the episode seed and the stream name.
pub const fn stream_seed(episode_seed: u64, stream: Stream) -> u64 {
    splitmix64(episode_seed ^ stream.tag())
}
