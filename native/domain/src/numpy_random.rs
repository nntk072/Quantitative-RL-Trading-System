//! A numpy-compatible random generator (NATIVE-DOMAIN, D-50): `numpy.random.default_rng(entropy)`, i.e. a
//! `SeedSequence` over the 128-bit entropy, seeding a PCG64, and `Generator.integers(0, bound)` for an
//! `int64` draw.
//!
//! The tick-execution latency of the Python environment is `rng.integers(0, max_latency_ns)` on the generator
//! of `market_data/loading/ticks.py::event_keyed_execution_rng`. The caller derives the 128-bit entropy from the
//! execution seed and the event key (SHA-256 of `"{seed}:{key}"`, first 16 bytes, big-endian), so this module
//! needs no hash dependency. The fixture `tests/fixtures/parity/native/domain/numpy_random_v1.json` pins every value against numpy.

const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;
/// The PCG64 default multiplier (`PCG_DEFAULT_MULTIPLIER_128`).
const PCG_MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut value = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    value = value.wrapping_mul(*hash_const);
    value ^ (value >> XSHIFT)
}

fn mix(x: u32, y: u32) -> u32 {
    let result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^ (result >> XSHIFT)
}

/// The 32-bit words of a non-negative integer, least significant first (`SeedSequence` coercion).
fn entropy_words(entropy: u128) -> Vec<u32> {
    if entropy == 0 {
        return vec![0];
    }
    let mut words = Vec::new();
    let mut rest = entropy;
    while rest > 0 {
        words.push(rest as u32);
        rest >>= 32;
    }
    words
}

/// `SeedSequence.generate_state(4, uint64)`: four 64-bit words from the 128-bit entropy.
pub fn seed_sequence_words(entropy: u128) -> [u64; 4] {
    let input = entropy_words(entropy);
    const POOL: usize = 4;
    let mut pool = [0u32; POOL];
    let mut hash_const = INIT_A;
    for (i, slot) in pool.iter_mut().enumerate() {
        *slot = hashmix(input.get(i).copied().unwrap_or(0), &mut hash_const);
    }
    for i_src in 0..POOL {
        for i_dst in 0..POOL {
            if i_src != i_dst {
                let hashed = hashmix(pool[i_src], &mut hash_const);
                pool[i_dst] = mix(pool[i_dst], hashed);
            }
        }
    }
    for &word in input.iter().skip(POOL) {
        for slot in pool.iter_mut() {
            let hashed = hashmix(word, &mut hash_const);
            *slot = mix(*slot, hashed);
        }
    }
    let mut out32 = [0u32; 8];
    let mut hash_const = INIT_B;
    for (i, slot) in out32.iter_mut().enumerate() {
        let mut data = pool[i % POOL];
        data ^= hash_const;
        hash_const = hash_const.wrapping_mul(MULT_B);
        data = data.wrapping_mul(hash_const);
        *slot = data ^ (data >> XSHIFT);
    }
    let mut out = [0u64; 4];
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = u64::from(out32[2 * i]) | (u64::from(out32[2 * i + 1]) << 32);
    }
    out
}

/// PCG64 with numpy's buffered 32-bit output.
#[derive(Debug, Clone)]
pub struct NumpyGenerator {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl NumpyGenerator {
    /// `numpy.random.default_rng(entropy)` for a 128-bit entropy.
    pub fn from_entropy(entropy: u128) -> Self {
        let words = seed_sequence_words(entropy);
        let initstate = (u128::from(words[0]) << 64) | u128::from(words[1]);
        let initseq = (u128::from(words[2]) << 64) | u128::from(words[3]);
        let mut generator = NumpyGenerator {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        generator.step();
        generator.state = generator.state.wrapping_add(initstate);
        generator.step();
        generator
    }

    /// The PCG64 state and increment (for the fixture comparison).
    pub fn raw_state(&self) -> (u128, u128) {
        (self.state, self.inc)
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
    }

    fn output(state: u128) -> u64 {
        let hi = (state >> 64) as u64;
        let lo = state as u64;
        (hi ^ lo).rotate_right((state >> 122) as u32)
    }

    /// The next 64-bit output (`pcg64_random_r`).
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        Self::output(self.state)
    }

    /// The next 32-bit output: the low half of a 64-bit draw, then its high half from the buffer.
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        next as u32
    }

    fn lemire32(&mut self, rng: u32) -> u32 {
        let rng_excl = rng + 1;
        let mut m = u64::from(self.next_u32()) * u64::from(rng_excl);
        let mut leftover = m as u32;
        if leftover < rng_excl {
            let threshold = (u32::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = u64::from(self.next_u32()) * u64::from(rng_excl);
                leftover = m as u32;
            }
        }
        (m >> 32) as u32
    }

    fn lemire64(&mut self, rng: u64) -> u64 {
        let rng_excl = rng + 1;
        let mut m = u128::from(self.next_u64()) * u128::from(rng_excl);
        let mut leftover = m as u64;
        if leftover < rng_excl {
            let threshold = (u64::MAX - rng) % rng_excl;
            while leftover < threshold {
                m = u128::from(self.next_u64()) * u128::from(rng_excl);
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }

    /// `Generator.integers(0, bound)` for `int64`: a value in `[0, bound)`. `bound` must be at least one; a bound
    /// of one returns zero without a draw, as numpy does.
    pub fn integers_below(&mut self, bound: u64) -> u64 {
        assert!(bound >= 1, "integers_below needs a positive bound");
        let rng = bound - 1;
        if rng == 0 {
            return 0;
        }
        if rng <= u64::from(u32::MAX) {
            if rng == u64::from(u32::MAX) {
                return u64::from(self.next_u32());
            }
            return u64::from(self.lemire32(rng as u32));
        }
        if rng == u64::MAX {
            return self.next_u64();
        }
        self.lemire64(rng)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_entropy_is_one_zero_word() {
        assert_eq!(entropy_words(0), vec![0]);
        assert_eq!(entropy_words(1 << 40), vec![0, 1 << 8]);
    }

    #[test]
    fn a_bound_of_one_draws_nothing() {
        let mut a = NumpyGenerator::from_entropy(7);
        let mut b = NumpyGenerator::from_entropy(7);
        assert_eq!(a.integers_below(1), 0);
        assert_eq!(
            a.next_u64(),
            b.next_u64(),
            "the zero-range draw consumes nothing"
        );
    }
}
