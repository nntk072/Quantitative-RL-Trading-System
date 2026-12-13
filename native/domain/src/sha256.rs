//! SHA-256 (FIPS 180-4) and the keyed execution entropy of the Python environment (NATIVE-DOMAIN, D-86).
//!
//! `market_data/loading/ticks.py::event_keyed_execution_rng` seeds numpy with the first 16 bytes, big-endian, of
//! `sha256(f"{execution_seed}:{event_key}")`. `execution_entropy` reproduces that 128-bit value, so
//! `numpy_random::NumpyGenerator::from_entropy` gives the same generator as the Python reference. The implementation
//! has no external dependency; `tests` pin it to published vectors and to values computed with `hashlib`.

const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

const H0: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

fn compress(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(*chunk);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(value);
    }
}

/// SHA-256 digest of `data`.
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = H0;
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        compress(&mut state, block);
    }
    let mut digest = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        digest[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// The 128-bit entropy of `event_keyed_execution_rng(execution_seed, event_key)`: the first 16 bytes of
/// `sha256("{execution_seed}:{event_key}")`, big-endian.
pub fn execution_entropy(execution_seed: i64, event_key: &str) -> u128 {
    let text = format!("{execution_seed}:{event_key}");
    let digest = sha256(text.as_bytes());
    let mut first = [0u8; 16];
    first.copy_from_slice(&digest[..16]);
    u128::from_be_bytes(first)
}

#[cfg(test)]
mod tests {
    use super::{execution_entropy, sha256};

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn empty_message_matches_the_fips_vector() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn abc_matches_the_fips_vector() {
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn multi_block_message_matches_hashlib() {
        // 1000 bytes spans several 64-byte blocks, with the length field in a later block.
        let data: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        assert_eq!(
            hex(&sha256(&data)),
            "4e4c294b331f7a2099a379bec34b9f9fc03dc46ab465d998f4d683da53487e6d"
        );
    }

    #[test]
    fn keyed_entropy_matches_the_python_reference() {
        // hashlib.sha256(b"7:bar_fill:1700000000000000000").digest()[:16], big-endian.
        assert_eq!(
            execution_entropy(7, "bar_fill:1700000000000000000"),
            86_892_665_607_974_075_248_177_144_708_026_684_326u128
        );
    }
}

/// The keyed execution latency of `event_keyed_execution_rng(seed, key).integers(0, max_exclusive)` in nanoseconds.
///
/// A zero bound is a zero delay, as the Python caller treats `max_latency_ns_exclusive == 0`.
pub fn keyed_latency(execution_seed: i64, event_key: &str, max_exclusive: u64) -> u64 {
    if max_exclusive == 0 {
        return 0;
    }
    let mut generator = crate::numpy_random::NumpyGenerator::from_entropy(execution_seed_entropy(
        execution_seed,
        event_key,
    ));
    generator.integers_below(max_exclusive)
}

fn execution_seed_entropy(execution_seed: i64, event_key: &str) -> u128 {
    execution_entropy(execution_seed, event_key)
}

#[cfg(test)]
mod latency_tests {
    use super::keyed_latency;

    #[test]
    fn keyed_latency_matches_numpy_integers() {
        // numpy: default_rng(int.from_bytes(sha256(b"7:bar_fill:1700000000000000000")[:16])).integers(0, bound)
        assert_eq!(
            keyed_latency(7, "bar_fill:1700000000000000000", 30_000_000),
            12_256_717
        );
        assert_eq!(
            keyed_latency(7, "bar_fill:1700000000000000000", 1u64 << 40),
            333_416_789_864
        );
    }

    #[test]
    fn zero_bound_is_zero_delay() {
        assert_eq!(keyed_latency(7, "bar_fill:1700000000000000000", 0), 0);
    }
}
