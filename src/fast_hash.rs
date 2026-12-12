//! Fast non-cryptographic hasher for internal integer-keyed maps and sets
//! (zero external dependencies), initialized with a per-process random seed so
//! bucket placement cannot be precomputed offline against hostile binaries.

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::OnceLock;

use sha2_fast::{Digest as _, Sha256 as FastSha256};

const FX_SEED: u64 = 0x517c_c1b7_2722_0a95;

#[inline]
fn process_seed() -> u64 {
    static SEED: OnceLock<u64> = OnceLock::new();
    *SEED.get_or_init(|| RandomState::new().hash_one(FX_SEED))
}

/// Multiplicative integer mixer (FxHash) with zero external dependencies,
/// seeded once per process from `RandomState` to block offline HashDoS.
#[derive(Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    #[inline]
    pub fn with_seed(seed: u64) -> Self {
        Self { hash: seed }
    }

    #[inline]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(FX_SEED);
    }
}

impl Default for FxHasher {
    #[inline]
    fn default() -> Self {
        Self::with_seed(process_seed())
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ]);
            self.mix(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            self.mix(u64::from(word));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes([bytes[0], bytes[1]]);
            self.mix(u64::from(word));
            bytes = &bytes[2..];
        }
        if let Some(&last) = bytes.first() {
            self.mix(u64::from(last));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.mix(i as u64);
        self.mix((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i8(&mut self, i: i8) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i16(&mut self, i: i16) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i32(&mut self, i: i32) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.mix(i as u64);
    }

    #[inline]
    fn write_i128(&mut self, i: i128) {
        self.write_u128(i as u128);
    }

    #[inline]
    fn write_isize(&mut self, i: isize) {
        self.mix(i as u64);
    }
}

#[derive(Clone, Copy, Default)]
pub struct FastBuildHasher;

impl BuildHasher for FastBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

pub type FastHashMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub type FastHashSet<T> = HashSet<T, FastBuildHasher>;

/// Encode raw SHA-256 digest bytes into lowercase ASCII hex without `format!`.
pub(crate) fn encode_sha256_hex(digest: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(digest.len() * 2);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Compute a hardware-accelerated SHA-256 digest (`sha2` 0.11) as 32 raw bytes.
#[inline]
pub(crate) fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    FastSha256::digest(bytes).into()
}

/// Compute a hardware-accelerated SHA-256 digest (`sha2` 0.11) as lowercase hex.
#[inline]
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest: [u8; 32] = FastSha256::digest(bytes).into();
    encode_sha256_hex(&digest)
}

/// Stream all bytes from `reader` into a `sha2_fast::Sha256` hasher using a
/// 64 KiB stack buffer, returning the total byte count hashed.
pub(crate) fn copy_into_sha256(
    reader: &mut impl std::io::Read,
    hasher: &mut FastSha256,
) -> std::io::Result<u64> {
    let mut buffer = [0_u8; 64 * 1024];
    let mut total = 0_u64;
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(total),
            Ok(read) => {
                hasher.update(&buffer[..read]);
                total += read as u64;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_hash_is_deterministic_and_handles_integers_and_bytes() {
        let mut map: FastHashMap<u64, u32> = FastHashMap::default();
        for i in 0..1024_u64 {
            assert_eq!(map.insert(0x0001_4000_0000 + i * 4, i as u32), None);
        }
        assert_eq!(map.len(), 1024);
        for i in 0..1024_u64 {
            assert_eq!(map.get(&(0x0001_4000_0000 + i * 4)), Some(&(i as u32)));
        }

        let mut set: FastHashSet<(u32, u16)> = FastHashSet::default();
        for i in 0..256_u32 {
            assert!(set.insert((i, (i & 0xff) as u16)));
        }
        assert_eq!(set.len(), 256);

        let mut h1 = FxHasher::default();
        let mut h2 = FxHasher::default();
        h1.write(b"abc1234567890");
        h2.write(b"abc1234567890");
        assert_eq!(h1.finish(), h2.finish());
        assert_ne!(h1.finish(), 0);
    }

    #[test]
    fn hardware_sha256_helpers_match_standard_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            encode_sha256_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
