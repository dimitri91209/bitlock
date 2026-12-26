// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single canonical Castagnoli 32-bit cyclic redundancy check (`CRC32C`, polynomial `0x1EDC6F41`).
//!
//! Provides incremental and one-shot software `CRC32C` computation using the reflected Castagnoli
//! polynomial `0x82F6_3B78` for `.bitlock` container integrity footers, multi-shard checkpoint index
//! verification, and runtime cache isolation keys.
//!
//! Used by: `.bitlock` container readers/writers, multi-shard packagers, codec cache keys, and tests.
//! Calls: None (pure integer bitwise arithmetic over `GF(2)`).

/// Reflected Castagnoli `CRC32C` generator polynomial (`0x82F6_3B78`, bit-reversal of `0x1EDC_6F41`).
/// Used by: `crc32c_update`.
/// Calls: None (constant).
pub const CRC32C_REFLECTED_POLY: u32 = 0x82F6_3B78;

/// Incrementally update a running Castagnoli `CRC32C` checksum (seeded at `0`) over `data`.
///
/// Mathematical exactness: Pre-inverting (`!crc`), stepping each byte bit-by-bit through polynomial
/// division over `GF(2)` using branchless mask `-(crc & 1)` (`wrapping_neg()`), and post-inverting
/// (`!crc`) satisfies associativity `crc32c_update(crc32c_update(0, a), b) == crc32c_update(0, [a, b])`
/// for arbitrary chunk boundaries.
///
/// Used by: `crc32c` and streaming `.bitlock` / multi-shard index checksum accumulators.
/// Calls: None (pure bitwise arithmetic).
#[inline]
pub fn crc32c_update(mut crc: u32, data: &[u8]) -> u32 {
    crc = !crc;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32C_REFLECTED_POLY & mask);
        }
    }
    !crc
}

/// Compute the complete Castagnoli `CRC32C` checksum of `data` in one call.
///
/// Used by: Container chunk footers, runtime cache tags, and unit tests.
/// Calls: `crc32c_update`.
#[inline]
pub fn crc32c(data: &[u8]) -> u32 {
    crc32c_update(0, data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc32c_rfc3720_standard_vector_and_streaming_associativity() {
        // RFC 3720 iSCSI standard check value for ASCII "123456789" is 0xE306_9283.
        let vec = b"123456789";
        assert_eq!(crc32c(vec), 0xE306_9283);

        let part1 = crc32c_update(0, &vec[..4]);
        let part2 = crc32c_update(part1, &vec[4..]);
        assert_eq!(part2, 0xE306_9283);
    }
}
