// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Binary `STRP` v1 expert residency profile I/O and pure-integer heat ranking.
//!
//! Ported from `Strata-orig/src/core/expert_cache.cpp` (`read_expert_profile`,
//! `write_expert_profile`, `rank_learned_profile`) with `f64` heat replaced by
//! exact `u64` integer heat (`Core Rules 1, 2, 4, 14` — zero float math, zero
//! OS-specific syscalls, `std` only).
//!
//! Wire format (little-endian):
//! - Bytes `[0..4]`   magic `"STRP"`
//! - Words `[0..5]`   `u32[5]`: `(version=1, num_layers, num_experts, requested_slots, num_ranked)`
//! - Pairs            `num_ranked` entries of `(layer: u16, expert: u16)`
//! - Optional rank    `num_layers * num_experts` `i32` entries (`-1` if absent, else rank index;
//!                    written by `write_expert_profile_atomic`, ignored by `decode_expert_profile`
//!                    for read compatibility with older `make_profile.py` files)
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::{expert_cache, mod}`.
//! Calls: `std::fs`, `std::io`, `std::path`.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Monotonic counter keeping concurrent in-process atomic profile writes on disjoint temp files.
static NEXT_TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Four-byte magic prefix for Strata expert profile files.
pub const EXPERT_PROFILE_MAGIC: [u8; 4] = *b"STRP";

/// Supported binary profile format version.
pub const EXPERT_PROFILE_VERSION: u32 = 1;

/// Byte length of the fixed header (`4` magic bytes + `5 x u32` header words).
pub const EXPERT_PROFILE_HEADER_BYTES: usize = 4 + 5 * 4;

/// Maximum layer or expert dimension representable as `u16` in `STRP` v1 pairs.
pub const EXPERT_PROFILE_MAX_DIM: u32 = u16::MAX as u32;

/// Sentinel stored in the trailing rank lookup table for unranked `(layer, expert)` pairs.
pub const EXPERT_PROFILE_UNRANKED: i32 = -1;

/// Validated expert residency profile loaded from a `STRP` v1 byte stream or file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertProfile {
    pub num_layers: u32,
    pub num_experts: u32,
    pub requested_slots: u32,
    pub ranked: Vec<(u32, u32)>,
}

/// Apply one exact integer exponential moving decay step (`heat -= heat >> decay_shift; heat += add`).
///
/// Replaces floating-point `heat = heat * alpha + weight` without float rounding or drift.
#[inline]
pub fn update_integer_heat(current_heat: u64, decay_shift: u32, add_weight: u64) -> u64 {
    let decayed = if decay_shift >= u64::BITS {
        current_heat
    } else {
        current_heat.saturating_sub(current_heat >> decay_shift)
    };
    decayed.saturating_add(add_weight)
}

/// Rank every `(layer, expert)` pair deterministically using exact `u64` integer heat.
///
/// Ordering matches `Strata-orig/src/core/expert_cache.cpp::rank_learned_profile`:
/// 1. Currently resident experts (`resident_mask[idx] != 0`) before non-resident experts.
/// 2. Higher integer heat (`heat_u64[idx]`) first.
/// 3. Earlier position in `prior` (first occurrence wins) for equal heat.
/// 4. Smaller flat index `layer * num_experts + expert` as final deterministic tie-breaker.
pub fn rank_learned_profile(
    num_layers: u32,
    num_experts: u32,
    resident_mask: &[u8],
    heat_u64: &[u64],
    prior: &[(u32, u32)],
) -> Result<Vec<(u32, u32)>, String> {
    let total = (num_layers as usize)
        .checked_mul(num_experts as usize)
        .ok_or_else(|| "rank_learned_profile: num_layers * num_experts overflow".to_string())?;
    let mut prior_rank = vec![usize::MAX; total];
    let experts_usize = num_experts as usize;
    for (rank_idx, &(layer, expert)) in prior.iter().enumerate() {
        if layer < num_layers && expert < num_experts {
            let flat = (layer as usize) * experts_usize + (expert as usize);
            if prior_rank[flat] == usize::MAX {
                prior_rank[flat] = rank_idx;
            }
        }
    }

    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&idx_a, &idx_b| {
        let res_a = resident_mask.get(idx_a).copied().unwrap_or(0) != 0;
        let res_b = resident_mask.get(idx_b).copied().unwrap_or(0) != 0;
        let h_a = heat_u64.get(idx_a).copied().unwrap_or(0);
        let h_b = heat_u64.get(idx_b).copied().unwrap_or(0);
        res_b
            .cmp(&res_a)
            .then_with(|| h_b.cmp(&h_a))
            .then_with(|| prior_rank[idx_a].cmp(&prior_rank[idx_b]))
            .then_with(|| idx_a.cmp(&idx_b))
    });

    Ok(order
        .into_iter()
        .map(|flat| ((flat / experts_usize) as u32, (flat % experts_usize) as u32))
        .collect())
}

/// Encode a `STRP` v1 expert profile into little-endian bytes including the trailing rank table.
pub fn encode_expert_profile(
    num_layers: u32,
    num_experts: u32,
    ranked: &[(u32, u32)],
) -> Result<Vec<u8>, String> {
    if num_layers == 0
        || num_experts == 0
        || num_layers > EXPERT_PROFILE_MAX_DIM
        || num_experts > EXPERT_PROFILE_MAX_DIM
    {
        return Err(format!(
            "encode_expert_profile: dimensions {num_layers}x{num_experts} out of 1..={EXPERT_PROFILE_MAX_DIM}"
        ));
    }
    let total_entries = (num_layers as usize)
        .checked_mul(num_experts as usize)
        .ok_or_else(|| "encode_expert_profile: rank table size overflow".to_string())?;
    let num_ranked_u32 = u32::try_from(ranked.len())
        .map_err(|_| "encode_expert_profile: ranked list exceeds u32::MAX".to_string())?;

    let mut rank_table = vec![EXPERT_PROFILE_UNRANKED; total_entries];
    let experts_usize = num_experts as usize;
    let pairs_bytes = ranked
        .len()
        .checked_mul(4)
        .ok_or_else(|| "encode_expert_profile: pairs byte size overflow".to_string())?;
    let table_bytes = total_entries
        .checked_mul(4)
        .ok_or_else(|| "encode_expert_profile: table byte size overflow".to_string())?;
    let total_bytes = EXPERT_PROFILE_HEADER_BYTES
        .checked_add(pairs_bytes)
        .and_then(|n| n.checked_add(table_bytes))
        .ok_or_else(|| "encode_expert_profile: encoded byte size overflow".to_string())?;

    let mut out = Vec::with_capacity(total_bytes);
    out.extend_from_slice(&EXPERT_PROFILE_MAGIC);
    out.extend_from_slice(&EXPERT_PROFILE_VERSION.to_le_bytes());
    out.extend_from_slice(&num_layers.to_le_bytes());
    out.extend_from_slice(&num_experts.to_le_bytes());
    out.extend_from_slice(&num_ranked_u32.to_le_bytes());
    out.extend_from_slice(&num_ranked_u32.to_le_bytes());

    for (rank_idx, &(layer, expert)) in ranked.iter().enumerate() {
        if layer >= num_layers || expert >= num_experts {
            return Err(format!(
                "encode_expert_profile: pair {rank_idx} ({layer}, {expert}) out of range {num_layers}x{num_experts}"
            ));
        }
        let rank_i32 = i32::try_from(rank_idx)
            .map_err(|_| "encode_expert_profile: rank index exceeds i32::MAX".to_string())?;
        let flat = (layer as usize) * experts_usize + (expert as usize);
        if rank_table[flat] == EXPERT_PROFILE_UNRANKED {
            rank_table[flat] = rank_i32;
        }
        out.extend_from_slice(&(layer as u16).to_le_bytes());
        out.extend_from_slice(&(expert as u16).to_le_bytes());
    }
    for entry in rank_table {
        out.extend_from_slice(&entry.to_le_bytes());
    }
    Ok(out)
}

/// Decode and validate a `STRP` v1 expert profile from little-endian bytes.
///
/// Validates magic, version, exact `(expected_layers, expected_experts)` dimensions,
/// `num_ranked <= requested_slots`, truncation, and every `(layer, expert)` bound.
pub fn decode_expert_profile(
    bytes: &[u8],
    expected_layers: u32,
    expected_experts: u32,
) -> Result<ExpertProfile, String> {
    if bytes.len() < EXPERT_PROFILE_HEADER_BYTES {
        return Err(format!(
            "decode_expert_profile: buffer too short ({} bytes, need at least {EXPERT_PROFILE_HEADER_BYTES})",
            bytes.len()
        ));
    }
    if bytes[0..4] != EXPERT_PROFILE_MAGIC {
        return Err("decode_expert_profile: missing STRP magic prefix".to_string());
    }
    let version = read_u32_le(bytes, 4);
    if version != EXPERT_PROFILE_VERSION {
        return Err(format!(
            "decode_expert_profile: unsupported version {version} (expected {EXPERT_PROFILE_VERSION})"
        ));
    }
    let num_layers = read_u32_le(bytes, 8);
    let num_experts = read_u32_le(bytes, 12);
    let requested_slots = read_u32_le(bytes, 16);
    let num_ranked = read_u32_le(bytes, 20);
    if num_layers != expected_layers || num_experts != expected_experts {
        return Err(format!(
            "decode_expert_profile: profile shape {num_layers}x{num_experts} does not match model {expected_layers}x{expected_experts}"
        ));
    }
    if num_ranked > requested_slots {
        return Err(format!(
            "decode_expert_profile: num_ranked ({num_ranked}) exceeds requested_slots ({requested_slots})"
        ));
    }
    let ranked_count = num_ranked as usize;
    let pairs_bytes = ranked_count
        .checked_mul(4)
        .ok_or_else(|| "decode_expert_profile: pairs byte size overflow".to_string())?;
    let pairs_end = EXPERT_PROFILE_HEADER_BYTES
        .checked_add(pairs_bytes)
        .ok_or_else(|| "decode_expert_profile: pairs offset overflow".to_string())?;
    if bytes.len() < pairs_end {
        return Err(format!(
            "decode_expert_profile: ranked pair list truncated ({} bytes, need {pairs_end})",
            bytes.len()
        ));
    }

    let mut ranked = Vec::with_capacity(ranked_count);
    for idx in 0..ranked_count {
        let base = EXPERT_PROFILE_HEADER_BYTES + idx * 4;
        let layer = u16::from_le_bytes([bytes[base], bytes[base + 1]]) as u32;
        let expert = u16::from_le_bytes([bytes[base + 2], bytes[base + 3]]) as u32;
        if layer >= expected_layers || expert >= expected_experts {
            return Err(format!(
                "decode_expert_profile: pair {idx} ({layer}, {expert}) out of range {expected_layers}x{expected_experts}"
            ));
        }
        ranked.push((layer, expert));
    }

    Ok(ExpertProfile {
        num_layers,
        num_experts,
        requested_slots,
        ranked,
    })
}

/// Read and validate a `STRP` v1 expert profile file from disk.
pub fn read_expert_profile(
    path: impl AsRef<Path>,
    expected_layers: u32,
    expected_experts: u32,
) -> Result<ExpertProfile, String> {
    let path_ref = path.as_ref();
    let bytes = fs::read(path_ref)
        .map_err(|err| format!("read_expert_profile: failed to read '{}': {err}", path_ref.display()))?;
    decode_expert_profile(&bytes, expected_layers, expected_experts)
}

/// Encode and atomically persist a `STRP` v1 expert profile via sibling temp file + rename.
///
/// Removes the temporary file on any write, sync, or rename failure so the destination
/// file is never left partially written.
pub fn write_expert_profile_atomic(
    path: impl AsRef<Path>,
    num_layers: u32,
    num_experts: u32,
    ranked: &[(u32, u32)],
) -> Result<(), String> {
    let encoded = encode_expert_profile(num_layers, num_experts, ranked)?;
    let dst = path.as_ref();
    let seq = NEXT_TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut tmp_os = dst.as_os_str().to_os_string();
    tmp_os.push(format!(".tmp.{}.{seq}", std::process::id()));
    let tmp_path = Path::new(&tmp_os);

    let write_res = (|| -> std::io::Result<()> {
        let mut file = File::create(tmp_path)?;
        file.write_all(&encoded)?;
        file.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(tmp_path);
        return Err(format!(
            "write_expert_profile_atomic: failed writing '{}': {err}",
            tmp_path.display()
        ));
    }
    if let Err(err) = fs::rename(tmp_path, dst) {
        let _ = fs::remove_file(tmp_path);
        return Err(format!(
            "write_expert_profile_atomic: failed renaming '{}' -> '{}': {err}",
            tmp_path.display(),
            dst.display()
        ));
    }
    Ok(())
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn round_trip_encode_decode_matches_wire_layout() {
        let ranked = vec![(0, 3), (1, 0), (0, 1)];
        let encoded = encode_expert_profile(2, 4, &ranked).expect("encode");
        let expected_len = EXPERT_PROFILE_HEADER_BYTES + ranked.len() * 4 + (2 * 4) * 4;
        assert_eq!(encoded.len(), expected_len);
        assert_eq!(&encoded[0..4], b"STRP");
        assert_eq!(read_u32_le(&encoded, 4), 1);
        assert_eq!(read_u32_le(&encoded, 8), 2);
        assert_eq!(read_u32_le(&encoded, 12), 4);
        assert_eq!(read_u32_le(&encoded, 16), 3);
        assert_eq!(read_u32_le(&encoded, 20), 3);

        // Trailing rank lookup table: (0,3)->0, (1,0)->1, (0,1)->2, others -> -1.
        let tbl_off = EXPERT_PROFILE_HEADER_BYTES + ranked.len() * 4;
        let read_rank = |layer: usize, expert: usize| -> i32 {
            let off = tbl_off + (layer * 4 + expert) * 4;
            i32::from_le_bytes([encoded[off], encoded[off + 1], encoded[off + 2], encoded[off + 3]])
        };
        assert_eq!(read_rank(0, 3), 0);
        assert_eq!(read_rank(1, 0), 1);
        assert_eq!(read_rank(0, 1), 2);
        assert_eq!(read_rank(1, 3), EXPERT_PROFILE_UNRANKED);

        let decoded = decode_expert_profile(&encoded, 2, 4).expect("decode");
        assert_eq!(decoded.num_layers, 2);
        assert_eq!(decoded.num_experts, 4);
        assert_eq!(decoded.requested_slots, 3);
        assert_eq!(decoded.ranked, ranked);

        // Duplicate pair: trailing rank table keeps first occurrence, matching rank_learned_profile.
        let dup_encoded = encode_expert_profile(2, 4, &[(0, 1), (1, 2), (0, 1)]).expect("dup");
        let dup_tbl_off = EXPERT_PROFILE_HEADER_BYTES + 3 * 4;
        let first_rank = i32::from_le_bytes([
            dup_encoded[dup_tbl_off + 4],
            dup_encoded[dup_tbl_off + 5],
            dup_encoded[dup_tbl_off + 6],
            dup_encoded[dup_tbl_off + 7],
        ]);
        assert_eq!(first_rank, 0);
    }

    #[test]
    fn decode_rejects_bad_magic_version_shape_and_bounds() {
        let valid = encode_expert_profile(2, 4, &[(0, 1), (1, 2)]).expect("encode");

        let mut bad_magic = valid.clone();
        bad_magic[0] = b'X';
        assert!(decode_expert_profile(&bad_magic, 2, 4).is_err());

        let mut bad_ver = valid.clone();
        bad_ver[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert!(decode_expert_profile(&bad_ver, 2, 4).is_err());

        assert!(decode_expert_profile(&valid, 3, 4).is_err());
        assert!(decode_expert_profile(&valid[..10], 2, 4).is_err());

        let mut more_ranked_than_slots = valid.clone();
        more_ranked_than_slots[16..20].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_expert_profile(&more_ranked_than_slots, 2, 4).is_err());

        let mut oob_pair = valid.clone();
        oob_pair[EXPERT_PROFILE_HEADER_BYTES + 2..EXPERT_PROFILE_HEADER_BYTES + 4]
            .copy_from_slice(&9u16.to_le_bytes());
        assert!(decode_expert_profile(&oob_pair, 2, 4).is_err());

        // Header-only (no trailing table) with requested_slots > num_ranked must still decode.
        let short_end = EXPERT_PROFILE_HEADER_BYTES + 8;
        let mut legacy = valid[..short_end].to_vec();
        legacy[16..20].copy_from_slice(&10u32.to_le_bytes());
        let decoded = decode_expert_profile(&legacy, 2, 4).expect("legacy decode");
        assert_eq!(decoded.requested_slots, 10);
        assert_eq!(decoded.ranked, vec![(0, 1), (1, 2)]);
    }

    #[test]
    fn rank_learned_profile_orders_resident_heat_prior_and_flat_idx() {
        let resident = [0u8, 1, 0, 1, 0, 0];
        let heat = [900u64, 10, 50, 10, 50, 50];
        // Duplicate prior entry for (1,1): first occurrence wins.
        let prior = [(1u32, 1u32), (1, 0), (0, 1), (1, 1)];
        let ranked = rank_learned_profile(2, 3, &resident, &heat, &prior).expect("rank");
        assert_eq!(
            ranked,
            vec![
                (1, 0), // resident, heat 10, prior rank 1
                (0, 1), // resident, heat 10, prior rank 2
                (0, 0), // non-resident, heat 900
                (1, 1), // non-resident, heat 50, prior rank 0
                (0, 2), // non-resident, heat 50, unranked, flat 2
                (1, 2), // non-resident, heat 50, unranked, flat 5
            ]
        );
    }

    #[test]
    fn integer_heat_decay_is_monotonic_and_saturates() {
        let mut h = 0u64;
        h = update_integer_heat(h, 3, 64);
        assert_eq!(h, 64);
        h = update_integer_heat(h, 3, 0);
        assert_eq!(h, 56);
        assert_eq!(
            update_integer_heat(u64::MAX, 3, 100),
            (u64::MAX - (u64::MAX >> 3)) + 100
        );
        assert_eq!(update_integer_heat(u64::MAX, 64, 100), u64::MAX);
        assert_eq!(update_integer_heat(10, 3, u64::MAX), u64::MAX);
    }

    #[test]
    fn atomic_file_round_trip_cleans_temp_file() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("bitlock_expert_profile_test_{nanos}"));
        fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("experts.strp");
        let ranked = vec![(0, 0), (2, 1), (1, 3)];
        write_expert_profile_atomic(&path, 3, 4, &ranked).expect("write");
        let loaded = read_expert_profile(&path, 3, 4).expect("read");
        assert_eq!(loaded.ranked, ranked);
        let entries: Vec<_> = fs::read_dir(&dir)
            .expect("read_dir")
            .map(|e| e.expect("entry").file_name())
            .collect();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], "experts.strp");
        let _ = fs::remove_dir_all(&dir);
    }
}
