// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
// Rescued unwired helper (`A6-006`, originally in `engine/src/codec/gpu_execution_metadata.rs:1340-1398`).
//
// Pure-bit exact helper extracting 1-byte `e_max[16]` (`u8` IEEE-754 biased exponent per row,
// `0` = exact zero row) from a swizzled plane's scale region whenever row scales are exact
// powers of two (`TILE_SCALE_EXP8_16`, `TILE_SCALE_F32_16`, `TILE_SCALE_BF16_16`).
// Returns `None` on non-power-of-two, negative, or `TILE_SCALE_NONE` inputs.
//
// Dependencies to re-wire:
//   `TILE_SCALE_NONE`, `TILE_SCALE_EXP8_16`, `TILE_SCALE_F32_16`, `TILE_SCALE_BF16_16`
//   from `engine/src/codec/gpu_execution_metadata.rs`.

pub fn extract_swizzled_plane_emax_exp8(
    scale_fmt: u8,
    scale_region: &[u8],
    tile_count: usize,
) -> Option<Vec<u8>> {
    match scale_fmt {
        TILE_SCALE_NONE => None,
        TILE_SCALE_EXP8_16 => {
            let need = tile_count.checked_mul(16)?;
            if scale_region.len() < need {
                return None;
            }
            Some(scale_region[..need].to_vec())
        }
        TILE_SCALE_F32_16 => {
            let need = tile_count.checked_mul(64)?;
            if scale_region.len() < need {
                return None;
            }
            let mut out = Vec::with_capacity(tile_count * 16);
            for c in scale_region[..need].chunks_exact(4) {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let sign = bits >> 31;
                let exp8 = ((bits >> 23) & 0xFF) as u8;
                let mant = bits & 0x7F_FFFF;
                if (bits & 0x7FFF_FFFF) == 0 {
                    out.push(0u8);
                } else if sign == 0 && (1..=254).contains(&exp8) && mant == 0 {
                    out.push(exp8);
                } else {
                    return None;
                }
            }
            Some(out)
        }
        TILE_SCALE_BF16_16 => {
            let need = tile_count.checked_mul(32)?;
            if scale_region.len() < need {
                return None;
            }
            let mut out = Vec::with_capacity(tile_count * 16);
            for c in scale_region[..need].chunks_exact(2) {
                let bf = u16::from_le_bytes([c[0], c[1]]);
                let sign = bf >> 15;
                let exp8 = ((bf >> 7) & 0xFF) as u8;
                let mant = bf & 0x7F;
                if (bf & 0x7FFF) == 0 {
                    out.push(0u8);
                } else if sign == 0 && (1..=254).contains(&exp8) && mant == 0 {
                    out.push(exp8);
                } else {
                    return None;
                }
            }
            Some(out)
        }
        _ => None,
    }
}
