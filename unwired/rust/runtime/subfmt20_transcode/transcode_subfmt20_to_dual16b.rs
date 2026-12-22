// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
// Rescued unwired transcoder (`A11-002`, originally inside
// `engine/src/runtime/plan_binder.rs:817-930`, `transcode_v3_payload_bf16_compat`).
//
// Bit-exact transcoder unpacking `TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4` (subfmt 20:
// 7 weight slices + 2-of-4 sparse aux) into dense `TILE_SUBFMT_DUAL_16B_INT8` +
// `exp8_16_to_f32_bits_exact`. Useful if targeting a backend without native subfmt 20 support.
//
// Dependencies to re-wire (from `engine/src/runtime/plan_binder.rs` / `codec/`):
//   `TILE_SUBFMT_DIRECT_8OCT_INT8_INT4_SPARSE4`, `TILE_SUBFMT_DUAL_16B_INT8`,
//   `TILE_SCALE_EXP8_16`, `TILE_SCALE_F32_16`, `V3_TILE_PLANE_MAGIC`, `SwizzledTilePlaneHeader`,
//   `LSI4_DTYPE_F16`, `LSI4_DTYPE_I8`, `ENC_SWIZZLED_INT8`, `PlaneBuild`,
//   `pack_weight_slice_wmma_int8_dense_tile`, `exp8_16_to_f32_bits_exact`.

fn transcode_subfmt20_to_dual16b_snippet(
    shdr: &SwizzledTilePlaneHeader,
    pslice: &[u8],
    idx_bytes: &[u8],
    indexed: bool,
    tcount: usize,
    native_dtype: u8,
    tier_id: u8,
    plane_flags: u8,
    elem_count: u64,
) -> Result<PlaneBuild, String> {
    if shdr.weight_slice_count != 7 || shdr.aux_stride_64 < 2 {
        return Err("invalid subfmt 20 header in compat transcode".to_string());
    }
    let exp_bias = if native_dtype == LSI4_DTYPE_F16 {
        29
    } else {
        141
    };
    let new_weight_slice_count = 8u8;
    let weight_slice_offset = 256usize;
    let weight_slice_len = tcount * (new_weight_slice_count as usize) * 256;
    let aux_offset = weight_slice_offset + weight_slice_len;
    let scale_offset = aux_offset;
    let scale_len = tcount * 64;
    let new_idx_offset = if indexed { scale_offset + scale_len } else { 0 };
    let total_len = if indexed {
        new_idx_offset + tcount * 4
    } else {
        scale_offset + scale_len
    };

    let new_hdr = SwizzledTilePlaneHeader {
        magic: V3_TILE_PLANE_MAGIC,
        subfmt: TILE_SUBFMT_DUAL_16B_INT8,
        scale_fmt: TILE_SCALE_F32_16,
        weight_slice_count: new_weight_slice_count,
        aux_stride_64: 0,
        tile_count: shdr.tile_count,
        blocks_per_row: shdr.blocks_per_row,
        weight_slice_offset: weight_slice_offset as u32,
        scale_offset: scale_offset as u32,
        aux_offset: aux_offset as u32,
        idx_offset: new_idx_offset as u32,
    };
    let mut pdata = Vec::with_capacity(total_len);
    pdata.extend_from_slice(bytemuck::bytes_of(&new_hdr));
    pdata.resize(weight_slice_offset, 0u8);
    if pslice.len() >= 44 && pdata.len() >= 44 {
        pdata[32..44].copy_from_slice(&pslice[32..44]);
    }

    let src_aux_stride = (shdr.aux_stride_64 as usize) * 64;
    let src_sc_stride = if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
        16usize
    } else {
        64usize
    };

    for t in 0..tcount {
        let weight_slices = (shdr.weight_slice_offset as usize) + t * 1792;
        let weight_slice_src = &pslice[weight_slices..weight_slices + 1792];
        let aux_s = (shdr.aux_offset as usize) + t * src_aux_stride;
        let aux_src = &pslice[aux_s..aux_s + src_aux_stride];

        let mut lo8 = [[0u8; 64]; 16];
        for s in 0..2usize {
            for half in 0..2usize {
                for r in 0..16usize {
                    let lane = (half << 4) | r;
                    let base_j = s * 32 + half * 16;
                    for b in 0..8usize {
                        let mb = weight_slice_src[1024 + s * 256 + lane * 8 + b];
                        lo8[r][base_j + 2 * b] = (mb & 0xF) << 4;
                        lo8[r][base_j + 2 * b + 1] = (mb >> 4) << 4;
                    }
                }
            }
        }
        for half in 0..2usize {
            for r in 0..16usize {
                let lane = (half << 4) | r;
                let vidx = u32::from_le_bytes(aux_src[lane * 4..lane * 4 + 4].try_into().unwrap());
                for q in 0..8usize {
                    let gq = half * 8 + q;
                    let qb = gq * 4;
                    let pbyte = weight_slice_src[1536 + lane * 8 + q];
                    let sel4 = ((vidx >> (4 * q)) & 0xF) as usize;
                    let l0 = sel4 & 3;
                    let l1 = (sel4 >> 2) & 3;
                    if l0 != l1 {
                        lo8[r][qb + l0] |= pbyte & 0xF;
                        lo8[r][qb + l1] |= (pbyte >> 4) & 0xF;
                    }
                }
            }
        }
        pdata.extend_from_slice(&weight_slice_src[0..1024]);
        pdata.extend_from_slice(&pack_weight_slice_wmma_int8_dense_tile(&lo8));
    }
    for t in 0..tcount {
        let sc_s = (shdr.scale_offset as usize) + t * src_sc_stride;
        let sc_src = &pslice[sc_s..sc_s + src_sc_stride];
        if shdr.scale_fmt == TILE_SCALE_EXP8_16 {
            for &et in &sc_src[0..16] {
                let bits = exp8_16_to_f32_bits_exact(et, exp_bias);
                pdata.extend_from_slice(&bits.to_le_bytes());
            }
        } else {
            pdata.extend_from_slice(&sc_src[0..64]);
        }
    }
    if indexed {
        pdata.extend_from_slice(idx_bytes);
    }
    Ok(PlaneBuild {
        tier_id,
        plane_flags,
        elem_dtype: LSI4_DTYPE_I8,
        encoding: ENC_SWIZZLED_INT8,
        elem_count,
        data: pdata,
    })
}
