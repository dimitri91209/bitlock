// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pass 3 of checkpoint quantization: dense MLP & attention sibling group encoding.
//!
//! Performs architecture-safe paired channel sorting (`gate_proj`/`up_proj` -> `down_proj`
//! and GQA-joint `v_proj` -> `o_proj`), sibling `{Gate, Up}` 2-way and `{Q, K, V}` 3-way
//! column shift selection, and verification inverse-permutation emission.
//!
//! Used by: `crate::next_gen_codec::quantize_model::quantize_loaded_safetensors_to_parts`.
//! Calls: `crate::next_gen_codec::{anchor_and_pack, binary_format, channel_copermute, column_shift}`,
//!        `super::tensor_groups`.

use super::tensor_groups::{
    detect_attn_prefixes, detect_dense_mlp_prefixes, try_emit_encoded_bf16,
};
use super::QuantizeConfig;
use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
use crate::next_gen_codec::binary_format::{
    align_up_256, le_bytes_to_u16_vec, u16_slice_to_le_bytes, SourceLayout, TensorDescriptorMap,
};
use crate::next_gen_codec::channel_copermute::{
    compute_column_exponent_permutation_bf16_with_mode,
    compute_gqa_joint_permutations_bf16_with_mode, expand_gqa_head_perms, invert_permutation_u16,
    permute_cols_bf16, permute_rows_bf16, permute_vec_bf16,
};
use crate::next_gen_codec::column_shift::{
    select_qkv_three_way_shift_bf16, select_two_way_shared_shift_bf16, QkvShiftSelection,
};
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, OutputTensor};
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn quantize_dense_mlp_and_attn_groups(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
    dense_opts: Bf16EncodeOptions,
    use_subtractive_seven_octave: bool,
    use_p50_p92_copermute: bool,
    consumed: &mut BTreeSet<String>,
    output_tensors: &mut Vec<OutputTensor>,
    descriptors: &mut TensorDescriptorMap,
    encoded_count: &mut usize,
    passthrough_count: &mut usize,
) -> Result<(), String> {

    // 3a. Dense MLP groups: `<prefix>.{gate_proj,up_proj,down_proj}.weight`
    let mlp_prefixes = detect_dense_mlp_prefixes(loaded, consumed);
    for prefix in mlp_prefixes {
        let gate_k = format!("{prefix}.gate_proj.weight");
        let up_k = format!("{prefix}.up_proj.weight");
        let down_k = format!("{prefix}.down_proj.weight");
        let gate_bias_k = format!("{prefix}.gate_proj.bias");
        let up_bias_k = format!("{prefix}.up_proj.bias");

        let g_meta = &loaded.tensors[&gate_k];
        let u_meta = &loaded.tensors[&up_k];
        let d_meta = &loaded.tensors[&down_k];
        if g_meta.shape.len() != 2
            || u_meta.shape.len() != 2
            || d_meta.shape.len() != 2
            || g_meta.shape[0] != d_meta.shape[1]
            || u_meta.shape[0] != d_meta.shape[1]
            || g_meta.shape[1] != u_meta.shape[1]
        {
            continue;
        }
        let (inter, hidden) = (g_meta.shape[0], g_meta.shape[1]);
        let mut g_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&gate_k)?)?;
        let mut u_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&up_k)?)?;
        let mut d_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&down_k)?)?;

        let perm_opt = if cfg.enable_paired_copermute && inter <= u16::MAX as usize {
            let p = compute_column_exponent_permutation_bf16_with_mode(
                &d_w,
                d_meta.shape[0],
                inter,
                use_p50_p92_copermute,
            );
            g_w = permute_rows_bf16(&g_w, inter, hidden, &p);
            u_w = permute_rows_bf16(&u_w, inter, hidden, &p);
            d_w = permute_cols_bf16(&d_w, d_meta.shape[0], inter, &p);
            Some(p)
        } else {
            None
        };
        let inv_perm = perm_opt.as_deref().map(invert_permutation_u16);

        // Strict 2-candidate sibling shift for {Gate, Up}.
        let gu_shift = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&g_w, inter), (&u_w, inter)],
                hidden,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };
        let down_shift = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&d_w, d_meta.shape[0])],
                inter,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };

        // Atomic co-permutation staging (`D-05`): stage into local buffers so partial
        // roofline failure discards all 3 cleanly (`0` half-permuted weights, `0` duplicate keys).
        let mut staged_mlp_tensors = Vec::new();
        let mut staged_mlp_descs = BTreeMap::new();
        let g_ok = try_emit_encoded_bf16(
            &gate_k,
            &g_w,
            1,
            inter,
            hidden,
            gu_shift.as_deref(),
            None,
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("row:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            g_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs / 2,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;
        let u_ok = try_emit_encoded_bf16(
            &up_k,
            &u_w,
            1,
            inter,
            hidden,
            gu_shift.as_deref(),
            if g_ok && gu_shift.is_some() {
                Some(gate_k.as_str())
            } else {
                None
            },
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("row:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            u_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs / 2,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;
        let d_ok = try_emit_encoded_bf16(
            &down_k,
            &d_w,
            1,
            d_meta.shape[0],
            inter,
            down_shift.as_deref(),
            None,
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("col:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            d_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;

        if g_ok && u_ok && d_ok {
            output_tensors.extend(staged_mlp_tensors);
            descriptors.extend(staged_mlp_descs);
            consumed.insert(gate_k.clone());
            consumed.insert(up_k.clone());
            consumed.insert(down_k.clone());
            *encoded_count += 3;

            // If gate_proj.bias or up_proj.bias exist and we permuted, emit permuted bias + inv_perm.
            if let (Some(ref p), Some(ref inv)) = (&perm_opt, &inv_perm) {
                for bias_k in [&gate_bias_k, &up_bias_k] {
                    if let Some(bm) = loaded.tensors.get(bias_k) {
                        if bm.dtype == "BF16" && bm.shape == vec![inter] {
                            let b_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(bias_k)?)?;
                            let pb = permute_vec_bf16(&b_u16, p);
                            output_tensors.push(OutputTensor {
                                name: bias_k.clone(),
                                dtype: "BF16".to_string(),
                                shape: bm.shape.clone(),
                                data: u16_slice_to_le_bytes(&pb),
                            });
                            output_tensors.push(OutputTensor {
                                name: format!("{bias_k}.verify_inv_perm_u16"),
                                dtype: "U16".to_string(),
                                shape: vec![inv.len()],
                                data: u16_slice_to_le_bytes(inv),
                            });
                            consumed.insert(bias_k.clone());
                            *passthrough_count += 1;
                        }
                    }
                }
            }
        }
    }

    // 3b. Attention groups: `<prefix>.{q_proj,k_proj,v_proj,o_proj}.weight`
    let attn_prefixes = detect_attn_prefixes(loaded, consumed);
    for prefix in attn_prefixes {
        let q_k = format!("{prefix}.q_proj.weight");
        let k_k = format!("{prefix}.k_proj.weight");
        let v_k = format!("{prefix}.v_proj.weight");
        let o_k = format!("{prefix}.o_proj.weight");
        let v_bias_k = format!("{prefix}.v_proj.bias");

        let qm = &loaded.tensors[&q_k];
        let km = &loaded.tensors[&k_k];
        let vm = &loaded.tensors[&v_k];
        let om = &loaded.tensors[&o_k];
        if qm.shape.len() != 2
            || km.shape.len() != 2
            || vm.shape.len() != 2
            || om.shape.len() != 2
            || qm.shape[1] != km.shape[1]
            || qm.shape[1] != vm.shape[1]
        {
            continue;
        }
        let hidden = qm.shape[1];
        let q_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&q_k)?)?;
        let k_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&k_k)?)?;
        let mut v_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&v_k)?)?;
        let mut o_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&o_k)?)?;

        // GQA-joint co-permutation for (v_proj rows, o_proj cols) when head geometry is known.
        let mut v_perm_opt: Option<(Vec<u16>, Vec<u16>)> = None; // (v_inv, o_inv)
        let mut v_fwd_perm: Option<Vec<u16>> = None;
        if cfg.enable_paired_copermute {
            if let (Some(nq), Some(nkv), Some(hd)) = (
                cfg.arch_hints.num_attention_heads,
                cfg.arch_hints.num_key_value_heads,
                cfg.arch_hints.head_dim,
            ) {
                if nkv > 0
                    && nq % nkv == 0
                    && vm.shape[0] == nkv * hd
                    && om.shape[1] == nq * hd
                    && om.shape[1] <= u16::MAX as usize
                {
                    if let Ok(head_perms) = compute_gqa_joint_permutations_bf16_with_mode(
                        &o_w,
                        om.shape[0],
                        nq,
                        nkv,
                        hd,
                        use_subtractive_seven_octave
                            || crate::next_gen_codec::binary_format::bitnest_1r_env_enabled(),
                    ) {
                        let (vp, op) = expand_gqa_head_perms(&head_perms, nq, hd);
                        let v_cand = permute_rows_bf16(&v_w, vm.shape[0], hidden, &vp);
                        let o_cand = permute_cols_bf16(&o_w, om.shape[0], om.shape[1], &op);
                        let accept_head_perm =
                            if crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
                                || use_subtractive_seven_octave
                            {
                                let encoded_bytes = |weights: &[u16]| -> usize {
                                    crate::next_gen_codec::anchor_and_pack::encode_bf16_tensor(
                                        weights, 1, om.shape[0], om.shape[1], &[], dense_opts,
                                    )
                                    .map(|encoded| {
                                        align_up_256(encoded.buf1_u32.len() * 4)
                                            + encoded
                                                .buf2_u32
                                                .as_ref()
                                                .map_or(0, |buf2| align_up_256(buf2.len() * 4))
                                    })
                                    .unwrap_or(usize::MAX)
                                };
                                let (cand_bytes, orig_bytes) = rayon::join(
                                    || encoded_bytes(&o_cand),
                                    || encoded_bytes(&o_w),
                                );
                                cand_bytes < orig_bytes
                            } else {
                                true
                            };
                        if accept_head_perm {
                            v_w = v_cand;
                            o_w = o_cand;
                            v_perm_opt = Some((invert_permutation_u16(&vp), invert_permutation_u16(&op)));
                            v_fwd_perm = Some(vp);
                        }
                    }
                }
            }
        }

        // Data-driven 3-way sibling shift for {Q, K, V}.
        let qkv_sel = if cfg.enable_column_shift {
            select_qkv_three_way_shift_bf16(
                (&q_w, qm.shape[0]),
                (&k_w, km.shape[0]),
                (&v_w, vm.shape[0]),
                hidden,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            QkvShiftSelection::ZeroShift
        };

        let (q_sh, k_sh, v_sh, k_ref, v_ref): (
            Option<&[i8]>,
            Option<&[i8]>,
            Option<&[i8]>,
            Option<&str>,
            Option<&str>,
        ) = match &qkv_sel {
            QkvShiftSelection::ZeroShift => (None, None, None, None, None),
            QkvShiftSelection::JointQkv(sh) => (
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                Some(q_k.as_str()),
                Some(q_k.as_str()),
            ),
            QkvShiftSelection::SplitQkOnly(sh) => (
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                None,
                Some(q_k.as_str()),
                None,
            ),
        };
        let o_sh = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&o_w, om.shape[0])],
                om.shape[1],
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };

        let (qk_overhead, v_overhead) = match &qkv_sel {
            QkvShiftSelection::SplitQkOnly(_) => (
                cfg.roofline.stage_a_launch_10fs / 2,
                cfg.roofline.stage_a_launch_10fs,
            ),
            _ => (
                cfg.roofline.stage_a_launch_10fs / 3,
                cfg.roofline.stage_a_launch_10fs / 3,
            ),
        };
        let q_ok = try_emit_encoded_bf16(
            &q_k,
            &q_w,
            1,
            qm.shape[0],
            hidden,
            q_sh,
            None,
            None,
            None,
            SourceLayout::Dense2d,
            None,
            qm.shape.clone(),
            dense_opts,
            &cfg.roofline,
            qk_overhead,
            output_tensors,
            descriptors,
        )?;
        let k_ok = try_emit_encoded_bf16(
            &k_k,
            &k_w,
            1,
            km.shape[0],
            hidden,
            k_sh,
            if q_ok { k_ref } else { None },
            None,
            None,
            SourceLayout::Dense2d,
            None,
            km.shape.clone(),
            dense_opts,
            &cfg.roofline,
            qk_overhead,
            output_tensors,
            descriptors,
        )?;
        let v_inv = v_perm_opt.as_ref().map(|(vi, _)| vi.as_slice());
        let o_inv = v_perm_opt.as_ref().map(|(_, oi)| oi.as_slice());
        // Atomic co-permutation staging for paired (v_proj, o_proj) (`D-05`).
        let mut staged_vo_tensors = Vec::new();
        let mut staged_vo_descs = BTreeMap::new();
        let v_ok = try_emit_encoded_bf16(
            &v_k,
            &v_w,
            1,
            vm.shape[0],
            hidden,
            v_sh,
            if q_ok { v_ref } else { None },
            v_inv,
            v_inv.map(|_| format!("row:{prefix}.gqa_v_o")),
            SourceLayout::Dense2d,
            None,
            vm.shape.clone(),
            dense_opts,
            &cfg.roofline,
            v_overhead,
            &mut staged_vo_tensors,
            &mut staged_vo_descs,
        )?;
        let o_ok = try_emit_encoded_bf16(
            &o_k,
            &o_w,
            1,
            om.shape[0],
            om.shape[1],
            o_sh.as_deref(),
            None,
            o_inv,
            o_inv.map(|_| format!("col:{prefix}.gqa_v_o")),
            SourceLayout::Dense2d,
            None,
            om.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs,
            &mut staged_vo_tensors,
            &mut staged_vo_descs,
        )?;

        if q_ok {
            consumed.insert(q_k);
            *encoded_count += 1;
        }
        if k_ok {
            consumed.insert(k_k);
            *encoded_count += 1;
        }
        if v_ok && o_ok {
            output_tensors.extend(staged_vo_tensors);
            descriptors.extend(staged_vo_descs);
            consumed.insert(v_k);
            consumed.insert(o_k);
            *encoded_count += 2;
            if let (Some(ref vp), Some((ref vi, _))) = (&v_fwd_perm, &v_perm_opt) {
                if let Some(bm) = loaded.tensors.get(&v_bias_k) {
                    if bm.dtype == "BF16" && bm.shape == vec![vm.shape[0]] {
                        let b_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(&v_bias_k)?)?;
                        let pb = permute_vec_bf16(&b_u16, vp);
                        output_tensors.push(OutputTensor {
                            name: v_bias_k.clone(),
                            dtype: "BF16".to_string(),
                            shape: bm.shape.clone(),
                            data: u16_slice_to_le_bytes(&pb),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{v_bias_k}.verify_inv_perm_u16"),
                            dtype: "U16".to_string(),
                            shape: vec![vi.len()],
                            data: u16_slice_to_le_bytes(vi),
                        });
                        consumed.insert(v_bias_k);
                        *passthrough_count += 1;
                    }
                }
            }
        }
    }


    Ok(())
}
