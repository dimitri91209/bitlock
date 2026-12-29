// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pass 2 of checkpoint quantization: offline 3D `[E, M, K]` MoE slab fusion.
//!
//! Fuses split-2D BF16/FP16 experts and split-2D `I8` (`W8A8`) experts into contiguous
//! 3D slabs with per-expert paired channel sorting (`gate_proj`/`up_proj` -> `down_proj`)
//! and sibling column shifts, and co-permutes native 3D MoE slabs.
//!
//! Used by: `crate::next_gen_codec::quantize_model::quantize_loaded_safetensors_to_parts`.
//! Calls: `crate::next_gen_codec::{anchor_and_pack, binary_format, channel_copermute, column_shift, int8_split_draft}`,
//!        `super::tensor_groups`.

use super::tensor_groups::{
    detect_split_2d_moe_groups, is_native_3d_moe_tensor, try_emit_encoded_bf16,
};
use super::QuantizeConfig;
use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
use crate::next_gen_codec::binary_format::{
    le_bytes_to_u16_vec, u16_slice_to_le_bytes, u32_slice_to_le_bytes, FormatId, SourceLayout,
    TensorDescriptor, TensorDescriptorMap,
};
use crate::next_gen_codec::channel_copermute::{
    compute_column_exponent_permutation_bf16_with_mode, invert_permutation_u16, permute_cols_bf16,
    permute_rows_bf16, permute_vec_bf16,
};
use crate::next_gen_codec::column_shift::select_two_way_shared_shift_bf16_3d;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, OutputTensor};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn fuse_moe_tensors(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
    use_subtractive_seven_octave: bool,
    use_p50_p92_copermute: bool,
    consumed: &mut BTreeSet<String>,
    output_tensors: &mut Vec<OutputTensor>,
    descriptors: &mut TensorDescriptorMap,
    encoded_count: &mut usize,
    passthrough_count: &mut usize,
    fused_moe_slabs: &mut usize,
) -> Result<(), String> {
    // -----------------------------------------------------------------------
    // 2. Offline 3D [E, M, K] MoE slab fusion (split-2D experts + per-expert co-perm).
    // -----------------------------------------------------------------------
    if cfg.enable_moe_3d_fusion {
        let moe_groups = detect_split_2d_moe_groups(loaded, consumed);
        // Group by layer prefix so we can apply per-expert paired channel sorting across
        // (gate_proj/w1, up_proj/w3) -> down_proj/w2!
        let mut by_prefix: BTreeMap<String, BTreeMap<String, (String, Vec<String>)>> =
            BTreeMap::new();
        for (prefix, role, template, keys) in moe_groups {
            by_prefix
                .entry(prefix)
                .or_default()
                .insert(role, (template, keys));
        }

        for (prefix, roles) in by_prefix {
            // Check if we have paired (gate/w1, up/w3, down/w2) for per-expert sorting.
            let down_role = if roles.contains_key("down_proj") {
                Some("down_proj")
            } else if roles.contains_key("w2") {
                Some("w2")
            } else {
                None
            };
            let gate_role = if roles.contains_key("gate_proj") {
                Some("gate_proj")
            } else if roles.contains_key("w1") {
                Some("w1")
            } else {
                None
            };
            let up_role = if roles.contains_key("up_proj") {
                Some("up_proj")
            } else if roles.contains_key("w3") {
                Some("w3")
            } else {
                None
            };

            let is_f16_group = roles
                .values()
                .next()
                .and_then(|(_, keys)| keys.first())
                .and_then(|k| loaded.tensors.get(k))
                .is_some_and(|m| m.dtype == "F16");
            let mut per_expert_perms: Option<Vec<Vec<u16>>> = None;
            if cfg.enable_paired_copermute && !is_f16_group {
                if let (Some(down_role_idx), Some(gate_role_idx), Some(up_role_idx)) = (down_role, gate_role, up_role) {
                    let down_keys = &roles[down_role_idx].1;
                    let gate_keys = &roles[gate_role_idx].1;
                    let up_keys = &roles[up_role_idx].1;
                    if down_keys.len() == gate_keys.len() && down_keys.len() == up_keys.len() {
                        let d_shape = &loaded.tensors[&down_keys[0]].shape;
                        let g_shape = &loaded.tensors[&gate_keys[0]].shape;
                        let u_shape = &loaded.tensors[&up_keys[0]].shape;
                        if d_shape.len() == 2
                            && g_shape.len() == 2
                            && u_shape.len() == 2
                            && g_shape[0] == d_shape[1]
                            && u_shape[0] == d_shape[1]
                        {
                            let mut perms = Vec::with_capacity(down_keys.len());
                            for dk in down_keys {
                                let w = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                                perms.push(compute_column_exponent_permutation_bf16_with_mode(
                                    &w,
                                    d_shape[0],
                                    d_shape[1],
                                    use_p50_p92_copermute,
                                ));
                            }
                            per_expert_perms = Some(perms);
                        }
                    }
                }
            }

            let try_emit_moe_roles = |perms_opt: Option<&[Vec<u16>]>,
                                      out_t: &mut Vec<OutputTensor>,
                                      out_d: &mut TensorDescriptorMap|
             -> Result<(BTreeSet<String>, Vec<String>, usize), String> {
                let mut emitted_roles: BTreeSet<String> = BTreeSet::new();
                let mut emitted_keys: Vec<String> = Vec::new();
                let mut slabs = 0usize;

                // Build per-role slabs first so MoE `{gate, up}` can run the strict 2-candidate
                // shared column shift selector (`D-12`, `§1.2`: 1 Stage-A launch per MoE layer).
                let mut role_slabs: BTreeMap<
                    String,
                    (String, Vec<String>, usize, usize, usize, Vec<u16>, Vec<u16>, Option<String>),
                > = BTreeMap::new();
                for (role, (template, keys)) in &roles {
                    let e_cnt = keys.len();
                    let first_meta = &loaded.tensors[&keys[0]];
                    let (m, k) = (first_meta.shape[0], first_meta.shape[1]);
                    let mut slab_w = Vec::with_capacity(e_cnt * m * k);
                    let mut inv_perms_flat: Vec<u16> = Vec::new();
                    let mut perm_group: Option<String> = None;

                    let is_down = Some(role.as_str()) == down_role;
                    let is_gate_or_up =
                        Some(role.as_str()) == gate_role || Some(role.as_str()) == up_role;

                    let expert_parts: Vec<Result<(Vec<u16>, Option<Vec<u16>>), String>> = keys
                        .par_iter()
                        .enumerate()
                        .map(|(e, key)| {
                            let w = le_bytes_to_u16_vec(loaded.tensor_bytes(key)?)?;
                            if let Some(perms) = perms_opt {
                                if is_down {
                                    Ok((
                                        permute_cols_bf16(&w, m, k, &perms[e]),
                                        Some(invert_permutation_u16(&perms[e])),
                                    ))
                                } else if is_gate_or_up {
                                    Ok((
                                        permute_rows_bf16(&w, m, k, &perms[e]),
                                        Some(invert_permutation_u16(&perms[e])),
                                    ))
                                } else {
                                    Ok((w, None))
                                }
                            } else {
                                Ok((w, None))
                            }
                        })
                        .collect();
                    for part in expert_parts {
                        let (w_part, inv_opt) = part?;
                        slab_w.extend_from_slice(&w_part);
                        if let Some(inv_p) = inv_opt {
                            inv_perms_flat.extend_from_slice(&inv_p);
                            perm_group = Some(if is_down {
                                format!("col:{prefix}.moe_intermediate")
                            } else {
                                format!("row:{prefix}.moe_intermediate")
                            });
                        }
                    }
                    role_slabs.insert(
                        role.clone(),
                        (
                            template.clone(),
                            keys.clone(),
                            e_cnt,
                            m,
                            k,
                            slab_w,
                            inv_perms_flat,
                            perm_group,
                        ),
                    );
                }

                let moe_opts = if is_f16_group {
                    Bf16EncodeOptions {
                        format_id: FormatId::Fp16SubtractiveFourOctave,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else {
                    let _ = use_subtractive_seven_octave;
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16SubtractiveSevenOctave,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                };
                let gate_up_shared_shift: Option<Vec<i8>> = if cfg.enable_column_shift && !is_f16_group {
                    if let (Some(gate_role_name), Some(up_role_name)) = (gate_role, up_role) {
                        if let (Some(gs), Some(us)) = (role_slabs.get(gate_role_name), role_slabs.get(up_role_name)) {
                            if gs.2 == us.2 && gs.4 == us.4 {
                                select_two_way_shared_shift_bf16_3d(
                                    &[(&gs.5, gs.2, gs.3), (&us.5, us.2, us.3)],
                                    gs.4,
                                    moe_opts,
                                    &cfg.roofline,
                                )?
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let gate_slab_base = gate_role.map(|gate_role_name| format!("{prefix}.{gate_role_name}.moe_3d_slab"));
                let mut gate_emitted_ok = false;

                // Emit gate_role first if present so up_role can safely reference `shared_column_shift_ref`.
                let mut ordered_roles: Vec<String> = Vec::with_capacity(role_slabs.len());
                if let Some(gate_role_name) = gate_role {
                    if role_slabs.contains_key(gate_role_name) {
                        ordered_roles.push(gate_role_name.to_string());
                    }
                }
                for r in role_slabs.keys() {
                    if Some(r.as_str()) != gate_role {
                        ordered_roles.push(r.clone());
                    }
                }

                for role in ordered_roles {
                    let (template, keys, e_cnt, m, k, slab_w, inv_perms_flat, perm_group) =
                        &role_slabs[&role];
                    let is_gate = Some(role.as_str()) == gate_role;
                    let is_up = Some(role.as_str()) == up_role;
                    let is_gate_or_up = is_gate || is_up;

                    let slab_base = format!("{prefix}.{role}.moe_3d_slab");
                    let inv_opt = if inv_perms_flat.is_empty() {
                        None
                    } else {
                        Some(inv_perms_flat.as_slice())
                    };
                    let (column_shift_slice, shared_column_shift_ref): (Option<&[i8]>, Option<&str>) = if is_gate {
                        (gate_up_shared_shift.as_deref(), None)
                    } else if is_up {
                        (
                            gate_up_shared_shift.as_deref(),
                            if gate_emitted_ok && gate_up_shared_shift.is_some() {
                                gate_slab_base.as_deref()
                            } else {
                                None
                            },
                        )
                    } else {
                        (None, None)
                    };
                    let overhead = if is_gate_or_up {
                        cfg.roofline.stage_a_launch_10fs / 2
                    } else {
                        cfg.roofline.stage_a_launch_10fs
                    };
                    let emitted = try_emit_encoded_bf16(
                        &slab_base,
                        slab_w,
                        *e_cnt,
                        *m,
                        *k,
                        column_shift_slice,
                        shared_column_shift_ref,
                        inv_opt,
                        perm_group.clone(),
                        SourceLayout::Split2dExperts,
                        Some(template.clone()),
                        vec![*e_cnt, *m, *k],
                        moe_opts,
                        &cfg.roofline,
                        overhead,
                        out_t,
                        out_d,
                    )?;
                    if emitted {
                        if is_gate {
                            gate_emitted_ok = true;
                        }
                        emitted_roles.insert(role.clone());
                        emitted_keys.extend(keys.iter().cloned());
                        slabs += 1;
                    }
                }
                Ok((emitted_roles, emitted_keys, slabs))
            };

            // Atomic co-permutation staging (`D-05`): commit permuted MoE slabs iff ALL
            // paired roles (gate/up/down) pass roofline; otherwise discard & retry unpermuted.
            let mut committed = false;
            if let Some(ref perms) = per_expert_perms {
                let mut staged_t = Vec::new();
                let mut staged_d = BTreeMap::new();
                let (emitted_roles, emitted_keys, slabs) =
                    try_emit_moe_roles(Some(perms.as_slice()), &mut staged_t, &mut staged_d)?;
                let all_paired_ok = down_role.map_or(true, |r| emitted_roles.contains(r))
                    && gate_role.map_or(true, |r| emitted_roles.contains(r))
                    && up_role.map_or(true, |r| emitted_roles.contains(r));
                if all_paired_ok {
                    output_tensors.extend(staged_t);
                    descriptors.extend(staged_d);
                    for key in emitted_keys {
                        consumed.insert(key);
                        *encoded_count += 1;
                    }
                    // Also permute matching Split-2D MoE expert biases (`D-13`).
                    for role_opt in [gate_role, up_role] {
                        if let Some(r_name) = role_opt {
                            if let Some((_, keys)) = roles.get(r_name) {
                                for (e, w_key) in keys.iter().enumerate() {
                                    if let Some(stem) = w_key.strip_suffix(".weight") {
                                        let b_key = format!("{stem}.bias");
                                        if let Some(bm) = loaded.tensors.get(&b_key) {
                                            if bm.dtype == "BF16" && bm.shape == vec![perms[e].len()]
                                            {
                                                let b_u16 = le_bytes_to_u16_vec(
                                                    loaded.tensor_bytes(&b_key)?,
                                                )?;
                                                let pb = permute_vec_bf16(&b_u16, &perms[e]);
                                                let inv = invert_permutation_u16(&perms[e]);
                                                output_tensors.push(OutputTensor {
                                                    name: b_key.clone(),
                                                    dtype: "BF16".to_string(),
                                                    shape: bm.shape.clone(),
                                                    data: u16_slice_to_le_bytes(&pb),
                                                });
                                                output_tensors.push(OutputTensor {
                                                    name: format!("{b_key}.verify_inv_perm_u16"),
                                                    dtype: "U16".to_string(),
                                                    shape: vec![inv.len()],
                                                    data: u16_slice_to_le_bytes(&inv),
                                                });
                                                consumed.insert(b_key);
                                                *passthrough_count += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    *fused_moe_slabs += slabs;
                    committed = true;
                }
            }
            if !committed {
                let (_emitted_roles, emitted_keys, slabs) =
                    try_emit_moe_roles(None, output_tensors, descriptors)?;
                for key in emitted_keys {
                    consumed.insert(key);
                    *encoded_count += 1;
                }
                *fused_moe_slabs += slabs;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2a. Split-2D `I8` MoE slab fusion (W8A8 INT8 -> FormatId::Int8Centered7BitSwarTile).
    // -----------------------------------------------------------------------
    {
        let mut int8_grouped: BTreeMap<(String, String), BTreeMap<usize, String>> =
            BTreeMap::new();
        for (name, meta) in &loaded.tensors {
            if consumed.contains(name) || meta.dtype != "I8" || meta.shape.len() != 2 {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3 && parts[2] == "weight" {
                    if let Ok(e_idx) = parts[0].parse::<usize>() {
                        int8_grouped
                            .entry((prefix.to_string(), parts[1].to_string()))
                            .or_default()
                            .insert(e_idx, name.clone());
                    }
                }
            }
        }
        for ((prefix, role), exp_map) in int8_grouped {
            let e_cnt = exp_map.len();
            if e_cnt < 2 {
                continue;
            }
            let mut expert_keys = Vec::with_capacity(e_cnt);
            let mut expected_shape: Option<[usize; 2]> = None;
            let mut valid = true;
            for e in 0..e_cnt {
                let Some(k) = exp_map.get(&e) else {
                    valid = false;
                    break;
                };
                let sh = &loaded.tensors[k].shape;
                match expected_shape {
                    None => expected_shape = Some([sh[0], sh[1]]),
                    Some(exp) if exp != [sh[0], sh[1]] => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
                expert_keys.push(k.clone());
            }
            let Some([m_rows, k_cols]) = expected_shape.filter(|_| valid) else {
                continue;
            };
            let mut raw_i8: Vec<i8> = Vec::with_capacity(e_cnt * m_rows * k_cols);
            let mut fused_scales: Vec<u8> = Vec::with_capacity(e_cnt * m_rows * 2);
            let mut scale_keys: Vec<String> = Vec::with_capacity(e_cnt);
            let mut all_scales_bf16_row = true;
            for ek in &expert_keys {
                let bytes = loaded.tensor_bytes(ek)?;
                raw_i8.extend(bytes.iter().map(|&b| b as i8));
                if let Some(epfx) = ek.strip_suffix(".weight") {
                    let sk = format!("{epfx}.weight_scale");
                    if let Some(smeta) = loaded.tensors.get(&sk) {
                        if smeta.dtype == "BF16" && smeta.shape.iter().product::<usize>() == m_rows {
                            fused_scales.extend_from_slice(loaded.tensor_bytes(&sk)?);
                            scale_keys.push(sk);
                        } else {
                            all_scales_bf16_row = false;
                        }
                    } else {
                        all_scales_bf16_row = false;
                    }
                } else {
                    all_scales_bf16_row = false;
                }
            }
            let group_k_blocks = crate::next_gen_codec::binary_format::resolve_codec_group_k_blocks(
                ((k_cols + 63) / 64) as u32,
            );
            let enc = crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_3d_tensor(
                &raw_i8,
                e_cnt,
                m_rows,
                k_cols,
                group_k_blocks,
            )?;
            let raw_slab_bytes = e_cnt * m_rows * k_cols;
            if enc.total_bytes < raw_slab_bytes {
                let slab_name = format!("{prefix}.{role}.moe_3d_slab");
                output_tensors.push(OutputTensor {
                    name: format!("{slab_name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_words.len()],
                    data: u32_slice_to_le_bytes(&enc.buf1_words),
                });
                output_tensors.push(OutputTensor {
                    name: format!("{slab_name}.weight_buf2_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf2_words.len()],
                    data: u32_slice_to_le_bytes(&enc.buf2_words),
                });
                descriptors.insert(
                    slab_name.clone(),
                    TensorDescriptor {
                        format_id: FormatId::Int8Centered7BitSwarTile.as_u32(),
                        orig_dtype: "I8".to_string(),
                        orig_shape: vec![e_cnt, m_rows, k_cols],
                        flags: enc.buf1_words[2],
                        source_layout: SourceLayout::Split2dExperts,
                        source_name_template: Some(format!("{prefix}.experts.{{e}}.{role}.weight")),
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                if all_scales_bf16_row && scale_keys.len() == e_cnt {
                    let scale_slab_name = format!("{slab_name}.weight_scale");
                    output_tensors.push(OutputTensor {
                        name: scale_slab_name.clone(),
                        dtype: "BF16".to_string(),
                        shape: vec![e_cnt, m_rows, 1],
                        data: fused_scales,
                    });
                    descriptors.insert(
                        scale_slab_name,
                        TensorDescriptor {
                            format_id: FormatId::Passthrough.as_u32(),
                            orig_dtype: "BF16".to_string(),
                            orig_shape: vec![e_cnt, m_rows, 1],
                            flags: 0,
                            source_layout: SourceLayout::Split2dExperts,
                            source_name_template: Some(format!(
                                "{prefix}.experts.{{e}}.{role}.weight_scale"
                            )),
                            shared_column_shift_ref: None,
                            paired_perm_group: None,
                            tied_target_ref: None,
                        },
                    );
                    for sk in scale_keys {
                        consumed.insert(sk);
                    }
                }
                for ek in expert_keys {
                    consumed.insert(ek);
                }
                *encoded_count += 1;
                *fused_moe_slabs += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2b. Native 3D [E, M, K] MoE slab co-permutation + sibling column shift (`D-13`, `D-12`).
    // -----------------------------------------------------------------------
    {
        let mut native_3d_by_prefix: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        for (name, meta) in &loaded.tensors {
            if consumed.contains(name) || meta.dtype != "BF16" || meta.shape.len() != 3 {
                continue;
            }
            if !is_native_3d_moe_tensor(name) {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let role = rest.strip_suffix(".weight").unwrap_or(rest);
                native_3d_by_prefix
                    .entry(prefix.to_string())
                    .or_default()
                    .insert(role.to_string(), name.clone());
            }
        }
        let _ = use_subtractive_seven_octave;
        let moe3d_opts = Bf16EncodeOptions {
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        for (prefix, roles) in native_3d_by_prefix {
            let down_k = roles.get("down_proj").or_else(|| roles.get("w2")).cloned();
            let gate_up_k = roles.get("gate_up_proj").cloned();
            let gate_k = roles.get("gate_proj").or_else(|| roles.get("w1")).cloned();
            let up_k = roles.get("up_proj").or_else(|| roles.get("w3")).cloned();

            if let (Some(dk), Some(guk)) = (down_k.as_ref(), gate_up_k.as_ref()) {
                let dm = &loaded.tensors[dk];
                let gum = &loaded.tensors[guk];
                let (e_cnt, h, inter) = (dm.shape[0], dm.shape[1], dm.shape[2]);
                if gum.shape[0] == e_cnt && gum.shape[1] == 2 * inter && gum.shape[2] == h {
                    let d_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                    let gu_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(guk)?)?;
                    let (d_w, gu_w, d_inv, gu_inv) = if cfg.enable_paired_copermute
                        && 2 * inter <= u16::MAX as usize
                    {
                        let mut d_perm = Vec::with_capacity(d_raw.len());
                        let mut gu_perm = Vec::with_capacity(gu_raw.len());
                        let mut d_inv_flat = Vec::with_capacity(e_cnt * inter);
                        let mut gu_inv_flat = Vec::with_capacity(e_cnt * 2 * inter);
                        let per_expert: Vec<(Vec<u16>, Vec<u16>, Vec<u16>, Vec<u16>)> = (0..e_cnt)
                            .into_par_iter()
                            .map(|e| {
                                let d_e = &d_raw[e * h * inter..(e + 1) * h * inter];
                                let p = compute_column_exponent_permutation_bf16_with_mode(
                                    d_e,
                                    h,
                                    inter,
                                    use_p50_p92_copermute,
                                );
                                let inv_p = invert_permutation_u16(&p);
                                let d_perm_e = permute_cols_bf16(d_e, h, inter, &p);

                                let mut p2 = Vec::with_capacity(2 * inter);
                                p2.extend_from_slice(&p);
                                for &idx in &p {
                                    p2.push(idx + inter as u16);
                                }
                                let gu_e = &gu_raw[e * (2 * inter) * h..(e + 1) * (2 * inter) * h];
                                let gu_perm_e = permute_rows_bf16(gu_e, 2 * inter, h, &p2);
                                let gu_inv_e = invert_permutation_u16(&p2);
                                (d_perm_e, inv_p, gu_perm_e, gu_inv_e)
                            })
                            .collect();
                        for (d_perm_e, inv_p, gu_perm_e, gu_inv_e) in per_expert {
                            d_perm.extend_from_slice(&d_perm_e);
                            d_inv_flat.extend_from_slice(&inv_p);
                            gu_perm.extend_from_slice(&gu_perm_e);
                            gu_inv_flat.extend_from_slice(&gu_inv_e);
                        }
                        (d_perm, gu_perm, Some(d_inv_flat), Some(gu_inv_flat))
                    } else {
                        (d_raw, gu_raw, None, None)
                    };
                    let gu_sh = if cfg.enable_column_shift {
                        select_two_way_shared_shift_bf16_3d(
                            &[(&gu_w, e_cnt, 2 * inter)],
                            h,
                            moe3d_opts,
                            &cfg.roofline,
                        )?
                    } else {
                        None
                    };
                    let mut staged_t = Vec::new();
                    let mut staged_d = BTreeMap::new();
                    let gu_ok = try_emit_encoded_bf16(
                        guk,
                        &gu_w,
                        e_cnt,
                        2 * inter,
                        h,
                        gu_sh.as_deref(),
                        None,
                        gu_inv.as_deref(),
                        gu_inv.as_ref().map(|_| format!("row:{prefix}.moe3d_fused")),
                        SourceLayout::Native3dExperts,
                        None,
                        gum.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let d_ok = try_emit_encoded_bf16(
                        dk,
                        &d_w,
                        e_cnt,
                        h,
                        inter,
                        None,
                        None,
                        d_inv.as_deref(),
                        d_inv.as_ref().map(|_| format!("col:{prefix}.moe3d_fused")),
                        SourceLayout::Native3dExperts,
                        None,
                        dm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    if gu_ok && d_ok {
                        output_tensors.extend(staged_t);
                        descriptors.extend(staged_d);
                        consumed.insert(guk.clone());
                        consumed.insert(dk.clone());
                        *encoded_count += 2;
                        *fused_moe_slabs += 2;
                    }
                }
            } else if let (Some(dk), Some(gk), Some(uk)) =
                (down_k.as_ref(), gate_k.as_ref(), up_k.as_ref())
            {
                let dm = &loaded.tensors[dk];
                let gm = &loaded.tensors[gk];
                let um = &loaded.tensors[uk];
                let (e_cnt, h, inter) = (dm.shape[0], dm.shape[1], dm.shape[2]);
                if gm.shape == vec![e_cnt, inter, h] && um.shape == vec![e_cnt, inter, h] {
                    let d_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                    let g_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(gk)?)?;
                    let u_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(uk)?)?;
                    let (d_w, g_w, u_w, inv_opt) = if cfg.enable_paired_copermute
                        && inter <= u16::MAX as usize
                    {
                        let mut d_perm = Vec::with_capacity(d_raw.len());
                        let mut g_perm = Vec::with_capacity(g_raw.len());
                        let mut u_perm = Vec::with_capacity(u_raw.len());
                        let mut inv_flat = Vec::with_capacity(e_cnt * inter);
                        for e in 0..e_cnt {
                            let d_e = &d_raw[e * h * inter..(e + 1) * h * inter];
                            let p = compute_column_exponent_permutation_bf16_with_mode(
                                d_e,
                                h,
                                inter,
                                use_p50_p92_copermute,
                            );
                            let inv_p = invert_permutation_u16(&p);
                            d_perm.extend_from_slice(&permute_cols_bf16(d_e, h, inter, &p));
                            g_perm.extend_from_slice(&permute_rows_bf16(
                                &g_raw[e * inter * h..(e + 1) * inter * h],
                                inter,
                                h,
                                &p,
                            ));
                            u_perm.extend_from_slice(&permute_rows_bf16(
                                &u_raw[e * inter * h..(e + 1) * inter * h],
                                inter,
                                h,
                                &p,
                            ));
                            inv_flat.extend_from_slice(&inv_p);
                        }
                        (d_perm, g_perm, u_perm, Some(inv_flat))
                    } else {
                        (d_raw, g_raw, u_raw, None)
                    };
                    let gu_sh = if cfg.enable_column_shift {
                        select_two_way_shared_shift_bf16_3d(
                            &[(&g_w, e_cnt, inter), (&u_w, e_cnt, inter)],
                            h,
                            moe3d_opts,
                            &cfg.roofline,
                        )?
                    } else {
                        None
                    };
                    let mut staged_t = Vec::new();
                    let mut staged_d = BTreeMap::new();
                    let g_ok = try_emit_encoded_bf16(
                        gk,
                        &g_w,
                        e_cnt,
                        inter,
                        h,
                        gu_sh.as_deref(),
                        None,
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("row:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        gm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs / 2,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let u_ok = try_emit_encoded_bf16(
                        uk,
                        &u_w,
                        e_cnt,
                        inter,
                        h,
                        gu_sh.as_deref(),
                        if g_ok && gu_sh.is_some() {
                            Some(gk.as_str())
                        } else {
                            None
                        },
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("row:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        um.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs / 2,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let d_ok = try_emit_encoded_bf16(
                        dk,
                        &d_w,
                        e_cnt,
                        h,
                        inter,
                        None,
                        None,
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("col:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        dm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    if g_ok && u_ok && d_ok {
                        output_tensors.extend(staged_t);
                        descriptors.extend(staged_d);
                        consumed.insert(gk.clone());
                        consumed.insert(uk.clone());
                        consumed.insert(dk.clone());
                        *encoded_count += 3;
                        *fused_moe_slabs += 3;
                    }
                }
            }
        }
    }

    Ok(())
}
