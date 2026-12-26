// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Tensor-role detection, sibling group discovery, and roofline-gated BF16 emission.
//!
//! Identifies tied embedding pairs, split-2D MoE expert groups, dense MLP prefixes, and
//! attention projection prefixes, and encodes candidate BF16/FP16 matrices with 20-octave
//! A/B selection and mandatory Rule #1 byte-shrink / roofline acceptance checks.
//!
//! Used by: `crate::next_gen_codec::quantize_model::{self, moe_fusion, dense_groups}`.
//! Calls: `crate::next_gen_codec::{anchor_and_pack, binary_format, roofline_gate, safetensors_io}`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    align_up_256, ceil_div, pack_column_shifts_i8, u16_slice_to_le_bytes, u32_slice_to_le_bytes,
    FormatId, SourceLayout, TensorDescriptor, TensorDescriptorMap, TILE_COLS,
};
use crate::next_gen_codec::roofline_gate::RooflineProfile;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, OutputTensor};
use std::collections::{BTreeMap, BTreeSet};

#[allow(clippy::too_many_arguments)]
pub(super) fn try_emit_encoded_bf16(
    base_name: &str,
    weights_u16: &[u16],
    num_experts: usize,
    m: usize,
    k: usize,
    col_shift: Option<&[i8]>,
    shared_shift_ref: Option<&str>,
    verify_inv_perm: Option<&[u16]>,
    paired_perm_group: Option<String>,
    source_layout: SourceLayout,
    source_name_template: Option<String>,
    orig_shape: Vec<usize>,
    mut opts: Bf16EncodeOptions,
    roofline: &RooflineProfile,
    extra_overhead_10fs: u128,
    output_tensors: &mut Vec<OutputTensor>,
    descriptors: &mut TensorDescriptorMap,
) -> Result<bool, String> {
    let shift_slice = col_shift.unwrap_or(&[]);
    opts.has_column_shift = !shift_slice.is_empty();

    let mut encoded = encode_bf16_tensor(weights_u16, num_experts, m, k, shift_slice, opts)?;
    // `D-17`: On wide-exponent-span Mode-B tensors (> 1% CSR escapes under 12-oct Format 2/4),
    // automatically A/B-test 20-octave Format 3 (`Bf16ChainedPopcount20OctDirect`) and select
    // Format 3 iff it strictly shrinks aligned payload bytes.
    if !opts.emit_funnel_norms
        && (opts.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            || opts.format_id == FormatId::Bf16Swar4Lane12OctDirect)
        && encoded.n_csr_entries.saturating_mul(100) > num_experts * m * k
    {
        let mut opts_20 = opts;
        opts_20.format_id = FormatId::Bf16ChainedPopcount20OctDirect;
        if let Ok(enc_20) = encode_bf16_tensor(weights_u16, num_experts, m, k, shift_slice, opts_20)
        {
            if align_up_256(enc_20.buf1_u32.len() * 4) < align_up_256(encoded.buf1_u32.len() * 4) {
                encoded = enc_20;
                opts.format_id = FormatId::Bf16ChainedPopcount20OctDirect;
            }
        }
    }
    let native_bytes = num_experts * m * k * 2;
    let mut cand_bytes = align_up_256(encoded.buf1_u32.len() * 4);
    if let Some(ref b2) = encoded.buf2_u32 {
        cand_bytes += align_up_256(b2.len() * 4);
    }
    let emit_own_shift = opts.has_column_shift && shared_shift_ref.is_none();
    let k_pad = ceil_div(k, TILE_COLS) * TILE_COLS;
    let shared_1d_shift = num_experts > 1 && shift_slice.len() == k;
    if emit_own_shift {
        let shift_experts = if shared_1d_shift { 1 } else { num_experts };
        cand_bytes += align_up_256(shift_experts * ceil_div(k_pad, 4) * 4);
    }
    if let Some(inv) = verify_inv_perm {
        cand_bytes += align_up_256(inv.len() * 2);
    }

    if opts.format_id == FormatId::Fp16SubtractiveFourOctave {
        if cand_bytes >= native_bytes {
            return Ok(false);
        }
    } else if opts.format_id != FormatId::Bf16SubtractiveSevenOctave
        && !roofline.accept_compressed(native_bytes, cand_bytes, extra_overhead_10fs)
    {
        return Ok(false);
    }

    output_tensors.push(OutputTensor {
        name: format!("{base_name}.weight_buf1_u32"),
        dtype: "U32".to_string(),
        shape: vec![encoded.buf1_u32.len()],
        data: u32_slice_to_le_bytes(&encoded.buf1_u32),
    });

    if let Some(ref b2) = encoded.buf2_u32 {
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.weight_buf2_u32"),
            dtype: "U32".to_string(),
            shape: vec![b2.len()],
            data: u32_slice_to_le_bytes(b2),
        });
    }

    if emit_own_shift {
        let mut packed_sh = Vec::new();
        if shared_1d_shift {
            packed_sh.extend_from_slice(&pack_column_shifts_i8(shift_slice, k_pad));
        } else {
            for e in 0..num_experts {
                packed_sh.extend_from_slice(&pack_column_shifts_i8(
                    &shift_slice[e * k..(e + 1) * k],
                    k_pad,
                ));
            }
        }
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.column_shift_u32"),
            dtype: "U32".to_string(),
            shape: vec![packed_sh.len()],
            data: u32_slice_to_le_bytes(&packed_sh),
        });
    }

    if let Some(inv) = verify_inv_perm {
        let inv_shape = if num_experts > 1 && inv.len() % num_experts == 0 {
            vec![num_experts, inv.len() / num_experts]
        } else {
            vec![inv.len()]
        };
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.verify_inv_perm_u16"),
            dtype: "U16".to_string(),
            shape: inv_shape,
            data: u16_slice_to_le_bytes(inv),
        });
    }

    let orig_dtype_str = if opts.format_id == FormatId::Fp16SubtractiveFourOctave {
        "F16"
    } else {
        "BF16"
    };
    descriptors.insert(
        base_name.to_string(),
        TensorDescriptor {
            format_id: opts.format_id.as_u32(),
            orig_dtype: orig_dtype_str.to_string(),
            orig_shape,
            flags: encoded.header1.flags,
            source_layout,
            source_name_template,
            shared_column_shift_ref: shared_shift_ref.map(str::to_string),
            paired_perm_group,
            tied_target_ref: None,
        },
    );
    Ok(true)
}

pub(super) fn is_embed_tokens_key(name: &str) -> bool {
    name.ends_with("embed_tokens.weight")
        || name.ends_with("embed_in.weight")
        || name.ends_with("wte.weight")
}

pub(super) fn is_lm_head_key(name: &str) -> bool {
    name == "lm_head.weight"
        || name.ends_with(".lm_head.weight")
        || name == "proj_out.weight"
        || name.ends_with(".proj_out.weight")
        || name.ends_with("embed_out.weight")
}

pub(crate) fn is_native_3d_moe_tensor(name: &str) -> bool {
    if !name.contains("experts.") {
        return false;
    }
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    stem.ends_with("_proj")
        || matches!(
            stem.rsplit('.').next(),
            Some("w1" | "w2" | "w3" | "w1_w3" | "gate_up" | "gate" | "up" | "down")
        )
}

pub(super) const CANONICAL_TIED_PAIRS: &[(&str, &str)] = &[
    ("model.embed_tokens.weight", "lm_head.weight"),
    (
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    ),
    ("model.decoder.embed_tokens.weight", "proj_out.weight"),
    ("gpt_neox.embed_in.weight", "embed_out.weight"),
    ("transformer.wte.weight", "lm_head.weight"),
];

/// Detect canonical tied `(embed_key, head_key, head_present_in_shard)` pairs.
pub(super) fn detect_tied_embed_pairs(
    loaded: &LoadedSafetensors,
    config_tied: bool,
) -> Vec<(String, String, bool)> {
    let mut pairs = Vec::new();
    for &(ek, hk) in CANONICAL_TIED_PAIRS {
        if !loaded.tensors.contains_key(ek) {
            continue;
        }
        let head_present = loaded.tensors.contains_key(hk);
        let identical = if head_present {
            loaded
                .tensor_bytes(ek)
                .ok()
                .zip(loaded.tensor_bytes(hk).ok())
                .map(|(a, b)| a == b)
                .unwrap_or(false)
        } else {
            config_tied
        };
        if identical {
            pairs.push((ek.to_string(), hk.to_string(), head_present));
        }
    }
    pairs
}

/// Detect split-2D MoE expert families (`<prefix>.experts.<e>.<role>.weight`) in BF16 or F16.
pub(super) fn detect_split_2d_moe_groups(
    loaded: &LoadedSafetensors,
    consumed: &BTreeSet<String>,
) -> Vec<(String, String, String, Vec<String>)> {
    let mut grouped: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name)
            || !matches!(meta.dtype.as_str(), "BF16" | "F16")
            || meta.shape.len() != 2
        {
            continue;
        }
        if let Some(pos) = name.find(".experts.") {
            let prefix = &name[..pos];
            let rest = &name[pos + ".experts.".len()..];
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() == 3 && parts[2] == "weight" {
                if let Ok(e_idx) = parts[0].parse::<usize>() {
                    let role = parts[1].to_string();
                    grouped
                        .entry((prefix.to_string(), role))
                        .or_default()
                        .insert(e_idx, name.clone());
                }
            }
        }
    }

    let mut out = Vec::new();
    for ((prefix, role), exp_map) in grouped {
        let e_cnt = exp_map.len();
        if e_cnt < 2 {
            continue;
        }
        // Require contiguous 0..e_cnt, identical shapes, and identical dtype.
        let mut keys = Vec::with_capacity(e_cnt);
        let mut expected_shape: Option<&[usize]> = None;
        let mut expected_dtype: Option<&str> = None;
        let mut valid = true;
        for e in 0..e_cnt {
            let Some(k) = exp_map.get(&e) else {
                valid = false;
                break;
            };
            let meta = &loaded.tensors[k];
            let sh = meta.shape.as_slice();
            let dt = meta.dtype.as_str();
            match (expected_shape, expected_dtype) {
                (None, None) => {
                    expected_shape = Some(sh);
                    expected_dtype = Some(dt);
                }
                (Some(exp_sh), Some(exp_dt)) if exp_sh != sh || exp_dt != dt => {
                    valid = false;
                    break;
                }
                _ => {}
            }
            keys.push(k.clone());
        }
        if valid {
            let template = format!("{prefix}.experts.{{e}}.{role}.weight");
            out.push((prefix, role, template, keys));
        }
    }
    out
}

pub(super) fn detect_dense_mlp_prefixes(
    loaded: &LoadedSafetensors,
    consumed: &BTreeSet<String>,
) -> Vec<String> {
    let mut prefixes = Vec::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name) || meta.dtype != "BF16" {
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".gate_proj.weight") {
            let up_k = format!("{prefix}.up_proj.weight");
            let down_k = format!("{prefix}.down_proj.weight");
            if !consumed.contains(&up_k)
                && !consumed.contains(&down_k)
                && loaded.tensors.get(&up_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&down_k).map(|m| m.dtype.as_str()) == Some("BF16")
            {
                prefixes.push(prefix.to_string());
            }
        }
    }
    prefixes
}

pub(super) fn detect_attn_prefixes(loaded: &LoadedSafetensors, consumed: &BTreeSet<String>) -> Vec<String> {
    let mut prefixes = Vec::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name) || meta.dtype != "BF16" {
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".q_proj.weight") {
            let k_k = format!("{prefix}.k_proj.weight");
            let v_k = format!("{prefix}.v_proj.weight");
            let o_k = format!("{prefix}.o_proj.weight");
            if !consumed.contains(&k_k)
                && !consumed.contains(&v_k)
                && !consumed.contains(&o_k)
                && loaded.tensors.get(&k_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&v_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&o_k).map(|m| m.dtype.as_str()) == Some("BF16")
            {
                prefixes.push(prefix.to_string());
            }
        }
    }
    prefixes
}

