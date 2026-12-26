// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Parameterized NVFP4 per-expert contiguous byte layout and dense layer shape validator
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/expert_layout.rs`).
//!
//! Models the contiguous `[gate_w | gate_s | up_w | up_s | down_w | down_s]` per-expert arena
//! layout from `nvfp4_modelopt.hpp` and the per-layer shape checks from `Strata/src/core/layout.cpp`
//! using arbitrary runtime `(hidden_dim, inter_dim, num_experts, block_size, section_align_bytes)`
//! with checked integer arithmetic (zero hardcoded `2560`/`640`/`512` constants, zero floats).
//!
//! Note: This module describes raw ModelOpt NVFP4 CPU/staging expert arenas only. It does NOT
//! duplicate the packed `[16 x 64]` split-plane `Buffer1`/`Buffer2` container codec, which lives in
//! `crate::next_gen_codec::nvfp4_e2m1_delta4_scales`.
//!
//! Used by: hybrid CPU/GPU scheduler, CPU expert kernel/pool dispatchers, DMA staging, parity tests.
//! Calls: `std` checked integer arithmetic only.

use std::fmt;

/// Default NVFP4 group size: one `F8_E4M3` scale byte covers `16` consecutive `E2M1` elements.
pub const NVFP4_SCALE_BLOCK_SIZE: usize = 16;

/// Errors returned when constructing or validating an NVFP4 expert arena layout or layer shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertLayoutError {
    /// A required dimension (`hidden_dim`, `inter_dim`, `num_experts`, `block_size`) was zero.
    ZeroDimension(&'static str),
    /// A dimension was not divisible by the required pack/scale factor (`2` or `block_size`).
    UnalignedDimension {
        name: &'static str,
        value: usize,
        divisor: usize,
    },
    /// Section alignment must be a non-zero power of two.
    InvalidAlignment(usize),
    /// Byte offset or total arena size overflowed `usize`.
    Overflow(&'static str),
    /// An expert index was `>= num_experts`.
    ExpertOutOfRange { expert_idx: usize, num_experts: usize },
    /// A backing byte slice was shorter than required for the requested view or arena.
    BufferTooSmall { required: usize, actual: usize },
    /// A layer tensor failed shape or element-width verification.
    ShapeMismatch {
        layer: usize,
        tensor: String,
        field: &'static str,
        expected: usize,
        actual: usize,
    },
    /// A required tensor was absent from a layer shape table.
    MissingTensor { layer: usize, tensor: String },
}

impl fmt::Display for ExpertLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension(name) => write!(f, "dimension `{name}` must be non-zero"),
            Self::UnalignedDimension {
                name,
                value,
                divisor,
            } => write!(
                f,
                "dimension `{name}` ({value}) must be divisible by {divisor}"
            ),
            Self::InvalidAlignment(align) => {
                write!(f, "alignment ({align}) must be a non-zero power of two")
            }
            Self::Overflow(what) => write!(f, "usize overflow computing {what}"),
            Self::ExpertOutOfRange {
                expert_idx,
                num_experts,
            } => write!(
                f,
                "expert index {expert_idx} out of range for {num_experts} experts"
            ),
            Self::BufferTooSmall { required, actual } => {
                write!(
                    f,
                    "buffer too small: need {required} bytes, got {actual} bytes"
                )
            }
            Self::ShapeMismatch {
                layer,
                tensor,
                field,
                expected,
                actual,
            } => write!(
                f,
                "layer {layer}: `{tensor}` {field} is {actual}, expected {expected}"
            ),
            Self::MissingTensor { layer, tensor } => {
                write!(f, "layer {layer}: missing required tensor `{tensor}`")
            }
        }
    }
}

impl std::error::Error for ExpertLayoutError {}

/// Round `value` up to a multiple of power-of-two `alignment`, returning `None` on overflow.
#[inline]
pub fn align_up_checked(value: usize, alignment: usize) -> Option<usize> {
    if alignment == 0 || !alignment.is_power_of_two() {
        return None;
    }
    let mask = alignment - 1;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Contiguous byte layout for a single layer's NVFP4 MoE expert arena.
///
/// Each expert packs `[gate_w | gate_s | up_w | up_s | down_w | down_s]` sequentially so weights
/// and their `F8_E4M3` block scales stay adjacent for CPU cache/TLB locality and DMA staging.
///
/// Used by: `Nvfp4ExpertSlices`, CPU expert kernels, DMA staging, parity tests.
/// Calls: `align_up_checked`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4ExpertArenaLayout {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub num_experts: usize,
    pub scale_block_size: usize,
    pub section_align_bytes: usize,
    pub gate_up_packed_row_bytes: usize,
    pub gate_up_scale_row_bytes: usize,
    pub down_packed_row_bytes: usize,
    pub down_scale_row_bytes: usize,
    pub gate_up_weight_bytes: usize,
    pub gate_up_scale_bytes: usize,
    pub down_weight_bytes: usize,
    pub down_scale_bytes: usize,
    pub off_gate_weight: usize,
    pub off_gate_scale: usize,
    pub off_up_weight: usize,
    pub off_up_scale: usize,
    pub off_down_weight: usize,
    pub off_down_scale: usize,
    pub expert_stride_bytes: usize,
    pub layer_total_bytes: usize,
}

impl Nvfp4ExpertArenaLayout {
    /// Build a validated contiguous expert arena layout with explicit alignment.
    ///
    /// Pass `section_align_bytes = 1` for tightly packed ModelOpt layout, `64` for CPU cache-line
    /// alignment, or `256` for Vulkan storage-buffer offset alignment.
    pub fn new(
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        scale_block_size: usize,
        section_align_bytes: usize,
    ) -> Result<Self, ExpertLayoutError> {
        if hidden_dim == 0 {
            return Err(ExpertLayoutError::ZeroDimension("hidden_dim"));
        }
        if inter_dim == 0 {
            return Err(ExpertLayoutError::ZeroDimension("inter_dim"));
        }
        if num_experts == 0 {
            return Err(ExpertLayoutError::ZeroDimension("num_experts"));
        }
        if scale_block_size == 0 || !scale_block_size.is_multiple_of(2) {
            return Err(ExpertLayoutError::UnalignedDimension {
                name: "scale_block_size",
                value: scale_block_size,
                divisor: 2,
            });
        }
        if !hidden_dim.is_multiple_of(scale_block_size) {
            return Err(ExpertLayoutError::UnalignedDimension {
                name: "hidden_dim",
                value: hidden_dim,
                divisor: scale_block_size,
            });
        }
        if !inter_dim.is_multiple_of(scale_block_size) {
            return Err(ExpertLayoutError::UnalignedDimension {
                name: "inter_dim",
                value: inter_dim,
                divisor: scale_block_size,
            });
        }
        if section_align_bytes == 0 || !section_align_bytes.is_power_of_two() {
            return Err(ExpertLayoutError::InvalidAlignment(section_align_bytes));
        }

        let gate_up_packed_row_bytes = hidden_dim / 2;
        let gate_up_scale_row_bytes = hidden_dim / scale_block_size;
        let down_packed_row_bytes = inter_dim / 2;
        let down_scale_row_bytes = inter_dim / scale_block_size;

        let gate_up_weight_bytes = inter_dim
            .checked_mul(gate_up_packed_row_bytes)
            .ok_or(ExpertLayoutError::Overflow("gate_up_weight_bytes"))?;
        let gate_up_scale_bytes = inter_dim
            .checked_mul(gate_up_scale_row_bytes)
            .ok_or(ExpertLayoutError::Overflow("gate_up_scale_bytes"))?;
        let down_weight_bytes = hidden_dim
            .checked_mul(down_packed_row_bytes)
            .ok_or(ExpertLayoutError::Overflow("down_weight_bytes"))?;
        let down_scale_bytes = hidden_dim
            .checked_mul(down_scale_row_bytes)
            .ok_or(ExpertLayoutError::Overflow("down_scale_bytes"))?;

        let off_gate_weight = 0usize;
        let off_gate_scale = align_up_checked(gate_up_weight_bytes, section_align_bytes)
            .ok_or(ExpertLayoutError::Overflow("off_gate_scale"))?;
        let off_up_weight = off_gate_scale
            .checked_add(gate_up_scale_bytes)
            .and_then(|v| align_up_checked(v, section_align_bytes))
            .ok_or(ExpertLayoutError::Overflow("off_up_weight"))?;
        let off_up_scale = off_up_weight
            .checked_add(gate_up_weight_bytes)
            .and_then(|v| align_up_checked(v, section_align_bytes))
            .ok_or(ExpertLayoutError::Overflow("off_up_scale"))?;
        let off_down_weight = off_up_scale
            .checked_add(gate_up_scale_bytes)
            .and_then(|v| align_up_checked(v, section_align_bytes))
            .ok_or(ExpertLayoutError::Overflow("off_down_weight"))?;
        let off_down_scale = off_down_weight
            .checked_add(down_weight_bytes)
            .and_then(|v| align_up_checked(v, section_align_bytes))
            .ok_or(ExpertLayoutError::Overflow("off_down_scale"))?;
        let expert_stride_bytes = off_down_scale
            .checked_add(down_scale_bytes)
            .and_then(|v| align_up_checked(v, section_align_bytes))
            .ok_or(ExpertLayoutError::Overflow("expert_stride_bytes"))?;
        let layer_total_bytes = num_experts
            .checked_mul(expert_stride_bytes)
            .ok_or(ExpertLayoutError::Overflow("layer_total_bytes"))?;

        Ok(Self {
            hidden_dim,
            inter_dim,
            num_experts,
            scale_block_size,
            section_align_bytes,
            gate_up_packed_row_bytes,
            gate_up_scale_row_bytes,
            down_packed_row_bytes,
            down_scale_row_bytes,
            gate_up_weight_bytes,
            gate_up_scale_bytes,
            down_weight_bytes,
            down_scale_bytes,
            off_gate_weight,
            off_gate_scale,
            off_up_weight,
            off_up_scale,
            off_down_weight,
            off_down_scale,
            expert_stride_bytes,
            layer_total_bytes,
        })
    }

    /// Convenience constructor for tightly packed (`align = 1`, `block_size = 16`) ModelOpt layout.
    #[inline]
    pub fn modelopt_packed(
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
    ) -> Result<Self, ExpertLayoutError> {
        Self::new(
            hidden_dim,
            inter_dim,
            num_experts,
            NVFP4_SCALE_BLOCK_SIZE,
            1,
        )
    }

    /// Byte offset of `expert_idx` within a single layer's contiguous expert arena.
    #[inline]
    pub fn expert_byte_offset(&self, expert_idx: usize) -> Result<usize, ExpertLayoutError> {
        if expert_idx >= self.num_experts {
            return Err(ExpertLayoutError::ExpertOutOfRange {
                expert_idx,
                num_experts: self.num_experts,
            });
        }
        expert_idx
            .checked_mul(self.expert_stride_bytes)
            .ok_or(ExpertLayoutError::Overflow("expert_byte_offset"))
    }

    /// Borrow the 6 projection sub-slices for a single expert from its contiguous slot buffer.
    pub fn slice_single_expert<'a>(
        &self,
        expert_bytes: &'a [u8],
    ) -> Result<Nvfp4ExpertSlices<'a>, ExpertLayoutError> {
        if expert_bytes.len() < self.expert_stride_bytes {
            return Err(ExpertLayoutError::BufferTooSmall {
                required: self.expert_stride_bytes,
                actual: expert_bytes.len(),
            });
        }
        Ok(Nvfp4ExpertSlices {
            gate_weight: &expert_bytes
                [self.off_gate_weight..self.off_gate_weight + self.gate_up_weight_bytes],
            gate_scale: &expert_bytes
                [self.off_gate_scale..self.off_gate_scale + self.gate_up_scale_bytes],
            up_weight: &expert_bytes
                [self.off_up_weight..self.off_up_weight + self.gate_up_weight_bytes],
            up_scale: &expert_bytes
                [self.off_up_scale..self.off_up_scale + self.gate_up_scale_bytes],
            down_weight: &expert_bytes
                [self.off_down_weight..self.off_down_weight + self.down_weight_bytes],
            down_scale: &expert_bytes
                [self.off_down_scale..self.off_down_scale + self.down_scale_bytes],
        })
    }

    /// Borrow the 6 projection sub-slices for `expert_idx` from a full-layer expert arena.
    pub fn slice_layer_expert<'a>(
        &self,
        layer_arena: &'a [u8],
        expert_idx: usize,
    ) -> Result<Nvfp4ExpertSlices<'a>, ExpertLayoutError> {
        let start = self.expert_byte_offset(expert_idx)?;
        let end = start
            .checked_add(self.expert_stride_bytes)
            .ok_or(ExpertLayoutError::Overflow("slice_layer_expert"))?;
        if layer_arena.len() < end {
            return Err(ExpertLayoutError::BufferTooSmall {
                required: end,
                actual: layer_arena.len(),
            });
        }
        self.slice_single_expert(&layer_arena[start..end])
    }
}

/// Borrowed read-only slices for one NVFP4 MoE expert's weights and `F8_E4M3` block scales.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4ExpertSlices<'a> {
    pub gate_weight: &'a [u8],
    pub gate_scale: &'a [u8],
    pub up_weight: &'a [u8],
    pub up_scale: &'a [u8],
    pub down_weight: &'a [u8],
    pub down_scale: &'a [u8],
}

/// Per-projection global scalar scales (`weight_scale_2`) stored as raw IEEE-754 `f32` bit patterns.
///
/// Kept separate per projection (`gate`, `up`, `down`) so `s_down` is never prematurely folded into
/// `up` before intermediate quantization (preventing subnormal collapse per `Strata-orig/docs/NVFP4.md`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nvfp4ExpertGlobalScaleBits {
    pub gate_scale2_f32_bits: u32,
    pub up_scale2_f32_bits: u32,
    pub down_scale2_f32_bits: u32,
}

/// Tensor storage width code for 1-D layer validation (`Strata/src/core/layout.cpp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorElemBytes {
    /// `2` bytes per element (`BF16` or `FP16`).
    Two,
    /// `4` bytes per element (`FP32` or `I32`/`U32`).
    Four,
}

impl TensorElemBytes {
    /// Byte width per element.
    #[inline]
    pub const fn bytes(self) -> usize {
        match self {
            Self::Two => 2,
            Self::Four => 4,
        }
    }
}

/// Compact metadata record for one tensor in a dense layer shape table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorLayoutEntry {
    pub dim0: usize,
    pub dim1: usize,
    pub byte_len: usize,
    pub elem_bytes: TensorElemBytes,
}

/// Layer-family selector for hybrid Gated-DeltaNet / Sparse-Attention validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerAttentionKind {
    GatedDeltaNet,
    SparseAttention,
}

/// Parameterized dense/MoE dimensions needed to validate one layer's auxiliary tensor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseMoeLayerSpec {
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub num_experts: usize,
    pub hc_dim: usize,
    pub hc_low_rank: usize,
    pub hc_branches: usize,
}

/// Validate a 2-D tensor entry's exact contiguous shape (`dim0`, `dim1`).
pub fn check_tensor_2d(
    layer: usize,
    tensor: &str,
    entry: Option<&TensorLayoutEntry>,
    expected_dim0: usize,
    expected_dim1: usize,
) -> Result<(), ExpertLayoutError> {
    let entry = entry.ok_or_else(|| ExpertLayoutError::MissingTensor {
        layer,
        tensor: tensor.to_string(),
    })?;
    if entry.dim0 != expected_dim0 {
        return Err(ExpertLayoutError::ShapeMismatch {
            layer,
            tensor: tensor.to_string(),
            field: "dim0",
            expected: expected_dim0,
            actual: entry.dim0,
        });
    }
    if entry.dim1 != expected_dim1 {
        return Err(ExpertLayoutError::ShapeMismatch {
            layer,
            tensor: tensor.to_string(),
            field: "dim1",
            expected: expected_dim1,
            actual: entry.dim1,
        });
    }
    Ok(())
}

/// Validate a 1-D tensor entry's exact element count, element width, and backing byte length.
///
/// Prevents the `BF16` vs `F32` silent over-read bug documented in `Strata/src/core/layout.cpp`
/// (reading a `2 B/elem` shared-expert gate as `4 B/elem` runs off the end of its arena slot).
pub fn check_tensor_1d(
    layer: usize,
    tensor: &str,
    entry: Option<&TensorLayoutEntry>,
    expected_elements: usize,
    expected_elem_bytes: TensorElemBytes,
) -> Result<(), ExpertLayoutError> {
    let entry = entry.ok_or_else(|| ExpertLayoutError::MissingTensor {
        layer,
        tensor: tensor.to_string(),
    })?;
    if entry.dim0 != expected_elements || entry.dim1 != 1 {
        return Err(ExpertLayoutError::ShapeMismatch {
            layer,
            tensor: tensor.to_string(),
            field: "elements",
            expected: expected_elements,
            actual: entry.dim0.saturating_mul(entry.dim1),
        });
    }
    if entry.elem_bytes != expected_elem_bytes {
        return Err(ExpertLayoutError::ShapeMismatch {
            layer,
            tensor: tensor.to_string(),
            field: "elem_bytes",
            expected: expected_elem_bytes.bytes(),
            actual: entry.elem_bytes.bytes(),
        });
    }
    let want_bytes = expected_elements
        .checked_mul(expected_elem_bytes.bytes())
        .ok_or(ExpertLayoutError::Overflow("check_tensor_1d.want_bytes"))?;
    if entry.byte_len < want_bytes {
        return Err(ExpertLayoutError::ShapeMismatch {
            layer,
            tensor: tensor.to_string(),
            field: "byte_len",
            expected: want_bytes,
            actual: entry.byte_len,
        });
    }
    Ok(())
}

/// Validate the common MoE + hyper-connection tensor specs shared across all layers.
pub fn validate_common_moe_layer<F>(
    layer: usize,
    spec: &DenseMoeLayerSpec,
    lookup: F,
) -> Result<(), ExpertLayoutError>
where
    F: Fn(&str) -> Option<TensorLayoutEntry>,
{
    let req2 = [
        ("hc_attn_down.weight", spec.hc_dim, spec.hc_low_rank),
        ("hc_attn_up.weight", spec.hc_low_rank, spec.hc_dim),
        ("hc_attn_inject.weight", spec.hc_dim, spec.hc_branches),
        ("hc_ffn_down.weight", spec.hc_dim, spec.hc_low_rank),
        ("hc_ffn_up.weight", spec.hc_low_rank, spec.hc_dim),
        ("hc_ffn_inject.weight", spec.hc_dim, spec.hc_branches),
        ("ffn_gate_inp.weight", spec.hidden_dim, spec.num_experts),
        ("ffn_gate_shexp.weight", spec.hidden_dim, spec.inter_dim),
        ("ffn_up_shexp.weight", spec.hidden_dim, spec.inter_dim),
        ("ffn_down_shexp.weight", spec.inter_dim, spec.hidden_dim),
    ];
    for (name, d0, d1) in req2 {
        let entry = lookup(name);
        check_tensor_2d(layer, name, entry.as_ref(), d0, d1)?;
    }

    let req1 = [
        ("hc_attn_norm.weight", spec.hc_dim, TensorElemBytes::Four),
        ("hc_ffn_norm.weight", spec.hc_dim, TensorElemBytes::Four),
        (
            "ffn_gate_inp_shexp.weight",
            spec.hidden_dim,
            TensorElemBytes::Two,
        ),
    ];
    for (name, elems, width) in req1 {
        let entry = lookup(name);
        check_tensor_1d(layer, name, entry.as_ref(), elems, width)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_modelopt_qwen_reference_offsets_match_header() {
        let layout = Nvfp4ExpertArenaLayout::modelopt_packed(2560, 640, 512).unwrap();
        assert_eq!(layout.gate_up_weight_bytes, 819_200);
        assert_eq!(layout.gate_up_scale_bytes, 102_400);
        assert_eq!(layout.down_weight_bytes, 819_200);
        assert_eq!(layout.down_scale_bytes, 102_400);
        assert_eq!(layout.off_gate_weight, 0);
        assert_eq!(layout.off_gate_scale, 819_200);
        assert_eq!(layout.off_up_weight, 921_600);
        assert_eq!(layout.off_up_scale, 1_740_800);
        assert_eq!(layout.off_down_weight, 1_843_200);
        assert_eq!(layout.off_down_scale, 2_662_400);
        assert_eq!(layout.expert_stride_bytes, 2_764_800);
        assert_eq!(layout.layer_total_bytes, 1_415_577_600);
    }

    #[test]
    fn test_aligned_layout_and_expert_slicing() {
        let layout = Nvfp4ExpertArenaLayout::new(64, 32, 4, 16, 256).unwrap();
        assert_eq!(layout.off_gate_weight % 256, 0);
        assert_eq!(layout.off_gate_scale % 256, 0);
        assert_eq!(layout.off_up_weight % 256, 0);
        assert_eq!(layout.off_up_scale % 256, 0);
        assert_eq!(layout.off_down_weight % 256, 0);
        assert_eq!(layout.off_down_scale % 256, 0);
        assert_eq!(layout.expert_stride_bytes % 256, 0);

        let mut arena = vec![0u8; layout.layer_total_bytes];
        let e2 = layout.expert_byte_offset(2).unwrap();
        arena[e2 + layout.off_gate_weight] = 0x5A;
        arena[e2 + layout.off_down_scale] = 0x3C;

        let slices = layout.slice_layer_expert(&arena, 2).unwrap();
        assert_eq!(slices.gate_weight[0], 0x5A);
        assert_eq!(slices.down_scale[0], 0x3C);
        assert_eq!(slices.gate_weight.len(), layout.gate_up_weight_bytes);
        assert_eq!(slices.down_scale.len(), layout.down_scale_bytes);
        assert!(matches!(
            layout.slice_layer_expert(&arena, 4),
            Err(ExpertLayoutError::ExpertOutOfRange { .. })
        ));
    }

    #[test]
    fn test_layout_validation_rejects_bad_params() {
        assert!(matches!(
            Nvfp4ExpertArenaLayout::modelopt_packed(0, 32, 2),
            Err(ExpertLayoutError::ZeroDimension("hidden_dim"))
        ));
        assert!(matches!(
            Nvfp4ExpertArenaLayout::modelopt_packed(30, 32, 2),
            Err(ExpertLayoutError::UnalignedDimension {
                name: "hidden_dim",
                ..
            })
        ));
        assert!(matches!(
            Nvfp4ExpertArenaLayout::new(64, 32, 2, 16, 48),
            Err(ExpertLayoutError::InvalidAlignment(48))
        ));
    }

    #[test]
    fn test_check_tensor_1d_catches_bf16_vs_f32_mismatch() {
        let wrong_entry = TensorLayoutEntry {
            dim0: 64,
            dim1: 1,
            byte_len: 128,
            elem_bytes: TensorElemBytes::Two,
        };
        assert!(matches!(
            check_tensor_1d(
                0,
                "hc_attn_norm.weight",
                Some(&wrong_entry),
                64,
                TensorElemBytes::Four
            ),
            Err(ExpertLayoutError::ShapeMismatch {
                field: "elem_bytes",
                ..
            })
        ));
        let ok_entry = TensorLayoutEntry {
            dim0: 64,
            dim1: 1,
            byte_len: 128,
            elem_bytes: TensorElemBytes::Two,
        };
        assert!(check_tensor_1d(
            0,
            "ffn_gate_inp_shexp.weight",
            Some(&ok_entry),
            64,
            TensorElemBytes::Two
        )
        .is_ok());
    }
}
