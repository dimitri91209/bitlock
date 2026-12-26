// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Read-only `BitNest-1R` Draft (`N in {1, 2}`) and Verify (`N in {4, 8, 16}`) GPU microbenchmark on real
//! `Qwen3-8B` MLP weights (Spec 04 §5.2 / §5.4). Shared by the Draft GEMV and Verify Pass 1 owners.
//!
//! Encodes the `{gate, up, down}_proj` weights of the requested decoder layers with the production
//! `BitNest-1R` encoder (no `column_shift_i8`, no `P_ffn`), uploads them once, then times one command
//! graph per batch size that runs `record_linear_bf16` (Draft: Stage A + Draft GEMV; Verify: Stage A +
//! Pass 1 + Pass 2) over every tensor (`> 64 MB` total, so weights stream cold past the R9700 L2/MALL).
//! Activations are deterministic integer-generated `BF16` values (geometric octave drop below the
//! block maximum + `2` outlier channels per `4096` columns, so `A2` / cold windows appear as in real
//! hidden states).
//! Prints wall-clock us per sweep, weight bytes streamed, and a `CRC32C` of all `BF16` outputs so that shader variants
//! loaded through `BITLOCK_NEXTGEN_SPV_DIR` can be checked bit-identical against the committed shaders.
//! `0` floats in the math; writes nothing outside VRAM.
//!
//! Usage: `BITLOCK_NEXT_GEN_BITNEST_1R=1 cargo run --release --offline --example
//!         bitnest1r_linear_microbench -- <model_dir> <layer_idx,...> <draft|verify>`

use bitlock::common::checksum::crc32c_update;
use bitlock::common::prng::splitmix64_next;
use bitlock::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use bitlock::next_gen_codec::binary_format::{le_bytes_to_u16_vec, FormatId as CodecFormatId};
use bitlock::next_gen_codec::safetensors_io::LoadedSafetensors;
use bitlock::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId, NextGenDtype};
use bitlock::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use bitlock::next_gen_runtime::dispatch_matrix::{record_linear_bf16, MatrixDispatchScratch};
use bitlock::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const MLP_PROJECTION_NAMES: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];
const TIMED_SUBMIT_COUNT: u32 = 5;

/// Deterministic activations: octave drop below `2^0` is `g + g / 3` for geometric `g`
/// (`P(g = d) = 2^-(d+1)`, capped at `30`) and `2` outlier channels per `4096` columns sit `8` octaves
/// above. Per `64`-col block this gives `HAS_A2 ~ 12%` / `HAS_COLD ~ 0.4%`, close to the measured real
/// `Qwen3-8B` layer-0 census (`8.4%` / `0.16%`, board #1196).
fn generate_activations_bf16(batch_size: usize, col_count: usize, stride_u16: usize, seed: u64) -> Vec<u16> {
    let mut activations = vec![0u16; batch_size * stride_u16];
    let mut prng_state = seed;
    for token_idx in 0..batch_size {
        for col_idx in 0..col_count {
            let random_word = splitmix64_next(&mut prng_state);
            let geometric_drop = (random_word >> 16).trailing_zeros();
            let octave_drop = (geometric_drop + geometric_drop / 3).min(30) as u16;
            let is_outlier_channel = col_idx % 4096 == 1234 || col_idx % 4096 == 3071;
            let biased_exp = if is_outlier_channel { 135 - octave_drop.min(4) } else { 127 - octave_drop };
            let sign_bit = ((random_word >> 15) & 1) as u16;
            let mantissa7 = (random_word & 0x7F) as u16;
            activations[token_idx * stride_u16 + col_idx] = (sign_bit << 15) | (biased_exp << 7) | mantissa7;
        }
    }
    activations
}

/// Encode one real `BF16` weight with `BitNest-1R` and upload both buffers to VRAM.
fn encode_and_upload_weight(
    vulkan_ctx: &NextGenVulkanContext,
    logical_name: &str,
    weights_bf16: &[u16],
    row_count: usize,
    col_count: usize,
) -> LoadedNextGenWeight {
    let encoded = encode_bf16_tensor(
        weights_bf16,
        1,
        row_count,
        col_count,
        &[],
        Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctSplitDraft,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        },
    )
    .expect("BitNest-1R encode failed");
    let buf1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
    let buf2_words = encoded.buf2_u32.as_ref().expect("BitNest-1R emits weight_buf2_u32");
    let buf2_bytes: &[u8] = bytemuck::cast_slice(buf2_words);
    LoadedNextGenWeight {
        logical_name: logical_name.to_string(),
        format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
        orig_dtype: "BF16".to_string(),
        orig_shape: vec![row_count, col_count],
        buf1_header: Some(Buffer1Header::parse_bytes(buf1_bytes).expect("Buffer1Header")),
        buf2_header: Some(Buffer2Header::parse_bytes(buf2_bytes).expect("Buffer2Header")),
        weight_buf1: Arc::new(vulkan_ctx.alloc_and_upload_device(buf1_bytes).expect("upload buf1")),
        weight_buf2: Some(Arc::new(vulkan_ctx.alloc_and_upload_device(buf2_bytes).expect("upload buf2"))),
        column_shift_buf: None,
        paired_perm_group: None,
    }
}

fn main() {
    let cli_args: Vec<String> = std::env::args().collect();
    if cli_args.len() < 4 || !matches!(cli_args[3].as_str(), "draft" | "verify") {
        eprintln!("usage: bitnest1r_linear_microbench <model_dir> <layer_idx,...> <draft|verify>");
        std::process::exit(2);
    }
    std::env::set_var("BITLOCK_NEXT_GEN_BITNEST_1R", "1");
    let model_dir = Path::new(&cli_args[1]);
    let layer_indices: Vec<usize> = cli_args[2].split(',').map(|text| text.trim().parse().expect("layer idx")).collect();
    let is_mode_a_draft = cli_args[3] == "draft";
    let batch_sizes: &[usize] = if is_mode_a_draft { &[1, 2] } else { &[4, 8, 16] };

    let index_text = std::fs::read_to_string(model_dir.join("model.safetensors.index.json")).expect("index json");
    let index_json: serde_json::Value = serde_json::from_str(&index_text).expect("index parse");
    let weight_map = index_json["weight_map"].as_object().expect("weight_map");

    let vulkan_ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
    let mut shard_cache: BTreeMap<String, LoadedSafetensors> = BTreeMap::new();
    let mut loaded_weights: Vec<LoadedNextGenWeight> = Vec::new();
    let mut max_row_count = 0usize;
    let mut max_col_count = 0usize;
    for &layer_idx in &layer_indices {
        for projection_name in MLP_PROJECTION_NAMES {
            let tensor_name = format!("model.layers.{layer_idx}.mlp.{projection_name}.weight");
            let shard_name = weight_map[&tensor_name].as_str().expect("shard name").to_string();
            let shard = shard_cache
                .entry(shard_name.clone())
                .or_insert_with(|| LoadedSafetensors::open(&model_dir.join(&shard_name)).expect("open shard"));
            let tensor_meta = shard.tensors.get(&tensor_name).expect("tensor meta").clone();
            let (row_count, col_count) = (tensor_meta.shape[0], tensor_meta.shape[1]);
            let weights_bf16 =
                le_bytes_to_u16_vec(shard.tensor_bytes(&tensor_name).expect("tensor bytes")).expect("BF16 bytes");
            loaded_weights.push(encode_and_upload_weight(&vulkan_ctx, &tensor_name, &weights_bf16, row_count, col_count));
            max_row_count = max_row_count.max(row_count);
            max_col_count = max_col_count.max(col_count);
            eprintln!("[encoded] {tensor_name} [{row_count} x {col_count}]");
        }
    }

    let buf1_total_bytes: usize = loaded_weights.iter().map(|weight| weight.weight_buf1.byte_len as usize).sum();
    let buf2_total_bytes: usize = loaded_weights
        .iter()
        .map(|weight| weight.weight_buf2.as_ref().map_or(0, |buf2| buf2.byte_len as usize))
        .sum();
    for &batch_size in batch_sizes {
        let mut input_devs = BTreeMap::new();
        let mut output_devs = Vec::new();
        for weight in &loaded_weights {
            let col_count = weight.orig_shape[1];
            let stride_u16 = (col_count + 1) & !1;
            input_devs.entry(col_count).or_insert_with(|| {
                let activations = generate_activations_bf16(batch_size, col_count, stride_u16, 0x5EED_0000 + col_count as u64);
                vulkan_ctx.alloc_and_upload_device(bytemuck::cast_slice(&activations)).expect("upload input")
            });
            let out_stride_u16 = (weight.orig_shape[0] + 1) & !1;
            output_devs.push(vulkan_ctx.allocator.alloc_device_buffer(batch_size * out_stride_u16 * 2).expect("alloc out"));
        }
        let mut dispatch_scratch =
            MatrixDispatchScratch::allocate(&vulkan_ctx, batch_size as u32, max_col_count as u32, max_row_count as u32)
                .expect("scratch");
        let mut recorder = vulkan_ctx.begin_recording(false).expect("recorder");
        for (weight, output_dev) in loaded_weights.iter().zip(output_devs.iter()) {
            dispatch_scratch.clear_stage_a_cache();
            record_linear_bf16(
                &vulkan_ctx,
                &mut recorder,
                &mut dispatch_scratch,
                weight,
                BufferBinding::whole(&input_devs[&weight.orig_shape[1]]),
                None,
                BufferBinding::whole(output_dev),
                batch_size as u32,
                is_mode_a_draft,
                NextGenDtype::Bf16,
            )
            .expect("record_linear_bf16");
        }
        let command_graph = recorder.finish().expect("finish");
        vulkan_ctx.submit_and_wait(&command_graph).expect("warmup submit");
        let start_instant = std::time::Instant::now();
        for _ in 0..TIMED_SUBMIT_COUNT {
            vulkan_ctx.submit_and_wait(&command_graph).expect("timed submit");
        }
        let elapsed_us = start_instant.elapsed().as_micros() / TIMED_SUBMIT_COUNT as u128;

        let mut output_crc32c = 0u32;
        for (weight, output_dev) in loaded_weights.iter().zip(output_devs.iter()) {
            let out_bytes = batch_size * ((weight.orig_shape[0] + 1) & !1) * 2;
            let raw_output = vulkan_ctx.download_from_device(output_dev, 0, out_bytes).expect("download");
            output_crc32c = crc32c_update(output_crc32c, &raw_output);
        }
        println!(
            "mode={} batch_size={batch_size:2} tensor_count={} sweep_us={elapsed_us} per_tensor_us={} \
             buf1_bytes={buf1_total_bytes} buf2_bytes={buf2_total_bytes} output_crc32c={output_crc32c:08x}",
            cli_args[3],
            loaded_weights.len(),
            elapsed_us / loaded_weights.len() as u128
        );
    }
}
