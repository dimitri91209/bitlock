// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic per-checkpoint multimodal preprocessor specification parser.
//!
//! Reads optional HuggingFace preprocessor files (`preprocessor_config.json`,
//! `video_preprocessor_config.json`, `processor_config.json`) once during metadata
//! inspection (zero tensor payload reads), falling back cleanly to `config.json`
//! (`vision_config`, `audio_config`, `VlmFrontendConfig`, `AudioFrontendConfig`).
//!
//! Used by: `crate::serve::model_metadata::ModelMetadata`, `crate::serve::openai_api::media_decode`,
//! and `crate::cli::serve::engine`.
//! Calls: `crate::common::sampling_config::read_optional_json_file`, `serde_json`.

use super::MultimodalCapabilities;
use crate::common::sampling_config::read_optional_json_file;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// Vision image/video preprocessing parameters parsed dynamically from a checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisionPreprocessorSpec {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
    pub do_rescale: bool,
    pub do_normalize: bool,
    pub shortest_edge: Option<u32>,
    pub longest_edge: Option<u32>,
    pub fixed_height: Option<u32>,
    pub fixed_width: Option<u32>,
    pub video_shortest_edge: Option<u32>,
    pub video_longest_edge: Option<u32>,
    pub video_min_frames: Option<u32>,
    pub video_max_frames: Option<u32>,
    pub video_fps: Option<f32>,
    pub video_image_mean: Option<[f32; 3]>,
    pub video_image_std: Option<[f32; 3]>,
    pub channels: u32,
    pub processor_class: Option<String>,
    pub source: String,
}

impl Default for VisionPreprocessorSpec {
    fn default() -> Self {
        Self {
            patch_size: 14,
            temporal_patch_size: 2,
            merge_size: 1,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            do_rescale: true,
            do_normalize: true,
            shortest_edge: None,
            longest_edge: None,
            fixed_height: None,
            fixed_width: None,
            video_shortest_edge: None,
            video_longest_edge: None,
            video_min_frames: None,
            video_max_frames: None,
            video_fps: None,
            video_image_mean: None,
            video_image_std: None,
            channels: 3,
            processor_class: None,
            source: "default".to_string(),
        }
    }
}

/// Audio mel-spectrogram preprocessing parameters parsed dynamically from a checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioPreprocessorSpec {
    pub sample_rate: u32,
    pub n_mels: u32,
    pub n_fft: u32,
    pub hop_length: u32,
    pub chunk_length: Option<u32>,
    pub audio_input_frames: Option<u32>,
    pub source: String,
}

impl Default for AudioPreprocessorSpec {
    fn default() -> Self {
        Self {
            sample_rate: 16_000,
            n_mels: 80,
            n_fft: 400,
            hop_length: 160,
            chunk_length: None,
            audio_input_frames: None,
            source: "default".to_string(),
        }
    }
}

/// Combined optional vision and audio preprocessing specs for a model checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MediaPreprocessorSpec {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vision: Option<VisionPreprocessorSpec>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio: Option<AudioPreprocessorSpec>,
}

fn json_u32(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<u32> {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(Value::as_u64) {
            if let Ok(n) = u32::try_from(v) {
                if n > 0 {
                    return Some(n);
                }
            }
        }
    }
    None
}

fn json_f32(obj: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<f32> {
    for &k in keys {
        if let Some(v) = obj.get(k).and_then(Value::as_f64) {
            let f = v as f32;
            if f.is_finite() {
                return Some(f);
            }
        }
    }
    None
}

fn json_bool(obj: &serde_json::Map<String, Value>, key: &str) -> Option<bool> {
    obj.get(key).and_then(Value::as_bool)
}

fn json_rgb3(obj: &serde_json::Map<String, Value>, key: &str) -> Option<[f32; 3]> {
    let arr = obj.get(key)?.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let read_at = |idx: usize| -> Option<f32> {
        let f = arr.get(idx).or_else(|| arr.first())?.as_f64()? as f32;
        if f.is_finite() { Some(f) } else { None }
    };
    Some([read_at(0)?, read_at(1)?, read_at(2)?])
}

fn parse_size_edges_and_dims(
    obj: &serde_json::Map<String, Value>,
) -> (Option<u32>, Option<u32>, Option<u32>, Option<u32>) {
    let mut shortest = json_u32(obj, &["shortest_edge", "min_pixels"]);
    let mut longest = json_u32(obj, &["longest_edge", "max_pixels"]);
    let mut fixed_h = None;
    let mut fixed_w = None;

    if let Some(size_val) = obj.get("size") {
        if let Some(size_obj) = size_val.as_object() {
            shortest = json_u32(size_obj, &["shortest_edge", "min_pixels"]).or(shortest);
            longest = json_u32(size_obj, &["longest_edge", "max_pixels"]).or(longest);
            fixed_h = json_u32(size_obj, &["height"]);
            fixed_w = json_u32(size_obj, &["width"]);
        } else if let Some(edge) = size_val.as_u64().and_then(|v| u32::try_from(v).ok()).filter(|&n| n > 0) {
            fixed_h = Some(edge);
            fixed_w = Some(edge);
        }
    }
    if fixed_h.is_none() || fixed_w.is_none() {
        if let Some(crop_obj) = obj.get("crop_size").and_then(Value::as_object) {
            fixed_h = fixed_h.or_else(|| json_u32(crop_obj, &["height"]));
            fixed_w = fixed_w.or_else(|| json_u32(crop_obj, &["width"]));
        }
    }
    (shortest, longest, fixed_h, fixed_w)
}

fn has_vision_keys(obj: &serde_json::Map<String, Value>) -> bool {
    [
        "patch_size",
        "image_processor_type",
        "image_mean",
        "image_std",
        "vision_patch_size",
        "vision_image_size",
        "min_pixels",
        "max_pixels",
    ]
    .iter()
    .any(|k| obj.contains_key(*k))
}

fn has_audio_keys(obj: &serde_json::Map<String, Value>) -> bool {
    [
        "feature_size",
        "n_mels",
        "num_mel_bins",
        "sampling_rate",
        "sample_rate",
        "n_fft",
        "hop_length",
        "audio_input_frames",
    ]
    .iter()
    .any(|k| obj.contains_key(*k))
}

fn apply_vision_object(spec: &mut VisionPreprocessorSpec, obj: &serde_json::Map<String, Value>) {
    if let Some(ps) = json_u32(obj, &["patch_size", "vision_patch_size"]) {
        spec.patch_size = ps;
    }
    if let Some(tp) = json_u32(obj, &["temporal_patch_size", "video_temporal_patch_size"]) {
        spec.temporal_patch_size = tp;
    }
    if let Some(ms) = json_u32(obj, &["merge_size", "spatial_merge_size"]) {
        spec.merge_size = ms;
    }
    if let Some(mean) = json_rgb3(obj, "image_mean") {
        spec.image_mean = mean;
    }
    if let Some(std) = json_rgb3(obj, "image_std") {
        spec.image_std = std;
    }
    if let Some(rf) = json_f32(obj, &["rescale_factor"]).filter(|&f| f > 0.0) {
        spec.rescale_factor = rf;
    }
    if let Some(dr) = json_bool(obj, "do_rescale") {
        spec.do_rescale = dr;
    }
    if let Some(dn) = json_bool(obj, "do_normalize") {
        spec.do_normalize = dn;
    }
    let (se, le, fh, fw) = parse_size_edges_and_dims(obj);
    if se.is_some() {
        spec.shortest_edge = se;
    }
    if le.is_some() {
        spec.longest_edge = le;
    }
    if fh.is_some() {
        spec.fixed_height = fh;
    }
    if fw.is_some() {
        spec.fixed_width = fw;
    }
    if let Some(pc) = obj.get("processor_class").and_then(Value::as_str) {
        if !pc.trim().is_empty() {
            spec.processor_class = Some(pc.trim().to_string());
        }
    }
}

fn apply_video_object(spec: &mut VisionPreprocessorSpec, obj: &serde_json::Map<String, Value>) {
    if let Some(tp) = json_u32(obj, &["temporal_patch_size", "video_temporal_patch_size"]) {
        spec.temporal_patch_size = tp;
    }
    if let Some(ps) = json_u32(obj, &["patch_size"]) {
        spec.patch_size = ps;
    }
    if let Some(ms) = json_u32(obj, &["merge_size", "spatial_merge_size"]) {
        spec.merge_size = ms;
    }
    let (se, le, _fh, _fw) = parse_size_edges_and_dims(obj);
    if se.is_some() {
        spec.video_shortest_edge = se;
    }
    if le.is_some() {
        spec.video_longest_edge = le;
    }
    if let Some(min_f) = json_u32(obj, &["min_frames"]) {
        spec.video_min_frames = Some(min_f);
    }
    if let Some(max_f) = json_u32(obj, &["max_frames"]) {
        spec.video_max_frames = Some(max_f);
    }
    if let Some(fps) = json_f32(obj, &["fps"]).filter(|&f| f > 0.0) {
        spec.video_fps = Some(fps);
    }
    if let Some(mean) = json_rgb3(obj, "image_mean") {
        spec.video_image_mean = Some(mean);
    }
    if let Some(std) = json_rgb3(obj, "image_std") {
        spec.video_image_std = Some(std);
    }
    if let Some(pc) = obj.get("processor_class").and_then(Value::as_str) {
        if !pc.trim().is_empty() && spec.processor_class.is_none() {
            spec.processor_class = Some(pc.trim().to_string());
        }
    }
}

fn apply_audio_object(spec: &mut AudioPreprocessorSpec, obj: &serde_json::Map<String, Value>) {
    if let Some(sr) = json_u32(obj, &["sampling_rate", "sample_rate"]) {
        spec.sample_rate = sr;
    }
    if let Some(nm) = json_u32(obj, &["n_mels", "num_mel_bins", "feature_size"]) {
        spec.n_mels = nm;
    }
    if let Some(nf) = json_u32(obj, &["n_fft"]) {
        spec.n_fft = nf;
    }
    if let Some(hl) = json_u32(obj, &["hop_length"]) {
        spec.hop_length = hl;
    }
    if let Some(cl) = json_u32(obj, &["chunk_length"]) {
        spec.chunk_length = Some(cl);
    }
    if let Some(frames) = json_u32(obj, &["audio_input_frames"]) {
        spec.audio_input_frames = Some(frames);
    }
}

impl MediaPreprocessorSpec {
    /// Inspect optional preprocessor JSON files inside `dir`, falling back to `config.json`.
    pub fn from_checkpoint_dir(
        dir: &Path,
        root_cfg: Option<&serde_json::Map<String, Value>>,
        multimodal: &MultimodalCapabilities,
    ) -> Self {
        let preproc_val = read_optional_json_file(&dir.join("preprocessor_config.json"));
        let video_preproc_val = read_optional_json_file(&dir.join("video_preprocessor_config.json"));
        let proc_val = read_optional_json_file(&dir.join("processor_config.json"));
        Self::from_json_values(
            preproc_val.as_ref(),
            video_preproc_val.as_ref(),
            proc_val.as_ref(),
            root_cfg,
            multimodal,
        )
    }

    /// Build a `MediaPreprocessorSpec` from parsed JSON documents (pure, easily unit-tested).
    pub fn from_json_values(
        preproc_val: Option<&Value>,
        video_preproc_val: Option<&Value>,
        proc_val: Option<&Value>,
        root_cfg: Option<&serde_json::Map<String, Value>>,
        multimodal: &MultimodalCapabilities,
    ) -> Self {
        let preproc_obj = preproc_val.and_then(Value::as_object);
        let video_preproc_obj = video_preproc_val.and_then(Value::as_object);
        let proc_obj = proc_val.and_then(Value::as_object);
        let proc_img_obj = proc_obj.and_then(|o| o.get("image_processor")).and_then(Value::as_object);
        let proc_vid_obj = proc_obj.and_then(|o| o.get("video_processor")).and_then(Value::as_object);
        let proc_aud_obj = proc_obj
            .and_then(|o| o.get("feature_extractor"))
            .and_then(Value::as_object);
        let cfg_vis_obj = root_cfg
            .and_then(|o| o.get("vision_config"))
            .and_then(Value::as_object);
        let cfg_aud_obj = root_cfg
            .and_then(|o| o.get("audio_config"))
            .and_then(Value::as_object);

        let want_vision = multimodal.vision
            || preproc_obj.is_some_and(has_vision_keys)
            || proc_img_obj.is_some()
            || video_preproc_obj.is_some()
            || proc_vid_obj.is_some();

        let vision = if want_vision {
            let mut spec = VisionPreprocessorSpec::default();
            let mut source = "default";

            // Apply lowest-priority fallback first so explicit preprocessor files win cleanly.
            if let Some(cfg) = root_cfg {
                if let Some(ps) = json_u32(cfg, &["vision_patch_size"]) {
                    spec.patch_size = ps;
                    source = "config.json";
                }
                if let Some(tp) = json_u32(cfg, &["video_temporal_patch_size"]) {
                    spec.temporal_patch_size = tp;
                    source = "config.json";
                }
                let img_sq = json_u32(cfg, &["vision_image_size"]);
                let ih = json_u32(cfg, &["vision_image_height"]).or(img_sq);
                let iw = json_u32(cfg, &["vision_image_width"]).or(img_sq);
                if ih.is_some() || iw.is_some() {
                    spec.fixed_height = ih;
                    spec.fixed_width = iw;
                    source = "config.json";
                }
                if let Some(vf) = json_u32(cfg, &["video_num_frames"]) {
                    spec.video_max_frames = Some(vf);
                    source = "config.json";
                }
            }
            if let Some(vc) = cfg_vis_obj {
                apply_vision_object(&mut spec, vc);
                source = "config.json";
            }
            if let Some(pi) = proc_img_obj {
                apply_vision_object(&mut spec, pi);
                source = "processor_config.json";
            }
            if let Some(pp) = preproc_obj {
                if has_vision_keys(pp) {
                    apply_vision_object(&mut spec, pp);
                    source = "preprocessor_config.json";
                }
            }
            if let Some(pv) = proc_vid_obj {
                apply_video_object(&mut spec, pv);
            }
            if let Some(vp) = video_preproc_obj {
                apply_video_object(&mut spec, vp);
            }
            if let Some(pc) = proc_obj
                .and_then(|o| o.get("processor_class"))
                .and_then(Value::as_str)
            {
                if !pc.trim().is_empty() && spec.processor_class.is_none() {
                    spec.processor_class = Some(pc.trim().to_string());
                }
            }
            spec.source = source.to_string();
            Some(spec)
        } else {
            None
        };

        let want_audio = multimodal.audio
            || preproc_obj.is_some_and(has_audio_keys)
            || proc_aud_obj.is_some();

        let audio = if want_audio {
            let mut spec = AudioPreprocessorSpec::default();
            let mut source = "default";

            if let Some(cfg) = root_cfg {
                if has_audio_keys(cfg) {
                    apply_audio_object(&mut spec, cfg);
                    source = "config.json";
                }
            }
            if let Some(ac) = cfg_aud_obj {
                apply_audio_object(&mut spec, ac);
                source = "config.json";
            }
            if let Some(pa) = proc_aud_obj {
                apply_audio_object(&mut spec, pa);
                source = "processor_config.json";
            }
            if let Some(pp) = preproc_obj {
                if has_audio_keys(pp) {
                    apply_audio_object(&mut spec, pp);
                    source = "preprocessor_config.json";
                }
            }
            spec.source = source.to_string();
            Some(spec)
        } else {
            None
        };

        Self { vision, audio }
    }
}
