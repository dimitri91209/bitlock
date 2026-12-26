// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic disk-backed cold-expert reader implementing [`ExpertSource`]
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/disk_expert_source.rs`).
//!
//! Enables hybrid CPU + GPU execution when cold expert weights exceed host RAM headroom
//! (`host_memory_guard::clamp_resident_budget`). Supports:
//! - Optional compact in-RAM [`HostComplementArena`] (`0` syscalls on resident experts).
//! - Both raw multi-projection locations (resolving cross-shard split experts seamlessly across
//!   any shard layout) and contiguous packed expert blobs (`FormatId 9` Option B aligned).
//! - Pure Rust `std` positioned reads via `crate::common::positioned_io::read_exact_at`
//!   (`0` `libc::mmap`, `0` `O_DIRECT`, `0` `unsafe`, `0` `std::exit`).
//! - Offset-sorted bulk coalescing in `copy_blobs` for sequential NVMe sweeps.
//!
//! Used by: `super::runner_integration`, hybrid parity tests.
//! Calls: `crate::common::positioned_io::read_exact_at`, `super::cache_complement::{CacheComplementPlan, ExpertSource}`,
//!        `super::expert_layout::Nvfp4ExpertArenaLayout`.

use std::collections::HashMap;
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::common::positioned_io::read_exact_at;

use super::cache_complement::{CacheComplementPlan, ExpertSource};
use super::expert_layout::Nvfp4ExpertArenaLayout;

/// Byte-range location of one raw ModelOpt `NVFP4` projection tensor inside a shard file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardByteRange {
    pub shard_idx: u16,
    pub byte_offset: u64,
    pub byte_len: u64,
}

/// On-disk location descriptor for a single `(layer, expert)` weight blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertDiskLoc {
    /// Single contiguous serialized expert blob inside one shard file.
    ContiguousBlob(ShardByteRange),
    /// Separate per-projection tensors (supports cross-shard split experts seamlessly)
    /// packed into [`Nvfp4ExpertArenaLayout`] order + optional `[gate, up, down]` `s2` bits.
    SplitModelOpt {
        gate_weight: ShardByteRange,
        gate_scale: ShardByteRange,
        up_weight: ShardByteRange,
        up_scale: ShardByteRange,
        down_weight: ShardByteRange,
        down_scale: ShardByteRange,
        /// Raw IEEE-754 `FP32` bit patterns for `[gate, up, down]` `weight_scale_2` scalars.
        s2_f32_bits: [u32; 3],
    },
}

impl ExpertDiskLoc {
    /// Primary `(shard_idx, byte_offset)` sort key used for sequential NVMe coalescing.
    #[inline]
    fn primary_sort_key(&self) -> (u16, u64) {
        match *self {
            Self::ContiguousBlob(r) => (r.shard_idx, r.byte_offset),
            Self::SplitModelOpt { gate_weight, .. } => (gate_weight.shard_idx, gate_weight.byte_offset),
        }
    }

    /// Exact serialized byte length of this expert blob on disk (excluding optional `24 B` scalar tail).
    #[inline]
    pub fn total_tensor_bytes(&self) -> u64 {
        match *self {
            Self::ContiguousBlob(r) => r.byte_len,
            Self::SplitModelOpt {
                gate_weight,
                gate_scale,
                up_weight,
                up_scale,
                down_weight,
                down_scale,
                ..
            } => gate_weight
                .byte_len
                .saturating_add(gate_scale.byte_len)
                .saturating_add(up_weight.byte_len)
                .saturating_add(up_scale.byte_len)
                .saturating_add(down_weight.byte_len)
                .saturating_add(down_scale.byte_len),
        }
    }
}

/// Optional bounded in-RAM copy of cold experts indexed by [`CacheComplementPlan`].
#[derive(Clone, Debug)]
pub struct HostComplementArena {
    pub plan: CacheComplementPlan,
    pub bytes: Arc<[u8]>,
}

impl HostComplementArena {
    /// Construct a validated in-RAM complement arena ensuring `bytes.len() == plan.total_bytes`.
    pub fn new(plan: CacheComplementPlan, bytes: Arc<[u8]>) -> Result<Self, String> {
        if (bytes.len() as u64) != plan.total_bytes {
            return Err(format!(
                "HostComplementArena: byte len ({}) != plan.total_bytes ({})",
                bytes.len(),
                plan.total_bytes
            ));
        }
        Ok(Self { plan, bytes })
    }

    /// Borrow a resident expert blob directly from RAM without syscalls.
    #[inline]
    pub fn slice_of(&self, layer: usize, expert: usize, blob_bytes: u64) -> Option<&[u8]> {
        let off = self.plan.offset_of(layer, expert)?;
        let start = usize::try_from(off).ok()?;
        let len = usize::try_from(blob_bytes).ok()?;
        let end = start.checked_add(len)?;
        self.bytes.get(start..end)
    }
}

/// Pure-`std` disk-backed cold-expert source with optional in-RAM complement fallback.
///
/// The handle-map mutex is held **only** to look up or open a read-only `Arc<File>` and is
/// never held across `read_exact_at` disk I/O so concurrent workers never serialize on I/O.
pub struct DiskBackedExpertSource {
    num_layers: usize,
    num_experts: usize,
    layer_blob_bytes: Vec<u64>,
    layer_layouts: Vec<Option<Nvfp4ExpertArenaLayout>>,
    shard_paths: Vec<PathBuf>,
    locs: Vec<ExpertDiskLoc>,
    complement: Option<HostComplementArena>,
    open_files: Mutex<HashMap<usize, Arc<File>>>,
}

impl DiskBackedExpertSource {
    /// Build a disk-backed expert source from pre-indexed safetensors/BitLock locations.
    ///
    /// Every layer must supply exactly `num_experts` entries in `locs` (flattened
    /// `[layer * num_experts + expert]`), and every `shard_idx` must index `shard_paths`.
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        layer_blob_bytes: Vec<u64>,
        layer_layouts: Option<Vec<Nvfp4ExpertArenaLayout>>,
        shard_paths: Vec<PathBuf>,
        locs: Vec<ExpertDiskLoc>,
        complement: Option<HostComplementArena>,
    ) -> Result<Self, String> {
        if num_layers == 0 || num_experts == 0 {
            return Err("DiskBackedExpertSource: num_layers and num_experts must be > 0".into());
        }
        if layer_blob_bytes.len() != num_layers {
            return Err("DiskBackedExpertSource: layer_blob_bytes len mismatch".into());
        }
        let expected_locs = num_layers
            .checked_mul(num_experts)
            .ok_or_else(|| "DiskBackedExpertSource: table size overflow".to_string())?;
        if locs.len() != expected_locs {
            return Err(format!(
                "DiskBackedExpertSource: locs len ({}) != expected ({expected_locs})",
                locs.len()
            ));
        }
        let layouts_vec = match layer_layouts {
            Some(v) => {
                if v.len() != num_layers {
                    return Err("DiskBackedExpertSource: layer_layouts len mismatch".into());
                }
                v.into_iter().map(Some).collect()
            }
            None => vec![None; num_layers],
        };
        if let Some(ref arena) = complement {
            if arena.plan.num_layers != num_layers || arena.plan.num_experts != num_experts {
                return Err("DiskBackedExpertSource: complement geometry mismatch".into());
            }
        }

        // Validate shard indices and blob lengths up front (fail fast before serving tokens).
        let num_shards = shard_paths.len();
        let check_range = |r: ShardByteRange, label: &str| -> Result<(), String> {
            if (r.shard_idx as usize) >= num_shards {
                return Err(format!(
                    "DiskBackedExpertSource: {label} shard_idx {} >= {num_shards}",
                    r.shard_idx
                ));
            }
            if r.byte_offset.checked_add(r.byte_len).is_none() {
                return Err(format!("DiskBackedExpertSource: {label} offset+len overflow"));
            }
            Ok(())
        };

        for layer in 0..num_layers {
            let expected_bytes = layer_blob_bytes[layer];
            if expected_bytes == 0 {
                return Err(format!("DiskBackedExpertSource: layer {layer} blob_bytes == 0"));
            }
            for expert in 0..num_experts {
                let loc = locs[layer * num_experts + expert];
                match loc {
                    ExpertDiskLoc::ContiguousBlob(r) => {
                        check_range(r, "blob")?;
                        if r.byte_len != expected_bytes {
                            return Err(format!(
                                "DiskBackedExpertSource: ({layer}, {expert}) blob_len {} != {expected_bytes}",
                                r.byte_len
                            ));
                        }
                    }
                    ExpertDiskLoc::SplitModelOpt {
                        gate_weight,
                        gate_scale,
                        up_weight,
                        up_scale,
                        down_weight,
                        down_scale,
                        ..
                    } => {
                        check_range(gate_weight, "gate_weight")?;
                        check_range(gate_scale, "gate_scale")?;
                        check_range(up_weight, "up_weight")?;
                        check_range(up_scale, "up_scale")?;
                        check_range(down_weight, "down_weight")?;
                        check_range(down_scale, "down_scale")?;
                        let layout = layouts_vec[layer].ok_or_else(|| {
                            format!(
                                "DiskBackedExpertSource: SplitModelOpt on layer {layer} requires Nvfp4ExpertArenaLayout"
                            )
                        })?;
                        if (layout.expert_stride_bytes as u64) != expected_bytes {
                            return Err(format!(
                                "DiskBackedExpertSource: layer {layer} layout stride {} != blob_bytes {expected_bytes}",
                                layout.expert_stride_bytes
                            ));
                        }
                        if gate_weight.byte_len != layout.gate_up_weight_bytes as u64
                            || up_weight.byte_len != layout.gate_up_weight_bytes as u64
                            || gate_scale.byte_len != layout.gate_up_scale_bytes as u64
                            || up_scale.byte_len != layout.gate_up_scale_bytes as u64
                            || down_weight.byte_len != layout.down_weight_bytes as u64
                            || down_scale.byte_len != layout.down_scale_bytes as u64
                        {
                            return Err(format!(
                                "DiskBackedExpertSource: ({layer}, {expert}) split projection byte len mismatch"
                            ));
                        }
                    }
                }
            }
        }

        Ok(Self {
            num_layers,
            num_experts,
            layer_blob_bytes,
            layer_layouts: layouts_vec,
            shard_paths,
            locs,
            complement,
            open_files: Mutex::new(HashMap::new()),
        })
    }

    /// Return the location descriptor for `(layer, expert)` if in bounds.
    #[inline]
    pub fn loc_of(&self, layer: usize, expert: usize) -> Option<ExpertDiskLoc> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return None;
        }
        Some(self.locs[layer * self.num_experts + expert])
    }

    /// Return `true` if `(layer, expert)` is served directly from the in-RAM complement arena.
    #[inline]
    pub fn is_in_ram_complement(&self, layer: usize, expert: usize) -> bool {
        self.complement
            .as_ref()
            .is_some_and(|a| a.plan.has_resident(layer, expert))
    }

    /// Fetch or lazily open a shared read-only handle for `shard_idx` (never holds mutex during I/O).
    fn get_or_open_shard(&self, shard_idx: usize) -> Result<Arc<File>, String> {
        let mut map = self
            .open_files
            .lock()
            .map_err(|_| "DiskBackedExpertSource: open_files mutex poisoned".to_string())?;
        if let Some(f) = map.get(&shard_idx) {
            return Ok(Arc::clone(f));
        }
        let path = self
            .shard_paths
            .get(shard_idx)
            .ok_or_else(|| format!("DiskBackedExpertSource: invalid shard_idx {shard_idx}"))?;
        let file = File::open(path).map_err(|e| {
            format!(
                "DiskBackedExpertSource: failed to open shard {}: {e}",
                path.display()
            )
        })?;
        let arc = Arc::new(file);
        map.insert(shard_idx, Arc::clone(&arc));
        Ok(arc)
    }

    fn read_range_into(&self, r: ShardByteRange, dst: &mut [u8], label: &str) -> Result<(), String> {
        if dst.len() as u64 != r.byte_len {
            return Err(format!(
                "DiskBackedExpertSource: {label} dst len {} != {}",
                dst.len(),
                r.byte_len
            ));
        }
        let file = self.get_or_open_shard(r.shard_idx as usize)?;
        read_exact_at(&file, r.byte_offset, dst).map_err(|e| {
            format!(
                "DiskBackedExpertSource: short/failed read on {label} shard={} off={} len={}: {e}",
                r.shard_idx, r.byte_offset, r.byte_len
            )
        })
    }

    fn read_loc_into(&self, layer: usize, loc: ExpertDiskLoc, dst: &mut [u8]) -> Result<(), String> {
        match loc {
            ExpertDiskLoc::ContiguousBlob(r) => self.read_range_into(r, dst, "contiguous_blob"),
            ExpertDiskLoc::SplitModelOpt {
                gate_weight,
                gate_scale,
                up_weight,
                up_scale,
                down_weight,
                down_scale,
                ..
            } => {
                let layout = self.layer_layouts[layer]
                    .ok_or_else(|| format!("DiskBackedExpertSource: missing layout for layer {layer}"))?;
                let gw_end = layout.off_gate_weight + layout.gate_up_weight_bytes;
                let gs_end = layout.off_gate_scale + layout.gate_up_scale_bytes;
                let uw_end = layout.off_up_weight + layout.gate_up_weight_bytes;
                let us_end = layout.off_up_scale + layout.gate_up_scale_bytes;
                let dw_end = layout.off_down_weight + layout.down_weight_bytes;
                let ds_end = layout.off_down_scale + layout.down_scale_bytes;
                self.read_range_into(gate_weight, &mut dst[layout.off_gate_weight..gw_end], "gate_w")?;
                self.read_range_into(gate_scale, &mut dst[layout.off_gate_scale..gs_end], "gate_s")?;
                self.read_range_into(up_weight, &mut dst[layout.off_up_weight..uw_end], "up_w")?;
                self.read_range_into(up_scale, &mut dst[layout.off_up_scale..us_end], "up_s")?;
                self.read_range_into(down_weight, &mut dst[layout.off_down_weight..dw_end], "down_w")?;
                self.read_range_into(down_scale, &mut dst[layout.off_down_scale..ds_end], "down_s")?;
                Ok(())
            }
        }
    }
}

impl ExpertSource for DiskBackedExpertSource {
    #[inline]
    fn blob_bytes(&self, layer: usize) -> Option<u64> {
        self.layer_blob_bytes.get(layer).copied()
    }

    fn copy_blob(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return Err(format!(
                "DiskBackedExpertSource: ({layer}, {expert}) out of bounds {}x{}",
                self.num_layers, self.num_experts
            ));
        }
        let expected = self.layer_blob_bytes[layer];
        if (dst.len() as u64) != expected {
            return Err(format!(
                "DiskBackedExpertSource: dst len ({}) != blob_bytes ({expected})",
                dst.len()
            ));
        }
        if let Some(ref arena) = self.complement {
            if let Some(src) = arena.slice_of(layer, expert, expected) {
                dst.copy_from_slice(src);
                return Ok(());
            }
        }
        let loc = self.locs[layer * self.num_experts + expert];
        self.read_loc_into(layer, loc, dst)
    }

    /// Coalesced bulk copy: satisfies in-RAM complement hits immediately and sorts all disk
    /// misses by `(shard_idx, byte_offset)` for sequential NVMe sweeps.
    fn copy_blobs(
        &self,
        layers: &[usize],
        experts: &[usize],
        dsts: &mut [&mut [u8]],
    ) -> Result<(), String> {
        if layers.len() != experts.len() || layers.len() != dsts.len() {
            return Err(format!(
                "DiskBackedExpertSource::copy_blobs len mismatch: layers={}, experts={}, dsts={}",
                layers.len(),
                experts.len(),
                dsts.len()
            ));
        }
        let mut misses: Vec<(u16, u64, usize)> = Vec::new();
        for idx in 0..layers.len() {
            let layer = layers[idx];
            let expert = experts[idx];
            if layer >= self.num_layers || expert >= self.num_experts {
                return Err(format!(
                    "DiskBackedExpertSource: ({layer}, {expert}) out of bounds {}x{}",
                    self.num_layers, self.num_experts
                ));
            }
            let expected = self.layer_blob_bytes[layer];
            if (dsts[idx].len() as u64) != expected {
                return Err(format!(
                    "DiskBackedExpertSource: dst[{idx}] len ({}) != blob_bytes ({expected})",
                    dsts[idx].len()
                ));
            }
            if let Some(ref arena) = self.complement {
                if let Some(src) = arena.slice_of(layer, expert, expected) {
                    dsts[idx].copy_from_slice(src);
                    continue;
                }
            }
            let (shard_idx, byte_off) = self.locs[layer * self.num_experts + expert].primary_sort_key();
            misses.push((shard_idx, byte_off, idx));
        }
        misses.sort_unstable_by_key(|&(s, off, _)| (s, off));
        for (_, _, idx) in misses {
            let layer = layers[idx];
            let expert = experts[idx];
            let loc = self.locs[layer * self.num_experts + expert];
            self.read_loc_into(layer, loc, dsts[idx])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::cache_complement::ExpertPair;
    use std::io::Write;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_qwen4impl/qwen4impl-3/disk_src_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn disk_source_complement_hit_disk_miss_split_and_bounds() {
        let dir = temp_dir("split");
        let shard0 = dir.join("shard0.bin");
        let shard1 = dir.join("shard1.bin");

        let layout = Nvfp4ExpertArenaLayout::modelopt_packed(32, 32, 4).expect("layout");
        let blob_bytes = layout.expert_stride_bytes as u64;
        let num_layers = 2usize;
        let num_experts = 4usize;

        // Build deterministic expected blobs for 2 layers x 4 experts.
        let mut expected = vec![vec![0u8; layout.expert_stride_bytes]; num_layers * num_experts];
        for (idx, blob) in expected.iter_mut().enumerate() {
            for (b_idx, byte) in blob.iter_mut().enumerate() {
                *byte = ((idx * 31 + b_idx * 7 + 13) & 0xFF) as u8;
            }
        }

        // Write shard0 (contiguous blobs + split gate_w/gate_s) and shard1 (split up/down across shard boundary).
        let mut s0_bytes = Vec::new();
        let mut s1_bytes = Vec::new();
        let mut locs = Vec::with_capacity(num_layers * num_experts);
        for l in 0..num_layers {
            for e in 0..num_experts {
                let idx = l * num_experts + e;
                let blob = &expected[idx];
                if l == 0 && e == 2 {
                    // Cross-shard split expert: gate in shard0, up+down in shard1.
                    let gw_off = s0_bytes.len() as u64;
                    s0_bytes.extend_from_slice(&blob[layout.off_gate_weight..layout.off_gate_weight + layout.gate_up_weight_bytes]);
                    let gs_off = s0_bytes.len() as u64;
                    s0_bytes.extend_from_slice(&blob[layout.off_gate_scale..layout.off_gate_scale + layout.gate_up_scale_bytes]);
                    let uw_off = s1_bytes.len() as u64;
                    s1_bytes.extend_from_slice(&blob[layout.off_up_weight..layout.off_up_weight + layout.gate_up_weight_bytes]);
                    let us_off = s1_bytes.len() as u64;
                    s1_bytes.extend_from_slice(&blob[layout.off_up_scale..layout.off_up_scale + layout.gate_up_scale_bytes]);
                    let dw_off = s1_bytes.len() as u64;
                    s1_bytes.extend_from_slice(&blob[layout.off_down_weight..layout.off_down_weight + layout.down_weight_bytes]);
                    let ds_off = s1_bytes.len() as u64;
                    s1_bytes.extend_from_slice(&blob[layout.off_down_scale..layout.off_down_scale + layout.down_scale_bytes]);
                    locs.push(ExpertDiskLoc::SplitModelOpt {
                        gate_weight: ShardByteRange { shard_idx: 0, byte_offset: gw_off, byte_len: layout.gate_up_weight_bytes as u64 },
                        gate_scale: ShardByteRange { shard_idx: 0, byte_offset: gs_off, byte_len: layout.gate_up_scale_bytes as u64 },
                        up_weight: ShardByteRange { shard_idx: 1, byte_offset: uw_off, byte_len: layout.gate_up_weight_bytes as u64 },
                        up_scale: ShardByteRange { shard_idx: 1, byte_offset: us_off, byte_len: layout.gate_up_scale_bytes as u64 },
                        down_weight: ShardByteRange { shard_idx: 1, byte_offset: dw_off, byte_len: layout.down_weight_bytes as u64 },
                        down_scale: ShardByteRange { shard_idx: 1, byte_offset: ds_off, byte_len: layout.down_scale_bytes as u64 },
                        s2_f32_bits: [1.0f32.to_bits(); 3],
                    });
                } else {
                    let off = s0_bytes.len() as u64;
                    s0_bytes.extend_from_slice(blob);
                    locs.push(ExpertDiskLoc::ContiguousBlob(ShardByteRange {
                        shard_idx: 0,
                        byte_offset: off,
                        byte_len: blob_bytes,
                    }));
                }
            }
        }
        std::fs::File::create(&shard0).unwrap().write_all(&s0_bytes).unwrap();
        std::fs::File::create(&shard1).unwrap().write_all(&s1_bytes).unwrap();

        // Put (0, 1) and (1, 3) into the in-RAM complement; others come from disk.
        let gpu_omit = [
            ExpertPair::new(0, 0),
            ExpertPair::new(0, 2),
            ExpertPair::new(0, 3),
            ExpertPair::new(1, 0),
            ExpertPair::new(1, 1),
            ExpertPair::new(1, 2),
        ];
        let plan = CacheComplementPlan::build(
            num_layers,
            num_experts,
            &[blob_bytes, blob_bytes],
            &gpu_omit,
            &[],
        )
        .expect("plan");
        let mut comp_bytes = vec![0u8; plan.total_bytes as usize];
        for (l, e) in [(0usize, 1usize), (1, 3)] {
            let off = plan.offset_of(l, e).unwrap() as usize;
            comp_bytes[off..off + blob_bytes as usize].copy_from_slice(&expected[l * num_experts + e]);
        }
        let arena = HostComplementArena::new(plan, Arc::from(comp_bytes)).expect("arena");

        let src = DiskBackedExpertSource::new(
            num_layers,
            num_experts,
            vec![blob_bytes, blob_bytes],
            Some(vec![layout, layout]),
            vec![shard0.clone(), shard1.clone()],
            locs,
            Some(arena),
        )
        .expect("source");

        assert!(src.is_in_ram_complement(0, 1));
        assert!(!src.is_in_ram_complement(0, 2));

        // Verify bulk copy_blobs in unsorted order matches expected blobs bit-for-bit.
        let req_layers = [1usize, 0, 0, 1];
        let req_experts = [3usize, 2, 1, 0];
        let mut outs: Vec<Vec<u8>> = (0..4).map(|_| vec![0u8; blob_bytes as usize]).collect();
        let mut refs: Vec<&mut [u8]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
        src.copy_blobs(&req_layers, &req_experts, &mut refs).expect("copy_blobs");
        for i in 0..4 {
            assert_eq!(outs[i], expected[req_layers[i] * num_experts + req_experts[i]]);
        }

        // Out-of-bounds expert returns Err (never panics or exits).
        let mut tmp = vec![0u8; blob_bytes as usize];
        assert!(src.copy_blob(0, num_experts, &mut tmp).is_err());
        let mut short_buf = vec![0u8; 4];
        assert!(src.copy_blob(0, 0, &mut short_buf).is_err());

        // Truncated shard returns Err.
        std::fs::File::create(&shard1).unwrap().write_all(&[0u8; 4]).unwrap();
        assert!(src.copy_blob(0, 2, &mut tmp).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
