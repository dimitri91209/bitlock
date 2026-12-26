// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for disk KV checkpoint wire format, CRC32C, restore, delta append, and worker.
//!
//! Used by: unit test runner (`serve::kv_disk_cache::tests`).
//! Calls: `crate::serve::kv_disk_cache::*`.

use super::*;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

fn temp_test_dir(tag: &str) -> PathBuf {
    let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "bitlock_kv_test_{}_{}_{}",
        tag,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create test dir");
    dir
}

struct MemKv {
    geom: KvGeometry,
    max_tokens: usize,
    // Per-layer K and V flat buffers wrapped in Mutex for thread-safe disjoint scatter tests.
    data: Vec<Mutex<Vec<u8>>>,
    corrupt_on_write: AtomicBool,
}

impl MemKv {
    fn new(geom: KvGeometry, max_tokens: usize) -> Self {
        let each = geom.k_or_v_bytes_per_tok_layer().unwrap();
        let mut data = Vec::with_capacity(geom.num_layers as usize * 2);
        for _ in 0..geom.num_layers as usize * 2 {
            data.push(Mutex::new(vec![0u8; max_tokens * each]));
        }
        Self {
            geom,
            max_tokens,
            data,
            corrupt_on_write: AtomicBool::new(false),
        }
    }

    fn fill_pattern(&self, lo: usize, hi: usize, seed: u8) {
        let each = self.geom.k_or_v_bytes_per_tok_layer().unwrap();
        for pos in lo..hi.min(self.max_tokens) {
            for layer in 0..self.geom.num_layers as usize {
                let mut k = self.data[layer * 2].lock().unwrap();
                let mut v = self.data[layer * 2 + 1].lock().unwrap();
                for b in 0..each {
                    k[pos * each + b] = seed.wrapping_add(pos as u8).wrapping_add((layer * 13 + b) as u8);
                    v[pos * each + b] = seed.wrapping_add((pos * 7) as u8).wrapping_add((layer * 3 + b) as u8) ^ 0xA5;
                }
            }
        }
    }
}

impl CkptKvAccess for MemKv {
    fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]) {
        let each = dst_k.len();
        let k = self.data[layer * 2].lock().unwrap();
        let v = self.data[layer * 2 + 1].lock().unwrap();
        dst_k.copy_from_slice(&k[pos * each..(pos + 1) * each]);
        dst_v.copy_from_slice(&v[pos * each..(pos + 1) * each]);
    }

    fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]) {
        let each = src_k.len();
        let mut k = self.data[layer * 2].lock().unwrap();
        let mut v = self.data[layer * 2 + 1].lock().unwrap();
        k[pos * each..(pos + 1) * each].copy_from_slice(src_k);
        v[pos * each..(pos + 1) * each].copy_from_slice(src_v);
        if self.corrupt_on_write.load(Ordering::Relaxed) && pos == 0 && layer == 0 {
            k[0] ^= 0xFF;
        }
    }
}

struct MemState {
    bytes: Vec<u8>,
    hidden_len: i64,
}

impl CkptStateAccess for MemState {
    fn size(&self) -> usize {
        self.bytes.len()
    }
    fn write_to(&self, dst: &mut [u8]) {
        dst.copy_from_slice(&self.bytes);
    }
    fn read_from(&mut self, src: &[u8]) {
        self.bytes.copy_from_slice(src);
    }
    fn restored_final_hidden_len(&self) -> i64 {
        self.hidden_len
    }
}

fn chatml_markers() -> TurnMarkers {
    TurnMarkers {
        msg_start_ids: vec![1000],
        msg_end_ids: vec![1001],
        system_id: Some(1002),
        think_open_ids: vec![1003],
        think_close_ids: vec![1004],
        tool_call_open_ids: vec![1005],
        tool_call_close_ids: vec![1006],
        whitespace_ids: vec![198, 220],
    }
}

#[test]
fn crc32c_hw_matches_table() {
    let mut buf = vec![0u8; 4099];
    for (i, b) in buf.iter_mut().enumerate() {
        *b = (i.wrapping_mul(37) ^ (i >> 3)) as u8;
    }
    let t = crc32c_table(&buf, 0);
    let h = crc32c(&buf, 0);
    assert_eq!(t, h);
    // Split chaining must match single-pass.
    let split = crc32c(&buf[137..], crc32c(&buf[..137], 0));
    assert_eq!(t, split);
}

#[test]
fn header_roundtrip_and_tamper_rejection() {
    let mut h = BitlockKvCkptHeader {
        model_hash: 0x1234_5678,
        rope_hash: 0x9ABC_DEF0,
        kv_dtype: KvCacheDtype::Bf16 as u32,
        num_layers: 22,
        num_kv_heads: 4,
        head_dim: 64,
        tok_record_bytes: 22 * 2 * 4 * 64 * 2,
        committed_len: 128,
        next_tok: 42,
        ..BitlockKvCkptHeader::default()
    };
    let mut raw = h.serialize();
    let parsed = BitlockKvCkptHeader::deserialize(&raw).expect("valid header");
    h.valid = true;
    h.header_crc32c = parsed.header_crc32c;
    assert_eq!(parsed, h);
    raw[20] ^= 0x01;
    assert!(BitlockKvCkptHeader::deserialize(&raw).is_none());
}

#[test]
fn prefix_resume_and_completed_turn_guards() {
    assert_eq!(decide_prefix_resume(0, 10, true, 0), PrefixResume::None);
    assert_eq!(decide_prefix_resume(12, 10, true, 12), PrefixResume::None);
    assert_eq!(decide_prefix_resume(6, 10, true, 6), PrefixResume::PrefillTail);
    assert_eq!(decide_prefix_resume(10, 10, true, -1), PrefixResume::ReuseSavedNext);
    assert_eq!(decide_prefix_resume(10, 10, false, 10), PrefixResume::ResampleFromHidden);
    assert_eq!(decide_prefix_resume(10, 10, false, 9), PrefixResume::None);

    let m = chatml_markers();
    // Clean post-think answer
    assert!(is_completed_assistant_turn(&[1000, 1003, 5, 1004, 198, 9, 1001], 1, true, &m));
    // Unclosed <think>
    assert!(!is_completed_assistant_turn(&[1000, 1003, 5, 6], 1, true, &m));
    // Think-only with no post-think content
    assert!(!is_completed_assistant_turn(&[1000, 1003, 5, 1004, 198], 1, true, &m));
    // Tool call turn (skip intermediate disk write)
    assert!(!is_completed_assistant_turn(&[1000, 1005, 7, 1006], 1, true, &m));
    // Length/abort stop
    assert!(!is_completed_assistant_turn(&[1000, 5, 6], 1, false, &m));
}

#[test]
fn save_restore_delta_fork_and_verify_corruption() {
    let dir = temp_test_dir("roundtrip");
    let model_dir = dir.join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), b"{\"num_hidden_layers\":2}").unwrap();

    let geom = KvGeometry::native(2, 2, 4, KvCacheDtype::Bf16);
    let cfg = DiskCkptConfig {
        dir: dir.join("ckpts"),
        max_slots: 2,
        min_tokens: 4,
        restore_threads: 5,
        verify_restore: true,
        allow_sibling_models: false,
    };
    let mgr = DiskCkptManager::new(
        cfg,
        &model_dir,
        geom,
        RopeFingerprintInput::from_theta_f32_bits(10000.0f32.to_bits()),
        chatml_markers(),
    );

    let kv = MemKv::new(geom, 64);
    kv.fill_pattern(0, 16, 17);
    let state = MemState {
        bytes: vec![1, 2, 3, 4, 5],
        hidden_len: 16,
    };
    let ids: Vec<u32> = (10..26).collect();
    let slot0 = mgr.save_full(&kv, &state, &ids, Some(99), &[]).expect("save_full");

    // Delta append [16..24)
    kv.fill_pattern(16, 24, 17);
    let state2 = MemState {
        bytes: vec![9, 8, 7, 6, 5],
        hidden_len: 24,
    };
    assert!(mgr.save_delta(slot0, 16, &kv, &state2, &(26..34).collect::<Vec<_>>(), Some(123)));

    // Multi-threaded restore into fresh buffers
    let kv_out = MemKv::new(geom, 64);
    let mut st_out = MemState {
        bytes: vec![0; 5],
        hidden_len: -1,
    };
    let outcome = mgr.restore(slot0, &kv_out, &mut st_out).expect("restore");
    assert_eq!(outcome.reused_tokens, 24);
    assert_eq!(outcome.next_tok, Some(123));
    assert!(outcome.verified);
    assert_eq!(st_out.bytes, state2.bytes);

    let mut buf_a = Vec::new();
    let mut buf_b = Vec::new();
    assert!(DiskCkptManager::gather_records(&geom, &kv, 0, 24, &mut buf_a));
    assert!(DiskCkptManager::gather_records(&geom, &kv_out, 0, 24, &mut buf_b));
    assert_eq!(buf_a, buf_b);

    // verify_restore catches silent write corruption
    kv_out.corrupt_on_write.store(true, Ordering::Relaxed);
    let err = mgr.restore(slot0, &kv_out, &mut st_out).unwrap_err();
    assert!(err.contains("CRC"), "unexpected err: {err}");

    // Fork [0..12): placeholder is skipped by find_best_prefix until delta-committed
    let fork_id = mgr.fork_from(slot0, 12).expect("fork_from");
    let query: Vec<u32> = (10..22).collect();
    assert!(mgr.find_best_prefix(&query, &[]).is_none());
    kv.fill_pattern(12, 18, 41);
    let fork_state = MemState {
        bytes: vec![4, 4, 4, 4, 4],
        hidden_len: 18,
    };
    assert!(mgr.save_delta(fork_id, 12, &kv, &fork_state, &(22..28).collect::<Vec<_>>(), None));
    let mut full_fork_query: Vec<u32> = (10..22).collect();
    full_fork_query.extend(22..28);
    assert_eq!(mgr.find_best_prefix(&full_fork_query, &[]), Some((fork_id, 18)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn schedule_persist_overwrites_active_chat_in_place_and_evicts() {
    let dir = temp_test_dir("inplace");
    let model_dir = dir.join("model");
    fs::create_dir_all(&model_dir).unwrap();
    fs::write(model_dir.join("config.json"), b"{}").unwrap();

    let geom = KvGeometry::native(2, 1, 4, KvCacheDtype::Fp16);
    let cfg = DiskCkptConfig {
        dir: dir.join("ckpts"),
        max_slots: 2,
        min_tokens: 4,
        restore_threads: 3,
        verify_restore: true,
        allow_sibling_models: false,
    };
    let mgr = DiskCkptManager::new(
        cfg,
        &model_dir,
        geom,
        RopeFingerprintInput::from_theta_f32_bits(10000.0f32.to_bits()),
        chatml_markers(),
    );
    mgr.start_worker();

    let kv = MemKv::new(geom, 64);
    kv.fill_pattern(0, 20, 5);
    let st = NoExtraState;

    // Turn 1 of chat A
    let chat_a_t1 = vec![1000, 10, 11, 12, 1001, 50, 51];
    let slot_a = mgr.schedule_persist(None, &kv, &st, &chat_a_t1, Some(52), &[]).unwrap();
    mgr.flush();
    assert_eq!(mgr.slot_count(), 1);

    // Turn 2 of chat A (appends -> overwrites same slot in place)
    let chat_a_t2 = vec![1000, 10, 11, 12, 1001, 50, 51, 52, 53];
    let slot_a2 = mgr.schedule_persist(Some(slot_a), &kv, &st, &chat_a_t2, Some(54), &[]).unwrap();
    mgr.flush();
    assert_eq!(slot_a, slot_a2);
    assert_eq!(mgr.slot_count(), 1);

    // Regenerated/edited branch of chat A (shortened -> still overwrites same slot in place)
    let chat_a_edit = vec![1000, 10, 11, 12, 1001, 99];
    let slot_a3 = mgr.schedule_persist(Some(slot_a), &kv, &st, &chat_a_edit, None, &[]).unwrap();
    mgr.flush();
    assert_eq!(slot_a, slot_a3);
    assert_eq!(mgr.slot_count(), 1);
    assert_eq!(mgr.committed_ids_of(slot_a).unwrap(), chat_a_edit);

    // Add chat B and chat C -> LRU evicts down to max_slots = 2
    let chat_b = vec![1000, 20, 21, 22, 1001, 60];
    let chat_c = vec![1000, 30, 31, 32, 1001, 70];
    let _sb = mgr.schedule_persist(None, &kv, &st, &chat_b, None, &[]).unwrap();
    let _sc = mgr.schedule_persist(None, &kv, &st, &chat_c, None, &[]).unwrap();
    mgr.flush();
    assert_eq!(mgr.slot_count(), 2);

    // Re-scan restores exactly the 2 surviving slots
    mgr.scan();
    assert_eq!(mgr.slot_count(), 2);

    mgr.stop_worker();
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn default_ckpt_dir_is_non_empty() {
    assert!(!default_ckpt_dir().as_os_str().is_empty());
}

#[test]
fn sibling_model_sharing_opt_in_and_strict_isolation() {
    let base = std::path::PathBuf::from(format!(
        "/dev/shm/bitlock_ephemeral_qwen4impl/qwen4impl-3/ckpt_sibling_{}",
        std::process::id()
    ));
    let model_a = base.join("model_a");
    let model_b = base.join("model_b");
    let ckpt_dir = base.join("ckpts");
    fs::create_dir_all(&model_a).unwrap();
    fs::create_dir_all(&model_b).unwrap();
    fs::create_dir_all(&ckpt_dir).unwrap();

    // Identical tokenizer/generation config, different config.json / weight index.
    fs::write(model_a.join("generation_config.json"), b"{\"eos\":248044}").unwrap();
    fs::write(model_b.join("generation_config.json"), b"{\"eos\":248044}").unwrap();
    fs::write(model_a.join("tokenizer_config.json"), b"{\"vocab\":248320}").unwrap();
    fs::write(model_b.join("tokenizer_config.json"), b"{\"vocab\":248320}").unwrap();
    fs::write(model_a.join("config.json"), b"{\"variant\":\"base\"}").unwrap();
    fs::write(model_b.join("config.json"), b"{\"variant\":\"abliterated\"}").unwrap();

    let geom = KvGeometry {
        kv_dtype: KvCacheDtype::Bf16,
        num_layers: 12,
        num_kv_heads: 2,
        head_dim: 256,
        k_scale_bytes_per_tok_layer: 0,
        v_scale_bytes_per_tok_layer: 0,
    };
    let rope = RopeFingerprintInput::from_theta_f32_bits(10_000_000.0f32.to_bits());
    let markers = TurnMarkers::default();

    // Default strict isolation MUST reject sibling model hashes.
    let strict_a = DiskCkptManager::new(
        DiskCkptConfig {
            dir: ckpt_dir.clone(),
            allow_sibling_models: false,
            ..DiskCkptConfig::default()
        },
        &model_a,
        geom,
        rope,
        markers.clone(),
    );
    let strict_b = DiskCkptManager::new(
        DiskCkptConfig {
            dir: ckpt_dir.clone(),
            allow_sibling_models: false,
            ..DiskCkptConfig::default()
        },
        &model_b,
        geom,
        rope,
        markers.clone(),
    );
    assert_ne!(strict_a.model_hash(), strict_b.model_hash());

    // Opt-in sibling mode shares matching tokenizer + generation config hash.
    let sib_a = DiskCkptManager::new(
        DiskCkptConfig {
            dir: ckpt_dir.clone(),
            allow_sibling_models: true,
            ..DiskCkptConfig::default()
        },
        &model_a,
        geom,
        rope,
        markers.clone(),
    );
    let sib_b = DiskCkptManager::new(
        DiskCkptConfig {
            dir: ckpt_dir,
            allow_sibling_models: true,
            ..DiskCkptConfig::default()
        },
        &model_b,
        geom,
        rope,
        markers,
    );
    assert_eq!(sib_a.model_hash(), sib_b.model_hash());
    // Different RoPE hash must still differ.
    let rope_other = RopeFingerprintInput::from_theta_f32_bits(1_000_000.0f32.to_bits());
    assert_ne!(
        BitlockKvCkptHeader::fingerprint_rope(&rope),
        BitlockKvCkptHeader::fingerprint_rope(&rope_other)
    );
    let _ = fs::remove_dir_all(&base);
}
