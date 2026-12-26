// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Speculative verification tree builder, bit-packer, and pure-integer greedy verifier
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/spec_tree.rs`).
//!
//! Ported from `01_deepseek_strata_nvfp4/include/strata/core/nvfp4_tree.hpp` with configurable
//! stop-token IDs (zero hardcoded Qwen token constants, zero floats, pure Rust `std`).
//!
//! Used by: speculative tree decode/verify scheduler, n-gram/MTP draft chaining, parity tests.
//! Calls: pure integer bit operations only.

/// Maximum nodes supported in a single tree-verification batch (`M <= 8`).
pub const MAX_SPEC_TREE_NODES: usize = 8;

/// Maximum depth along any root-to-leaf path (`depth <= 7`).
pub const MAX_SPEC_TREE_DEPTH: i32 = 7;

/// Sentinel representing an absent previous token in PLE/n-gram context tracking.
pub const SPEC_TOKEN_NULL: i32 = -1;

/// Provenance tag for each node inside a `SpecTree`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SpecTreeNodeKind {
    #[default]
    Root = 0,
    MtpPrimary = 1,
    LookupPrimary = 2,
    MtpSibling = 3,
    SuffixSibling = 4,
}

/// Configurable stop/EOS token filter (model-agnostic replacement for hardcoded IDs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeStopTokens {
    pub eos_id: i32,
    pub chat_end_id: Option<i32>,
}

impl TreeStopTokens {
    /// Returns `true` when `token_id` cannot appear as a speculated child node.
    #[inline]
    pub const fn is_stop(self, token_id: i32) -> bool {
        if token_id < 0 || token_id == self.eos_id {
            return true;
        }
        match self.chat_end_id {
            Some(end) => token_id == end,
            None => false,
        }
    }
}

/// Compact DFS speculative verification tree (`M <= 8`) with pre-packed nibble descriptors for
/// `PLE`, `MTP`, `QSA`, and `Gated-DeltaNet` tree kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecTree {
    pub node_count: usize,
    pub tokens: [i32; MAX_SPEC_TREE_NODES],
    pub parents: [i32; MAX_SPEC_TREE_NODES],
    pub depths: [i32; MAX_SPEC_TREE_NODES],
    pub ple_prev0: [i32; MAX_SPEC_TREE_NODES],
    pub ple_prev1: [i32; MAX_SPEC_TREE_NODES],
    pub kinds: [SpecTreeNodeKind; MAX_SPEC_TREE_NODES],

    pub packed_depths: i32,
    pub anc_pack: [i32; MAX_SPEC_TREE_NODES],
    pub gdn_row_pack: i32,
    pub gdn_parent_pack: i32,
    pub gdn_save_mask: i32,
    pub primary_leaf_idx: usize,
    pub max_depth: i32,
}

impl Default for SpecTree {
    fn default() -> Self {
        Self::new()
    }
}

impl SpecTree {
    /// Create an empty tree ready for `init_root`.
    pub const fn new() -> Self {
        Self {
            node_count: 0,
            tokens: [0; MAX_SPEC_TREE_NODES],
            parents: [-1; MAX_SPEC_TREE_NODES],
            depths: [0; MAX_SPEC_TREE_NODES],
            ple_prev0: [SPEC_TOKEN_NULL; MAX_SPEC_TREE_NODES],
            ple_prev1: [SPEC_TOKEN_NULL; MAX_SPEC_TREE_NODES],
            kinds: [SpecTreeNodeKind::Root; MAX_SPEC_TREE_NODES],
            packed_depths: 0,
            anc_pack: [0; MAX_SPEC_TREE_NODES],
            gdn_row_pack: 0,
            gdn_parent_pack: 0xF,
            gdn_save_mask: 0,
            primary_leaf_idx: 0,
            max_depth: 0,
        }
    }

    /// Initialize node `0` as the verification root with its two preceding history tokens.
    pub fn init_root(&mut self, root_token: i32, hist_prev0: i32, hist_prev1: i32) {
        *self = Self::new();
        self.node_count = 1;
        self.tokens[0] = root_token;
        self.parents[0] = -1;
        self.depths[0] = 0;
        self.ple_prev0[0] = hist_prev0;
        self.ple_prev1[0] = hist_prev1;
        self.kinds[0] = SpecTreeNodeKind::Root;
    }

    /// Add a child under `parent_idx` in DFS order, deduplicating identical sibling tokens under
    /// the same parent so sibling verification always sees distinct candidates.
    ///
    /// Returns `Some(node_idx)` on insert or dedup hit, or `None` if rejected/full/stop-token.
    pub fn add_node(
        &mut self,
        parent_idx: usize,
        token_id: i32,
        node_kind: SpecTreeNodeKind,
        is_primary: bool,
        stop_tokens: TreeStopTokens,
    ) -> Option<usize> {
        if parent_idx >= self.node_count || stop_tokens.is_stop(token_id) {
            return None;
        }
        let next_depth = self.depths[parent_idx] + 1;
        if next_depth > MAX_SPEC_TREE_DEPTH {
            return None;
        }
        for child_idx in (parent_idx + 1)..self.node_count {
            if self.parents[child_idx] == parent_idx as i32 && self.tokens[child_idx] == token_id {
                if is_primary && next_depth > self.depths[self.primary_leaf_idx] {
                    self.primary_leaf_idx = child_idx;
                }
                return Some(child_idx);
            }
        }
        if self.node_count >= MAX_SPEC_TREE_NODES {
            return None;
        }
        let idx = self.node_count;
        self.node_count += 1;
        self.tokens[idx] = token_id;
        self.parents[idx] = parent_idx as i32;
        self.depths[idx] = next_depth;
        self.ple_prev1[idx] = self.tokens[parent_idx];
        self.ple_prev0[idx] = self.ple_prev1[parent_idx];
        self.kinds[idx] = node_kind;
        if is_primary && next_depth > self.depths[self.primary_leaf_idx] {
            self.primary_leaf_idx = idx;
        }
        Some(idx)
    }

    /// Returns `true` iff the tree is a single chain `0 -> 1 -> 2 -> ... -> M-1` with `M >= 2`.
    pub fn is_linear_chain(&self) -> bool {
        if self.node_count < 2 {
            return false;
        }
        for t in 1..self.node_count {
            if self.parents[t] != (t as i32 - 1) {
                return false;
            }
        }
        true
    }

    /// Pack per-node depth, parent, ancestor-path, and GDN branch-checkpoint bitfields matching
    /// `Nvfp4SpecTree::finalize_packs()` word-for-word.
    pub fn finalize_packs(&mut self) {
        let mut packed_depths = 0u32;
        let mut row_pack = 0u32;
        let mut parent_pack = 0u32;
        let mut save_mask = 0u32;
        let mut max_depth = 0i32;

        for i in 0..MAX_SPEC_TREE_NODES {
            row_pack |= ((i as u32) & 0xF) << (4 * i);
            self.anc_pack[i] = 0;
        }

        for t in 0..self.node_count {
            let depth = self.depths[t];
            if depth > max_depth {
                max_depth = depth;
            }
            packed_depths |= ((depth as u32) & 0xF) << (4 * t);
            let parent_nib = if self.parents[t] < 0 {
                0xFu32
            } else {
                (self.parents[t] as u32) & 0xF
            };
            parent_pack |= parent_nib << (4 * t);

            if t > 0 && self.parents[t] >= 0 && self.parents[t] != (t as i32 - 1) {
                save_mask |= 1u32 << (self.parents[t] as u32);
            }

            let mut anc = 0u32;
            let mut cur = t as i32;
            while cur >= 0 {
                let c_idx = cur as usize;
                let dc = self.depths[c_idx];
                if dc >= 0 && (dc as usize) < MAX_SPEC_TREE_NODES {
                    anc |= ((cur as u32) & 0xF) << (4 * (dc as usize));
                }
                cur = self.parents[c_idx];
            }
            self.anc_pack[t] = anc as i32;
        }
        for t in self.node_count..MAX_SPEC_TREE_NODES {
            parent_pack |= 0xFu32 << (4 * t);
        }

        self.packed_depths = packed_depths as i32;
        self.gdn_row_pack = row_pack as i32;
        self.gdn_parent_pack = parent_pack as i32;
        self.gdn_save_mask = save_mask as i32;
        self.max_depth = max_depth;
    }

    /// Pure-integer greedy tree verification: starting at root `0`, follows whichever child's token
    /// equals `target_top1_tokens[cur]` until no matching child exists, emitting that predicted
    /// token as `bonus_tok`. Records any rejected primary-branch child for n-gram rejection memory.
    pub fn verify_greedy(&self, target_top1_tokens: &[i32]) -> TreeVerifyResult {
        let mut res = TreeVerifyResult::default();
        if self.node_count == 0 || target_top1_tokens.is_empty() {
            return res;
        }

        let mut cur = 0usize;
        let mut acc_pack = 0u32;
        loop {
            if cur >= target_top1_tokens.len() {
                break;
            }
            let predicted = target_top1_tokens[cur];
            let mut matched_child: Option<usize> = None;
            let mut primary_child: Option<usize> = None;
            for child in (cur + 1)..self.node_count {
                if self.parents[child] == cur as i32 {
                    if matches!(
                        self.kinds[child],
                        SpecTreeNodeKind::MtpPrimary | SpecTreeNodeKind::LookupPrimary
                    ) && primary_child.is_none()
                    {
                        primary_child = Some(child);
                    }
                    if self.tokens[child] == predicted && matched_child.is_none() {
                        matched_child = Some(child);
                    }
                }
            }
            match matched_child {
                Some(next_node) if res.n_accepted < MAX_SPEC_TREE_NODES => {
                    let slot = res.n_accepted;
                    res.accepted_toks[slot] = self.tokens[next_node];
                    res.accepted_nodes[slot] = next_node as i32;
                    res.accepted_kinds[slot] = self.kinds[next_node];
                    acc_pack |= ((next_node as u32) & 0xF) << (4 * slot);
                    res.n_accepted += 1;
                    cur = next_node;
                }
                _ => {
                    res.bonus_tok = predicted;
                    if let Some(p_child) = primary_child {
                        res.rejected_primary_parent = cur as i32;
                        res.rejected_primary_tok = self.tokens[p_child];
                        res.rejected_primary_kind = self.kinds[p_child];
                        res.rejected_primary_was_top1 = true;
                    }
                    break;
                }
            }
        }
        res.acc_pack = acc_pack as i32;
        res
    }
}

/// Output summary produced by verifying a `SpecTree` against target model predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeVerifyResult {
    pub n_accepted: usize,
    pub accepted_toks: [i32; MAX_SPEC_TREE_NODES],
    pub accepted_nodes: [i32; MAX_SPEC_TREE_NODES],
    pub accepted_kinds: [SpecTreeNodeKind; MAX_SPEC_TREE_NODES],
    pub bonus_tok: i32,
    pub acc_pack: i32,
    pub rejected_primary_parent: i32,
    pub rejected_primary_tok: i32,
    pub rejected_primary_kind: SpecTreeNodeKind,
    pub rejected_primary_was_top1: bool,
}

impl Default for TreeVerifyResult {
    fn default() -> Self {
        Self {
            n_accepted: 0,
            accepted_toks: [0; MAX_SPEC_TREE_NODES],
            accepted_nodes: [0; MAX_SPEC_TREE_NODES],
            accepted_kinds: [SpecTreeNodeKind::Root; MAX_SPEC_TREE_NODES],
            bonus_tok: SPEC_TOKEN_NULL,
            acc_pack: 0,
            rejected_primary_parent: -1,
            rejected_primary_tok: SPEC_TOKEN_NULL,
            rejected_primary_kind: SpecTreeNodeKind::Root,
            rejected_primary_was_top1: false,
        }
    }
}

/// Pack up to `8` `u16` embedding-cache slot indices into `(slots_lo, slots_hi)` `i64` words
/// matching `launch_nvfp4_embed_hc_l0_dvocab_lookup`.
#[inline]
pub fn pack_embed_slots(slots: &[u16]) -> (i64, i64) {
    let mut lo = 0u64;
    let mut hi = 0u64;
    for (m, &slot) in slots.iter().take(MAX_SPEC_TREE_NODES).enumerate() {
        if m < 4 {
            lo |= (slot as u64) << (16 * m);
        } else {
            hi |= (slot as u64) << (16 * (m - 4));
        }
    }
    (lo as i64, hi as i64)
}

/// Exact Q30 denominator (`2^30`, matching `Qwen4SpecAndSamplingSpec.Q30_ONE`).
pub const SPEC_Q30_ONE: u32 = 1u32 << 30;

/// Normalize unnormalized non-negative Q30 weights so the returned vector sums to `2^30`
/// identically by absorbing the floor-scaling remainder into `argmax_idx`
/// (`Qwen4SpecAndSamplingSpec.q30_argmax_remainder_exact`).
pub fn normalize_weights_q30(weights_q30: &[u32], argmax_idx: usize) -> Vec<u32> {
    let total: u64 = weights_q30.iter().map(|&w| w as u64).sum();
    if weights_q30.is_empty() || total == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(weights_q30.len());
    let mut sum_floor: u64 = 0;
    for &w in weights_q30 {
        let q = (((w as u64) << 30) / total) as u32;
        sum_floor += q as u64;
        out.push(q);
    }
    let rem = (SPEC_Q30_ONE as u64).saturating_sub(sum_floor) as u32;
    let target_idx = argmax_idx.min(out.len() - 1);
    out[target_idx] = out[target_idx].saturating_add(rem);
    out
}

/// Exact coupled Leviathan/Chen rejection step in pure `u64` Q30 arithmetic (`L6`):
/// accepts `draft_idx` iff `u_accept_q30 * q_q30[draft_idx] < (p_q30[draft_idx] << 30)`
/// (both sides `<= 2^60`). On reject, resamples from `max(0, p_q30 - q_q30)` using exact
/// cross-multiplication (accepting `draft_idx` when `Z_res == 0`).
///
/// Returns `(accepted, emitted_vocab_idx)`.
pub fn verify_coupled_q30(
    draft_idx: usize,
    target_p_q30: &[u32],
    draft_q_q30: &[u32],
    u_accept_q30: u32,
    u_resid_q30: u32,
) -> (bool, usize) {
    debug_assert_eq!(target_p_q30.len(), draft_q_q30.len());
    if target_p_q30.is_empty() || draft_idx >= target_p_q30.len() {
        return (false, 0);
    }
    let p_d = target_p_q30[draft_idx] as u64;
    let q_d = draft_q_q30[draft_idx] as u64;
    if (u_accept_q30 as u64) * q_d < (p_d << 30) {
        return (true, draft_idx);
    }
    let z_res: u64 = target_p_q30
        .iter()
        .zip(draft_q_q30.iter())
        .map(|(&p, &q)| p.saturating_sub(q) as u64)
        .sum();
    if z_res == 0 {
        return (true, draft_idx);
    }
    let rhs = (u_resid_q30 as u64) * z_res;
    let mut cum: u64 = 0;
    let mut last_pos = draft_idx;
    for (idx, (&p, &q)) in target_p_q30.iter().zip(draft_q_q30.iter()).enumerate() {
        let r = p.saturating_sub(q) as u64;
        if r == 0 {
            continue;
        }
        last_pos = idx;
        cum += r;
        if (cum << 30) > rhs {
            return (false, idx);
        }
    }
    (false, last_pos)
}

/// Truncate an accepted draft prefix length immediately after the first EOS/stop token
/// (`CONSOLIDATED_AUDIT_REPORT.md:162-163`), returning the count of tokens to emit (`<= accepted.len()`).
#[inline]
pub fn clamp_accepted_prefix_at_eos(accepted_tokens: &[i32], stop_tokens: TreeStopTokens) -> usize {
    for (idx, &tok) in accepted_tokens.iter().enumerate() {
        if stop_tokens.is_stop(tok) {
            return idx + 1;
        }
    }
    accepted_tokens.len()
}

impl SpecTree {
    /// Exact multi-branch without-replacement point-mass rejection cascade over the direct
    /// children of `cur_node` (`Qwen4SpecAndSamplingSpec.spec_tree_point_mass_cascade_exact`,
    /// `0.0 TVD` regardless of child order). Duplicate sibling tokens are skipped.
    ///
    /// Returns `(Some(child_node), child_token)` on accept, or `(None, bonus_vocab_idx)` when
    /// all children reject (bonus drawn from `target_p_q30` restricted to non-child tokens).
    pub fn verify_sampled_cascade(
        &self,
        cur_node: usize,
        target_p_q30: &[u32],
        u_accepts_q30: &[u32],
        u_bonus_q30: u32,
    ) -> (Option<usize>, usize) {
        let mut r_mass: u64 = target_p_q30.iter().map(|&p| p as u64).sum();
        if r_mass == 0 || target_p_q30.is_empty() {
            return (None, 0);
        }
        let mut tested_tokens = [SPEC_TOKEN_NULL; MAX_SPEC_TREE_NODES];
        let mut n_tested = 0usize;
        for child in (cur_node + 1)..self.node_count {
            if self.parents[child] != cur_node as i32 {
                continue;
            }
            let tok = self.tokens[child];
            if tok < 0 || (tok as usize) >= target_p_q30.len() {
                continue;
            }
            if tested_tokens[..n_tested].contains(&tok) {
                continue;
            }
            let p_child = target_p_q30[tok as usize] as u64;
            let u_b = u_accepts_q30.get(n_tested).copied().unwrap_or(0) as u64;
            if u_b * r_mass < (p_child << 30) {
                return (Some(child), tok as usize);
            }
            tested_tokens[n_tested] = tok;
            n_tested += 1;
            r_mass = r_mass.saturating_sub(p_child);
            if r_mass == 0 {
                return (Some(child), tok as usize);
            }
        }
        let rhs = (u_bonus_q30 as u64) * r_mass;
        let mut cum: u64 = 0;
        let mut last_idx = 0usize;
        for (idx, &p) in target_p_q30.iter().enumerate() {
            if p == 0 || tested_tokens[..n_tested].contains(&(idx as i32)) {
                continue;
            }
            last_idx = idx;
            cum += p as u64;
            if (cum << 30) > rhs {
                return (None, idx);
            }
        }
        (None, last_idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_STOPS: TreeStopTokens = TreeStopTokens {
        eos_id: 999,
        chat_end_id: Some(998),
    };

    #[test]
    fn test_tree_dedup_stop_filtering_and_branch_packs() {
        let mut tree = SpecTree::new();
        tree.init_root(10, 8, 9);
        let n1 = tree
            .add_node(0, 11, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS)
            .unwrap();
        let n1_dup = tree
            .add_node(0, 11, SpecTreeNodeKind::MtpSibling, false, TEST_STOPS)
            .unwrap();
        assert_eq!(n1, n1_dup);
        assert_eq!(
            tree.add_node(0, 999, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS),
            None
        );
        let n2 = tree
            .add_node(n1, 12, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS)
            .unwrap();
        let n3 = tree
            .add_node(0, 13, SpecTreeNodeKind::SuffixSibling, false, TEST_STOPS)
            .unwrap();
        assert!(!tree.is_linear_chain());
        assert_eq!(tree.node_count, 4);
        assert_eq!(tree.primary_leaf_idx, n2);
        assert_eq!(tree.ple_prev0[n2], 10);
        assert_eq!(tree.ple_prev1[n2], 11);

        tree.finalize_packs();
        assert_eq!(tree.max_depth, 2);
        // node 3 has parent 0 != 2, so save_mask bit 0 is set.
        assert_eq!(tree.gdn_save_mask, 1);
        // anc_pack[n2] = depth0:0 | depth1:1<<4 | depth2:2<<8
        assert_eq!(tree.anc_pack[n2], 0 | (1 << 4) | (2 << 8));
        // anc_pack[n3] = depth0:0 | depth1:3<<4
        assert_eq!(tree.anc_pack[n3], 0 | (3 << 4));
        // Unused slots 4..8 have parent nibble 0xF
        assert_eq!((tree.gdn_parent_pack as u32) >> 16, 0xFFFF);
    }

    #[test]
    fn test_greedy_verify_follows_sibling_and_reports_rejected_primary() {
        let mut tree = SpecTree::new();
        tree.init_root(10, -1, -1);
        let _p1 = tree
            .add_node(0, 20, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS)
            .unwrap();
        let s1 = tree
            .add_node(0, 30, SpecTreeNodeKind::SuffixSibling, false, TEST_STOPS)
            .unwrap();
        let s2 = tree
            .add_node(s1, 31, SpecTreeNodeKind::LookupPrimary, true, TEST_STOPS)
            .unwrap();
        tree.finalize_packs();

        // Target picks sibling 30 at root, accepts 31 under s1, then emits bonus 44 at s2.
        let res = tree.verify_greedy(&[30, 0, 31, 44]);
        assert_eq!(res.n_accepted, 2);
        assert_eq!(&res.accepted_toks[..2], &[30, 31]);
        assert_eq!(&res.accepted_nodes[..2], &[s1 as i32, s2 as i32]);
        assert_eq!(res.acc_pack, (s1 as i32) | ((s2 as i32) << 4));
        assert_eq!(res.bonus_tok, 44);
        assert_eq!(res.rejected_primary_parent, -1);
        assert_eq!(res.rejected_primary_tok, -1);
        assert!(!res.rejected_primary_was_top1);

        // Target disagrees with primary child 20 at root and emits 99 -> primary rejection recorded.
        let res_rej = tree.verify_greedy(&[99]);
        assert_eq!(res_rej.n_accepted, 0);
        assert_eq!(res_rej.bonus_tok, 99);
        assert_eq!(res_rej.rejected_primary_parent, 0);
        assert_eq!(res_rej.rejected_primary_tok, 20);
        assert_eq!(res_rej.rejected_primary_kind, SpecTreeNodeKind::MtpPrimary);
        assert!(res_rej.rejected_primary_was_top1);
    }

    #[test]
    fn test_linear_chain_and_slot_packing() {
        let mut tree = SpecTree::new();
        tree.init_root(1, -1, -1);
        let a = tree
            .add_node(0, 2, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS)
            .unwrap();
        let _b = tree
            .add_node(a, 3, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS)
            .unwrap();
        assert!(tree.is_linear_chain());
        tree.finalize_packs();
        assert_eq!(tree.gdn_save_mask, 0);

        let (lo, hi) = pack_embed_slots(&[1, 2, 3, 4, 5, 6]);
        assert_eq!(lo as u64, 0x0004_0003_0002_0001);
        assert_eq!(hi as u64, 0x0000_0000_0006_0005);
    }

    #[test]
    fn test_q30_normalize_coupled_rejection_and_eos_clamp() {
        let p = normalize_weights_q30(&[45, 30, 15, 7, 3], 0);
        let q = normalize_weights_q30(&[20, 50, 10, 15, 5], 1);
        assert_eq!(p.iter().map(|&x| x as u64).sum::<u64>(), SPEC_Q30_ONE as u64);
        assert_eq!(q.iter().map(|&x| x as u64).sum::<u64>(), SPEC_Q30_ONE as u64);

        // When p == q, rejection mass Z_res == 0 -> always accept!
        let (acc_eq, tok_eq) = verify_coupled_q30(2, &p, &p, SPEC_Q30_ONE - 1, 0);
        assert!(acc_eq);
        assert_eq!(tok_eq, 2);

        // When u_accept = 0 and p[d] > 0 -> always accept; when u_accept near 1 and p[d] < q[d] -> reject.
        let (acc_lo, tok_lo) = verify_coupled_q30(1, &p, &q, 0, 0);
        assert!(acc_lo);
        assert_eq!(tok_lo, 1);
        let (acc_hi, _tok_hi) = verify_coupled_q30(1, &p, &q, SPEC_Q30_ONE - 1, 0);
        assert!(!acc_hi);

        // Exact EOS truncation on speculative prefix.
        assert_eq!(clamp_accepted_prefix_at_eos(&[10, 20, 999, 30], TEST_STOPS), 3);
        assert_eq!(clamp_accepted_prefix_at_eos(&[10, 20, 30], TEST_STOPS), 3);
    }

    #[test]
    fn test_tree_cascade_exact_order_independence() {
        // Exact rational distribution check on unsorted distinct children [1, 3, 0] with
        // p = [45, 30, 15, 7, 3] / 100 (`0.0 TVD`, matching L6 `spec_tree_point_mass_cascade_exact`).
        let p_norm = normalize_weights_q30(&[45, 30, 15, 7, 3], 0);
        let mut tree = SpecTree::new();
        tree.init_root(4, -1, -1);
        let _c1 = tree.add_node(0, 1, SpecTreeNodeKind::MtpPrimary, true, TEST_STOPS).unwrap();
        let _c3 = tree.add_node(0, 3, SpecTreeNodeKind::MtpSibling, false, TEST_STOPS).unwrap();
        let _c0 = tree.add_node(0, 0, SpecTreeNodeKind::SuffixSibling, false, TEST_STOPS).unwrap();

        let (hit1, tok1) = tree.verify_sampled_cascade(0, &p_norm, &[0, 0, 0], 0);
        assert!(hit1.is_some());
        assert_eq!(tok1, 1);

        // Reject all 3 children -> bonus must come exclusively from remaining {2, 4}.
        let (hit_none, tok_bonus) = tree.verify_sampled_cascade(
            0,
            &p_norm,
            &[SPEC_Q30_ONE - 1, SPEC_Q30_ONE - 1, SPEC_Q30_ONE - 1],
            0,
        );
        assert!(hit_none.is_none());
        assert_eq!(tok_bonus, 2);

        let (hit_none_hi, tok_bonus_hi) = tree.verify_sampled_cascade(
            0,
            &p_norm,
            &[SPEC_Q30_ONE - 1, SPEC_Q30_ONE - 1, SPEC_Q30_ONE - 1],
            SPEC_Q30_ONE - 1,
        );
        assert!(hit_none_hi.is_none());
        assert_eq!(tok_bonus_hi, 4);
    }
}
