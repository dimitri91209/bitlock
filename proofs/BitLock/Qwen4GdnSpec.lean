/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.Qwen4GdnSpec
  ===============================
  Pure `Init`-only Lean `4.35.0` formal verification of Qwen3.8-Flash-Next (`qwen4_exp`)
  Gated DeltaNet (`linear_attention`) integer bounds, `uvec2` 64-bit addressing,
  column-partition bijection, and double-buffered `conv_state` rollback safety
  (`Core Rule 13`, slice **L1**, spec §4a & §8.4).

  Exported Primary Theorems:
    1. `gdn_wy_prep_sint8_k128_i32_exact`
    2. `qwen4_gdn_state_recurrence_and_chunk_sticky_bounds`

  Used by:
    - `gpu_vulkan/backbone/qwen4_gdn_common.glsl`
    - `gpu_vulkan/backbone/qwen4_gdn_fused_decode.comp`
    - `gpu_vulkan/backbone/qwen4_gdn_wy_prep.comp`
    - `gpu_vulkan/backbone/qwen4_gdn_scan_chunk16.comp`
    - `gpu_vulkan/backbone/qwen4_gdn_gated_rmsnorm.comp`

  Calls:
    - `BitLock.VulkanPortableRuntime` (`i64WindowLimit`,
      `StickyAccI64State`, `StickyAccI64Canonical`, `stickyAccI64MergeU64`,
      `stickyAccI64MergeU64_spec`, `uvec2ToU64`, `u64ToUVec2`)
-/

import BitLock.VulkanPortableRuntime

namespace BitLock.Qwen4GdnSpec

open BitLock.VulkanPortableRuntime

/-! ## Canonical `qwen4_exp` GDN Geometry Constants -/

def gdnNumLayers : Nat := 36
def gdnKeyHeads : Nat := 16
def gdnValueHeads : Nat := 48
def gdnGqaRatio : Nat := 3
def gdnHeadDim : Nat := 128
def gdnConvWidth : Nat := 4
def gdnConvHistory : Nat := 3
def gdnQkvChannels : Nat := 10240
def gdnZChannels : Nat := 6144
def gdnStridedInStride : Nat := 16480
def gdnChunkTokens : Nat := 16
def gdnLocalSizeX : Nat := 256
def gdnColsPerWg : Nat := 64
def core13LdsLimitBytes : Nat := 16384
def maxContext1M : Nat := 1048576

/-! ## Helper: Bounded Integer Dot-Product Sum & Double-Buffered Conv Ping-Pong -/

/-- Exact recursive integer dot product of two lists. -/
def intDotList : List (Int × Int) → Int
  | [] => 0
  | (a, b) :: rest => a * b + intDotList rest

/-- Triangle-inequality bound: if every term satisfies `|a| ≤ boundA` and `|b| ≤ boundB`,
    then `|intDotList pairs| ≤ pairs.length * boundA * boundB`. -/
theorem intDotList_natAbs_le (pairs : List (Int × Int)) (boundA boundB : Nat)
    (hBound : ∀ p ∈ pairs, p.1.natAbs ≤ boundA ∧ p.2.natAbs ≤ boundB) :
    (intDotList pairs).natAbs ≤ pairs.length * (boundA * boundB) := by
  induction pairs with
  | nil => simp [intDotList]
  | cons head tail ih =>
    have hHead := hBound head (List.Mem.head tail)
    have hTail : ∀ p ∈ tail, p.1.natAbs ≤ boundA ∧ p.2.natAbs ≤ boundB :=
      fun p hp => hBound p (List.Mem.tail head hp)
    have hTerm : (head.1 * head.2).natAbs ≤ boundA * boundB := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul hHead.1 hHead.2
    have hRest := ih hTail
    calc
      (intDotList (head :: tail)).natAbs
          = (head.1 * head.2 + intDotList tail).natAbs := rfl
      _ ≤ (head.1 * head.2).natAbs + (intDotList tail).natAbs := Int.natAbs_add_le _ _
      _ ≤ boundA * boundB + tail.length * (boundA * boundB) := Nat.add_le_add hTerm hRest
      _ = (tail.length + 1) * (boundA * boundB) := by
        rw [Nat.succ_mul, Nat.add_comm]
      _ = (head :: tail).length * (boundA * boundB) := by simp

/-- Exact double-buffered `conv_state` ping-pong index update matching `r9700:4767`:
    never swaps when `nAdv == 0`, preventing stale-history corruption on speculative reject. -/
def gdnConvNextPingPong (curIdx nAdv : Nat) : Nat :=
  if nAdv = 0 then curIdx % 2 else 1 - (curIdx % 2)

/-- Split `u32` (low, high) encoding of a 64-bit token-row element offset. -/
def uvec2EncodeOffset (tokIdx stride : Nat) : UVec2 :=
  u64ToUVec2 (BitVec.ofNat 64 (tokIdx * stride))

/-! ## Primary Theorem 1 (`L1a`): `gdn_wy_prep_sint8_k128_i32_exact` -/

/-- Proves that `gdn_wy_prep`'s `K = 128` `SINT8` Gram dot products (`G_kk`, `G_qk`) stay
    strictly below `2^21` for symmetric `[-127, 127]` inputs and strictly inside signed `i32`
    even for full `[-128, 127]` inputs, that `4`-tap `BF16` `causal_conv1d` and `D = 128`
    `gdn_gated_rmsnorm` sums stay strictly inside `62`-bit `StickyAccI64` (`i64WindowLimit`),
    and that the `16`-token chunked `WY` shared-memory footprint fits the `16,384 B`
    `Core13` cap (`14,336 B <= 16,384 B`). -/
theorem gdn_wy_prep_sint8_k128_i32_exact
    (gramPairs : List (Int × Int))
    (hGramLen : gramPairs.length ≤ gdnHeadDim)
    (hGramSym : ∀ p ∈ gramPairs, p.1.natAbs ≤ 127 ∧ p.2.natAbs ≤ 127)
    (gramFullI8 : List (Int × Int))
    (hFullLen : gramFullI8.length ≤ gdnHeadDim)
    (hFullI8 : ∀ p ∈ gramFullI8, p.1.natAbs ≤ 128 ∧ p.2.natAbs ≤ 127)
    (convTaps : List (Int × Int))
    (hConvLen : convTaps.length ≤ gdnConvWidth)
    (hConvBf16 : ∀ p ∈ convTaps, p.1.natAbs ≤ 255 ∧ p.2.natAbs ≤ 255)
    (normSquares : List (Int × Int))
    (hNormLen : normSquares.length ≤ gdnHeadDim)
    (hNormBf16 : ∀ p ∈ normSquares, p.1.natAbs ≤ 255 ∧ p.2.natAbs ≤ 255) :
    (intDotList gramPairs).natAbs ≤ 2064512 ∧
    (intDotList gramPairs).natAbs < 2 ^ 21 ∧
    (intDotList gramFullI8).natAbs ≤ 2080768 ∧
    (intDotList gramFullI8).natAbs < 2 ^ 31 ∧
    (intDotList convTaps).natAbs ≤ 260100 ∧
    (intDotList convTaps).natAbs < i64WindowLimit ∧
    (intDotList normSquares).natAbs ≤ 8323200 ∧
    (intDotList normSquares).natAbs < i64WindowLimit ∧
    3 * gdnChunkTokens * gdnHeadDim * 2 + 2 * gdnChunkTokens * gdnChunkTokens * 4 = 14336 ∧
    14336 ≤ core13LdsLimitBytes := by
  have hG1 : (intDotList gramPairs).natAbs ≤ 2064512 := by
    have h0 := intDotList_natAbs_le gramPairs 127 127 hGramSym
    have h1 : gramPairs.length * (127 * 127) ≤ gdnHeadDim * (127 * 127) :=
      Nat.mul_le_mul_right _ hGramLen
    unfold gdnHeadDim at h1; omega
  have hG2 : (intDotList gramPairs).natAbs < 2 ^ 21 := by omega
  have hF1 : (intDotList gramFullI8).natAbs ≤ 2080768 := by
    have h0 := intDotList_natAbs_le gramFullI8 128 127 hFullI8
    have h1 : gramFullI8.length * (128 * 127) ≤ gdnHeadDim * (128 * 127) :=
      Nat.mul_le_mul_right _ hFullLen
    unfold gdnHeadDim at h1; omega
  have hF2 : (intDotList gramFullI8).natAbs < 2 ^ 31 := by omega
  have hC1 : (intDotList convTaps).natAbs ≤ 260100 := by
    have h0 := intDotList_natAbs_le convTaps 255 255 hConvBf16
    have h1 : convTaps.length * (255 * 255) ≤ gdnConvWidth * (255 * 255) :=
      Nat.mul_le_mul_right _ hConvLen
    unfold gdnConvWidth at h1; omega
  have hC2 : (intDotList convTaps).natAbs < i64WindowLimit := by
    unfold i64WindowLimit; omega
  have hN1 : (intDotList normSquares).natAbs ≤ 8323200 := by
    have h0 := intDotList_natAbs_le normSquares 255 255 hNormBf16
    have h1 : normSquares.length * (255 * 255) ≤ gdnHeadDim * (255 * 255) :=
      Nat.mul_le_mul_right _ hNormLen
    unfold gdnHeadDim at h1; omega
  have hN2 : (intDotList normSquares).natAbs < i64WindowLimit := by
    unfold i64WindowLimit; omega
  exact ⟨hG1, hG2, hF1, hF2, hC1, hC2, hN1, hN2, by decide, by decide⟩

/-! ## Primary Theorem 2 (`L1b`): `qwen4_gdn_state_recurrence_and_chunk_sticky_bounds` -/

/-- Proves `qwen4_exp` GDN geometry & memory budgets, `grid = (Hv * 2, 1, 1)` column-partition
    bijection (`32` state elements per thread at `local_size_x = 256`), `uvec2` 64-bit offset
    safety beyond signed-`i32` wrap (`T = 209,716` for `10,240`; `T = 130,310` for `16,480`)
    up to `1M` tokens, exact double-buffered `conv_state` ping-pong rollback safety on
    `n_adv == 0`, and `StickyAccI64` merge canonicality/non-overflow reusing
    `VulkanPortableRuntime.stickyAccI64MergeU64_spec`. -/
theorem qwen4_gdn_state_recurrence_and_chunk_sticky_bounds
    (wgIdx : Nat) (hWg : wgIdx < gdnValueHeads * 2)
    (tokIdx : Nat) (hTok : tokIdx ≤ maxContext1M)
    (curIdx : Nat)
    (lhs rhs : StickyAccI64State)
    (hLhs : lhs.acc.natAbs < i64WindowLimit)
    (hRhs : rhs.acc.natAbs < i64WindowLimit) :
    -- 1. Head & strided-projection geometry
    gdnValueHeads = gdnKeyHeads * gdnGqaRatio ∧
    gdnQkvChannels = (gdnKeyHeads + gdnKeyHeads + gdnValueHeads) * gdnHeadDim ∧
    gdnStridedInStride = gdnQkvChannels + gdnZChannels + gdnValueHeads + gdnValueHeads ∧
    -- 2. Workgroup column-partition bijection (grid = Hv * 2, 64 cols/WG, 32 state/thread)
    (wgIdx / 2 < gdnValueHeads ∧ wgIdx % 2 < 2 ∧ (wgIdx / 2) * 2 + wgIdx % 2 = wgIdx) ∧
    (gdnColsPerWg * 2 = gdnHeadDim ∧ gdnColsPerWg * gdnHeadDim = gdnLocalSizeX * 32) ∧
    -- 3. Signed i32 overflow witnesses & exact uvec2 64-bit addressing up to 1M tokens
    (209715 * gdnQkvChannels < 2 ^ 31 ∧ 209716 * gdnQkvChannels ≥ 2 ^ 31) ∧
    (130308 * gdnStridedInStride < 2 ^ 31 ∧ 130309 * gdnStridedInStride ≥ 2 ^ 31) ∧
    (uvec2ToU64 (uvec2EncodeOffset tokIdx gdnQkvChannels)).toNat = tokIdx * gdnQkvChannels ∧
    (uvec2ToU64 (uvec2EncodeOffset tokIdx gdnStridedInStride)).toNat = tokIdx * gdnStridedInStride ∧
    -- 4. Double-buffered conv_state ping-pong rollback safety
    gdnConvNextPingPong curIdx 0 = curIdx % 2 ∧
    (∀ nAdv : Nat, nAdv > 0 →
      gdnConvNextPingPong curIdx nAdv = 1 - (curIdx % 2) ∧
      gdnConvNextPingPong curIdx nAdv ≠ curIdx % 2) ∧
    -- 5. Exact runtime state byte footprint (36L: 108 MiB FP32 S + 4.22 MiB db BF16 conv)
    gdnNumLayers * (gdnValueHeads * gdnHeadDim * gdnHeadDim * 4 +
      2 * gdnConvHistory * gdnQkvChannels * 2) = 117669888 ∧
    -- 6. StickyAccI64 merge canonicality & non-overflow (binding VulkanPortableRuntime)
    StickyAccI64Canonical (stickyAccI64MergeU64 lhs rhs) := by
  have hQkvLt : tokIdx * gdnQkvChannels < 2 ^ 64 := by
    unfold maxContext1M gdnQkvChannels at *; omega
  have hStrLt : tokIdx * gdnStridedInStride < 2 ^ 64 := by
    unfold maxContext1M gdnStridedInStride at *; omega
  have hEncQkv :
      (uvec2ToU64 (uvec2EncodeOffset tokIdx gdnQkvChannels)).toNat = tokIdx * gdnQkvChannels := by
    unfold uvec2EncodeOffset
    rw [uvec2_u64_bijection.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hQkvLt]
  have hEncStr :
      (uvec2ToU64 (uvec2EncodeOffset tokIdx gdnStridedInStride)).toNat =
        tokIdx * gdnStridedInStride := by
    unfold uvec2EncodeOffset
    rw [uvec2_u64_bijection.1, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hStrLt]
  have hMergeSpec := (stickyAccI64MergeU64_spec lhs rhs hLhs hRhs).1
  refine ⟨by decide, by decide, by decide, ?_, by decide, by decide, by decide,
    hEncQkv, hEncStr, ?_, ?_, by decide, hMergeSpec⟩
  · unfold gdnValueHeads at *; omega
  · simp [gdnConvNextPingPong]
  · intro nAdv hPos
    have hNe : nAdv ≠ 0 := Nat.ne_of_gt hPos
    refine ⟨by simp [gdnConvNextPingPong, hNe], ?_⟩
    simp only [gdnConvNextPingPong, hNe, ↓reduceIte]
    omega

end BitLock.Qwen4GdnSpec
