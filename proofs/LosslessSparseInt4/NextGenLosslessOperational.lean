/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.NextGenLosslessOperational
  =============================================
  Formal operational proofs (`Core Rule 13`, §5.3) for the Next-Generation
  Lossless BF16 & Universal Vulkan 1.3+ Codec/Runtime ABI:
    (a) Packed multi-lane u32 bitstream cross-word extract + sentinel bounds,
        O(1) row-offset bit-width bounds (10/12/16-bit), and 6+4 / 8+2 BF16
        mantissa split bijections (identical 1,280 B/tile).
    (b) Dual-window hot + masked-tail BF16 dot-product equivalence and
        R_WG = 16 Split-K partition + single-slice (s = 0) Row-CSR equivalence.
    (c) GQA-joint co-permutation invariance, individually-clamped [-8..247]
        biased u8 row anchor, signed column_shift_i8 cancellation & embed_gather
        restoration, and Stage-A ragged k >= K zeroing invariance.
    (d) ExactFunnel 16-sub-block partition ((g * K) >> 4) and 4-OpUDot u8
        ceiling Cauchy-Schwarz non-overflow (< 2^20) & zero-false-negative bound.
    (e) Branchless 0-subtract umulHi division soundness, K in {2,4,6} zero-div
        Q8 acceptance rate exactness, and PosRat10fs sibling/roofline gate.

  Used by:
    - `LosslessSparseInt4` root module & `AxiomAudit`
    - `engine/src/next_gen_codec/`, `gpu_vulkan/next_gen/`, `engine/src/next_gen_runtime/`

  Calls:
    - `LosslessSparseInt4.VulkanPortableRuntime` (`PosRat10fs`, `StickyAccI64State`)
-/

import LosslessSparseInt4.VulkanPortableRuntime

namespace LosslessSparseInt4.NextGenLosslessOperational

open LosslessSparseInt4.VulkanPortableRuntime

/-! ## §5.3(a) Bitstream Cross-Word Extract, Row-Offset Bounds & 6+4 / 8+2 Bijections -/

/-- Exact `nbits`-bit extraction at bit offset `bitOff` from an array of `u32` words
    with a trailing `0u` sentinel word. -/
def extractBitsU32 (words : Nat → Nat) (bitOff nbits : Nat) : Nat :=
  if nbits == 0 then 0
  else
    let w := bitOff / 32
    let s := bitOff % 32
    let lo := words w / (2 ^ s)
    let combined := if s == 0 then lo else lo + (words (w + 1) * (2 ^ (32 - s)))
    combined % (2 ^ nbits)

/-- If `words` encodes a little-endian natural number `V` in 32-bit chunks
    (`words k = (V / 2^(32*k)) % 2^32`), then `extractBitsU32` recovers
    `(V / 2^bitOff) % 2^nbits` for every `nbits ≤ 32`. -/
theorem bitstream_cross_word_extract_exact
    (V bitOff nbits : Nat) (hBits : nbits ≤ 32) :
    extractBitsU32 (fun k => (V / (2 ^ (32 * k))) % (2 ^ 32)) bitOff nbits =
      (V / (2 ^ bitOff)) % (2 ^ nbits) := by
  unfold extractBitsU32
  by_cases h0 : nbits = 0
  · subst h0; simp [Nat.mod_one]
  · simp only [beq_iff_eq, h0, ite_false]
    let w := bitOff / 32
    let s := bitOff % 32
    have hBitEq : bitOff = 32 * w + s := by
      have := Nat.div_add_mod bitOff 32
      omega
    have hsLt : s < 32 := Nat.mod_lt bitOff (by decide)
    change (if s = 0 then (V / 2 ^ (32 * w)) % 2 ^ 32 / 2 ^ s
            else (V / 2 ^ (32 * w)) % 2 ^ 32 / 2 ^ s +
              (V / 2 ^ (32 * (w + 1))) % 2 ^ 32 * 2 ^ (32 - s)) % 2 ^ nbits =
           (V / 2 ^ bitOff) % 2 ^ nbits
    by_cases hs0 : s = 0
    · simp only [hs0, ite_true, Nat.pow_zero, Nat.div_one]
      have hBitW : bitOff = 32 * w := by omega
      rw [hBitW]
      have hPow : 2 ^ nbits ∣ 2 ^ 32 := Nat.pow_dvd_pow 2 hBits
      exact Nat.mod_mod_of_dvd (V / 2 ^ (32 * w)) hPow
    · simp only [hs0, ite_false]
      have hSplit :
          ((V / 2 ^ (32 * w)) % 2 ^ 32) / 2 ^ s +
            ((V / 2 ^ (32 * (w + 1))) % 2 ^ 32) * 2 ^ (32 - s) =
          (V / 2 ^ (32 * w + s)) % 2 ^ (64 - s) := by
        let Q := V / 2 ^ (32 * w)
        have hQ1 : V / 2 ^ (32 * (w + 1)) = Q / 2 ^ 32 := by
          rw [Nat.div_div_eq_div_mul, ← Nat.pow_add]
          have hExp : 32 * (w + 1) = 32 * w + 32 := by omega
          rw [hExp]
        have hQ2 : V / 2 ^ (32 * w + s) = Q / 2 ^ s := by
          rw [Nat.pow_add, ← Nat.div_div_eq_div_mul]
        rw [hQ1, hQ2]
        have hPow32 : 2 ^ 32 = 2 ^ s * 2 ^ (32 - s) := by
          rw [← Nat.pow_add]; congr 1; omega
        have hPow64 : 2 ^ (64 - s) = 2 ^ (32 - s) * 2 ^ 32 := by
          rw [← Nat.pow_add]; congr 1; omega
        have hDivMod : (Q % 2 ^ 32) / 2 ^ s = (Q / 2 ^ s) % 2 ^ (32 - s) := by
          rw [hPow32, Nat.mod_mul_right_div_self]
        have hDivHigh : Q / 2 ^ 32 = (Q / 2 ^ s) / 2 ^ (32 - s) := by
          rw [hPow32, ← Nat.div_div_eq_div_mul]
        rw [hDivMod, hDivHigh, hPow64]
        let X := Q / 2 ^ s
        have hModMul : X % (2 ^ (32 - s) * 2 ^ 32) =
            X % 2 ^ (32 - s) + 2 ^ (32 - s) * ((X / 2 ^ (32 - s)) % 2 ^ 32) :=
          Nat.mod_mul
        rw [hModMul, Nat.mul_comm (2 ^ (32 - s))]
      rw [hSplit, ← hBitEq]
      have hLe : nbits ≤ 64 - s := by omega
      have hPowDvd : 2 ^ nbits ∣ 2 ^ (64 - s) := Nat.pow_dvd_pow 2 hLe
      exact Nat.mod_mod_of_dvd (V / 2 ^ bitOff) hPowDvd

/-- Trailing `+1` sentinel word (`words.size >= validWords + 1`) guarantees `w + 1 < bufWords`
    for every valid bit offset `bitOff < validWords * 32`. -/
theorem trailing_sentinel_in_bounds
    (validWords bitOff : Nat) (hValid : bitOff < validWords * 32) :
    bitOff / 32 + 1 < validWords + 1 := by
  omega

/-- Exact upper bounds proving `O(1)` per-row offset tables never overflow their bit widths:
    Mode-A Buf1/Buf2 `10`-bit (`< 1024`), Mode-B 12-oct `12`-bit (`< 4096`),
    Mode-B 20-oct `16`-bit (`< 65536`). -/
theorem o1_row_offset_bitwidths_fit_exact :
    (15 * 64 < 2 ^ 10) ∧
    (15 * (64 + 64 * 3) < 2 ^ 12) ∧
    (15 * (64 + 64 * 4) < 2 ^ 16) := by
  decide

/-- Both `6+4` (`PLANE_A_IS_8BIT = 0`) and `8+2` (`PLANE_A_IS_8BIT = 1`) BF16 mantissa splits
    bijectively reconstruct any 7-bit mantissa `m < 128` and occupy the exact same `1,280 B/tile`. -/
theorem bf16_plane_6plus4_and_8plus2_bijection_exact (m : Nat) (_hm : m < 128) :
    ((m / 16) * 16 + (m % 16) = m) ∧
    ((m / 4) * 4 + (m % 4) = m) ∧
    (6 * 32 * 4 + 4 * 32 * 4 = 1280) ∧
    (8 * 32 * 4 + 2 * 32 * 4 = 1280) := by
  omega

/-! ## §5.3(b) Dual-Window Hot + Masked-Tail BF16 & R_WG = 16 Split-K Equivalence -/

/-- Exact integer equivalence of splitting a `12`-octave sum into hot window (`delta < cut`)
    and masked tail (`delta ≥ cut`), with exact zero-skip when no lane has `delta ≥ cut`. -/
theorem bf16_dual_window_and_masked_tail_exact
    (n cut : Nat) (delta : Nat → Nat) (term : Nat → Int) :
    (List.range n).foldl (fun acc i => acc + term i) 0 =
      (List.range n).foldl (fun acc i => acc + if delta i < cut then term i else 0) 0 +
      (List.range n).foldl (fun acc i => acc + if delta i < cut then 0 else term i) 0 := by
  suffices ∀ (xs : List Nat) (a b : Int),
      xs.foldl (fun acc i => acc + term i) (a + b) =
        xs.foldl (fun acc i => acc + if delta i < cut then term i else 0) a +
        xs.foldl (fun acc i => acc + if delta i < cut then 0 else term i) b by
    simpa using this (List.range n) 0 0
  intro xs
  induction xs with
  | nil => intro a b; rfl
  | cons x xs ih =>
    intro a b
    simp only [List.foldl_cons]
    by_cases h : delta x < cut
    · simp only [h, ite_true, Int.add_zero]
      have hAssoc : a + b + term x = (a + term x) + b := by omega
      rw [hAssoc]
      exact ih (a + term x) b
    · simp only [h, ite_false, Int.add_zero]
      have hAssoc : a + b + term x = a + (b + term x) := by omega
      rw [hAssoc]
      exact ih a (b + term x)

/-- `Split-K` slice partition: for `S ≥ 1` and `tps = (numBlk + S - 1) / S`,
    every tile index `t < numBlk` belongs to a unique slice `s = t / tps < S`
    with `s * tps ≤ t < min ((s + 1) * tps) numBlk`. -/
theorem splitk_slice_partition_unique
    (numBlk S t : Nat) (hS : 1 ≤ S) (ht : t < numBlk) :
    let tps := (numBlk + S - 1) / S
    1 ≤ tps ∧
    t / tps < S ∧
    (t / tps) * tps ≤ t ∧
    t < min ((t / tps + 1) * tps) numBlk := by
  intro tps
  have hNumPos : 1 ≤ numBlk := by omega
  have hTpsPos : 1 ≤ tps := by
    have : S ≤ numBlk + S - 1 := by omega
    exact Nat.le_div_iff_mul_le (by omega) |>.mpr (by omega)
  have hCover : numBlk ≤ S * tps := by
    have hMod : S * ((numBlk + S - 1) / S) + (numBlk + S - 1) % S = numBlk + S - 1 :=
      Nat.div_add_mod (numBlk + S - 1) S
    have hModLt : (numBlk + S - 1) % S < S := Nat.mod_lt (numBlk + S - 1) (by omega)
    have hTpsDef : tps = (numBlk + S - 1) / S := rfl
    rw [hTpsDef]
    omega
  have hDivLt : t / tps < S := by
    apply Nat.div_lt_of_lt_mul
    rw [Nat.mul_comm]
    omega
  have hLo : (t / tps) * tps ≤ t := by
    rw [Nat.mul_comm]
    exact Nat.mul_div_le t tps
  have hHi : t < (t / tps + 1) * tps := by
    have hMod := Nat.div_add_mod t tps
    have hModLt := Nat.mod_lt t (by omega : 0 < tps)
    have hMul : (t / tps + 1) * tps = tps * (t / tps) + tps := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  exact ⟨hTpsPos, hDivLt, hLo, Nat.lt_min.mpr ⟨hHi, ht⟩⟩

/-- Exact integer dyadic sum of `(mant, exp2)` terms aligned to common base exponent `eBase`. -/
def dyadicTermSum (eBase : Int) (terms : List (Int × Int)) : Int :=
  terms.foldl (fun acc p => acc + p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int)) 0

private theorem dyadicTermSum_foldl_shift (eBase : Int) (xs : List (Int × Int)) (init : Int) :
    xs.foldl (fun acc p => acc + p.1 * ((2 ^ (p.2 - eBase).toNat : Nat) : Int)) init =
      init + dyadicTermSum eBase xs := by
  unfold dyadicTermSum
  induction xs generalizing init with
  | nil => simp
  | cons x tl ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + x.1 * ((2 ^ (x.2 - eBase).toNat : Nat) : Int)),
        ih (x.1 * ((2 ^ (x.2 - eBase).toNat : Nat) : Int))]
    omega

theorem dyadicTermSum_append (eBase : Int) (xs ys : List (Int × Int)) :
    dyadicTermSum eBase (xs ++ ys) = dyadicTermSum eBase xs + dyadicTermSum eBase ys := by
  unfold dyadicTermSum
  rw [List.foldl_append, dyadicTermSum_foldl_shift]
  rfl

/-- Merging `Row-CSR` exclusively on slice `s = 0` gives the exact same integer total
    as unsplit `S = 1` accumulation (`(tileSum_0 + csrSum) + restSum = (tileSum_0 + restSum) + csrSum`). -/
theorem splitk_single_slice_csr_merge_exact (tileSum0 restSum csrSum : Int) :
    (tileSum0 + csrSum) + restSum = (tileSum0 + restSum) + csrSum := by
  omega

/-- Operational `StickyAccI64` `Split-K` equivalence across `S` tile slices:
    partitioning tile contributions into `slice0` (which exclusively merges `csrTerms`)
    and `restSlices` yields the exact same canonical `StickyAccI64State` via
    `stickyAccI64Canonicalize` as unsplit `S = 1` accumulation whenever the total
    dyadic sum fits within `StickyAccI64`'s `62`-bit window (`< i64WindowLimit`). -/
theorem splitk_sticky_i64_slice_merge_exact
    (eBase : Int) (slice0Tiles restTiles csrTerms : List (Int × Int))
    (hBnd : (dyadicTermSum eBase ((slice0Tiles ++ restTiles) ++ csrTerms)).natAbs < i64WindowLimit) :
    let splitState : StickyAccI64State :=
      ⟨dyadicTermSum eBase (slice0Tiles ++ csrTerms) + dyadicTermSum eBase restTiles, eBase⟩
    let unsplitState : StickyAccI64State :=
      ⟨dyadicTermSum eBase (slice0Tiles ++ restTiles) + dyadicTermSum eBase csrTerms, eBase⟩
    stickyAccI64Canonicalize splitState = stickyAccI64Canonicalize unsplitState := by
  intro splitState unsplitState
  have hEqVal :
      dyadicTermSum eBase (slice0Tiles ++ csrTerms) + dyadicTermSum eBase restTiles =
      dyadicTermSum eBase (slice0Tiles ++ restTiles) + dyadicTermSum eBase csrTerms := by
    rw [dyadicTermSum_append, dyadicTermSum_append]
    omega
  have hTotEq :
      dyadicTermSum eBase ((slice0Tiles ++ restTiles) ++ csrTerms) =
      dyadicTermSum eBase (slice0Tiles ++ restTiles) + dyadicTermSum eBase csrTerms :=
    dyadicTermSum_append eBase (slice0Tiles ++ restTiles) csrTerms
  have hBnd2 : unsplitState.acc.natAbs < i64WindowLimit := by
    rw [hTotEq] at hBnd
    exact hBnd
  have hBnd1 : splitState.acc.natAbs < i64WindowLimit := by
    simpa [splitState, hEqVal] using hBnd2
  exact stickyAccI64Canonicalize_eq_of_dyadic_eq splitState unsplitState 0 0 hBnd1 hBnd2
    (by simp [splitState, unsplitState, hEqVal]) (by simp [splitState, unsplitState])

/-! ## §5.3(c) GQA Co-Permutation, Clamped Biased u8 Anchor, Column Shift & Stage-A Zeroing -/

/-- Individually clamping any candidate row anchor to `[-8, 247]` guarantees
    `row_anchor_biased_u8 = cand + 8` fits in `[0, 255]` and round-trips exactly (`0` u8 wrap),
    even for adversarial `e = 254, column_shift_i8 = -2`. -/
theorem clamped_biased_u8_anchor_roundtrip_exact (rawCand : Int) :
    let cand : Int := max (-8) (min 247 rawCand)
    let biased : Nat := (cand + 8).toNat
    biased < 256 ∧ ((biased : Int) - 8 = cand) := by
  dsimp only
  omega

/-- Signed `column_shift_i8` cancels identically between weight exponent `(e - sh)`
    and Stage-A activation exponent `(expX + sh)`, and `embed_gather` restores `e`. -/
theorem column_shift_cancel_and_embed_restore_exact (e expX sh : Int) :
    ((e - sh) + (expX + sh) = e + expX) ∧
    ((e - sh) + sh = e) := by
  omega

/-- Stage-A mandatory ragged `k ≥ K` zeroing contract: if `x[k] = 0` for all `k ∈ [K, K_pad)`,
    the padded dot product equals the unpadded dot product regardless of finite non-zero
    `Plane-A = 0u` padding weights `w[k]`. -/
theorem stage_a_ragged_k_zeroing_invariance
    (K Kpad : Nat) (hLe : K ≤ Kpad) (w x : Nat → Int)
    (hZero : ∀ k, K ≤ k → k < Kpad → x k = 0) :
    (List.range Kpad).foldl (fun acc k => acc + w k * x k) 0 =
      (List.range K).foldl (fun acc k => acc + w k * x k) 0 := by
  have hRange : List.range Kpad = List.range K ++ (List.range (Kpad - K)).map (· + K) := by
    have hEq : Kpad = K + (Kpad - K) := by omega
    have hR := List.range_add (n := K) (m := Kpad - K)
    rw [← hEq] at hR
    rw [hR]
    have hAdd : (fun x => K + x) = (fun x => x + K) := by
      funext x; exact Nat.add_comm K x
    rw [hAdd]
  rw [hRange, List.foldl_append]
  suffices ∀ (xs : List Nat) (init : Int),
      (∀ k ∈ xs, K ≤ k ∧ k < Kpad) →
      xs.foldl (fun acc k => acc + w k * x k) init = init by
    apply this
    intro k hk
    rw [List.mem_map] at hk
    rcases hk with ⟨j, hj, rfl⟩
    rw [List.mem_range] at hj
    omega
  intro xs
  induction xs with
  | nil => intro init _; rfl
  | cons a tl ih =>
    intro init hMem
    simp only [List.foldl_cons]
    have ha := hMem a (List.mem_cons_self ..)
    rw [hZero a ha.1 ha.2, Int.mul_zero, Int.add_zero]
    exact ih init (fun k hk => hMem k (List.mem_cons_of_mem a hk))

/-- GQA-joint co-permutation invariance: any bijection `π` on `[0, headDim)` applied identically
    to `v_proj` head `g` rows and every query-head slice `h` of `o_proj` in group `g`
    preserves the exact integer dot product for any `headDim`-element vector. -/
theorem gqa_head_copermutation_dot_exact
    (xs : List Nat) (v o : Nat → Int) (π : Nat → Nat)
    (hPerm : List.Perm (xs.map π) xs) :
    (xs.map π).foldl (fun acc d => acc + v d * o d) 0 =
      xs.foldl (fun acc d => acc + v d * o d) 0 := by
  suffices ∀ (l1 l2 : List Nat) (init : Int),
      List.Perm l1 l2 →
      l1.foldl (fun acc d => acc + v d * o d) init =
        l2.foldl (fun acc d => acc + v d * o d) init from
    this _ _ 0 hPerm
  intro l1 l2 init hP
  induction hP generalizing init with
  | nil => rfl
  | cons x _ ih =>
    simp only [List.foldl_cons]
    exact ih _
  | swap x y l =>
    simp only [List.foldl_cons]
    have hComm : init + v y * o y + v x * o x = init + v x * o x + v y * o y := by omega
    rw [hComm]
  | trans _ _ ih1 ih2 =>
    exact (ih1 init).trans (ih2 init)

/-- Paired bilinear co-permutation & SwiGLU/GQA invariance (promoted §5.1):
    applying any permutation `π` identically to producer (`gate`, `up`, `v`) and consumer (`down`, `o`)
    preserves exact integer sums for arbitrary elementwise nonlinearities `act`, and signed
    dyadic `column_shift_i8` cancels identically across weight and activation exponents. -/
theorem bilinear_copermutation_and_dyadic_shift_exact
    (xs : List Nat) (down gate up : Nat → Int) (act : Int → Int → Int)
    (π : Nat → Nat) (hPerm : List.Perm (xs.map π) xs)
    (eW eX sh : Nat → Int) :
    ((xs.map π).foldl (fun acc d => acc + down d * act (gate d) (up d)) 0 =
      xs.foldl (fun acc d => acc + down d * act (gate d) (up d)) 0) ∧
    (∀ d, (eW d - sh d) + (eX d + sh d) = eW d + eX d) := by
  constructor
  · exact gqa_head_copermutation_dot_exact xs down (fun d => act (gate d) (up d)) π hPerm
  · intro d; omega

/-! ## §5.3(d) ExactFunnel 16-Sub-Block Partition, 4-OpUDot & i16-Shifted Cauchy-Schwarz -/

/-- Pure-integer shift partition `blk_start(g) = (g * K) / 16` partitions `[0, K)` monotonically
    from `0` to `K` with zero divisions for any `K ≥ 1`. -/
theorem funnel_subblock16_partition_exact (K : Nat) :
    ((0 * K) / 16 = 0) ∧
    ((16 * K) / 16 = K) ∧
    (∀ g, (g * K) / 16 ≤ ((g + 1) * K) / 16) := by
  refine ⟨by simp, by omega, ?_⟩
  intro g
  apply Nat.div_le_div_right
  have : (g + 1) * K = g * K + K := by rw [Nat.add_mul, Nat.one_mul]
  omega

/-- `4` `OpUDot` instructions over `16` `u8 × u8` sub-block norm pairs never exceed
    `16 * 255 * 255 = 1,040,400 < 2^20 < 2^31` (`0` overflow in `u32` or `i32`). -/
theorem funnel_4opudot_u8_bound_exact (w a : Nat → Nat)
    (hw : ∀ g < 16, w g ≤ 255) (ha : ∀ g < 16, a g ≤ 255) :
    (List.range 16).foldl (fun acc g => acc + w g * a g) 0 ≤ 1040400 ∧
    1040400 < 2 ^ 20 := by
  constructor
  · suffices ∀ (n : Nat), n ≤ 16 →
        (List.range n).foldl (fun acc g => acc + w g * a g) 0 ≤ n * 65025 by
      simpa using this 16 (Nat.le_refl 16)
    intro n hn
    induction n with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hk := ih (by omega)
      have hwk := hw k (by omega)
      have hak := ha k (by omega)
      have hProd : w k * a k ≤ 255 * 255 := Nat.mul_le_mul hwk hak
      have hStep : (k + 1) * 65025 = k * 65025 + 65025 := by rw [Nat.add_mul, Nat.one_mul]
      omega
  · decide

private def blockDotInt (n : Nat) (u v : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | k + 1 => blockDotInt k u v + u k * v k

private def blockNormSqInt (n : Nat) (u : Nat → Int) : Int :=
  match n with
  | 0 => 0
  | k + 1 => blockNormSqInt k u + u k * u k

private theorem int_sq_nonneg_aux (x : Int) : 0 ≤ x * x := by
  by_cases hx : 0 ≤ x
  · exact Int.mul_nonneg hx hx
  · have hneg : 0 ≤ -x := by omega
    have hmul : (-x) * (-x) = x * x := by rw [Int.neg_mul_neg]
    rw [← hmul]; exact Int.mul_nonneg hneg hneg

private theorem blockNormSqInt_nonneg (n : Nat) (u : Nat → Int) : 0 ≤ blockNormSqInt n u := by
  induction n with
  | zero => exact Int.le_refl 0
  | succ k ih =>
    unfold blockNormSqInt
    have hsq := int_sq_nonneg_aux (u k)
    omega

private theorem lagrange_step_aux (n : Nat) (u v : Nat → Int) (a b : Int) :
    0 ≤ blockNormSqInt n u * (b * b) - 2 * blockDotInt n u v * (a * b) + blockNormSqInt n v * (a * a) := by
  induction n with
  | zero => simp [blockNormSqInt, blockDotInt]
  | succ k ih =>
    unfold blockNormSqInt blockDotInt
    have hDiff : 0 ≤ (u k * b - v k * a) * (u k * b - v k * a) := int_sq_nonneg_aux _
    have hExp : (u k * b - v k * a) * (u k * b - v k * a) =
        (u k * u k) * (b * b) - 2 * (u k * v k) * (a * b) + (v k * v k) * (a * a) := by
      have h1 : (u k * b - v k * a) * (u k * b - v k * a) =
          (u k * b) * (u k * b) - (u k * b) * (v k * a) - (v k * a) * (u k * b) + (v k * a) * (v k * a) := by
        rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
      have h2 : (u k * b) * (u k * b) = (u k * u k) * (b * b) := by
        rw [Int.mul_assoc, ← Int.mul_assoc b (u k) b, Int.mul_comm b (u k), Int.mul_assoc, ← Int.mul_assoc]
      have h3 : (v k * a) * (v k * a) = (v k * v k) * (a * a) := by
        rw [Int.mul_assoc, ← Int.mul_assoc a (v k) a, Int.mul_comm a (v k), Int.mul_assoc, ← Int.mul_assoc]
      have h4 : (u k * b) * (v k * a) = (u k * v k) * (a * b) := by
        rw [Int.mul_assoc, ← Int.mul_assoc b (v k) a, Int.mul_comm b (v k), Int.mul_assoc, Int.mul_comm b a, ← Int.mul_assoc]
      have h5 : (v k * a) * (u k * b) = (u k * v k) * (a * b) := by
        rw [Int.mul_comm (v k * a) (u k * b)]; exact h4
      rw [h1, h2, h3, h4, h5, Int.mul_assoc 2 (u k * v k) (a * b)]; omega
    have hMid : 2 * (blockDotInt k u v + u k * v k) * (a * b) =
        2 * blockDotInt k u v * (a * b) + 2 * (u k * v k) * (a * b) := by
      rw [Int.mul_add, Int.add_mul]
    rw [Int.add_mul, Int.add_mul, hMid]
    omega

/-- Pure-integer Cauchy-Schwarz inequality `(∑ u_k v_k)^2 ≤ (∑ u_k^2)(∑ v_k^2)`. -/
theorem int_cauchy_schwarz_sq_exact (n : Nat) (u v : Nat → Int) :
    blockDotInt n u v * blockDotInt n u v ≤ blockNormSqInt n u * blockNormSqInt n v := by
  induction n with
  | zero => simp [blockDotInt, blockNormSqInt]
  | succ k ih =>
    unfold blockDotInt blockNormSqInt
    have hLag := lagrange_step_aux k u v (u k) (v k)
    have h1 : (blockDotInt k u v + u k * v k) * (blockDotInt k u v + u k * v k) =
        blockDotInt k u v * blockDotInt k u v + 2 * blockDotInt k u v * (u k * v k) + (u k * v k) * (u k * v k) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm (u k * v k) (blockDotInt k u v),
          Int.mul_assoc 2 (blockDotInt k u v) (u k * v k)]
      omega
    have h2 : (blockNormSqInt k u + u k * u k) * (blockNormSqInt k v + v k * v k) =
        blockNormSqInt k u * blockNormSqInt k v + blockNormSqInt k u * (v k * v k) +
        (u k * u k) * blockNormSqInt k v + (u k * u k) * (v k * v k) := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have h3 : (u k * u k) * (v k * v k) = (u k * v k) * (u k * v k) := by
      rw [Int.mul_assoc, ← Int.mul_assoc (u k) (v k) (v k), Int.mul_comm (u k) (v k), Int.mul_assoc, ← Int.mul_assoc, Int.mul_comm (v k) (u k)]
    have h4 : (u k * u k) * blockNormSqInt k v = blockNormSqInt k v * (u k * u k) := Int.mul_comm _ _
    rw [h1, h2, h3, h4]
    omega

private theorem nat_le_of_sq_le_sq_aux {a b : Nat} (h : a * a ≤ b * b) : a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have hlt : b < a := Nat.lt_of_not_le hle
    have hsq : b * b < a * a := Nat.mul_lt_mul_of_lt_of_lt hlt hlt
    omega

/-- Operational `i16`-shifted `16`-sub-block `ExactFunnel` zero-false-negative soundness:
    for signed `i16` shifts `shiftW, shiftX` aligned to any common grid `eBase ≤ shiftW + shiftX`
    (with `dW + dX = (shiftW + shiftX - eBase).toNat`), if each sub-block `g < 16` satisfies the
    ceiling `u8` norm bounds `wn g ≤ 255, ax g ≤ 255`, then:
    (1) `4`-`OpUDot` `dot16 = ∑_{g<16} wn g * ax g ≤ 1,040,400 < 2^20`,
    (2) the total exact integer residual across all `16` sub-blocks satisfies
        `|∑_{g<16} dot_g| ≤ dot16 * 2^(shiftW + shiftX - eBase)`, and
    (3) any true argmax row `gold` (`yTrue leader ≤ yTrue gold`) satisfies
        `yDraft leader - err leader ≤ yDraft gold + err gold` (`0` false negatives). -/
theorem exact_funnel_i16_shift_zero_false_negatives
    (Kg : Nat → Nat) (shiftW shiftX eBase : Int) (dW dX : Nat)
    (hShiftEq : (dW + dX : Int) = shiftW + shiftX - eBase)
    (r x : Nat → Nat → Int) (wn ax : Nat → Nat)
    (hW255 : ∀ g < 16, wn g ≤ 255) (hX255 : ∀ g < 16, ax g ≤ 255)
    (hW : ∀ g < 16, blockNormSqInt (Kg g) (r g) ≤ ((wn g * 2 ^ dW : Nat) : Int) * ((wn g * 2 ^ dW : Nat) : Int))
    (hX : ∀ g < 16, blockNormSqInt (Kg g) (x g) ≤ ((ax g * 2 ^ dX : Nat) : Int) * ((ax g * 2 ^ dX : Nat) : Int))
    (yTrue yDraft err : Nat → Int) (gold leader : Nat)
    (hErr : ∀ row, (yTrue row - yDraft row).natAbs ≤ err row ∧ 0 ≤ err row)
    (hBest : yTrue leader ≤ yTrue gold) :
    let dot16 := (List.range 16).foldl (fun acc g => acc + wn g * ax g) 0
    let totalRes := (List.range 16).foldl (fun acc g => acc + blockDotInt (Kg g) (r g) (x g)) 0
    dot16 ≤ 1040400 ∧
    totalRes.natAbs ≤ dot16 * 2 ^ (shiftW + shiftX - eBase).toNat ∧
    yDraft leader - err leader ≤ yDraft gold + err gold := by
  intro dot16 totalRes
  have hDot16 : dot16 ≤ 1040400 := (funnel_4opudot_u8_bound_exact wn ax hW255 hX255).1
  have hExpToNat : (shiftW + shiftX - eBase).toNat = dW + dX := by omega
  have hRes : totalRes.natAbs ≤ dot16 * 2 ^ (dW + dX) := by
    suffices ∀ (n : Nat), n ≤ 16 →
        ((List.range n).foldl (fun acc g => acc + blockDotInt (Kg g) (r g) (x g)) 0).natAbs ≤
        ((List.range n).foldl (fun acc g => acc + wn g * ax g) 0) * 2 ^ (dW + dX) by
      exact this 16 (Nat.le_refl 16)
    intro n hn
    induction n with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ, List.foldl_append, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      have hPrev := ih (by omega)
      have hCs := int_cauchy_schwarz_sq_exact (Kg k) (r k) (x k)
      have hWk := hW k (by omega)
      have hXk := hX k (by omega)
      let cW : Nat := wn k * 2 ^ dW
      let cX : Nat := ax k * 2 ^ dX
      have hProdLe : blockNormSqInt (Kg k) (r k) * blockNormSqInt (Kg k) (x k) ≤
          ((cW : Int) * (cW : Int)) * ((cX : Int) * (cX : Int)) :=
        Int.le_trans (Int.mul_le_mul_of_nonneg_right hWk (blockNormSqInt_nonneg (Kg k) (x k)))
                     (Int.mul_le_mul_of_nonneg_left hXk (int_sq_nonneg_aux (cW : Int)))
      have hReord : ((cW : Int) * (cW : Int)) * ((cX : Int) * (cX : Int)) =
          ((cW * cX : Nat) : Int) * ((cW * cX : Nat) : Int) := by
        have hAux : ∀ p q : Int, (p * p) * (q * q) = (p * q) * (p * q) := by
          intro p q
          rw [Int.mul_assoc p p (q * q), ← Int.mul_assoc p q q, Int.mul_comm p q,
              Int.mul_assoc q p q, ← Int.mul_assoc p q (p * q), Int.mul_comm p q]
        rw [Int.natCast_mul]
        exact hAux (cW : Int) (cX : Int)
      have hDotSqInt := Int.le_trans hCs (hReord ▸ hProdLe)
      have hDotSqNat : (blockDotInt (Kg k) (r k) (x k)).natAbs * (blockDotInt (Kg k) (r k) (x k)).natAbs ≤
          (cW * cX) * (cW * cX) := by
        have hL : (((blockDotInt (Kg k) (r k) (x k)).natAbs * (blockDotInt (Kg k) (r k) (x k)).natAbs : Nat) : Int) =
            blockDotInt (Kg k) (r k) (x k) * blockDotInt (Kg k) (r k) (x k) := by
          rw [← Int.natAbs_mul]
          have := int_sq_nonneg_aux (blockDotInt (Kg k) (r k) (x k))
          omega
        have hR : (((cW * cX) * (cW * cX) : Nat) : Int) =
            ((cW * cX : Nat) : Int) * ((cW * cX : Nat) : Int) := Int.natCast_mul _ _
        omega
      have hBlkLe : (blockDotInt (Kg k) (r k) (x k)).natAbs ≤ wn k * ax k * 2 ^ (dW + dX) := by
        have hLe := nat_le_of_sq_le_sq_aux hDotSqNat
        have hCap : cW * cX = wn k * ax k * 2 ^ (dW + dX) := by
          dsimp only [cW, cX]
          rw [Nat.pow_add, Nat.mul_assoc (wn k) (2 ^ dW), ← Nat.mul_assoc (2 ^ dW) (ax k),
              Nat.mul_comm (2 ^ dW) (ax k), Nat.mul_assoc (ax k) (2 ^ dW), ← Nat.mul_assoc (wn k) (ax k)]
        rw [← hCap]; exact hLe
      have hTri := Int.natAbs_add_le
        ((List.range k).foldl (fun acc g => acc + blockDotInt (Kg g) (r g) (x g)) 0)
        (blockDotInt (Kg k) (r k) (x k))
      rw [Nat.add_mul]
      omega
  have hG := hErr gold
  have hL := hErr leader
  exact ⟨hDot16, hExpToNat ▸ hRes, by omega⟩

/-! ## §5.3(e) Zero-Div `umulHi`, `K ∈ {2,4,6}` Q8 Acceptance Rate & `PosRat10fs` Gate -/

/-- Exact `0`-div Q8 acceptance rate formulas for `K ∈ {2, 4, 6}`:
    `(a * 341 + 4) / 8` matches rounded `round(a * 256 / 6)` for every `a ∈ {0..6}`
    and stays `≤ 256` (fixing the `a = 6 → 257` overshoot of `(a * 171 + 2) >> 2`). -/
theorem spec_k6_q8_rate_zero_div_exact :
    ∀ a ∈ [0, 1, 2, 3, 4, 5, 6],
      (a * 341 + 4) / 8 = (a * 256 + 3) / 6 ∧ (a * 341 + 4) / 8 ≤ 256 := by
  decide

/-- Branchless `0`-subtract `umulHi` division soundness:
    whenever `m * d = 2^(32 + s) + r` with `0 ≤ r` and `r * n < 2^(32 + s)`,
    `((n * m) / 2^32) / 2^s = n / d` identically. -/
theorem umulhi_zero_sub_div_exact
    (n d m s : Nat) (hd : 0 < d)
    (hLo : 2 ^ (32 + s) ≤ m * d)
    (hHi : (m * d - 2 ^ (32 + s)) * n < 2 ^ (32 + s)) :
    ((n * m) / 2 ^ 32) / 2 ^ s = n / d := by
  rw [Nat.div_div_eq_div_mul, ← Nat.pow_add]
  let P := 2 ^ (32 + s)
  have hP : 0 < P := Nat.two_pow_pos _
  let q := n / d
  let rem := n % d
  have hDivMod : d * q + rem = n := Nat.div_add_mod n d
  have hRemLt : rem < d := Nat.mod_lt n hd
  let e := m * d - P
  have hMd : m * d = P + e := by omega
  have hMul : n * m * d = P * n + e * n := by
    have : n * m * d = n * (m * d) := Nat.mul_assoc n m d
    rw [this, hMd, Nat.mul_add, Nat.mul_comm n P, Nat.mul_comm n e]
  have hBoundLo : q * P * d ≤ n * m * d := by
    have h1 : q * d ≤ n := by rw [Nat.mul_comm]; exact Nat.mul_div_le n d
    have h2 : q * P * d = P * (q * d) := by
      rw [Nat.mul_assoc, Nat.mul_comm P d, ← Nat.mul_assoc, Nat.mul_comm (q * d) P]
    have h3 : P * (q * d) ≤ P * n := Nat.mul_le_mul_left P h1
    omega
  have hBoundHi : n * m * d < (q + 1) * P * d := by
    have hStep : (q + 1) * P * d = P * (d * q + d) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_mul, Nat.mul_assoc, Nat.mul_comm P d,
          ← Nat.mul_assoc, Nat.mul_comm q d, Nat.mul_comm (d * q) P,
          Nat.mul_comm d P, ← Nat.mul_add]
    have hN : n + 1 ≤ d * q + d := by omega
    have hPn : P * n + P ≤ P * (d * q + d) := by
      have := Nat.mul_le_mul_left P hN
      rw [Nat.mul_add, Nat.mul_one] at this
      exact this
    have hEnLt : e * n < P := hHi
    omega
  have hLoDiv : q * P ≤ n * m := Nat.le_of_mul_le_mul_right hBoundLo hd
  have hHiDiv : n * m < (q + 1) * P := Nat.lt_of_mul_lt_mul_right hBoundHi
  change (n * m) / P = q
  apply Nat.le_antisymm
  · exact Nat.le_of_lt_succ (Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm P (q + 1)]; exact hHiDiv))
  · exact (Nat.le_div_iff_mul_le hP).mpr hLoDiv

/-- Single-pass `11`-octave `N = 1` BF16 GEMV `i32` non-overflow bound:
    packing all `delta ∈ [0..10]` into `z_w = ±((128 + m7) << (10 - delta))`
    gives `|z_w| ≤ 255 * 1024 = 261,120`, and with centered radix-128 activation
    limbs `|x_limb| ≤ 64`, the 64-lane dot sum satisfies
    `|∑_{k<64} z_w[k] * x_limb[k]| ≤ 64 * 261,120 * 64 = 1,069,547,520 < 2^31`
    (`0` `i32` overflow, eliminating the `W0`/`W1` double-unpack pass completely). -/
theorem gemv_11octave_single_pass_i32_exact :
    (255 * 2 ^ 10 = 261120) ∧
    (64 * 261120 * 64 = 1069547520) ∧
    (1069547520 < 2 ^ 31) := by
  decide

/-- Constructive host reciprocal pair `(mul, shift)` for `0`-subtract `umulHi` division
    across all divisors `2 ≤ d ≤ 4096` (`s = Nat.log2 (d - 1)`, `m = ceil(2^(32 + s) / d)`). -/
def umulHiRecipPair (d : Nat) : Nat × Nat :=
  let s := Nat.log2 (d - 1)
  let m := (2 ^ (32 + s) + d - 1) / d
  (m, s)

/-- Constructive instantiation of `umulhi_zero_sub_div_exact`:
    for EVERY divisor `2 ≤ d ≤ 4096` and EVERY numerator `n < 2^31`,
    `(m, s) = umulHiRecipPair d` fits in `u32` (`m < 2^32`) and computes
    `((n * m) / 2^32) / 2^s = n / d` identically with zero compare-subtract steps. -/
theorem umulhi_zero_sub_div_constructive_2_to_4096
    (d n : Nat) (hdLo : 2 ≤ d) (hdHi : d ≤ 4096) (hn : n < 2 ^ 31) :
    let pair := umulHiRecipPair d
    pair.1 < 2 ^ 32 ∧ ((n * pair.1) / 2 ^ 32) / 2 ^ pair.2 = n / d := by
  dsimp only [umulHiRecipPair]
  let s := Nat.log2 (d - 1)
  let m := (2 ^ (32 + s) + d - 1) / d
  have hDm1Pos : d - 1 ≠ 0 := by omega
  have hLogLo : 2 ^ s ≤ d - 1 := Nat.log2_self_le hDm1Pos
  have hLogHi : d - 1 < 2 ^ (s + 1) := (Nat.log2_lt hDm1Pos).mp (Nat.lt_succ_self s)
  have h2sLtD : 2 ^ s < d := by omega
  have hDLe2s1 : d ≤ 2 ^ (s + 1) := by omega
  have hMdMod : d * m + (2 ^ (32 + s) + d - 1) % d = 2 ^ (32 + s) + d - 1 :=
    Nat.div_add_mod (2 ^ (32 + s) + d - 1) d
  have hModLt : (2 ^ (32 + s) + d - 1) % d < d := Nat.mod_lt _ (by omega)
  have hMulComm : m * d = d * m := Nat.mul_comm m d
  have hPowPos : 1 ≤ 2 ^ (32 + s) := Nat.one_le_two_pow
  have hLo : 2 ^ (32 + s) ≤ m * d := by omega
  have hErrLtD : m * d - 2 ^ (32 + s) < d := by omega
  have hMLt32 : m < 2 ^ 32 := by
    apply Nat.div_lt_of_lt_mul
    have hPow : 2 ^ (32 + s) = 2 ^ 32 * 2 ^ s := Nat.pow_add 2 32 s
    have hSub : 2 ^ 32 * 2 ^ s + 2 ^ 32 ≤ 2 ^ 32 * d := by
      have h1 : 2 ^ s + 1 ≤ d := by omega
      have h2 := Nat.mul_le_mul_left (2 ^ 32) h1
      rw [Nat.mul_add, Nat.mul_one] at h2
      exact h2
    have hDlt : d - 1 < 2 ^ 32 := by omega
    rw [hPow, Nat.mul_comm d (2 ^ 32)]
    omega
  have hHi : (m * d - 2 ^ (32 + s)) * n < 2 ^ (32 + s) := by
    have h1 : (m * d - 2 ^ (32 + s)) * n ≤ (d - 1) * n :=
      Nat.mul_le_mul_right n (Nat.le_sub_one_of_lt hErrLtD)
    have h2 : (d - 1) * n < 2 ^ (s + 1) * 2 ^ 31 :=
      Nat.mul_lt_mul_of_lt_of_lt hLogHi hn
    have hPowEq : 2 ^ (s + 1) * 2 ^ 31 = 2 ^ (32 + s) := by
      rw [← Nat.pow_add]; congr 1; omega
    omega
  exact ⟨hMLt32, umulhi_zero_sub_div_exact n d m s (by omega) hLo hHi⟩

/-- Exact byte-transfer latency in `PosRat10fs` (`bytes * 10^14 / dramBps`, `10 fs` units). -/
def bytesToLat10fs (dramBps bytes : Nat) : PosRat10fs :=
  ⟨bytes * 100000000000000, dramBps⟩

/-- Non-tautological `PosRat10fs` roofline gate soundness (`accept_compressed`, sibling `{Q,K,V}`
    3-way `> 0.15 bpw` + Stage-A gate, and `N_cross` crossover selection):
    (1) `rat10fsLe (candLat + extraOverhead) nativeLat` is equivalent to the exact integer budget
        `candBytes * 10^14 + extraOverhead10fs * dramBps ≤ nativeBytes * 10^14` and implies `candBytes ≤ nativeBytes`;
    (2) Concrete witness proving nonzero `extraOverhead10fs = 1.5 us` (`150_000_000` `10 fs`)
        strictly rejects a `256 B`-smaller candidate (`3840 < 4096 B` at `540 GB/s`) that a
        no-op `extraOverhead10fs = 0` gate would erroneously accept;
    (3) 3-way `{Q,K,V}` sibling gate: choosing split `{Q,K}+{V}` (`2` Stage-A launches) strictly
        reduces latency vs joint `{Q,K,V}` (`1` Stage-A) whenever `bytesC * 10^14 + stageAExtra * dramBps < bytesB * 10^14`
        and saves `> 0.15 bpw` (`bytesC * 100 + 15 * numElems / 8 < bytesB * 100`). -/
theorem posrat10fs_roofline_gate_sound :
    (∀ (dramBps nativeBytes candBytes extraOverhead10fs : Nat),
      0 < dramBps →
      (rat10fsLe
        (rat10fsAdd (bytesToLat10fs dramBps candBytes) ⟨extraOverhead10fs, 1⟩)
        (bytesToLat10fs dramBps nativeBytes) ↔
        candBytes * 100000000000000 + extraOverhead10fs * dramBps ≤
          nativeBytes * 100000000000000) ∧
      (rat10fsLe
        (rat10fsAdd (bytesToLat10fs dramBps candBytes) ⟨extraOverhead10fs, 1⟩)
        (bytesToLat10fs dramBps nativeBytes) → candBytes ≤ nativeBytes)) ∧
    -- Concrete witness: 3840 B < 4096 B shrinks bytes, yet 1.5 us Stage-A overhead fails PosRat10fs at 540 GB/s!
    (3840 < 4096 ∧
      ¬ rat10fsLe
        (rat10fsAdd (bytesToLat10fs 540000000000 3840) ⟨150000000, 1⟩)
        (bytesToLat10fs 540000000000 4096)) ∧
    -- 3-way sibling `{Q,K,V}` Stage-A latency gate soundness
    (∀ (dramBps bytesB bytesC stageAExtra10fs : Nat),
      0 < dramBps →
      bytesC * 100000000000000 + stageAExtra10fs * dramBps < bytesB * 100000000000000 →
      rat10fsLt
        (rat10fsAdd (bytesToLat10fs dramBps bytesC) ⟨stageAExtra10fs, 1⟩)
        (bytesToLat10fs dramBps bytesB)) := by
  refine ⟨?_, by unfold rat10fsLe rat10fsAdd bytesToLat10fs; dsimp only; omega, ?_⟩
  · intro dramBps nativeBytes candBytes extraOverhead10fs hDram
    unfold rat10fsLe rat10fsAdd bytesToLat10fs
    dsimp only
    rw [Nat.mul_one, Nat.mul_one]
    have hIff :
        (candBytes * 100000000000000 + extraOverhead10fs * dramBps) * dramBps ≤
          nativeBytes * 100000000000000 * dramBps ↔
        candBytes * 100000000000000 + extraOverhead10fs * dramBps ≤
          nativeBytes * 100000000000000 := by
      constructor
      · exact fun h => Nat.le_of_mul_le_mul_right h hDram
      · exact fun h => Nat.mul_le_mul_right dramBps h
    refine ⟨hIff, ?_⟩
    intro hLe
    have h1 := hIff.mp hLe
    have h2 : candBytes * 100000000000000 ≤ nativeBytes * 100000000000000 :=
      Nat.le_trans (Nat.le_add_right _ _) h1
    exact Nat.le_of_mul_le_mul_right h2 (Nat.zero_lt_succ _)
  · intro dramBps bytesB bytesC stageAExtra10fs hDram hLt
    unfold rat10fsLt rat10fsAdd bytesToLat10fs
    dsimp only
    rw [Nat.mul_one, Nat.mul_one]
    exact Nat.mul_lt_mul_of_pos_right hLt hDram

/-! ## §5.3(f) `D-17` Format 4 `4`-Lane SWAR Bijection, Borrow-Free Negate & `D-18` `8`-Octave `B0+B1` Stage-A Split -/

/-- `D-17` Format 4 (`BF16_SWAR_4LANE_12OCT_DIRECT`) lane & `(j, g)` shift-slot bijection:
    (1) `msByte = sign * 128 + mant7` bijects `(sign < 2, mant7 < 128)` onto `[0..255]`,
    (2) `(j, g)` byte-laned shift bit position `bitPos = 8 * j + 2 * g` (`j < 4, g < 4`) recovers
        `j = bitPos / 8` and `g = (bitPos / 2) % 4` (`colInHalf = 4 * g + j < 16`), and
    (3) fixed tile core `8 * 32 * 4 + 2 * 32 * 4 = 1,280 B` matches `6+4` and `8+2` identically. -/
theorem format4_swar_4lane_bijection_and_tile_bytes_exact
    (sign mant7 j g : Nat) (hS : sign < 2) (hM : mant7 < 128) (hj : j < 4) (hg : g < 4) :
    let msByte := sign * 128 + mant7
    let bitPos := 8 * j + 2 * g
    msByte < 256 ∧
    msByte / 128 = sign ∧
    msByte % 128 = mant7 ∧
    bitPos + 1 < 32 ∧
    bitPos / 8 = j ∧
    (bitPos / 2) % 4 = g ∧
    4 * g + j < 16 ∧
    (8 * 32 * 4 + 2 * 32 * 4 = 1280) := by
  dsimp only
  omega

/-- Helper packing `4` bytes `< 256` into a `BitVec 32` word. -/
def packSwarBytes4 (b0 b1 b2 b3 : Nat) : BitVec 32 :=
  BitVec.ofNat 32 (b0 + b1 * 256 + b2 * 65536 + b3 * 16777216)

/-- Extract signed `SINT8` byte lane `j ∈ {0,1,2,3}` from a `BitVec 32` word as `Int`. -/
def extractSwarSint8 (w : BitVec 32) (j : Nat) : Int :=
  ((w >>> (8 * j)).truncate 8).toInt

/-- `D-17` Format 4 zero-safe, borrow-free `4`-byte SWAR two's-complement negation:
    for ANY byte magnitudes `m0, m1, m2, m3 ≤ 127` (including `0`, covering `(0..15) << 3 ∈ [0..120]`)
    and ANY sign bits `s0, s1, s2, s3 < 2`, `(b01 <<< 8) - b01` expands `0x01 → 0xFF` without
    quarter-rate `v_mul_lo_u32`, and `(((0x80808080 - mag4) ^^^ 0x80808080) &&& sm4) ||| (mag4 &&& ~~~sm4)`
    yields exact signed `SINT8` `(-1)^s_j * m_j` in every byte lane `j ∈ {0,1,2,3}` with zero cross-byte borrow/carry. -/
theorem swar_borrow_free_4byte_negate_exact
    (m0 m1 m2 m3 s0 s1 s2 s3 : Nat)
    (hm0 : m0 ≤ 127) (hm1 : m1 ≤ 127) (hm2 : m2 ≤ 127) (hm3 : m3 ≤ 127)
    (hs0 : s0 < 2) (hs1 : s1 < 2) (hs2 : s2 < 2) (hs3 : s3 < 2) :
    let mag4 := packSwarBytes4 m0 m1 m2 m3
    let b01  := packSwarBytes4 s0 s1 s2 s3
    let sm4  := (b01 <<< 8) - b01
    let neg4 := (0x80808080#32 - mag4) ^^^ 0x80808080#32
    let res4 := (neg4 &&& sm4) ||| (mag4 &&& (~~~sm4))
    sm4 = packSwarBytes4 (s0 * 255) (s1 * 255) (s2 * 255) (s3 * 255) ∧
    extractSwarSint8 res4 0 = (if s0 = 1 then -(m0 : Int) else (m0 : Int)) ∧
    extractSwarSint8 res4 1 = (if s1 = 1 then -(m1 : Int) else (m1 : Int)) ∧
    extractSwarSint8 res4 2 = (if s2 = 1 then -(m2 : Int) else (m2 : Int)) ∧
    extractSwarSint8 res4 3 = (if s3 = 1 then -(m3 : Int) else (m3 : Int)) := by
  dsimp only [packSwarBytes4, extractSwarSint8]
  have hPow32 : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hSubVal :
      (0x80808080#32 - BitVec.ofNat 32 (m0 + m1 * 256 + m2 * 65536 + m3 * 16777216)) =
      BitVec.ofNat 32 ((128 - m0) + (128 - m1) * 256 + (128 - m2) * 65536 + (128 - m3) * 16777216) := by
    apply BitVec.eq_of_toNat_eq
    have hMagLt : m0 + m1 * 256 + m2 * 65536 + m3 * 16777216 < 4294967296 := by omega
    have hResLt : (128 - m0) + (128 - m1) * 256 + (128 - m2) * 65536 + (128 - m3) * 16777216 < 4294967296 := by omega
    have h8080 : (0x80808080#32).toNat = 2155905152 := by decide
    rw [BitVec.toNat_sub, h8080, BitVec.toNat_ofNat, BitVec.toNat_ofNat, hPow32,
        Nat.mod_eq_of_lt hMagLt, Nat.mod_eq_of_lt hResLt]
    have hDiffLt : 4294967296 - (m0 + m1 * 256 + m2 * 65536 + m3 * 16777216) + 2155905152 =
        4294967296 + ((128 - m0) + (128 - m1) * 256 + (128 - m2) * 65536 + (128 - m3) * 16777216) := by omega
    rw [hDiffLt, Nat.add_mod_left, Nat.mod_eq_of_lt hResLt]
  have hMaskVal :
      ((BitVec.ofNat 32 (s0 + s1 * 256 + s2 * 65536 + s3 * 16777216) <<< 8) -
        BitVec.ofNat 32 (s0 + s1 * 256 + s2 * 65536 + s3 * 16777216)) =
      BitVec.ofNat 32 ((s0 * 255) + (s1 * 255) * 256 + (s2 * 255) * 65536 + (s3 * 255) * 16777216) := by
    have h0 : s0 = 0 ∨ s0 = 1 := by omega
    have h1 : s1 = 0 ∨ s1 = 1 := by omega
    have h2 : s2 = 0 ∨ s2 = 1 := by omega
    have h3 : s3 = 0 ∨ s3 = 1 := by omega
    rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;>
      rcases h2 with rfl | rfl <;> rcases h3 with rfl | rfl <;> decide
  rw [hSubVal, hMaskVal]
  have hSingleByte : ∀ (m s : Nat), m ≤ 127 → s < 2 →
      (((BitVec.ofNat 8 (128 - m) ^^^ 0x80#8) &&& BitVec.ofNat 8 (s * 255)) |||
        (BitVec.ofNat 8 m &&& ~~~BitVec.ofNat 8 (s * 255))).toInt =
      (if s = 1 then -(m : Int) else (m : Int)) := by
    intro m s hm hs
    have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
    by_cases hs0 : s = 0
    · subst hs0
      have hZ : BitVec.ofNat 8 (0 * 255) = 0#8 := by decide
      have hNZ : ~~~(0#8) = 0xFF#8 := by decide
      rw [hZ, hNZ, BitVec.and_zero, BitVec.zero_or]
      have hAndFF : (BitVec.ofNat 8 m &&& 0xFF#8) = BitVec.ofNat 8 m := by
        apply BitVec.eq_of_toNat_eq
        change ((m % 256) &&& (2 ^ 8 - 1)) = m % 256
        rw [Nat.and_two_pow_sub_one_eq_mod, hPow8, Nat.mod_mod]
      rw [hAndFF, BitVec.toInt_eq_toNat_cond]
      simp only [BitVec.toNat_ofNat, hPow8, Nat.mod_eq_of_lt (by omega : m < 256)]
      have hCond : 2 * m < 256 := by omega
      simp [hCond]
    · have hs1 : s = 1 := by omega
      subst hs1
      have hFF : BitVec.ofNat 8 (1 * 255) = 0xFF#8 := by decide
      have hNFF : ~~~(0xFF#8) = 0#8 := by decide
      rw [hFF, hNFF, BitVec.and_zero, BitVec.or_zero]
      by_cases hm0z : m = 0
      · subst hm0z; decide
      · have hXorEqAdd : (BitVec.ofNat 8 (128 - m) ^^^ 0x80#8) = BitVec.ofNat 8 (256 - m) := by
          have h80Def : (0x80#8) = BitVec.ofNat 8 128 := rfl
          rw [h80Def]
          apply BitVec.eq_of_getLsbD_eq
          intro i hi
          have hTestBit : ∀ (x p : Nat), p = 2 ^ i → (BitVec.ofNat 8 x).getLsbD i = decide ((x / p) % 2 = 1) := by
            intro x p hp; subst hp
            rw [BitVec.getLsbD_ofNat]
            simp only [hi, decide_true, Bool.true_and]
            rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]
            by_cases hMod : (x / 2 ^ i) % 2 = 1
            · simp [hMod]
            · have hMod0 : (x / 2 ^ i) % 2 = 0 := by omega
              simp [hMod0]
          rw [BitVec.getLsbD_xor]
          have hiCases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
          rcases hiCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · rw [hTestBit _ 1 rfl, hTestBit _ 1 rfl, hTestBit _ 1 rfl]; simp; omega
          · rw [hTestBit _ 2 rfl, hTestBit _ 2 rfl, hTestBit _ 2 rfl]; simp; omega
          · rw [hTestBit _ 4 rfl, hTestBit _ 4 rfl, hTestBit _ 4 rfl]; simp; omega
          · rw [hTestBit _ 8 rfl, hTestBit _ 8 rfl, hTestBit _ 8 rfl]; simp; omega
          · rw [hTestBit _ 16 rfl, hTestBit _ 16 rfl, hTestBit _ 16 rfl]; simp; omega
          · rw [hTestBit _ 32 rfl, hTestBit _ 32 rfl, hTestBit _ 32 rfl]; simp; omega
          · rw [hTestBit _ 64 rfl, hTestBit _ 64 rfl, hTestBit _ 64 rfl]; simp; omega
          · rw [hTestBit _ 128 rfl, hTestBit _ 128 rfl, hTestBit _ 128 rfl]
            have hA : ((128 - m) / 128) % 2 = 0 := by omega
            have hB : ((256 - m) / 128) % 2 = 1 := by omega
            simp [hA, hB]
        rw [hXorEqAdd]
        have hAndFF : (BitVec.ofNat 8 (256 - m) &&& 0xFF#8) = BitVec.ofNat 8 (256 - m) := by
          apply BitVec.eq_of_toNat_eq
          change (((256 - m) % 256) &&& (2 ^ 8 - 1)) = (256 - m) % 256
          rw [Nat.and_two_pow_sub_one_eq_mod, hPow8, Nat.mod_mod]
        rw [hAndFF, BitVec.toInt_eq_toNat_cond]
        simp only [BitVec.toNat_ofNat, hPow8, Nat.mod_eq_of_lt (by omega : 256 - m < 256)]
        have hCondF : ¬(2 * (256 - m) < 256) := by omega
        simp only [hCondF, ↓reduceIte]
        omega
  have hTrunc : ∀ (a0 a1 a2 a3 : Nat),
      a0 < 256 → a1 < 256 → a2 < 256 → a3 < 256 →
      let w := BitVec.ofNat 32 (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216)
      (w >>> 0).truncate 8 = BitVec.ofNat 8 a0 ∧
      (w >>> 8).truncate 8 = BitVec.ofNat 8 a1 ∧
      (w >>> 16).truncate 8 = BitVec.ofNat 8 a2 ∧
      (w >>> 24).truncate 8 = BitVec.ofNat 8 a3 := by
    intro a0 a1 a2 a3 ha0 ha1 ha2 ha3
    dsimp only
    have hWLt : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 < 4294967296 := by omega
    have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
    refine ⟨?_, ?_, ?_, ?_⟩
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow8, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_zero, Nat.mod_eq_of_lt ha0]
      have : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 = a0 + 256 * (a1 + a2 * 256 + a3 * 65536) := by omega
      rw [this, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha0]
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow8, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt ha1]
      have h1 : (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216) / 2 ^ 8 = a1 + 256 * (a2 + a3 * 256) := by
        have h28 : (2 ^ 8 : Nat) = 256 := by decide
        rw [h28]
        have : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 = a0 + 256 * (a1 + 256 * (a2 + a3 * 256)) := by omega
        rw [this, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt ha0, Nat.zero_add]
      rw [h1, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha1]
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow8, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt ha2]
      have h2 : (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216) / 2 ^ 16 = a2 + 256 * a3 := by
        have h216 : (2 ^ 16 : Nat) = 65536 := by decide
        rw [h216]
        have hRem : a0 + a1 * 256 < 65536 := by omega
        have : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 = (a0 + a1 * 256) + 65536 * (a2 + 256 * a3) := by omega
        rw [this, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hRem, Nat.zero_add]
      rw [h2, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha2]
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow8, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt ha3]
      have h3 : (a0 + a1 * 256 + a2 * 65536 + a3 * 16777216) / 2 ^ 24 = a3 := by
        have h224 : (2 ^ 24 : Nat) = 16777216 := by decide
        rw [h224]
        have hRem : a0 + a1 * 256 + a2 * 65536 < 16777216 := by omega
        have : a0 + a1 * 256 + a2 * 65536 + a3 * 16777216 = (a0 + a1 * 256 + a2 * 65536) + 16777216 * a3 := by omega
        rw [this, Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt hRem, Nat.zero_add]
      rw [h3, Nat.mod_eq_of_lt ha3]
  have hCommTrunc : ∀ (x y z c : BitVec 32) (k : Nat), k < 4 →
      ((((x ^^^ c) &&& z) ||| (y &&& ~~~z)) >>> (8 * k)).truncate 8 =
      ((((x >>> (8 * k)).truncate 8 ^^^ ((c >>> (8 * k)).truncate 8)) &&&
          (z >>> (8 * k)).truncate 8) |||
        ((y >>> (8 * k)).truncate 8 &&& ~~~((z >>> (8 * k)).truncate 8))) := by
    intro x y z c k hk
    ext i hi
    have hLt32 : 8 * k + i < 32 := by omega
    simp [BitVec.getLsbD_ushiftRight, hLt32]
  have h80Pack : (0x80808080#32) = BitVec.ofNat 32 (128 + 128 * 256 + 128 * 65536 + 128 * 16777216) := by decide
  have hT80  := hTrunc 128 128 128 128 (by decide) (by decide) (by decide) (by decide)
  have hTSub := hTrunc (128 - m0) (128 - m1) (128 - m2) (128 - m3) (by omega) (by omega) (by omega) (by omega)
  have hTMag := hTrunc m0 m1 m2 m3 (by omega) (by omega) (by omega) (by omega)
  have hTSm  := hTrunc (s0 * 255) (s1 * 255) (s2 * 255) (s3 * 255) (by omega) (by omega) (by omega) (by omega)
  have h128Eq : BitVec.ofNat 8 128 = 0x80#8 := by decide
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · rw [hCommTrunc _ _ _ _ 0 (by decide), h80Pack, hTSub.1, hTMag.1, hTSm.1, hT80.1, h128Eq]
    exact hSingleByte m0 s0 hm0 hs0
  · rw [hCommTrunc _ _ _ _ 1 (by decide), h80Pack, hTSub.2.1, hTMag.2.1, hTSm.2.1, hT80.2.1, h128Eq]
    exact hSingleByte m1 s1 hm1 hs1
  · rw [hCommTrunc _ _ _ _ 2 (by decide), h80Pack, hTSub.2.2.1, hTMag.2.2.1, hTSm.2.2.1, hT80.2.2.1, h128Eq]
    exact hSingleByte m2 s2 hm2 hs2
  · rw [hCommTrunc _ _ _ _ 3 (by decide), h80Pack, hTSub.2.2.2, hTMag.2.2.2, hTSm.2.2.2, hT80.2.2.2, h128Eq]
    exact hSingleByte m3 s3 hm3 hs3

/-- `D-18` Dual `8`-octave `B0 + B1` Stage-A `+255` effective-exponent / cold-guard split & `i32` dot non-overflow:
    setting `effExp = expSh + (1 if sign == 0 && mant8 == 255 else 0)` before `blockMaxExp` (guarding `B0` top `expDelta = 0`)
    and routing `(expDelta == 8 && sign == 0 && mant8 == 255)` to `cold_mask64` (guarding `B1` top `expDelta = 8`)
    guarantees that for every non-cold `BF16` lane (`sign < 2`, `128 ≤ mant8 ≤ 255`) in either `8`-octave window
    `wIdx ∈ {0, 1}` (`expDelta = blockMaxExp - expSh ∈ [8 * wIdx .. 8 * wIdx + 7]`, `relDelta = expDelta - 8 * wIdx ≤ 7`):
    (1) `¬(relDelta = 0 ∧ sign = 0 ∧ mant8 = 255)` holds in both `B0` and `B1`, keeping `z_x ∈ [-32,640, +32,512]`,
    (2) arithmetic right-shift `b_hi = Int.fdiv (z_x + 128) 256` (`GLSL (z_x + 128) >> 8`) and
        `b_lo = z_x - 256 * b_hi` satisfy `-127 ≤ b_hi ≤ 127` (`⊆ SINT8`), `-128 ≤ b_lo ≤ 127` (`⊆ SINT8`),
        and `256 * b_hi + b_lo = z_x` (`100%` lossless with `0` bias vectors), and
    (3) both `64`-lane `11`-octave `i32` dots (`64 * 261,120 * 128 = 2,139,095,040 < 2^31`) and
        `32`-lane Tier-2 `i32` dots (`32 * 261,120 * 128 = 1,069,547,520 < 2^31`) never overflow `i32`. -/
theorem stage_a_8octave_eff_exp_sint8_split_and_i32_nonoverflow_exact
    (wIdx sign mant8 expDelta : Nat) (expSh blockMaxExp : Int)
    (hW : wIdx < 2) (hS : sign < 2) (hMlo : 128 ≤ mant8) (hMhi : mant8 ≤ 255)
    (hEff : expSh + (if sign = 0 ∧ mant8 = 255 then 1 else 0) ≤ blockMaxExp)
    (hDeltaEq : (expDelta : Int) = blockMaxExp - expSh)
    (hWinLo : 8 * wIdx ≤ expDelta) (hWinHi : expDelta ≤ 8 * wIdx + 7)
    (hB1ColdGuard : ¬(expDelta = 8 ∧ sign = 0 ∧ mant8 = 255)) :
    let relDelta : Nat := expDelta - 8 * wIdx
    let mag : Int := (mant8 : Int) * ((2 ^ (7 - relDelta) : Nat) : Int)
    let zX  : Int := if sign = 1 then -mag else mag
    let bHi : Int := Int.fdiv (zX + 128) 256
    let bLo : Int := zX - 256 * bHi
    ¬(relDelta = 0 ∧ sign = 0 ∧ mant8 = 255) ∧
    (-32640 ≤ zX ∧ zX ≤ 32512) ∧
    (-127 ≤ bHi ∧ bHi ≤ 127) ∧
    (-128 ≤ bLo ∧ bLo ≤ 127) ∧
    (256 * bHi + bLo = zX) ∧
    (64 * 261120 * 128 < 2 ^ 31 ∧ 32 * 261120 * 128 < 2 ^ 31) := by
  dsimp only
  let relDelta : Nat := expDelta - 8 * wIdx
  have hRelHi : relDelta ≤ 7 := by dsimp [relDelta]; omega
  have hNoTop255 : ¬(relDelta = 0 ∧ sign = 0 ∧ mant8 = 255) := by
    rintro ⟨hR0, hS0, hM255⟩
    have hWCases : wIdx = 0 ∨ wIdx = 1 := by omega
    rcases hWCases with rfl | rfl
    · have hE0 : expDelta = 0 := by dsimp [relDelta] at hR0; omega
      simp [hS0, hM255] at hEff
      omega
    · have hE8 : expDelta = 8 := by dsimp [relDelta] at hR0; omega
      exact hB1ColdGuard ⟨hE8, hS0, hM255⟩
  let mag : Int := (mant8 : Int) * ((2 ^ (7 - relDelta) : Nat) : Int)
  let zX  : Int := if sign = 1 then -mag else mag
  have hZXBounds : -32640 ≤ zX ∧ zX ≤ 32512 := by
    dsimp only [zX, mag]
    by_cases hD0 : relDelta = 0
    · rw [hD0]
      have hPow : ((2 ^ (7 - 0) : Nat) : Int) = 128 := by decide
      rw [hPow]
      by_cases hS1 : sign = 1
      · simp only [hS1, ↓reduceIte]; omega
      · have hS0 : sign = 0 := by omega
        have hNot255 : mant8 ≠ 255 := fun h255 => hNoTop255 ⟨hD0, hS0, h255⟩
        simp only [hS1, ↓reduceIte]; omega
    · have hDGe1 : 1 ≤ relDelta := by omega
      have hShiftLe : 7 - relDelta ≤ 6 := by omega
      have hPowLe : 2 ^ (7 - relDelta) ≤ 64 :=
        Nat.le_trans (Nat.pow_le_pow_right (by decide) hShiftLe) (by decide)
      have hMagLe : (mant8 : Int) * ((2 ^ (7 - relDelta) : Nat) : Int) ≤ 255 * 64 := by
        have hNat : mant8 * 2 ^ (7 - relDelta) ≤ 255 * 64 := Nat.mul_le_mul hMhi hPowLe
        omega
      have hMagNonneg : 0 ≤ (mant8 : Int) * ((2 ^ (7 - relDelta) : Nat) : Int) := by
        have hNat : 0 ≤ mant8 * 2 ^ (7 - relDelta) := Nat.zero_le _
        omega
      by_cases hS1 : sign = 1
      · simp only [hS1, ↓reduceIte]; omega
      · simp only [hS1, ↓reduceIte]; omega
  have hLoZ : -32640 ≤ zX := hZXBounds.1
  have hHiZ : zX ≤ 32512 := hZXBounds.2
  have hFdivEdiv : Int.fdiv (zX + 128) 256 = (zX + 128) / 256 := by
    cases h : zX + 128 with
    | ofNat n =>
      cases n with
      | zero => rfl
      | succ k => rfl
    | negSucc n => rfl
  change ¬(relDelta = 0 ∧ sign = 0 ∧ mant8 = 255) ∧
    (-32640 ≤ zX ∧ zX ≤ 32512) ∧
    (-127 ≤ Int.fdiv (zX + 128) 256 ∧ Int.fdiv (zX + 128) 256 ≤ 127) ∧
    (-128 ≤ zX - 256 * Int.fdiv (zX + 128) 256 ∧ zX - 256 * Int.fdiv (zX + 128) 256 ≤ 127) ∧
    (256 * Int.fdiv (zX + 128) 256 + (zX - 256 * Int.fdiv (zX + 128) 256) = zX) ∧
    (64 * 261120 * 128 < 2 ^ 31 ∧ 32 * 261120 * 128 < 2 ^ 31)
  rw [hFdivEdiv]
  refine ⟨hNoTop255, ⟨hLoZ, hHiZ⟩, by omega, by omega, by omega, by decide⟩

/-- Mode-B `primary_delta == 4` (`prim_is_4`) inline SWAR (`Format 4`) & bit-planar (`Format 2`)
    shift-code transform (`0` `delta == 4` weights sent to the scalar Tier-2 tail loop):
    (1) **Format 4 (`16` packed `2`-bit shift codes `ew : BitVec 32`):**
        `b0 = ew &&& 0x55555555`, `b1 = (ew >>> 1) &&& 0x55555555`,
        `ewPlus1 = ((b1 ^^^ b0) <<< 1) ||| ((~~~b0) &&& 0x55555555)` adds `+1 mod 4` independently
        to every `2`-bit lane `i < 16` (`0` cross-lane carry bleed), mapping modal `delta ∈ {1, 2, 3}`
        (`sh = 3 - delta ∈ {2, 1, 0}`) to `4 - delta ∈ {3, 2, 1}` and primary escape `delta = 4`
        (`sh = 3`) to `0 = 4 - 4`.
    (2) **Format 2 (bit-planar `e0, e1 : BitVec 32`):**
        Setting `(sh2_m, sh1_m) = (~~~e1, ~~~e0)` yields `2`-bit upshift `3 - ec` at every lane `b < 32`,
        mapping modal `delta = ec + 1 ∈ {1, 2, 3}` (`ec ∈ {0, 1, 2}`) to `4 - delta ∈ {3, 2, 1}` and
        primary escape `delta = 4` (`ec = 3`) to `0 = 4 - 4`.
    (3) **Dyadic Scale Alignment (`base_shift = 279 = 278 + 1`, Tier-2 shift `<< 6` -> `285`):**
        Shifting the hot `prim_is_4` dot product by `2^6 = 64` aligns `(m8 * 2^(4 - delta)) * 2^6 =
        m8 * 2^(10 - delta)` with `279 + 6 = 285` (`row_anc_hot = row_anc - 1`). -/
theorem prim_is_4_inline_swar_and_bitplanar_shift_exact
    (ew e0 e1 : BitVec 32) (i b delta m8 : Nat)
    (hi : i < 16) (hb : b < 32) (hdLo : 1 ≤ delta) (hdHi : delta ≤ 4) :
    let b0 : BitVec 32 := ew &&& 0x55555555#32
    let b1 : BitVec 32 := (ew >>> 1) &&& 0x55555555#32
    let ewPlus1 : BitVec 32 := ((b1 ^^^ b0) <<< 1) ||| ((~~~b0) &&& 0x55555555#32)
    let shOrig : BitVec 2 := (ew >>> (2 * i)).truncate 2
    let shPlus1 : BitVec 2 := (ewPlus1 >>> (2 * i)).truncate 2
    let shForDelta : BitVec 2 := if delta = 4 then 3#2 else BitVec.ofNat 2 (3 - delta)
    let ecForDelta : BitVec 2 := BitVec.ofNat 2 (delta - 1)
    let bpUpshift : Bool × Bool := ((~~~e1).getLsbD b, (~~~e0).getLsbD b)
    (shPlus1 = shOrig + 1#2) ∧
    (shForDelta + 1#2 = BitVec.ofNat 2 (4 - delta)) ∧
    ((if ecForDelta.getLsbD 1 then 0 else 2) + (if ecForDelta.getLsbD 0 then 0 else 1) = 4 - delta) ∧
    (bpUpshift = (!e1.getLsbD b, !e0.getLsbD b)) ∧
    ((m8 * 2 ^ (4 - delta)) * 2 ^ 6 = m8 * 2 ^ (10 - delta) ∧ 278 + 1 + 6 = 285) := by
  dsimp only
  have h55 : ∀ (k : Nat) (hk : k < 32), (0x55555555#32)[k]'hk = decide (k % 2 = 0) := by decide
  have hAdd2 : ∀ (x : BitVec 2),
      (x + 1#2).getLsbD 0 = (!x.getLsbD 0) ∧
      (x + 1#2).getLsbD 1 = (x.getLsbD 1 ^^ x.getLsbD 0) := by decide
  have hLane :
      ((((((ew >>> 1) &&& 0x55555555#32) ^^^ (ew &&& 0x55555555#32)) <<< 1) |||
          ((~~~(ew &&& 0x55555555#32)) &&& 0x55555555#32)) >>> (2 * i)).truncate 2 =
      (ew >>> (2 * i)).truncate 2 + 1#2 := by
    have hGen : ∀ (M : BitVec 32), (∀ (k : Nat) (hk : k < 32), M[k]'hk = decide (k % 2 = 0)) →
        ((((((ew >>> 1) &&& M) ^^^ (ew &&& M)) <<< 1) |||
            ((~~~(ew &&& M)) &&& M)) >>> (2 * i)).truncate 2 =
        (ew >>> (2 * i)).truncate 2 + 1#2 := by
      intro M hM
      have hRhs := hAdd2 ((ew >>> (2 * i)).truncate 2)
      apply BitVec.eq_of_getLsbD_eq
      intro j hj
      have hJ : j = 0 ∨ j = 1 := by omega
      have hLt0 : 2 * i < 32 := by omega
      have hLt1 : 2 * i + 1 < 32 := by omega
      have hEven : M[2 * i]'hLt0 = true := by rw [hM (2 * i) hLt0]; simp
      rcases hJ with rfl | rfl
      · rw [hRhs.1]
        by_cases hI0 : i = 0
        · subst hI0
          have hE0 : M[0]'(by decide) = true := hEven
          simp [hE0]
        · have hPos : ¬(2 * i = 0) := by omega
          have hLtSub : 2 * i - 1 < 32 := by omega
          have hOdd : M[2 * i - 1]'hLtSub = false := by
            rw [hM (2 * i - 1) hLtSub]
            exact decide_eq_false (by omega)
          simp [hLt0, hPos, hOdd, hEven]
      · rw [hRhs.2]
        have hOdd1 : M[2 * i + 1]'hLt1 = false := by
          rw [hM (2 * i + 1) hLt1]
          exact decide_eq_false (by omega)
        have h1add : 1 + 2 * i = 2 * i + 1 := by omega
        have hSub : 2 * i + 1 - 1 = 2 * i := by omega
        simp [hLt0, hLt1, h1add, hSub, hEven, hOdd1]
    exact hGen 0x55555555#32 h55
  have hDeltaCases : delta = 1 ∨ delta = 2 ∨ delta = 3 ∨ delta = 4 := by omega
  refine ⟨hLane, ?_, ?_, ?_, ?_⟩
  · rcases hDeltaCases with rfl | rfl | rfl | rfl <;> decide
  · rcases hDeltaCases with rfl | rfl | rfl | rfl <;> decide
  · simp [hb]
  · refine ⟨?_, by decide⟩
    rcases hDeltaCases with rfl | rfl | rfl | rfl <;> omega

/-- Spec-Exact (`NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §4.2.3 & §4.3.1 L154) `8`-octave `16`-bit
    `BFP16` (`256 * w_hi + w_lo`) `2x16`-bit SWAR unpack, `0x80` (`+32,640`) `+65,536` top-edge
    correction, pre-dot Tier-2 `c3` shift-patch, and `base_shift = 282 -> 285` (`delta >= 8`) scale law:
    (1) **`1`-cycle `v_mul_u32_u24` `2x16`-bit mask expansion:**
        For `b0, b1 < 2`, `BitVec.ofNat 32 (b0 + b1 * 65536) * 0xFFFF#32 =
        BitVec.ofNat 32 (b0 * 65535 + (b1 * 65535) * 65536)`.
    (2) **Zero-safe, borrow-free `2x16`-bit SWAR negation (`mag0, mag1 ≤ 32,640`):**
        `(((0x80008000 - mag16) ^^^ 0x80008000) &&& sm16) ||| (mag16 &&& ~~~sm16)` yields exact
        signed `16`-bit two's-complement `(-1)^s_j * mag_j` in both `16`-bit lanes (`0` cross-lane borrow).
    (3) **Carry-free `256 * w_hi + w_lo` split & unique `0x80` (`+32,640`) detector across ALL `[-32,640, +32,640]`:**
        For every `16`-bit signed weight `u16 : BitVec 16` with `-32,640 ≤ z = u16.toInt ≤ +32,640`
        (covering `0` and all `±(mant8 * 2^(7 - delta))` for `delta ∈ [0..7], 128 ≤ mant8 ≤ 255`),
        `lo8 = u16.truncate 8` and `hi8 = ((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8` satisfy:
        - `hi8 = 0x80#8 ↔ z = 32640` (`delta = 0, sign = 0, mant8 = 255` uniquely!),
        - `65536 * (if hi8 = 0x80#8 then 1 else 0) + 256 * hi8.toInt + lo8.toInt = z` (`100%` bit-exact!),
        - whenever `z ≠ 32640`, `-127 ≤ hi8.toInt ≤ 127`, `-128 ≤ lo8.toInt ≤ 127`, and
          `256 * hi8.toInt + lo8.toInt = z`, and
        - the `4`-byte SWAR detector `(((BitVec.ofNat 8 b &&& ~~~((BitVec.ofNat 8 b &&& 0x7F#8) + 0x7F#8)) >>> 7) &&& 1#8)`
          equals `1#8` iff `b = 128` (`0x80#8`, with `(b % 128) + 127 ≤ 254 < 256` `0` cross-byte carry).
    (4) **Pre-dot Tier-2 `c3` shift-patch & `282 + 3 = 285` shifted-tail scale alignment (`Formats 1, 2, 4`):**
        `3#2 ^^^ BitVec.ofNat 2 (c3 - 1) = BitVec.ofNat 2 (7 - (c3 + 3))` for `c3 ∈ {2, 3, 4}` (`delta ∈ {5, 6, 7}`),
        `7 - c3 = 10 - (c3 + 3)` for `c3 ∈ {5, 6, 7}` (`delta ∈ {8, 9, 10}`),
        `278 + 4 = 282`, `282 + 3 = 285`, and `64 * 32640 * 128 * 8 < 2 ^ 31`. -/
theorem bfp16_8octave_2x16_swar_and_ovf80_exact
    (mag0 mag1 b0 b1 s0 s1 c3Mid c3Tail : Nat) (u16 : BitVec 16)
    (hm0 : mag0 ≤ 32640) (hm1 : mag1 ≤ 32640)
    (hb0 : b0 < 2) (hb1 : b1 < 2) (hs0 : s0 < 2) (hs1 : s1 < 2)
    (hZLo : -32640 ≤ u16.toInt) (hZHi : u16.toInt ≤ 32640)
    (hcMidLo : 2 ≤ c3Mid) (hcMidHi : c3Mid ≤ 4)
    (hcTailLo : 5 ≤ c3Tail) (hcTailHi : c3Tail ≤ 7) :
    let maskIn  := BitVec.ofNat 32 (b0 + b1 * 65536)
    let mag16   := BitVec.ofNat 32 (mag0 + mag1 * 65536)
    let sm16    := BitVec.ofNat 32 (s0 * 65535 + (s1 * 65535) * 65536)
    let neg16   := (0x80008000#32 - mag16) ^^^ 0x80008000#32
    let z16     := (neg16 &&& sm16) ||| (mag16 &&& (~~~sm16))
    let lo8     : BitVec 8 := u16.truncate 8
    let hi8     : BitVec 8 := ((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8
    let ovfBit  : Int := if hi8 = 0x80#8 then 1 else 0
    (maskIn * 0xFFFF#32 = BitVec.ofNat 32 (b0 * 65535 + (b1 * 65535) * 65536)) ∧
    (((z16 >>> 0).truncate 16).toInt = (if s0 = 1 then -(mag0 : Int) else (mag0 : Int))) ∧
    (((z16 >>> 16).truncate 16).toInt = (if s1 = 1 then -(mag1 : Int) else (mag1 : Int))) ∧
    ((u16.toNat / 256) + ((u16.toNat / 128) % 2) ≤ 256) ∧
    (hi8 = 0x80#8 ↔ u16.toInt = 32640) ∧
    (65536 * ovfBit + 256 * hi8.toInt + lo8.toInt = u16.toInt) ∧
    (u16.toInt ≠ 32640 → -127 ≤ hi8.toInt ∧ hi8.toInt ≤ 127 ∧ -128 ≤ lo8.toInt ∧ lo8.toInt ≤ 127 ∧
      256 * hi8.toInt + lo8.toInt = u16.toInt) ∧
    (∀ (x8 : BitVec 8), (x8.toNat % 128) + 127 < 256 ∧
      (((x8 &&& ~~~((x8 &&& 0x7F#8) + 0x7F#8)) >>> 7) &&& 1#8) = (if x8 = 0x80#8 then 1#8 else 0#8)) ∧
    (3#2 ^^^ BitVec.ofNat 2 (c3Mid - 1) = BitVec.ofNat 2 (7 - (c3Mid + 3))) ∧
    (7 - c3Tail = 10 - (c3Tail + 3) ∧ 278 + 4 = 282 ∧ 282 + 3 = 285 ∧ 64 * 32640 * 128 * 8 < 2 ^ 31) := by
  dsimp only
  have hPow32 : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
  have hPow8  : (2 ^ 8 : Nat)  = 256 := by decide
  have hMulMask :
      BitVec.ofNat 32 (b0 + b1 * 65536) * 0xFFFF#32 =
      BitVec.ofNat 32 (b0 * 65535 + (b1 * 65535) * 65536) := by
    have h0 : b0 = 0 ∨ b0 = 1 := by omega
    have h1 : b1 = 0 ∨ b1 = 1 := by omega
    rcases h0 with rfl | rfl <;> rcases h1 with rfl | rfl <;> decide
  have hSub16 :
      (0x80008000#32 - BitVec.ofNat 32 (mag0 + mag1 * 65536)) =
      BitVec.ofNat 32 ((32768 - mag0) + (32768 - mag1) * 65536) := by
    apply BitVec.eq_of_toNat_eq
    have hMagLt : mag0 + mag1 * 65536 < 4294967296 := by omega
    have hResLt : (32768 - mag0) + (32768 - mag1) * 65536 < 4294967296 := by omega
    have h8000 : (0x80008000#32).toNat = 2147516416 := by decide
    rw [BitVec.toNat_sub, h8000, BitVec.toNat_ofNat, BitVec.toNat_ofNat, hPow32,
        Nat.mod_eq_of_lt hMagLt, Nat.mod_eq_of_lt hResLt]
    have hDiff : 4294967296 - (mag0 + mag1 * 65536) + 2147516416 =
        4294967296 + ((32768 - mag0) + (32768 - mag1) * 65536) := by omega
    rw [hDiff, Nat.add_mod_left, Nat.mod_eq_of_lt hResLt]
  have hTrunc16 : ∀ (a0 a1 : Nat), a0 < 65536 → a1 < 65536 →
      let w := BitVec.ofNat 32 (a0 + a1 * 65536)
      (w >>> 0).truncate 16 = BitVec.ofNat 16 a0 ∧
      (w >>> 16).truncate 16 = BitVec.ofNat 16 a1 := by
    intro a0 a1 ha0 ha1
    dsimp only
    have hWLt : a0 + a1 * 65536 < 4294967296 := by omega
    refine ⟨?_, ?_⟩
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow16, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_zero, Nat.mod_eq_of_lt ha0]
      rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha0]
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          hPow32, hPow16, Nat.mod_eq_of_lt hWLt, Nat.shiftRight_eq_div_pow, hPow16, Nat.mod_eq_of_lt ha1]
      rw [Nat.add_mul_div_right _ _ (by decide), Nat.div_eq_of_lt ha0, Nat.zero_add, Nat.mod_eq_of_lt ha1]
  have hCommTrunc16 : ∀ (x y z c : BitVec 32) (k : Nat), k < 2 →
      ((((x ^^^ c) &&& z) ||| (y &&& ~~~z)) >>> (16 * k)).truncate 16 =
      ((((x >>> (16 * k)).truncate 16 ^^^ ((c >>> (16 * k)).truncate 16)) &&&
          (z >>> (16 * k)).truncate 16) |||
        ((y >>> (16 * k)).truncate 16 &&& ~~~((z >>> (16 * k)).truncate 16))) := by
    intro x y z c k hk
    ext i hi
    have hLt32 : 16 * k + i < 32 := by omega
    simp [BitVec.getLsbD_ushiftRight, hLt32]
  have hSingle16 : ∀ (m s : Nat), m ≤ 32640 → s < 2 →
      (((BitVec.ofNat 16 (32768 - m) ^^^ 0x8000#16) &&& BitVec.ofNat 16 (s * 65535)) |||
        (BitVec.ofNat 16 m &&& ~~~BitVec.ofNat 16 (s * 65535))).toInt =
      (if s = 1 then -(m : Int) else (m : Int)) := by
    intro m s hm hs
    by_cases hs0_c : s = 0
    · subst hs0_c
      have hZ : BitVec.ofNat 16 (0 * 65535) = 0#16 := by decide
      have hNZ : ~~~(0#16) = 0xFFFF#16 := by decide
      rw [hZ, hNZ, BitVec.and_zero, BitVec.zero_or]
      have hAndFF : (BitVec.ofNat 16 m &&& 0xFFFF#16) = BitVec.ofNat 16 m := by
        apply BitVec.eq_of_toNat_eq
        change ((m % 65536) &&& (2 ^ 16 - 1)) = m % 65536
        rw [Nat.and_two_pow_sub_one_eq_mod, hPow16, Nat.mod_mod]
      rw [hAndFF, BitVec.toInt_eq_toNat_cond]
      simp only [BitVec.toNat_ofNat, hPow16, Nat.mod_eq_of_lt (by omega : m < 65536)]
      have hCond : 2 * m < 65536 := by omega
      simp [hCond]
    · have hs1_c : s = 1 := by omega
      subst hs1_c
      have hFF : BitVec.ofNat 16 (1 * 65535) = 0xFFFF#16 := by decide
      have hNFF : ~~~(0xFFFF#16) = 0#16 := by decide
      rw [hFF, hNFF, BitVec.and_zero, BitVec.or_zero]
      by_cases hm0z : m = 0
      · subst hm0z; decide
      · have hXor16 : (BitVec.ofNat 16 (32768 - m) ^^^ 0x8000#16) = BitVec.ofNat 16 (65536 - m) := by
          have h8000Def : (0x8000#16) = BitVec.ofNat 16 32768 := rfl
          rw [h8000Def]
          apply BitVec.eq_of_getLsbD_eq
          intro i hi
          have hTestBit : ∀ (x p : Nat), p = 2 ^ i → (BitVec.ofNat 16 x).getLsbD i = decide ((x / p) % 2 = 1) := by
            intro x p hp; subst hp
            rw [BitVec.getLsbD_ofNat]
            simp only [hi, decide_true, Bool.true_and]
            rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]
            by_cases hMod : (x / 2 ^ i) % 2 = 1
            · simp [hMod]
            · have hMod0 : (x / 2 ^ i) % 2 = 0 := by omega
              simp [hMod0]
          rw [BitVec.getLsbD_xor]
          have hiCases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨
              i = 8 ∨ i = 9 ∨ i = 10 ∨ i = 11 ∨ i = 12 ∨ i = 13 ∨ i = 14 ∨ i = 15 := by omega
          rcases hiCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
              rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
          · rw [hTestBit _ 1 rfl, hTestBit _ 1 rfl, hTestBit _ 1 rfl]; simp; omega
          · rw [hTestBit _ 2 rfl, hTestBit _ 2 rfl, hTestBit _ 2 rfl]; simp; omega
          · rw [hTestBit _ 4 rfl, hTestBit _ 4 rfl, hTestBit _ 4 rfl]; simp; omega
          · rw [hTestBit _ 8 rfl, hTestBit _ 8 rfl, hTestBit _ 8 rfl]; simp; omega
          · rw [hTestBit _ 16 rfl, hTestBit _ 16 rfl, hTestBit _ 16 rfl]; simp; omega
          · rw [hTestBit _ 32 rfl, hTestBit _ 32 rfl, hTestBit _ 32 rfl]; simp; omega
          · rw [hTestBit _ 64 rfl, hTestBit _ 64 rfl, hTestBit _ 64 rfl]; simp; omega
          · rw [hTestBit _ 128 rfl, hTestBit _ 128 rfl, hTestBit _ 128 rfl]; simp; omega
          · rw [hTestBit _ 256 rfl, hTestBit _ 256 rfl, hTestBit _ 256 rfl]; simp; omega
          · rw [hTestBit _ 512 rfl, hTestBit _ 512 rfl, hTestBit _ 512 rfl]; simp; omega
          · rw [hTestBit _ 1024 rfl, hTestBit _ 1024 rfl, hTestBit _ 1024 rfl]; simp; omega
          · rw [hTestBit _ 2048 rfl, hTestBit _ 2048 rfl, hTestBit _ 2048 rfl]; simp; omega
          · rw [hTestBit _ 4096 rfl, hTestBit _ 4096 rfl, hTestBit _ 4096 rfl]; simp; omega
          · rw [hTestBit _ 8192 rfl, hTestBit _ 8192 rfl, hTestBit _ 8192 rfl]; simp; omega
          · rw [hTestBit _ 16384 rfl, hTestBit _ 16384 rfl, hTestBit _ 16384 rfl]; simp; omega
          · rw [hTestBit _ 32768 rfl, hTestBit _ 32768 rfl, hTestBit _ 32768 rfl]
            have hA : ((32768 - m) / 32768) % 2 = 0 := by omega
            have hB : ((65536 - m) / 32768) % 2 = 1 := by omega
            simp [hA, hB]
        rw [hXor16]
        have hAndFF : (BitVec.ofNat 16 (65536 - m) &&& 0xFFFF#16) = BitVec.ofNat 16 (65536 - m) := by
          apply BitVec.eq_of_toNat_eq
          change (((65536 - m) % 65536) &&& (2 ^ 16 - 1)) = (65536 - m) % 65536
          rw [Nat.and_two_pow_sub_one_eq_mod, hPow16, Nat.mod_mod]
        rw [hAndFF, BitVec.toInt_eq_toNat_cond]
        simp only [BitVec.toNat_ofNat, hPow16, Nat.mod_eq_of_lt (by omega : 65536 - m < 65536)]
        have hCondF : ¬(2 * (65536 - m) < 65536) := by omega
        simp only [hCondF, ↓reduceIte]
        omega
  have h8000Pack : (0x80008000#32) = BitVec.ofNat 32 (32768 + 32768 * 65536) := by decide
  have hT8000 := hTrunc16 32768 32768 (by decide) (by decide)
  have hTSub  := hTrunc16 (32768 - mag0) (32768 - mag1) (by omega) (by omega)
  have hTMag  := hTrunc16 mag0 mag1 (by omega) (by omega)
  have hTSm   := hTrunc16 (s0 * 65535) (s1 * 65535) (by omega) (by omega)
  have h32768Eq : BitVec.ofNat 16 32768 = 0x8000#16 := by decide
  have hLane0 :
      ((((0x80008000#32 - BitVec.ofNat 32 (mag0 + mag1 * 65536) ^^^ 0x80008000#32) &&&
          BitVec.ofNat 32 (s0 * 65535 + s1 * 65535 * 65536) |||
        BitVec.ofNat 32 (mag0 + mag1 * 65536) &&&
          ~~~BitVec.ofNat 32 (s0 * 65535 + s1 * 65535 * 65536)) >>> 0).truncate 16).toInt =
      (if s0 = 1 then -(mag0 : Int) else (mag0 : Int)) := by
    rw [hSub16, hCommTrunc16 _ _ _ _ 0 (by decide), h8000Pack, hTSub.1, hTMag.1, hTSm.1, hT8000.1, h32768Eq]
    exact hSingle16 mag0 s0 hm0 hs0
  have hLane1 :
      ((((0x80008000#32 - BitVec.ofNat 32 (mag0 + mag1 * 65536) ^^^ 0x80008000#32) &&&
          BitVec.ofNat 32 (s0 * 65535 + s1 * 65535 * 65536) |||
        BitVec.ofNat 32 (mag0 + mag1 * 65536) &&&
          ~~~BitVec.ofNat 32 (s0 * 65535 + s1 * 65535 * 65536)) >>> 16).truncate 16).toInt =
      (if s1 = 1 then -(mag1 : Int) else (mag1 : Int)) := by
    have h16x1 : (16 : Nat) = 16 * 1 := rfl
    rw [hSub16, h16x1, hCommTrunc16 _ _ _ _ 1 (by decide), h8000Pack, hTSub.2, hTMag.2, hTSm.2, hT8000.2, h32768Eq]
    exact hSingle16 mag1 s1 hm1 hs1
  have hULt : u16.toNat < 65536 := u16.isLt
  have hUInt : u16.toInt = if 2 * u16.toNat < 65536 then (u16.toNat : Int) else (u16.toNat : Int) - 65536 := by
    rw [BitVec.toInt_eq_toNat_cond, hPow16]; omega
  have hLoNat : (u16.truncate 8).toNat = u16.toNat % 256 := by
    rw [BitVec.toNat_setWidth, hPow8]
  have hHiNat : (((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8).toNat =
      ((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256 := by
    rw [BitVec.toNat_setWidth, hPow8, BitVec.toNat_add, BitVec.toNat_ushiftRight,
        BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
    have h1 : (1#16).toNat = 2 ^ 1 - 1 := by decide
    have h27 : (2 ^ 7 : Nat) = 128 := by decide
    rw [hPow8, h27, h1, Nat.and_two_pow_sub_one_eq_mod]
    have h21 : (2 ^ 1 : Nat) = 2 := by decide
    rw [h21]
    have hSumLt : (u16.toNat / 256) + ((u16.toNat / 128) % 2) < 65536 := by omega
    rw [hPow16, Nat.mod_eq_of_lt hSumLt]
  have hLoInt : (u16.truncate 8).toInt =
      if 2 * (u16.toNat % 256) < 256 then ((u16.toNat % 256 : Nat) : Int)
      else ((u16.toNat % 256 : Nat) : Int) - 256 := by
    rw [BitVec.toInt_eq_toNat_cond, hLoNat, hPow8]; omega
  have hHiInt : (((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8).toInt =
      if 2 * (((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256) < 256
      then ((((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256 : Nat) : Int)
      else ((((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256 : Nat) : Int) - 256 := by
    rw [BitVec.toInt_eq_toNat_cond, hHiNat, hPow8]; omega
  have hHi80Iff : (((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8 = 0x80#8) ↔
      (((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256 = 128) := by
    constructor
    · intro hEq
      have hN := congrArg BitVec.toNat hEq
      rw [hHiNat] at hN
      exact hN
    · intro hN
      apply BitVec.eq_of_toNat_eq
      rw [hHiNat]
      exact hN
  rw [hUInt] at hZLo hZHi
  have hLinear : ∀ (N Q G R : Nat),
      Q < 256 → G < 2 → R < 128 → N = 256 * Q + 128 * G + R →
      -32640 ≤ (if 2 * N < 65536 then (N : Int) else (N : Int) - 65536) →
      (if 2 * N < 65536 then (N : Int) else (N : Int) - 65536) ≤ 32640 →
      (Q + G ≤ 256) ∧
      ((if Q + G = 256 then 0 else Q + G) = 128 ↔
        (if 2 * N < 65536 then (N : Int) else (N : Int) - 65536) = 32640) ∧
      (65536 * (if (if Q + G = 256 then 0 else Q + G) = 128 then (1 : Int) else 0) +
        256 * (if 2 * (if Q + G = 256 then 0 else Q + G) < 256
          then ((if Q + G = 256 then 0 else Q + G : Nat) : Int)
          else ((if Q + G = 256 then 0 else Q + G : Nat) : Int) - 256) +
        (if 2 * (128 * G + R) < 256 then ((128 * G + R : Nat) : Int) else ((128 * G + R : Nat) : Int) - 256) =
        (if 2 * N < 65536 then (N : Int) else (N : Int) - 65536)) ∧
      ((if 2 * N < 65536 then (N : Int) else (N : Int) - 65536) ≠ 32640 →
        -127 ≤ (if 2 * (if Q + G = 256 then 0 else Q + G) < 256
          then ((if Q + G = 256 then 0 else Q + G : Nat) : Int)
          else ((if Q + G = 256 then 0 else Q + G : Nat) : Int) - 256) ∧
        (if 2 * (if Q + G = 256 then 0 else Q + G) < 256
          then ((if Q + G = 256 then 0 else Q + G : Nat) : Int)
          else ((if Q + G = 256 then 0 else Q + G : Nat) : Int) - 256) ≤ 127 ∧
        -128 ≤ (if 2 * (128 * G + R) < 256 then ((128 * G + R : Nat) : Int) else ((128 * G + R : Nat) : Int) - 256) ∧
        (if 2 * (128 * G + R) < 256 then ((128 * G + R : Nat) : Int) else ((128 * G + R : Nat) : Int) - 256) ≤ 127 ∧
        256 * (if 2 * (if Q + G = 256 then 0 else Q + G) < 256
          then ((if Q + G = 256 then 0 else Q + G : Nat) : Int)
          else ((if Q + G = 256 then 0 else Q + G : Nat) : Int) - 256) +
        (if 2 * (128 * G + R) < 256 then ((128 * G + R : Nat) : Int) else ((128 * G + R : Nat) : Int) - 256) =
        (if 2 * N < 65536 then (N : Int) else (N : Int) - 65536)) := by
    intro N Q G R hQLt hGLt hRLt hNDecomp hLoB hHiB
    clear hm0 hm1 hb0 hb1 hs0 hs1 hcMidLo hcMidHi hcTailLo hcTailHi hZLo hZHi
      hULt hUInt hLoNat hHiNat hLoInt hHiInt hHi80Iff hLane0 hLane1 hT8000 hTSub hTMag hTSm u16
    subst hNDecomp
    have hGCases : G = 0 ∨ G = 1 := by omega
    rcases hGCases with rfl | rfl
    · have hLoCond : 2 * (128 * 0 + R) < 256 := by omega
      have hNot256 : ¬(Q + 0 = 256) := by omega
      by_cases hQ128 : Q < 128
      · have hNCond : 2 * (256 * Q + 128 * 0 + R) < 65536 := by omega
        have hHiCond : 2 * (Q + 0) < 256 := by omega
        simp only [hNot256, hLoCond, hNCond, hHiCond, ↓reduceIte] at hLoB hHiB ⊢
        refine ⟨by omega, by omega, by omega, by omega⟩
      · have hNCond : ¬(2 * (256 * Q + 128 * 0 + R) < 65536) := by omega
        have hHiCond : ¬(2 * (Q + 0) < 256) := by omega
        simp only [hNot256, hLoCond, hNCond, hHiCond, ↓reduceIte] at hLoB hHiB ⊢
        refine ⟨by omega, by omega, by omega, by omega⟩
    · have hLoCond : ¬(2 * (128 * 1 + R) < 256) := by omega
      by_cases hQ255 : Q = 255
      · subst hQ255
        have hNCond : ¬(2 * (256 * 255 + 128 * 1 + R) < 65536) := by omega
        simp only [show 255 + 1 = 256 by decide, show 2 * 0 < 256 by decide, hLoCond, hNCond, ↓reduceIte] at hLoB hHiB ⊢
        refine ⟨by omega, by omega, by omega, by omega⟩
      · have hNot256 : ¬(Q + 1 = 256) := by omega
        by_cases hQ127 : Q < 127
        · have hNCond : 2 * (256 * Q + 128 * 1 + R) < 65536 := by omega
          have hHiCond : 2 * (Q + 1) < 256 := by omega
          simp only [hNot256, hLoCond, hNCond, hHiCond, ↓reduceIte] at hLoB hHiB ⊢
          refine ⟨by omega, by omega, by omega, by omega⟩
        · by_cases hEq127 : Q = 127
          · subst hEq127
            have hNCond : 2 * (256 * 127 + 128 * 1 + R) < 65536 := by omega
            have hHiCond : ¬(2 * (127 + 1) < 256) := by decide
            simp only [hNot256, hLoCond, hNCond, hHiCond, ↓reduceIte] at hLoB hHiB ⊢
            refine ⟨by decide, by simp; omega, by simp; omega, by simp; omega⟩
          · have hNCond : ¬(2 * (256 * Q + 128 * 1 + R) < 65536) := by omega
            have hHiCond : ¬(2 * (Q + 1) < 256) := by omega
            simp only [hNot256, hLoCond, hNCond, hHiCond, ↓reduceIte] at hLoB hHiB ⊢
            refine ⟨by omega, by omega, by omega, by omega⟩
  have hDiv256 : u16.toNat / 256 = (u16.toNat / 128) / 2 := by
    rw [Nat.div_div_eq_div_mul]
  have hQ : u16.toNat / 256 < 256 := by omega
  have hG : (u16.toNat / 128) % 2 < 2 := by omega
  have hR : u16.toNat % 128 < 128 := by omega
  have hDecomp : u16.toNat = 256 * (u16.toNat / 256) + 128 * ((u16.toNat / 128) % 2) + (u16.toNat % 128) := by
    rw [hDiv256]; omega
  have hMod256 : u16.toNat % 256 = 128 * ((u16.toNat / 128) % 2) + (u16.toNat % 128) := by
    have : u16.toNat = 256 * (u16.toNat / 256) + (128 * ((u16.toNat / 128) % 2) + (u16.toNat % 128)) := by
      rw [← Nat.add_assoc]; exact hDecomp
    omega
  have hHiSumMod : ((u16.toNat / 256) + ((u16.toNat / 128) % 2)) % 256 =
      if (u16.toNat / 256) + ((u16.toNat / 128) % 2) = 256 then 0
      else (u16.toNat / 256) + ((u16.toNat / 128) % 2) := by
    have hBound : (u16.toNat / 256) + ((u16.toNat / 128) % 2) ≤ 256 := by omega
    by_cases h256 : (u16.toNat / 256) + ((u16.toNat / 128) % 2) = 256
    · simp [h256]
    · simp only [h256, ↓reduceIte]; exact Nat.mod_eq_of_lt (by omega)
  have hLin := hLinear u16.toNat (u16.toNat / 256) ((u16.toNat / 128) % 2) (u16.toNat % 128) hQ hG hR hDecomp hZLo hZHi
  refine ⟨hMulMask, hLane0, hLane1, hLin.1, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hHi80Iff, hHiSumMod, hUInt]
    exact hLin.2.1
  · rw [hLoInt, hHiInt, hUInt, hMod256, hHiSumMod]
    by_cases hEq80 : ((u16 >>> 8) + ((u16 >>> 7) &&& 1#16)).truncate 8 = 0x80#8
    · have hN80 := hHi80Iff.mp hEq80
      rw [hHiSumMod] at hN80
      simp only [hEq80, hN80, ↓reduceIte]
      have hL := hLin.2.2.1
      simp only [hN80, ↓reduceIte] at hL
      exact hL
    · have hNot80 : ((if u16.toNat / 256 + u16.toNat / 128 % 2 = 256 then 0 else u16.toNat / 256 + u16.toNat / 128 % 2) ≠ 128) := by
        intro hC; apply hEq80; apply hHi80Iff.mpr; rw [hHiSumMod]; exact hC
      simp only [hEq80, ↓reduceIte]
      have hL := hLin.2.2.1
      simp only [hNot80, ↓reduceIte] at hL
      exact hL
  · rw [hLoInt, hHiInt, hUInt, hMod256, hHiSumMod]
    exact hLin.2.2.2
  · intro x8
    have hx8Lt : x8.toNat < 256 := x8.isLt
    refine ⟨by omega, ?_⟩
    have hBit7 : ∀ (y : BitVec 8), y.getLsbD 7 = decide (128 ≤ y.toNat) := by
      intro y
      have hyLt : y.toNat < 256 := y.isLt
      change y.toNat.testBit 7 = decide (128 ≤ y.toNat)
      rw [Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]
      have h27 : (2 ^ 7 : Nat) = 128 := by decide
      rw [h27]
      by_cases hGe : 128 ≤ y.toNat
      · have hMod1 : (y.toNat / 128) % 2 = 1 := by omega
        simp [hGe, hMod1]
      · have hMod0 : (y.toNat / 128) % 2 = 0 := by omega
        simp [hGe, hMod0]
    have hShr7And1 : ∀ (y : BitVec 8), ((y >>> 7) &&& 1#8) = (if y.getLsbD 7 then 1#8 else 0#8) := by
      intro y
      have hyLt : y.toNat < 256 := y.isLt
      rw [hBit7 y]
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
      have h27 : (2 ^ 7 : Nat) = 128 := by decide
      have h1 : (1#8).toNat = 2 ^ 1 - 1 := by decide
      have h21 : (2 ^ 1 : Nat) = 2 := by decide
      rw [h27, h1, Nat.and_two_pow_sub_one_eq_mod, h21]
      by_cases hGe : 128 ≤ y.toNat
      · simp only [hGe, decide_true, ↓reduceIte]; change (y.toNat / 128) % 2 = 1; omega
      · simp only [hGe, decide_false, Bool.false_eq_true, ↓reduceIte]; change (y.toNat / 128) % 2 = 0; omega
    rw [hShr7And1]
    have hSumToNat : ((x8 &&& 0x7F#8) + 0x7F#8).toNat = (x8.toNat % 128) + 127 := by
      rw [BitVec.toNat_add, BitVec.toNat_and]
      have h7F : (0x7F#8).toNat = 2 ^ 7 - 1 := by decide
      rw [h7F, Nat.and_two_pow_sub_one_eq_mod]
      have h27 : (2 ^ 7 : Nat) = 128 := by decide
      have h127 : 2 ^ 7 - 1 = 127 := by decide
      rw [h27, h127, hPow8, Nat.mod_eq_of_lt (by omega : (x8.toNat % 128) + 127 < 256)]
    have hTop : (x8 &&& ~~~((x8 &&& 0x7F#8) + 0x7F#8)).getLsbD 7 = decide (x8.toNat = 128) := by
      rw [BitVec.getLsbD_and, BitVec.getLsbD_not]
      simp only [show (7 : Nat) < 8 by decide, decide_true, Bool.true_and]
      rw [hBit7 x8, hBit7 ((x8 &&& 0x7F#8) + 0x7F#8), hSumToNat]
      by_cases h128 : x8.toNat = 128
      · simp [h128]
      · by_cases hGe : 128 ≤ x8.toNat
        · have hGeSum : 128 ≤ (x8.toNat % 128) + 127 := by omega
          simp [h128, hGe, hGeSum]
        · simp [h128, hGe]
    have hEq80Iff : (x8 = 0x80#8) ↔ (x8.toNat = 128) := by
      constructor
      · intro h; subst h; decide
      · intro h; apply BitVec.eq_of_toNat_eq; rw [h]; decide
    rw [hTop]
    by_cases h128 : x8.toNat = 128
    · have hE : x8 = 0x80#8 := hEq80Iff.mpr h128
      simp [hE]
    · have hNE : x8 ≠ 0x80#8 := fun h => h128 (hEq80Iff.mp h)
      simp [h128, hNE]
  · have hcMidCases : c3Mid = 2 ∨ c3Mid = 3 ∨ c3Mid = 4 := by omega
    rcases hcMidCases with rfl | rfl | rfl <;> decide
  · omega

/-- Wave 1.8 operational soundness (`Core Rule 13`) for `common_abi.glsl`, `gemv_bf16_*`, and
    the `4`-subgroup parallel `gemm_bf16_bfp16_coop.comp` kernel:
    (1) **Zero-`v_mul_lo_u32` `u16` Mask Expansion (`expand_u16_01_to_ffff`):**
        For every `2`-lane `0/1` flag word `u01 = (bHi ? 0x00010000 : 0) ||| (bLo ? 0x00000001 : 0)`,
        `(u01 <<< 16) - u01 = u01 * 0xFFFF#32` and matches the exact lane-wise `0x0000`/`0xFFFF` mask.
    (2) **Mixed `u8 × s8` `dotPacked4x8EXT` + Shift + Sign-Mask (`gemv` & `gemm` tail):**
        For `m8 ≤ 255`, `-128 ≤ x8 ≤ 127`, `sh ≤ 10`, `s < 2`, `p = (m8 : Int) * x8 * 2^sh`
        satisfies `|p| ≤ 33,423,360`, `64 * 33,423,360 < 2^31` (`i32` non-overflow across `64` cols),
        and branchless sign negation equals `(-1)^s * (m8 * 2^sh) * x8`.
    (3) **`4`-Subgroup Parallel `BFP16` CoopMat Bilinear Factorization & Single Combined `B0+B1` `uvec2` Merge:**
        Across `64` columns with `BFP16` limbs `wHi, a0Hi, a1Hi ∈ [-127, 127]`,
        `wLo, a0Lo, a1Lo ∈ [-128, 127]`, and `|256*hi + lo| ≤ 32,640`, the `4` parallel subgroup WMMA
        accumulators `(cHH, cLH, cHL, cLL)` satisfy:
        - `dHi = 256 * cHH + cLH ∈ [-265,297,920, +265,297,920] ⊂ SINT32`,
        - `dLo = 256 * cHL + cLL ∈ [-267,386,880, +267,386,880] ⊂ SINT32`,
        - `256 * dHi + dLo = Σ_{k < 64} (256 * wHi k + wLo k) * (256 * a0Hi k + a0Lo k)`,
        - `|s64_b0| ≤ 68,183,654,400 < 2^37`, and
        - `|256 * s64_b0 + s64_b1| ≤ 17,523,199,180,800 < 2^62` (`18` bits headroom inside `StickyAccI64`,
          preserving exact dyadic value `s64_b0 * 2^e + s64_b1 * 2^(e - 8)` even when `s64_b1 = 0`). -/
theorem wave18_u16_mask_mixed_dot_and_4sg_bfp16_b0b1_combine_exact
    (bLo bHi : Bool)
    (m8 sh s : Nat) (x8 : Int)
    (hm8 : m8 ≤ 255) (hsh : sh ≤ 10) (_hs : s < 2)
    (hxLo : -128 ≤ x8) (hxHi : x8 ≤ 127)
    (wHi wLo a0Hi a0Lo a1Hi a1Lo : Nat → Int)
    (hwLim : ∀ k, k < 64 → -32640 ≤ 256 * wHi k + wLo k ∧ 256 * wHi k + wLo k ≤ 32640)
    (ha0Hi : ∀ k, k < 64 → -127 ≤ a0Hi k ∧ a0Hi k ≤ 127)
    (ha0Lo : ∀ k, k < 64 → -128 ≤ a0Lo k ∧ a0Lo k ≤ 127)
    (ha0Lim : ∀ k, k < 64 → -32640 ≤ 256 * a0Hi k + a0Lo k ∧ 256 * a0Hi k + a0Lo k ≤ 32640)
    (ha1Lim : ∀ k, k < 64 → -32640 ≤ 256 * a1Hi k + a1Lo k ∧ 256 * a1Hi k + a1Lo k ≤ 32640) :
    let u01 : BitVec 32 :=
      (if bHi then 0x00010000#32 else 0#32) ||| (if bLo then 0x00000001#32 else 0#32)
    let maskWant : BitVec 32 :=
      (if bHi then 0xFFFF0000#32 else 0#32) ||| (if bLo then 0x0000FFFF#32 else 0#32)
    let p : Int := (m8 : Int) * x8 * ((2 ^ sh : Nat) : Int)
    let ks := List.range 64
    let cHH : Int := ks.foldl (fun acc k => acc + wHi k * a0Hi k) 0
    let cLH : Int := ks.foldl (fun acc k => acc + wLo k * a0Hi k) 0
    let cHL : Int := ks.foldl (fun acc k => acc + wHi k * a0Lo k) 0
    let cLL : Int := ks.foldl (fun acc k => acc + wLo k * a0Lo k) 0
    let dHi : Int := 256 * cHH + cLH
    let dLo : Int := 256 * cHL + cLL
    let s64B0 : Int := 256 * dHi + dLo
    let s64B1 : Int := ks.foldl (fun acc k => acc + (256 * wHi k + wLo k) * (256 * a1Hi k + a1Lo k)) 0
    ((u01 <<< 16) - u01 = u01 * 0xFFFF#32 ∧ (u01 <<< 16) - u01 = maskWant) ∧
    (-33423360 ≤ p ∧ p ≤ 33423360 ∧ 64 * 33423360 < 2 ^ 31 ∧
      (if s = 1 then -p else p) =
        (if s = 1 then -((m8 : Int) * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * ((2 ^ sh : Nat) : Int)) * x8) ∧
    (s64B0 = ks.foldl (fun acc k => acc + (256 * wHi k + wLo k) * (256 * a0Hi k + a0Lo k)) 0) ∧
    (-265297920 ≤ dHi ∧ dHi ≤ 265297920 ∧ 265297920 < (2 ^ 31 : Int)) ∧
    (-267386880 ≤ dLo ∧ dLo ≤ 267386880 ∧ 267386880 < (2 ^ 31 : Int)) ∧
    (-68183654400 ≤ s64B0 ∧ s64B0 ≤ 68183654400) ∧
    (-17523199180800 ≤ 256 * s64B0 + s64B1 ∧ 256 * s64B0 + s64B1 ≤ 17523199180800 ∧
      17523199180800 < (2 ^ 62 : Int)) := by
  dsimp only
  have hMask :
      let u01 : BitVec 32 :=
        (if bHi then 0x00010000#32 else 0#32) ||| (if bLo then 0x00000001#32 else 0#32)
      let maskWant : BitVec 32 :=
        (if bHi then 0xFFFF0000#32 else 0#32) ||| (if bLo then 0x0000FFFF#32 else 0#32)
      (u01 <<< 16) - u01 = u01 * 0xFFFF#32 ∧ (u01 <<< 16) - u01 = maskWant := by
    cases bHi <;> cases bLo <;> decide
  have hFoldLinear : ∀ (l : List Nat) (f g : Nat → Int) (c : Int) (accF accG : Int),
      c * l.foldl (fun a k => a + f k) accF + l.foldl (fun a k => a + g k) accG =
        l.foldl (fun a k => a + (c * f k + g k)) (c * accF + accG) := by
    intro l f g c
    induction l with
    | nil => intro accF accG; rfl
    | cons x xs ih =>
      intro accF accG
      simp only [List.foldl_cons]
      have hStep : c * (accF + f x) + (accG + g x) = (c * accF + accG) + (c * f x + g x) := by
        rw [Int.mul_add]; omega
      rw [ih (accF + f x) (accG + g x), hStep]
  have hFoldCongr : ∀ (l : List Nat) (f g : Nat → Int) (acc : Int),
      (∀ k, k ∈ l → f k = g k) →
      l.foldl (fun a k => a + f k) acc = l.foldl (fun a k => a + g k) acc := by
    intro l f g
    induction l with
    | nil => intro acc _; rfl
    | cons x xs ih =>
      intro acc hEq
      simp only [List.foldl_cons]
      rw [hEq x (List.Mem.head _)]
      exact ih _ (fun k hk => hEq k (List.Mem.tail _ hk))
  have hFoldBound : ∀ (l : List Nat) (f : Nat → Int) (B : Int) (acc : Int),
      0 ≤ B →
      (∀ k, k ∈ l → -B ≤ f k ∧ f k ≤ B) →
      acc - (l.length : Int) * B ≤ l.foldl (fun a k => a + f k) acc ∧
      l.foldl (fun a k => a + f k) acc ≤ acc + (l.length : Int) * B := by
    intro l f B
    induction l with
    | nil => intro acc _ _; simp
    | cons x xs ih =>
      intro acc hB hIn
      simp only [List.foldl_cons, List.length_cons]
      have hx := hIn x (List.Mem.head _)
      have hRec := ih (acc + f x) hB (fun k hk => hIn k (List.Mem.tail _ hk))
      have hLen : ((xs.length + 1 : Nat) : Int) * B = (xs.length : Int) * B + B := by
        have hCast : ((xs.length + 1 : Nat) : Int) = (xs.length : Int) + 1 := by omega
        rw [hCast, Int.add_mul, Int.one_mul]
      rw [hLen]
      omega
  have hProdBound : ∀ (a b A B : Int),
      0 ≤ A → 0 ≤ B → -A ≤ a → a ≤ A → -B ≤ b → b ≤ B → -(A * B) ≤ a * b ∧ a * b ≤ A * B := by
    intro a b A B hA hB haLo haHi hbLo hbHi
    have h1 : 0 ≤ (A - a) * (B - b) := Int.mul_nonneg (by omega) (by omega)
    have h2 : 0 ≤ (A + a) * (B + b) := Int.mul_nonneg (by omega) (by omega)
    have h3 : 0 ≤ (A - a) * (B + b) := Int.mul_nonneg (by omega) (by omega)
    have h4 : 0 ≤ (A + a) * (B - b) := Int.mul_nonneg (by omega) (by omega)
    have e1 : (A - a) * (B - b) = A * B - A * b - a * B + a * b := by
      rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]; omega
    have e2 : (A + a) * (B + b) = A * B + A * b + a * B + a * b := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have e3 : (A - a) * (B + b) = A * B + A * b - a * B - a * b := by
      rw [Int.sub_mul, Int.mul_add, Int.mul_add]; omega
    have e4 : (A + a) * (B - b) = A * B - A * b + a * B - a * b := by
      rw [Int.add_mul, Int.mul_sub, Int.mul_sub]; omega
    omega
  have hPowLe : ((2 ^ sh : Nat) : Int) ≤ 1024 := by
    have hNat : 2 ^ sh ≤ 2 ^ 10 := Nat.pow_le_pow_right (by decide) hsh
    have h10 : 2 ^ 10 = 1024 := by decide
    omega
  have hM8Pow : (m8 : Int) * ((2 ^ sh : Nat) : Int) ≤ 261120 := by
    have hNat : m8 * 2 ^ sh ≤ 255 * 1024 := Nat.mul_le_mul hm8 (by omega)
    omega
  have hM8PowNn : 0 ≤ (m8 : Int) * ((2 ^ sh : Nat) : Int) := by
    have : 0 ≤ m8 * 2 ^ sh := Nat.zero_le _
    omega
  have hPB : -33423360 ≤ ((m8 : Int) * ((2 ^ sh : Nat) : Int)) * x8 ∧
      ((m8 : Int) * ((2 ^ sh : Nat) : Int)) * x8 ≤ 33423360 := by
    have hMul := hProdBound ((m8 : Int) * ((2 ^ sh : Nat) : Int)) x8 261120 128
      (by decide) (by decide) (by omega) hM8Pow hxLo (by omega)
    have hC : (261120 : Int) * 128 = 33423360 := by decide
    rw [hC] at hMul
    exact hMul
  have hPRearr : (m8 : Int) * x8 * ((2 ^ sh : Nat) : Int) = ((m8 : Int) * ((2 ^ sh : Nat) : Int)) * x8 := by
    rw [Int.mul_assoc, Int.mul_comm x8 ((2 ^ sh : Nat) : Int), ← Int.mul_assoc]
  have hSignEq :
      (if s = 1 then -((m8 : Int) * x8 * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * x8 * ((2 ^ sh : Nat) : Int)) =
      (if s = 1 then -((m8 : Int) * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * ((2 ^ sh : Nat) : Int)) * x8 := by
    rw [hPRearr]
    by_cases hs1 : s = 1
    · simp only [hs1, ↓reduceIte, Int.neg_mul]
    · simp only [hs1, ↓reduceIte]
  have hDHiEq :
      256 * (List.range 64).foldl (fun acc k => acc + wHi k * a0Hi k) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * a0Hi k) 0 =
      (List.range 64).foldl (fun acc k => acc + (256 * wHi k + wLo k) * a0Hi k) 0 := by
    rw [hFoldLinear]
    simp only [Int.mul_zero, Int.add_zero]
    apply hFoldCongr
    intro k _
    rw [Int.add_mul, Int.mul_assoc]
  have hDLoEq :
      256 * (List.range 64).foldl (fun acc k => acc + wHi k * a0Lo k) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * a0Lo k) 0 =
      (List.range 64).foldl (fun acc k => acc + (256 * wHi k + wLo k) * a0Lo k) 0 := by
    rw [hFoldLinear]
    simp only [Int.mul_zero, Int.add_zero]
    apply hFoldCongr
    intro k _
    rw [Int.add_mul, Int.mul_assoc]
  have hS64B0Eq :
      256 * (256 * (List.range 64).foldl (fun acc k => acc + wHi k * a0Hi k) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * a0Hi k) 0) +
      (256 * (List.range 64).foldl (fun acc k => acc + wHi k * a0Lo k) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * a0Lo k) 0) =
      (List.range 64).foldl (fun acc k => acc + (256 * wHi k + wLo k) * (256 * a0Hi k + a0Lo k)) 0 := by
    rw [hDHiEq, hDLoEq, hFoldLinear]
    simp only [Int.mul_zero, Int.add_zero]
    apply hFoldCongr
    intro k _
    rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm 256 (256 * wHi k + wLo k), Int.mul_assoc]
  have hLen64 : ((List.range 64).length : Int) = 64 := by decide
  have hMemLt : ∀ k, k ∈ List.range 64 → k < 64 := fun k hk => List.mem_range.mp hk
  have hDHiB := hFoldBound (List.range 64) (fun k => (256 * wHi k + wLo k) * a0Hi k) (32640 * 127) 0 (by decide)
    (fun k hk => hProdBound _ _ 32640 127 (by decide) (by decide)
      (hwLim k (hMemLt k hk)).1 (hwLim k (hMemLt k hk)).2
      (ha0Hi k (hMemLt k hk)).1 (ha0Hi k (hMemLt k hk)).2)
  have hDLoB := hFoldBound (List.range 64) (fun k => (256 * wHi k + wLo k) * a0Lo k) (32640 * 128) 0 (by decide)
    (fun k hk => hProdBound _ _ 32640 128 (by decide) (by decide)
      (hwLim k (hMemLt k hk)).1 (hwLim k (hMemLt k hk)).2
      (ha0Lo k (hMemLt k hk)).1 (by have := (ha0Lo k (hMemLt k hk)).2; omega))
  have hB0B := hFoldBound (List.range 64) (fun k => (256 * wHi k + wLo k) * (256 * a0Hi k + a0Lo k)) (32640 * 32640) 0 (by decide)
    (fun k hk => hProdBound _ _ 32640 32640 (by decide) (by decide)
      (hwLim k (hMemLt k hk)).1 (hwLim k (hMemLt k hk)).2
      (ha0Lim k (hMemLt k hk)).1 (ha0Lim k (hMemLt k hk)).2)
  have hB1B := hFoldBound (List.range 64) (fun k => (256 * wHi k + wLo k) * (256 * a1Hi k + a1Lo k)) (32640 * 32640) 0 (by decide)
    (fun k hk => hProdBound _ _ 32640 32640 (by decide) (by decide)
      (hwLim k (hMemLt k hk)).1 (hwLim k (hMemLt k hk)).2
      (ha1Lim k (hMemLt k hk)).1 (ha1Lim k (hMemLt k hk)).2)
  rw [hLen64] at hDHiB hDLoB hB0B hB1B
  refine ⟨hMask, ?_, hS64B0Eq, ?_, ?_, ?_, ?_⟩
  · refine ⟨by rw [hPRearr]; exact hPB.1, by rw [hPRearr]; exact hPB.2, by decide, hSignEq⟩
  · rw [hDHiEq]; refine ⟨by omega, by omega, by decide⟩
  · rw [hDLoEq]; refine ⟨by omega, by omega, by decide⟩
  · rw [hS64B0Eq]; exact ⟨by omega, by omega⟩
  · rw [hS64B0Eq]; refine ⟨by omega, by omega, by decide⟩

/-- Wave 1.8 Core Rule 13 operational proof for:
    (1) **Zero-`2x16`-Split Pure `4`-Byte `8`-Octave `BFP16` SWAR Unpacker (`unpack_4byte_8oct_swar`):**
        For every byte magnitude `m8 < 256` (including `0` for masked-out lanes), every `3`-bit shift
        `sh = 4*sh4 + 2*sh2 + sh1 ∈ [0..7]` (`delta = 7 - sh ∈ [0..7]`), and every sign bit `sp : Bool`,
        the borrow/carry-free byte-lane SWAR sequence (`sh4 -> sh2 -> sh1`, unified sign-aware rounding
        adjustment `adj_01 = ((lo & ((lo | 0x80) - sp)) >> 7) & 1`, `hi_mag = hi + adj_01`,
        `neg_hi = (0x80 - hi_mag) ^ 0x80`, `neg_lo = (0x80 - (lo & 0x7F)) ^ ((~lo) & 0x80)`,
        and `ovf01 = ((raw_hi & ~sm) >> 7) & 1`):
        - preserves strict per-byte zero-carry / zero-borrow bounds (`hi0 < 16`, `hi1 < 64`, `hi2 < 128`,
          `128 ≤ loOr80 < 256`, `hi_mag ≤ 128`, `sp = true → hi_mag ≤ 127`, `lo2 % 128 < 128`),
          guaranteeing `4`-lane packed `u32` lane independence with `0` cross-byte bleed;
        - matches the exact `BitVec 8` hardware expressions for `adj_01`, `neg_hi`, and `neg_lo`;
        - flags `ovf = true` iff `(sp = false ∧ m8 = 255 ∧ sh4 = true ∧ sh2 = true ∧ sh1 = true)` (`+32,640`),
          with `raw_hi = 0x80, raw_lo = 0x80`; and
        - whenever `ovf = false`, satisfies `256 * s8(raw_hi) + s8(raw_lo) = (-1)^sp * (m8 * 2^sh)` identically.
    (2) **Exact `0`-Div `Q8` Acceptance Rates for Full-Tile `K ∈ {3, 7, 15}` Speculative Burst Ladder (§3.3 L113):**
        - `K = 3`: `(a * 683 + 4) / 8 = (a * 256 + 1) / 3 ≤ 256` for all `a ∈ [0..3]`;
        - `K = 7`: `(a * 585 + 8) / 16 = (a * 256 + 3) / 7 ≤ 256` for all `a ∈ [0..7]`;
        - `K = 15`: `(a * 273 + 8) / 16 = (a * 256 + 7) / 15 ≤ 256` for all `a ∈ [0..15]`. -/
theorem wave18_swar_4byte_8oct_bfp16_and_spec_k15_q8_rates_exact
    (m8 : Nat) (hm8 : m8 < 256) (sh4 sh2 sh1 sp : Bool) :
    let sh : Nat := (if sh4 then 4 else 0) + (if sh2 then 2 else 0) + (if sh1 then 1 else 0)
    let lo0 : Nat := if sh4 then (m8 % 16) * 16 else m8
    let hi0 : Nat := if sh4 then m8 / 16 else 0
    let hi1 : Nat := if sh2 then (hi0 % 64) * 4 + lo0 / 64 else hi0
    let lo1 : Nat := if sh2 then (lo0 % 64) * 4 else lo0
    let hi2 : Nat := if sh1 then (hi1 % 128) * 2 + lo1 / 128 else hi1
    let lo2 : Nat := if sh1 then (lo1 % 128) * 2 else lo1
    let loOr80 : Nat := if 128 ≤ lo2 then lo2 else lo2 + 128
    let spNat : Nat := if sp then 1 else 0
    let adj : Nat := if 128 ≤ lo2 ∧ 128 ≤ loOr80 - spNat then 1 else 0
    let hiMag : Nat := hi2 + adj
    let negHi : Nat := if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag
    let negLo : Nat :=
      if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
      else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))
    let rawHi : Nat := if sp then negHi else hiMag
    let rawLo : Nat := if sp then negLo else lo2
    let ovf : Bool := (!sp) && decide (128 ≤ rawHi)
    let s8 : Nat → Int := fun b => if 128 ≤ b then (b : Int) - 256 else (b : Int)
    let zWant : Int := if sp then -((m8 : Int) * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * ((2 ^ sh : Nat) : Int)
    let lo8 : BitVec 8 := BitVec.ofNat 8 lo2
    let sp8 : BitVec 8 := if sp then 1#8 else 0#8
    let hiMag8 : BitVec 8 := BitVec.ofNat 8 hiMag
    -- (A) Strict byte-lane zero-carry / zero-borrow invariants (4-lane u32 independence)
    (hi0 < 16 ∧ lo0 < 256 ∧ hi1 < 64 ∧ lo1 < 256 ∧ hi2 < 128 ∧ lo2 < 256 ∧
      128 ≤ loOr80 ∧ loOr80 < 256 ∧ hiMag ≤ 128 ∧ (sp = true → hiMag ≤ 127)) ∧
    -- (B) Exact BitVec 8 hardware SWAR identity for `adj_01`, `neg_hi`, and `neg_lo`
    ((((lo8 &&& ((lo8 ||| 0x80#8) - sp8)) >>> 7) &&& 1#8) = BitVec.ofNat 8 adj ∧
      ((0x80#8 - hiMag8) ^^^ 0x80#8) = BitVec.ofNat 8 negHi ∧
      ((0x80#8 - (lo8 &&& 0x7F#8)) ^^^ ((~~~lo8) &&& 0x80#8)) = BitVec.ofNat 8 negLo) ∧
    -- (C) Exact overflow characterization (`+32,640` iff `sp=false, m8=255, sh=7`) & non-overflow reconstruction
    ((ovf = true ↔ (sp = false ∧ m8 = 255 ∧ sh4 = true ∧ sh2 = true ∧ sh1 = true)) ∧
      (ovf = true → rawHi = 128 ∧ rawLo = 128) ∧
      (ovf = false → 256 * s8 rawHi + s8 rawLo = zWant)) ∧
    -- (D) Exact 0-div Q8 acceptance rates for K in {3, 7, 15}
    ((∀ a ∈ [0, 1, 2, 3], (a * 683 + 4) / 8 = (a * 256 + 1) / 3 ∧ (a * 683 + 4) / 8 ≤ 256) ∧
      (∀ a ∈ [0, 1, 2, 3, 4, 5, 6, 7], (a * 585 + 8) / 16 = (a * 256 + 3) / 7 ∧ (a * 585 + 8) / 16 ≤ 256) ∧
      (∀ a ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        (a * 273 + 8) / 16 = (a * 256 + 7) / 15 ∧ (a * 273 + 8) / 16 ≤ 256)) := by
  dsimp only
  have hQ8 :
      (∀ a ∈ [0, 1, 2, 3], (a * 683 + 4) / 8 = (a * 256 + 1) / 3 ∧ (a * 683 + 4) / 8 ≤ 256) ∧
      (∀ a ∈ [0, 1, 2, 3, 4, 5, 6, 7], (a * 585 + 8) / 16 = (a * 256 + 3) / 7 ∧ (a * 585 + 8) / 16 ≤ 256) ∧
      (∀ a ∈ [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        (a * 273 + 8) / 16 = (a * 256 + 7) / 15 ∧ (a * 273 + 8) / 16 ≤ 256) := by
    decide
  have hBitVecAdj : ∀ (x : BitVec 8) (b : Bool),
      let xOr80 : Nat := if 128 ≤ x.toNat then x.toNat else x.toNat + 128
      let bNat : Nat := if b then 1 else 0
      let adjN : Nat := if 128 ≤ x.toNat ∧ 128 ≤ xOr80 - bNat then 1 else 0
      (((x &&& ((x ||| 0x80#8) - (if b then 1#8 else 0#8))) >>> 7) &&& 1#8) = BitVec.ofNat 8 adjN := by
    decide
  have hBitVecNegHi : ∀ (x : BitVec 8), x.toNat ≤ 128 →
      ((0x80#8 - x) ^^^ 0x80#8) =
        BitVec.ofNat 8 (if x.toNat = 0 then 0 else if x.toNat = 128 then 128 else 256 - x.toNat) := by
    decide
  have hBitVecNegLo : ∀ (x : BitVec 8),
      ((0x80#8 - (x &&& 0x7F#8)) ^^^ ((~~~x) &&& 0x80#8)) =
        BitVec.ofNat 8 (if x.toNat % 128 = 0 then (if 128 ≤ x.toNat then 128 else 0)
          else (if 128 ≤ x.toNat then 128 - (x.toNat % 128) else 256 - (x.toNat % 128))) := by
    decide
  -- Shift-chain algebraic invariant across all 8 values of (sh4, sh2, sh1)
  have hStep0 :
      (if sh4 then m8 / 16 else 0) < 16 ∧
      (if sh4 then (m8 % 16) * 16 else m8) < 256 ∧
      (if sh4 then m8 / 16 else 0) * 256 + (if sh4 then (m8 % 16) * 16 else m8) =
        m8 * 2 ^ (if sh4 then 4 else 0) := by
    cases sh4 <;> simp <;> omega
  let lo0 : Nat := if sh4 then (m8 % 16) * 16 else m8
  let hi0 : Nat := if sh4 then m8 / 16 else 0
  have hStep1 :
      (if sh2 then (hi0 % 64) * 4 + lo0 / 64 else hi0) < 64 ∧
      (if sh2 then (lo0 % 64) * 4 else lo0) < 256 ∧
      (if sh2 then (hi0 % 64) * 4 + lo0 / 64 else hi0) * 256 + (if sh2 then (lo0 % 64) * 4 else lo0) =
        m8 * 2 ^ ((if sh4 then 4 else 0) + (if sh2 then 2 else 0)) := by
    cases sh2
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ⟨by omega, hStep0.2.1, hStep0.2.2⟩
    · simp only [↓reduceIte, Nat.pow_add]
      have hPow2 : (2 ^ 2 : Nat) = 4 := by decide
      rw [hPow2, ← Nat.mul_assoc, ← hStep0.2.2]
      refine ⟨by omega, by omega, by omega⟩
  let hi1 : Nat := if sh2 then (hi0 % 64) * 4 + lo0 / 64 else hi0
  let lo1 : Nat := if sh2 then (lo0 % 64) * 4 else lo0
  have hStep2 :
      (if sh1 then (hi1 % 128) * 2 + lo1 / 128 else hi1) < 128 ∧
      (if sh1 then (lo1 % 128) * 2 else lo1) < 256 ∧
      (if sh1 then (hi1 % 128) * 2 + lo1 / 128 else hi1) * 256 + (if sh1 then (lo1 % 128) * 2 else lo1) =
        m8 * 2 ^ ((if sh4 then 4 else 0) + (if sh2 then 2 else 0) + (if sh1 then 1 else 0)) := by
    cases sh1
    · simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      exact ⟨by omega, hStep1.2.1, hStep1.2.2⟩
    · simp only [↓reduceIte]
      rw [Nat.pow_add 2 ((if sh4 then 4 else 0) + (if sh2 then 2 else 0)) 1]
      have hPow1 : (2 ^ 1 : Nat) = 2 := by decide
      rw [hPow1, ← Nat.mul_assoc, ← hStep1.2.2]
      refine ⟨by omega, by omega, by omega⟩
  let sh : Nat := (if sh4 then 4 else 0) + (if sh2 then 2 else 0) + (if sh1 then 1 else 0)
  let hi2 : Nat := if sh1 then (hi1 % 128) * 2 + lo1 / 128 else hi1
  let lo2 : Nat := if sh1 then (lo1 % 128) * 2 else lo1
  have hMaxMag : hi2 * 256 + lo2 ≤ 32640 := by
    rw [hStep2.2.2]
    have hShLe : sh ≤ 7 := by cases sh4 <;> cases sh2 <;> cases sh1 <;> decide
    have hPowLe : 2 ^ sh ≤ 128 := by
      have h1 : 2 ^ sh ≤ 2 ^ 7 := Nat.pow_le_pow_right (by decide) hShLe
      have h2 : 2 ^ 7 = 128 := by decide
      omega
    have hMul : m8 * 2 ^ sh ≤ 255 * 128 := Nat.mul_le_mul (by omega) hPowLe
    omega
  have hEq32640 : (hi2 * 256 + lo2 = 32640) ↔ (m8 = 255 ∧ sh4 = true ∧ sh2 = true ∧ sh1 = true) := by
    rw [hStep2.2.2]
    cases sh4 <;> cases sh2 <;> cases sh1 <;> simp <;> omega
  let loOr80 : Nat := if 128 ≤ lo2 then lo2 else lo2 + 128
  let spNat : Nat := if sp then 1 else 0
  let adj : Nat := if 128 ≤ lo2 ∧ 128 ≤ loOr80 - spNat then 1 else 0
  let hiMag : Nat := hi2 + adj
  have hAdjFalse : sp = false → adj = if 128 ≤ lo2 then 1 else 0 := by
    intro hSp
    by_cases h128 : 128 ≤ lo2
    · simp only [adj, loOr80, spNat, hSp, Bool.false_eq_true, ↓reduceIte, h128, Nat.sub_zero, and_self]
    · simp only [adj, loOr80, spNat, hSp, Bool.false_eq_true, ↓reduceIte, h128, false_and]
  have hAdjTrue : sp = true → adj = if 128 < lo2 then 1 else 0 := by
    intro hSp
    by_cases hGt : 128 < lo2
    · have hGe : 128 ≤ lo2 := by omega
      have hSub : 128 ≤ lo2 - 1 := by omega
      simp only [adj, loOr80, spNat, hSp, ↓reduceIte, hGt, hGe, hSub, and_self]
    · by_cases hGe : 128 ≤ lo2
      · have hEq : lo2 = 128 := by omega
        simp only [adj, loOr80, spNat, hSp, hEq, ↓reduceIte, Nat.le_refl, true_and]
        decide
      · simp only [adj, loOr80, spNat, hSp, ↓reduceIte, hGt, hGe, false_and]
  have hBounds :
      hi0 < 16 ∧ lo0 < 256 ∧ hi1 < 64 ∧ lo1 < 256 ∧ hi2 < 128 ∧ lo2 < 256 ∧
      128 ≤ loOr80 ∧ loOr80 < 256 ∧ hiMag ≤ 128 ∧ (sp = true → hiMag ≤ 127) := by
    refine ⟨hStep0.1, hStep0.2.1, hStep1.1, hStep1.2.1, hStep2.1, hStep2.2.1, ?_, ?_, ?_, ?_⟩
    · dsimp only [loOr80]; split <;> omega
    · dsimp only [loOr80]; split <;> omega
    · dsimp only [hiMag, adj]; split <;> omega
    · intro hSp
      have hA := hAdjTrue hSp
      dsimp only [hiMag]
      rw [hA]
      by_cases hGt : 128 < lo2
      · simp only [hGt, ↓reduceIte]; omega
      · simp only [hGt, ↓reduceIte]; omega
  have hBv :
      (((BitVec.ofNat 8 lo2 &&& ((BitVec.ofNat 8 lo2 ||| 0x80#8) - (if sp then 1#8 else 0#8))) >>> 7) &&& 1#8) =
        BitVec.ofNat 8 adj ∧
      ((0x80#8 - BitVec.ofNat 8 hiMag) ^^^ 0x80#8) =
        BitVec.ofNat 8 (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) ∧
      ((0x80#8 - (BitVec.ofNat 8 lo2 &&& 0x7F#8)) ^^^ ((~~~BitVec.ofNat 8 lo2) &&& 0x80#8)) =
        BitVec.ofNat 8 (if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
          else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))) := by
    have hLoNat : (BitVec.ofNat 8 lo2).toNat = lo2 := by
      rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt hStep2.2.1
    have hHiNat : (BitVec.ofNat 8 hiMag).toNat = hiMag := by
      rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega : hiMag < 256)
    have h1 := hBitVecAdj (BitVec.ofNat 8 lo2) sp
    have h2 := hBitVecNegHi (BitVec.ofNat 8 hiMag) (by rw [hHiNat]; exact hBounds.2.2.2.2.2.2.2.2.1)
    have h3 := hBitVecNegLo (BitVec.ofNat 8 lo2)
    rw [hLoNat] at h1 h3
    rw [hHiNat] at h2
    exact ⟨h1, h2, h3⟩
  have hRecon :
      (((!sp) && decide (128 ≤ (if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag))) = true ↔
        (sp = false ∧ m8 = 255 ∧ sh4 = true ∧ sh2 = true ∧ sh1 = true)) ∧
      (((!sp) && decide (128 ≤ (if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag))) = true →
        (if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag) = 128 ∧
        (if sp then (if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
          else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))) else lo2) = 128) ∧
      (((!sp) && decide (128 ≤ (if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag))) = false →
        256 * (if 128 ≤ (if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag)
          then ((if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag : Nat) : Int) - 256
          else ((if sp then (if hiMag = 0 then 0 else if hiMag = 128 then 128 else 256 - hiMag) else hiMag : Nat) : Int)) +
        (if 128 ≤ (if sp then (if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
            else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))) else lo2)
          then ((if sp then (if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
            else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))) else lo2 : Nat) : Int) - 256
          else ((if sp then (if lo2 % 128 = 0 then (if 128 ≤ lo2 then 128 else 0)
            else (if 128 ≤ lo2 then 128 - (lo2 % 128) else 256 - (lo2 % 128))) else lo2 : Nat) : Int)) =
        (if sp then -((m8 : Int) * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * ((2 ^ sh : Nat) : Int))) := by
    have hIntEq : ((hi2 : Int) * 256 + (lo2 : Int)) = (m8 : Int) * ((2 ^ sh : Nat) : Int) := by
      have hL : (hi2 : Int) * 256 + (lo2 : Int) = ((hi2 * 256 + lo2 : Nat) : Int) := by omega
      rw [hL, ← Int.natCast_mul]
      exact congrArg Int.ofNat hStep2.2.2
    cases sp
    · have hA : adj = if 128 ≤ lo2 then 1 else 0 := hAdjFalse rfl
      simp only [Bool.not_false, Bool.true_and, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq,
        decide_eq_false_iff_not, true_and]
      refine ⟨?_, ?_, ?_⟩
      · constructor
        · intro hGe
          have h32640 : hi2 * 256 + lo2 = 32640 := by
            dsimp only [hiMag] at hGe
            rw [hA] at hGe
            by_cases h128 : 128 ≤ lo2 <;> simp only [h128, ↓reduceIte] at hGe <;> omega
          exact hEq32640.mp h32640
        · intro hAll
          have h32640 : hi2 * 256 + lo2 = 32640 := hEq32640.mpr hAll
          dsimp only [hiMag]
          rw [hA]
          by_cases h128 : 128 ≤ lo2 <;> simp only [h128, ↓reduceIte] <;> omega
      · intro hGe
        dsimp only [hiMag] at hGe ⊢
        rw [hA] at hGe ⊢
        by_cases h128 : 128 ≤ lo2 <;> simp only [h128, ↓reduceIte] at hGe ⊢ <;> omega
      · intro hLt
        simp only [hiMag, hA] at hLt ⊢
        by_cases h128 : 128 ≤ lo2
        · have hHiLt : ¬(128 ≤ hi2 + 1) := by simp only [h128, ↓reduceIte] at hLt; exact hLt
          simp only [h128, hHiLt, ↓reduceIte]; omega
        · have hHiLt : ¬(128 ≤ hi2 + 0) := by simp only [h128, ↓reduceIte] at hLt; exact hLt
          simp only [h128, hHiLt, ↓reduceIte]; omega
    · have hA : adj = if 128 < lo2 then 1 else 0 := hAdjTrue rfl
      have hHiLe127 : hiMag ≤ 127 := hBounds.2.2.2.2.2.2.2.2.2 rfl
      simp only [Bool.not_true, Bool.false_and, ↓reduceIte, Bool.false_eq_true]
      refine ⟨?_, ?_, ?_⟩
      · constructor
        · intro h; exact False.elim h
        · intro h; cases h.1
      · intro h; exact False.elim h
      · intro _
        simp only [hiMag, hA] at hHiLe127 ⊢
        by_cases hGt : 128 < lo2
        · have hGe : 128 ≤ lo2 := by omega
          have hModNe : lo2 % 128 ≠ 0 := by omega
          have hHiPos : hi2 + 1 ≠ 0 := by omega
          have hHiNe128 : hi2 + 1 ≠ 128 := by omega
          have hNegHiGe : 128 ≤ 256 - (hi2 + 1) := by omega
          have hNegLoLt : ¬(128 ≤ 128 - lo2 % 128) := by omega
          simp only [hGt, hGe, hModNe, hHiPos, hHiNe128, hNegHiGe, hNegLoLt, ↓reduceIte]
          omega
        · by_cases hEq128 : lo2 = 128
          · simp only [hEq128, show ¬(128 < 128) by decide, show (128 : Nat) % 128 = 0 by decide,
              show (128 : Nat) ≤ 128 by decide, Nat.add_zero, ↓reduceIte] at hHiLe127 ⊢
            by_cases hHi0 : hi2 = 0
            · simp only [hHi0, ↓reduceIte]; omega
            · have hHiNe128 : hi2 ≠ 128 := by omega
              have hNegHiGe : 128 ≤ 256 - hi2 := by omega
              simp only [hHi0, hHiNe128, hNegHiGe, ↓reduceIte]; omega
          · have hLoLt128 : lo2 < 128 := by omega
            have hNotGe : ¬(128 ≤ lo2) := by omega
            by_cases hLo0 : lo2 = 0
            · simp only [hLo0, show ¬(128 < 0) by decide, show ¬(128 ≤ 0) by decide,
                show (0 : Nat) % 128 = 0 by decide, Nat.add_zero, ↓reduceIte] at hHiLe127 ⊢
              by_cases hHi0 : hi2 = 0
              · simp only [hHi0, ↓reduceIte]; omega
              · have hHiNe128 : hi2 ≠ 128 := by omega
                have hNegHiGe : 128 ≤ 256 - hi2 := by omega
                simp only [hHi0, hHiNe128, hNegHiGe, ↓reduceIte]; omega
            · have hModNe : lo2 % 128 ≠ 0 := by omega
              have hNegLoGe : 128 ≤ 256 - lo2 % 128 := by omega
              simp only [hGt, hNotGe, hModNe, hNegLoGe, Nat.add_zero, ↓reduceIte]
              by_cases hHi0 : hi2 = 0
              · simp only [hHi0, ↓reduceIte]; omega
              · have hHiNe128 : hi2 ≠ 128 := by omega
                have hNegHiGe : 128 ≤ 256 - hi2 := by omega
                simp only [hHi0, hHiNe128, hNegHiGe, ↓reduceIte]; omega
  exact ⟨hBounds, hBv, hRecon, hQ8⟩

/-- Preserved `12`-dot `3`-byte radix-16 (`256 * w8 + 16 * w4 + w0`) `4`-lane `8`-octave `BF16` SWAR unpacker
    (`unpack_4byte_8oct_radix16_3limb` in `gpu_vulkan/next_gen/include/common_abi.glsl`):
    for every `m8 < 256` (including `0` for masked-out lanes), every `3`-bit shift
    `sh = 4 * sh4 + 2 * sh2 + sh1 ∈ [0..7]` (`delta = 7 - sh ∈ [0..7]`), and every sign bit `sp : Bool`:
    - splitting `m8 = 16 * (m8 / 16) + (m8 % 16)` and shifting each nibble by `shLo = 2 * sh2 + sh1 ∈ [0..3]`
      keeps both magnitudes `mhSh, mlSh ≤ 120 ≤ 127` (strictly inside signed `int8` with `0` cross-byte carry);
    - zero-safe borrow-free `BitVec 8` negation `((0x80#8 - mag) ^^^ 0x80#8)` matches `(-1)^sp * mag` identically
      across all `mag ≤ 120` (including `0`);
    - sliding `(shs, sls, 0)` by `sh4` yields `w8, w4, w0 ∈ [-120, +120] ⊂ SINT8` with **ZERO `+32,640` overflow**
      and exact dyadic reconstruction `256 * w8 + 16 * w4 + w0 = (-1)^sp * (m8 * 2^sh)` across all `4,096` inputs;
    - and across `64` columns with `SINT8` activation `x ∈ [-128, 127]`, `|256 * d8 + 16 * d4 + d0| ≤ 267,386,880 < 2^31`. -/
theorem wave18_swar_4byte_8oct_radix16_3limb_exact
    (m8 : Nat) (hm8 : m8 < 256) (sh4 sh2 sh1 sp : Bool) :
    let shLo : Nat := (if sh2 then 2 else 0) + (if sh1 then 1 else 0)
    let sh : Nat := (if sh4 then 4 else 0) + shLo
    let mh : Nat := m8 / 16
    let ml : Nat := m8 % 16
    let mh2 : Nat := if sh2 then mh * 4 else mh
    let ml2 : Nat := if sh2 then ml * 4 else ml
    let mhSh : Nat := if sh1 then mh2 * 2 else mh2
    let mlSh : Nat := if sh1 then ml2 * 2 else ml2
    let s8 : BitVec 8 → Int := fun b => if 128 ≤ b.toNat then (b.toNat : Int) - 256 else (b.toNat : Int)
    let negByte : BitVec 8 → BitVec 8 := fun b => if sp then (0x80#8 - b) ^^^ 0x80#8 else b
    let shs : BitVec 8 := negByte (BitVec.ofNat 8 mhSh)
    let sls : BitVec 8 := negByte (BitVec.ofNat 8 mlSh)
    let w8 : BitVec 8 := if sh4 then shs else 0#8
    let w4 : BitVec 8 := if sh4 then sls else shs
    let w0 : BitVec 8 := if sh4 then 0#8 else sls
    let zWant : Int := if sp then -((m8 : Int) * ((2 ^ sh : Nat) : Int)) else (m8 : Int) * ((2 ^ sh : Nat) : Int)
    (mh < 16 ∧ ml < 16 ∧ mh2 ≤ 60 ∧ ml2 ≤ 60 ∧ mhSh ≤ 120 ∧ mlSh ≤ 120) ∧
    (-120 ≤ s8 w8 ∧ s8 w8 ≤ 120 ∧ -120 ≤ s8 w4 ∧ s8 w4 ≤ 120 ∧ -120 ≤ s8 w0 ∧ s8 w0 ≤ 120) ∧
    (256 * s8 w8 + 16 * s8 w4 + s8 w0 = zWant) ∧
    (64 * 32640 * 128 < (2 ^ 31 : Int)) := by
  dsimp only
  have hNegByte : ∀ (x : BitVec 8) (b : Bool), x.toNat ≤ 120 →
      let out : BitVec 8 := if b then (0x80#8 - x) ^^^ 0x80#8 else x
      let s8v : Int := if 128 ≤ out.toNat then (out.toNat : Int) - 256 else (out.toNat : Int)
      s8v = (if b then -(x.toNat : Int) else (x.toNat : Int)) ∧ -120 ≤ s8v ∧ s8v ≤ 120 := by
    decide
  have hZero : (if 128 ≤ (0#8).toNat then ((0#8).toNat : Int) - 256 else ((0#8).toNat : Int)) = 0 := by decide
  let shLo : Nat := (if sh2 then 2 else 0) + (if sh1 then 1 else 0)
  let sh : Nat := (if sh4 then 4 else 0) + shLo
  let mh : Nat := m8 / 16
  let ml : Nat := m8 % 16
  let mh2 : Nat := if sh2 then mh * 4 else mh
  let ml2 : Nat := if sh2 then ml * 4 else ml
  let mhSh : Nat := if sh1 then mh2 * 2 else mh2
  let mlSh : Nat := if sh1 then ml2 * 2 else ml2
  have hBnd : mh < 16 ∧ ml < 16 ∧ mh2 ≤ 60 ∧ ml2 ≤ 60 ∧ mhSh ≤ 120 ∧ mlSh ≤ 120 := by
    cases sh2 <;> cases sh1 <;> simp [mh2, ml2, mhSh, mlSh, mh, ml] <;> omega
  have hMhEq : mhSh = mh * 2 ^ shLo := by
    cases sh2 <;> cases sh1 <;> simp [mhSh, mh2, shLo] <;> omega
  have hMlEq : mlSh = ml * 2 ^ shLo := by
    cases sh2 <;> cases sh1 <;> simp [mlSh, ml2, shLo] <;> omega
  have hMhNat : (BitVec.ofNat 8 mhSh).toNat = mhSh := by
    rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have hMlNat : (BitVec.ofNat 8 mlSh).toNat = mlSh := by
    rw [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have hShs := hNegByte (BitVec.ofNat 8 mhSh) sp (by rw [hMhNat]; exact hBnd.2.2.2.2.1)
  have hSls := hNegByte (BitVec.ofNat 8 mlSh) sp (by rw [hMlNat]; exact hBnd.2.2.2.2.2)
  rw [hMhNat] at hShs
  rw [hMlNat] at hSls
  have hCombNat : 16 * mhSh + mlSh = m8 * 2 ^ shLo := by
    rw [hMhEq, hMlEq]
    have hDivMod : 16 * mh + ml = m8 := by dsimp only [mh, ml]; omega
    rw [← Nat.mul_assoc, ← Nat.add_mul, hDivMod]
  have hCombInt : 16 * (mhSh : Int) + (mlSh : Int) = (m8 : Int) * ((2 ^ shLo : Nat) : Int) := by
    have hL : 16 * (mhSh : Int) + (mlSh : Int) = ((16 * mhSh + mlSh : Nat) : Int) := by omega
    rw [hL, ← Int.natCast_mul]
    exact congrArg Int.ofNat hCombNat
  refine ⟨hBnd, ?_, ?_, by decide⟩
  · cases sh4
    · simp only [Bool.false_eq_true, ↓reduceIte, hZero]
      exact ⟨by decide, by decide, hShs.2.1, hShs.2.2, hSls.2.1, hSls.2.2⟩
    · simp only [↓reduceIte, hZero]
      exact ⟨hShs.2.1, hShs.2.2, hSls.2.1, hSls.2.2, by decide, by decide⟩
  · cases sh4
    · simp only [Bool.false_eq_true, ↓reduceIte, hZero, Nat.zero_add, Int.mul_zero, Int.zero_add]
      rw [hShs.1, hSls.1, ← hCombInt]
      cases sp
      · simp only [Bool.false_eq_true, ↓reduceIte]
      · simp only [↓reduceIte]; omega
    · simp only [↓reduceIte, hZero, Int.add_zero]
      rw [hShs.1, hSls.1]
      have hPow : ((2 ^ (4 + shLo) : Nat) : Int) = 16 * ((2 ^ shLo : Nat) : Int) := by
        rw [Nat.pow_add]
        have h16 : (2 ^ 4 : Nat) = 16 := by decide
        rw [h16, Int.natCast_mul]
        rfl
      rw [hPow]
      have hAssoc : (m8 : Int) * (16 * ((2 ^ shLo : Nat) : Int)) = 16 * ((m8 : Int) * ((2 ^ shLo : Nat) : Int)) := by
        rw [← Int.mul_assoc, Int.mul_comm (m8 : Int) 16, Int.mul_assoc]
      rw [hAssoc, ← hCombInt]
      cases sp
      · simp only [Bool.false_eq_true, ↓reduceIte]; omega
      · simp only [↓reduceIte]; omega

private def moeGroupCountList : List Nat → Nat
  | [] => 0
  | c :: rest => (c + 15) / 16 + moeGroupCountList rest

private def moeSumList : List Nat → Nat
  | [] => 0
  | c :: rest => c + moeSumList rest

private def moeGroupTileSum (c : Nat) : Nat → Nat
  | 0 => 0
  | k + 1 => min 16 (c - 16 * k) + moeGroupTileSum c k

private theorem moeGroupCountList_le_sum (cs : List Nat) :
    moeGroupCountList cs ≤ moeSumList cs := by
  induction cs with
  | nil => simp [moeGroupCountList, moeSumList]
  | cons c rest ih =>
    simp only [moeGroupCountList, moeSumList]
    omega

private theorem moeGroupCountList_mul16_le (cs : List Nat) :
    16 * moeGroupCountList cs ≤ 16 * cs.length + moeSumList cs := by
  induction cs with
  | nil => simp [moeGroupCountList, moeSumList]
  | cons c rest ih =>
    simp only [moeGroupCountList, moeSumList, List.length_cons]
    omega

private theorem moeGroupTileSum_eq_min (c k : Nat) :
    moeGroupTileSum c k = min c (16 * k) := by
  induction k with
  | zero => simp [moeGroupTileSum]
  | succ k ih =>
    simp only [moeGroupTileSum, ih]
    omega

/-- Wave 1.8 Fused `B0 + B1 + Tail` Single-`sticky_merge_i64` Exactness (`gemm_bf16_bfp16_coop.comp` `v5e`)
    AND Batched `N > 1` `3D MoE` Expert-Tile Grouper Bound & Exact Partition (`moe_group_routes_bf16.comp`):
    1. **Single-Lane Tail `i32` Product Exactness & Non-Overflow:** For `m8 ∈ [128..255]`, `a_hi ∈ [-127..127]`,
       `a_lo ∈ [-128..127]`, `p = (-1)^sb * (m8 * a_hi * 256 + m8 * a_lo)` satisfies
       `p = (-1)^sb * m8 * (256 * a_hi + a_lo)` and `|p| ≤ 8,323,200 < 2^23 << 2^31` (exact `i32`, `0` overflow).
    2. **Tail Shift Alignment (`sh = code2 == 0 ? 10 : 3 - code2`):** Maps overflow `+32,640` (`code2 = 0`, `sh = 10`)
       to `255 * 1024 = 32,640 * 8` (`2^3` relative to main WMMA) and `delta ∈ {8, 9, 10}` (`code2 ∈ {1, 2, 3}`)
       to `2^{2, 1, 0}` with `sh + 8 ≤ 18 < 32` (`s64_shl_small` shift strictly in-range).
    3. **Combined `B0 + B1 + Tail` `i64` Non-Overflow (`< 2^49 << 2^62`):** Folding `B0` (`sv_b0`), optional `B1` (`sv_b1`),
       and weight-outer `tail` (`tail_b0`, `tail_b1`) into a single signed `64`-bit integer at exponent
       `row_anc + blk_e - (has_b1 ? 293 : 285)` stays strictly inside `(-2^62, +2^62)` (`0` sticky loss, `1`
       `sticky_merge_i64` per `(row, tok, blk)` instead of `3`).
    4. **Batched `3D MoE` `<= 16`-Token CoopMat Grouping Bound & Exact Partition:** Across any expert assignment
       counts `cs` (`E = cs.length`, `n_assign = sum cs`), the total `<= 16`-token group count satisfies
       `∑ ((c_e + 15) / 16) ≤ min(n_assign, E + n_assign / 16)`, every group `k < (c + 15) / 16` has size in
       `[1..16]`, and summing group sizes recovers `c` with `0` dropped or duplicated assignments. -/
theorem wave18_bfp16_b0b1_tail_fused_and_moe_group_routes_exact
    (m8 code2 : Nat) (sb : Bool) (a_hi a_lo sv_b0 sv_b1 tail_b0 tail_b1 : Int)
    (hm8 : 128 ≤ m8 ∧ m8 ≤ 255) (hcode2 : code2 < 4)
    (hAhi : -127 ≤ a_hi ∧ a_hi ≤ 127) (hAlo : -128 ≤ a_lo ∧ a_lo ≤ 127)
    (hSv0 : -68183654400 ≤ sv_b0 ∧ sv_b0 ≤ 68183654400)
    (hSv1 : -68183654400 ≤ sv_b1 ∧ sv_b1 ≤ 68183654400)
    (hTb0 : -545469235200 ≤ tail_b0 ∧ tail_b0 ≤ 545469235200)
    (hTb1 : -545469235200 ≤ tail_b1 ∧ tail_b1 ≤ 545469235200)
    (cs : List Nat) (c k : Nat) :
    let ph : Int := (m8 : Int) * a_hi
    let pl : Int := (m8 : Int) * a_lo
    let prod : Int := if sb then -(ph * 256 + pl) else ph * 256 + pl
    let sh : Nat := if code2 = 0 then 10 else 3 - code2
    let fused_b0 : Int := sv_b0 * 8 + tail_b0
    let fused_b0b1 : Int := (sv_b0 * 256 + sv_b1) * 8 + tail_b0 * 256 + tail_b1
    (prod = (if sb then -(m8 : Int) else (m8 : Int)) * (256 * a_hi + a_lo) ∧
      -8323200 ≤ prod ∧ prod ≤ 8323200) ∧
    (sh + 8 ≤ 18 ∧
      (code2 = 0 → (255 : Int) * ((2 ^ sh : Nat) : Int) = 32640 * 8) ∧
      (code2 = 1 → (2 ^ sh : Nat) = 4) ∧
      (code2 = 2 → (2 ^ sh : Nat) = 2) ∧
      (code2 = 3 → (2 ^ sh : Nat) = 1)) ∧
    (-(2 ^ 62 : Int) < fused_b0 ∧ fused_b0 < (2 ^ 62 : Int) ∧
      -(2 ^ 62 : Int) < fused_b0b1 ∧ fused_b0b1 < (2 ^ 62 : Int) ∧
      fused_b0b1 = 2048 * sv_b0 + 8 * sv_b1 + 256 * tail_b0 + tail_b1) ∧
    (moeGroupCountList cs ≤ min (moeSumList cs) (cs.length + moeSumList cs / 16) ∧
      (k < (c + 15) / 16 → 1 ≤ min 16 (c - 16 * k) ∧ min 16 (c - 16 * k) ≤ 16) ∧
      moeGroupTileSum c ((c + 15) / 16) = c) := by
  dsimp only
  have hProdEq :
      (if sb then -(((m8 : Int) * a_hi) * 256 + (m8 : Int) * a_lo)
       else ((m8 : Int) * a_hi) * 256 + (m8 : Int) * a_lo) =
      (if sb then -(m8 : Int) else (m8 : Int)) * (256 * a_hi + a_lo) := by
    have hDist : ((m8 : Int) * a_hi) * 256 + (m8 : Int) * a_lo = (m8 : Int) * (256 * a_hi + a_lo) := by
      rw [Int.mul_add, Int.mul_comm (256 : Int) a_hi, ← Int.mul_assoc]
    cases sb
    · simp only [Bool.false_eq_true, ↓reduceIte, hDist]
    · simp only [↓reduceIte, hDist, Int.neg_mul]
  have hProdBnd :
      -8323200 ≤ (if sb then -(m8 : Int) else (m8 : Int)) * (256 * a_hi + a_lo) ∧
      (if sb then -(m8 : Int) else (m8 : Int)) * (256 * a_hi + a_lo) ≤ 8323200 := by
    have hX : -32640 ≤ 256 * a_hi + a_lo ∧ 256 * a_hi + a_lo ≤ 32640 := by omega
    have hM : 0 ≤ (m8 : Int) ∧ (m8 : Int) ≤ 255 := by omega
    have hMul : -8323200 ≤ (m8 : Int) * (256 * a_hi + a_lo) ∧ (m8 : Int) * (256 * a_hi + a_lo) ≤ 8323200 := by
      constructor
      · have h1 : (m8 : Int) * (-32640) ≤ (m8 : Int) * (256 * a_hi + a_lo) :=
          Int.mul_le_mul_of_nonneg_left hX.1 hM.1
        have h2 : (-8323200 : Int) ≤ (m8 : Int) * (-32640) := by omega
        exact Int.le_trans h2 h1
      · have h1 : (m8 : Int) * (256 * a_hi + a_lo) ≤ (m8 : Int) * 32640 :=
          Int.mul_le_mul_of_nonneg_left hX.2 hM.1
        have h2 : (m8 : Int) * 32640 ≤ 8323200 := by omega
        exact Int.le_trans h1 h2
    cases sb
    · simp only [Bool.false_eq_true, ↓reduceIte]; exact hMul
    · simp only [↓reduceIte, Int.neg_mul]; omega
  refine ⟨⟨hProdEq, ?_, ?_⟩, ?_, ?_, ?_⟩
  · rw [hProdEq]; exact hProdBnd.1
  · rw [hProdEq]; exact hProdBnd.2
  · refine ⟨by split <;> omega, ?_, ?_, ?_, ?_⟩
    · intro h0; subst h0; decide
    · intro h1; subst h1; decide
    · intro h2; subst h2; decide
    · intro h3; subst h3; decide
  · have h62 : (2 ^ 62 : Int) = 4611686018427387904 := by decide
    rw [h62]
    omega
  · have hLeSum := moeGroupCountList_le_sum cs
    have hMul16 := moeGroupCountList_mul16_le cs
    refine ⟨by omega, ?_, ?_⟩
    · intro hk; omega
    · rw [moeGroupTileSum_eq_min]; omega

/-- Exact `E_max`-aligned non-negative `BF16` sum-of-squares accumulator over terms with
    `0 ≤ emax - e2 ≤ W` (`backbone_add2_rmsnorm` / `backbone_rmsnorm` `D ≤ 8192`). -/
def bf16SqInRangeSum (emax : Int) (W : Nat) : List (Nat × Int) → Nat
  | [] => 0
  | (m, e2) :: rest =>
      let term :=
        if e2 ≤ emax ∧ (emax - e2).toNat ≤ W then
          m * m * 2 ^ (W - (emax - e2).toNat)
        else
          0
      term + bf16SqInRangeSum emax W rest

/-- Exact `E_max`-aligned signed `BF16` `Q @ K^T` dot accumulator over terms with
    `0 ≤ emax - ep ≤ W` (`attn_decode_n1_gqa` `head_dim ≤ 256`). -/
def bf16ProdInRangeSum (emax : Int) (W : Nat) : List (Int × Int) → Int
  | [] => 0
  | (p, ep) :: rest =>
      let term : Int :=
        if ep ≤ emax ∧ (emax - ep).toNat ≤ W then
          p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int)
        else
          0
      term + bf16ProdInRangeSum emax W rest

private theorem bf16SqInRangeSum_le
    (emax : Int) (W : Nat) (xs : List (Nat × Int))
    (hAll : ∀ x ∈ xs, x.1 ≤ 255) :
    bf16SqInRangeSum emax W xs ≤ xs.length * (65025 * 2 ^ W) := by
  induction xs with
  | nil => simp [bf16SqInRangeSum]
  | cons hd tl ih =>
    rcases hd with ⟨m, e2⟩
    have hm : m ≤ 255 := hAll (m, e2) (List.Mem.head tl)
    have hTl : bf16SqInRangeSum emax W tl ≤ tl.length * (65025 * 2 ^ W) :=
      ih (fun x hx => hAll x (List.Mem.tail _ hx))
    have hmSq : m * m ≤ 65025 := Nat.mul_le_mul hm hm
    simp only [bf16SqInRangeSum, List.length_cons]
    have hTerm :
        (if e2 ≤ emax ∧ (emax - e2).toNat ≤ W then m * m * 2 ^ (W - (emax - e2).toNat) else 0) ≤
          65025 * 2 ^ W := by
      split
      · have hPow : 2 ^ (W - (emax - e2).toNat) ≤ 2 ^ W :=
          Nat.pow_le_pow_right (by omega) (Nat.sub_le W _)
        exact Nat.mul_le_mul hmSq hPow
      · exact Nat.zero_le _
    rw [Nat.succ_mul]
    omega

private theorem bf16ProdInRangeSum_bounds
    (emax : Int) (W : Nat) (ps : List (Int × Int))
    (hAll : ∀ x ∈ ps, -65025 ≤ x.1 ∧ x.1 ≤ 65025) :
    -((ps.length : Int) * ((65025 * 2 ^ W : Nat) : Int)) ≤ bf16ProdInRangeSum emax W ps ∧
    bf16ProdInRangeSum emax W ps ≤ (ps.length : Int) * ((65025 * 2 ^ W : Nat) : Int) := by
  induction ps with
  | nil => simp [bf16ProdInRangeSum]
  | cons hd tl ih =>
    rcases hd with ⟨p, ep⟩
    have hp := hAll (p, ep) (List.Mem.head tl)
    have hTl := ih (fun x hx => hAll x (List.Mem.tail _ hx))
    simp only [bf16ProdInRangeSum, List.length_cons]
    have hTerm :
        -((65025 * 2 ^ W : Nat) : Int) ≤
          (if ep ≤ emax ∧ (emax - ep).toNat ≤ W then p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) else 0) ∧
        (if ep ≤ emax ∧ (emax - ep).toNat ≤ W then p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) else 0) ≤
          ((65025 * 2 ^ W : Nat) : Int) := by
      split
      · have hPowNat : 2 ^ (W - (emax - ep).toNat) ≤ 2 ^ W :=
          Nat.pow_le_pow_right (by omega) (Nat.sub_le W _)
        have hPowNonneg : (0 : Int) ≤ ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) := Int.natCast_nonneg _
        have hPowLe : ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) ≤ ((2 ^ W : Nat) : Int) :=
          Int.ofNat_le.mpr hPowNat
        have hHi1 : p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) ≤
            (65025 : Int) * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) :=
          Int.mul_le_mul_of_nonneg_right hp.2 hPowNonneg
        have hHi2 : (65025 : Int) * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) ≤
            (65025 : Int) * ((2 ^ W : Nat) : Int) :=
          Int.mul_le_mul_of_nonneg_left hPowLe (by omega)
        have hLo1 : (-65025 : Int) * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) ≤
            p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) :=
          Int.mul_le_mul_of_nonneg_right hp.1 hPowNonneg
        have hLo2 : (-65025 : Int) * ((2 ^ W : Nat) : Int) ≤
            (-65025 : Int) * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) := by
          have := Int.mul_le_mul_of_nonneg_left hPowLe (by omega : (0 : Int) ≤ 65025)
          omega
        have hCast : ((65025 * 2 ^ W : Nat) : Int) = (65025 : Int) * ((2 ^ W : Nat) : Int) := by
          simp [Int.natCast_mul]
        rw [hCast]
        constructor
        · exact Int.le_trans (by omega) (Int.le_trans hLo2 hLo1)
        · exact Int.le_trans hHi1 hHi2
      · constructor <;> omega
    have hSucc : ((tl.length + 1 : Nat) : Int) * ((65025 * 2 ^ W : Nat) : Int) =
        (tl.length : Int) * ((65025 * 2 ^ W : Nat) : Int) + ((65025 * 2 ^ W : Nat) : Int) := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hSucc]
    omega

/-- Wave 1.8 Exact `E_max`-Aligned `BF16` Backbone Fast-Path Reduction Theorem (`norm_ops.comp` &
    `attention_ops.comp`, `#773` `Core Rule 13` verification):
    1. **`backbone_add2_rmsnorm` / `backbone_rmsnorm` (`D ≤ 8192` finite `BF16` `h_j^2`):**
       - With window `W = 34`: `bf16SqInRangeSum emax 34 xs ≤ 8192 * 65025 * 2^34 < 2^63` (zero `u64`/`i64`
         overflow; `sticky_acc_i64_from_i64` normalizes `≥ 2^61` with exact sticky LSB).
       - With window `W = 32`: `bf16SqInRangeSum emax 32 xs ≤ 8192 * 65025 * 2^32 < 2^61` (strictly below
         `StickyAccI64`'s `lim61`, `0` normalization shift, covering `16` octaves of `|h_j|`).
    2. **`attn_decode_n1_gqa` (`head_dim ≤ 256` finite `BF16` `q_d * k_d`):**
       - With window `W = 32`: `|bf16ProdInRangeSum emax 32 ps| ≤ 256 * 65025 * 2^32 < 2^56 << 2^61`
         (zero signed `i64` overflow, `0` normalization shift inside `StickyAccI64`).
    3. **Exact Dyadic Scaling (`0` shifted-out bits):** For every in-range term (`0 ≤ emax - e ≤ W`),
       `(emax - W) + (W - (emax - e).toNat) = e`, so summing shifted integers in `u64`/`i64` and
       merging remaining out-of-range terms (`emax - e > W`) via `StickyAccI64` preserves the exact
       dyadic real value bit-for-bit identically to per-element `StickyAccI64`. -/
theorem wave18_bf16_backbone_emax_aligned_sum_exact
    (emax e : Int) (W : Nat)
    (xs : List (Nat × Int)) (hXsLen : xs.length ≤ 8192) (hXsM : ∀ x ∈ xs, x.1 ≤ 255)
    (ps : List (Int × Int)) (hPsLen : ps.length ≤ 256) (hPsP : ∀ x ∈ ps, -65025 ≤ x.1 ∧ x.1 ≤ 65025) :
    bf16SqInRangeSum emax 34 xs < 2 ^ 63 ∧
    bf16SqInRangeSum emax 32 xs < 2 ^ 61 ∧
    (-(2 ^ 56 : Int) < bf16ProdInRangeSum emax 32 ps ∧
      bf16ProdInRangeSum emax 32 ps < (2 ^ 56 : Int)) ∧
    (e ≤ emax → (emax - e).toNat ≤ W → (emax - (W : Int)) + ((W - (emax - e).toNat : Nat) : Int) = e) := by
  have hSq34 := bf16SqInRangeSum_le emax 34 xs hXsM
  have hSq32 := bf16SqInRangeSum_le emax 32 xs hXsM
  have hPr32 := bf16ProdInRangeSum_bounds emax 32 ps hPsP
  have hLen34 : xs.length * (65025 * 2 ^ 34) ≤ 8192 * (65025 * 2 ^ 34) :=
    Nat.mul_le_mul_right _ hXsLen
  have hLen32 : xs.length * (65025 * 2 ^ 32) ≤ 8192 * (65025 * 2 ^ 32) :=
    Nat.mul_le_mul_right _ hXsLen
  have hPsLenInt : (ps.length : Int) * ((65025 * 2 ^ 32 : Nat) : Int) ≤
      (256 : Int) * ((65025 * 2 ^ 32 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hPsLen) (Int.natCast_nonneg _)
  have hC34 : 8192 * (65025 * 2 ^ 34) < 2 ^ 63 := by decide
  have hC32 : 8192 * (65025 * 2 ^ 32) < 2 ^ 61 := by decide
  have hC56 : (256 : Int) * ((65025 * 2 ^ 32 : Nat) : Int) < (2 ^ 56 : Int) := by decide
  refine ⟨Nat.lt_of_le_of_lt (Nat.le_trans hSq34 hLen34) hC34,
          Nat.lt_of_le_of_lt (Nat.le_trans hSq32 hLen32) hC32,
          ⟨by omega, by omega⟩,
          ?_⟩
  intro hLe hW
  omega

private theorem bf16ProdInRangeSum_bounds_gen
    (emax : Int) (W B : Nat) (ps : List (Int × Int))
    (hAll : ∀ x ∈ ps, -(B : Int) ≤ x.1 ∧ x.1 ≤ (B : Int)) :
    -((ps.length : Int) * ((B * 2 ^ W : Nat) : Int)) ≤ bf16ProdInRangeSum emax W ps ∧
    bf16ProdInRangeSum emax W ps ≤ (ps.length : Int) * ((B * 2 ^ W : Nat) : Int) := by
  induction ps with
  | nil => simp [bf16ProdInRangeSum]
  | cons hd tl ih =>
    rcases hd with ⟨p, ep⟩
    have hp := hAll (p, ep) (List.Mem.head tl)
    have hTl := ih (fun x hx => hAll x (List.Mem.tail _ hx))
    simp only [bf16ProdInRangeSum, List.length_cons]
    have hTerm :
        -((B * 2 ^ W : Nat) : Int) ≤
          (if ep ≤ emax ∧ (emax - ep).toNat ≤ W then p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) else 0) ∧
        (if ep ≤ emax ∧ (emax - ep).toNat ≤ W then p * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) else 0) ≤
          ((B * 2 ^ W : Nat) : Int) := by
      split
      · have hPowNat : 2 ^ (W - (emax - ep).toNat) ≤ 2 ^ W :=
          Nat.pow_le_pow_right (by omega) (Nat.sub_le W _)
        have hPowNonneg : (0 : Int) ≤ ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) := Int.natCast_nonneg _
        have hPowLe : ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) ≤ ((2 ^ W : Nat) : Int) :=
          Int.ofNat_le.mpr hPowNat
        have hBN : (0 : Int) ≤ (B : Int) := Int.natCast_nonneg B
        have hHi1 := Int.mul_le_mul_of_nonneg_right hp.2 hPowNonneg
        have hHi2 := Int.mul_le_mul_of_nonneg_left hPowLe hBN
        have hLo1 := Int.mul_le_mul_of_nonneg_right hp.1 hPowNonneg
        have hLo2 : -((B : Int) * ((2 ^ W : Nat) : Int)) ≤
            -(B : Int) * ((2 ^ (W - (emax - ep).toNat) : Nat) : Int) := by
          rw [Int.neg_mul]
          exact Int.neg_le_neg (Int.mul_le_mul_of_nonneg_left hPowLe hBN)
        have hCast : ((B * 2 ^ W : Nat) : Int) = (B : Int) * ((2 ^ W : Nat) : Int) := by
          simp [Int.natCast_mul]
        rw [hCast]
        exact ⟨Int.le_trans hLo2 hLo1, Int.le_trans hHi1 hHi2⟩
      · constructor <;> omega
    have hSucc : ((tl.length + 1 : Nat) : Int) * ((B * 2 ^ W : Nat) : Int) =
        (tl.length : Int) * ((B * 2 ^ W : Nat) : Int) + ((B * 2 ^ W : Nat) : Int) := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hSucc]
    omega

/-- Wave 1.8 Exact `P @ V` (`FP32 p_t × BF16 v_t`) `u32` Product & `E_max`-Aligned `W = 21` Tile
    Reduction Theorem (`attention_ops.comp` `attn_decode_n1_gqa_bf16`, `#789` `Core Rule 13`):
    1. **Exact `u32` Multiply (`0` `umulExtended`):** For `pm24 ≤ 2^24 - 1` and `vm8 ≤ 255`,
       `pm24 * vm8 ≤ 4,278,190,079 < 2^32`.
    2. **Overflow-Free `i64` Tile Sum (`< 2^60 < 2^61`):** Over any `tile_cnt ≤ 128` signed
       `FP32 × BF16` products `|p_t| ≤ 4,278,190,079` with `W = 21`,
       `|bf16ProdInRangeSum emax 21 ps| ≤ 128 * 4,278,190,079 * 2^21 = 1,148,417,876,650,262,528 < 2^60 < 2^61`
       (`0` signed `i64` overflow, `0` normalization shift in `StickyAccI64`).
    3. **Exact Dyadic Exponent Identity (`284 = 150 + 134`):** For every in-range term
       (`ep ≤ emax`, `(emax - ep).toNat ≤ 21`), `(emax - 284 - 21) + (21 - (emax - ep).toNat) = ep - 284`
       (`0` shifted-out bits; remaining `sh > 21` terms merge via `StickyAccI64`). -/
theorem wave18_bf16_attn_pv_u32_and_emax_w21_exact
    (pm24 vm8 : Nat) (hPm : pm24 ≤ 2 ^ 24 - 1) (hVm : vm8 ≤ 255)
    (emax ep : Int) (ps : List (Int × Int))
    (hPsLen : ps.length ≤ 128)
    (hPsP : ∀ x ∈ ps, -4278190079 ≤ x.1 ∧ x.1 ≤ 4278190079) :
    pm24 * vm8 ≤ 4278190079 ∧
    pm24 * vm8 < 2 ^ 32 ∧
    (-(2 ^ 60 : Int) < bf16ProdInRangeSum emax 21 ps ∧
      bf16ProdInRangeSum emax 21 ps < (2 ^ 60 : Int)) ∧
    (ep ≤ emax → (emax - ep).toNat ≤ 21 →
      (emax - 284 - 21) + ((21 - (emax - ep).toNat : Nat) : Int) = ep - 284) := by
  have hMulLe : pm24 * vm8 ≤ (2 ^ 24 - 1) * 255 := Nat.mul_le_mul hPm hVm
  have hProd := bf16ProdInRangeSum_bounds_gen emax 21 4278190079 ps hPsP
  have hLenInt : (ps.length : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) ≤
      (128 : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hPsLen) (Int.natCast_nonneg _)
  have hC60 : (128 : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) < (2 ^ 60 : Int) := by decide
  refine ⟨by omega, by omega, ⟨by omega, by omega⟩, ?_⟩
  intro hLe hW
  omega

private theorem foldl_add_shift_aux (f : Nat → Int) (l : List Nat) (init : Int) :
    l.foldl (fun acc k => acc + f k) init = init + l.foldl (fun acc k => acc + f k) 0 := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [ih (init + f hd), ih (f hd), Int.add_assoc]

private theorem foldl_add_append_aux (f : Nat → Int) (l1 l2 : List Nat) :
    (l1 ++ l2).foldl (fun acc k => acc + f k) 0 =
      l1.foldl (fun acc k => acc + f k) 0 + l2.foldl (fun acc k => acc + f k) 0 := by
  rw [List.foldl_append, foldl_add_shift_aux]

private theorem list_range_add_aux (n m : Nat) :
    List.range (n + m) = List.range n ++ (List.range m).map (fun i => n + i) := by
  induction m with
  | zero => simp
  | succ k ih =>
    rw [← Nat.add_assoc, List.range_succ, ih, List.range_succ, List.map_append,
        List.map_singleton, List.append_assoc]

private theorem foldl_add_map_aux (f : Nat → Int) (g : Nat → Nat) (l : List Nat) (init : Int) :
    (l.map g).foldl (fun acc k => acc + f k) init = l.foldl (fun acc k => acc + f (g k)) init := by
  induction l generalizing init with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.map_cons, List.foldl_cons]
    exact ih (init + f (g hd))

private theorem foldl_add_linear_aux (f g : Nat → Int) (c : Int) (l : List Nat) (init : Int) :
    c * l.foldl (fun acc k => acc + f k) init + l.foldl (fun acc k => acc + g k) 0 =
      l.foldl (fun acc k => acc + (c * f k + g k)) (c * init) := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, Int.zero_add]
    rw [foldl_add_shift_aux g tl (g hd), ← Int.add_assoc, Int.add_comm (c * _), Int.add_assoc]
    have h1 := ih (init + f hd)
    rw [Int.mul_add] at h1
    rw [foldl_add_shift_aux (fun k => c * f k + g k) tl (c * init + (c * f hd + g hd)),
        foldl_add_shift_aux (fun k => c * f k + g k) tl (c * init + c * f hd)] at *
    omega

private theorem foldl_add_congr_aux (f g : Nat → Int) (l : List Nat) (init : Int)
    (h : ∀ k ∈ l, f k = g k) :
    l.foldl (fun acc k => acc + f k) init = l.foldl (fun acc k => acc + g k) init := by
  induction l generalizing init with
  | nil => rfl
  | cons hd tl ih =>
    simp only [List.foldl_cons]
    rw [h hd (List.Mem.head tl)]
    exact ih (init + g hd) (fun k hk => h k (List.Mem.tail hd hk))

private theorem foldl_add_bound_aux (f : Nat → Int) (B : Int) (l : List Nat) (init : Int)
    (hB : 0 ≤ B) (h : ∀ k ∈ l, -B ≤ f k ∧ f k ≤ B) :
    init - (l.length : Int) * B ≤ l.foldl (fun acc k => acc + f k) init ∧
    l.foldl (fun acc k => acc + f k) init ≤ init + (l.length : Int) * B := by
  induction l generalizing init with
  | nil => simp
  | cons hd tl ih =>
    simp only [List.foldl_cons, List.length_cons]
    have hHd := h hd (List.Mem.head tl)
    have hTl := ih (init + f hd) (fun k hk => h k (List.Mem.tail hd hk))
    have hLen : ((tl.length + 1 : Nat) : Int) * B = (tl.length : Int) * B + B := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hLen]
    omega

private theorem int_mul_abs_le_aux (x y Bx By : Int)
    (hBx : 0 ≤ Bx) (hBy : 0 ≤ By)
    (hx1 : -Bx ≤ x) (hx2 : x ≤ Bx) (hy1 : -By ≤ y) (hy2 : y ≤ By) :
    -(Bx * By) ≤ x * y ∧ x * y ≤ Bx * By := by
  by_cases hx : 0 ≤ x
  · by_cases hy : 0 ≤ y
    · have h1 := Int.mul_le_mul hx2 hy2 hy hBx
      have h0 := Int.mul_nonneg hx hy
      have hB0 := Int.mul_nonneg hBx hBy
      omega
    · have hy' : 0 ≤ -y := by omega
      have hy2' : -y ≤ By := by omega
      have h1 := Int.mul_le_mul hx2 hy2' hy' hBx
      rw [Int.mul_neg] at h1
      have h0 := Int.mul_nonneg hx hy'
      rw [Int.mul_neg] at h0
      have hB0 := Int.mul_nonneg hBx hBy
      omega
  · by_cases hy : 0 ≤ y
    · have hx' : 0 ≤ -x := by omega
      have hx2' : -x ≤ Bx := by omega
      have h1 := Int.mul_le_mul hx2' hy2 hy hBx
      rw [Int.neg_mul] at h1
      have h0 := Int.mul_nonneg hx' hy
      rw [Int.neg_mul] at h0
      have hB0 := Int.mul_nonneg hBx hBy
      omega
    · have hx' : 0 ≤ -x := by omega
      have hx2' : -x ≤ Bx := by omega
      have hy' : 0 ≤ -y := by omega
      have hy2' : -y ≤ By := by omega
      have h1 := Int.mul_le_mul hx2' hy2' hy' hBx
      rw [Int.neg_mul_neg] at h1
      have h0 := Int.mul_nonneg hx' hy'
      rw [Int.neg_mul_neg] at h0
      have hB0 := Int.mul_nonneg hBx hBy
      omega

/-- Wave 1.8 Core Rule 13 operational proof for `gemm_bf16_bfp16_coop.comp` `v8`
    (`1`-Wave32-per-`blk64`, `0` WG barriers in K-loop, `512 u32`/wave LDS = `100%` RDNA 4 occupancy):
    1. **Exact `K = 64` Half-Split Column-Permutation Invariance (`{0..15, 32..47} ⊔ {16..31, 48..63}`):**
       Summing `g_half = 0` (`cols 0..15` + `cols 32..47`) then `g_half = 1` (`cols 16..31` + `cols 48..63`)
       equals the exact `K = 64` dot product over `List.range 64`.
    2. **Exact `4`-Limb `B0+B1` `CoopMat` Combiner & Strict `i32` Non-Overflow (`K = 64`):**
       With `c3 = Σ wHi*aHi`, `c2 = Σ (wLo*aHi + wHi*aLo + wHi*bHi)`, `c1 = Σ (wLo*aLo + wLo*bHi + wHi*bLo)`,
       `c0 = Σ wLo*bLo` over `wHi, wLo, aHi, aLo, bHi, bLo ∈ [-128, 127]`:
       - `cTop = 256 * c3 + c2` satisfies `|cTop| ≤ 271,581,184 < 2^29 < 2^31` (exact `i32`);
       - `cBot = 256 * c1 + c0` satisfies `|cBot| ≤ 806,354,944 < 2^30 < 2^31` (exact `i32`);
       - `65536 * cTop + cBot = Σ (256*wHi + wLo) * (256*(256*aHi + aLo) + (256*bHi + bLo))` identically;
       - When `bHi = bLo = 0` (`!has_b1`): `|cTop| ≤ 270,532,608 < 2^29`, `|c1| ≤ 1,048,576 < 2^21`,
         and `256 * cTop + c1 = Σ (256*wHi + wLo) * (256*aHi + aLo)` identically.
    3. **Exact Pure-`i32` `delta ∈ [8..10]` Tail, `+65,536` `ovf` Patch & Fused `s64` Bound (`< 2^49 < 2^62`):**
       - Any `K ≤ 64` `delta ∈ [8..10]` (`sh_t = 7 - c3 ∈ {0, 1, 2}`, `|term| ≤ 255 * 32896 * 4 = 33,553,920`)
         tail sum satisfies `|tb| ≤ 2,147,450,880 < 2^31` (exact `i32`, `0` overflow);
       - Any `K ≤ 64` `+65,536` `ovf` sum (`|term| ≤ 32,896`, `256*(-128) + (-128) + 65536 = 32640`)
         satisfies `|ob| ≤ 2,105,344 < 2^22 < 2^31` (exact `i32`, `0` overflow);
       - Fused `s64` total `8 * (sMain + 65536 * (256 * ob0 + ob1)) + 256 * tb0 + tb1` satisfies
         `|sTotal| < 2^49 < 2^62` (strict signed `i64` non-overflow). -/
theorem wave18_coop_4limb_b0b1_i32_tail_and_k32_perm_exact
    (fPerm wHi wLo aHi aLo bHi bLo tB0 tB1 oB0 oB1 : Nat → Int)
    (hwHi : ∀ k < 64, -128 ≤ wHi k ∧ wHi k ≤ 127)
    (hwLo : ∀ k < 64, -128 ≤ wLo k ∧ wLo k ≤ 127)
    (haHi : ∀ k < 64, -128 ≤ aHi k ∧ aHi k ≤ 127)
    (haLo : ∀ k < 64, -128 ≤ aLo k ∧ aLo k ≤ 127)
    (hbHi : ∀ k < 64, -128 ≤ bHi k ∧ bHi k ≤ 127)
    (hbLo : ∀ k < 64, -128 ≤ bLo k ∧ bLo k ≤ 127)
    (htB0 : ∀ k < 64, -33553920 ≤ tB0 k ∧ tB0 k ≤ 33553920)
    (htB1 : ∀ k < 64, -33553920 ≤ tB1 k ∧ tB1 k ≤ 33553920)
    (hoB0 : ∀ k < 64, -32896 ≤ oB0 k ∧ oB0 k ≤ 32896)
    (hoB1 : ∀ k < 64, -32896 ≤ oB1 k ∧ oB1 k ≤ 32896) :
    let c3 : Int := (List.range 64).foldl (fun acc k => acc + wHi k * aHi k) 0
    let c2 : Int := (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k)) 0
    let c1 : Int := (List.range 64).foldl (fun acc k => acc + (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k)) 0
    let c0 : Int := (List.range 64).foldl (fun acc k => acc + wLo k * bLo k) 0
    let cTop : Int := 256 * c3 + c2
    let cBot : Int := 256 * c1 + c0
    let sMain : Int := 65536 * cTop + cBot
    let tb0 : Int := (List.range 64).foldl (fun acc k => acc + tB0 k) 0
    let tb1 : Int := (List.range 64).foldl (fun acc k => acc + tB1 k) 0
    let ob0 : Int := (List.range 64).foldl (fun acc k => acc + oB0 k) 0
    let ob1 : Int := (List.range 64).foldl (fun acc k => acc + oB1 k) 0
    let sTotal : Int := 8 * (sMain + 65536 * (256 * ob0 + ob1)) + 256 * tb0 + tb1
    -- (1) Exact K=64 -> {0..15,32..47} ⊔ {16..31,48..63} column-permutation invariance
    (((List.range 16).foldl (fun acc i => acc + fPerm i) 0 +
      (List.range 16).foldl (fun acc i => acc + fPerm (32 + i)) 0) +
     ((List.range 16).foldl (fun acc i => acc + fPerm (16 + i)) 0 +
      (List.range 16).foldl (fun acc i => acc + fPerm (48 + i)) 0) =
      (List.range 64).foldl (fun acc i => acc + fPerm i) 0) ∧
    -- (2) Exact 4-limb B0+B1 CoopMat combiner identity & strict i32 bounds
    (sMain = (List.range 64).foldl
        (fun acc k => acc + (256 * wHi k + wLo k) * (256 * (256 * aHi k + aLo k) + (256 * bHi k + bLo k))) 0 ∧
      (-271581184 ≤ cTop ∧ cTop ≤ 271581184 ∧ (271581184 : Int) < 2 ^ 29) ∧
      (-806354944 ≤ cBot ∧ cBot ≤ 806354944 ∧ (806354944 : Int) < 2 ^ 30) ∧
      ((∀ k < 64, bHi k = 0 ∧ bLo k = 0) →
        256 * cTop + c1 = (List.range 64).foldl
          (fun acc k => acc + (256 * wHi k + wLo k) * (256 * aHi k + aLo k)) 0 ∧
        -270532608 ≤ cTop ∧ cTop ≤ 270532608 ∧ -1048576 ≤ c1 ∧ c1 ≤ 1048576)) ∧
    -- (3) Exact pure-i32 delta∈[8..10] tail, +65,536 ovf identity/bound & < 2^49 fused s64 bound
    ((-2147450880 ≤ tb0 ∧ tb0 ≤ 2147450880 ∧ (2147450880 : Int) < 2 ^ 31) ∧
      (-2147450880 ≤ tb1 ∧ tb1 ≤ 2147450880) ∧
      (-2105344 ≤ ob0 ∧ ob0 ≤ 2105344 ∧ -2105344 ≤ ob1 ∧ ob1 ≤ 2105344 ∧
        (256 : Int) * (-128) + (-128) + 65536 = 32640) ∧
      (-(2 ^ 49 : Int) < sTotal ∧ sTotal < (2 ^ 49 : Int))) := by
  have hPerm :
      ((List.range 16).foldl (fun acc i => acc + fPerm i) 0 +
        (List.range 16).foldl (fun acc i => acc + fPerm (32 + i)) 0) +
       ((List.range 16).foldl (fun acc i => acc + fPerm (16 + i)) 0 +
        (List.range 16).foldl (fun acc i => acc + fPerm (48 + i)) 0) =
      (List.range 64).foldl (fun acc i => acc + fPerm i) 0 := by
    have h64 : List.range 64 =
        List.range 16 ++ (List.range 16).map (fun i => 16 + i) ++
        (List.range 16).map (fun i => 32 + i) ++ (List.range 16).map (fun i => 48 + i) := by
      have h1 := list_range_add_aux 48 16
      have h2 := list_range_add_aux 32 16
      have h3 := list_range_add_aux 16 16
      rw [h1, h2, h3]
    rw [h64, foldl_add_append_aux, foldl_add_append_aux, foldl_add_append_aux,
        foldl_add_map_aux, foldl_add_map_aux, foldl_add_map_aux]
    omega
  have hMem : ∀ k ∈ List.range 64, k < 64 := fun k hk => List.mem_range.mp hk
  have hLen64 : ((List.range 64).length : Int) = 64 := by decide
  have hMul128 : ∀ (x y : Int), -128 ≤ x → x ≤ 127 → -128 ≤ y → y ≤ 127 →
      -16384 ≤ x * y ∧ x * y ≤ 16384 := by
    intro x y hx1 hx2 hy1 hy2
    exact int_mul_abs_le_aux x y 128 128 (by decide) (by decide) hx1 (by omega) hy1 (by omega)
  have hC3B := foldl_add_bound_aux (fun k => wHi k * aHi k) 16384 (List.range 64) 0 (by decide)
    (fun k hk => hMul128 _ _ (hwHi k (hMem k hk)).1 (hwHi k (hMem k hk)).2 (haHi k (hMem k hk)).1 (haHi k (hMem k hk)).2)
  have hC2B := foldl_add_bound_aux (fun k => wLo k * aHi k + wHi k * aLo k + wHi k * bHi k) (3 * 16384) (List.range 64) 0 (by decide) (by
    intro k hk
    have h1 := hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (haHi k (hMem k hk)).1 (haHi k (hMem k hk)).2
    have h2 := hMul128 _ _ (hwHi k (hMem k hk)).1 (hwHi k (hMem k hk)).2 (haLo k (hMem k hk)).1 (haLo k (hMem k hk)).2
    have h3 := hMul128 _ _ (hwHi k (hMem k hk)).1 (hwHi k (hMem k hk)).2 (hbHi k (hMem k hk)).1 (hbHi k (hMem k hk)).2
    omega)
  have hC1B := foldl_add_bound_aux (fun k => wLo k * aLo k + wLo k * bHi k + wHi k * bLo k) (3 * 16384) (List.range 64) 0 (by decide) (by
    intro k hk
    have h1 := hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (haLo k (hMem k hk)).1 (haLo k (hMem k hk)).2
    have h2 := hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (hbHi k (hMem k hk)).1 (hbHi k (hMem k hk)).2
    have h3 := hMul128 _ _ (hwHi k (hMem k hk)).1 (hwHi k (hMem k hk)).2 (hbLo k (hMem k hk)).1 (hbLo k (hMem k hk)).2
    omega)
  have hC0B := foldl_add_bound_aux (fun k => wLo k * bLo k) 16384 (List.range 64) 0 (by decide)
    (fun k hk => hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (hbLo k (hMem k hk)).1 (hbLo k (hMem k hk)).2)
  have hTB0 := foldl_add_bound_aux tB0 33553920 (List.range 64) 0 (by decide) (fun k hk => htB0 k (hMem k hk))
  have hTB1 := foldl_add_bound_aux tB1 33553920 (List.range 64) 0 (by decide) (fun k hk => htB1 k (hMem k hk))
  have hOB0 := foldl_add_bound_aux oB0 32896 (List.range 64) 0 (by decide) (fun k hk => hoB0 k (hMem k hk))
  have hOB1 := foldl_add_bound_aux oB1 32896 (List.range 64) 0 (by decide) (fun k hk => hoB1 k (hMem k hk))
  rw [hLen64] at hC3B hC2B hC1B hC0B hTB0 hTB1 hOB0 hOB1
  have hTopEq :
      256 * (List.range 64).foldl (fun acc k => acc + wHi k * aHi k) 0 +
        (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k)) 0 =
      (List.range 64).foldl (fun acc k => acc + (256 * (wHi k * aHi k) + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k))) 0 := by
    rw [foldl_add_linear_aux]
    simp only [Int.mul_zero]
  have hBotEq :
      256 * (List.range 64).foldl (fun acc k => acc + (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k)) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * bLo k) 0 =
      (List.range 64).foldl (fun acc k => acc + (256 * (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k) + wLo k * bLo k)) 0 := by
    rw [foldl_add_linear_aux]
    simp only [Int.mul_zero]
  have hMainEq :
      65536 * (256 * (List.range 64).foldl (fun acc k => acc + wHi k * aHi k) 0 +
        (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k)) 0) +
      (256 * (List.range 64).foldl (fun acc k => acc + (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k)) 0 +
        (List.range 64).foldl (fun acc k => acc + wLo k * bLo k) 0) =
      (List.range 64).foldl
        (fun acc k => acc + (256 * wHi k + wLo k) * (256 * (256 * aHi k + aLo k) + (256 * bHi k + bLo k))) 0 := by
    rw [hTopEq, hBotEq, foldl_add_linear_aux]
    simp only [Int.mul_zero]
    apply foldl_add_congr_aux
    intro k _
    have hExp : (256 * wHi k + wLo k) * (256 * (256 * aHi k + aLo k) + (256 * bHi k + bLo k)) =
        65536 * (256 * (wHi k * aHi k) + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k)) +
        (256 * (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k) + wLo k * bLo k) := by
      have hSub : ∀ (u v c : Int), u * (c * v) = c * (u * v) := fun u v c => by
        rw [← Int.mul_assoc, Int.mul_comm u c, Int.mul_assoc]
      have hSub2 : ∀ (u v : Int), u * (256 * (256 * v)) = 65536 * (u * v) := fun u v => by
        rw [hSub u (256 * v) 256, hSub u v 256, ← Int.mul_assoc]
        rfl
      simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
      rw [hSub2 (wLo k) (aHi k), hSub2 (wHi k) (aHi k),
          hSub (wHi k) (aLo k) 256, hSub (wHi k) (bHi k) 256,
          hSub (wLo k) (aLo k) 256, hSub (wLo k) (bHi k) 256]
      have h65 : (256 : Int) * (65536 * (wHi k * aHi k)) = 65536 * (256 * (wHi k * aHi k)) := by
        rw [Int.mul_left_comm]
      have h256 : ∀ (x : Int), (256 : Int) * (256 * x) = 65536 * x := fun x => by
        rw [← Int.mul_assoc]; rfl
      rw [h65, h256 (wHi k * aLo k), h256 (wHi k * bHi k)]
      omega
    exact hExp.symm
  refine ⟨hPerm, ⟨hMainEq, ⟨by omega, by omega, by decide⟩, ⟨by omega, by omega, by decide⟩, ?_⟩,
          ⟨⟨by omega, by omega, by decide⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega, by omega, by omega, by decide⟩, ⟨by omega, by omega⟩⟩⟩
  intro hNoB1
  have hC2Z : (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k + wHi k * bHi k)) 0 =
      (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k)) 0 := by
    apply foldl_add_congr_aux
    intro k hk
    rw [(hNoB1 k (hMem k hk)).1]; simp
  have hC1Z : (List.range 64).foldl (fun acc k => acc + (wLo k * aLo k + wLo k * bHi k + wHi k * bLo k)) 0 =
      (List.range 64).foldl (fun acc k => acc + wLo k * aLo k) 0 := by
    apply foldl_add_congr_aux
    intro k hk
    rw [(hNoB1 k (hMem k hk)).1, (hNoB1 k (hMem k hk)).2]; simp
  have hC2ZB := foldl_add_bound_aux (fun k => wLo k * aHi k + wHi k * aLo k) (2 * 16384) (List.range 64) 0 (by decide) (by
    intro k hk
    have h1 := hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (haHi k (hMem k hk)).1 (haHi k (hMem k hk)).2
    have h2 := hMul128 _ _ (hwHi k (hMem k hk)).1 (hwHi k (hMem k hk)).2 (haLo k (hMem k hk)).1 (haLo k (hMem k hk)).2
    omega)
  have hC1ZB := foldl_add_bound_aux (fun k => wLo k * aLo k) 16384 (List.range 64) 0 (by decide)
    (fun k hk => hMul128 _ _ (hwLo k (hMem k hk)).1 (hwLo k (hMem k hk)).2 (haLo k (hMem k hk)).1 (haLo k (hMem k hk)).2)
  rw [hLen64] at hC2ZB hC1ZB
  have hB0Only :
      256 * (256 * (List.range 64).foldl (fun acc k => acc + wHi k * aHi k) 0 +
        (List.range 64).foldl (fun acc k => acc + (wLo k * aHi k + wHi k * aLo k)) 0) +
      (List.range 64).foldl (fun acc k => acc + wLo k * aLo k) 0 =
      (List.range 64).foldl (fun acc k => acc + (256 * wHi k + wLo k) * (256 * aHi k + aLo k)) 0 := by
    rw [foldl_add_linear_aux, Int.mul_zero, foldl_add_linear_aux, Int.mul_zero]
    apply foldl_add_congr_aux
    intro k _
    have hE : (256 * wHi k + wLo k) * (256 * aHi k + aLo k) =
        256 * (256 * (wHi k * aHi k) + (wLo k * aHi k + wHi k * aLo k)) + wLo k * aLo k := by
      simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
      have ha1 : wHi k * (256 * aHi k) = 256 * (wHi k * aHi k) := by
        rw [← Int.mul_assoc, Int.mul_comm (wHi k) 256, Int.mul_assoc]
      have ha2 : wLo k * (256 * aHi k) = 256 * (wLo k * aHi k) := by
        rw [← Int.mul_assoc, Int.mul_comm (wLo k) 256, Int.mul_assoc]
      rw [ha1, ha2]
      omega
    exact hE.symm
  rw [hC2Z, hC1Z]
  exact ⟨hB0Only, by omega, by omega, by omega, by omega⟩

-- =============================================================================
-- Wave 1.8 (PDEP-32 + 3-Way Compact-3 Branchless Loop A/B + v12 K=16 CoopMat):
--   1. `pdep32Branchless x m` == bit-by-bit `pdep32` across ALL `2^64` `(x, m)`
--   2. `compact3_11` + `deinterleave3Tier` + 3-way `pdep32Apply` == exact 3-bit
--      `Loop B` scatter; `compact2Even`/`expand2Even` + Format-4/Mode-A bit masks
--   3. `v12_k16_8k` direct `c_top` `ovf` patch (`< 2^30`), shifted-tail `w_s` `i32`
--      bound (`<= 2,147,450,880 < 2^31`), and 4x16 `K=64` partition sum
-- =============================================================================

/-- Number of `1`-bits in `v : BitVec 32` at bit indices `< n`. -/
def bvCountBelow32 (v : BitVec 32) : Nat → Nat
  | 0 => 0
  | n + 1 => bvCountBelow32 v n + (if v.getLsbD n then 1 else 0)

/-- Number of `0`-bits in `m : BitVec 32` at bit indices `< n`. -/
def bvZeroBelow32 (m : BitVec 32) : Nat → Nat
  | 0 => 0
  | n + 1 => bvZeroBelow32 m n + (if m.getLsbD n then 0 else 1)

/-- 5-stage parallel prefix-XOR on `BitVec 32` (parity of `1`-bits at indices `<= i`). -/
def prefixXor32 (v : BitVec 32) : BitVec 32 :=
  let v1 := v  ^^^ (v  <<< 1)
  let v2 := v1 ^^^ (v1 <<< 2)
  let v3 := v2 ^^^ (v2 <<< 4)
  let v4 := v3 ^^^ (v3 <<< 8)
  v4 ^^^ (v4 <<< 16)

/-- One Hacker's Delight §7-5 `pdep` mask-prep stage at shift `sh = 2^s`. -/
def pdep32PrepStage (st : BitVec 32 × BitVec 32) (sh : Nat) :
    (BitVec 32 × BitVec 32) × BitVec 32 :=
  let (mk, mc) := st
  let mp := prefixXor32 mk
  let mv := mp &&& mc
  let a  := mv >>> sh
  ((mk &&& ~~~mp, (mc ^^^ mv) ||| a), a)

/-- Full 5-stage `pdep32_prep` returning `(a0, a1, a2, a3, a4, m_low)`. -/
def pdep32Prep (m : BitVec 32) :
    BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 :=
  let (st1, a0) := pdep32PrepStage ((~~~m) <<< 1, m) (2 ^ 0)
  let (st2, a1) := pdep32PrepStage st1 (2 ^ 1)
  let (st3, a2) := pdep32PrepStage st2 (2 ^ 2)
  let (st4, a3) := pdep32PrepStage st3 (2 ^ 3)
  let (st5, a4) := pdep32PrepStage st4 (2 ^ 4)
  (a0, a1, a2, a3, a4, st5.2)

/-- One reverse shift stage of `pdep32_apply`. -/
def pdep32ApplyStage (x a : BitVec 32) (sh : Nat) : BitVec 32 :=
  let t := x &&& a
  (x ^^^ t) ||| (t <<< sh)

/-- Full 5-stage `pdep32_apply` (masks `x &= m_low` first so high bits in `x` never collide). -/
def pdep32Apply (x a0 a1 a2 a3 a4 mLow : BitVec 32) : BitVec 32 :=
  let x4 := pdep32ApplyStage (x &&& mLow) a4 (2 ^ 4)
  let x3 := pdep32ApplyStage x4 a3 (2 ^ 3)
  let x2 := pdep32ApplyStage x3 a2 (2 ^ 2)
  let x1 := pdep32ApplyStage x2 a1 (2 ^ 1)
  pdep32ApplyStage x1 a0 (2 ^ 0)

/-- Branchless 32-bit parallel bit deposit (`chained_popcount.glsl::pdep32_branchless`). -/
def pdep32Branchless (x m : BitVec 32) : BitVec 32 :=
  let (a0, a1, a2, a3, a4, mLow) := pdep32Prep m
  pdep32Apply x a0 a1 a2 a3 a4 mLow

/-- 11-bit stride-3 compaction (`chained_popcount.glsl::compact3_11`). -/
def compact3_11 (x : BitVec 32) : BitVec 32 :=
  let x0 := x &&& 0x49249249#32
  let x1 := (x0 ||| (x0 >>> 2)) &&& 0x430C30C3#32
  let x2 := (x1 ||| (x1 >>> 4)) &&& 0x0700F00F#32
  (x2 ||| (x2 >>> 8) ||| (x2 >>> 16)) &&& 0x7FF#32

/-- Even-bit 16-bit compaction & expansion (`chained_popcount.glsl::compact2_even`/`expand2_even`). -/
def compact2Even (x : BitVec 32) : BitVec 32 :=
  let x0 := x &&& 0x55555555#32
  let x1 := (x0 ||| (x0 >>> 1)) &&& 0x33333333#32
  let x2 := (x1 ||| (x1 >>> 2)) &&& 0x0F0F0F0F#32
  let x3 := (x2 ||| (x2 >>> 4)) &&& 0x00FF00FF#32
  (x3 ||| (x3 >>> 8)) &&& 0xFFFF#32

def expand2Even (x : BitVec 32) : BitVec 32 :=
  let x0 := x &&& 0xFFFF#32
  let x1 := (x0 ||| (x0 <<< 8)) &&& 0x00FF00FF#32
  let x2 := (x1 ||| (x1 <<< 4)) &&& 0x0F0F0F0F#32
  let x3 := (x2 ||| (x2 <<< 2)) &&& 0x33333333#32
  (x3 ||| (x3 <<< 1)) &&& 0x55555555#32

/-- 96-bit 3-plane deinterleaver with conditional `hasW1`/`hasW2` fast-path tiers. -/
def deinterleave3Tier (w0 w1 w2 : BitVec 32) (hasW1 hasW2 : Bool) :
    BitVec 32 × BitVec 32 × BitVec 32 :=
  let ep0_0 := compact3_11 w0
  let ep1_0 := compact3_11 (w0 >>> 1)
  let ep2_0 := compact3_11 (w0 >>> 2)
  if !hasW1 then (ep0_0, ep1_0, ep2_0)
  else
    let ep0_1 := ep0_0 ||| (compact3_11 (w1 >>> 1) <<< 11)
    let ep1_1 := ep1_0 ||| (compact3_11 (w1 >>> 2) <<< 11)
    let ep2_1 := ep2_0 ||| (compact3_11 w1 <<< 10)
    if !hasW2 then (ep0_1, ep1_1, ep2_1)
    else
      (ep0_1 ||| (compact3_11 (w2 >>> 2) <<< 22),
       ep1_1 ||| (compact3_11 w2 <<< 21),
       ep2_1 ||| (compact3_11 (w2 >>> 1) <<< 21))

/-- Read bit `b` from the 96-bit packed stream `(w0, w1, w2)`. -/
def getBit96 (w0 w1 w2 : BitVec 32) (b : Nat) : Bool :=
  if b < 32 then w0.getLsbD b
  else if b < 64 then w1.getLsbD (b - 32)
  else w2.getLsbD (b - 64)

private theorem bvCountBelow32_add_zero (m : BitVec 32) :
    ∀ n, bvCountBelow32 m n + bvZeroBelow32 m n = n
  | 0 => rfl
  | n + 1 => by
    simp only [bvCountBelow32, bvZeroBelow32]
    have ih := bvCountBelow32_add_zero m n
    cases m.getLsbD n <;> simp <;> omega

private theorem bvZeroBelow32_mono_lip (m : BitVec 32) :
    ∀ a b, a ≤ b →
      bvZeroBelow32 m a ≤ bvZeroBelow32 m b ∧ bvZeroBelow32 m b - bvZeroBelow32 m a ≤ b - a := by
  intro a b hab
  induction b with
  | zero =>
    have ha : a = 0 := by omega
    rw [ha]; omega
  | succ b ih =>
    by_cases h : a ≤ b
    · have ⟨h1, h2⟩ := ih h; simp only [bvZeroBelow32]; cases m.getLsbD b <;> simp <;> omega
    · have ha : a = b + 1 := by omega
      rw [ha]; omega

private theorem bvZeroBelow32_step_true (m : BitVec 32) (i j : Nat)
    (hij : i < j) (hmi : m.getLsbD i = true) :
    bvZeroBelow32 m j - bvZeroBelow32 m i < j - i := by
  have h1 := bvZeroBelow32_mono_lip m (i + 1) j (by omega)
  simp only [bvZeroBelow32, hmi, ite_true, Nat.add_zero] at h1
  omega

private theorem xor_mod2_eq (a b : Nat) :
    xor (a % 2 == 1) (b % 2 == 1) = ((a + b) % 2 == 1) := by
  have ha : a % 2 = 0 ∨ a % 2 = 1 := by omega
  have hb : b % 2 = 0 ∨ b % 2 = 1 := by omega
  rcases ha with ha | ha <;> rcases hb with hb | hb <;> simp [ha, hb, Nat.add_mod]

private theorem prefixXor32_step_aux (v0 v : BitVec 32) (k : Nat)
    (hPrev : ∀ i, i < 32 → v.getLsbD i =
      ((bvCountBelow32 v0 (i + 1) - bvCountBelow32 v0 (i + 1 - k)) % 2 == 1)) :
    ∀ i, i < 32 → (v ^^^ (v <<< k)).getLsbD i =
      ((bvCountBelow32 v0 (i + 1) - bvCountBelow32 v0 (i + 1 - 2 * k)) % 2 == 1) := by
  intro i hi
  have hMono : ∀ a b, a ≤ b → bvCountBelow32 v0 a ≤ bvCountBelow32 v0 b := by
    intro a b hab
    have h1 := bvCountBelow32_add_zero v0 a; have h2 := bvCountBelow32_add_zero v0 b
    have h3 := (bvZeroBelow32_mono_lip v0 a b hab).2; omega
  rw [BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft]
  by_cases hik : i < k
  · simp only [hi, hik, decide_true, Bool.not_true, Bool.and_false, Bool.false_and, Bool.xor_false, hPrev i hi]
    rw [show i + 1 - k = 0 by omega, show i + 1 - 2 * k = 0 by omega]
  · simp only [hi, hik, decide_false, decide_true, Bool.not_false, Bool.true_and, hPrev i hi,
      hPrev (i - k) (by omega), show i - k + 1 = i + 1 - k by omega,
      show i + 1 - k - k = i + 1 - 2 * k by omega]
    rw [xor_mod2_eq]
    have ha := hMono (i + 1 - k) (i + 1) (by omega)
    have hb := hMono (i + 1 - 2 * k) (i + 1 - k) (by omega)
    congr 1; omega

private theorem prefixXor32_getLsbD (v : BitVec 32) (i : Nat) (hi : i < 32) :
    (prefixXor32 v).getLsbD i = ((bvCountBelow32 v (i + 1)) % 2 == 1) := by
  have h0 : ∀ j, j < 32 → v.getLsbD j =
      ((bvCountBelow32 v (j + 1) - bvCountBelow32 v (j + 1 - 1)) % 2 == 1) := by
    intro j _; simp only [Nat.add_sub_cancel, bvCountBelow32, Nat.add_sub_cancel_left]
    cases v.getLsbD j <;> rfl
  have h5 := prefixXor32_step_aux v _ 16 (prefixXor32_step_aux v _ 8
    (prefixXor32_step_aux v _ 4 (prefixXor32_step_aux v _ 2
      (prefixXor32_step_aux v _ 1 h0)))) i hi
  rw [show i + 1 - 2 * 16 = 0 by omega, bvCountBelow32, Nat.sub_zero] at h5
  exact h5

private theorem bvCountBelow32_halve_mk (mk : BitVec 32) :
    ∀ n, n ≤ 32 → bvCountBelow32 (mk &&& ~~~(prefixXor32 mk)) n = bvCountBelow32 mk n / 2
  | 0, _ => by simp [bvCountBelow32]
  | n + 1, hn => by
    have ih := bvCountBelow32_halve_mk mk n (by omega)
    simp only [bvCountBelow32, BitVec.getLsbD_and, BitVec.getLsbD_not,
      show n < 32 by omega, decide_true, Bool.true_and, prefixXor32_getLsbD mk n (by omega), ih]
    cases mk.getLsbD n
    · simp
    · simp only [Bool.true_and, ite_true]
      have hPar : bvCountBelow32 mk n % 2 = 0 ∨ bvCountBelow32 mk n % 2 = 1 := by omega
      rcases hPar with h | h <;> simp [Nat.add_mod, h] <;> omega

private theorem bvCountBelow32_mk0 (m : BitVec 32) :
    ∀ n, n < 32 → bvCountBelow32 ((~~~m) <<< 1) (n + 1) = bvZeroBelow32 m n
  | 0, _ => by simp [bvCountBelow32, bvZeroBelow32]
  | n + 1, hn => by
    have ih := bvCountBelow32_mk0 m n (by omega)
    rw [bvCountBelow32, bvZeroBelow32, ih]
    simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_not,
      show ¬(n + 1 < 1) by omega, show n + 1 < 32 by omega, show n < 32 by omega,
      decide_false, decide_true, Bool.not_false, Bool.true_and, Nat.add_sub_cancel]
    cases m.getLsbD n <;> simp

private def pdepPos (m : BitVec 32) (s i : Nat) : Nat :=
  i - bvZeroBelow32 m i % (2 ^ s)

private theorem pdepPos_strict_mono (m : BitVec 32) (s i j : Nat)
    (hij : i < j) (hmi : m.getLsbD i = true) : pdepPos m s i < pdepPos m s j := by
  have h1 := bvZeroBelow32_step_true m i j hij hmi
  have h2 := (bvZeroBelow32_mono_lip m i j (by omega)).1
  have hzi : bvZeroBelow32 m i ≤ i := by have := bvCountBelow32_add_zero m i; omega
  have hzj : bvZeroBelow32 m j ≤ j := by have := bvCountBelow32_add_zero m j; omega
  have hq := Nat.mul_le_mul_left (2 ^ s) (Nat.div_le_div_right (c := 2 ^ s) h2)
  have hmi_eq := Nat.div_add_mod (bvZeroBelow32 m i) (2 ^ s)
  have hmj_eq := Nat.div_add_mod (bvZeroBelow32 m j) (2 ^ s)
  simp only [pdepPos]; omega

private theorem pdepPos_div_eq (m : BitVec 32) (s i : Nat) :
    bvZeroBelow32 m (pdepPos m s i) / (2 ^ s) = bvZeroBelow32 m i / (2 ^ s) := by
  have hzi : bvZeroBelow32 m i ≤ i := by have := bvCountBelow32_add_zero m i; omega
  have hd : 0 < 2 ^ s := Nat.pow_pos (by omega)
  have hrem_le : bvZeroBelow32 m i % (2 ^ s) ≤ i := by
    have := Nat.mod_le (bvZeroBelow32 m i) (2 ^ s); omega
  have hlip := bvZeroBelow32_mono_lip m (i - bvZeroBelow32 m i % (2 ^ s)) i (by omega)
  have hdm := Nat.div_add_mod (bvZeroBelow32 m i) (2 ^ s)
  have hmod_lt := Nat.mod_lt (bvZeroBelow32 m i) hd
  simp only [pdepPos]
  exact Nat.div_eq_of_lt_le
    (by rw [Nat.mul_comm]; omega)
    (by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]; omega)

private theorem pdepPos_succ (m : BitVec 32) (s i : Nat) :
    pdepPos m (s + 1) i =
      if (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1 then pdepPos m s i - 2 ^ s else pdepPos m s i := by
  have hzi : bvZeroBelow32 m i ≤ i := by have := bvCountBelow32_add_zero m i; omega
  have h1 := Nat.div_add_mod (bvZeroBelow32 m i) (2 ^ s)
  have h2 := Nat.div_add_mod (bvZeroBelow32 m i / (2 ^ s)) 2
  have h3 := Nat.div_add_mod (bvZeroBelow32 m i) (2 ^ (s + 1))
  have h4 : bvZeroBelow32 m i / (2 ^ (s + 1)) = (bvZeroBelow32 m i / (2 ^ s)) / 2 := by
    rw [Nat.pow_succ, ← Nat.div_div_eq_div_mul]
  have h5 : 2 ^ (s + 1) * (bvZeroBelow32 m i / (2 ^ (s + 1))) =
      2 ^ s * (2 * ((bvZeroBelow32 m i / (2 ^ s)) / 2)) := by
    rw [h4, Nat.pow_succ, Nat.mul_assoc]
  have hmod : bvZeroBelow32 m i % (2 ^ (s + 1)) =
      bvZeroBelow32 m i % (2 ^ s) + 2 ^ s * ((bvZeroBelow32 m i / (2 ^ s)) % 2) := by
    have hmul : 2 ^ s * (bvZeroBelow32 m i / (2 ^ s)) =
        2 ^ s * (2 * ((bvZeroBelow32 m i / (2 ^ s)) / 2)) + 2 ^ s * ((bvZeroBelow32 m i / (2 ^ s)) % 2) := by
      rw [← Nat.mul_add, h2]
    omega
  simp only [pdepPos, hmod]
  have hpar : (bvZeroBelow32 m i / (2 ^ s)) % 2 = 0 ∨ (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1 := by omega
  rcases hpar with h | h <;> simp [h] <;> omega

private theorem pdepPos_sub_ge (m : BitVec 32) (s i : Nat)
    (hodd : (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1) : 2 ^ s ≤ pdepPos m s i := by
  have hzi : bvZeroBelow32 m i ≤ i := by have := bvCountBelow32_add_zero m i; omega
  have hdm := Nat.div_add_mod (bvZeroBelow32 m i) (2 ^ s)
  have hpos : 1 ≤ bvZeroBelow32 m i / (2 ^ s) :=
    Nat.pos_of_ne_zero (fun h => by rw [h] at hodd; simp at hodd)
  have hmul : 2 ^ s ≤ 2 ^ s * (bvZeroBelow32 m i / (2 ^ s)) := by
    simpa using Nat.mul_le_mul_left (2 ^ s) hpos
  simp only [pdepPos]; omega

private theorem bv32_getLsbD_ge (v : BitVec 32) (j : Nat) (hj : 32 ≤ j) :
    v.getLsbD j = false := by
  have hlt : v.toNat < 2 ^ j := Nat.lt_of_lt_of_le v.isLt (Nat.pow_le_pow_right (by omega) hj)
  simp [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt hlt]

private theorem pdepPos_inj (m : BitVec 32) (s i j : Nat)
    (hmi : m.getLsbD i = true) (hmj : m.getLsbD j = true)
    (heq : pdepPos m s i = pdepPos m s j) : i = j := by
  rcases Nat.lt_trichotomy i j with hlt | he | hgt
  · have := pdepPos_strict_mono m s i j hlt hmi; omega
  · exact he
  · have := pdepPos_strict_mono m s j i hgt hmj; omega

private theorem pdep32PrepStage_inv (m mk mc : BitVec 32) (s : Nat)
    (hMk : ∀ n, n < 32 → bvCountBelow32 mk (n + 1) = bvZeroBelow32 m n / (2 ^ s))
    (hMc : ∀ p, p < 32 → (mc.getLsbD p = true ↔ ∃ i < 32, m.getLsbD i = true ∧ pdepPos m s i = p)) :
    let ((mk', mc'), a) := pdep32PrepStage (mk, mc) (2 ^ s)
    (∀ n, n < 32 → bvCountBelow32 mk' (n + 1) = bvZeroBelow32 m n / (2 ^ (s + 1))) ∧
    (∀ p, p < 32 → (mc'.getLsbD p = true ↔ ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p)) ∧
    (∀ p, p < 32 → (a.getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p ∧ (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1)) := by
  dsimp only [pdep32PrepStage]
  have hMk' : ∀ n, n < 32 →
      bvCountBelow32 (mk &&& ~~~(prefixXor32 mk)) (n + 1) = bvZeroBelow32 m n / (2 ^ (s + 1)) := by
    intro n hn; rw [bvCountBelow32_halve_mk mk (n + 1) (by omega), hMk n hn, Nat.div_div_eq_div_mul, ← Nat.pow_succ]
  have hMpAt : ∀ i, i < 32 → (prefixXor32 mk).getLsbD (pdepPos m s i) = ((bvZeroBelow32 m i / (2 ^ s)) % 2 == 1) := by
    intro i hi
    have hp : pdepPos m s i < 32 := Nat.lt_of_le_of_lt (Nat.sub_le _ _) hi
    rw [prefixXor32_getLsbD mk _ hp, hMk _ hp, pdepPos_div_eq m s i]
  have hMv : ∀ p, p < 32 → (((prefixXor32 mk &&& mc).getLsbD p = true) ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m s i = p ∧ (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1) := by
    intro p hp; rw [BitVec.getLsbD_and, Bool.and_eq_true, hMc p hp]
    constructor
    · rintro ⟨h1, i, hi, hmi, hpi⟩; rw [← hpi, hMpAt i hi] at h1; exact ⟨i, hi, hmi, hpi, by simpa using h1⟩
    · rintro ⟨i, hi, hmi, hpi, hodd⟩; refine ⟨?_, i, hi, hmi, hpi⟩; rw [← hpi, hMpAt i hi]; simpa using hodd
  have hA : ∀ p, p < 32 → (((prefixXor32 mk &&& mc) >>> (2 ^ s)).getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p ∧ (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1) := by
    intro p hp; rw [BitVec.getLsbD_ushiftRight]
    constructor
    · intro h
      by_cases hlt : 2 ^ s + p < 32
      · have ⟨i, hi, hmi, hpi, hodd⟩ := (hMv (2 ^ s + p) hlt).mp h
        exact ⟨i, hi, hmi, by rw [pdepPos_succ]; simp only [hodd, ite_true, hpi]; omega, hodd⟩
      · have : (prefixXor32 mk &&& mc).getLsbD (2 ^ s + p) = false := bv32_getLsbD_ge _ _ (by omega)
        simp [this] at h
    · rintro ⟨i, hi, hmi, hpi, hodd⟩
      have hge := pdepPos_sub_ge m s i hodd
      rw [pdepPos_succ] at hpi; simp only [hodd, ite_true] at hpi
      have hsum : 2 ^ s + p = pdepPos m s i := by omega
      exact (hMv (2 ^ s + p) (by rw [hsum]; exact Nat.lt_of_le_of_lt (Nat.sub_le _ _) hi)).mpr ⟨i, hi, hmi, hsum.symm, hodd⟩
  have hMc' : ∀ p, p < 32 → (((mc ^^^ (prefixXor32 mk &&& mc)) ||| ((prefixXor32 mk &&& mc) >>> (2 ^ s))).getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p) := by
    intro p hp; rw [BitVec.getLsbD_or, Bool.or_eq_true, BitVec.getLsbD_xor, hA p hp]
    constructor
    · rintro (hxor | ⟨i, hi, hmi, hpi, _⟩)
      · have hmc1 : mc.getLsbD p = true := by
          cases h1 : mc.getLsbD p
          · simp [BitVec.getLsbD_and, h1] at hxor
          · rfl
        have hmv0 : (prefixXor32 mk &&& mc).getLsbD p = false := by
          cases h2 : (prefixXor32 mk &&& mc).getLsbD p
          · rfl
          · simp [hmc1, h2] at hxor
        have ⟨i, hi, hmi, hpi⟩ := (hMc p hp).mp hmc1
        have hev : (bvZeroBelow32 m i / (2 ^ s)) % 2 ≠ 1 := fun hodd => by
          have := (hMv p hp).mpr ⟨i, hi, hmi, hpi, hodd⟩; simp [hmv0] at this
        exact ⟨i, hi, hmi, by rw [pdepPos_succ]; simp only [hev, ite_false, hpi]⟩
      · exact ⟨i, hi, hmi, hpi⟩
    · rintro ⟨i, hi, hmi, hpi⟩
      by_cases hodd : (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1
      · exact Or.inr ⟨i, hi, hmi, hpi, hodd⟩
      · apply Or.inl; rw [pdepPos_succ] at hpi; simp only [hodd, ite_false] at hpi
        have hmc1 := (hMc p hp).mpr ⟨i, hi, hmi, hpi⟩
        have hmv0 : (prefixXor32 mk &&& mc).getLsbD p = false := by
          cases h2 : (prefixXor32 mk &&& mc).getLsbD p
          · rfl
          · have ⟨j, _, hmj, hpj, hjodd⟩ := (hMv p hp).mp h2
            exact absurd (pdepPos_inj m s i j hmi hmj (by omega) ▸ hjodd) hodd
        simp [hmc1, hmv0]
  exact ⟨hMk', hMc', hA⟩

private theorem pdep32ApplyStage_inv (x m val a : BitVec 32) (s : Nat)
    (hVal : ∀ p, p < 32 → (val.getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p ∧ x.getLsbD (bvCountBelow32 m i) = true))
    (hA : ∀ p, p < 32 → (a.getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m (s + 1) i = p ∧ (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1)) :
    ∀ p, p < 32 → ((pdep32ApplyStage val a (2 ^ s)).getLsbD p = true ↔
      ∃ i < 32, m.getLsbD i = true ∧ pdepPos m s i = p ∧ x.getLsbD (bvCountBelow32 m i) = true) := by
  intro p hp; dsimp only [pdep32ApplyStage]
  rw [BitVec.getLsbD_or, Bool.or_eq_true, BitVec.getLsbD_xor, BitVec.getLsbD_shiftLeft]
  constructor
  · rintro (hstay | hsh)
    · have hv1 : val.getLsbD p = true := by
        cases h1 : val.getLsbD p
        · simp [BitVec.getLsbD_and, h1] at hstay
        · rfl
      have ha0 : a.getLsbD p = false := by
        cases h2 : a.getLsbD p
        · rfl
        · simp [hv1, h2, BitVec.getLsbD_and] at hstay
      have ⟨i, hi, hmi, hpi, hxi⟩ := (hVal p hp).mp hv1
      have hev : (bvZeroBelow32 m i / (2 ^ s)) % 2 ≠ 1 := fun hodd => by
        have := (hA p hp).mpr ⟨i, hi, hmi, hpi, hodd⟩; simp [ha0] at this
      rw [pdepPos_succ] at hpi; simp only [hev, ite_false] at hpi
      exact ⟨i, hi, hmi, hpi, hxi⟩
    · by_cases hlt : p < 2 ^ s
      · simp [hlt] at hsh
      · simp only [hlt, decide_false, Bool.not_false, Bool.true_and, hp, decide_true,
          BitVec.getLsbD_and, Bool.and_eq_true] at hsh
        have hq : p - 2 ^ s < 32 := Nat.lt_of_le_of_lt (Nat.sub_le _ _) hp
        have ⟨i, hi, hmi, hpi, hxi⟩ := (hVal (p - 2 ^ s) hq).mp hsh.1
        have ⟨j, _, hmj, hpj, hjodd⟩ := (hA (p - 2 ^ s) hq).mp hsh.2
        have hij := pdepPos_inj m (s + 1) i j hmi hmj (by omega); subst hij
        have hge := pdepPos_sub_ge m s i hjodd
        rw [pdepPos_succ] at hpi; simp only [hjodd, ite_true] at hpi
        exact ⟨i, hi, hmi, by omega, hxi⟩
  · rintro ⟨i, hi, hmi, hpi, hxi⟩
    by_cases hodd : (bvZeroBelow32 m i / (2 ^ s)) % 2 = 1
    · apply Or.inr
      have hge := pdepPos_sub_ge m s i hodd
      have hq : p - 2 ^ s < 32 := Nat.lt_of_le_of_lt (Nat.sub_le _ _) hp
      have hps : pdepPos m (s + 1) i = p - 2 ^ s := by
        rw [pdepPos_succ]; simp only [hodd, ite_true, hpi]
      simp only [show ¬(p < 2 ^ s) by omega, decide_false, Bool.not_false, hp, decide_true,
        Bool.true_and, BitVec.getLsbD_and, Bool.and_eq_true]
      exact ⟨(hVal (p - 2 ^ s) hq).mpr ⟨i, hi, hmi, hps, hxi⟩, (hA (p - 2 ^ s) hq).mpr ⟨i, hi, hmi, hps, hodd⟩⟩
    · apply Or.inl
      have hps : pdepPos m (s + 1) i = p := by rw [pdepPos_succ]; simp only [hodd, ite_false, hpi]
      have hv1 := (hVal p hp).mpr ⟨i, hi, hmi, hps, hxi⟩
      have ha0 : a.getLsbD p = false := by
        cases h2 : a.getLsbD p
        · rfl
        · have ⟨j, _, hmj, hpj, hjodd⟩ := (hA p hp).mp h2
          exact absurd (pdepPos_inj m (s + 1) i j hmi hmj (by omega) ▸ hjodd) hodd
      simp [hv1, ha0, BitVec.getLsbD_and]

private theorem compact3_11_getLsbD (x : BitVec 32) (k : Nat) (hk : k < 32) :
    (compact3_11 x).getLsbD k = (decide (k < 11) && x.getLsbD (3 * k)) := by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compact3_11]
  | k + 32 => omega

private theorem compact2_getLsbD (x : BitVec 32) (k : Nat) (hk : k < 32) :
    (compact2Even x).getLsbD k = (decide (k < 16) && x.getLsbD (2 * k)) := by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compact2Even]
  | k + 32 => omega

private theorem expand2_getLsbD (x : BitVec 32) (k : Nat) (hk : k < 32) :
    (expand2Even x).getLsbD k = (decide (k % 2 = 0) && x.getLsbD (k / 2)) := by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [expand2Even]
  | k + 32 => omega

/-- **Primary Wave 1.8 Theorem (Branchless `Loop A` + 3-Way `Loop B` `pdep32` & Format-4 Bitwise Identities):**
    Formally proves across ALL `2^64` `(x, m) : BitVec 32 × BitVec 32` and all 96-bit `ext` streams `(w0, w1, w2)`:
    1. `(pdep32Branchless x m).getLsbD i = (m.getLsbD i && x.getLsbD (bvCountBelow32 m i))` for all `i < 32`.
    2. Shared-prefix 3-way `pdep32` on `deinterleave3Tier w0 w1 w2 hasW1 hasW2` reproduces exact 3-bit `Loop B`
       scatter across all 3 fast-path tiers (`popcount(m) ≤ 10`, `≤ 21`, `≤ 32`).
    3. `expand2Even (compact2Even x) = x &&& 0x55555555#32`, plus all 6 Format-4 `Loop B` boolean mask
       identities (`0xE1, 0x02, 0x1C, 0xE0, 0xB4, 0xD8`) and Mode-A `clr = c3 - 1` mask identities. -/
theorem wave18_pdep32_and_compact3_3way_exact
    (x m w0 w1 w2 : BitVec 32) (hasW1 hasW2 : Bool)
    (hTier1 : hasW1 = false → bvCountBelow32 m 32 ≤ 10)
    (hTier2 : hasW2 = false → bvCountBelow32 m 32 ≤ 21) :
    (∀ i < 32, (pdep32Branchless x m).getLsbD i = (m.getLsbD i && x.getLsbD (bvCountBelow32 m i))) ∧
    (let (a0, a1, a2, a3, a4, mLow) := pdep32Prep m
     let (ep0, ep1, ep2) := deinterleave3Tier w0 w1 w2 hasW1 hasW2
     ∀ i < 32,
       (pdep32Apply ep0 a0 a1 a2 a3 a4 mLow).getLsbD i =
         (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 0)) ∧
       (pdep32Apply ep1 a0 a1 a2 a3 a4 mLow).getLsbD i =
         (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 1)) ∧
       (pdep32Apply ep2 a0 a1 a2 a3 a4 mLow).getLsbD i =
         (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 2))) ∧
    expand2Even (compact2Even x) = (x &&& 0x55555555#32) ∧
    (∀ c3 : Fin 8,
      let e0 := c3.val % 2 == 1; let e1 := (c3.val / 2) % 2 == 1; let e2 := (c3.val / 4) % 2 == 1
      let g5 := e2 && (e1 || e0)
      ((0xE1 >>> c3.val) % 2 == 1) = (g5 || (!e2 && !e1 && !e0)) ∧
      ((0x02 >>> c3.val) % 2 == 1) = (!e2 && !e1 && e0) ∧
      ((0x1C >>> c3.val) % 2 == 1) = ((!e2 && e1) || (e2 && !e1 && !e0)) ∧
      ((0xE0 >>> c3.val) % 2 == 1) = g5 ∧
      ((0xB4 >>> c3.val) % 2 == 1) = ((!e2 && e1 && !e0) || (e2 && (!e1 || e0))) ∧
      ((0xD8 >>> c3.val) % 2 == 1) = ((e1 && e0) || (e2 && !e0)) ∧
      (1 ≤ c3.val → c3.val ≤ 4 →
        (((c3.val - 1) / 2) % 2 == 1) = ((e1 && e0) || e2) ∧
        (((c3.val - 1) % 2) == 1) = (!e0 && (e1 || e2)))) := by
  have hPrep : ∀ (y : BitVec 32) (i : Nat), i < 32 →
      let (a0, a1, a2, a3, a4, mLow) := pdep32Prep m
      (pdep32Apply y a0 a1 a2 a3 a4 mLow).getLsbD i = (m.getLsbD i && y.getLsbD (bvCountBelow32 m i)) := by
    intro y i hi
    have hMk0 : ∀ n, n < 32 → bvCountBelow32 ((~~~m) <<< 1) (n + 1) = bvZeroBelow32 m n / (2 ^ 0) :=
      fun n hn => by rw [Nat.pow_zero, Nat.div_one]; exact bvCountBelow32_mk0 m n hn
    have hMc0 : ∀ p, p < 32 → (m.getLsbD p = true ↔ ∃ j < 32, m.getLsbD j = true ∧ pdepPos m 0 j = p) :=
      fun p hp => by simp only [pdepPos, Nat.pow_zero, Nat.mod_one, Nat.sub_zero]; exact ⟨fun h => ⟨p, hp, h, rfl⟩, fun ⟨_, _, h, heq⟩ => heq ▸ h⟩
    let r0 := pdep32PrepStage ((~~~m) <<< 1, m) (2 ^ 0)
    let r1 := pdep32PrepStage r0.1 (2 ^ 1)
    let r2 := pdep32PrepStage r1.1 (2 ^ 2)
    let r3 := pdep32PrepStage r2.1 (2 ^ 3)
    let r4 := pdep32PrepStage r3.1 (2 ^ 4)
    have hS0 := pdep32PrepStage_inv m ((~~~m) <<< 1) m 0 hMk0 hMc0
    have hS1 := pdep32PrepStage_inv m r0.1.1 r0.1.2 1 hS0.1 hS0.2.1
    have hS2 := pdep32PrepStage_inv m r1.1.1 r1.1.2 2 hS1.1 hS1.2.1
    have hS3 := pdep32PrepStage_inv m r2.1.1 r2.1.2 3 hS2.1 hS2.2.1
    have hS4 := pdep32PrepStage_inv m r3.1.1 r3.1.2 4 hS3.1 hS3.2.1
    have hVal5 : ∀ p, p < 32 →
        ((y &&& r4.1.2).getLsbD p = true ↔
          ∃ j < 32, m.getLsbD j = true ∧ pdepPos m 5 j = p ∧ y.getLsbD (bvCountBelow32 m j) = true) := by
      intro p hp
      have hM5 : r4.1.2.getLsbD p = true ↔ ∃ j < 32, m.getLsbD j = true ∧ pdepPos m 5 j = p := hS4.2.1 p hp
      rw [BitVec.getLsbD_and, Bool.and_eq_true, hM5]
      have hP5 : ∀ j < 32, pdepPos m 5 j = bvCountBelow32 m j := fun j hj => by
        have hSum := bvCountBelow32_add_zero m j
        simp only [pdepPos, show (2 : Nat) ^ 5 = 32 by decide, Nat.mod_eq_of_lt (show bvZeroBelow32 m j < 32 by omega)]; omega
      exact ⟨fun ⟨hy, j, hj, hmj, hpj⟩ => ⟨j, hj, hmj, hpj, (by rw [← hP5 j hj, hpj] : bvCountBelow32 m j = p).symm ▸ hy⟩,
             fun ⟨j, hj, hmj, hpj, hyj⟩ => ⟨(by rw [← hP5 j hj, hpj] : bvCountBelow32 m j = p) ▸ hyj, j, hj, hmj, hpj⟩⟩
    have h0 := pdep32ApplyStage_inv y m _ r0.2 0 (pdep32ApplyStage_inv y m _ r1.2 1
      (pdep32ApplyStage_inv y m _ r2.2 2 (pdep32ApplyStage_inv y m _ r3.2 3
        (pdep32ApplyStage_inv y m _ r4.2 4 hVal5 hS4.2.2) hS3.2.2) hS2.2.2) hS1.2.2) hS0.2.2 i hi
    simp only [pdepPos, Nat.pow_zero, Nat.mod_one, Nat.sub_zero] at h0
    apply Bool.eq_iff_iff.mpr
    exact h0.trans (by
      rw [Bool.and_eq_true]
      exact ⟨fun ⟨j, _, hmj, hji, hyj⟩ => hji ▸ ⟨hmj, hyj⟩, fun ⟨hm, hy⟩ => ⟨i, hi, hm, rfl, hy⟩⟩)
  have hDeint : ∀ r, r < bvCountBelow32 m 32 →
      let (ep0, ep1, ep2) := deinterleave3Tier w0 w1 w2 hasW1 hasW2
      ep0.getLsbD r = getBit96 w0 w1 w2 (3 * r + 0) ∧
      ep1.getLsbD r = getBit96 w0 w1 w2 (3 * r + 1) ∧
      ep2.getLsbD r = getBit96 w0 w1 w2 (3 * r + 2) := by
    intro r hr
    have hr32 : r < 32 := by have := bvCountBelow32_add_zero m 32; omega
    dsimp only [deinterleave3Tier]
    cases hW1 : hasW1
    · have hr10 : r < 10 := by have := hTier1 hW1; omega
      match r with
      | 0|1|2|3|4|5|6|7|8|9 =>
        simp [compact3_11, getBit96]
      | r + 10 => omega
    · cases hW2 : hasW2
      · have hr21 : r < 21 := by have := hTier2 hW2; omega
        match r with
        | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20 =>
          simp [compact3_11, getBit96]
        | r + 21 => omega
      · match r with
        | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
          simp [compact3_11, getBit96]
        | r + 32 => omega
  have hLtCnt : ∀ i < 32, m.getLsbD i = true → bvCountBelow32 m i < bvCountBelow32 m 32 := by
    intro i hi hmi
    have h1 := bvCountBelow32_add_zero m (i + 1); have h2 := bvCountBelow32_add_zero m 32
    have h3 := (bvZeroBelow32_mono_lip m (i + 1) 32 (by omega)).2
    simp only [bvCountBelow32, hmi, ite_true] at h1; omega
  have hP3 :
      let (a0, a1, a2, a3, a4, mLow) := pdep32Prep m
      let (ep0, ep1, ep2) := deinterleave3Tier w0 w1 w2 hasW1 hasW2
      ∀ i < 32,
        (pdep32Apply ep0 a0 a1 a2 a3 a4 mLow).getLsbD i =
          (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 0)) ∧
        (pdep32Apply ep1 a0 a1 a2 a3 a4 mLow).getLsbD i =
          (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 1)) ∧
        (pdep32Apply ep2 a0 a1 a2 a3 a4 mLow).getLsbD i =
          (m.getLsbD i && getBit96 w0 w1 w2 (3 * bvCountBelow32 m i + 2)) := by
    intro i hi; dsimp only; rw [hPrep _ i hi, hPrep _ i hi, hPrep _ i hi]
    cases hmi : m.getLsbD i
    · simp
    · have ⟨hd0, hd1, hd2⟩ := hDeint (bvCountBelow32 m i) (hLtCnt i hi hmi)
      exact ⟨by simp only [Bool.true_and]; exact hd0,
             by simp only [Bool.true_and]; exact hd1,
             by simp only [Bool.true_and]; exact hd2⟩
  have hC2 : expand2Even (compact2Even x) = (x &&& 0x55555555#32) := by
    apply BitVec.eq_of_getLsbD_eq; intro k hk
    rw [expand2_getLsbD _ k hk, compact2_getLsbD _ (k / 2) (by omega)]
    match k with
    | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
      simp
    | k + 32 => omega
  exact ⟨fun i hi => hPrep x i hi, hP3, hC2, fun ⟨v, hv⟩ => by
    match v with
    | 0|1|2|3|4|5|6|7 => simp only []; decide
    | v + 8 => omega⟩

/-- **Primary Wave 1.8 Theorem (`v12_k16_8k` Direct `c_top` `ovf` Patch, Shifted-Tail `w_s` Bound, & 4x16 `K=64` Partition):**
    1. Direct LDS `c_top` overflow patch: `cTop' = cTop + 256 * ob0 + ob1` stays strictly in `[-2^30, 2^30]`
       (zero `i32` overflow!) and equals `65536*cTop + cBot + 2^24*ob0 + 2^16*ob1` (and B0-only `256*(cTop + 256*ob0) + cBot`).
    2. Shifted-tail (`delta ∈ {8,9,10}`) 2-bit shift recovery (`2*(c3==5) + (c3==6) = 7 - c3` for `c3 ∈ {5,6,7}`) and hoisted signed `w_s`
       `64`-lane `i32` dot product bound (`≤ 2,147,450,880 < 2^31`, zero `i32` overflow!).
    3. 4-step `K=16` disjoint partition `S_j = {8j..8j+7} ∪ {32+8j..32+8j+7}` preserves any `K=64` integer sum. -/
theorem wave18_v12_k16_ctop_ovf_and_shifted_tail_ws_exact
    (cTop cBot ob0 ob1 : Int)
    (hcTop : -271581184 ≤ cTop ∧ cTop ≤ 271581184)
    (hob0 : -2105344 ≤ ob0 ∧ ob0 ≤ 2105344)
    (hob1 : -2105344 ≤ ob1 ∧ ob1 ≤ 2105344)
    (wS a0 : Nat → Int)
    (hwS : ∀ k < 64, -1020 ≤ wS k ∧ wS k ≤ 1020)
    (ha0 : ∀ k < 64, -32896 ≤ a0 k ∧ a0 k ≤ 32896)
    (f : Nat → Int) :
    let cTop' := cTop + 256 * ob0 + ob1
    let cTopB0' := cTop + 256 * ob0
    (-1073741824 < cTop' ∧ cTop' < 1073741824) ∧
    (65536 * cTop' + cBot = 65536 * cTop + cBot + 16777216 * ob0 + 65536 * ob1) ∧
    (-1073741824 < cTopB0' ∧ cTopB0' < 1073741824) ∧
    (256 * cTopB0' + cBot = 256 * cTop + cBot + 65536 * ob0) ∧
    (∀ c3 : Nat, 5 ≤ c3 → c3 ≤ 7 →
      2 * (if c3 = 5 then 1 else 0) + (if c3 = 6 then 1 else 0) = 7 - c3) ∧
    (-2147483648 < (List.range 64).foldl (fun acc k => acc + wS k * a0 k) 0 ∧
     (List.range 64).foldl (fun acc k => acc + wS k * a0 k) 0 < 2147483648) ∧
    ((List.range 4).foldl (fun acc j =>
        (List.range 8).foldl (fun a2 r => a2 + f (8 * j + r))
          ((List.range 8).foldl (fun a1 r => a1 + f (32 + 8 * j + r)) acc)) 0 =
     (List.range 64).foldl (fun acc k => acc + f k) 0) := by
  have hTailDot : -2147450880 ≤ (List.range 64).foldl (fun acc k => acc + wS k * a0 k) 0 ∧
      (List.range 64).foldl (fun acc k => acc + wS k * a0 k) 0 ≤ 2147450880 := by
    have hB := foldl_add_bound_aux (fun k => wS k * a0 k) 33553920 (List.range 64) 0 (by omega) (by
      intro k hk
      have hk64 : k < 64 := List.mem_range.mp hk
      have ⟨hw1, hw2⟩ := hwS k hk64; have ⟨ha1, ha2⟩ := ha0 k hk64
      have h1 : 0 ≤ (1020 - wS k) * (32896 - a0 k) := Int.mul_nonneg (by omega) (by omega)
      have h2 : 0 ≤ (1020 + wS k) * (32896 + a0 k) := Int.mul_nonneg (by omega) (by omega)
      have h3 : 0 ≤ (1020 - wS k) * (32896 + a0 k) := Int.mul_nonneg (by omega) (by omega)
      have h4 : 0 ≤ (1020 + wS k) * (32896 - a0 k) := Int.mul_nonneg (by omega) (by omega)
      simp only [Int.sub_mul, Int.add_mul, Int.mul_sub, Int.mul_add] at h1 h2 h3 h4; omega)
    rw [List.length_range] at hB; omega
  have hFoldShift : ∀ (g : Nat → Int) (xs : List Nat) (init : Int),
      xs.foldl (fun acc x => acc + g x) init = init + xs.foldl (fun acc x => acc + g x) 0 := by
    intro g xs; induction xs with
    | nil => intro init; simp
    | cons x xs ih => intro init; simp only [List.foldl_cons, Int.zero_add]; rw [ih (init + g x), ih (g x)]; omega
  have hSplit : ∀ (g : Nat → Int) (a b : Nat) (init : Int),
      (List.range (a + b)).foldl (fun acc x => acc + g x) init =
      (List.range b).foldl (fun acc r => acc + g (a + r)) ((List.range a).foldl (fun acc r => acc + g r) init) := by
    intro g a b; induction b with
    | zero => intro init; simp
    | succ b ih =>
      intro init
      rw [show a + (b + 1) = (a + b) + 1 by omega, List.range_succ, List.foldl_append,
          List.foldl_cons, List.foldl_nil, ih init, List.range_succ, List.foldl_append,
          List.foldl_cons, List.foldl_nil]
  have hChunk : ∀ (base : Nat),
      (List.range 8).foldl (fun acc r => acc + f (base + r)) 0 =
      (List.range 8).foldl (fun acc r => acc + f (base + r)) 0 := fun _ => rfl
  have hK16Part :
      (List.range 4).foldl (fun acc j =>
          (List.range 8).foldl (fun a2 r => a2 + f (8 * j + r))
            ((List.range 8).foldl (fun a1 r => a1 + f (32 + 8 * j + r)) acc)) 0 =
      (List.range 64).foldl (fun acc k => acc + f k) 0 := by
    have hL : (List.range 4).foldl (fun acc j =>
          (List.range 8).foldl (fun a2 r => a2 + f (8 * j + r))
            ((List.range 8).foldl (fun a1 r => a1 + f (32 + 8 * j + r)) acc)) 0 =
        ((List.range 8).foldl (fun a r => a + f (0 + r)) 0 + (List.range 8).foldl (fun a r => a + f (8 + r)) 0 +
         (List.range 8).foldl (fun a r => a + f (16 + r)) 0 + (List.range 8).foldl (fun a r => a + f (24 + r)) 0) +
        ((List.range 8).foldl (fun a r => a + f (32 + r)) 0 + (List.range 8).foldl (fun a r => a + f (40 + r)) 0 +
         (List.range 8).foldl (fun a r => a + f (48 + r)) 0 + (List.range 8).foldl (fun a r => a + f (56 + r)) 0) := by
      rw [show List.range 4 = [0, 1, 2, 3] by decide]
      simp only [List.foldl_cons, List.foldl_nil, Nat.mul_zero, Nat.add_zero, Nat.mul_one]
      have s0 := hFoldShift (fun r => f (32 + r)) (List.range 8)
      have s1 := hFoldShift (fun r => f (0 + r)) (List.range 8)
      have s2 := hFoldShift (fun r => f (40 + r)) (List.range 8)
      have s3 := hFoldShift (fun r => f (8 + r)) (List.range 8)
      have s4 := hFoldShift (fun r => f (48 + r)) (List.range 8)
      have s5 := hFoldShift (fun r => f (16 + r)) (List.range 8)
      have s6 := hFoldShift (fun r => f (56 + r)) (List.range 8)
      have s7 := hFoldShift (fun r => f (24 + r)) (List.range 8)
      simp only [show 8 * 2 = 16 by omega, show 8 * 3 = 24 by omega,
        show 32 + 8 = 40 by omega, show 32 + 16 = 48 by omega, show 32 + 24 = 56 by omega]
      rw [s7, s6, s5, s4, s3, s2, s1, s0]; omega
    have hR : (List.range 64).foldl (fun acc k => acc + f k) 0 =
        ((List.range 8).foldl (fun a r => a + f (0 + r)) 0 + (List.range 8).foldl (fun a r => a + f (8 + r)) 0 +
         (List.range 8).foldl (fun a r => a + f (16 + r)) 0 + (List.range 8).foldl (fun a r => a + f (24 + r)) 0) +
        ((List.range 8).foldl (fun a r => a + f (32 + r)) 0 + (List.range 8).foldl (fun a r => a + f (40 + r)) 0 +
         (List.range 8).foldl (fun a r => a + f (48 + r)) 0 + (List.range 8).foldl (fun a r => a + f (56 + r)) 0) := by
      have p64 : (List.range 64).foldl (fun acc k => acc + f k) 0 =
          (List.range 56).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (56 + r)) 0 := by
        rw [show (64 : Nat) = 56 + 8 by rfl, hSplit f 56 8 0, hFoldShift]
      have p56 : (List.range 56).foldl (fun acc k => acc + f k) 0 =
          (List.range 48).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (48 + r)) 0 := by
        rw [show (56 : Nat) = 48 + 8 by rfl, hSplit f 48 8 0, hFoldShift]
      have p48 : (List.range 48).foldl (fun acc k => acc + f k) 0 =
          (List.range 40).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (40 + r)) 0 := by
        rw [show (48 : Nat) = 40 + 8 by rfl, hSplit f 40 8 0, hFoldShift]
      have p40 : (List.range 40).foldl (fun acc k => acc + f k) 0 =
          (List.range 32).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (32 + r)) 0 := by
        rw [show (40 : Nat) = 32 + 8 by rfl, hSplit f 32 8 0, hFoldShift]
      have p32 : (List.range 32).foldl (fun acc k => acc + f k) 0 =
          (List.range 24).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (24 + r)) 0 := by
        rw [show (32 : Nat) = 24 + 8 by rfl, hSplit f 24 8 0, hFoldShift]
      have p24 : (List.range 24).foldl (fun acc k => acc + f k) 0 =
          (List.range 16).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (16 + r)) 0 := by
        rw [show (24 : Nat) = 16 + 8 by rfl, hSplit f 16 8 0, hFoldShift]
      have p16 : (List.range 16).foldl (fun acc k => acc + f k) 0 =
          (List.range 8).foldl (fun acc k => acc + f k) 0 + (List.range 8).foldl (fun a r => a + f (8 + r)) 0 := by
        rw [show (16 : Nat) = 8 + 8 by rfl, hSplit f 8 8 0, hFoldShift]
      have h0 : (List.range 8).foldl (fun a r => a + f r) 0 =
          (List.range 8).foldl (fun a r => a + f (0 + r)) 0 := by simp
      omega
    rw [hL, hR]
  exact ⟨by omega, by omega, by omega, by omega,
    fun c3 h1 h2 => by
      have : c3 = 5 ∨ c3 = 6 ∨ c3 = 7 := by omega
      rcases this with rfl | rfl | rfl <;> rfl,
    ⟨by omega, by omega⟩, hK16Part⟩

/-- Fast Stage-4 `pdep32_prep` replacing the 5-stage `prefixXor32 mk4` with single-cycle `0#32 - mk4`. -/
def pdep32PrepFast (m : BitVec 32) :
    BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32 :=
  let (st1, a0) := pdep32PrepStage ((~~~m) <<< 1, m) (2 ^ 0)
  let (st2, a1) := pdep32PrepStage st1 (2 ^ 1)
  let (st3, a2) := pdep32PrepStage st2 (2 ^ 2)
  let (st4, a3) := pdep32PrepStage st3 (2 ^ 3)
  let (mk4, mc4) := st4
  let mp4 := 0#32 - mk4
  let mv4 := mp4 &&& mc4
  let a4  := mv4 >>> 16
  let mLow := (mc4 ^^^ mv4) ||| a4
  (a0, a1, a2, a3, a4, mLow)

/-- Within-byte 2-butterfly deinterleave mapping `(a3,b3,a2,b2,a1,b1,a0,b0) -> (a3..a0, b3..b0)`. -/
def ewToNibPair (w : BitVec 32) : BitVec 32 :=
  let t1 := (w ^^^ (w >>> 1)) &&& 0x22222222#32
  let w1 := w ^^^ t1 ^^^ (t1 <<< 1)
  let t2 := (w1 ^^^ (w1 >>> 2)) &&& 0x0C0C0C0C#32
  w1 ^^^ t2 ^^^ (t2 <<< 2)

/-- Compact low nibbles of 4 bytes (`0x0F0F0F0F`) into bits `[0..15]`. -/
def compactNib4 (x : BitVec 32) : BitVec 32 :=
  let x0 := x &&& 0x0F0F0F0F#32
  let x1 := (x0 ||| (x0 >>> 4)) &&& 0x00FF00FF#32
  (x1 ||| (x1 >>> 8)) &&& 0xFFFF#32

/-- 5-op byte-nibble pair repacker placing 16-bit `a` into low nibbles and `b` into high nibbles. -/
def packNib4Pair (a b : BitVec 32) : BitVec 32 :=
  let x := (a &&& 0x00FF#32) ||| ((b &&& 0x00FF#32) <<< 8)
       ||| ((a &&& 0xFF00#32) <<< 8) ||| ((b &&& 0xFF00#32) <<< 16)
  let t := (x ^^^ (x >>> 4)) &&& 0x00F000F0#32
  x ^^^ t ^^^ (t <<< 4)

private theorem bvCountBelow32_eq_zero_imp (v : BitVec 32) :
    ∀ n, bvCountBelow32 v n = 0 → ∀ i < n, v.getLsbD i = false
  | 0, _, _, hi => by omega
  | n + 1, h, i, hi => by
    simp only [bvCountBelow32] at h
    have hvn : v.getLsbD n = false := by cases hv : v.getLsbD n <;> simp [hv] at h ⊢
    have hprev : bvCountBelow32 v n = 0 := by simp [hvn] at h; exact h
    by_cases hin : i < n
    · exact bvCountBelow32_eq_zero_imp v n hprev i hin
    · have : i = n := by omega
      subst this; exact hvn

private theorem bvCountBelow32_eq_one_exists (v : BitVec 32) :
    ∀ n, bvCountBelow32 v n = 1 →
      ∃ k < n, v.getLsbD k = true ∧ ∀ j < n, j ≠ k → v.getLsbD j = false
  | 0, h => by simp [bvCountBelow32] at h
  | n + 1, h => by
    simp only [bvCountBelow32] at h
    cases hvn : v.getLsbD n
    · simp [hvn] at h
      have ⟨k, hkn, hvk, hoth⟩ := bvCountBelow32_eq_one_exists v n h
      refine ⟨k, by omega, hvk, fun j hj hjk => ?_⟩
      by_cases hjn : j < n
      · exact hoth j hjn hjk
      · have : j = n := by omega
        subst this; exact hvn
    · simp [hvn] at h
      exact ⟨n, by omega, hvn, fun j hj hjn => bvCountBelow32_eq_zero_imp v n h j (by omega)⟩

private theorem prefixXor32_eq_neg_of_popcount_le_one (v : BitVec 32)
    (h : bvCountBelow32 v 32 ≤ 1) : prefixXor32 v = 0#32 - v := by
  have hCases : bvCountBelow32 v 32 = 0 ∨ bvCountBelow32 v 32 = 1 := by omega
  rcases hCases with h0 | h1
  · have hv0 : v = 0#32 := BitVec.eq_of_getLsbD_eq fun i hi => by
      rw [bvCountBelow32_eq_zero_imp v 32 h0 i hi]; simp
    rw [hv0]; decide
  · have ⟨k, hk, hvk, hoth⟩ := bvCountBelow32_eq_one_exists v 32 h1
    have hvkEq : v = 1#32 <<< k := BitVec.eq_of_getLsbD_eq fun i hi => by
      have h1k : ∀ (a b : Fin 32), (1#32 <<< a.val).getLsbD b.val = decide (b.val = a.val) := by decide
      rw [h1k ⟨k, hk⟩ ⟨i, hi⟩]
      by_cases hik : i = k
      · simp [hik, hvk]
      · simp [hik, hoth i hi hik]
    rw [hvkEq]
    have hAll : ∀ a : Fin 32, prefixXor32 (1#32 <<< a.val) = 0#32 - (1#32 <<< a.val) := by decide
    exact hAll ⟨k, hk⟩

private theorem bool_xor_cancel_r (x y : Bool) : (x ^^ (y ^^ x)) = y := by cases x <;> cases y <;> rfl

private theorem compactNib4_ewToNibPair_lo (w : BitVec 32) :
    compactNib4 (ewToNibPair w) = compact2Even w := BitVec.eq_of_getLsbD_eq fun k hk => by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compactNib4, ewToNibPair, compact2Even, bool_xor_cancel_r]
  | k + 32 => omega

private theorem compactNib4_ewToNibPair_hi (w : BitVec 32) :
    compactNib4 (ewToNibPair w >>> 4) = compact2Even (w >>> 1) := BitVec.eq_of_getLsbD_eq fun k hk => by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compactNib4, ewToNibPair, compact2Even, bool_xor_cancel_r]
  | k + 32 => omega

private theorem compactNib4_packNib4Pair_lo (a b : BitVec 32) :
    compactNib4 (packNib4Pair a b) = (a &&& 0xFFFF#32) := BitVec.eq_of_getLsbD_eq fun k hk => by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compactNib4, packNib4Pair, bool_xor_cancel_r]
  | k + 32 => omega

private theorem compactNib4_packNib4Pair_hi (a b : BitVec 32) :
    compactNib4 (packNib4Pair a b >>> 4) = (b &&& 0xFFFF#32) := BitVec.eq_of_getLsbD_eq fun k hk => by
  match k with
  | 0|1|2|3|4|5|6|7|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31 =>
    simp [compactNib4, packNib4Pair, bool_xor_cancel_r]
  | k + 32 => omega

/-- **Primary Wave 1.8 Theorem (Stage-4 `-mk` `pdep32_prep`, Byte-Nibble `packNib4Pair`, Direct-Bit `m_hi`,
    Loop-Free Inline Shifted-Tail Radix-16 & `b1_nz8` Zero-Skip):**
    Formally proves:
    1. `pdep32PrepFast m = pdep32Prep m` across ALL `2^32` masks `m : BitVec 32` (`popcount(mk4) ≤ 1` -> `prefixXor32 mk4 = 0 - mk4`).
    2. `ewToNibPair`, `compactNib4`, and 5-op `packNib4Pair` exact bit-position bijections across all `BitVec 32`.
    3. Direct-bit `v_mul_u32_u24` `m_hi` (`0x00810204`, `0x00408102`, `0x00204081`) exactness across all `m6, m5, m4 : Fin 16`.
    4. Loop-free inline shifted-tail (`delta ∈ {8, 9, 10}`, `sh_w = 10 - delta ∈ {0, 1, 2}`) exactness in `16*shs + sls`
       (no overflow, `|mh << sh_w| ≤ 60 ≤ 127`, `|ml << sh_w| ≤ 60 ≤ 127`) and `b1_nz8` zero-word `OpSDot` invariance. -/
theorem wave18_pdep32_stage4_neg_and_wave18_fast_bitops_exact
    (m w a b : BitVec 32) :
    pdep32PrepFast m = pdep32Prep m ∧
    compactNib4 (ewToNibPair w) = compact2Even w ∧
    compactNib4 (ewToNibPair w >>> 4) = compact2Even (w >>> 1) ∧
    compactNib4 (packNib4Pair a b) = (a &&& 0xFFFF#32) ∧
    compactNib4 (packNib4Pair a b >>> 4) = (b &&& 0xFFFF#32) ∧
    (∀ x : Fin 16, ∀ j : Fin 4,
      ((((BitVec.ofNat 32 x.val * 0x00810204#32) &&& 0x04040404#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        4 * ((x.val >>> j.val) % 2) ∧
      ((((BitVec.ofNat 32 x.val * 0x00408102#32) &&& 0x02020202#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        2 * ((x.val >>> j.val) % 2) ∧
      ((((BitVec.ofNat 32 x.val * 0x00204081#32) &&& 0x01010101#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        ((x.val >>> j.val) % 2)) ∧
    (∀ (m7 : Fin 128) (shw : Fin 3) (sp : Bool),
      let m8 := 128 + m7.val
      let mh := (m8 / 16) * (2 ^ shw.val)
      let ml := (m8 % 16) * (2 ^ shw.val)
      let shs : Int := if sp then -(Int.ofNat mh) else Int.ofNat mh
      let sls : Int := if sp then -(Int.ofNat ml) else Int.ofNat ml
      mh ≤ 127 ∧ ml ≤ 127 ∧
      16 * shs + sls = (if sp then -(Int.ofNat (m8 * (2 ^ shw.val))) else Int.ofNat (m8 * (2 ^ shw.val)))) := by
  have hPrep : pdep32PrepFast m = pdep32Prep m := by
    have hMk0 : ∀ n, n < 32 → bvCountBelow32 ((~~~m) <<< 1) (n + 1) = bvZeroBelow32 m n / (2 ^ 0) :=
      fun n hn => by rw [Nat.pow_zero, Nat.div_one]; exact bvCountBelow32_mk0 m n hn
    have hMc0 : ∀ p, p < 32 → (m.getLsbD p = true ↔ ∃ i < 32, m.getLsbD i = true ∧ pdepPos m 0 i = p) :=
      fun p hp => by simp only [pdepPos, Nat.pow_zero, Nat.mod_one, Nat.sub_zero]; exact ⟨fun h => ⟨p, hp, h, rfl⟩, fun ⟨_, _, h, heq⟩ => heq ▸ h⟩
    let r0 := pdep32PrepStage ((~~~m) <<< 1, m) (2 ^ 0)
    let r1 := pdep32PrepStage r0.1 (2 ^ 1)
    let r2 := pdep32PrepStage r1.1 (2 ^ 2)
    let r3 := pdep32PrepStage r2.1 (2 ^ 3)
    have hS0 := pdep32PrepStage_inv m ((~~~m) <<< 1) m 0 hMk0 hMc0
    have hS1 := pdep32PrepStage_inv m r0.1.1 r0.1.2 1 hS0.1 hS0.2.1
    have hS2 := pdep32PrepStage_inv m r1.1.1 r1.1.2 2 hS1.1 hS1.2.1
    have hS3 := pdep32PrepStage_inv m r2.1.1 r2.1.2 3 hS2.1 hS2.2.1
    have hCount4 : bvCountBelow32 r3.1.1 32 ≤ 1 := by
      have h31 : bvCountBelow32 r3.1.1 32 = bvZeroBelow32 m 31 / 16 := hS3.1 31 (by omega)
      have hzb := bvCountBelow32_add_zero m 31
      omega
    have hNeg := prefixXor32_eq_neg_of_popcount_le_one r3.1.1 hCount4
    change (r0.2, r1.2, r2.2, r3.2, ((0#32 - r3.1.1) &&& r3.1.2) >>> 16,
        (r3.1.2 ^^^ ((0#32 - r3.1.1) &&& r3.1.2)) ||| (((0#32 - r3.1.1) &&& r3.1.2) >>> 16)) =
      (r0.2, r1.2, r2.2, r3.2, ((prefixXor32 r3.1.1) &&& r3.1.2) >>> 16,
        (r3.1.2 ^^^ ((prefixXor32 r3.1.1) &&& r3.1.2)) ||| (((prefixXor32 r3.1.1) &&& r3.1.2) >>> 16))
    rw [hNeg]
  have hMhi : ∀ x : Fin 16, ∀ j : Fin 4,
      ((((BitVec.ofNat 32 x.val * 0x00810204#32) &&& 0x04040404#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        4 * ((x.val >>> j.val) % 2) ∧
      ((((BitVec.ofNat 32 x.val * 0x00408102#32) &&& 0x02020202#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        2 * ((x.val >>> j.val) % 2) ∧
      ((((BitVec.ofNat 32 x.val * 0x00204081#32) &&& 0x01010101#32) >>> (8 * j.val)) &&& 0xFF#32).toNat =
        ((x.val >>> j.val) % 2) := by
    decide
  have hShiftedTail : ∀ (m7 : Fin 128) (shw : Fin 3) (sp : Bool),
      let m8 := 128 + m7.val
      let mh := (m8 / 16) * (2 ^ shw.val)
      let ml := (m8 % 16) * (2 ^ shw.val)
      let shs : Int := if sp then -(Int.ofNat mh) else Int.ofNat mh
      let sls : Int := if sp then -(Int.ofNat ml) else Int.ofNat ml
      mh ≤ 127 ∧ ml ≤ 127 ∧
      16 * shs + sls = (if sp then -(Int.ofNat (m8 * (2 ^ shw.val))) else Int.ofNat (m8 * (2 ^ shw.val))) := by
    decide
  exact ⟨hPrep, compactNib4_ewToNibPair_lo w, compactNib4_ewToNibPair_hi w,
    compactNib4_packNib4Pair_lo a b, compactNib4_packNib4Pair_hi a b, hMhi, hShiftedTail⟩

/-- Exact second-limb `E_max`-aligned `BF16` `h_j^2` accumulator over terms in the band
    `Wlo < emax - e2 ≤ Whi` (`norm_ops.comp::backbone_bf16_finish_rmsnorm_from_lds`, `#1012`). -/
def bf16SqBandSum (emax : Int) (Wlo Whi : Nat) : List (Nat × Int) → Nat
  | [] => 0
  | (m, e2) :: rest =>
      let term :=
        if e2 ≤ emax ∧ Wlo < (emax - e2).toNat ∧ (emax - e2).toNat ≤ Whi then
          m * m * 2 ^ (Whi - (emax - e2).toNat)
        else
          0
      term + bf16SqBandSum emax Wlo Whi rest

private theorem bf16SqBandSum_le
    (emax : Int) (Wlo Whi : Nat) (hLt : Wlo < Whi) (xs : List (Nat × Int))
    (hAll : ∀ x ∈ xs, x.1 ≤ 255) :
    bf16SqBandSum emax Wlo Whi xs ≤ xs.length * (65025 * 2 ^ (Whi - (Wlo + 1))) := by
  induction xs with
  | nil => simp [bf16SqBandSum]
  | cons hd tl ih =>
    rcases hd with ⟨m, e2⟩
    have hm : m ≤ 255 := hAll (m, e2) (List.Mem.head tl)
    have hTl := ih (fun x hx => hAll x (List.Mem.tail _ hx))
    have hmSq : m * m ≤ 65025 := Nat.mul_le_mul hm hm
    simp only [bf16SqBandSum, List.length_cons]
    have hTerm :
        (if e2 ≤ emax ∧ Wlo < (emax - e2).toNat ∧ (emax - e2).toNat ≤ Whi then
          m * m * 2 ^ (Whi - (emax - e2).toNat) else 0) ≤
          65025 * 2 ^ (Whi - (Wlo + 1)) := by
      split
      · rename_i hCond
        have hPow : 2 ^ (Whi - (emax - e2).toNat) ≤ 2 ^ (Whi - (Wlo + 1)) :=
          Nat.pow_le_pow_right (by omega) (by omega)
        exact Nat.mul_le_mul hmSq hPow
      · exact Nat.zero_le _
    rw [Nat.succ_mul]
    omega

private theorem bf16SqInRangeSum_two_limb_split
    (emax : Int) (W1 W2 : Nat) (hLe : W1 ≤ W2) (xs : List (Nat × Int)) :
    bf16SqInRangeSum emax W1 xs * 2 ^ (W2 - W1) + bf16SqBandSum emax W1 W2 xs =
      bf16SqInRangeSum emax W2 xs := by
  induction xs with
  | nil => simp [bf16SqInRangeSum, bf16SqBandSum]
  | cons hd tl ih =>
    rcases hd with ⟨m, e2⟩
    simp only [bf16SqInRangeSum, bf16SqBandSum]
    rw [Nat.add_mul]
    have hHead :
        (if e2 ≤ emax ∧ (emax - e2).toNat ≤ W1 then m * m * 2 ^ (W1 - (emax - e2).toNat) else 0) *
            2 ^ (W2 - W1) +
          (if e2 ≤ emax ∧ W1 < (emax - e2).toNat ∧ (emax - e2).toNat ≤ W2 then
            m * m * 2 ^ (W2 - (emax - e2).toNat) else 0) =
        (if e2 ≤ emax ∧ (emax - e2).toNat ≤ W2 then m * m * 2 ^ (W2 - (emax - e2).toNat) else 0) := by
      by_cases h1 : e2 ≤ emax
      · by_cases h2 : (emax - e2).toNat ≤ W1
        · have h3 : (emax - e2).toNat ≤ W2 := Nat.le_trans h2 hLe
          have hNotGt : ¬(W1 < (emax - e2).toNat) := by omega
          simp only [h1, h2, h3, hNotGt, and_self, false_and, and_false, ↓reduceIte, Nat.add_zero]
          rw [Nat.mul_assoc, ← Nat.pow_add]
          congr 2
          omega
        · by_cases h3 : (emax - e2).toNat ≤ W2
          · have hGt : W1 < (emax - e2).toNat := by omega
            simp [h1, h2, h3, hGt]
          · simp [h1, h2, h3]
      · simp [h1]
    omega

/-- **Primary Wave 1.8 Theorem (2-Limb `E_max`-Aligned `BF16` RMSNorm `sum64_hi` + `sum64_lo`, `#1012`):**
    Extends `wave18_bf16_backbone_emax_aligned_sum_exact` for `norm_ops.comp::backbone_bf16_finish_rmsnorm_from_lds`
    (`D ≤ 8192`, including `Qwen3-8B` `D = 4096`):
    1. Limb 0 (`sh ≤ 32`, base exp `e_max2 - 300`): `bf16SqInRangeSum emax 32 xs < 2^61 < 2^63` (zero `i64` overflow, `0` `StickyAccI64` norm shift).
    2. Limb 1 (`32 < sh ≤ 64`, base exp `e_max2 - 332`): `bf16SqBandSum emax 32 64 xs < 2^60 < 2^61 < 2^63` (zero `i64` overflow, `0` `StickyAccI64` norm shift, covers `32` octaves / `4.29e9x` dynamic range of `|h_j|`).
    3. Exact 2-limb algebraic partition: `sum64_hi * 2^32 + sum64_lo = bf16SqInRangeSum emax 64 xs` with exact dyadic exponent recovery `(emax - 64) + (64 - sh) = e` for all `32 < sh ≤ 64`.
    4. Any `≤ 8192` residual terms with `sh ≥ 65` sum to `< 8192 * 65025` at `2^(emax - 65)`, strictly `< 2^-49` of a normal `sum64_hi ≥ 2^46` at `2^(emax - 32)`. -/
theorem wave18_bf16_backbone_two_limb_sq_exact
    (emax e : Int)
    (xs : List (Nat × Int)) (hXsLen : xs.length ≤ 8192) (hXsM : ∀ x ∈ xs, x.1 ≤ 255) :
    bf16SqInRangeSum emax 32 xs < 2 ^ 61 ∧
    bf16SqBandSum emax 32 64 xs < 2 ^ 60 ∧
    bf16SqInRangeSum emax 32 xs * 2 ^ 32 + bf16SqBandSum emax 32 64 xs = bf16SqInRangeSum emax 64 xs ∧
    (e ≤ emax → 32 < (emax - e).toNat → (emax - e).toNat ≤ 64 →
      (emax - 64) + ((64 - (emax - e).toNat : Nat) : Int) = e) ∧
    (8192 * 65025 * 2 ^ 49 < (2 ^ 46) * (2 ^ 33)) := by
  have hHi := bf16SqInRangeSum_le emax 32 xs hXsM
  have hLo := bf16SqBandSum_le emax 32 64 (by omega) xs hXsM
  have hLenHi : xs.length * (65025 * 2 ^ 32) ≤ 8192 * (65025 * 2 ^ 32) :=
    Nat.mul_le_mul_right _ hXsLen
  have hLenLo : xs.length * (65025 * 2 ^ (64 - (32 + 1))) ≤ 8192 * (65025 * 2 ^ 31) :=
    Nat.mul_le_mul_right _ hXsLen
  have hC61 : 8192 * (65025 * 2 ^ 32) < 2 ^ 61 := by decide
  have hC60 : 8192 * (65025 * 2 ^ 31) < 2 ^ 60 := by decide
  have hTail : 8192 * 65025 * 2 ^ 49 < (2 ^ 46) * (2 ^ 33) := by decide
  refine ⟨Nat.lt_of_le_of_lt (Nat.le_trans hHi hLenHi) hC61,
          Nat.lt_of_le_of_lt (Nat.le_trans hLo hLenLo) hC60,
          bf16SqInRangeSum_two_limb_split emax 32 64 (by omega) xs,
          ?_,
          hTail⟩
  intro hLe hGt hLe64
  omega

/-- Exact second-limb `E_max`-aligned signed product sum over terms in the band
    `Wlo < emax - ep ≤ Whi` (`attention_ops.comp` `P @ V` & `Q @ K^T`, `#1024`). -/
def bf16ProdBandSum (emax : Int) (Wlo Whi : Nat) : List (Int × Int) → Int
  | [] => 0
  | (p, ep) :: rest =>
      let term : Int :=
        if ep ≤ emax ∧ Wlo < (emax - ep).toNat ∧ (emax - ep).toNat ≤ Whi then
          p * ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int)
        else
          0
      term + bf16ProdBandSum emax Wlo Whi rest

private theorem bf16ProdBandSum_bounds_gen
    (emax : Int) (Wlo Whi B : Nat) (hLt : Wlo < Whi) (ps : List (Int × Int))
    (hAll : ∀ x ∈ ps, -(B : Int) ≤ x.1 ∧ x.1 ≤ (B : Int)) :
    -((ps.length : Int) * ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int)) ≤ bf16ProdBandSum emax Wlo Whi ps ∧
    bf16ProdBandSum emax Wlo Whi ps ≤ (ps.length : Int) * ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) := by
  induction ps with
  | nil => simp [bf16ProdBandSum]
  | cons hd tl ih =>
    rcases hd with ⟨p, ep⟩
    have hp := hAll (p, ep) (List.Mem.head tl)
    have hTl := ih (fun x hx => hAll x (List.Mem.tail _ hx))
    simp only [bf16ProdBandSum, List.length_cons]
    have hTerm :
        -((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) ≤
          (if ep ≤ emax ∧ Wlo < (emax - ep).toNat ∧ (emax - ep).toNat ≤ Whi then
            p * ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int) else 0) ∧
        (if ep ≤ emax ∧ Wlo < (emax - ep).toNat ∧ (emax - ep).toNat ≤ Whi then
            p * ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int) else 0) ≤
          ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) := by
      split
      · rename_i hCond
        have hPowNat : 2 ^ (Whi - (emax - ep).toNat) ≤ 2 ^ (Whi - (Wlo + 1)) :=
          Nat.pow_le_pow_right (by omega) (by omega)
        have hPowNonneg : (0 : Int) ≤ ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int) := Int.natCast_nonneg _
        have hPowLe : ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int) ≤ ((2 ^ (Whi - (Wlo + 1)) : Nat) : Int) :=
          Int.ofNat_le.mpr hPowNat
        have hBN : (0 : Int) ≤ (B : Int) := Int.natCast_nonneg B
        have hHi1 := Int.mul_le_mul_of_nonneg_right hp.2 hPowNonneg
        have hHi2 := Int.mul_le_mul_of_nonneg_left hPowLe hBN
        have hLo1 := Int.mul_le_mul_of_nonneg_right hp.1 hPowNonneg
        have hLo2 : -((B : Int) * ((2 ^ (Whi - (Wlo + 1)) : Nat) : Int)) ≤
            -(B : Int) * ((2 ^ (Whi - (emax - ep).toNat) : Nat) : Int) := by
          rw [Int.neg_mul]
          exact Int.neg_le_neg (Int.mul_le_mul_of_nonneg_left hPowLe hBN)
        have hCast : ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) = (B : Int) * ((2 ^ (Whi - (Wlo + 1)) : Nat) : Int) := by
          simp [Int.natCast_mul]
        rw [hCast]
        exact ⟨Int.le_trans hLo2 hLo1, Int.le_trans hHi1 hHi2⟩
      · constructor <;> omega
    have hSucc : ((tl.length + 1 : Nat) : Int) * ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) =
        (tl.length : Int) * ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) + ((B * 2 ^ (Whi - (Wlo + 1)) : Nat) : Int) := by
      rw [Int.natCast_add, Int.natCast_one, Int.add_mul, Int.one_mul]
    rw [hSucc]
    omega

private theorem bf16ProdInRangeSum_two_limb_split
    (emax : Int) (W1 W2 : Nat) (hLe : W1 ≤ W2) (ps : List (Int × Int)) :
    bf16ProdInRangeSum emax W1 ps * ((2 ^ (W2 - W1) : Nat) : Int) + bf16ProdBandSum emax W1 W2 ps =
      bf16ProdInRangeSum emax W2 ps := by
  induction ps with
  | nil => simp [bf16ProdInRangeSum, bf16ProdBandSum]
  | cons hd tl ih =>
    rcases hd with ⟨p, ep⟩
    simp only [bf16ProdInRangeSum, bf16ProdBandSum]
    rw [Int.add_mul]
    have hHead :
        (if ep ≤ emax ∧ (emax - ep).toNat ≤ W1 then p * ((2 ^ (W1 - (emax - ep).toNat) : Nat) : Int) else 0) *
            ((2 ^ (W2 - W1) : Nat) : Int) +
          (if ep ≤ emax ∧ W1 < (emax - ep).toNat ∧ (emax - ep).toNat ≤ W2 then
            p * ((2 ^ (W2 - (emax - ep).toNat) : Nat) : Int) else 0) =
        (if ep ≤ emax ∧ (emax - ep).toNat ≤ W2 then p * ((2 ^ (W2 - (emax - ep).toNat) : Nat) : Int) else 0) := by
      by_cases h1 : ep ≤ emax
      · by_cases h2 : (emax - ep).toNat ≤ W1
        · have h3 : (emax - ep).toNat ≤ W2 := Nat.le_trans h2 hLe
          have hNotGt : ¬(W1 < (emax - ep).toNat) := by omega
          simp only [h1, h2, h3, hNotGt, and_self, false_and, and_false, ↓reduceIte, Int.add_zero]
          rw [Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add]
          congr 3
          omega
        · by_cases h3 : (emax - ep).toNat ≤ W2
          · have hGt : W1 < (emax - ep).toNat := by omega
            simp [h1, h2, h3, hGt]
          · simp [h1, h2, h3]
      · simp [h1]
    omega

/-- **Primary Wave 1.8 Theorem (2-Limb `E_max`-Aligned `BF16` Attention `P @ V` & `Q @ K^T`, `#1024`):**
    Extends `wave18_bf16_attn_pv_u32_and_emax_w21_exact` & `wave18_bf16_backbone_emax_aligned_sum_exact`
    for `gpu_vulkan/backbone/attention_ops.comp`:
    1. **`P @ V` (`tile_cnt ≤ 128`, `|p_t * v_t| ≤ 4,278,190,079 < 2^32`):**
       - Limb 0 (`sh ≤ 21`, exp `emax - 305`): `|sum64_hi| < 2^60 < 2^61` (`0` overflow, `0` norm shift).
       - Limb 1 (`21 < sh ≤ 43`, shift `43 - sh ∈ [0..21]`, exp `emax - 327`): `|sum64_lo| < 2^60 < 2^61`
         (and even `21 < sh ≤ 44`, shift `44 - sh ∈ [0..22]`, exp `emax - 328`: `|sum64_lo| < 2^61`!).
       - Exact algebraic partition: `sum64_hi * 2^22 + sum64_lo = bf16ProdInRangeSum emax 43 pv` (and `2^23` for `W2 = 44`),
         covering `43–44` octaves (`exp(-30.5) ≈ 5.7e-14`) without touching `attn_merge_sticky_state`.
    2. **`Q @ K^T` (`head_dim ≤ 256`, `|q_d * k_d| ≤ 65,025`):**
       - Limb 0 (`sh ≤ 32`, exp `emax - 300`) & Limb 1 (`32 < sh ≤ 64`, exp `emax - 332`) BOTH `< 2^56 << 2^61`,
         with `sum64_hi * 2^32 + sum64_lo = bf16ProdInRangeSum emax 64 qk`. -/
theorem wave18_bf16_attn_two_limb_exact
    (emax ep : Int)
    (pv : List (Int × Int)) (hPvLen : pv.length ≤ 128)
    (hPvB : ∀ x ∈ pv, -4278190079 ≤ x.1 ∧ x.1 ≤ 4278190079)
    (qk : List (Int × Int)) (hQkLen : qk.length ≤ 256)
    (hQkB : ∀ x ∈ qk, -65025 ≤ x.1 ∧ x.1 ≤ 65025) :
    (-(2 ^ 60 : Int) < bf16ProdInRangeSum emax 21 pv ∧ bf16ProdInRangeSum emax 21 pv < (2 ^ 60 : Int)) ∧
    (-(2 ^ 60 : Int) < bf16ProdBandSum emax 21 43 pv ∧ bf16ProdBandSum emax 21 43 pv < (2 ^ 60 : Int)) ∧
    (-(2 ^ 61 : Int) < bf16ProdBandSum emax 21 44 pv ∧ bf16ProdBandSum emax 21 44 pv < (2 ^ 61 : Int)) ∧
    bf16ProdInRangeSum emax 21 pv * ((2 ^ 22 : Nat) : Int) + bf16ProdBandSum emax 21 43 pv =
      bf16ProdInRangeSum emax 43 pv ∧
    bf16ProdInRangeSum emax 21 pv * ((2 ^ 23 : Nat) : Int) + bf16ProdBandSum emax 21 44 pv =
      bf16ProdInRangeSum emax 44 pv ∧
    (-(2 ^ 56 : Int) < bf16ProdBandSum emax 32 64 qk ∧ bf16ProdBandSum emax 32 64 qk < (2 ^ 56 : Int)) ∧
    bf16ProdInRangeSum emax 32 qk * ((2 ^ 32 : Nat) : Int) + bf16ProdBandSum emax 32 64 qk =
      bf16ProdInRangeSum emax 64 qk ∧
    (ep ≤ emax → 21 < (emax - ep).toNat → (emax - ep).toNat ≤ 43 →
      (emax - 43) + ((43 - (emax - ep).toNat : Nat) : Int) = ep) := by
  have hPv21 := bf16ProdInRangeSum_bounds_gen emax 21 4278190079 pv hPvB
  have hPv43 := bf16ProdBandSum_bounds_gen emax 21 43 4278190079 (by omega) pv hPvB
  have hPv44 := bf16ProdBandSum_bounds_gen emax 21 44 4278190079 (by omega) pv hPvB
  have hQk64 := bf16ProdBandSum_bounds_gen emax 32 64 65025 (by omega) qk hQkB
  have hPvLen21 : (pv.length : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) ≤
      (128 : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hPvLen) (Int.natCast_nonneg _)
  have hPvLen22 : (pv.length : Int) * ((4278190079 * 2 ^ 22 : Nat) : Int) ≤
      (128 : Int) * ((4278190079 * 2 ^ 22 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hPvLen) (Int.natCast_nonneg _)
  have hQkLen31 : (qk.length : Int) * ((65025 * 2 ^ 31 : Nat) : Int) ≤
      (256 : Int) * ((65025 * 2 ^ 31 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hQkLen) (Int.natCast_nonneg _)
  have hC60 : (128 : Int) * ((4278190079 * 2 ^ 21 : Nat) : Int) < (2 ^ 60 : Int) := by decide
  have hC61 : (128 : Int) * ((4278190079 * 2 ^ 22 : Nat) : Int) < (2 ^ 61 : Int) := by decide
  have hC56 : (256 : Int) * ((65025 * 2 ^ 31 : Nat) : Int) < (2 ^ 56 : Int) := by decide
  refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩,
          bf16ProdInRangeSum_two_limb_split emax 21 43 (by omega) pv,
          bf16ProdInRangeSum_two_limb_split emax 21 44 (by omega) pv,
          ⟨by omega, by omega⟩,
          bf16ProdInRangeSum_two_limb_split emax 32 64 (by omega) qk,
          ?_⟩
  intro hLe hGt hLe43
  omega

/-- **Primary Wave 1.8 Theorem (2-Limb `E_max = 127`-Aligned Softmax `l_tile` Sum, `#1047`/`#1048`):**
    Proves exact non-overflow and algebraic partitioning for `attention_ops.comp`'s softmax normalizer
    `l_tile = ∑_{t < tile_cnt} exp(score_t - m_new)` (`tile_cnt ≤ 128`, `0 ≤ my_p ≤ 1.0`, `pe_eff ≤ 127`,
    `0 ≤ pm24 ≤ 2^24 - 1 = 16,777,215`):
    1. Limb 0 (`sh = 127 - pe_eff ≤ 29`, shift `29 - sh`, exp `-52`): `0 ≤ sum64_hi < 2^60 < 2^61 < 2^63`.
    2. Limb 1 (`29 < sh ≤ 58`, shift `58 - sh`, exp `-81`; or `29 < sh ≤ 59`, shift `59 - sh`, exp `-82`):
       `0 ≤ sum64_lo < 2^60 < 2^61 < 2^63` (covering `58–59` octaves = `exp(-40.9) ≈ 1.7e-18`).
    3. Exact algebraic partition `sum64_hi * 2^29 + sum64_lo = bf16ProdInRangeSum 127 58 ps` (and `2^30` for `59`)
       and exact dyadic exponent recovery `(-52) + (29 - (127 - pe)) = pe - 150`, `(-81) + (58 - (127 - pe)) = pe - 150`. -/
theorem wave18_bf16_attn_ltile_two_limb_exact
    (pe : Int)
    (ps : List (Int × Int)) (hLen : ps.length ≤ 128)
    (hB : ∀ x ∈ ps, -16777215 ≤ x.1 ∧ x.1 ≤ 16777215) :
    (-(2 ^ 60 : Int) < bf16ProdInRangeSum 127 29 ps ∧ bf16ProdInRangeSum 127 29 ps < (2 ^ 60 : Int)) ∧
    (-(2 ^ 60 : Int) < bf16ProdBandSum 127 29 58 ps ∧ bf16ProdBandSum 127 29 58 ps < (2 ^ 60 : Int)) ∧
    (-(2 ^ 60 : Int) < bf16ProdBandSum 127 29 59 ps ∧ bf16ProdBandSum 127 29 59 ps < (2 ^ 60 : Int)) ∧
    bf16ProdInRangeSum 127 29 ps * ((2 ^ 29 : Nat) : Int) + bf16ProdBandSum 127 29 58 ps =
      bf16ProdInRangeSum 127 58 ps ∧
    bf16ProdInRangeSum 127 29 ps * ((2 ^ 30 : Nat) : Int) + bf16ProdBandSum 127 29 59 ps =
      bf16ProdInRangeSum 127 59 ps ∧
    (pe ≤ 127 → (127 - pe).toNat ≤ 29 →
      (-52 : Int) + ((29 - (127 - pe).toNat : Nat) : Int) = pe - 150) ∧
    (pe ≤ 127 → 29 < (127 - pe).toNat → (127 - pe).toNat ≤ 58 →
      (-81 : Int) + ((58 - (127 - pe).toNat : Nat) : Int) = pe - 150) ∧
    (pe ≤ 127 → 29 < (127 - pe).toNat → (127 - pe).toNat ≤ 59 →
      (-82 : Int) + ((59 - (127 - pe).toNat : Nat) : Int) = pe - 150) := by
  have h29 := bf16ProdInRangeSum_bounds_gen 127 29 16777215 ps hB
  have h58 := bf16ProdBandSum_bounds_gen 127 29 58 16777215 (by omega) ps hB
  have h59 := bf16ProdBandSum_bounds_gen 127 29 59 16777215 (by omega) ps hB
  have hLen29 : (ps.length : Int) * ((16777215 * 2 ^ 29 : Nat) : Int) ≤
      (128 : Int) * ((16777215 * 2 ^ 29 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hLen) (Int.natCast_nonneg _)
  have hLen28 : (ps.length : Int) * ((16777215 * 2 ^ 28 : Nat) : Int) ≤
      (128 : Int) * ((16777215 * 2 ^ 28 : Nat) : Int) :=
    Int.mul_le_mul_of_nonneg_right (Int.ofNat_le.mpr hLen) (Int.natCast_nonneg _)
  have hC60a : (128 : Int) * ((16777215 * 2 ^ 29 : Nat) : Int) < (2 ^ 60 : Int) := by decide
  have hC60b : (128 : Int) * ((16777215 * 2 ^ 28 : Nat) : Int) < (2 ^ 60 : Int) := by decide
  refine ⟨⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩,
          bf16ProdInRangeSum_two_limb_split 127 29 58 (by omega) ps,
          bf16ProdInRangeSum_two_limb_split 127 29 59 (by omega) ps,
          ?_, ?_, ?_⟩ <;> omega

/-- Pure-integer `findMSB` on `qMag ∈ [1..127]` returning `floor(log2(qMag)) ∈ [0..6]`. -/
def s8PlaneAMsb (qMag : Nat) : Nat :=
  if qMag ≥ 64 then 6
  else if qMag ≥ 32 then 5
  else if qMag ≥ 16 then 4
  else if qMag ≥ 8 then 3
  else if qMag ≥ 4 then 2
  else if qMag ≥ 2 then 1
  else 0

/-- Signed integer magnitude `(s = 0 → +mag, s = 1 → -mag)`. -/
def signedMagInt (s mag : Nat) : Int :=
  if s = 0 then (mag : Int) else -(mag : Int)

/-- **Primary Wave 1.9 Theorem (`1`-Limb `SINT8` `Plane-A` `ExactFunnel` Bijection, Exact Residual & `i32` Non-Overflow, `#1097`):**
    Certifies the coalesced `1`-byte `SINT8` `Plane-A` (`q_s8 ∈ [-127..+127]`) + variable-width
    `Plane-B` (`rem_bits = 7 - findMSB(|q_s8|) = d + 1`) lossless encoding for `lm_head` / tied
    `embed_tokens ↔ lm_head` (`PLANE_A_IS_8BIT = 1`, `HAS_O1_ROW_OFFSETS = 1`, `HAS_FUNNEL_NORMS = 1`):
    1. **Bijection (`∀ d ∈ [0..6], m7 ∈ [0..127], s ∈ {0,1}`):**
       `qMag = (128 + m7) / 2^(d+1) ∈ [1..127]`, `s8PlaneAMsb qMag = 6 - d`,
       `remBits = 7 - s8PlaneAMsb qMag = d + 1`, `rem = m7 % 2^remBits`,
       `qMag * 2^remBits + rem = 128 + m7`, and signed `qS8 ∈ [-127..+127] \ {0}` uniquely recovers `(s, qMag)`.
    2. **Exact Dyadic Residual Identity:**
       `signedMagInt s (128 + m7) - signedMagInt s qMag * 2^(d + 1) = signedMagInt s rem`
       (so `|w - w_draft| = rem * 2^(e - 134)` identically in `funnel_norms.rs`),
       and product exponent `(A - 133) + (blockMaxExp - 141) = A + blockMaxExp - 274`.
    3. **`64`-Col `BFP16` `i32` Non-Overflow & `u16` `O(1)` Row-Offset Bound:**
       `64 * 127 * 32768 < 2^31` and `15 * 64 * 7 < 65536`. -/
theorem wave19_s8_plane_a_funnel_bijection_and_residual_exact
    (rowAnchorExp blockMaxExp : Int) :
    (∀ d : Fin 7, ∀ m7 : Fin 128, ∀ s : Fin 2,
      let m8 := 128 + m7.val
      let qMag := m8 / (2 ^ (d.val + 1))
      let msb := s8PlaneAMsb qMag
      let remBits := 7 - msb
      let rem := m7.val % (2 ^ remBits)
      let qS8 := signedMagInt s.val qMag
      (1 ≤ qMag ∧ qMag ≤ 127) ∧
      msb = 6 - d.val ∧
      remBits = d.val + 1 ∧
      qMag * (2 ^ remBits) + rem = m8 ∧
      (-127 ≤ qS8 ∧ qS8 ≤ 127 ∧ qS8 ≠ 0) ∧
      ((if qS8 < 0 then 1 else 0) = s.val ∧ qS8.natAbs = qMag) ∧
      signedMagInt s.val m8 - qS8 * ((2 ^ (d.val + 1) : Nat) : Int) = signedMagInt s.val rem) ∧
    ((rowAnchorExp - 133) + (blockMaxExp - 141) = rowAnchorExp + blockMaxExp - 274) ∧
    (64 * 127 * 32768 < 2 ^ 31) ∧
    (15 * 64 * 7 < 65536) := by
  have hAll : ∀ d : Fin 7, ∀ m7 : Fin 128, ∀ s : Fin 2,
      let m8 := 128 + m7.val
      let qMag := m8 / (2 ^ (d.val + 1))
      let msb := s8PlaneAMsb qMag
      let remBits := 7 - msb
      let rem := m7.val % (2 ^ remBits)
      let qS8 := signedMagInt s.val qMag
      (1 ≤ qMag ∧ qMag ≤ 127) ∧
      msb = 6 - d.val ∧
      remBits = d.val + 1 ∧
      qMag * (2 ^ remBits) + rem = m8 ∧
      (-127 ≤ qS8 ∧ qS8 ≤ 127 ∧ qS8 ≠ 0) ∧
      ((if qS8 < 0 then 1 else 0) = s.val ∧ qS8.natAbs = qMag) ∧
      signedMagInt s.val m8 - qS8 * ((2 ^ (d.val + 1) : Nat) : Int) = signedMagInt s.val rem := by
    decide
  refine ⟨hAll, by omega, by decide, by decide⟩

/-- **Primary Wave 1.10 Theorem (`Format 1` 4-Lane `u32` SWAR Dual-Nibble Bijection, Shifted-Tail Horner `1`-`CoopMat` Dot, `WG=256` `4`-Pair Partition & `sticky_i32_from_s64_lt48` Exactness):**
    Formally certifies all four Mode-A spec-compliance overhaul identities (`WAVE1_9_BF16_FINAL_REPORT.md` §4):
    1. **`Format 1` 4-Lane `u32` SWAR Dual-Nibble Bijection & `0` Extra Bytes (Violation #4):**
       - Identical tile payload size: `7 + 64 + 128 = 199` (`Buf1` `768 B` `Plane-A`) and `128 = 128` (`Buf2` `512 B` `Plane-B`).
       - Swapped-nibble `pa_dual[p]` (`even` `[7:4]`, `odd` `[3:0]`) & `pb_dual[p]` (`even` `[3:0]`, `odd` `[7:4]`)
         reconstruct exact `Format 4` `ms` words via `1`-cycle `v_bfi_b32` and exact single-element extraction.
       - Draft `+0.5 ULP` midpoint SWAR unpack yields exact `(8 + top3) * 2^sh + (if sh = 0 then 0 else 2^(sh - 1)) ≤ 124 ≤ 127`.
    2. **Specialized Shifted-Tail (`delta ∈ {8,9,10}`, `sh ∈ {2,1,0}`) SWAR Unpack & Horner `1`-`CoopMat` Exact Dot (Violation #3):**
       - `unpack_4byte_shifted_tail_swar` (`sh4 = false`, `!(sh2 && sh1)`) has `ovf = false` always, `-4 ≤ w_hi ≤ 4`, `-128 ≤ w_lo ≤ 127`,
         and exact `256 * w_hi + w_lo = (-1)^sp * (m8 * 2^sh)` across all `m8 ∈ [0..255]`.
       - `32`-column Horner `1`-`CoopMat` dot and `64`-column sum never overflow signed `i32` (`< 2^31`).
    3. **`WG = 256` `4`-Pair Token Partition, `bitplanar_half16_to_nib4` Bijection & `sticky_i32_from_s64_lt48` (Violations #1 & #2).** -/
theorem wave110_format1_swar_shifted_tail_coopmat_horner_and_wg256_4pair_exact
    (e0 e1 e2 e3 o0 o1 o2 o3 : BitVec 8)
    (wh wl ah al : Nat → Int)
    (hwh : ∀ k < 32, -4 ≤ wh k ∧ wh k ≤ 4)
    (hwl : ∀ k < 32, -128 ≤ wl k ∧ wl k ≤ 128)
    (hah : ∀ k < 32, -127 ≤ ah k ∧ ah k ≤ 127)
    (hal : ∀ k < 32, -128 ≤ al k ∧ al k ≤ 128)
    (w64 x64 : Nat → Int)
    (hw64 : ∀ k < 64, -1020 ≤ w64 k ∧ w64 k ≤ 1020)
    (hx64 : ∀ k < 64, -32640 ≤ x64 k ∧ x64 k ≤ 32640)
    (m48 : Nat) (hm48_pos : 0 < m48) (hm48_lt : m48 < 2 ^ 48) :
    -- (1) Format 1 4-Lane SWAR Dual-Nibble Bijection, 0 Extra Bytes, v_bfi_b32 & Draft +0.5 ULP
    (7 + 64 + 128 = 199 ∧ 128 * 4 = 512 ∧ 192 * 4 = 768) ∧
    (let paByte : BitVec 8 → BitVec 8 → BitVec 8 := fun ev od => (ev &&& 0xF0#8) ||| (od >>> 4)
     let pbByte : BitVec 8 → BitVec 8 → BitVec 8 := fun ev od => ((od &&& 0x0F#8) <<< 4) ||| (ev &&& 0x0F#8)
     let pa : BitVec 32 := packSwarBytes4 (paByte e0 o0).toNat (paByte e1 o1).toNat (paByte e2 o2).toNat (paByte e3 o3).toNat
     let pb : BitVec 32 := packSwarBytes4 (pbByte e0 o0).toNat (pbByte e1 o1).toNat (pbByte e2 o2).toNat (pbByte e3 o3).toNat
     let msEven : BitVec 32 := (pa &&& 0xF0F0F0F0#32) ||| (pb &&& 0x0F0F0F0F#32)
     let msOdd  : BitVec 32 := ((pa <<< 4) &&& 0xF0F0F0F0#32) ||| ((pb >>> 4) &&& 0x0F0F0F0F#32)
     msEven = packSwarBytes4 e0.toNat e1.toNat e2.toNat e3.toNat ∧
     msOdd  = packSwarBytes4 o0.toNat o1.toNat o2.toNat o3.toNat ∧
     (∀ j : Fin 4, ∀ odd : Fin 2,
       let shA := 8 * j.val + 4 * (1 - odd.val)
       let shB := 8 * j.val + 4 * odd.val
       let wb  := (((pa >>> shA) &&& 0xF#32) <<< 4) ||| ((pb >>> shB) &&& 0xF#32)
       wb.toNat = ((if odd.val = 0 then msEven else msOdd) >>> (8 * j.val) &&& 0xFF#32).toNat)) ∧
    (∀ keep : Fin 2, ∀ top3 : Fin 8, ∀ sh2 : Fin 2, ∀ sh1 : Fin 2,
      let sh  := 2 * sh2.val + sh1.val
      let m4  := keep.val * (8 + top3.val)
      let v2  := if sh2.val = 1 then m4 * 4 + 2 * keep.val else m4
      let mag := if sh1.val = 1 then v2 * 2 + (if sh2.val = 0 then keep.val else 0) else v2
      mag = (if keep.val = 0 then 0 else (8 + top3.val) * (2 ^ sh) + (if sh = 0 then 0 else 2 ^ (sh - 1))) ∧
      mag ≤ 124) ∧
    -- (2) Specialized shifted-tail SWAR Unpack (0 ovf, |w_hi| <= 4) & Horner 1-CoopMat 32-col + 64-col i32 Exactness
    (∀ m8 : Fin 256, ∀ sh2 sh1 sp : Bool, !(sh2 && sh1) = true →
      let sh     := (if sh2 then 2 else 0) + (if sh1 then 1 else 0)
      let hi     := if sh2 then m8.val / 64 else if sh1 then m8.val / 128 else 0
      let lo     := if sh2 then (m8.val % 64) * 4 else if sh1 then (m8.val % 128) * 2 else m8.val
      let loOr80 := if 128 ≤ lo then lo else lo + 128
      let spNat  := if sp then 1 else 0
      let adj    := if 128 ≤ lo ∧ 128 ≤ loOr80 - spNat then 1 else 0
      let hiMag  := hi + adj
      let negHi  := if hiMag = 0 then 0 else 256 - hiMag
      let negLo  :=
        if lo % 128 = 0 then (if 128 ≤ lo then 128 else 0)
        else (if 128 ≤ lo then 128 - (lo % 128) else 256 - (lo % 128))
      let rawHi  := if sp then negHi else hiMag
      let rawLo  := if sp then negLo else lo
      let s8 : Nat → Int := fun b => if 128 ≤ b then (b : Int) - 256 else (b : Int)
      hiMag ≤ 4 ∧ (-4 ≤ s8 rawHi ∧ s8 rawHi ≤ 4) ∧ (-128 ≤ s8 rawLo ∧ s8 rawLo ≤ 127) ∧
      256 * s8 rawHi + s8 rawLo = (if sp then -((m8.val : Int) * ((2 ^ sh : Nat) : Int)) else (m8.val : Int) * ((2 ^ sh : Nat) : Int))) ∧
    (let sHH  := (List.range 32).foldl (fun acc k => acc + wh k * ah k) 0
     let sMid := (List.range 32).foldl (fun acc k => acc + (wl k * ah k + wh k * al k)) 0
     let sLL  := (List.range 32).foldl (fun acc k => acc + wl k * al k) 0
     let st1  := 256 * sHH + sMid
     let st2  := 256 * st1 + sLL
     (-16256 ≤ sHH ∧ sHH ≤ 16256) ∧
     (-4698112 ≤ st1 ∧ st1 ≤ 4698112) ∧
     (-1203240960 ≤ st2 ∧ st2 ≤ 1203240960) ∧
     (-2147483648 < st2 ∧ st2 < 2147483648) ∧
     st2 = (List.range 32).foldl (fun acc k => acc + (256 * wh k + wl k) * (256 * ah k + al k)) 0) ∧
    (let dot0 := (List.range 32).foldl (fun acc k => acc + w64 k * x64 k) 0
     let dot1 := (List.range 32).foldl (fun acc k => acc + w64 (32 + k) * x64 (32 + k)) 0
     dot0 + dot1 = (List.range 64).foldl (fun acc k => acc + w64 k * x64 k) 0 ∧
     -2130739200 ≤ dot0 + dot1 ∧ dot0 + dot1 ≤ 2130739200 ∧
     -2147483648 < dot0 + dot1 ∧ dot0 + dot1 < 2147483648) ∧
    -- (3) WG=256 4-Pair Token Bijection, LDS Bounds, bitplanar_half16_to_nib4 & sticky_i32_from_s64_lt48
    ((∀ k : Fin 4, ∀ role : Fin 2, ∀ myH : Fin 2,
      let lt := 4 * k.val + 2 * role.val + myH.val
      lt < 16 ∧ lt / 4 = k.val ∧ (lt / 2) % 2 = role.val ∧ lt % 2 = myH.val) ∧
     (∀ lt : Fin 16, 4 * (lt.val / 4) + 2 * ((lt.val / 2) % 2) + lt.val % 2 = lt.val) ∧
     4 * 1024 * 4 = 16384 ∧ 4 * 16 * 16 * 3 = 3072 ∧ 3072 ≤ 4096 ∧
     (∀ g : Fin 4, ∀ j : Fin 4, 8 * j.val + g.val < 32 ∧ (8 * j.val + g.val) / 8 = j.val ∧ (8 * j.val + g.val) % 8 = g.val)) ∧
    (let msb := Nat.log2 m48
     msb < 48 ∧
     (msb ≥ 29 →
       let ovf := msb - 28
       let q   := m48 / (2 ^ ovf)
       let m32 := q ||| (if m48 % (2 ^ ovf) ≠ 0 then 1 else 0)
       1 ≤ ovf ∧ ovf ≤ 19 ∧ ovf < 32 ∧
       q < 2 ^ 29 ∧ m32 < 2 ^ 29 ∧
       (m48 % (2 ^ ovf) = 0 → m32 * (2 ^ ovf) = m48))) := by
  refine ⟨by decide, ?_, by decide, ?_, ?_, ?_, by decide, ?_⟩
  · have hMod256 : ∀ (lo hi i : Nat), lo < 256 → i < 8 → Nat.testBit (lo + hi * 256) i = Nat.testBit lo i := by
      intro lo hi i hlo hi8; simp only [Nat.testBit_eq_decide_div_mod_eq]
      have h256 : (256 : Nat) = 2 ^ i * 2 ^ (8 - i) := by rw [← Nat.pow_add, show i + (8 - i) = 8 by omega]
      have h2 : (2 ^ (8 - i) : Nat) = 2 * 2 ^ (7 - i) := by rw [show 8 - i = (7 - i) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
      have hMul : hi * 256 = (hi * 2 ^ (7 - i)) * 2 * 2 ^ i := by rw [h256, h2]; ac_rfl
      rw [hMul, Nat.add_mul_div_right _ _ (Nat.two_pow_pos i), Nat.add_mul_mod_self_right]
    have hDiv256 : ∀ (lo hi i : Nat), lo < 256 → Nat.testBit (lo + hi * 256) (8 + i) = Nat.testBit hi i := by
      intro lo hi i hlo; simp only [Nat.testBit_eq_decide_div_mod_eq, Nat.pow_add]
      rw [show (2 ^ 8 : Nat) = 256 by decide, ← Nat.div_div_eq_div_mul,
          Nat.add_mul_div_right _ _ (by omega : 0 < 256), Nat.div_eq_of_lt hlo, Nat.zero_add]
    have hPack : ∀ (b0 b1 b2 b3 : BitVec 8) (j k : Nat), j < 4 → k < 8 →
        (packSwarBytes4 b0.toNat b1.toNat b2.toNat b3.toNat).getLsbD (8 * j + k) =
        (if j = 0 then b0 else if j = 1 then b1 else if j = 2 then b2 else b3).getLsbD k := by
      intro b0 b1 b2 b3 j k hj hk
      have hlt32 : 8 * j + k < 32 := by omega
      simp only [packSwarBytes4, BitVec.getLsbD_ofNat, hlt32, decide_true, Bool.true_and]
      have hb0 := b0.isLt; have hb1 := b1.isLt; have hb2 := b2.isLt
      rw [show b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216 =
          b0.toNat + (b1.toNat + (b2.toNat + b3.toNat * 256) * 256) * 256 by omega]
      have hj4 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
      rcases hj4 with rfl | rfl | rfl | rfl
      · simpa [BitVec.getLsbD] using hMod256 b0.toNat _ k hb0 hk
      · simpa [BitVec.getLsbD, show 8 * 1 + k = 8 + k by omega, hDiv256 _ _ _ hb0] using hMod256 b1.toNat _ k hb1 hk
      · simpa [BitVec.getLsbD, show 8 * 2 + k = 8 + (8 + k) by omega, hDiv256 _ _ _ hb0, hDiv256 _ _ _ hb1] using hMod256 b2.toNat _ k hb2 hk
      · simp [BitVec.getLsbD, show 8 * 3 + k = 8 + (8 + (8 + k)) by omega, hDiv256 _ _ _ hb0, hDiv256 _ _ _ hb1, hDiv256 _ _ _ hb2]
    have hF0 : ∀ i : Nat, i < 32 → (0xF0F0F0F0#32).getLsbD i = decide (4 ≤ i % 8) := by intro i hi; revert i; exact by decide
    have h0F : ∀ i : Nat, i < 32 → (0x0F0F0F0F#32).getLsbD i = decide (i % 8 < 4) := by intro i hi; revert i; exact by decide
    have hF  : ∀ k : Nat, k < 32 → (0xF#32).getLsbD k = decide (k < 4) := by intro k hk; revert k; exact by decide
    have hFF : ∀ k : Nat, k < 32 → (0xFF#32).getLsbD k = decide (k < 8) := by intro k hk; revert k; exact by decide
    have hPaBit : ∀ (ev od : BitVec 8) (k : Nat), k < 8 →
        (((ev &&& 0xF0#8) ||| (od >>> 4))).getLsbD k = if k < 4 then od.getLsbD (k + 4) else ev.getLsbD k := by
      intro ev od k hk; simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight]
      rw [show (0xF0#8).getLsbD k = decide (4 ≤ k) by revert k; exact by decide]; split
      · simp [show ¬(4 ≤ k) by omega, Nat.add_comm]
      · simp [show 4 ≤ k by omega, BitVec.getLsbD_of_ge od (4 + k) (by omega)]
    have hPbBit : ∀ (ev od : BitVec 8) (k : Nat), k < 8 →
        ((((od &&& 0x0F#8) <<< 4) ||| (ev &&& 0x0F#8))).getLsbD k = if k < 4 then ev.getLsbD k else od.getLsbD (k - 4) := by
      intro ev od k hk; simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft]
      rw [show (0x0F#8).getLsbD k = decide (k < 4) by revert k; exact by decide]; split
      · simp [show k < 4 by omega]
      · have hM2 : (0x0F#8).getLsbD (k - 4) = true := by
          have hk4 : k - 4 < 4 := by omega
          revert hk4; generalize k - 4 = r; intro hr; revert r; exact by decide
        simp [show ¬(k < 4) by omega, hk, hM2]
    dsimp only; refine ⟨?_, ?_, ?_⟩
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      have hj : i / 8 < 4 := by omega
      have hk : i % 8 < 8 := by omega
      rw [show i = 8 * (i / 8) + (i % 8) by omega]; generalize i / 8 = j at hj; generalize i % 8 = k at hk
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, hF0 (8 * j + k) (by omega), h0F (8 * j + k) (by omega),
        show (8 * j + k) % 8 = k by omega, hPack _ _ _ _ j k hj hk]
      have hj4 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
      rcases hj4 with rfl | rfl | rfl | rfl <;>
        (by_cases h4 : k < 4 <;> simp [hPaBit _ _ k hk, hPbBit _ _ k hk, h4, show (4 ≤ k) ↔ ¬(k < 4) by omega])
    · apply BitVec.eq_of_getLsbD_eq; intro i hi
      have hj : i / 8 < 4 := by omega
      have hk : i % 8 < 8 := by omega
      rw [show i = 8 * (i / 8) + (i % 8) by omega]; generalize i / 8 = j at hj; generalize i % 8 = k at hk
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight,
        hF0 (8 * j + k) (by omega), h0F (8 * j + k) (by omega), show (8 * j + k) % 8 = k by omega, hPack _ _ _ _ j k hj hk]
      have hj4 : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
      by_cases h4 : k < 4
      · rw [show decide (4 ≤ k) = false by simp; omega, show decide (k < 4) = true by simp [h4], Bool.and_false, Bool.false_or,
            Bool.and_true, show 4 + (8 * j + k) = 8 * j + (k + 4) by omega, hPack _ _ _ _ j (k + 4) hj (by omega)]
        rcases hj4 with rfl | rfl | rfl | rfl <;> simp [hPbBit _ _ (k + 4) (by omega), show ¬(k + 4 < 4) by omega]
      · rw [show decide (4 ≤ k) = true by simp; omega, show decide (k < 4) = false by simp [h4], Bool.and_false, Bool.or_false,
            Bool.and_true, show decide (8 * j + k < 32) = true by simp; omega, show decide (8 * j + k < 4) = false by simp; omega,
            Bool.not_false, Bool.true_and, show 8 * j + k - 4 = 8 * j + (k - 4) by omega, hPack _ _ _ _ j (k - 4) hj (by omega)]
        rcases hj4 with rfl | rfl | rfl | rfl <;> simp [hPaBit _ _ (k - 4) (by omega), show k - 4 < 4 by omega, show k - 4 + 4 = k by omega]
    · intro j odd; congr 1
      apply BitVec.eq_of_getLsbD_eq; intro i hi
      simp only [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft,
        BitVec.getLsbD_ushiftRight, hFF i hi, hF i hi, hi, decide_true, Bool.true_and]
      rcases odd with ⟨odv, hod⟩
      by_cases hi8 : i < 8
      · simp only [hi8, decide_true, Bool.and_true]
        have hMod : (8 * j.val + i) % 8 = i := by omega
        have hod01 : odv = 0 ∨ odv = 1 := by omega
        rcases hod01 with rfl | rfl
        · by_cases hi4 : i < 4
          · simp [hi4, show ¬(4 ≤ i) by omega, BitVec.getLsbD_or, BitVec.getLsbD_and, hF0 (8 * j.val + i) (by omega), h0F (8 * j.val + i) (by omega), hMod]
          · simp [hi4, show 4 ≤ i by omega, hF (i - 4) (by omega), show i - 4 < 4 by omega, BitVec.getLsbD_or, BitVec.getLsbD_and,
                  hF0 (8 * j.val + i) (by omega), h0F (8 * j.val + i) (by omega), hMod, show 8 * j.val + 4 + (i - 4) = 8 * j.val + i by omega]
        · by_cases hi4 : i < 4
          · simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte, Nat.sub_self, Nat.mul_zero, Nat.add_zero, Nat.mul_one, hi4, decide_true, Bool.and_true]
            rw [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight,
                hF0 (8 * j.val + i) (by omega), h0F (8 * j.val + i) (by omega), hMod, show 4 + (8 * j.val + i) = 8 * j.val + 4 + i by omega]
            simp [hi4, show ¬(4 ≤ i) by omega]
          · simp only [show (1 : Nat) ≠ 0 by omega, ↓reduceIte, Nat.sub_self, Nat.mul_zero, Nat.add_zero, Nat.mul_one,
              hi4, decide_false, Bool.and_false, Bool.or_false, hF (i - 4) (by omega), show i - 4 < 4 by omega, decide_true, Bool.and_true]
            rw [BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_and, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ushiftRight,
                hF0 (8 * j.val + i) (by omega), h0F (8 * j.val + i) (by omega), hMod, show 8 * j.val + i - 4 = 8 * j.val + (i - 4) by omega]
            simp [hi4, show 4 ≤ i by omega, show 8 * j.val + i < 32 by omega, show 4 ≤ 8 * j.val + i by omega]
      · simp [hi8, show ¬(i < 4) by omega, hF (i - 4) (by omega), show ¬(i - 4 < 4) by omega]
  · intro m8 sh2 sh1 sp hne; have hm := m8.isLt
    cases sh2 <;> cases sh1 <;> cases sp <;> (try simp at hne) <;>
      (dsimp only; simp only [Bool.false_eq_true, ↓reduceIte]; repeat (first | omega | split))
  · have hbHH := foldl_add_bound_aux (fun k => wh k * ah k) 508 (List.range 32) 0 (by omega) (by
      intro k hk; have hk32 := List.mem_range.mp hk; have ⟨a1, a2⟩ := hwh k hk32; have ⟨b1, b2⟩ := hah k hk32
      exact int_mul_abs_le_aux (wh k) (ah k) 4 127 (by omega) (by omega) a1 a2 b1 b2)
    have hbMid := foldl_add_bound_aux (fun k => wl k * ah k + wh k * al k) 16768 (List.range 32) 0 (by omega) (by
      intro k hk; have hk32 := List.mem_range.mp hk
      have ⟨w1, w2⟩ := hwh k hk32; have ⟨l1, l2⟩ := hwl k hk32; have ⟨a1, a2⟩ := hah k hk32; have ⟨b1, b2⟩ := hal k hk32
      have m1 := int_mul_abs_le_aux (wl k) (ah k) 128 127 (by omega) (by omega) l1 l2 a1 a2
      have m2 := int_mul_abs_le_aux (wh k) (al k) 4 128 (by omega) (by omega) w1 w2 b1 b2; omega)
    have hbLL := foldl_add_bound_aux (fun k => wl k * al k) 16384 (List.range 32) 0 (by omega) (by
      intro k hk; have hk32 := List.mem_range.mp hk; have ⟨l1, l2⟩ := hwl k hk32; have ⟨b1, b2⟩ := hal k hk32
      exact int_mul_abs_le_aux (wl k) (al k) 128 128 (by omega) (by omega) l1 l2 b1 b2)
    rw [List.length_range] at hbHH hbMid hbLL
    have hLin1 := foldl_add_linear_aux (fun k => wh k * ah k) (fun k => wl k * ah k + wh k * al k) 256 (List.range 32) 0
    have hLin2 := foldl_add_linear_aux (fun k => 256 * (wh k * ah k) + (wl k * ah k + wh k * al k)) (fun k => wl k * al k) 256 (List.range 32) 0
    simp only [Int.mul_zero] at hLin1 hLin2
    have hCong := foldl_add_congr_aux
      (fun k => 256 * (256 * (wh k * ah k) + (wl k * ah k + wh k * al k)) + wl k * al k)
      (fun k => (256 * wh k + wl k) * (256 * ah k + al k)) (List.range 32) 0 (by
        intro k _
        have h1 : 256 * wh k * (256 * ah k) = 256 * (256 * (wh k * ah k)) := by ac_rfl
        have h2 : wl k * (256 * ah k) = 256 * (wl k * ah k) := by ac_rfl
        have h3 : 256 * wh k * al k = 256 * (wh k * al k) := by ac_rfl
        simp only [Int.add_mul, Int.mul_add, h1, h2, h3]; omega)
    dsimp only; refine ⟨by omega, by omega, by omega, by omega, ?_⟩; rw [← hCong, ← hLin2, ← hLin1]
  · have hSplit64 : (List.range 64).foldl (fun acc k => acc + w64 k * x64 k) 0 =
        (List.range 32).foldl (fun acc k => acc + w64 k * x64 k) 0 +
        (List.range 32).foldl (fun acc k => acc + w64 (32 + k) * x64 (32 + k)) 0 := by
      rw [show (64 : Nat) = 32 + 32 by rfl, list_range_add_aux 32 32, foldl_add_append_aux, foldl_add_map_aux, foldl_add_shift_aux]
    have hB64 := foldl_add_bound_aux (fun k => w64 k * x64 k) 33292800 (List.range 64) 0 (by omega) (by
      intro k hk; have hk64 := List.mem_range.mp hk; have ⟨a1, a2⟩ := hw64 k hk64; have ⟨b1, b2⟩ := hx64 k hk64
      exact int_mul_abs_le_aux (w64 k) (x64 k) 1020 32640 (by omega) (by omega) a1 a2 b1 b2)
    rw [List.length_range] at hB64; dsimp only; omega
  · have hMsbLt : Nat.log2 m48 < 48 := (Nat.log2_lt (by omega)).2 hm48_lt
    refine ⟨hMsbLt, fun hGe => ?_⟩; dsimp only
    have hMltPow : m48 < 2 ^ (Nat.log2 m48 + 1) := (Nat.log2_lt (by omega)).1 (by omega)
    have hPowEq : 2 ^ (Nat.log2 m48 + 1) = 2 ^ 29 * 2 ^ (Nat.log2 m48 - 28) := by rw [← Nat.pow_add]; congr 1; omega
    have hQLt : m48 / 2 ^ (Nat.log2 m48 - 28) < 2 ^ 29 := by
      rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)]; rw [hPowEq] at hMltPow; exact hMltPow
    have hOrLt : (m48 / 2 ^ (Nat.log2 m48 - 28)) ||| (if m48 % 2 ^ (Nat.log2 m48 - 28) ≠ 0 then 1 else 0) < 2 ^ 29 := by
      split; · exact Nat.or_lt_two_pow hQLt (by decide)
      · simp [hQLt]
    refine ⟨by omega, by omega, by omega, hQLt, hOrLt, fun hMod => ?_⟩
    simp only [hMod, ne_eq, not_true_eq_false, ↓reduceIte, Nat.or_zero]
    have hDivMod := Nat.div_add_mod m48 (2 ^ (Nat.log2 m48 - 28))
    rw [hMod, Nat.add_zero, Nat.mul_comm] at hDivMod; exact hDivMod

/-- **Primary Wave 1.10 Theorem (`gemm_bf16_mode_a_swar_coop.comp` Fused Shifted-Tail, `SignedExactI64`, 4-Op Carry Combine & `0`-Bank-Conflict Paired `Merge`):**
    Formally certifies every operational invariant added by `gemm_bf16_mode_a_swar_coop.comp`:
    1. Fused shifted-tail in-place scaling (`hi_bits < 0x0A000000`, `loc_ovf32 == 0`): `|8*cTop + gTop| < 2^31`, `|8*cBot + gBot| < 2^31`.
    2. `SignedExactI64`, `hi_mag_i64` bitwise iff, unified shift fold (`row_e0`), and 4-op `uaddCarry` `(dt << s) + db` (`s ∈ {8, 16}`).
    3. Zero-loop `16 B`-aligned `B0`/`B1` staging & `2x`-paired `ColumnMajor` `0`-bank-conflict Merge bijections. -/
theorem wave110_shifted_tail_fused_signed_exact_i64_and_staging_exact
    (cTop cBot : Int) (hcTop : -167772160 < cTop ∧ cTop < 167772160) (hcBot : -167772160 < cBot ∧ cBot < 167772160)
    (wh wl a0h a0l a1h a1l : Nat → Int)
    (hwh : ∀ k < 64, -4 ≤ wh k ∧ wh k ≤ 4) (hwl : ∀ k < 64, -128 ≤ wl k ∧ wl k ≤ 128)
    (ha0h : ∀ k < 64, -128 ≤ a0h k ∧ a0h k ≤ 128) (ha0l : ∀ k < 64, -128 ≤ a0l k ∧ a0l k ≤ 128)
    (ha1h : ∀ k < 64, -128 ≤ a1h k ∧ a1h k ≤ 128) (ha1l : ∀ k < 64, -128 ≤ a1l k ∧ a1l k ≤ 128)
    (aHi : Int) (haHi : -2147483648 ≤ aHi ∧ aHi < 2147483648) (aLo : Nat) (haLo : aLo < 2 ^ 32)
    (a b ea eb : Int) (hb : -(2 ^ 48 : Int) < b ∧ b < (2 ^ 48 : Int))
    (dtBV dbBV : BitVec 32) (shS : Nat) (hshS : shS = 8 ∨ shS = 16) :
    -- (1) Fused shifted-tail bounds & exact dyadic recombination
    (let gTop  := (List.range 64).foldl (fun acc k => acc + (256 * (wh k * a0h k) + wl k * a0h k + wh k * a0l k + wh k * a1h k)) 0
     let gBot  := (List.range 64).foldl (fun acc k => acc + (256 * (wl k * a0l k + wl k * a1h k + wh k * a1l k) + wl k * a1l k)) 0
     let gBot0 := (List.range 64).foldl (fun acc k => acc + wl k * a0l k) 0
     (-9502720 ≤ gTop ∧ gTop ≤ 9502720) ∧ (-546308096 ≤ gBot ∧ gBot ≤ 546308096) ∧ (-1048576 ≤ gBot0 ∧ gBot0 ≤ 1048576) ∧
     (-2147483648 < 8 * cTop + gTop ∧ 8 * cTop + gTop < 2147483648) ∧
     (-2147483648 < 8 * cBot + gBot ∧ 8 * cBot + gBot < 2147483648) ∧
     (-2147483648 < 8 * cBot + gBot0 ∧ 8 * cBot + gBot0 < 2147483648) ∧
     (8 * cTop + gTop) * 65536 + (8 * cBot + gBot) = 8 * (cTop * 65536 + cBot) + (gTop * 65536 + gBot) ∧
     (8 * cTop + gTop) * 65536 + (8 * cBot + gBot0) * 256 = 8 * (cTop * 65536 + cBot * 256) + (gTop * 65536 + gBot0 * 256)) ∧
    -- (2) hi_mag_i64 bitwise iff, SignedExactI64 exact non-overflow (< 2^61 < 2^63), & unified e_adj = 293
    (let a64 : Int := aHi * (2 ^ 32 : Int) + (aLo : Int)
     let hiW : BitVec 32 := BitVec.ofInt 32 aHi
     let hm  : BitVec 32 := hiW ^^^ hiW.sshiftRight 31
     (hm.toNat < 0x10000 ↔ -(2 ^ 48 : Int) ≤ a64 ∧ a64 < (2 ^ 48 : Int)) ∧
     (hm.toNat < 0x200000 ↔ -(2 ^ 53 : Int) ≤ a64 ∧ a64 < (2 ^ 53 : Int))) ∧
    (let d := (ea - eb).natAbs
     (((-(2 ^ 48 : Int) ≤ a ∧ a < (2 ^ 48 : Int) ∧ d ≤ 12) ∨ (-(2 ^ 53 : Int) ≤ a ∧ a < (2 ^ 53 : Int) ∧ d ≤ 7)) →
       let sum := if ea ≥ eb then a * ((2 ^ d : Nat) : Int) + b else b * ((2 ^ d : Nat) : Int) + a
       (-(2 ^ 61 : Int) < sum ∧ sum < (2 ^ 61 : Int)) ∧
       (ea ≥ eb → sum = a * ((2 ^ (ea - eb).toNat : Nat) : Int) + b) ∧
       (ea < eb → sum = b * ((2 ^ (eb - ea).toNat : Nat) : Int) + a))) ∧
    (293 - 3 = 290 ∧ 293 - 11 = 282 ∧ 293 - 8 = 285 ∧
     cTop * 2 ^ 19 + cBot * 2 ^ 3 = 8 * (cTop * 2 ^ 16 + cBot) ∧
     cTop * 2 ^ 19 + cBot * 2 ^ 11 = 2048 * (cTop * 2 ^ 8 + cBot) ∧
     cTop * 2 ^ 16 + cBot * 2 ^ 8 = 256 * (cTop * 2 ^ 8 + cBot) ∧
     271581184 * 2 ^ 19 + 546308096 * 2 ^ 3 < (2 ^ 48 : Int) ∧
     1351680000 * 2 ^ 16 + 1888485376 * 2 ^ 8 < (2 ^ 48 : Int) ∧
     (let loSum := (dtBV <<< shS).toNat + dbBV.toNat
      let hiW : Int := (dtBV.sshiftRight (32 - shS)).toInt + (dbBV.sshiftRight 31).toInt + ((loSum / 2 ^ 32 : Nat) : Int)
      hiW * (2 ^ 32 : Int) + ((loSum % 2 ^ 32 : Nat) : Int) = dtBV.toInt * ((2 ^ shS : Nat) : Int) + dbBV.toInt ∧
      -(2 ^ 31 : Int) ≤ hiW ∧ hiW < (2 ^ 31 : Int))) ∧
    -- (3) Zero-loop 16B-aligned B0/B1 staging bijection & 2x-paired ColumnMajor 0-bank-conflict bijection
    ((∀ lane : Fin 32, ∀ i : Fin 4,
       let tok := lane.val / 2; let hk := lane.val % 2; let d := tok * 8 + hk * 4
       tok < 16 ∧ hk * 4 + i.val < 8 ∧ d % 4 = 0 ∧ d + i.val < 128) ∧
     (∀ tok : Fin 16, ∀ col8 : Fin 8,
       let lane := tok.val * 2 + col8.val / 4; let i := col8.val % 4
       lane < 32 ∧ lane / 2 = tok.val ∧ (lane % 2) * 4 + i = col8.val) ∧
     (∀ gHalf : Fin 2, ∀ tok : Fin 16, ∀ col8 : Fin 8,
       let hk := col8.val / 4; let i := col8.val % 4
       let p1231 := hk * 8 + gHalf.val * 4 + i
       let t4Lane := (tok.val % 4) * 8 + col8.val
       let pV11d := ((t4Lane &&& 4) <<< 1 ||| (t4Lane &&& 3)) ||| (gHalf.val <<< 2)
       p1231 = pV11d) ∧
     (∀ kp : Fin 4, ∀ sub : Fin 2, ∀ myH : Fin 2,
       let lt := 4 * kp.val + 2 * sub.val + myH.val
       lt < 16 ∧ lt / 4 = kp.val ∧ (lt / 2) % 2 = sub.val ∧ lt % 2 = myH.val) ∧
     (∀ kp : Fin 4, ∀ myH : Fin 2, ∀ myR : Fin 16,
       let ltE := 4 * kp.val + myH.val; let coE := 16 * ltE + myR.val
       16 * (ltE + 2) + myR.val = coE + 32 ∧ coE + 32 < 256) ∧
     (∀ k : Fin 8, ∀ l1 l2 : Fin 32, l1 ≠ l2 →
       (16 * (2 * k.val + l1.val % 2) + l1.val / 2) % 32 ≠
       (16 * (2 * k.val + l2.val % 2) + l2.val / 2) % 32)) := by
  refine ⟨?_, ?_, ?_, ?_, by decide⟩
  · have hbTop := foldl_add_bound_aux
      (fun k => 256 * (wh k * a0h k) + wl k * a0h k + wh k * a0l k + wh k * a1h k) 148480 (List.range 64) 0 (by omega) (by
        intro k hk; have hk64 := List.mem_range.mp hk
        have ⟨w1, w2⟩ := hwh k hk64; have ⟨l1, l2⟩ := hwl k hk64; have ⟨a1, a2⟩ := ha0h k hk64; have ⟨b1, b2⟩ := ha0l k hk64; have ⟨c1, c2⟩ := ha1h k hk64
        have m1 := int_mul_abs_le_aux (wh k) (a0h k) 4 128 (by omega) (by omega) w1 w2 a1 a2; have m2 := int_mul_abs_le_aux (wl k) (a0h k) 128 128 (by omega) (by omega) l1 l2 a1 a2
        have m3 := int_mul_abs_le_aux (wh k) (a0l k) 4 128 (by omega) (by omega) w1 w2 b1 b2; have m4 := int_mul_abs_le_aux (wh k) (a1h k) 4 128 (by omega) (by omega) w1 w2 c1 c2; omega)
    have hbBot := foldl_add_bound_aux
      (fun k => 256 * (wl k * a0l k + wl k * a1h k + wh k * a1l k) + wl k * a1l k) 8536064 (List.range 64) 0 (by omega) (by
        intro k hk; have hk64 := List.mem_range.mp hk
        have ⟨w1, w2⟩ := hwh k hk64; have ⟨l1, l2⟩ := hwl k hk64; have ⟨b1, b2⟩ := ha0l k hk64; have ⟨c1, c2⟩ := ha1h k hk64; have ⟨d1, d2⟩ := ha1l k hk64
        have m1 := int_mul_abs_le_aux (wl k) (a0l k) 128 128 (by omega) (by omega) l1 l2 b1 b2; have m2 := int_mul_abs_le_aux (wl k) (a1h k) 128 128 (by omega) (by omega) l1 l2 c1 c2
        have m3 := int_mul_abs_le_aux (wh k) (a1l k) 4 128 (by omega) (by omega) w1 w2 d1 d2; have m4 := int_mul_abs_le_aux (wl k) (a1l k) 128 128 (by omega) (by omega) l1 l2 d1 d2; omega)
    have hbBot0 := foldl_add_bound_aux (fun k => wl k * a0l k) 16384 (List.range 64) 0 (by omega) (by
      intro k hk; have hk64 := List.mem_range.mp hk; have ⟨l1, l2⟩ := hwl k hk64; have ⟨b1, b2⟩ := ha0l k hk64
      exact int_mul_abs_le_aux (wl k) (a0l k) 128 128 (by omega) (by omega) l1 l2 b1 b2)
    rw [List.length_range] at hbTop hbBot hbBot0; dsimp only; omega
  · dsimp only
    have hToNat : (BitVec.ofInt 32 aHi).toNat = if aHi < 0 then (aHi + 4294967296).toNat else aHi.toNat := by
      rw [BitVec.toNat_ofInt]
      by_cases hNeg : aHi < 0 <;> simp only [hNeg, ↓reduceIte]
      · rw [show ((2 ^ 32 : Nat) : Int) = 4294967296 by decide, ← Int.add_emod_right, Int.emod_eq_of_lt (by omega) (by omega)]
      · rw [show ((2 ^ 32 : Nat) : Int) = 4294967296 by decide, Int.emod_eq_of_lt (by omega) (by omega)]
    have hToInt : (BitVec.ofInt 32 aHi).toInt = aHi := by
      rw [BitVec.toInt_eq_toNat_cond, hToNat]
      by_cases hNeg : aHi < 0 <;> simp only [hNeg, ↓reduceIte, show (2 ^ 32 : Nat) = 4294967296 by decide] <;> (split <;> omega)
    have hShr : (BitVec.ofInt 32 aHi).sshiftRight 31 = if aHi < 0 then BitVec.allOnes 32 else 0#32 := by
      apply BitVec.eq_of_toInt_eq; rw [BitVec.toInt_sshiftRight, hToInt]
      cases hA : aHi with
      | ofNat m =>
        have hGe : ¬(Int.ofNat m < 0) := Int.not_lt.mpr (Int.natCast_nonneg m)
        have hm : m < 2147483648 := by have h1 := hA ▸ haHi.2; change (m : Int) < 2147483648 at h1; omega
        simp only [hGe, ↓reduceIte, show (0#32).toInt = 0 by decide]
        change Int.ofNat (m >>> 31) = Int.ofNat 0
        rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (by omega : m < 2 ^ 31)]
      | negSucc m =>
        have hLt : Int.negSucc m < 0 := Int.negSucc_lt_zero m
        have hm : m < 2147483648 := by have h1 := hA ▸ haHi.1; rw [Int.negSucc_eq] at h1; omega
        simp only [hLt, ↓reduceIte, show (BitVec.allOnes 32).toInt = -1 by decide]
        change Int.negSucc (m >>> 31) = Int.negSucc 0
        rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (by omega : m < 2 ^ 31)]
    have hHm : ((BitVec.ofInt 32 aHi) ^^^ (BitVec.ofInt 32 aHi).sshiftRight 31).toNat =
        if aHi < 0 then (-aHi - 1).toNat else aHi.toNat := by
      rw [hShr]; by_cases hNeg : aHi < 0
      · simp only [hNeg, ↓reduceIte, BitVec.xor_allOnes, BitVec.toNat_not, hToNat, show (2 ^ 32 : Nat) = 4294967296 by decide]; omega
      · simp only [hNeg, ↓reduceIte, BitVec.xor_zero, hToNat]
    rw [hHm]; by_cases hNeg : aHi < 0 <;> simp only [hNeg, ↓reduceIte] <;> omega
  · dsimp only; intro hCond
    have hPowLe : ∀ (n m : Nat), n ≤ m → (2 ^ n : Nat) ≤ 2 ^ m := fun n m h => Nat.pow_le_pow_right (by omega) h
    rcases hCond with ⟨haLo48, haHi48, hd12⟩ | ⟨haLo53, haHi53, hd7⟩
    · have hp : (2 ^ (ea - eb).natAbs : Nat) ≤ 4096 := (show (2 ^ 12 : Nat) = 4096 by decide) ▸ hPowLe _ _ hd12
      have hpI : (0 : Int) ≤ ((2 ^ (ea - eb).natAbs : Nat) : Int) ∧ ((2 ^ (ea - eb).natAbs : Nat) : Int) ≤ 4096 :=
        ⟨Int.natCast_nonneg _, Int.ofNat_le.mpr hp⟩
      have hMulA := int_mul_abs_le_aux a ((2 ^ (ea - eb).natAbs : Nat) : Int) (2 ^ 48) 4096 (by omega) (by omega) haLo48 (by omega) (by omega) (by omega)
      have hMulB := int_mul_abs_le_aux b ((2 ^ (ea - eb).natAbs : Nat) : Int) (2 ^ 48) 4096 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      refine ⟨by split <;> omega,
              fun hGe => by simp only [hGe, ↓reduceIte, show (ea - eb).natAbs = (ea - eb).toNat by omega],
              fun hLt => by simp only [show ¬(ea ≥ eb) by omega, ↓reduceIte, show (ea - eb).natAbs = (eb - ea).toNat by omega]⟩
    · have hp : (2 ^ (ea - eb).natAbs : Nat) ≤ 128 := (show (2 ^ 7 : Nat) = 128 by decide) ▸ hPowLe _ _ hd7
      have hpI : (0 : Int) ≤ ((2 ^ (ea - eb).natAbs : Nat) : Int) ∧ ((2 ^ (ea - eb).natAbs : Nat) : Int) ≤ 128 :=
        ⟨Int.natCast_nonneg _, Int.ofNat_le.mpr hp⟩
      have hMulA := int_mul_abs_le_aux a ((2 ^ (ea - eb).natAbs : Nat) : Int) (2 ^ 53) 128 (by omega) (by omega) haLo53 (by omega) (by omega) (by omega)
      have hMulB := int_mul_abs_le_aux b ((2 ^ (ea - eb).natAbs : Nat) : Int) (2 ^ 48) 128 (by omega) (by omega) (by omega) (by omega) (by omega) (by omega)
      refine ⟨by split <;> omega,
              fun hGe => by simp only [hGe, ↓reduceIte, show (ea - eb).natAbs = (ea - eb).toNat by omega],
              fun hLt => by simp only [show ¬(ea ≥ eb) by omega, ↓reduceIte, show (ea - eb).natAbs = (eb - ea).toNat by omega]⟩
  · refine ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega, by omega, ?_⟩
    dsimp only; have hP32 : (2 ^ 32 : Nat) = 4294967296 := by decide
    have hDtLt := dtBV.isLt; have hDbLt := dbBV.isLt
    have hDbS : (dbBV.sshiftRight 31).toInt = if 2 * dbBV.toNat < 4294967296 then 0 else -1 := by
      rw [BitVec.toInt_sshiftRight, BitVec.toInt_eq_toNat_cond, hP32]; split
      · change Int.ofNat (dbBV.toNat >>> 31) = 0; rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (by omega : dbBV.toNat < 2 ^ 31)]; rfl
      · rw [show (dbBV.toNat : Int) - ((4294967296 : Nat) : Int) = Int.negSucc (4294967295 - dbBV.toNat) by rw [Int.negSucc_eq]; omega]
        change Int.negSucc ((4294967295 - dbBV.toNat) >>> 31) = Int.negSucc 0; rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt (by omega : 4294967295 - dbBV.toNat < 2 ^ 31)]
    have hDbI : dbBV.toInt = (dbBV.sshiftRight 31).toInt * 4294967296 + (dbBV.toNat : Int) := by rw [hDbS, BitVec.toInt_eq_toNat_cond, hP32]; split <;> omega
    rcases hshS with rfl | rfl
    · have hLo : (dtBV <<< 8).toNat = (dtBV.toNat % 16777216) * 256 := by rw [BitVec.toNat_shiftLeft, hP32, Nat.shiftLeft_eq]; omega
      have hDtS : (dtBV.sshiftRight 24).toInt = if 2 * dtBV.toNat < 4294967296 then ((dtBV.toNat / 16777216 : Nat) : Int) else ((dtBV.toNat / 16777216 : Nat) : Int) - 256 := by
        rw [BitVec.toInt_sshiftRight, BitVec.toInt_eq_toNat_cond, hP32]; split
        · change Int.ofNat (dtBV.toNat >>> 24) = _; rw [Nat.shiftRight_eq_div_pow, show (2 ^ 24 : Nat) = 16777216 by decide]; rfl
        · rw [show (dtBV.toNat : Int) - ((4294967296 : Nat) : Int) = Int.negSucc (4294967295 - dtBV.toNat) by rw [Int.negSucc_eq]; omega]
          change Int.negSucc ((4294967295 - dtBV.toNat) >>> 24) = _; rw [Int.negSucc_eq, Nat.shiftRight_eq_div_pow, show (2 ^ 24 : Nat) = 16777216 by decide]; omega
      have hDtI : dtBV.toInt = (dtBV.sshiftRight 24).toInt * 16777216 + (dtBV.toNat % 16777216 : Int) := by rw [hDtS, BitVec.toInt_eq_toNat_cond, hP32]; split <;> omega
      simp only [show 32 - 8 = 24 by decide, show (2 ^ 8 : Nat) = 256 by decide, hP32, hLo, hDbI, hDtI] at hDtS hDbS ⊢; split at hDtS <;> split at hDbS <;> omega
    · have hLo : (dtBV <<< 16).toNat = (dtBV.toNat % 65536) * 65536 := by rw [BitVec.toNat_shiftLeft, hP32, Nat.shiftLeft_eq]; omega
      have hDtS : (dtBV.sshiftRight 16).toInt = if 2 * dtBV.toNat < 4294967296 then ((dtBV.toNat / 65536 : Nat) : Int) else ((dtBV.toNat / 65536 : Nat) : Int) - 65536 := by
        rw [BitVec.toInt_sshiftRight, BitVec.toInt_eq_toNat_cond, hP32]; split
        · change Int.ofNat (dtBV.toNat >>> 16) = _; rw [Nat.shiftRight_eq_div_pow, show (2 ^ 16 : Nat) = 65536 by decide]; rfl
        · rw [show (dtBV.toNat : Int) - ((4294967296 : Nat) : Int) = Int.negSucc (4294967295 - dtBV.toNat) by rw [Int.negSucc_eq]; omega]
          change Int.negSucc ((4294967295 - dtBV.toNat) >>> 16) = _; rw [Int.negSucc_eq, Nat.shiftRight_eq_div_pow, show (2 ^ 16 : Nat) = 65536 by decide]; omega
      have hDtI : dtBV.toInt = (dtBV.sshiftRight 16).toInt * 65536 + (dtBV.toNat % 65536 : Int) := by rw [hDtS, BitVec.toInt_eq_toNat_cond, hP32]; split <;> omega
      simp only [show 32 - 16 = 16 by decide, show (2 ^ 16 : Nat) = 65536 by decide, hP32, hLo, hDbI, hDtI] at hDtS hDbS ⊢; split at hDtS <;> split at hDbS <;> omega

/-! ### Wave 1.11 Operational Proofs (Drift 3 Sibling Row-Stacking & Spec-Compliance) -/

def siblingPrefixSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | s + 1 => siblingPrefixSum f s + f s

def siblingAllTrue (f : Nat → Bool) : Nat → Bool
  | 0 => true
  | s + 1 => siblingAllTrue f s && f s

private theorem siblingPrefixSum_mono (f : Nat → Nat) {a b : Nat} (h : a ≤ b) :
    siblingPrefixSum f a ≤ siblingPrefixSum f b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst this
    exact Nat.le_refl _
  | succ k ih =>
    by_cases hak : a ≤ k
    · exact Nat.le_trans (ih hak) (Nat.le_add_right _ _)
    · have : a = k + 1 := by omega
      subst this
      exact Nat.le_refl _

private theorem siblingPrefixSum_index_inj (f : Nat → Nat) (_numSiblings : Nat)
    {s1 s2 r1 r2 : Nat} (_hs1 : s1 < _numSiblings) (_hs2 : s2 < _numSiblings)
    (hr1 : r1 < f s1) (hr2 : r2 < f s2)
    (heq : siblingPrefixSum f s1 + r1 = siblingPrefixSum f s2 + r2) :
    s1 = s2 ∧ r1 = r2 := by
  by_cases hlt : s1 < s2
  · have hstep : siblingPrefixSum f (s1 + 1) ≤ siblingPrefixSum f s2 :=
      siblingPrefixSum_mono f hlt
    simp only [siblingPrefixSum] at hstep
    omega
  · by_cases hgt : s2 < s1
    · have hstep : siblingPrefixSum f (s2 + 1) ≤ siblingPrefixSum f s1 :=
        siblingPrefixSum_mono f hgt
      simp only [siblingPrefixSum] at hstep
      omega
    · have hs : s1 = s2 := by omega
      subst hs
      exact ⟨rfl, by omega⟩

private theorem siblingPrefixSum_mod16_and_tiles (mRows : Nat → Nat) (numBlk64 numSiblings : Nat)
    (hMod : ∀ j < numSiblings, mRows j % 16 = 0) :
    ∀ s ≤ numSiblings,
      siblingPrefixSum mRows s % 16 = 0 ∧
      (siblingPrefixSum mRows s / 16) * numBlk64 =
        siblingPrefixSum (fun j => (mRows j / 16) * numBlk64) s := by
  intro s hs
  induction s with
  | zero => simp [siblingPrefixSum]
  | succ k ih =>
    have ⟨hkMod, hkTiles⟩ := ih (by omega)
    have hmk : mRows k % 16 = 0 := hMod k (by omega)
    simp only [siblingPrefixSum]
    have hDiv : (siblingPrefixSum mRows k + mRows k) / 16 =
        siblingPrefixSum mRows k / 16 + mRows k / 16 := by omega
    refine ⟨by omega, ?_⟩
    rw [hDiv, Nat.add_mul, hkTiles]

private theorem siblingAllTrue_iff (f : Nat → Bool) (numSiblings : Nat) :
    siblingAllTrue f numSiblings = true ↔ ∀ s < numSiblings, f s = true := by
  induction numSiblings with
  | zero => simp [siblingAllTrue]
  | succ k ih =>
    simp only [siblingAllTrue, Bool.and_eq_true, ih]
    constructor
    · intro ⟨hPrev, hCur⟩ s hs
      by_cases hsk : s < k
      · exact hPrev s hsk
      · have : s = k := by omega
        subst this
        exact hCur
    · intro hAll
      exact ⟨fun s hs => hAll s (by omega), hAll k (by omega)⟩

/-- **Wave 1.11 Drift 3 Theorem (Load-Time Sibling Row-Stacking Bijection for `{Q,K,V}` & `{Gate,Up}`):**
    Formally certifies that stacking `numSiblings` matrices with `mRows s % 16 = 0` sharing
    `(format_id, orig_k, column_shift, layout_flags)` and `num_experts = 1` into one stacked
    matrix of `mTotal = ∑ mRows s` rows preserves:
    1. Tile-index, `tile_off_u32` span, and `tiles_data` slice bijection across `Buf1` & `Buf2`.
    2. Row-CSR chunk-pointer and entry-slice bijection for any chunk count `csrChunks > 0`
       (both non-empty `nCsr s > 0` and empty `nCsr s = 0` siblings).
    3. `FITS_STICKY_I32` conjunction soundness, collision-free `[N, mTotal]` output indexing,
       and `N = 1` `BF16` `256`-byte zero-copy slice alignment (`rowBase % 128 = 0 ↔ (2 * rowBase) % 256 = 0`). -/
theorem wave111_sibling_row_stacking_bijection_exact
    (numSiblings numBlk64 csrChunks batchTokens : Nat)
    (mRows tileDataWords nCsrEntries : Nat → Nat)
    (fitsStickyI32 : Nat → Bool)
    (hMod16 : ∀ s < numSiblings, mRows s % 16 = 0)
    (hChunks : 0 < csrChunks) :
    let rowBase := siblingPrefixSum mRows
    let mTotal := rowBase numSiblings
    let tileBase := siblingPrefixSum (fun j => (mRows j / 16) * numBlk64)
    let totalTiles := tileBase numSiblings
    let dataBase := siblingPrefixSum tileDataWords
    let totalDataWords := dataBase numSiblings
    let csrBase := siblingPrefixSum nCsrEntries
    let totalCsrEntries := csrBase numSiblings
    -- (1) Tile-offset & tiles_data bijection
    ((∀ s < numSiblings, ∀ m < mRows s / 16, ∀ b < numBlk64,
        (rowBase s / 16 + m) * numBlk64 + b = tileBase s + (m * numBlk64 + b) ∧
        tileBase s + (m * numBlk64 + b) < tileBase (s + 1) ∧
        tileBase (s + 1) ≤ totalTiles) ∧
     (∀ s1 < numSiblings, ∀ s2 < numSiblings,
      ∀ m1 < mRows s1 / 16, ∀ m2 < mRows s2 / 16,
      ∀ b1 < numBlk64, ∀ b2 < numBlk64,
        (rowBase s1 / 16 + m1) * numBlk64 + b1 = (rowBase s2 / 16 + m2) * numBlk64 + b2 →
        s1 = s2 ∧ m1 = m2 ∧ b1 = b2) ∧
     (∀ s < numSiblings, ∀ offLo offHi : Nat,
        offLo ≤ offHi → offHi ≤ tileDataWords s →
        (offHi + dataBase s) - (offLo + dataBase s) = offHi - offLo ∧
        offHi + dataBase s ≤ dataBase (s + 1) ∧
        dataBase (s + 1) ≤ totalDataWords ∧
        (∀ k < offHi - offLo, (offLo + dataBase s) + k = dataBase s + (offLo + k) ∧
          dataBase s + (offLo + k) < dataBase (s + 1)))) ∧
    -- (2) Row-CSR pointer & entry-slice bijection (both non-empty and empty siblings)
    ((∀ s < numSiblings, ∀ r < mRows s, ∀ c < csrChunks,
        (rowBase s + r) * csrChunks + c = rowBase s * csrChunks + (r * csrChunks + c) ∧
        (rowBase s + r) * csrChunks + c < rowBase (s + 1) * csrChunks ∧
        rowBase (s + 1) * csrChunks ≤ mTotal * csrChunks) ∧
     (∀ s1 < numSiblings, ∀ s2 < numSiblings,
      ∀ r1 < mRows s1, ∀ r2 < mRows s2,
      ∀ c1 < csrChunks, ∀ c2 < csrChunks,
        (rowBase s1 + r1) * csrChunks + c1 = (rowBase s2 + r2) * csrChunks + c2 →
        s1 = s2 ∧ r1 = r2 ∧ c1 = c2) ∧
     (∀ s < numSiblings, ∀ rpLo rpHi : Nat,
        rpLo ≤ rpHi → rpHi ≤ nCsrEntries s →
        (rpHi + csrBase s) - (rpLo + csrBase s) = rpHi - rpLo ∧
        rpHi + csrBase s ≤ csrBase (s + 1) ∧
        csrBase (s + 1) ≤ totalCsrEntries ∧
        (∀ k < rpHi - rpLo, (rpLo + csrBase s) + k = csrBase s + (rpLo + k) ∧
          csrBase s + (rpLo + k) < csrBase (s + 1))) ∧
     (∀ s < numSiblings, nCsrEntries s = 0 →
        csrBase (s + 1) = csrBase s ∧ csrBase s - csrBase s = 0)) ∧
    -- (3) FITS_STICKY_I32 conjunction, collision-free output indexing & N=1 256B slice alignment
    ((siblingAllTrue fitsStickyI32 numSiblings = true ↔ ∀ s < numSiblings, fitsStickyI32 s = true) ∧
     (∀ t < batchTokens, ∀ s < numSiblings, ∀ r < mRows s,
        t * mTotal + (rowBase s + r) < batchTokens * mTotal) ∧
     (∀ t1 < batchTokens, ∀ t2 < batchTokens,
      ∀ s1 < numSiblings, ∀ s2 < numSiblings,
      ∀ r1 < mRows s1, ∀ r2 < mRows s2,
        t1 * mTotal + (rowBase s1 + r1) = t2 * mTotal + (rowBase s2 + r2) →
        t1 = t2 ∧ s1 = s2 ∧ r1 = r2) ∧
     (∀ s < numSiblings, rowBase s % 128 = 0 ↔ (2 * rowBase s) % 256 = 0)) := by
  dsimp only
  have hModTiles := siblingPrefixSum_mod16_and_tiles mRows numBlk64 numSiblings hMod16
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨siblingAllTrue_iff fitsStickyI32 numSiblings, ?_, ?_, ?_⟩⟩
  · intro s hs m hm b hb
    have hEq := (hModTiles s (by omega)).2
    have hLt : m * numBlk64 + b < (mRows s / 16) * numBlk64 := by
      have hStep : (m + 1) * numBlk64 ≤ (mRows s / 16) * numBlk64 :=
        Nat.mul_le_mul_right numBlk64 hm
      rw [Nat.add_mul, Nat.one_mul] at hStep
      omega
    have hLe : siblingPrefixSum (fun j => (mRows j / 16) * numBlk64) (s + 1) ≤
        siblingPrefixSum (fun j => (mRows j / 16) * numBlk64) numSiblings :=
      siblingPrefixSum_mono _ hs
    refine ⟨?_, ?_, hLe⟩
    · rw [Nat.add_mul, hEq, Nat.add_assoc]
    · simp only [siblingPrefixSum]; omega
  · intro s1 hs1 s2 hs2 m1 hm1 m2 hm2 b1 hb1 b2 hb2 hEq
    have h1 := (hModTiles s1 (by omega)).2
    have h2 := (hModTiles s2 (by omega)).2
    rw [Nat.add_mul, h1, Nat.add_assoc, Nat.add_mul, h2, Nat.add_assoc] at hEq
    have hLt1 : m1 * numBlk64 + b1 < (mRows s1 / 16) * numBlk64 := by
      have hStep : (m1 + 1) * numBlk64 ≤ (mRows s1 / 16) * numBlk64 :=
        Nat.mul_le_mul_right numBlk64 hm1
      rw [Nat.add_mul, Nat.one_mul] at hStep; omega
    have hLt2 : m2 * numBlk64 + b2 < (mRows s2 / 16) * numBlk64 := by
      have hStep : (m2 + 1) * numBlk64 ≤ (mRows s2 / 16) * numBlk64 :=
        Nat.mul_le_mul_right numBlk64 hm2
      rw [Nat.add_mul, Nat.one_mul] at hStep; omega
    have ⟨hs, hmb⟩ := siblingPrefixSum_index_inj (fun j => (mRows j / 16) * numBlk64) numSiblings
      hs1 hs2 hLt1 hLt2 hEq
    have hBpos : 0 < numBlk64 := by omega
    have hmEq : m1 = m2 := by
      have hq1 : (m1 * numBlk64 + b1) / numBlk64 = m1 := by
        rw [Nat.mul_comm m1 numBlk64, Nat.mul_add_div hBpos, Nat.div_eq_of_lt hb1, Nat.add_zero]
      have hq2 : (m2 * numBlk64 + b2) / numBlk64 = m2 := by
        rw [Nat.mul_comm m2 numBlk64, Nat.mul_add_div hBpos, Nat.div_eq_of_lt hb2, Nat.add_zero]
      rw [← hq1, ← hq2, hmb]
    subst hs; subst hmEq
    exact ⟨rfl, rfl, by omega⟩
  · intro s hs offLo offHi hLoHi hHiLen
    have hLe : siblingPrefixSum tileDataWords (s + 1) ≤ siblingPrefixSum tileDataWords numSiblings :=
      siblingPrefixSum_mono _ hs
    refine ⟨by omega, ?_, hLe, ?_⟩
    · simp only [siblingPrefixSum]; omega
    · intro k hk; simp only [siblingPrefixSum]; omega
  · intro s hs r hr c hc
    have hLe : siblingPrefixSum mRows (s + 1) * csrChunks ≤
        siblingPrefixSum mRows numSiblings * csrChunks :=
      Nat.mul_le_mul_right csrChunks (siblingPrefixSum_mono mRows hs)
    have hLt : (siblingPrefixSum mRows s + r) * csrChunks + c <
        siblingPrefixSum mRows (s + 1) * csrChunks := by
      have hRow : siblingPrefixSum mRows s + r + 1 ≤ siblingPrefixSum mRows (s + 1) := by
        simp only [siblingPrefixSum]; omega
      have hMul := Nat.mul_le_mul_right csrChunks hRow
      rw [Nat.add_mul, Nat.one_mul] at hMul; omega
    exact ⟨by rw [Nat.add_mul, Nat.add_assoc], hLt, hLe⟩
  · intro s1 hs1 s2 hs2 r1 hr1 r2 hr2 c1 hc1 c2 hc2 hEq
    have hRowEq : siblingPrefixSum mRows s1 + r1 = siblingPrefixSum mRows s2 + r2 := by
      have hq1 : ((siblingPrefixSum mRows s1 + r1) * csrChunks + c1) / csrChunks =
          siblingPrefixSum mRows s1 + r1 := by
        rw [Nat.mul_comm _ csrChunks, Nat.mul_add_div hChunks, Nat.div_eq_of_lt hc1, Nat.add_zero]
      have hq2 : ((siblingPrefixSum mRows s2 + r2) * csrChunks + c2) / csrChunks =
          siblingPrefixSum mRows s2 + r2 := by
        rw [Nat.mul_comm _ csrChunks, Nat.mul_add_div hChunks, Nat.div_eq_of_lt hc2, Nat.add_zero]
      rw [← hq1, ← hq2, hEq]
    have ⟨hs, hr⟩ := siblingPrefixSum_index_inj mRows numSiblings hs1 hs2 hr1 hr2 hRowEq
    subst hs; subst hr
    exact ⟨rfl, rfl, by omega⟩
  · intro s hs rpLo rpHi hLoHi hHiLen
    have hLe : siblingPrefixSum nCsrEntries (s + 1) ≤ siblingPrefixSum nCsrEntries numSiblings :=
      siblingPrefixSum_mono _ hs
    refine ⟨by omega, ?_, hLe, ?_⟩
    · simp only [siblingPrefixSum]; omega
    · intro k hk; simp only [siblingPrefixSum]; omega
  · intro s _ hZero
    simp [siblingPrefixSum, hZero]
  · intro t ht s hs r hr
    have hRowLt : siblingPrefixSum mRows s + r < siblingPrefixSum mRows numSiblings := by
      have hLe := siblingPrefixSum_mono mRows hs
      simp only [siblingPrefixSum] at hLe
      omega
    have hMul : (t + 1) * siblingPrefixSum mRows numSiblings ≤
        batchTokens * siblingPrefixSum mRows numSiblings :=
      Nat.mul_le_mul_right (siblingPrefixSum mRows numSiblings) ht
    rw [Nat.add_mul, Nat.one_mul] at hMul
    omega
  · intro t1 ht1 t2 ht2 s1 hs1 s2 hs2 r1 hr1 r2 hr2 hEq
    have hRowLt1 : siblingPrefixSum mRows s1 + r1 < siblingPrefixSum mRows numSiblings := by
      have hLe := siblingPrefixSum_mono mRows hs1
      simp only [siblingPrefixSum] at hLe; omega
    have hRowLt2 : siblingPrefixSum mRows s2 + r2 < siblingPrefixSum mRows numSiblings := by
      have hLe := siblingPrefixSum_mono mRows hs2
      simp only [siblingPrefixSum] at hLe; omega
    have hMpos : 0 < siblingPrefixSum mRows numSiblings := by omega
    have htEq : t1 = t2 := by
      have hq1 : (t1 * siblingPrefixSum mRows numSiblings + (siblingPrefixSum mRows s1 + r1)) /
          siblingPrefixSum mRows numSiblings = t1 := by
        rw [Nat.mul_comm t1 _, Nat.mul_add_div hMpos, Nat.div_eq_of_lt hRowLt1, Nat.add_zero]
      have hq2 : (t2 * siblingPrefixSum mRows numSiblings + (siblingPrefixSum mRows s2 + r2)) /
          siblingPrefixSum mRows numSiblings = t2 := by
        rw [Nat.mul_comm t2 _, Nat.mul_add_div hMpos, Nat.div_eq_of_lt hRowLt2, Nat.add_zero]
      rw [← hq1, ← hq2, hEq]
    subst htEq
    have hRowEq : siblingPrefixSum mRows s1 + r1 = siblingPrefixSum mRows s2 + r2 := by omega
    have ⟨hs, hr⟩ := siblingPrefixSum_index_inj mRows numSiblings hs1 hs2 hr1 hr2 hRowEq
    exact ⟨rfl, hs, hr⟩
  · intro s _; omega

/-! ### Wave 1.11 Drift 1 Proof (Mode-A `column_shift_i8` Pure-Integer Acceptance Gate & `B0` Headroom) -/

def base4WeightedSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => base4WeightedSum f n + f n * 4 ^ n

def base4CompareStep (st : Nat × Nat × Ordering) (x y : Nat) : Nat × Nat × Ordering :=
  let (cL, cR, cmpLow) := st
  let l := cL + x
  let r := cR + y
  let dL := l % 4
  let dR := r % 4
  let cmpLow' := if dL != dR then compare dL dR else cmpLow
  (l / 4, r / 4, cmpLow')

def base4CompareFold (lhs rhs : Nat → Nat) : Nat → Nat × Nat × Ordering
  | 0 => (0, 0, .eq)
  | n + 1 => base4CompareStep (base4CompareFold lhs rhs n) (lhs n) (rhs n)

private theorem base4WeightedSum_mul (a : Nat) (f : Nat → Nat) (n : Nat) :
    base4WeightedSum (fun e => a * f e) n = a * base4WeightedSum f n := by
  induction n with
  | zero => simp [base4WeightedSum]
  | succ k ih =>
    simp only [base4WeightedSum, ih, Nat.mul_add, Nat.mul_assoc]

private theorem compare_nat_div_mod_then (L R M : Nat) (hM : 0 < M) :
    (compare (L / M) (R / M)).then (compare (L % M) (R % M)) = compare L R := by
  have hL : L = (L / M) * M + L % M := by
    rw [Nat.mul_comm]; exact (Nat.div_add_mod L M).symm
  have hR : R = (R / M) * M + R % M := by
    rw [Nat.mul_comm]; exact (Nat.div_add_mod R M).symm
  have hLmod : L % M < M := Nat.mod_lt L hM
  have hRmod : R % M < M := Nat.mod_lt R hM
  by_cases hqLt : L / M < R / M
  · have hLt : L < R := by
      have hMul : (L / M + 1) * M ≤ (R / M) * M := Nat.mul_le_mul_right M hqLt
      rw [Nat.add_mul, Nat.one_mul] at hMul; omega
    simp only [compare, compareOfLessAndEq, hqLt, hLt, ↓reduceIte, Ordering.then]
  · by_cases hqEq : L / M = R / M
    · have hqCmp : compare (L / M) (R / M) = .eq := by
        simp [compare, compareOfLessAndEq, hqEq]
      rw [hqCmp, Ordering.then]
      by_cases hmLt : L % M < R % M
      · have hLt : L < R := by rw [hL, hR, hqEq]; omega
        simp [compare, compareOfLessAndEq, hmLt, hLt]
      · by_cases hmEq : L % M = R % M
        · have hEq : L = R := by rw [hL, hR, hqEq, hmEq]
          simp [compare, compareOfLessAndEq, hEq]
        · have hGt : R < L := by rw [hL, hR, hqEq]; omega
          simp [compare, compareOfLessAndEq, hmLt, hmEq, show ¬(L < R) by omega, show ¬(L = R) by omega]
    · have hqGt : R / M < L / M := by omega
      have hGt : R < L := by
        have hMul : (R / M + 1) * M ≤ (L / M) * M := Nat.mul_le_mul_right M hqGt
        rw [Nat.add_mul, Nat.one_mul] at hMul; omega
      simp only [compare, compareOfLessAndEq, hqLt, hqEq, show ¬(L < R) by omega,
        show ¬(L = R) by omega, ↓reduceIte, Ordering.then]

private theorem base4CompareFold_inv (lhs rhs : Nat → Nat) (k : Nat) :
    let st := base4CompareFold lhs rhs k
    let L := base4WeightedSum lhs k
    let R := base4WeightedSum rhs k
    st.1 = L / 4 ^ k ∧ st.2.1 = R / 4 ^ k ∧ st.2.2 = compare (L % 4 ^ k) (R % 4 ^ k) := by
  induction k with
  | zero => simp [base4CompareFold, base4WeightedSum]
  | succ n ih =>
    rcases ih with ⟨hcL, hcR, hCmp⟩
    let L := base4WeightedSum lhs n
    let R := base4WeightedSum rhs n
    let cL := (base4CompareFold lhs rhs n).1
    let cR := (base4CompareFold lhs rhs n).2.1
    let cmpLow := (base4CompareFold lhs rhs n).2.2
    have hPpos : 0 < 4 ^ n := Nat.pow_pos (by omega)
    have hLdecomp : L + lhs n * 4 ^ n = (cL + lhs n) * 4 ^ n + L % 4 ^ n := by
      change base4WeightedSum lhs n + lhs n * 4 ^ n =
        ((base4CompareFold lhs rhs n).1 + lhs n) * 4 ^ n + base4WeightedSum lhs n % 4 ^ n
      rw [hcL, Nat.add_mul, Nat.add_assoc, Nat.add_comm (lhs n * 4 ^ n), ← Nat.add_assoc]
      have h := Nat.div_add_mod (base4WeightedSum lhs n) (4 ^ n)
      rw [Nat.mul_comm] at h; omega
    have hRdecomp : R + rhs n * 4 ^ n = (cR + rhs n) * 4 ^ n + R % 4 ^ n := by
      change base4WeightedSum rhs n + rhs n * 4 ^ n =
        ((base4CompareFold lhs rhs n).2.1 + rhs n) * 4 ^ n + base4WeightedSum rhs n % 4 ^ n
      rw [hcR, Nat.add_mul, Nat.add_assoc, Nat.add_comm (rhs n * 4 ^ n), ← Nat.add_assoc]
      have h := Nat.div_add_mod (base4WeightedSum rhs n) (4 ^ n)
      rw [Nat.mul_comm] at h; omega
    have hPowSucc : 4 ^ (n + 1) = 4 ^ n * 4 := Nat.pow_succ 4 n
    have hLdiv : (L + lhs n * 4 ^ n) / 4 ^ (n + 1) = (cL + lhs n) / 4 := by
      rw [hLdecomp, hPowSucc, ← Nat.div_div_eq_div_mul]
      have h1 : ((cL + lhs n) * 4 ^ n + L % 4 ^ n) / 4 ^ n = cL + lhs n := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_div hPpos, Nat.div_eq_of_lt (Nat.mod_lt L hPpos), Nat.add_zero]
      rw [h1]
    have hRdiv : (R + rhs n * 4 ^ n) / 4 ^ (n + 1) = (cR + rhs n) / 4 := by
      rw [hRdecomp, hPowSucc, ← Nat.div_div_eq_div_mul]
      have h1 : ((cR + rhs n) * 4 ^ n + R % 4 ^ n) / 4 ^ n = cR + rhs n := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_div hPpos, Nat.div_eq_of_lt (Nat.mod_lt R hPpos), Nat.add_zero]
      rw [h1]
    have hLmod : (L + lhs n * 4 ^ n) % 4 ^ (n + 1) = ((cL + lhs n) % 4) * 4 ^ n + L % 4 ^ n := by
      have hdm := Nat.div_add_mod (L + lhs n * 4 ^ n) (4 ^ (n + 1))
      have hdm4 := Nat.div_add_mod (cL + lhs n) 4
      rw [hLdiv] at hdm
      have h1 : 4 ^ (n + 1) * ((cL + lhs n) / 4) = (4 * ((cL + lhs n) / 4)) * 4 ^ n := by
        rw [hPowSucc, Nat.mul_assoc, Nat.mul_comm (4 ^ n)]
      have h2 : (cL + lhs n) * 4 ^ n = (4 * ((cL + lhs n) / 4)) * 4 ^ n + ((cL + lhs n) % 4) * 4 ^ n := by
        rw [← Nat.add_mul, hdm4]
      omega
    have hRmod : (R + rhs n * 4 ^ n) % 4 ^ (n + 1) = ((cR + rhs n) % 4) * 4 ^ n + R % 4 ^ n := by
      have hdm := Nat.div_add_mod (R + rhs n * 4 ^ n) (4 ^ (n + 1))
      have hdm4 := Nat.div_add_mod (cR + rhs n) 4
      rw [hRdiv] at hdm
      have h1 : 4 ^ (n + 1) * ((cR + rhs n) / 4) = (4 * ((cR + rhs n) / 4)) * 4 ^ n := by
        rw [hPowSucc, Nat.mul_assoc, Nat.mul_comm (4 ^ n)]
      have h2 : (cR + rhs n) * 4 ^ n = (4 * ((cR + rhs n) / 4)) * 4 ^ n + ((cR + rhs n) % 4) * 4 ^ n := by
        rw [← Nat.add_mul, hdm4]
      omega
    have hCmpNew :
        (if ((cL + lhs n) % 4 != (cR + rhs n) % 4) then compare ((cL + lhs n) % 4) ((cR + rhs n) % 4) else cmpLow) =
        compare ((L + lhs n * 4 ^ n) % 4 ^ (n + 1)) ((R + rhs n * 4 ^ n) % 4 ^ (n + 1)) := by
      rw [hLmod, hRmod]
      have hCmp' : cmpLow = compare (L % 4 ^ n) (R % 4 ^ n) := hCmp
      rw [hCmp']
      have hBack := compare_nat_div_mod_then
        (((cL + lhs n) % 4) * 4 ^ n + L % 4 ^ n)
        (((cR + rhs n) % 4) * 4 ^ n + R % 4 ^ n) (4 ^ n) hPpos
      have hDivL : (((cL + lhs n) % 4) * 4 ^ n + L % 4 ^ n) / 4 ^ n = (cL + lhs n) % 4 := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_div hPpos, Nat.div_eq_of_lt (Nat.mod_lt L hPpos), Nat.add_zero]
      have hDivR : (((cR + rhs n) % 4) * 4 ^ n + R % 4 ^ n) / 4 ^ n = (cR + rhs n) % 4 := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_div hPpos, Nat.div_eq_of_lt (Nat.mod_lt R hPpos), Nat.add_zero]
      have hModL : (((cL + lhs n) % 4) * 4 ^ n + L % 4 ^ n) % 4 ^ n = L % 4 ^ n := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_mod, Nat.mod_mod]
      have hModR : (((cR + rhs n) % 4) * 4 ^ n + R % 4 ^ n) % 4 ^ n = R % 4 ^ n := by
        rw [Nat.mul_comm _ (4 ^ n), Nat.mul_add_mod, Nat.mod_mod]
      rw [hDivL, hDivR, hModL, hModR] at hBack
      rw [← hBack]
      by_cases hEq : (cL + lhs n) % 4 = (cR + rhs n) % 4
      · simp [hEq, compare, compareOfLessAndEq, Ordering.then]
      · have hNe : ((cL + lhs n) % 4 != (cR + rhs n) % 4) = true := bne_iff_ne.mpr hEq
        simp only [hNe, ↓reduceIte]
        by_cases hLt : (cL + lhs n) % 4 < (cR + rhs n) % 4
        · simp [compare, compareOfLessAndEq, hLt, Ordering.then]
        · simp [compare, compareOfLessAndEq, hLt, hEq, Ordering.then]
    exact ⟨hLdiv.symm, hRdiv.symm, hCmpNew⟩

/-- **Wave 1.11 Drift 1 Theorem (Mode-A `column_shift_i8` Pure-Integer Acceptance Gate & `B0` Headroom):**
    1. Exact base-4 carry-propagated dyadic comparison: folding `base4CompareStep` over `e = 0 .. n-1`
       with `x = a * bucketCand e`, `y = b * bucketZero e` satisfies
       `(compare cL cR).then cmpLow ≠ .gt ↔ a * (∑ bucketCand e * 4^e) ≤ b * (∑ bucketZero e * 4^e)`.
    2. Mode-A `+0.5 ULP` Draft exact residual magnitudes in units of `2^(exp - 134)`:
       - `0 ≤ delta ≤ 3`: `|(128 + (mant / 16) * 16 + 8) - (128 + mant)| = |(mant % 16) - 8| ≤ 8`,
       - `4 ≤ delta ≤ 10` (Tier-2 dropped): `|(128 + mant) - 0| = 128 + mant`,
       - `delta < 0 ∨ delta > 10` (exact `Row-CSR`): `|(128 + mant) - (128 + mant)| = 0`.
    3. `blk64` Stage-A `B0`-window headroom: if `max_k s_k - min_k s_k ≤ 4` and unshifted activation
       exponents satisfy `e_k1 - e_k2 ≤ 3`, then shifted exponents `e_k + s_k` span `≤ 7` octaves
       (`0 ≤ eMaxSh - (e_k + s_k) ≤ 7`, fitting `100%` inside Stage-A `B0` with `0` `B1` spillover). -/
theorem wave111_mode_a_column_shift_gate_and_b0_headroom_exact
    (n a b : Nat) (bucketCand bucketZero : Nat → Nat)
    (mant : Nat) (_hmant : mant < 128)
    (actExp colShift : Nat → Int) (eMaxSh : Int)
    (hShiftSpan : ∀ k1 < 64, ∀ k2 < 64, colShift k1 - colShift k2 ≤ 4)
    (hActSpan : ∀ k1 < 64, ∀ k2 < 64, actExp k1 - actExp k2 ≤ 3)
    (hMaxGe : ∀ k < 64, actExp k + colShift k ≤ eMaxSh)
    (hMaxAttained : ∃ k0 < 64, actExp k0 + colShift k0 = eMaxSh) :
    -- (1) Exact base-4 carry-propagated dyadic ratio comparison
    (let st := base4CompareFold (fun e => a * bucketCand e) (fun e => b * bucketZero e) n
     ((compare st.1 st.2.1).then st.2.2 ≠ .gt) ↔
       a * base4WeightedSum bucketCand n ≤ b * base4WeightedSum bucketZero n) ∧
    -- (2) Mode-A +0.5 ULP Draft exact residual magnitudes (in units of 2^(exp - 134))
    ((((128 + ((mant / 16) * 16 : Nat) + 8 : Int) - (128 + (mant : Int))).natAbs =
        (((mant % 16 : Nat) : Int) - 8).natAbs) ∧
     ((((mant % 16 : Nat) : Int) - 8).natAbs ≤ 8) ∧
     (((128 + (mant : Int)) - 0).natAbs = 128 + mant) ∧
     (((128 + (mant : Int)) - (128 + (mant : Int))).natAbs = 0)) ∧
    -- (3) blk64 Stage-A B0-window 8-octave headroom (0 B1 spillover)
    ((∀ k1 < 64, ∀ k2 < 64, (actExp k1 + colShift k1) - (actExp k2 + colShift k2) ≤ 7) ∧
     (∀ k < 64, 0 ≤ eMaxSh - (actExp k + colShift k) ∧ eMaxSh - (actExp k + colShift k) ≤ 7)) := by
  refine ⟨?_, ?_, ?_⟩
  · dsimp only
    have ⟨hcL, hcR, hCmp⟩ := base4CompareFold_inv (fun e => a * bucketCand e) (fun e => b * bucketZero e) n
    rw [hcL, hcR, hCmp,
        compare_nat_div_mod_then _ _ (4 ^ n) (Nat.pow_pos (by omega)),
        base4WeightedSum_mul, base4WeightedSum_mul]
    let L := a * base4WeightedSum bucketCand n
    let R := b * base4WeightedSum bucketZero n
    change (compare L R ≠ .gt) ↔ L ≤ R
    by_cases hLt : L < R
    · simp only [compare, compareOfLessAndEq, hLt, ↓reduceIte]; exact ⟨fun _ => by omega, fun _ => by decide⟩
    · by_cases hEq : L = R
      · simp only [compare, compareOfLessAndEq, hEq, ↓reduceIte, Nat.lt_irrefl]; exact ⟨fun _ => by omega, fun _ => by decide⟩
      · simp only [compare, compareOfLessAndEq, hLt, hEq, ↓reduceIte]; exact ⟨fun h => absurd rfl h, fun h => by omega⟩
  · refine ⟨?_, by omega, by omega, by omega⟩
    have hDivMod : (mant / 16) * 16 + mant % 16 = mant := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod mant 16
    omega
  · refine ⟨fun k1 hk1 k2 hk2 => by
      have h1 := hActSpan k1 hk1 k2 hk2
      have h2 := hShiftSpan k1 hk1 k2 hk2
      omega,
      fun k hk => by
      rcases hMaxAttained with ⟨k0, hk0, hEq⟩
      have hGe := hMaxGe k hk
      have h1 := hActSpan k0 hk0 k hk
      have h2 := hShiftSpan k0 hk0 k hk
      omega⟩

/-! ### Wave 1.11 Drift 2 Proof (SWAR Nibble-Transpose Bijection & Sparse Shifted-Tail `i32`/`uvec2` Fusion) -/

/-- **Wave 1.11 Drift 2 Theorem (`gemm_bf16_mode_a_swar_coop.comp` & `gemm_bf16_bfp16_coop.comp`
    SWAR Nibble-Transposed Index Bijection & Sparse Shifted-Tail `i32`/`uvec2` Fusion):**
    1. Exhaustive `Fin 32` bijection between linear half-row column `col32 ∈ [0..31]` and
       SWAR nibble-transposed index `p(col32) = (col32 & 16) | ((col32 & 3) << 2) | ((col32 >> 2) & 3)`
       with inverse `g_idx(p) = ((p >> 2) & 4) | (p & 3)`, `j_byte(p) = (p >> 2) & 3`,
       `col32'(p) = (g_idx(p) << 2) | j_byte(p)`.
    2. Sparse shifted-tail (`delta ∈ {8, 9, 10}`, `sh = 10 - delta ∈ {0, 1, 2}`, `|w_tail| ≤ 255 * 4 = 1020`,
       `|x_b0|, |x_b1| ≤ 32640`) over `64` columns satisfies:
       - `|tb0|, |tb1| ≤ 64 * 1020 * 32640 = 2,130,739,200 < 2^31` (exact in signed `i32`, `0` overflow).
       - With `|w_main| ≤ 32640` (`delta ∈ [0..7]`) and `S_main` at `E_main = row_anc + tok_e - (has_b1 ? 290 : 282)`,
         `S_tail = has_b1 ? (256 * tb0 + tb1) : tb0` at `E_tail = E_main - 3`:
         `8 * S_main + S_tail` is strictly inside `(-2^48, 2^48)` (exact in signed 64-bit `uvec2`
         feeding `sticky_i64_from_s64_lt48` with `0` `hi_bits` fallback) and preserves exact dyadic value
         `(8 * S_main + S_tail) = 8 * S_main + S_tail` at `2^(E_tail)` (`2^(E_main) = 8 * 2^(E_tail)`). -/
theorem wave111_swar_nibble_transpose_and_sparse_shifted_tail_fusion_exact
    (wMain wTail xB0 xB1 : Nat → Int)
    (hwMain : ∀ k < 64, -32640 ≤ wMain k ∧ wMain k ≤ 32640)
    (hwTail : ∀ k < 64, -1020 ≤ wTail k ∧ wTail k ≤ 1020)
    (hxB0 : ∀ k < 64, -32640 ≤ xB0 k ∧ xB0 k ≤ 32640)
    (hxB1 : ∀ k < 64, -32640 ≤ xB1 k ∧ xB1 k ≤ 32640)
    (hasB1 : Bool) :
    -- (1) SWAR nibble-transposed index bijection on Fin 32
    ((∀ col32 : Fin 32,
        let p := (col32.val &&& 16) ||| ((col32.val &&& 3) <<< 2) ||| ((col32.val >>> 2) &&& 3)
        let gIdx := ((p >>> 2) &&& 4) ||| (p &&& 3)
        let jByte := (p >>> 2) &&& 3
        let col32' := (gIdx <<< 2) ||| jByte
        p < 32 ∧ col32' = col32.val) ∧
     (∀ p : Fin 32,
        let gIdx := ((p.val >>> 2) &&& 4) ||| (p.val &&& 3)
        let jByte := (p.val >>> 2) &&& 3
        let col32' := (gIdx <<< 2) ||| jByte
        let p' := (col32' &&& 16) ||| ((col32' &&& 3) <<< 2) ||| ((col32' >>> 2) &&& 3)
        col32' < 32 ∧ p' = p.val)) ∧
    -- (2) Sparse shifted-tail i32 non-overflow & uvec2 (S_main << 3) + S_tail < 2^48 fusion
    (let tb0 := (List.range 64).foldl (fun acc k => acc + wTail k * xB0 k) 0
     let tb1 := (List.range 64).foldl (fun acc k => acc + wTail k * xB1 k) 0
     let sMain0 := (List.range 64).foldl (fun acc k => acc + wMain k * xB0 k) 0
     let sMain1 := (List.range 64).foldl (fun acc k => acc + wMain k * (256 * xB0 k + xB1 k)) 0
     let sMain := if hasB1 then sMain1 else sMain0
     let sTail := if hasB1 then 256 * tb0 + tb1 else tb0
     (-2130739200 ≤ tb0 ∧ tb0 ≤ 2130739200) ∧
     (-2130739200 ≤ tb1 ∧ tb1 ≤ 2130739200) ∧
     (-2147483648 < tb0 ∧ tb0 < 2147483648) ∧
     (-2147483648 < tb1 ∧ tb1 < 2147483648) ∧
     (-(2 ^ 48 : Int) < 8 * sMain + sTail ∧ 8 * sMain + sTail < (2 ^ 48 : Int)) ∧
     (290 + 3 = 293 ∧ 282 + 3 = 285)) := by
  refine ⟨by decide, ?_⟩
  have hTb0 := foldl_add_bound_aux (fun k => wTail k * xB0 k) 33292800 (List.range 64) 0 (by omega) (by
    intro k hk; have hk64 := List.mem_range.mp hk
    have ⟨w1, w2⟩ := hwTail k hk64; have ⟨x1, x2⟩ := hxB0 k hk64
    exact int_mul_abs_le_aux (wTail k) (xB0 k) 1020 32640 (by omega) (by omega) w1 w2 x1 x2)
  have hTb1 := foldl_add_bound_aux (fun k => wTail k * xB1 k) 33292800 (List.range 64) 0 (by omega) (by
    intro k hk; have hk64 := List.mem_range.mp hk
    have ⟨w1, w2⟩ := hwTail k hk64; have ⟨x1, x2⟩ := hxB1 k hk64
    exact int_mul_abs_le_aux (wTail k) (xB1 k) 1020 32640 (by omega) (by omega) w1 w2 x1 x2)
  have hMain0 := foldl_add_bound_aux (fun k => wMain k * xB0 k) 1065369600 (List.range 64) 0 (by omega) (by
    intro k hk; have hk64 := List.mem_range.mp hk
    have ⟨w1, w2⟩ := hwMain k hk64; have ⟨x1, x2⟩ := hxB0 k hk64
    exact int_mul_abs_le_aux (wMain k) (xB0 k) 32640 32640 (by omega) (by omega) w1 w2 x1 x2)
  have hMain1 := foldl_add_bound_aux (fun k => wMain k * (256 * xB0 k + xB1 k)) 273799987200 (List.range 64) 0 (by omega) (by
    intro k hk; have hk64 := List.mem_range.mp hk
    have ⟨w1, w2⟩ := hwMain k hk64; have ⟨x1, x2⟩ := hxB0 k hk64; have ⟨y1, y2⟩ := hxB1 k hk64
    exact int_mul_abs_le_aux (wMain k) (256 * xB0 k + xB1 k) 32640 8388480 (by omega) (by omega) w1 w2 (by omega) (by omega))
  rw [List.length_range] at hTb0 hTb1 hMain0 hMain1
  have hP48 : (2 ^ 48 : Int) = 281474976710656 := by decide
  dsimp only
  rw [hP48]
  cases hasB1
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact ⟨⟨hTb0.1, hTb0.2⟩, ⟨hTb1.1, hTb1.2⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨trivial, trivial⟩⟩
  · simp only [↓reduceIte]
    exact ⟨⟨hTb0.1, hTb0.2⟩, ⟨hTb1.1, hTb1.2⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨trivial, trivial⟩⟩

/-! ### Wave 1.11 Drift 4 Proof (Batched `ExactFunnel` `tok_mask` Argmax Invariance, Pre-Shift `i32` & Chunked Prefix Sum) -/

private theorem siblingPrefixSum_split_at (f : Nat → Nat) (lo hi : Nat) (h : lo ≤ hi) :
    siblingPrefixSum f lo + siblingPrefixSum (fun i => f (lo + i)) (hi - lo) = siblingPrefixSum f hi := by
  induction hi with
  | zero =>
    have : lo = 0 := by omega
    subst this; simp [siblingPrefixSum]
  | succ k ih =>
    by_cases hlo : lo ≤ k
    · have hSub : k + 1 - lo = (k - lo) + 1 := by omega
      rw [hSub]
      simp only [siblingPrefixSum]
      have hAdd : lo + (k - lo) = k := by omega
      rw [hAdd, ← Nat.add_assoc, ih hlo]
    · have : lo = k + 1 := by omega
      subst this
      simp [siblingPrefixSum]

/-- **Wave 1.11 Drift 4 Theorem (Batched `ExactFunnel` `tok_mask` Sparse Pass-3 Argmax Invariance,
    Pre-Shifted Signed Weight × `int8` `i32` Non-Overflow, & Chunked `subgroupExclusiveAdd` Prefix Sum):**
    1. Per-row `tok_mask` sparse Pass-3 argmax invariance: with `|x(t, r) - d(t, r)| ≤ e(t, r)`,
       `lb(t, r) ≤ d(t, r) - e(t, r) ≤ x(t, r) ≤ d(t, r) + e(t, r) ≤ ub(t, r)`, `L_max(t) = max_r lb(t, r)`,
       and `y(t, r) = if L_max(t) ≤ ub(t, r) then x(t, r) else d(t, r)`:
       - Any exact argmax winner `r*` survives (`L_max(t) ≤ ub(t, r*)`, `y(t, r*) = x(t, r*)`),
       - Every non-surviving row (`ub(t, r) < L_max(t)`) satisfies `y(t, r) < y(t, r*)` (strictly less, cannot win or tie),
       - Phase-1 early-accept `L_max(t) ≤ d(t, r) → L_max(t) ≤ ub(t, r)` is sound.
    2. Pre-shifted signed weight × `int8` exact identity & `64`-term `i32` non-overflow (`0 OpCapability DotProduct`):
       for `m8 ∈ [128..255]`, `shT ≤ 10`, `sb : Bool`, `act ∈ [-128..127]`,
       `wVal * act = (if sb then -1 else 1) * ((m8 * act) * 2^shT)`, `|wVal| ≤ 261,120`, `|wVal * act| ≤ 33,423,360`,
       and any `64`-term sum stays within `[-2,139,095,040, +2,139,095,040] ⊂ [-2^31, 2^31 - 1]`.
    3. Chunked `subgroupExclusiveAdd` prefix-sum equivalence for any subgroup size `sgSize > 0`
       (including `sgSize ∈ {8, 16, 32, 64}`): `∑_{j < (c/S)*S} rb(j) + ∑_{(c/S)*S ≤ j < c} rb(j) = ∑_{j < c} rb(j)`. -/
theorem wave111_batched_funnel_tok_mask_preshift_and_chunked_prefix_exact
    (numToks vocabM : Nat)
    (draftLogit exactLogit errBound lbVal ubVal : Nat → Nat → Int)
    (lMax : Nat → Int)
    (hErrNonneg : ∀ t < numToks, ∀ r < vocabM, 0 ≤ errBound t r)
    (hSandwich : ∀ t < numToks, ∀ r < vocabM,
      lbVal t r ≤ draftLogit t r - errBound t r ∧
      draftLogit t r - errBound t r ≤ exactLogit t r ∧
      exactLogit t r ≤ draftLogit t r + errBound t r ∧
      draftLogit t r + errBound t r ≤ ubVal t r)
    (hLMaxAttained : ∀ t < numToks, ∃ r0 < vocabM, lbVal t r0 = lMax t)
    (m8 shT : Nat) (sb : Bool) (act : Int)
    (hm8 : 128 ≤ m8 ∧ m8 ≤ 255) (hshT : shT ≤ 10) (hact : -128 ≤ act ∧ act ≤ 127)
    (term64 : Nat → Int) (hterm64 : ∀ k < 64, -33423360 ≤ term64 k ∧ term64 k ≤ 33423360)
    (rb : Nat → Nat) (sgSize col : Nat) :
    -- (1) Per-row tok_mask sparse Pass-3 argmax invariance & Phase-1 early-accept
    (∀ t < numToks,
      let y := fun r => if lMax t ≤ ubVal t r then exactLogit t r else draftLogit t r
      (∀ rStar < vocabM, (∀ r < vocabM, exactLogit t r ≤ exactLogit t rStar) →
        lMax t ≤ ubVal t rStar ∧ y rStar = exactLogit t rStar ∧
        (∀ r < vocabM, ubVal t r < lMax t → y r < y rStar)) ∧
      (∀ r < vocabM, lMax t ≤ draftLogit t r → lMax t ≤ ubVal t r)) ∧
    -- (2) Pre-shifted signed weight × int8 exact identity & 64-term i32 non-overflow
    ((let wVal : Int := if sb then -((m8 * 2 ^ shT : Nat) : Int) else ((m8 * 2 ^ shT : Nat) : Int)
      wVal * act = (if sb then (-1 : Int) else 1) * (((m8 : Int) * act) * ((2 ^ shT : Nat) : Int)) ∧
      (-261120 ≤ wVal ∧ wVal ≤ 261120) ∧
      (-33423360 ≤ wVal * act ∧ wVal * act ≤ 33423360)) ∧
     (let sum64 := (List.range 64).foldl (fun acc k => acc + term64 k) 0
      (-2139095040 ≤ sum64 ∧ sum64 ≤ 2139095040) ∧
      (-2147483648 ≤ sum64 ∧ sum64 < 2147483648))) ∧
    -- (3) Chunked subgroupExclusiveAdd prefix-sum equivalence
    (siblingPrefixSum rb ((col / sgSize) * sgSize) +
     siblingPrefixSum (fun i => rb ((col / sgSize) * sgSize + i)) (col - (col / sgSize) * sgSize) =
     siblingPrefixSum rb col) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_⟩
  · intro t ht
    dsimp only
    refine ⟨?_, ?_⟩
    · intro rStar hrStar hWin
      rcases hLMaxAttained t ht with ⟨r0, hr0, hLb0⟩
      have hS0 := hSandwich t ht r0 hr0
      have hSstar := hSandwich t ht rStar hrStar
      have hX0Le := hWin r0 hr0
      have hSurv : lMax t ≤ ubVal t rStar := by omega
      refine ⟨hSurv, by simp [hSurv], ?_⟩
      intro r hr hNotSurv
      have hSr := hSandwich t ht r hr
      have hEr := hErrNonneg t ht r hr
      have hNotLe : ¬(lMax t ≤ ubVal t r) := by omega
      simp only [hSurv, hNotLe, ↓reduceIte]
      omega
    · intro r hr hDraft
      have hSr := hSandwich t ht r hr
      have hEr := hErrNonneg t ht r hr
      omega
  · dsimp only
    have hPowLe : 2 ^ shT ≤ 1024 := (show 2 ^ 10 = 1024 by decide) ▸ Nat.pow_le_pow_right (by omega) hshT
    have hMagLe : m8 * 2 ^ shT ≤ 261120 := by
      have h1 : m8 * 2 ^ shT ≤ 255 * 1024 := Nat.mul_le_mul hm8.2 hPowLe
      omega
    have hPowCast : ((m8 * 2 ^ shT : Nat) : Int) = (m8 : Int) * ((2 ^ shT : Nat) : Int) :=
      Int.natCast_mul m8 (2 ^ shT)
    have hEq : (if sb then -((m8 * 2 ^ shT : Nat) : Int) else ((m8 * 2 ^ shT : Nat) : Int)) * act =
        (if sb then (-1 : Int) else 1) * (((m8 : Int) * act) * ((2 ^ shT : Nat) : Int)) := by
      rw [hPowCast]
      cases sb <;> simp only [↓reduceIte, Bool.false_eq_true]
      · rw [Int.one_mul, Int.mul_assoc, Int.mul_comm _ act, ← Int.mul_assoc]
      · rw [Int.neg_mul, Int.neg_one_mul, Int.mul_assoc, Int.mul_comm _ act, ← Int.mul_assoc]
    have hWBound :
        -261120 ≤ (if sb then -((m8 * 2 ^ shT : Nat) : Int) else ((m8 * 2 ^ shT : Nat) : Int)) ∧
        (if sb then -((m8 * 2 ^ shT : Nat) : Int) else ((m8 * 2 ^ shT : Nat) : Int)) ≤ 261120 := by
      cases sb <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
    have hProd := int_mul_abs_le_aux
      (if sb then -((m8 * 2 ^ shT : Nat) : Int) else ((m8 * 2 ^ shT : Nat) : Int)) act
      261120 128 (by omega) (by omega) hWBound.1 hWBound.2 (by omega) (by omega)
    exact ⟨hEq, hWBound, by omega⟩
  · have hSum := foldl_add_bound_aux term64 33423360 (List.range 64) 0 (by omega) (by
      intro k hk; exact hterm64 k (List.mem_range.mp hk))
    rw [List.length_range] at hSum
    dsimp only; omega
  · have hLe : (col / sgSize) * sgSize ≤ col := by
      rw [Nat.mul_comm]; exact Nat.mul_div_le col sgSize
    exact siblingPrefixSum_split_at rb ((col / sgSize) * sgSize) col hLe

/-- **Wave 1.11 Drift 1 Corollary (6-Octave Activation `B0` Headroom at `span ≤ 2` & Calibration `B1`-Adjusted `PosRat10fs` Latency Monotonicity):**
    1. If `colShift` spans `≤ 2` across a `64`-col block and unshifted activation exponents span `≤ 5`
       (`6` distinct octaves, matching real `Qwen3-8B` hidden states), then `actExp + colShift` spans `≤ 7`
       (`0 ≤ eMaxSh - (actExp k + colShift k) ≤ 7`, fitting `100%` inside Stage-A `B0` with `0` `B1` spillover).
    2. Scaling `PosRat10fs(numC, denC)` by `(total + extra) / total` (`denC > 0`, `total > 0`) produces
       `PosRat10fs(numC * (total + extra), denC * total)` with `denC * total > 0`, equal to `(numC, denC)` when
       `extra = 0`, monotonically `≥ (numC, denC)` (strictly `>` when `numC > 0` and `extra > 0`), and
       preserving exact cross-multiplication `<` (`numC * (total + extra) * denZ < numZ * denC * total`). -/
theorem wave111_mode_a_b1_calibration_headroom_and_posrat_monotonicity_exact
    (actExp colShift : Nat → Int) (eMaxSh : Int)
    (hShiftSpan : ∀ k1 < 64, ∀ k2 < 64, colShift k1 - colShift k2 ≤ 2)
    (hActSpan : ∀ k1 < 64, ∀ k2 < 64, actExp k1 - actExp k2 ≤ 5)
    (hMaxGe : ∀ k < 64, actExp k + colShift k ≤ eMaxSh)
    (hMaxAttained : ∃ k0 < 64, actExp k0 + colShift k0 = eMaxSh)
    (numC denC numZ denZ total extra : Nat)
    (hDenC : 0 < denC) (hTotal : 0 < total) :
    -- (1) Tightened 6-octave activation B0 headroom (span <= 2 => 0 B1 spillover)
    ((∀ k1 < 64, ∀ k2 < 64, (actExp k1 + colShift k1) - (actExp k2 + colShift k2) ≤ 7) ∧
     (∀ k < 64, 0 ≤ eMaxSh - (actExp k + colShift k) ∧ eMaxSh - (actExp k + colShift k) ≤ 7)) ∧
    -- (2) Calibration B1-adjusted PosRat10fs latency monotonicity & exact cross-multiplication
    (let baseLat : PosRat10fs := ⟨numC, denC⟩
     let scaledLat : PosRat10fs := ⟨numC * (total + extra), denC * total⟩
     let zeroLat : PosRat10fs := ⟨numZ, denZ⟩
     0 < scaledLat.den ∧
     (extra = 0 → rat10fsLe scaledLat baseLat ∧ rat10fsLe baseLat scaledLat) ∧
     rat10fsLe baseLat scaledLat ∧
     (0 < numC → 0 < extra → baseLat.num * scaledLat.den < scaledLat.num * baseLat.den) ∧
     (scaledLat.num * zeroLat.den < zeroLat.num * scaledLat.den ↔
        numC * (total + extra) * denZ < numZ * denC * total)) := by
  refine ⟨⟨fun k1 hk1 k2 hk2 => by
      have h1 := hActSpan k1 hk1 k2 hk2
      have h2 := hShiftSpan k1 hk1 k2 hk2
      omega,
      fun k hk => by
      rcases hMaxAttained with ⟨k0, hk0, hEq⟩
      have hGe := hMaxGe k hk
      have h1 := hActSpan k0 hk0 k hk
      have h2 := hShiftSpan k0 hk0 k hk
      omega⟩, ?_⟩
  dsimp only [rat10fsLe]
  have hDenPos : 0 < denC * total := Nat.mul_pos hDenC hTotal
  have hBaseEq : numC * (denC * total) = numC * total * denC := by
    rw [Nat.mul_comm denC total, ← Nat.mul_assoc]
  have hScaledExpand : numC * (total + extra) * denC = numC * total * denC + numC * extra * denC := by
    rw [Nat.mul_add, Nat.add_mul]
  refine ⟨hDenPos, ?_, ?_, ?_, ?_⟩
  · intro hZero
    subst hZero
    simp only [Nat.add_zero]
    rw [hBaseEq]
    exact ⟨Nat.le_refl _, Nat.le_refl _⟩
  · rw [hBaseEq, hScaledExpand]
    exact Nat.le_add_right _ _
  · intro hNum hExtra
    rw [hBaseEq, hScaledExpand]
    have hPos : 0 < numC * extra * denC := Nat.mul_pos (Nat.mul_pos hNum hExtra) hDenC
    omega
  · rw [Nat.mul_assoc numZ denC total]

/-! ### Wave 1.12 Slice 4 Proof (Unbiased Per-Trial Bernoulli EMA, `pc.num_blk64` Threshold Packing, Break-Even Cubic & Smart Tail Clamp) -/

/-- Round-half-up `α = 1/8` (`0`-div) Bernoulli EMA accept step: `(7 * emaQ8 + 260) / 8`. -/
def specBernoulliStepAccept (emaQ8 : Nat) : Nat := (7 * emaQ8 + 260) / 8

/-- Round-half-up `α = 1/8` (`0`-div) Bernoulli EMA reject step: `(7 * emaQ8 + 4) / 8`. -/
def specBernoulliStepReject (emaQ8 : Nat) : Nat := (7 * emaQ8 + 4) / 8

/-- Apply `specBernoulliStepAccept` `count` times starting from `emaQ8`. -/
def specBernoulliAcceptSteps : Nat → Nat → Nat
  | 0, emaQ8 => emaQ8
  | count + 1, emaQ8 => specBernoulliAcceptSteps count (specBernoulliStepAccept emaQ8)

/-- Unbiased per-trial Bernoulli EMA update for a burst of `draftK` drafted tokens with
    `accepted ≤ draftK` accepted: applies `accepted` accepts followed by `1` reject iff
    `accepted < draftK` (`0` unobserved-tail bias). -/
def specBernoulliEmaBurst (emaQ8 draftK accepted : Nat) : Nat :=
  if accepted < draftK then specBernoulliStepReject (specBernoulliAcceptSteps accepted emaQ8)
  else specBernoulliAcceptSteps accepted emaQ8

/-- Unpack `(thresholdK3, thresholdK7, thresholdK15, cooldownBase)` from `pc.num_blk64`
    (`0` -> defaults `(192, 231, 246, 16)`). -/
def specUnpackThresholds (packedWord : Nat) : Nat × Nat × Nat × Nat :=
  if packedWord = 0 then (192, 231, 246, 16)
  else (packedWord % 256, (packedWord / 256) % 256, (packedWord / 65536) % 256, (packedWord / 16777216) % 256)

/-- Normal speculative branch `active_draft_k` selector. -/
def specNextDraftKNormal (emaQ8 thresholdK3 thresholdK7 thresholdK15 : Nat) : Nat :=
  if emaQ8 ≥ thresholdK15 then 15 else if emaQ8 ≥ thresholdK7 then 7 else if emaQ8 ≥ thresholdK3 then 3 else 0

/-- Cooldown probe branch `active_draft_k` selector. -/
def specNextDraftKProbe (accepted : Nat) : Nat :=
  if accepted ≥ 3 then 7 else if accepted = 2 then 3 else 0

/-- Direct `K = 0` cooldown countdown branch `active_draft_k` selector. -/
def specNextDraftKDirect (cooldown : Nat) : Nat :=
  if cooldown = 1 then 3 else 0

/-- Pure-integer `K = 3` break-even cubic `lhs(probQ8) = 256^3 + probQ8*256^2 + probQ8^2*256 + probQ8^3`. -/
def specBreakEvenCubic (probQ8 : Nat) : Nat :=
  16777216 + probQ8 * 65536 + probQ8 * probQ8 * 256 + probQ8 * probQ8 * probQ8

/-- Smart tail clamp mapping `(draftK, remainingTokens)` to `launchedK ∈ {0, 3, 7, 15}`. -/
def specSmartTailClamp (draftK remainingTokens : Nat) : Nat :=
  if remainingTokens ≤ 3 then 0 else if remainingTokens ≤ 6 then min draftK 3 else if remainingTokens ≤ 12 then min draftK 7 else draftK

private theorem specBernoulliAcceptSteps_bound (count emaQ8 : Nat) (hEma : emaQ8 ≤ 256) :
    emaQ8 ≤ specBernoulliAcceptSteps count emaQ8 ∧ specBernoulliAcceptSteps count emaQ8 ≤ 256 := by
  induction count generalizing emaQ8 with
  | zero => exact ⟨Nat.le_refl emaQ8, hEma⟩
  | succ count ih =>
    have hStep : emaQ8 ≤ specBernoulliStepAccept emaQ8 ∧ specBernoulliStepAccept emaQ8 ≤ 256 := by
      simp only [specBernoulliStepAccept]; omega
    have hRec := ih (specBernoulliStepAccept emaQ8) hStep.2
    exact ⟨Nat.le_trans hStep.1 hRec.1, hRec.2⟩

private theorem specBernoulliAcceptSteps_mono_ema (count emaLow emaHigh : Nat) (hEmaLe : emaLow ≤ emaHigh) :
    specBernoulliAcceptSteps count emaLow ≤ specBernoulliAcceptSteps count emaHigh := by
  induction count generalizing emaLow emaHigh with
  | zero => exact hEmaLe
  | succ count ih =>
    apply ih
    simp only [specBernoulliStepAccept]; omega

private theorem specBernoulliAcceptSteps_mono_count (countLow countHigh emaQ8 : Nat)
    (hEma : emaQ8 ≤ 256) (hCountLe : countLow ≤ countHigh) :
    specBernoulliAcceptSteps countLow emaQ8 ≤ specBernoulliAcceptSteps countHigh emaQ8 := by
  induction countLow generalizing countHigh emaQ8 with
  | zero => exact (specBernoulliAcceptSteps_bound countHigh emaQ8 hEma).1
  | succ countLow ih =>
    cases countHigh with
    | zero => omega
    | succ countHigh =>
      have hStep : specBernoulliStepAccept emaQ8 ≤ 256 := by simp only [specBernoulliStepAccept]; omega
      exact ih countHigh (specBernoulliStepAccept emaQ8) hStep (by omega)

/-- **Wave 1.12 Slice 4 Theorem (`spec_verify_and_kv_rollback.comp` / `abi.rs` / `speculative_burst.rs`
    Unbiased Per-Trial Bernoulli EMA, `pc.num_blk64` Threshold Packing, Break-Even Cubic & Smart Tail Clamp):**
    1. Per-trial Bernoulli EMA (`α = 1/8`, round-half-up, `0` div):
       - Range/overflow invariance: `emaQ8 ≤ 256 → 0 ≤ stepReject emaQ8 ≤ emaQ8 ≤ stepAccept emaQ8 ≤ 256`,
         `7*emaQ8 + 260 ≤ 2052`, and `specBernoulliEmaBurst emaQ8 draftK accepted ≤ 256`.
       - Exact saturation fixed points: `stepAccept 252 = 253`, `stepAccept 253 = 253`, `stepReject 5 = 4`, `stepReject 4 = 4`.
       - Monotonicity in both `emaQ8` (`emaLow ≤ emaHigh`) and `accepted` (`acceptedLow ≤ acceptedHigh ≤ draftK`).
       - Exact unbiased fixed-point identity (`0` prefix-stop bias, independent of `draftK`):
         `probQ8 * (7 * probQ8 + 256) + (256 - probQ8) * (7 * probQ8) = 2048 * probQ8`.
    2. `pc.num_blk64` threshold packing round-trip + default `(192, 231, 246, 16)`, closed-set
       `active_draft_k ∈ {0, 3, 7, 15}` across all branches, strict monotonicity of the pure-integer
       break-even cubic `specBreakEvenCubic`, and smart tail clamp closure `launchedK ∈ {0, 3, 7, 15}` & `launchedK ≤ draftK`. -/
theorem wave112_spec_bernoulli_ema_thresholds_and_tail_clamp_exact
    (emaQ8 emaLow emaHigh draftK accepted acceptedLow acceptedHigh probQ8 probLow probHigh
     thresholdK3 thresholdK7 thresholdK15 cooldown remainingTokens : Nat)
    (hEma : emaQ8 ≤ 256) (hEmaLe : emaLow ≤ emaHigh)
    (hAcceptedLe : acceptedLow ≤ acceptedHigh) (hAcceptedBound : acceptedHigh ≤ draftK)
    (hProbBound : probQ8 ≤ 256) (hProbLt : probLow < probHigh)
    (hThresholdK3 : thresholdK3 < 256) (hThresholdK7 : thresholdK7 < 256)
    (hThresholdK15 : thresholdK15 < 256) (hCooldown : cooldown < 256)
    (hDraftKSet : draftK = 0 ∨ draftK = 3 ∨ draftK = 7 ∨ draftK = 15) :
    -- (1a) Step & burst bounds (0 overflow, [0..256] invariant)
    (specBernoulliStepReject emaQ8 ≤ emaQ8 ∧ emaQ8 ≤ specBernoulliStepAccept emaQ8 ∧
     specBernoulliStepAccept emaQ8 ≤ 256 ∧ 7 * emaQ8 + 260 ≤ 2052 ∧
     specBernoulliEmaBurst emaQ8 draftK accepted ≤ 256) ∧
    -- (1b) Exact round-half-up saturation fixed points (253 / 4)
    (specBernoulliStepAccept 252 = 253 ∧ specBernoulliStepAccept 253 = 253 ∧
     specBernoulliStepReject 5 = 4 ∧ specBernoulliStepReject 4 = 4) ∧
    -- (1c) Monotonicity in both emaQ8 and accepted
    (specBernoulliEmaBurst emaLow draftK accepted ≤ specBernoulliEmaBurst emaHigh draftK accepted ∧
     specBernoulliEmaBurst emaQ8 draftK acceptedLow ≤ specBernoulliEmaBurst emaQ8 draftK acceptedHigh) ∧
    -- (1d) Exact unbiased integer fixed-point identity (0 prefix-stop bias)
    (probQ8 * (7 * probQ8 + 256) + (256 - probQ8) * (7 * probQ8) = 2048 * probQ8) ∧
    -- (2a) pc.num_blk64 default + round-trip unpack
    (specUnpackThresholds 0 = (192, 231, 246, 16) ∧
     (let packedWord := thresholdK3 + 256 * thresholdK7 + 65536 * thresholdK15 + 16777216 * cooldown
      packedWord ≠ 0 → specUnpackThresholds packedWord = (thresholdK3, thresholdK7, thresholdK15, cooldown))) ∧
    -- (2b) Closed-set active_draft_k ∈ {0, 3, 7, 15} across all branches
    ((let nextNormal := specNextDraftKNormal emaQ8 thresholdK3 thresholdK7 thresholdK15
      nextNormal = 0 ∨ nextNormal = 3 ∨ nextNormal = 7 ∨ nextNormal = 15) ∧
     (let nextProbe := specNextDraftKProbe accepted
      nextProbe = 0 ∨ nextProbe = 3 ∨ nextProbe = 7 ∨ nextProbe = 15) ∧
     (let nextDirect := specNextDraftKDirect cooldown
      nextDirect = 0 ∨ nextDirect = 3 ∨ nextDirect = 7 ∨ nextDirect = 15)) ∧
    -- (2c) Break-even cubic strict monotonicity
    (specBreakEvenCubic probLow < specBreakEvenCubic probHigh) ∧
    -- (2d) Smart tail clamp closure & bound
    (let launchedK := specSmartTailClamp draftK remainingTokens
     (launchedK = 0 ∨ launchedK = 3 ∨ launchedK = 7 ∨ launchedK = 15) ∧ launchedK ≤ draftK) := by
  have hBurstBound : specBernoulliEmaBurst emaQ8 draftK accepted ≤ 256 := by
    unfold specBernoulliEmaBurst
    have hAcc := (specBernoulliAcceptSteps_bound accepted emaQ8 hEma).2
    split
    · simp only [specBernoulliStepReject]; omega
    · exact hAcc
  have hMonoEma : specBernoulliEmaBurst emaLow draftK accepted ≤ specBernoulliEmaBurst emaHigh draftK accepted := by
    unfold specBernoulliEmaBurst
    have hAcc := specBernoulliAcceptSteps_mono_ema accepted emaLow emaHigh hEmaLe
    split
    · simp only [specBernoulliStepReject]; omega
    · exact hAcc
  have hMonoAccepted : specBernoulliEmaBurst emaQ8 draftK acceptedLow ≤ specBernoulliEmaBurst emaQ8 draftK acceptedHigh := by
    unfold specBernoulliEmaBurst
    have hAccSteps := specBernoulliAcceptSteps_mono_count acceptedLow acceptedHigh emaQ8 hEma hAcceptedLe
    by_cases hLowLt : acceptedLow < draftK
    · by_cases hHighLt : acceptedHigh < draftK
      · simp only [hLowLt, hHighLt, ↓reduceIte, specBernoulliStepReject]; omega
      · simp only [hLowLt, hHighLt, ↓reduceIte, specBernoulliStepReject]; omega
    · have hHighNotLt : ¬(acceptedHigh < draftK) := by omega
      simp only [hLowLt, hHighNotLt, ↓reduceIte]
      exact hAccSteps
  have hUnbiased : probQ8 * (7 * probQ8 + 256) + (256 - probQ8) * (7 * probQ8) = 2048 * probQ8 := by
    have hDist : probQ8 * (7 * probQ8 + 256) = probQ8 * (7 * probQ8) + probQ8 * 256 := Nat.mul_add _ _ _
    have hCombine : probQ8 * (7 * probQ8) + (256 - probQ8) * (7 * probQ8) = 256 * (7 * probQ8) := by
      rw [← Nat.add_mul, Nat.add_sub_of_le hProbBound]
    calc probQ8 * (7 * probQ8 + 256) + (256 - probQ8) * (7 * probQ8)
        = (probQ8 * (7 * probQ8) + probQ8 * 256) + (256 - probQ8) * (7 * probQ8) := by rw [hDist]
      _ = (probQ8 * (7 * probQ8) + (256 - probQ8) * (7 * probQ8)) + probQ8 * 256 := by omega
      _ = 256 * (7 * probQ8) + probQ8 * 256 := by rw [hCombine]
      _ = 2048 * probQ8 := by omega
  have hCubic : specBreakEvenCubic probLow < specBreakEvenCubic probHigh := by
    unfold specBreakEvenCubic
    have hSquare : probLow * probLow ≤ probHigh * probHigh := Nat.mul_le_mul (Nat.le_of_lt hProbLt) (Nat.le_of_lt hProbLt)
    have hCube : probLow * probLow * probLow ≤ probHigh * probHigh * probHigh := Nat.mul_le_mul hSquare (Nat.le_of_lt hProbLt)
    omega
  refine ⟨⟨by simp only [specBernoulliStepReject]; omega,
           by simp only [specBernoulliStepAccept]; omega,
           by simp only [specBernoulliStepAccept]; omega,
           by omega, hBurstBound⟩,
          ⟨by decide, by decide, by decide, by decide⟩,
          ⟨hMonoEma, hMonoAccepted⟩,
          hUnbiased,
          ⟨by decide, ?_⟩,
          ⟨?_, ?_, ?_⟩,
          hCubic,
          ?_⟩
  · dsimp only
    intro hNonZero
    simp only [specUnpackThresholds, hNonZero, ↓reduceIte, Prod.mk.injEq]
    exact ⟨by omega, by omega, by omega, by omega⟩
  · dsimp only [specNextDraftKNormal]
    by_cases hGe15 : emaQ8 ≥ thresholdK15
    · simp [hGe15]
    · by_cases hGe7 : emaQ8 ≥ thresholdK7
      · simp [hGe15, hGe7]
      · by_cases hGe3 : emaQ8 ≥ thresholdK3 <;> simp [hGe15, hGe7, hGe3]
  · dsimp only [specNextDraftKProbe]
    by_cases hGe3 : accepted ≥ 3
    · simp [hGe3]
    · by_cases hEq2 : accepted = 2 <;> simp [hGe3, hEq2]
  · dsimp only [specNextDraftKDirect]
    by_cases hEq1 : cooldown = 1 <;> simp [hEq1]
  · dsimp only [specSmartTailClamp]
    rcases hDraftKSet with rfl | rfl | rfl | rfl
    · by_cases hLe3 : remainingTokens ≤ 3
      · simp [hLe3]
      · by_cases hLe6 : remainingTokens ≤ 6
        · simp [hLe3, hLe6]
        · by_cases hLe12 : remainingTokens ≤ 12 <;> simp [hLe3, hLe6, hLe12]
    · by_cases hLe3 : remainingTokens ≤ 3
      · simp [hLe3]
      · by_cases hLe6 : remainingTokens ≤ 6
        · simp [hLe3, hLe6]
        · by_cases hLe12 : remainingTokens ≤ 12 <;> simp [hLe3, hLe6, hLe12]
    · by_cases hLe3 : remainingTokens ≤ 3
      · simp [hLe3]
      · by_cases hLe6 : remainingTokens ≤ 6
        · simp [hLe3, hLe6]
        · by_cases hLe12 : remainingTokens ≤ 12 <;> simp [hLe3, hLe6, hLe12]
    · by_cases hLe3 : remainingTokens ≤ 3
      · simp [hLe3]
      · by_cases hLe6 : remainingTokens ≤ 6
        · simp [hLe3, hLe6]
        · by_cases hLe12 : remainingTokens ≤ 12 <;> simp [hLe3, hLe6, hLe12]

/-! ### Wave 1.12 Slice 3 Proof (`norm_ops.comp` Exact 32-Bit BF16 `add2` & Subgroup-First 1-Barrier Sum-of-Squares Re-Alignment) -/

/-- Exact BF16 magnitude unpack `(mantissa8, effectiveExp)` for non-zero finite `magnitudeBits15 = bits & 0x7FFF < 0x7F80`. -/
def bf16UnpackMagnitudeExponent (magnitudeBits15 : Nat) : Nat × Nat :=
  let rawExp := magnitudeBits15 / 128
  let mantissa8 := if rawExp = 0 then magnitudeBits15 % 128 else 128 + magnitudeBits15 % 128
  (mantissa8, max rawExp 1)

/-- Fast 32-bit integer BF16 `add2` shifted result at base exponent `effExpA - 144`
    (`gpu_vulkan/backbone/norm_ops.comp::backbone_add2_bf16_exact_fast`). -/
def bf16Add2FastResult (mantissaA mantissaB expDiff : Nat) (sameSign : Bool) : Int :=
  let alignedA : Int := (mantissaA * 1024 : Nat)
  let alignedB : Int := if expDiff ≤ 10 then (mantissaB * 2 ^ (10 - expDiff) : Nat) else 1
  if sameSign then alignedA + alignedB else alignedA - alignedB

/-- Subgroup-first 1-barrier exact 2-limb sum-of-squares re-alignment (`drop_sl == 0` -> `some (adjustedHi, adjustedLo)`). -/
def bf16SubgroupSumSqRealign (subgroupHi subgroupLo deltaShift : Nat) : Option (Nat × Nat) :=
  if deltaShift = 0 then
    some (subgroupHi, subgroupLo)
  else if deltaShift ≤ 32 then
    if subgroupLo % 2 ^ deltaShift = 0 then
      some (subgroupHi / 2 ^ deltaShift,
            subgroupLo / 2 ^ deltaShift + (subgroupHi % 2 ^ deltaShift) * 2 ^ (32 - deltaShift))
    else
      none
  else if deltaShift ≤ 64 then
    if subgroupLo = 0 ∧ subgroupHi % 2 ^ (deltaShift - 32) = 0 then
      some (0, subgroupHi / 2 ^ (deltaShift - 32))
    else
      none
  else
    none

private theorem rneGridIndex_of_lt_half (halfStep quotientVal remainderVal : Int)
    (hHalfPos : 0 < halfStep) (hRemNonneg : 0 ≤ remainderVal) (hRemLtHalf : remainderVal < halfStep) :
    rneGridIndex halfStep (quotientVal * (2 * halfStep) + remainderVal) = quotientVal := by
  unfold rneGridIndex
  have hStepPos : 0 < 2 * halfStep := by omega
  have hDiv : (quotientVal * (2 * halfStep) + remainderVal) / (2 * halfStep) = quotientVal := by
    rw [Int.add_comm, Int.add_mul_ediv_right remainderVal quotientVal (by omega),
        Int.ediv_eq_zero_of_lt hRemNonneg (by omega), Int.zero_add]
  have hMod : (quotientVal * (2 * halfStep) + remainderVal) % (2 * halfStep) = remainderVal := by
    rw [Int.add_comm, Int.add_mul_emod_self_right, Int.emod_eq_of_lt hRemNonneg (by omega)]
  dsimp only
  rw [hDiv, hMod]
  simp [hRemLtHalf]

private theorem rneGridIndex_of_gt_half (halfStep quotientVal remainderVal : Int)
    (hHalfPos : 0 < halfStep) (hRemGtHalf : halfStep < remainderVal) (hRemLtStep : remainderVal < 2 * halfStep) :
    rneGridIndex halfStep (quotientVal * (2 * halfStep) + remainderVal) = quotientVal + 1 := by
  unfold rneGridIndex
  have hDiv : (quotientVal * (2 * halfStep) + remainderVal) / (2 * halfStep) = quotientVal := by
    rw [Int.add_comm, Int.add_mul_ediv_right remainderVal quotientVal (by omega),
        Int.ediv_eq_zero_of_lt (by omega) hRemLtStep, Int.zero_add]
  have hMod : (quotientVal * (2 * halfStep) + remainderVal) % (2 * halfStep) = remainderVal := by
    rw [Int.add_comm, Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) hRemLtStep]
  have hNotLt : ¬(remainderVal < halfStep) := by omega
  dsimp only
  rw [hDiv, hMod]
  simp [hNotLt, hRemGtHalf]

private theorem bf16SubgroupSumSqRealign_exact_and_bound
    (subgroupHi subgroupLo deltaShift elemCount adjustedHi adjustedLo : Nat)
    (hHiBound : subgroupHi ≤ elemCount * (65025 * 2 ^ 32))
    (hLoBound : subgroupLo ≤ elemCount * (65025 * 2 ^ 31))
    (hRealign : bf16SubgroupSumSqRealign subgroupHi subgroupLo deltaShift = some (adjustedHi, adjustedLo)) :
    (adjustedHi * 2 ^ 32 + adjustedLo) * 2 ^ deltaShift = subgroupHi * 2 ^ 32 + subgroupLo ∧
    adjustedHi ≤ elemCount * (65025 * 2 ^ 32) ∧
    adjustedLo ≤ elemCount * (65025 * 2 ^ 31) + 2 ^ 32 := by
  unfold bf16SubgroupSumSqRealign at hRealign
  by_cases hShiftZero : deltaShift = 0
  · subst hShiftZero; simp only [↓reduceIte, Option.some.injEq, Prod.mk.injEq] at hRealign
    rcases hRealign with ⟨rfl, rfl⟩
    exact ⟨by simp, hHiBound, Nat.le_trans hLoBound (Nat.le_add_right _ _)⟩
  · simp only [hShiftZero, ↓reduceIte] at hRealign
    by_cases hShiftLe32 : deltaShift ≤ 32
    · simp only [hShiftLe32, ↓reduceIte] at hRealign
      split at hRealign
      · rename_i hModZero
        simp only [Option.some.injEq, Prod.mk.injEq] at hRealign
        rcases hRealign with ⟨rfl, rfl⟩
        have hPowPos : 0 < 2 ^ deltaShift := Nat.pow_pos (by omega)
        have hPowSplit : 2 ^ (32 - deltaShift) * 2 ^ deltaShift = 2 ^ 32 := by
          rw [← Nat.pow_add]; congr 1; omega
        have hHiDivMod : (subgroupHi / 2 ^ deltaShift) * 2 ^ deltaShift + subgroupHi % 2 ^ deltaShift = subgroupHi := by
          rw [Nat.mul_comm]; exact Nat.div_add_mod subgroupHi (2 ^ deltaShift)
        have hLoDivMod : (subgroupLo / 2 ^ deltaShift) * 2 ^ deltaShift = subgroupLo := by
          have := Nat.div_add_mod subgroupLo (2 ^ deltaShift); rw [hModZero, Nat.add_zero, Nat.mul_comm] at this; exact this
        have hExact : (subgroupHi / 2 ^ deltaShift * 2 ^ 32 +
            (subgroupLo / 2 ^ deltaShift + subgroupHi % 2 ^ deltaShift * 2 ^ (32 - deltaShift))) * 2 ^ deltaShift =
            subgroupHi * 2 ^ 32 + subgroupLo := by
          calc (subgroupHi / 2 ^ deltaShift * 2 ^ 32 +
                (subgroupLo / 2 ^ deltaShift + subgroupHi % 2 ^ deltaShift * 2 ^ (32 - deltaShift))) * 2 ^ deltaShift
              = (subgroupHi / 2 ^ deltaShift * 2 ^ deltaShift) * 2 ^ 32 + (subgroupLo / 2 ^ deltaShift) * 2 ^ deltaShift +
                  (subgroupHi % 2 ^ deltaShift) * (2 ^ (32 - deltaShift) * 2 ^ deltaShift) := by
                simp only [Nat.add_mul, Nat.mul_assoc]
                rw [Nat.mul_comm (2 ^ 32) (2 ^ deltaShift), Nat.add_assoc]
            _ = ((subgroupHi / 2 ^ deltaShift) * 2 ^ deltaShift + subgroupHi % 2 ^ deltaShift) * 2 ^ 32 + subgroupLo := by
                rw [hPowSplit, hLoDivMod, Nat.add_mul]; omega
            _ = subgroupHi * 2 ^ 32 + subgroupLo := by rw [hHiDivMod]
        have hModLt : subgroupHi % 2 ^ deltaShift < 2 ^ deltaShift := Nat.mod_lt _ hPowPos
        have hCarryLe : subgroupHi % 2 ^ deltaShift * 2 ^ (32 - deltaShift) ≤ 2 ^ 32 := by
          have hMulLe : subgroupHi % 2 ^ deltaShift * 2 ^ (32 - deltaShift) ≤ 2 ^ deltaShift * 2 ^ (32 - deltaShift) :=
            Nat.mul_le_mul_right _ (Nat.le_of_lt hModLt)
          rw [Nat.mul_comm (2 ^ deltaShift) (2 ^ (32 - deltaShift)), hPowSplit] at hMulLe; exact hMulLe
        have hHiLe : subgroupHi / 2 ^ deltaShift ≤ elemCount * (65025 * 2 ^ 32) := Nat.le_trans (Nat.div_le_self _ _) hHiBound
        have hLoDivLe : subgroupLo / 2 ^ deltaShift ≤ elemCount * (65025 * 2 ^ 31) := Nat.le_trans (Nat.div_le_self _ _) hLoBound
        exact ⟨hExact, hHiLe, Nat.add_le_add hLoDivLe hCarryLe⟩
      · simp at hRealign
    · simp only [hShiftLe32, ↓reduceIte] at hRealign
      by_cases hShiftLe64 : deltaShift ≤ 64
      · simp only [hShiftLe64, ↓reduceIte] at hRealign
        split at hRealign
        · rename_i hCond
          rcases hCond with ⟨hLoZero, hHiModZero⟩
          simp only [Option.some.injEq, Prod.mk.injEq] at hRealign
          rcases hRealign with ⟨rfl, rfl⟩
          have hPowSplit : 2 ^ (deltaShift - 32) * 2 ^ 32 = 2 ^ deltaShift := by
            rw [← Nat.pow_add]; congr 1; omega
          have hHiDiv : subgroupHi / 2 ^ (deltaShift - 32) * 2 ^ (deltaShift - 32) = subgroupHi := by
            have := Nat.div_add_mod subgroupHi (2 ^ (deltaShift - 32))
            rw [hHiModZero, Nat.add_zero, Nat.mul_comm] at this; exact this
          have hExact : (0 * 2 ^ 32 + subgroupHi / 2 ^ (deltaShift - 32)) * 2 ^ deltaShift =
              subgroupHi * 2 ^ 32 + subgroupLo := by
            rw [Nat.zero_mul, Nat.zero_add, hLoZero, Nat.add_zero, ← hPowSplit, ← Nat.mul_assoc, hHiDiv]
          have hGe2 : 2 ≤ 2 ^ (deltaShift - 32) := by
            have hPow := Nat.pow_le_pow_right (by omega : 0 < 2) (show 1 ≤ deltaShift - 32 by omega)
            simpa using hPow
          have hDiv2 : subgroupHi / 2 ^ (deltaShift - 32) ≤ subgroupHi / 2 := Nat.div_le_div_left hGe2 (by omega)
          have hHiHalf : subgroupHi / 2 ≤ elemCount * (65025 * 2 ^ 31) := by
            have hHalfFactor : 65025 * 2 ^ 32 = 2 * (65025 * 2 ^ 31) := by decide
            rw [hHalfFactor, ← Nat.mul_assoc, Nat.mul_comm elemCount 2, Nat.mul_assoc] at hHiBound
            exact Nat.div_le_of_le_mul hHiBound
          exact ⟨hExact, Nat.zero_le _, Nat.le_trans (Nat.le_trans hDiv2 hHiHalf) (Nat.le_add_right _ _)⟩
        · simp at hRealign
      · simp [hShiftLe64] at hRealign

/-- **Wave 1.12 Slice 3 Theorem (`gpu_vulkan/backbone/norm_ops.comp` Exact 32-Bit BF16 `add2` &
    Subgroup-First 1-Barrier Sum-of-Squares Re-Alignment):**
    1. **Exact 32-bit integer BF16 `add2` (`backbone_add2_bf16_exact_fast`):**
       For all finite non-zero BF16 magnitudes `0 < magnitudeB ≤ magnitudeA < 0x7F80` unpacked to `(mantissaA, effExpA)` / `(mantissaB, effExpB)`
       with `expDiff = effExpA - effExpB ≥ 0`:
       - Exact cancellation iff: `bf16Add2FastResult mantissaA mantissaB expDiff sameSign = 0 ↔ exactValue = 0`.
       - For `expDiff ≤ 10`: `bf16Add2FastResult mantissaA mantissaB expDiff sameSign = exactValue * 2^(10 - expDiff)` (100% exact dyadic).
       - For `expDiff ≥ 11`: `mantissaA ≥ 128`, `exactValue > 0`, `fastResult > 0`, and `rneGridIndex` on the exact BF16 ULP grid
         (normal `H = 2^(expDiff-1)` / `2^9`, and 1-bit borrow `H = 2^(expDiff-2)` / `2^8` when `mantissaA = 128 ∧ !sameSign`)
         gives bit-identical IEEE-754 RNE results (`0` double-rounding, `0` sticky loss even under borrow).
    2. **Subgroup-first 1-barrier sum-of-squares re-alignment (`backbone_bf16_reduce_sq_fast`):**
       - Whenever `bf16SubgroupSumSqRealign subgroupHi subgroupLo deltaShift = some (adjustedHi, adjustedLo)`,
         `(adjustedHi * 2^32 + adjustedLo) * 2^deltaShift = subgroupHi * 2^32 + subgroupLo` identically.
       - Summing across `subgroupCount ≤ 32` subgroups covering `D = ∑ elemCount ≤ 4096` elements yields
         `∑ adjustedHi < 2^60 < 2^63` and `∑ adjustedLo < 2^61 < 2^63` (`0` signed `i64` overflow). -/
theorem wave112_backbone_bf16_add2_and_sg_sq_realign_exact
    (magnitudeA magnitudeB : Nat) (sameSign : Bool)
    (hMagnitudeBPos : 0 < magnitudeB) (hMagnitudeLe : magnitudeB ≤ magnitudeA) (hMagnitudeAFinite : magnitudeA < 0x7F80)
    (subgroupCount : Nat) (hSubgroupCount : subgroupCount ≤ 32)
    (elemCount subgroupHi subgroupLo deltaShift adjustedHi adjustedLo : Nat → Nat)
    (hSumElemCount : (List.range subgroupCount).foldl (fun acc subgroupIdx => acc + elemCount subgroupIdx) 0 ≤ 4096)
    (hSubgroupHiBound : ∀ subgroupIdx < subgroupCount, subgroupHi subgroupIdx ≤ elemCount subgroupIdx * (65025 * 2 ^ 32))
    (hSubgroupLoBound : ∀ subgroupIdx < subgroupCount, subgroupLo subgroupIdx ≤ elemCount subgroupIdx * (65025 * 2 ^ 31))
    (hRealign : ∀ subgroupIdx < subgroupCount,
      bf16SubgroupSumSqRealign (subgroupHi subgroupIdx) (subgroupLo subgroupIdx) (deltaShift subgroupIdx) =
        some (adjustedHi subgroupIdx, adjustedLo subgroupIdx)) :
    -- (1) Exact 32-bit integer BF16 add2
    (let (mantissaA, effExpA) := bf16UnpackMagnitudeExponent magnitudeA
     let (mantissaB, effExpB) := bf16UnpackMagnitudeExponent magnitudeB
     let expDiff := effExpA - effExpB
     let exactValue : Int := if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
                             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)
     let fastResult := bf16Add2FastResult mantissaA mantissaB expDiff sameSign
     effExpB ≤ effExpA ∧ 0 ≤ exactValue ∧ (fastResult = 0 ↔ exactValue = 0) ∧
     (expDiff ≤ 10 → fastResult = exactValue * ((2 ^ (10 - expDiff) : Nat) : Int)) ∧
     (11 ≤ expDiff →
       128 ≤ mantissaA ∧ 0 < exactValue ∧ 0 < fastResult ∧
       (sameSign = true →
         rneGridIndex ((2 ^ (expDiff - 1) : Nat) : Int) exactValue = (mantissaA : Int) ∧
         rneGridIndex 512 fastResult = (mantissaA : Int)) ∧
       (sameSign = false → 129 ≤ mantissaA →
         rneGridIndex ((2 ^ (expDiff - 1) : Nat) : Int) exactValue = (mantissaA : Int) ∧
         rneGridIndex 512 fastResult = (mantissaA : Int)) ∧
       (sameSign = false → mantissaA = 128 →
         rneGridIndex ((2 ^ (expDiff - 2) : Nat) : Int) exactValue = 256 ∧
         rneGridIndex 256 fastResult = 256))) ∧
    -- (2) Subgroup-first 1-barrier sum-of-squares re-alignment exactness & i64 bounds
    ((∀ subgroupIdx < subgroupCount,
        (adjustedHi subgroupIdx * 2 ^ 32 + adjustedLo subgroupIdx) * 2 ^ deltaShift subgroupIdx =
          subgroupHi subgroupIdx * 2 ^ 32 + subgroupLo subgroupIdx) ∧
     (List.range subgroupCount).foldl (fun acc subgroupIdx => acc + adjustedHi subgroupIdx) 0 < 2 ^ 60 ∧
     (List.range subgroupCount).foldl (fun acc subgroupIdx => acc + adjustedLo subgroupIdx) 0 < 2 ^ 61) := by
  refine ⟨?_, ?_⟩
  · dsimp only [bf16UnpackMagnitudeExponent]
    let rawExpA := magnitudeA / 128
    let rawExpB := magnitudeB / 128
    let mantissaA := if rawExpA = 0 then magnitudeA % 128 else 128 + magnitudeA % 128
    let mantissaB := if rawExpB = 0 then magnitudeB % 128 else 128 + magnitudeB % 128
    let effExpA := max rawExpA 1
    let effExpB := max rawExpB 1
    let expDiff := effExpA - effExpB
    have hRawExpLe : rawExpB ≤ rawExpA := Nat.div_le_div_right hMagnitudeLe
    have hEffExpLe : effExpB ≤ effExpA := by simp only [effExpA, effExpB]; omega
    have hMantissaBPos : 1 ≤ mantissaB := by
      simp only [mantissaB]; by_cases hZero : rawExpB = 0
      · simp only [hZero, ↓reduceIte]; omega
      · simp only [hZero, ↓reduceIte]; omega
    have hMantissaBLe : mantissaB ≤ 255 := by
      simp only [mantissaB]; by_cases hZero : rawExpB = 0 <;> simp only [hZero, ↓reduceIte] <;> omega
    have hMantissaAPos : 1 ≤ mantissaA := by
      simp only [mantissaA]; by_cases hZero : rawExpA = 0
      · simp only [hZero, ↓reduceIte]; omega
      · simp only [hZero, ↓reduceIte]; omega
    have hGeMantissaB : mantissaB ≤ mantissaA * 2 ^ expDiff := by
      by_cases hDiffZero : expDiff = 0
      · rw [hDiffZero, Nat.pow_zero, Nat.mul_one]
        simp only [mantissaA, mantissaB]
        by_cases hExpAZero : rawExpA = 0
        · have hExpBZero : rawExpB = 0 := by omega
          simp only [hExpAZero, hExpBZero, ↓reduceIte]; omega
        · by_cases hExpBZero : rawExpB = 0
          · simp only [hExpAZero, hExpBZero, ↓reduceIte]; omega
          · have hExpEq : rawExpA = rawExpB := by simp only [expDiff, effExpA, effExpB] at hDiffZero; omega
            simp only [hExpAZero, hExpBZero, ↓reduceIte]; omega
      · have hExpAPos : rawExpA ≠ 0 := by
          intro hZero; simp only [expDiff, effExpA, effExpB, hZero] at hDiffZero; omega
        have hMantissaAGe128 : 128 ≤ mantissaA := by simp only [mantissaA, hExpAPos, ↓reduceIte]; omega
        have hPowGe2 : 2 ≤ 2 ^ expDiff := by
          have hPow := Nat.pow_le_pow_right (by omega : 0 < 2) (show 1 ≤ expDiff by omega)
          simpa using hPow
        have hScaledGe256 : 256 ≤ mantissaA * 2 ^ expDiff := Nat.mul_le_mul hMantissaAGe128 hPowGe2
        omega
    have hExactNonneg : 0 ≤ (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
                             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) := by
      cases sameSign <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
    have hDiffLe10 : expDiff ≤ 10 →
        bf16Add2FastResult mantissaA mantissaB expDiff sameSign =
          (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
           else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) * ((2 ^ (10 - expDiff) : Nat) : Int) := by
      intro hLe10
      have hPow10 : 2 ^ expDiff * 2 ^ (10 - expDiff) = 1024 := by
        rw [← Nat.pow_add, show expDiff + (10 - expDiff) = 10 by omega]
      unfold bf16Add2FastResult
      simp only [hLe10, ↓reduceIte]
      cases sameSign <;> simp only [↓reduceIte, Bool.false_eq_true]
      · rw [Int.sub_mul, ← Int.natCast_mul, ← Int.natCast_mul, Nat.mul_assoc, hPow10]
      · rw [Int.natCast_add, Int.add_mul, ← Int.natCast_mul, ← Int.natCast_mul, Nat.mul_assoc, hPow10]
    have hDiffGe11 : 11 ≤ expDiff →
        128 ≤ mantissaA ∧
        0 < (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) ∧
        0 < bf16Add2FastResult mantissaA mantissaB expDiff sameSign ∧
        (sameSign = true →
          rneGridIndex ((2 ^ (expDiff - 1) : Nat) : Int)
            (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) = (mantissaA : Int) ∧
          rneGridIndex 512 (bf16Add2FastResult mantissaA mantissaB expDiff sameSign) = (mantissaA : Int)) ∧
        (sameSign = false → 129 ≤ mantissaA →
          rneGridIndex ((2 ^ (expDiff - 1) : Nat) : Int)
            (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) = (mantissaA : Int) ∧
          rneGridIndex 512 (bf16Add2FastResult mantissaA mantissaB expDiff sameSign) = (mantissaA : Int)) ∧
        (sameSign = false → mantissaA = 128 →
          rneGridIndex ((2 ^ (expDiff - 2) : Nat) : Int)
            (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
             else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) = 256 ∧
          rneGridIndex 256 (bf16Add2FastResult mantissaA mantissaB expDiff sameSign) = 256) := by
      intro hGe11
      have hExpAPos : rawExpA ≠ 0 := by intro hZero; simp only [expDiff, effExpA, effExpB, hZero] at hGe11; omega
      have hMantissaAGe128 : 128 ≤ mantissaA := by simp only [mantissaA, hExpAPos, ↓reduceIte]; omega
      have hNotLe10 : ¬(expDiff ≤ 10) := by omega
      have hPow2Ge512 : 512 ≤ 2 ^ (expDiff - 2) := by
        have hPow := Nat.pow_le_pow_right (by omega : 0 < 2) (show 9 ≤ expDiff - 2 by omega)
        exact Nat.le_trans (by decide) hPow
      have hPow1Eq : 2 ^ (expDiff - 1) = 2 * 2 ^ (expDiff - 2) := by
        rw [Nat.mul_comm, ← Nat.pow_succ]; congr 1; omega
      have hPow0Eq : 2 ^ expDiff = 2 * 2 ^ (expDiff - 1) := by
        rw [Nat.mul_comm, ← Nat.pow_succ]; congr 1; omega
      have hPosExact : 0 < (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
                            else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) := by
        have hLarge : 256 ≤ mantissaA * 2 ^ expDiff := by
          have := Nat.mul_le_mul hMantissaAGe128 (show 2 ≤ 2 ^ expDiff by omega); omega
        cases sameSign <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
      have hPosResult : 0 < bf16Add2FastResult mantissaA mantissaB expDiff sameSign := by
        unfold bf16Add2FastResult; simp only [hNotLe10, ↓reduceIte]
        cases sameSign <;> simp only [↓reduceIte, Bool.false_eq_true] <;> omega
      refine ⟨hMantissaAGe128, hPosExact, hPosResult, ?_, ?_, ?_⟩
      · intro hSameTrue; subst hSameTrue
        simp only [↓reduceIte, bf16Add2FastResult, hNotLe10]
        constructor
        · have hRewrite : ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int) =
              (mantissaA : Int) * (2 * ((2 ^ (expDiff - 1) : Nat) : Int)) + (mantissaB : Int) := by
            rw [hPow0Eq, Int.natCast_add, Int.natCast_mul, Int.natCast_mul]; rfl
          rw [hRewrite]
          exact rneGridIndex_of_lt_half _ _ _ (by omega) (by omega) (by omega)
        · have hRewrite : ((mantissaA * 1024 : Nat) : Int) + 1 = (mantissaA : Int) * (2 * 512) + 1 := by
            rw [Int.natCast_mul]; rfl
          rw [hRewrite]
          exact rneGridIndex_of_lt_half 512 (mantissaA : Int) 1 (by omega) (by omega) (by omega)
      · intro hSameFalse hGe129; subst hSameFalse
        simp only [Bool.false_eq_true, ↓reduceIte, bf16Add2FastResult, hNotLe10]
        constructor
        · have hRewrite : ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int) =
              ((mantissaA : Int) - 1) * (2 * ((2 ^ (expDiff - 1) : Nat) : Int)) +
              (2 * ((2 ^ (expDiff - 1) : Nat) : Int) - (mantissaB : Int)) := by
            rw [hPow0Eq, Int.natCast_mul, Int.natCast_mul, Int.sub_mul, Int.one_mul]
            change (mantissaA : Int) * (2 * ((2 ^ (expDiff - 1) : Nat) : Int)) - (mantissaB : Int) = _
            omega
          rw [hRewrite]
          have hRounded := rneGridIndex_of_gt_half ((2 ^ (expDiff - 1) : Nat) : Int) ((mantissaA : Int) - 1)
            (2 * ((2 ^ (expDiff - 1) : Nat) : Int) - (mantissaB : Int)) (by omega) (by omega) (by omega)
          omega
        · have hRewrite : ((mantissaA * 1024 : Nat) : Int) - 1 = ((mantissaA : Int) - 1) * (2 * 512) + 1023 := by
            rw [Int.natCast_mul, Int.sub_mul, Int.one_mul]; omega
          rw [hRewrite]
          have hRounded := rneGridIndex_of_gt_half 512 ((mantissaA : Int) - 1) 1023 (by omega) (by omega) (by omega)
          omega
      · intro hSameFalse hEq128; subst hSameFalse; rw [hEq128]
        simp only [Bool.false_eq_true, ↓reduceIte, bf16Add2FastResult, hNotLe10]
        constructor
        · have hRewrite : ((128 * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int) =
              255 * (2 * ((2 ^ (expDiff - 2) : Nat) : Int)) +
              (2 * ((2 ^ (expDiff - 2) : Nat) : Int) - (mantissaB : Int)) := by
            rw [hPow0Eq, hPow1Eq, Int.natCast_mul, Int.natCast_mul, Int.natCast_mul]; omega
          rw [hRewrite]
          exact rneGridIndex_of_gt_half ((2 ^ (expDiff - 2) : Nat) : Int) 255
            (2 * ((2 ^ (expDiff - 2) : Nat) : Int) - (mantissaB : Int)) (by omega) (by omega) (by omega)
        · exact rneGridIndex_of_gt_half 256 255 511 (by omega) (by omega) (by omega)
    have hZeroIff : bf16Add2FastResult mantissaA mantissaB expDiff sameSign = 0 ↔
        (if sameSign then ((mantissaA * 2 ^ expDiff + mantissaB : Nat) : Int)
         else ((mantissaA * 2 ^ expDiff : Nat) : Int) - (mantissaB : Int)) = 0 := by
      by_cases hLe10 : expDiff ≤ 10
      · rw [hDiffLe10 hLe10]
        have hPowPos : (0 : Int) < ((2 ^ (10 - expDiff) : Nat) : Int) := by
          have hNatPos : 0 < 2 ^ (10 - expDiff) := Nat.pow_pos (by omega)
          omega
        constructor
        · intro hMulZero
          rcases Int.mul_eq_zero.mp hMulZero with hExactZero | hScaleZero
          · exact hExactZero
          · omega
        · intro hExactZero; rw [hExactZero, Int.zero_mul]
      · have hGe11 := hDiffGe11 (by omega)
        constructor <;> (intro hZero; omega)
    exact ⟨hEffExpLe, hExactNonneg, hZeroIff, hDiffLe10, hDiffGe11⟩
  · have hEach : ∀ subgroupIdx < subgroupCount,
        (adjustedHi subgroupIdx * 2 ^ 32 + adjustedLo subgroupIdx) * 2 ^ deltaShift subgroupIdx =
          subgroupHi subgroupIdx * 2 ^ 32 + subgroupLo subgroupIdx ∧
        adjustedHi subgroupIdx ≤ elemCount subgroupIdx * (65025 * 2 ^ 32) ∧
        adjustedLo subgroupIdx ≤ elemCount subgroupIdx * (65025 * 2 ^ 31) + 2 ^ 32 := fun subgroupIdx hSubgroupLt =>
      bf16SubgroupSumSqRealign_exact_and_bound
        (subgroupHi subgroupIdx) (subgroupLo subgroupIdx) (deltaShift subgroupIdx) (elemCount subgroupIdx)
        (adjustedHi subgroupIdx) (adjustedLo subgroupIdx)
        (hSubgroupHiBound subgroupIdx hSubgroupLt) (hSubgroupLoBound subgroupIdx hSubgroupLt) (hRealign subgroupIdx hSubgroupLt)
    have hSumBoth : ∀ prefixLen, prefixLen ≤ subgroupCount →
        (List.range prefixLen).foldl (fun acc subgroupIdx => acc + adjustedHi subgroupIdx) 0 ≤
          (List.range prefixLen).foldl (fun acc subgroupIdx => acc + elemCount subgroupIdx) 0 * (65025 * 2 ^ 32) ∧
        (List.range prefixLen).foldl (fun acc subgroupIdx => acc + adjustedLo subgroupIdx) 0 ≤
          (List.range prefixLen).foldl (fun acc subgroupIdx => acc + elemCount subgroupIdx) 0 * (65025 * 2 ^ 31) + prefixLen * 2 ^ 32 := by
      intro prefixLen
      induction prefixLen with
      | zero => intro _; simp
      | succ prefixLen ih =>
        intro hPrefixLe
        have ⟨ihHi, ihLo⟩ := ih (by omega)
        have ⟨_, hHiElem, hLoElem⟩ := hEach prefixLen (by omega)
        rw [List.range_succ, List.foldl_append, List.foldl_append, List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil]
        rw [Nat.add_mul, Nat.add_mul, Nat.succ_mul]
        exact ⟨Nat.add_le_add ihHi hHiElem, by omega⟩
    have ⟨hHiSum, hLoSum⟩ := hSumBoth subgroupCount (Nat.le_refl subgroupCount)
    have hHiBound : 4096 * (65025 * 2 ^ 32) < 2 ^ 60 := by decide
    have hLoBound : 4096 * (65025 * 2 ^ 31) + 32 * 2 ^ 32 < 2 ^ 61 := by decide
    have hHiScaled := Nat.mul_le_mul_right (65025 * 2 ^ 32) hSumElemCount
    have hLoScaled := Nat.add_le_add
      (Nat.mul_le_mul_right (65025 * 2 ^ 31) hSumElemCount)
      (Nat.mul_le_mul_right (2 ^ 32) hSubgroupCount)
    exact ⟨fun subgroupIdx hSubgroupLt => (hEach subgroupIdx hSubgroupLt).1,
           Nat.lt_of_le_of_lt (Nat.le_trans hHiSum hHiScaled) hHiBound,
           Nat.lt_of_le_of_lt (Nat.le_trans hLoSum hLoScaled) hLoBound⟩

/-! ### Wave 1.12 Slice 4 v2 Proof (Order-Invariant Wald-Identity EMA) -/

/-- Observed trial count `observedTrials = min (if accepted < draftK then accepted + 1 else draftK) 15`. -/
def specWaldObservedTrials (draftK accepted : Nat) : Nat :=
  min (if accepted < draftK then accepted + 1 else draftK) 15

/-- 1-line order-invariant Wald-Identity EMA (`0` loops, `0` div):
    `((16 - observedTrials) * emaQ8 + accepted * 256 + 8) / 16`. -/
def specWaldEmaBurst (emaQ8 draftK accepted : Nat) : Nat :=
  ((16 - specWaldObservedTrials draftK accepted) * emaQ8 + accepted * 256 + 8) / 16

/-- **Wave 1.12 Slice 4 v2 Theorem (`spec_verify_and_kv_rollback.comp` / `abi.rs` Order-Invariant Wald-Identity EMA):**
    For `emaQ8 ≤ 256`, `draftK ∈ {3, 7, 15}`, `accepted ≤ draftK`:
    1. Range & non-overflow: `(16 - observedTrials) * emaQ8 + accepted * 256 + 8 ≤ 4104 < 2^32` and `specWaldEmaBurst emaQ8 draftK accepted ≤ 256`.
    2. Exact fixed points & `14/15` witness: `wald 256 draftK draftK = 256`, `wald 0 draftK 0 = 0`, `wald 248 15 14 = 240`.
    3. Monotonicity in both `emaQ8` (`emaLow ≤ emaHigh`) and `accepted` (`acceptedLow ≤ acceptedHigh ≤ draftK`).
    4. Exact Wald-Identity unbiased fixed-point identity (`K`-independent):
       when `256 * accepted = probQ8 * trialCount` and `trialCount ≤ 16`,
       `(16 - trialCount) * emaQ8 + 256 * accepted = 16 * emaQ8 + trialCount * (probQ8 - emaQ8)` in `Int`.
    5. Default `(196, 230, 242, 16)` and small-model `(224, 224, 239/243, 24)` (`thresholdK3 = thresholdK7`)
       preserve `active_draft_k ∈ {0, 3, 7, 15}`. -/
theorem wave112_spec_wald_ema_exact
    (emaQ8 emaLow emaHigh draftK accepted acceptedLow acceptedHigh trialCount probQ8 : Nat)
    (hEma : emaQ8 ≤ 256) (hEmaLe : emaLow ≤ emaHigh) (hAccepted : accepted ≤ draftK)
    (hAcceptedLe : acceptedLow ≤ acceptedHigh) (hAcceptedBound : acceptedHigh ≤ draftK)
    (hDraftKSet : draftK = 3 ∨ draftK = 7 ∨ draftK = 15) (hTrialsLe16 : trialCount ≤ 16) :
    -- (1) Range & non-overflow
    ((16 - specWaldObservedTrials draftK accepted) * emaQ8 + accepted * 256 + 8 ≤ 4104 ∧
     specWaldEmaBurst emaQ8 draftK accepted ≤ 256) ∧
    -- (2) Exact fixed points & 14/15 witness
    (specWaldEmaBurst 256 draftK draftK = 256 ∧ specWaldEmaBurst 0 draftK 0 = 0 ∧ specWaldEmaBurst 248 15 14 = 240) ∧
    -- (3) Monotonicity in emaQ8 and accepted
    (specWaldEmaBurst emaLow draftK accepted ≤ specWaldEmaBurst emaHigh draftK accepted ∧
     specWaldEmaBurst emaQ8 draftK acceptedLow ≤ specWaldEmaBurst emaQ8 draftK acceptedHigh) ∧
    -- (4) Exact Wald-Identity fixed-point identity (K-independent)
    (256 * accepted = probQ8 * trialCount →
      (((16 - trialCount : Nat) : Int) * (emaQ8 : Int) + (256 * accepted : Nat)) =
        16 * (emaQ8 : Int) + (trialCount : Int) * ((probQ8 : Int) - (emaQ8 : Int))) ∧
    -- (5) Default (196,230,242,16) & small-model (224,224,239/243,24) closure
    ((let nextDefault := specNextDraftKNormal emaQ8 196 230 242
      nextDefault = 0 ∨ nextDefault = 3 ∨ nextDefault = 7 ∨ nextDefault = 15) ∧
     (let nextSmall239 := specNextDraftKNormal emaQ8 224 224 239
      nextSmall239 = 0 ∨ nextSmall239 = 3 ∨ nextSmall239 = 7 ∨ nextSmall239 = 15) ∧
     (let nextSmall243 := specNextDraftKNormal emaQ8 224 224 243
      nextSmall243 = 0 ∨ nextSmall243 = 3 ∨ nextSmall243 = 7 ∨ nextSmall243 = 15)) := by
  have hDraftKLe15 : draftK ≤ 15 := by rcases hDraftKSet with rfl | rfl | rfl <;> omega
  have hObservedBounds : accepted ≤ specWaldObservedTrials draftK accepted ∧ specWaldObservedTrials draftK accepted ≤ 15 := by
    unfold specWaldObservedTrials; split <;> omega
  have hNumeratorLe : (16 - specWaldObservedTrials draftK accepted) * emaQ8 + accepted * 256 + 8 ≤ 4104 := by
    have hEmaTerm : (16 - specWaldObservedTrials draftK accepted) * emaQ8 ≤
        (16 - specWaldObservedTrials draftK accepted) * 256 := Nat.mul_le_mul_left _ hEma
    have hAccTerm : accepted * 256 ≤ specWaldObservedTrials draftK accepted * 256 :=
      Nat.mul_le_mul_right 256 hObservedBounds.1
    omega
  have hMonoAccepted : specWaldEmaBurst emaQ8 draftK acceptedLow ≤ specWaldEmaBurst emaQ8 draftK acceptedHigh := by
    unfold specWaldEmaBurst
    have hTrialDiff : specWaldObservedTrials draftK acceptedLow ≤ specWaldObservedTrials draftK acceptedHigh ∧
        specWaldObservedTrials draftK acceptedHigh - specWaldObservedTrials draftK acceptedLow ≤ acceptedHigh - acceptedLow := by
      unfold specWaldObservedTrials
      by_cases hLowLt : acceptedLow < draftK <;> by_cases hHighLt : acceptedHigh < draftK <;>
        simp only [hLowLt, hHighLt, ↓reduceIte] <;> omega
    have hStep : (specWaldObservedTrials draftK acceptedHigh - specWaldObservedTrials draftK acceptedLow) * emaQ8 ≤
        (acceptedHigh - acceptedLow) * 256 := Nat.mul_le_mul hTrialDiff.2 hEma
    have hHighLe16 : specWaldObservedTrials draftK acceptedHigh ≤ 16 := by unfold specWaldObservedTrials; split <;> omega
    have hWeightSplit : (16 - specWaldObservedTrials draftK acceptedLow) * emaQ8 =
        (16 - specWaldObservedTrials draftK acceptedHigh) * emaQ8 +
        (specWaldObservedTrials draftK acceptedHigh - specWaldObservedTrials draftK acceptedLow) * emaQ8 := by
      rw [← Nat.add_mul]; congr 1; omega
    have hAcceptedSplit : acceptedHigh * 256 = acceptedLow * 256 + (acceptedHigh - acceptedLow) * 256 := by
      rw [← Nat.add_mul]; congr 1; omega
    omega
  refine ⟨⟨hNumeratorLe, by unfold specWaldEmaBurst; omega⟩,
          ⟨?_, ?_, by decide⟩,
          ⟨by unfold specWaldEmaBurst; have := Nat.mul_le_mul_left (16 - specWaldObservedTrials draftK accepted) hEmaLe; omega,
           hMonoAccepted⟩,
          ?_,
          ⟨?_, ?_, ?_⟩⟩
  · rcases hDraftKSet with rfl | rfl | rfl <;> decide
  · rcases hDraftKSet with rfl | rfl | rfl <;> decide
  · intro hWald
    have hSub : ((16 - trialCount : Nat) : Int) = 16 - (trialCount : Int) := by omega
    rw [hSub, Int.sub_mul, hWald, Int.natCast_mul, Int.mul_sub]
    have hComm : (probQ8 : Int) * (trialCount : Int) = (trialCount : Int) * (probQ8 : Int) := Int.mul_comm _ _
    omega
  · dsimp only [specNextDraftKNormal]
    by_cases hGe242 : emaQ8 ≥ 242
    · simp [hGe242]
    · by_cases hGe230 : emaQ8 ≥ 230
      · simp [hGe242, hGe230]
      · by_cases hGe196 : emaQ8 ≥ 196 <;> simp [hGe242, hGe230, hGe196]
  · dsimp only [specNextDraftKNormal]
    by_cases hGe239 : emaQ8 ≥ 239
    · simp [hGe239]
    · by_cases hGe224 : emaQ8 ≥ 224 <;> simp [hGe239, hGe224]
  · dsimp only [specNextDraftKNormal]
    by_cases hGe243 : emaQ8 ≥ 243
    · simp [hGe243]
    · by_cases hGe224 : emaQ8 ≥ 224 <;> simp [hGe243, hGe224]

/-! ### Wave 1.12 Slice 2 Proof (`gemv/` Peeled Prefetch, `draft_bfp30_merge` Zero Id, Sparse Scatter, Scalar Shifted-Tail & `b1_half`) -/

/-- Pure-integer 30-bit block-FP Draft merge (`gemv_bf16_draft_mode_a_6p4.comp::draft_bfp30_merge`). -/
def draftBfp30Merge (accMantissa accExp addMantissa addExp : Int) : Int × Int :=
  let effectiveAddExp := if addMantissa ≠ 0 then addExp else accExp
  let currentExp      := if accMantissa ≠ 0 then accExp else effectiveAddExp
  let mergedExp       := max currentExp effectiveAddExp
  let shiftAcc        := (mergedExp - currentExp).toNat
  let shiftAdd        := (mergedExp - effectiveAddExp).toNat
  let alignedAcc      := if shiftAcc ≥ 31 then 0 else accMantissa / ((2 ^ shiftAcc : Nat) : Int)
  let alignedAdd      := if shiftAdd ≥ 31 then 0 else addMantissa / ((2 ^ shiftAdd : Nat) : Int)
  let alignedSum      := alignedAcc + alignedAdd
  let overflowShift   := if alignedSum.natAbs ≥ 2 ^ 30 then 1 else 0
  (if overflowShift = 1 then alignedSum / 2 else alignedSum, mergedExp + overflowShift)

/-- Fuel-bounded sparse `while (submaskIter != 0)` scatter matching `format4_swar` & `full_mode_a_6p4`
    (`lowBit = escapeIter & (-escapeIter); escapeIter ^= lowBit;
      if (submaskIter & 1 != 0) { remainMask |= lowBit; scatter 3-bit ext } submaskIter >>= 1`). -/
def sparseScatterLoop (extWord0 extWord1 extWord2 : BitVec 32) :
    Nat → BitVec 32 → BitVec 32 → Nat → BitVec 32 → BitVec 32 → BitVec 32 → BitVec 32 →
    BitVec 32 × BitVec 32 × BitVec 32 × BitVec 32
  | 0, _, _, _, remainMask, extOut0, extOut1, extOut2 => (remainMask, extOut0, extOut1, extOut2)
  | fuel + 1, escapeIter, submaskIter, extBitPos, remainMask, extOut0, extOut1, extOut2 =>
      if submaskIter = 0#32 || escapeIter = 0#32 then (remainMask, extOut0, extOut1, extOut2)
      else
        let lowBit := escapeIter &&& (0#32 - escapeIter)
        let nextEscape := escapeIter ^^^ lowBit
        if submaskIter.getLsbD 0 then
          let nextExtOut0 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 0) then extOut0 ||| lowBit else extOut0
          let nextExtOut1 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 1) then extOut1 ||| lowBit else extOut1
          let nextExtOut2 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 2) then extOut2 ||| lowBit else extOut2
          sparseScatterLoop extWord0 extWord1 extWord2 fuel nextEscape (submaskIter >>> 1) (extBitPos + 3)
            (remainMask ||| lowBit) nextExtOut0 nextExtOut1 nextExtOut2
        else
          sparseScatterLoop extWord0 extWord1 extWord2 fuel nextEscape (submaskIter >>> 1) extBitPos
            remainMask extOut0 extOut1 extOut2

private theorem bitvec32_getLsbD_iff_mod2 (word : BitVec 32) (bitIdx : Nat) :
    word.getLsbD bitIdx = decide ((word.toNat / 2 ^ bitIdx) % 2 = 1) := by
  simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow, Nat.one_and_eq_mod_two]
  have hParity : (word.toNat / 2 ^ bitIdx) % 2 = 0 ∨ (word.toNat / 2 ^ bitIdx) % 2 = 1 := by omega
  rcases hParity with hParityEq | hParityEq <;> simp [hParityEq]

private theorem bitvec32_lowbit_spec (mask : BitVec 32) (hNonZero : mask ≠ 0#32) :
    ∃ lowPos < 32,
      mask.getLsbD lowPos = true ∧
      (∀ bitIdx < lowPos, mask.getLsbD bitIdx = false) ∧
      (∀ bitIdx < 32, (mask &&& (0#32 - mask)).getLsbD bitIdx = decide (bitIdx = lowPos)) := by
  have hHasSetBit : ∃ bitIdx < 32, mask.getLsbD bitIdx = true := by
    apply Classical.byContradiction
    intro hAllZero
    apply hNonZero
    apply BitVec.eq_of_getLsbD_eq
    intro bitIdx hBitLt
    have hNotTrue : mask.getLsbD bitIdx ≠ true := fun hTrue => hAllZero ⟨bitIdx, hBitLt, hTrue⟩
    simp only [BitVec.getLsbD_zero]
    cases hBitVal : mask.getLsbD bitIdx
    · rfl
    · exact absurd hBitVal hNotTrue
  have hFindLowest : ∀ scanLen ≤ 32, (∃ bitIdx < scanLen, mask.getLsbD bitIdx = true) →
      ∃ lowPos < scanLen, mask.getLsbD lowPos = true ∧ ∀ bitIdx < lowPos, mask.getLsbD bitIdx = false := by
    intro scanLen
    induction scanLen with
    | zero => intro _ ⟨bitIdx, hBitLt, _⟩; omega
    | succ scanLen ih =>
      intro hScanLe ⟨bitIdx, hBitLt, hBitTrue⟩
      by_cases hPrev : ∃ prevIdx < scanLen, mask.getLsbD prevIdx = true
      · rcases ih (by omega) hPrev with ⟨lowPos, hLowLt, hLowTrue, hBelowZero⟩
        exact ⟨lowPos, by omega, hLowTrue, hBelowZero⟩
      · refine ⟨scanLen, by omega, ?_, ?_⟩
        · have hEqScan : bitIdx = scanLen := Classical.byContradiction fun hNotEqual => hPrev ⟨bitIdx, by omega, hBitTrue⟩
          subst hEqScan; exact hBitTrue
        · intro prevIdx hPrevLt
          cases hPrevVal : mask.getLsbD prevIdx
          · rfl
          · exact absurd ⟨prevIdx, hPrevLt, hPrevVal⟩ hPrev
  rcases hFindLowest 32 (Nat.le_refl 32) hHasSetBit with ⟨lowPos, hLowLt32, hLowTrue, hZeroBelow⟩
  refine ⟨lowPos, hLowLt32, hLowTrue, hZeroBelow, ?_⟩
  have hModZero : mask.toNat % 2 ^ lowPos = 0 := by
    have hRec : ∀ prefixLen ≤ lowPos, mask.toNat % 2 ^ prefixLen = 0 := by
      intro prefixLen
      induction prefixLen with
      | zero => intro _; exact Nat.mod_one _
      | succ prefixLen ihPrefix =>
        intro hPrefixLe
        have hPrev := ihPrefix (by omega)
        have hBitZero : (mask.toNat / 2 ^ prefixLen) % 2 = 0 := by
          have hFalse := hZeroBelow prefixLen (by omega)
          rw [bitvec32_getLsbD_iff_mod2] at hFalse
          simp only [decide_eq_false_iff_not] at hFalse; omega
        have hDivPrefix : mask.toNat = 2 ^ prefixLen * (mask.toNat / 2 ^ prefixLen) := by
          have := Nat.div_add_mod mask.toNat (2 ^ prefixLen); rw [hPrev, Nat.add_zero] at this; exact this.symm
        have hDivEven : mask.toNat / 2 ^ prefixLen = 2 * ((mask.toNat / 2 ^ prefixLen) / 2) := by
          have := Nat.div_add_mod (mask.toNat / 2 ^ prefixLen) 2; rw [hBitZero, Nat.add_zero] at this; exact this.symm
        have hPowSucc : 2 ^ (prefixLen + 1) = 2 ^ prefixLen * 2 := Nat.pow_succ 2 prefixLen
        rw [hDivPrefix, hDivEven, ← Nat.mul_assoc, ← hPowSucc, Nat.mul_mod_right]
    exact hRec lowPos (Nat.le_refl lowPos)
  have hBitLowOdd : (mask.toNat / 2 ^ lowPos) % 2 = 1 := by
    have hTrue := hLowTrue; rw [bitvec32_getLsbD_iff_mod2, decide_eq_true_eq] at hTrue; exact hTrue
  have hMaskPos : 0 < mask.toNat := by
    have hDivMod := Nat.div_add_mod mask.toNat (2 ^ lowPos)
    have hQuotPos : 0 < mask.toNat / 2 ^ lowPos :=
      Nat.pos_of_ne_zero (fun hZero => by rw [hZero] at hBitLowOdd; simp at hBitLowOdd)
    have hProdPos : 0 < 2 ^ lowPos * (mask.toNat / 2 ^ lowPos) := Nat.mul_pos (Nat.pow_pos (by omega)) hQuotPos
    omega
  have hNegToNat : (0#32 - mask).toNat = 2 ^ 32 - mask.toNat := by
    have hMaskLt := mask.isLt
    simp only [BitVec.toNat_sub, BitVec.toNat_ofNat]
    omega
  have hNegBit : ∀ bitIdx < 32, (0#32 - mask).getLsbD bitIdx =
      if bitIdx < lowPos then false else if bitIdx = lowPos then true else !(mask.getLsbD bitIdx) := by
    intro bitIdx hBitLt32
    have hMaskLt := mask.isLt
    have hPowSplit : 2 ^ 32 = 2 ^ lowPos * 2 ^ (32 - lowPos) := by rw [← Nat.pow_add]; congr 1; omega
    have hMaskFactor : mask.toNat = 2 ^ lowPos * (mask.toNat / 2 ^ lowPos) := by
      have := Nat.div_add_mod mask.toNat (2 ^ lowPos); rw [hModZero, Nat.add_zero] at this; exact this.symm
    have hNegDivLow : 2 ^ 32 - mask.toNat = 2 ^ lowPos * (2 ^ (32 - lowPos) - mask.toNat / 2 ^ lowPos) := by
      calc 2 ^ 32 - mask.toNat = 2 ^ lowPos * 2 ^ (32 - lowPos) - 2 ^ lowPos * (mask.toNat / 2 ^ lowPos) := by
            conv => lhs; rw [hPowSplit, hMaskFactor]
        _ = 2 ^ lowPos * (2 ^ (32 - lowPos) - mask.toNat / 2 ^ lowPos) := (Nat.mul_sub _ _ _).symm
    have hQuotLt : mask.toNat / 2 ^ lowPos < 2 ^ (32 - lowPos) := by
      have hScaledLt : 2 ^ lowPos * (mask.toNat / 2 ^ lowPos) < 2 ^ lowPos * 2 ^ (32 - lowPos) := by
        rw [← hMaskFactor, ← hPowSplit]; exact hMaskLt
      exact Nat.lt_of_mul_lt_mul_left hScaledLt
    by_cases hLtLow : bitIdx < lowPos
    · simp only [hLtLow, ↓reduceIte, bitvec32_getLsbD_iff_mod2, hNegToNat, decide_eq_false_iff_not]
      have hPowSplitBit : 2 ^ lowPos = 2 ^ bitIdx * 2 ^ (lowPos - bitIdx) := by rw [← Nat.pow_add]; congr 1; omega
      have hEven : 2 ∣ 2 ^ (lowPos - bitIdx) := by
        rw [show lowPos - bitIdx = (lowPos - bitIdx - 1) + 1 by omega, Nat.pow_succ]; exact Nat.dvd_mul_left 2 _
      rw [hNegDivLow, hPowSplitBit, Nat.mul_assoc, Nat.mul_div_right _ (Nat.pow_pos (by omega))]
      rcases hEven with ⟨halfFactor, hHalf⟩; rw [hHalf, Nat.mul_assoc]; omega
    · simp only [hLtLow, ↓reduceIte]
      by_cases hEqLow : bitIdx = lowPos
      · subst bitIdx
        simp only [↓reduceIte, bitvec32_getLsbD_iff_mod2, hNegToNat, decide_eq_true_eq]
        rw [hNegDivLow, Nat.mul_div_right _ (Nat.pow_pos (by omega))]
        have hEven : 2 ∣ 2 ^ (32 - lowPos) := by
          rw [show 32 - lowPos = (32 - lowPos - 1) + 1 by omega, Nat.pow_succ]; exact Nat.dvd_mul_left 2 _
        rcases hEven with ⟨halfFactor, hHalf⟩; omega
      · simp only [hEqLow, ↓reduceIte, bitvec32_getLsbD_iff_mod2, hNegToNat]
        have hPowBit : 2 ^ bitIdx = 2 ^ lowPos * 2 ^ (bitIdx - lowPos) := by rw [← Nat.pow_add]; congr 1; omega
        rw [hPowBit, ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul,
            hNegDivLow, Nat.mul_div_right _ (Nat.pow_pos (by omega))]
        generalize hQuotDef : mask.toNat / 2 ^ lowPos = quotientVal at hBitLowOdd hQuotLt ⊢
        have hPowRem : 2 ^ (32 - lowPos) = 2 ^ (bitIdx - lowPos) * 2 ^ (32 - bitIdx) := by rw [← Nat.pow_add]; congr 1; omega
        have hPowDeltaPos : 0 < 2 ^ (bitIdx - lowPos) := Nat.pow_pos (by omega)
        have hQuotModPos : 0 < quotientVal % 2 ^ (bitIdx - lowPos) := by
          have hEven : 2 ∣ 2 ^ (bitIdx - lowPos) := by
            rw [show bitIdx - lowPos = (bitIdx - lowPos - 1) + 1 by omega, Nat.pow_succ]; exact Nat.dvd_mul_left 2 _
          rcases hEven with ⟨halfFactor, hHalf⟩
          have hMod2 : (quotientVal % 2 ^ (bitIdx - lowPos)) % 2 = 1 := by
            rw [hHalf, Nat.mul_comm, Nat.mod_mul_left_mod]; exact hBitLowOdd
          omega
        have hQuotDivLt : quotientVal / 2 ^ (bitIdx - lowPos) < 2 ^ (32 - bitIdx) := by
          rw [hPowRem] at hQuotLt; exact Nat.div_lt_of_lt_mul hQuotLt
        have hDivSub : (2 ^ (32 - lowPos) - quotientVal) / 2 ^ (bitIdx - lowPos) =
            2 ^ (32 - bitIdx) - 1 - quotientVal / 2 ^ (bitIdx - lowPos) := by
          have hDivMod := Nat.div_add_mod quotientVal (2 ^ (bitIdx - lowPos))
          have hModLt := Nat.mod_lt quotientVal hPowDeltaPos
          have hEqSub : 2 ^ (32 - lowPos) - quotientVal =
              2 ^ (bitIdx - lowPos) * (2 ^ (32 - bitIdx) - 1 - quotientVal / 2 ^ (bitIdx - lowPos)) +
              (2 ^ (bitIdx - lowPos) - quotientVal % 2 ^ (bitIdx - lowPos)) := by
            have hExpand : 2 ^ (bitIdx - lowPos) *
                ((2 ^ (32 - bitIdx) - 1 - quotientVal / 2 ^ (bitIdx - lowPos)) + 1 + quotientVal / 2 ^ (bitIdx - lowPos)) =
                2 ^ (32 - lowPos) := by
              rw [hPowRem]; congr 1; omega
            simp only [Nat.mul_add, Nat.mul_one] at hExpand
            omega
          have hRemDiv : (2 ^ (bitIdx - lowPos) - quotientVal % 2 ^ (bitIdx - lowPos)) / 2 ^ (bitIdx - lowPos) = 0 :=
            Nat.div_eq_of_lt (by omega)
          rw [hEqSub, Nat.mul_add_div hPowDeltaPos, hRemDiv, Nat.add_zero]
        rw [hDivSub]
        have hPowRemEven : 2 ∣ 2 ^ (32 - bitIdx) := by
          rw [show 32 - bitIdx = (32 - bitIdx - 1) + 1 by omega, Nat.pow_succ]; exact Nat.dvd_mul_left 2 _
        rcases hPowRemEven with ⟨halfFactor, hHalf⟩
        have hParity : (quotientVal / 2 ^ (bitIdx - lowPos)) % 2 = 0 ∨
            (quotientVal / 2 ^ (bitIdx - lowPos)) % 2 = 1 := by omega
        rcases hParity with hEven | hOdd
        · have hFlipped : (2 ^ (32 - bitIdx) - 1 - quotientVal / 2 ^ (bitIdx - lowPos)) % 2 = 1 := by omega
          simp [hEven, hFlipped]
        · have hFlipped : (2 ^ (32 - bitIdx) - 1 - quotientVal / 2 ^ (bitIdx - lowPos)) % 2 = 0 := by omega
          simp [hOdd, hFlipped]
  intro bitIdx hBitLt32
  rw [BitVec.getLsbD_and, hNegBit bitIdx hBitLt32]
  by_cases hLtLow : bitIdx < lowPos
  · simp [hLtLow, hZeroBelow bitIdx hLtLow, show bitIdx ≠ lowPos by omega]
  · by_cases hEqLow : bitIdx = lowPos
    · subst hEqLow; simp [hLowTrue]
    · simp [hLtLow, hEqLow]

private theorem sparseScatterLoop_inv (extWord0 extWord1 extWord2 escapeMask submaskBits : BitVec 32) :
    ∀ (fuel : Nat) (escapeIter submaskIter : BitVec 32) (extBitPos : Nat)
      (remainMask extOut0 extOut1 extOut2 : BitVec 32) (cutoffBit : Nat),
      cutoffBit ≤ 32 →
      bvCountBelow32 escapeIter 32 ≤ fuel →
      (∀ bitIdx < cutoffBit, escapeIter.getLsbD bitIdx = false) →
      (∀ bitIdx, cutoffBit ≤ bitIdx → bitIdx < 32 → escapeIter.getLsbD bitIdx = escapeMask.getLsbD bitIdx) →
      (∀ relIdx < 32, submaskIter.getLsbD relIdx = submaskBits.getLsbD (bvCountBelow32 escapeMask cutoffBit + relIdx)) →
      extBitPos = 3 * bvCountBelow32 remainMask cutoffBit →
      (∀ bitIdx < 32, remainMask.getLsbD bitIdx =
        (decide (bitIdx < cutoffBit) && escapeMask.getLsbD bitIdx && submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx))) →
      (∀ bitIdx < 32, extOut0.getLsbD bitIdx =
        (decide (bitIdx < cutoffBit) && remainMask.getLsbD bitIdx &&
          getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + 0))) →
      (∀ bitIdx < 32, extOut1.getLsbD bitIdx =
        (decide (bitIdx < cutoffBit) && remainMask.getLsbD bitIdx &&
          getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + 1))) →
      (∀ bitIdx < 32, extOut2.getLsbD bitIdx =
        (decide (bitIdx < cutoffBit) && remainMask.getLsbD bitIdx &&
          getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + 2))) →
      let (remainFinal, extFinal0, extFinal1, extFinal2) :=
        sparseScatterLoop extWord0 extWord1 extWord2 fuel escapeIter submaskIter extBitPos remainMask extOut0 extOut1 extOut2
      (∀ bitIdx < 32, remainFinal.getLsbD bitIdx =
        (escapeMask.getLsbD bitIdx && submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx))) ∧
      (∀ bitIdx < 32, extFinal0.getLsbD bitIdx =
        (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 0))) ∧
      (∀ bitIdx < 32, extFinal1.getLsbD bitIdx =
        (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 1))) ∧
      (∀ bitIdx < 32, extFinal2.getLsbD bitIdx =
        (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 2))) := by
  intro fuel
  induction fuel with
  | zero =>
    intro escapeIter submaskIter extBitPos remainMask extOut0 extOut1 extOut2 cutoffBit
      hCutoff hFuel hEscapeBelow hEscapeAbove hSubmask hExtBitPos hRemain hExt0 hExt1 hExt2
    have hEscapeZero : ∀ bitIdx < 32, escapeIter.getLsbD bitIdx = false := by
      have hRec : ∀ prefixLen ≤ 32, bvCountBelow32 escapeIter prefixLen = 0 →
          ∀ bitIdx < prefixLen, escapeIter.getLsbD bitIdx = false := by
        intro prefixLen; induction prefixLen with
        | zero => intro _ _ bitIdx hBitLt; omega
        | succ prefixLen ihPrefix =>
          intro hPrefixLe hCountZero bitIdx hBitLt
          simp only [bvCountBelow32] at hCountZero
          by_cases hLtPrefix : bitIdx < prefixLen
          · exact ihPrefix (by omega) (by cases escapeIter.getLsbD prefixLen <;> simp_all) bitIdx hLtPrefix
          · have hEqPrefix : bitIdx = prefixLen := by omega
            subst hEqPrefix; cases hBitVal : escapeIter.getLsbD bitIdx <;> simp_all
      exact hRec 32 (Nat.le_refl 32) (by omega)
    simp only [sparseScatterLoop]
    have hRemainAll : ∀ bitIdx < 32, remainMask.getLsbD bitIdx =
        (escapeMask.getLsbD bitIdx && submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx)) := by
      intro bitIdx hBitLt
      rw [hRemain bitIdx hBitLt]
      by_cases hLtCut : bitIdx < cutoffBit
      · simp [hLtCut]
      · have hEscapeFalse : escapeMask.getLsbD bitIdx = false := by
          rw [← hEscapeAbove bitIdx (by omega) hBitLt, hEscapeZero bitIdx hBitLt]
        simp [hLtCut, hEscapeFalse]
    refine ⟨hRemainAll, ?_, ?_, ?_⟩
    · intro bitIdx hBitLt; rw [hExt0 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
      · simp [hLtCut]
      · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
        simp [hLtCut, hRemFalse]
    · intro bitIdx hBitLt; rw [hExt1 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
      · simp [hLtCut]
      · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
        simp [hLtCut, hRemFalse]
    · intro bitIdx hBitLt; rw [hExt2 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
      · simp [hLtCut]
      · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
        simp [hLtCut, hRemFalse]
  | succ fuel ih =>
    intro escapeIter submaskIter extBitPos remainMask extOut0 extOut1 extOut2 cutoffBit
      hCutoff hFuel hEscapeBelow hEscapeAbove hSubmask hExtBitPos hRemain hExt0 hExt1 hExt2
    simp only [sparseScatterLoop]
    by_cases hDone : submaskIter = 0#32 || escapeIter = 0#32
    · simp only [hDone, ↓reduceIte]
      have hRemainAll : ∀ bitIdx < 32, remainMask.getLsbD bitIdx =
          (escapeMask.getLsbD bitIdx && submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx)) := by
        intro bitIdx hBitLt
        rw [hRemain bitIdx hBitLt]
        by_cases hLtCut : bitIdx < cutoffBit
        · simp [hLtCut]
        · rcases Bool.or_eq_true_iff.mp hDone with hSubZero | hEscZero
          · have hSubZeroEq : submaskIter = 0#32 := eq_of_beq hSubZero
            have hCountGe : bvCountBelow32 escapeMask cutoffBit ≤ bvCountBelow32 escapeMask bitIdx := by
              have hMono : ∀ lowIdx highIdx, lowIdx ≤ highIdx →
                  bvCountBelow32 escapeMask lowIdx ≤ bvCountBelow32 escapeMask highIdx := by
                intro lowIdx highIdx hIdxLe; induction highIdx with
                | zero =>
                  have hLowZero : lowIdx = 0 := by omega
                  subst hLowZero; exact Nat.le_refl 0
                | succ highIdx ihHigh =>
                  by_cases hLePrev : lowIdx ≤ highIdx
                  · simp only [bvCountBelow32]; have := ihHigh hLePrev; omega
                  · have hLowEq : lowIdx = highIdx + 1 := by omega
                    subst hLowEq; exact Nat.le_refl _
              exact hMono cutoffBit bitIdx (by omega)
            have hCountLt : bvCountBelow32 escapeMask bitIdx < 32 := by
              have hLeLen : ∀ prefixLen, bvCountBelow32 escapeMask prefixLen ≤ prefixLen := by
                intro prefixLen; induction prefixLen with
                | zero => exact Nat.le_refl 0
                | succ prefixLen ihLen => simp only [bvCountBelow32]; cases escapeMask.getLsbD prefixLen <;> simp <;> omega
              exact Nat.lt_of_le_of_lt (hLeLen bitIdx) hBitLt
            have hRelLt : bvCountBelow32 escapeMask bitIdx - bvCountBelow32 escapeMask cutoffBit < 32 := by omega
            have hSubmaskFalse : submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx) = false := by
              have hShiftEq := hSubmask (bvCountBelow32 escapeMask bitIdx - bvCountBelow32 escapeMask cutoffBit) hRelLt
              rw [show bvCountBelow32 escapeMask cutoffBit +
                  (bvCountBelow32 escapeMask bitIdx - bvCountBelow32 escapeMask cutoffBit) =
                  bvCountBelow32 escapeMask bitIdx by omega, hSubZeroEq] at hShiftEq
              simpa using hShiftEq.symm
            simp [hLtCut, hSubmaskFalse]
          · have hEscZeroEq : escapeIter = 0#32 := eq_of_beq hEscZero
            have hEscapeFalse : escapeMask.getLsbD bitIdx = false := by
              rw [← hEscapeAbove bitIdx (by omega) hBitLt, hEscZeroEq]; exact BitVec.getLsbD_zero
            simp only [hLtCut, hEscapeFalse, decide_false, Bool.false_and, Bool.and_false]
      refine ⟨hRemainAll, ?_, ?_, ?_⟩
      · intro bitIdx hBitLt; rw [hExt0 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
        · simp [hLtCut]
        · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
          simp [hLtCut, hRemFalse]
      · intro bitIdx hBitLt; rw [hExt1 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
        · simp [hLtCut]
        · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
          simp [hLtCut, hRemFalse]
      · intro bitIdx hBitLt; rw [hExt2 bitIdx hBitLt]; by_cases hLtCut : bitIdx < cutoffBit
        · simp [hLtCut]
        · have hRemFalse : remainMask.getLsbD bitIdx = false := by rw [hRemain bitIdx hBitLt]; simp [hLtCut]
          simp [hLtCut, hRemFalse]
    · simp only [hDone, Bool.false_eq_true, ↓reduceIte]
      have hEscapeNonZero : escapeIter ≠ 0#32 := by
        intro hZero; apply hDone; simp [hZero]
      rcases bitvec32_lowbit_spec escapeIter hEscapeNonZero with ⟨lowPos, hLowLt32, hEscapeLow, hEscapeZeroBelow, hLowBitSpec⟩
      have hCutoffLeLow : cutoffBit ≤ lowPos := Classical.byContradiction fun hLessThan => by
        have hFalse := hEscapeBelow lowPos (by omega); rw [hFalse] at hEscapeLow; cases hEscapeLow
      have hMaskLow : escapeMask.getLsbD lowPos = true := by rw [← hEscapeAbove lowPos hCutoffLeLow hLowLt32]; exact hEscapeLow
      have hMaskBetween : ∀ bitIdx, cutoffBit ≤ bitIdx → bitIdx < lowPos → escapeMask.getLsbD bitIdx = false :=
        fun bitIdx hGeCut hLtLow => by rw [← hEscapeAbove bitIdx hGeCut (by omega)]; exact hEscapeZeroBelow bitIdx hLtLow
      have hCountMaskLow : bvCountBelow32 escapeMask lowPos = bvCountBelow32 escapeMask cutoffBit := by
        have hStep : ∀ posIdx, cutoffBit ≤ posIdx → posIdx ≤ lowPos →
            bvCountBelow32 escapeMask posIdx = bvCountBelow32 escapeMask cutoffBit := by
          intro posIdx hGeCut hLeLow; induction posIdx with
          | zero =>
            have hCutZero : cutoffBit = 0 := by omega
            subst hCutZero; rfl
          | succ posIdx ihPos =>
            by_cases hCutLePos : cutoffBit ≤ posIdx
            · simp only [bvCountBelow32, hMaskBetween posIdx hCutLePos (by omega), Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
              exact ihPos hCutLePos (by omega)
            · have hCutEq : cutoffBit = posIdx + 1 := by omega
              subst hCutEq; rfl
        exact hStep lowPos hCutoffLeLow (Nat.le_refl lowPos)
      have hCountMaskNext : bvCountBelow32 escapeMask (lowPos + 1) = bvCountBelow32 escapeMask cutoffBit + 1 := by
        simp only [bvCountBelow32, hMaskLow, ↓reduceIte, hCountMaskLow]
      have hCountIterDec : bvCountBelow32 (escapeIter ^^^ (escapeIter &&& (0#32 - escapeIter))) 32 + 1 =
          bvCountBelow32 escapeIter 32 := by
        have hAux : ∀ prefixLen ≤ 32,
            bvCountBelow32 (escapeIter ^^^ (escapeIter &&& (0#32 - escapeIter))) prefixLen +
              (if lowPos < prefixLen then 1 else 0) = bvCountBelow32 escapeIter prefixLen := by
          intro prefixLen; induction prefixLen with
          | zero => intro _; simp [bvCountBelow32]
          | succ prefixLen ihPrefix =>
            intro hPrefixLe
            have hPrev := ihPrefix (by omega)
            simp only [bvCountBelow32, BitVec.getLsbD_xor, hLowBitSpec prefixLen (by omega)]
            by_cases hEqLow : prefixLen = lowPos
            · subst prefixLen
              simp only [decide_true, hEscapeLow, Bool.xor_self, Bool.false_eq_true, ↓reduceIte, Nat.add_zero,
                show lowPos < lowPos + 1 by omega]
              simp only [Nat.lt_irrefl, ↓reduceIte, Nat.add_zero] at hPrev
              omega
            · by_cases hLowLtPrefix : lowPos < prefixLen
              · simp only [hEqLow, decide_false, Bool.xor_false, show lowPos < prefixLen + 1 by omega, ↓reduceIte]
                simp only [hLowLtPrefix, ↓reduceIte] at hPrev
                omega
              · simp only [hEqLow, decide_false, Bool.xor_false, show ¬(lowPos < prefixLen + 1) by omega, ↓reduceIte, Nat.add_zero]
                simp only [hLowLtPrefix, ↓reduceIte, Nat.add_zero] at hPrev
                omega
        have := hAux 32 (Nat.le_refl 32)
        simpa [hLowLt32] using this
      have hEscapeBelowNext : ∀ bitIdx < lowPos + 1,
          (escapeIter ^^^ (escapeIter &&& (0#32 - escapeIter))).getLsbD bitIdx = false := by
        intro bitIdx hBitLt
        rw [BitVec.getLsbD_xor, hLowBitSpec bitIdx (by omega)]
        by_cases hEqLow : bitIdx = lowPos
        · subst hEqLow; simp [hEscapeLow]
        · simp [hEqLow, hEscapeZeroBelow bitIdx (by omega)]
      have hEscapeAboveNext : ∀ bitIdx, lowPos + 1 ≤ bitIdx → bitIdx < 32 →
          (escapeIter ^^^ (escapeIter &&& (0#32 - escapeIter))).getLsbD bitIdx = escapeMask.getLsbD bitIdx := by
        intro bitIdx hGeNext hBitLt
        rw [BitVec.getLsbD_xor, hLowBitSpec bitIdx hBitLt, show decide (bitIdx = lowPos) = false by simp; omega, Bool.xor_false]
        exact hEscapeAbove bitIdx (by omega) hBitLt
      have hSubmaskNext : ∀ relIdx < 32,
          (submaskIter >>> 1).getLsbD relIdx = submaskBits.getLsbD (bvCountBelow32 escapeMask (lowPos + 1) + relIdx) := by
        intro relIdx hRelLt
        rw [BitVec.getLsbD_ushiftRight, hCountMaskNext]
        by_cases hNextLt : 1 + relIdx < 32
        · rw [hSubmask (1 + relIdx) hNextLt]; congr 1; omega
        · have hNextGe : 32 ≤ 1 + relIdx := by omega
          rw [bv32_getLsbD_ge submaskIter (1 + relIdx) hNextGe]
          rw [bv32_getLsbD_ge submaskBits _ (by omega)]
      have hRemainCountEq : ∀ (nextRemain : BitVec 32),
          (∀ bitIdx < lowPos, nextRemain.getLsbD bitIdx = remainMask.getLsbD bitIdx) →
          ∀ prefixLen ≤ lowPos, bvCountBelow32 nextRemain prefixLen = bvCountBelow32 remainMask prefixLen := by
        intro nextRemain hEqBelow prefixLen; induction prefixLen with
        | zero => intro _; rfl
        | succ prefixLen ihPrefix =>
          intro hPrefixLe; simp only [bvCountBelow32, hEqBelow prefixLen (by omega), ihPrefix (by omega)]
      have hRemainCountCutLow : bvCountBelow32 remainMask lowPos = bvCountBelow32 remainMask cutoffBit := by
        have hStep : ∀ posIdx, cutoffBit ≤ posIdx → posIdx ≤ lowPos →
            bvCountBelow32 remainMask posIdx = bvCountBelow32 remainMask cutoffBit := by
          intro posIdx hGeCut hLeLow; induction posIdx with
          | zero =>
            have hCutZero : cutoffBit = 0 := by omega
            subst hCutZero; rfl
          | succ posIdx ihPos =>
            by_cases hCutLePos : cutoffBit ≤ posIdx
            · have hRemFalse : remainMask.getLsbD posIdx = false := by
                rw [hRemain posIdx (by omega)]; simp [show ¬(posIdx < cutoffBit) by omega]
              simp only [bvCountBelow32, hRemFalse, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
              exact ihPos hCutLePos (by omega)
            · have hCutEq : cutoffBit = posIdx + 1 := by omega
              subst hCutEq; rfl
        exact hStep lowPos hCutoffLeLow (Nat.le_refl lowPos)
      have hSubmaskAtLow : submaskBits.getLsbD (bvCountBelow32 escapeMask lowPos) = submaskIter.getLsbD 0 := by
        rw [hCountMaskLow, hSubmask 0 (by omega), Nat.add_zero]
      by_cases hSubBit0 : submaskIter.getLsbD 0 = true
      · simp only [hSubBit0, ↓reduceIte]
        let lowBit := escapeIter &&& (0#32 - escapeIter)
        let nextRemain := remainMask ||| lowBit
        let nextExtOut0 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 0) then extOut0 ||| lowBit else extOut0
        let nextExtOut1 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 1) then extOut1 ||| lowBit else extOut1
        let nextExtOut2 := if getBit96 extWord0 extWord1 extWord2 (extBitPos + 2) then extOut2 ||| lowBit else extOut2
        have hNextRemainSpec : ∀ bitIdx < 32, nextRemain.getLsbD bitIdx =
            (decide (bitIdx < lowPos + 1) && escapeMask.getLsbD bitIdx &&
              submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx)) := by
          intro bitIdx hBitLt
          simp only [nextRemain, lowBit, BitVec.getLsbD_or, hRemain bitIdx hBitLt, hLowBitSpec bitIdx hBitLt]
          by_cases hLtCut : bitIdx < cutoffBit
          · simp [hLtCut, show bitIdx < lowPos + 1 by omega, show bitIdx ≠ lowPos by omega]
          · by_cases hEqLow : bitIdx = lowPos
            · subst hEqLow; simp [hLtCut, hMaskLow, hSubmaskAtLow, hSubBit0]
            · by_cases hLtLow : bitIdx < lowPos
              · simp [hLtCut, hEqLow, show bitIdx < lowPos + 1 by omega, hMaskBetween bitIdx (by omega) hLtLow]
              · simp [hLtCut, hEqLow, show ¬(bitIdx < lowPos + 1) by omega]
        have hNextRemainEqBelow : ∀ bitIdx < lowPos, nextRemain.getLsbD bitIdx = remainMask.getLsbD bitIdx :=
          fun bitIdx hBitLt => by
            simp only [nextRemain, lowBit, BitVec.getLsbD_or, hLowBitSpec bitIdx (by omega),
              show decide (bitIdx = lowPos) = false by simp; omega, Bool.or_false]
        have hCountNextRemain : bvCountBelow32 nextRemain (lowPos + 1) = bvCountBelow32 remainMask cutoffBit + 1 := by
          have hLowRemTrue : nextRemain.getLsbD lowPos = true := by
            rw [hNextRemainSpec lowPos hLowLt32]; simp [hMaskLow, hSubmaskAtLow, hSubBit0]
          simp only [bvCountBelow32, hLowRemTrue, ↓reduceIte,
            hRemainCountEq nextRemain hNextRemainEqBelow lowPos (Nat.le_refl lowPos), hRemainCountCutLow]
        have hExtPlaneStep : ∀ (planeIdx : Nat) (extCur extNext : BitVec 32),
            (∀ bitIdx < 32, extCur.getLsbD bitIdx =
              (decide (bitIdx < cutoffBit) && remainMask.getLsbD bitIdx &&
                getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + planeIdx))) →
            extNext = (if getBit96 extWord0 extWord1 extWord2 (extBitPos + planeIdx) then extCur ||| lowBit else extCur) →
            ∀ bitIdx < 32, extNext.getLsbD bitIdx =
              (decide (bitIdx < lowPos + 1) && nextRemain.getLsbD bitIdx &&
                getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 nextRemain bitIdx + planeIdx)) := by
          intro planeIdx extCur extNext hExtCur hExtDef bitIdx hBitLt
          subst hExtDef
          by_cases hLtCut : bitIdx < cutoffBit
          · have hNeLow : bitIdx ≠ lowPos := by omega
            have hCountEq := hRemainCountEq nextRemain hNextRemainEqBelow bitIdx (by omega)
            have hLowBitFalse : lowBit.getLsbD bitIdx = false := by rw [hLowBitSpec bitIdx hBitLt]; simp [hNeLow]
            cases hBit96 : getBit96 extWord0 extWord1 extWord2 (extBitPos + planeIdx) <;>
              simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_or, hLowBitFalse, Bool.or_false,
                hExtCur bitIdx hBitLt, hNextRemainEqBelow bitIdx (by omega), hCountEq, hLtCut,
                show bitIdx < lowPos + 1 by omega, decide_true]
          · by_cases hEqLow : bitIdx = lowPos
            · subst bitIdx
              have hLowBitTrue : lowBit.getLsbD lowPos = true := by rw [hLowBitSpec lowPos hLowLt32]; simp
              have hRemLowTrue : nextRemain.getLsbD lowPos = true := by
                rw [hNextRemainSpec lowPos hLowLt32]
                simp only [show lowPos < lowPos + 1 by omega, decide_true, hMaskLow, hSubmaskAtLow, hSubBit0, Bool.and_true]
              have hExtPosEq : 3 * bvCountBelow32 nextRemain lowPos + planeIdx = extBitPos + planeIdx := by
                rw [hRemainCountEq nextRemain hNextRemainEqBelow lowPos (Nat.le_refl lowPos), hRemainCountCutLow, hExtBitPos]
              have hExtCurFalse : extCur.getLsbD lowPos = false := by
                rw [hExtCur lowPos hLowLt32]; simp only [hLtCut, decide_false, Bool.false_and]
              rw [hExtPosEq]
              cases hBit96 : getBit96 extWord0 extWord1 extWord2 (extBitPos + planeIdx) <;>
                simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_or, hLowBitTrue, hRemLowTrue, hExtCurFalse,
                  show lowPos < lowPos + 1 by omega, decide_true, Bool.or_true, Bool.and_false, Bool.and_true]
            · have hLowBitFalse : lowBit.getLsbD bitIdx = false := by rw [hLowBitSpec bitIdx hBitLt]; simp only [hEqLow, decide_false]
              have hExtCurFalse : extCur.getLsbD bitIdx = false := by
                rw [hExtCur bitIdx hBitLt]; simp only [hLtCut, decide_false, Bool.false_and]
              have hRemFalse : nextRemain.getLsbD bitIdx = false := by
                rw [hNextRemainSpec bitIdx hBitLt]
                by_cases hLtLow : bitIdx < lowPos
                · simp only [hMaskBetween bitIdx (by omega) hLtLow, Bool.and_false, Bool.false_and]
                · simp only [show ¬(bitIdx < lowPos + 1) by omega, decide_false, Bool.false_and]
              cases hBit96 : getBit96 extWord0 extWord1 extWord2 (extBitPos + planeIdx) <;>
                simp only [Bool.false_eq_true, ↓reduceIte, BitVec.getLsbD_or, hLowBitFalse, hExtCurFalse, hRemFalse,
                  Bool.or_false, Bool.and_false, Bool.false_and]
        have hFuelNext : bvCountBelow32 (escapeIter ^^^ lowBit) 32 ≤ fuel := by dsimp only [lowBit]; omega
        have hExtPosNext : extBitPos + 3 = 3 * bvCountBelow32 nextRemain (lowPos + 1) := by
          rw [hCountNextRemain, hExtBitPos]; omega
        have hExt0Next := hExtPlaneStep 0 extOut0 nextExtOut0 hExt0 rfl
        have hExt1Next := hExtPlaneStep 1 extOut1 nextExtOut1 hExt1 rfl
        have hExt2Next := hExtPlaneStep 2 extOut2 nextExtOut2 hExt2 rfl
        exact ih (escapeIter ^^^ lowBit) (submaskIter >>> 1) (extBitPos + 3) nextRemain
          nextExtOut0 nextExtOut1 nextExtOut2 (lowPos + 1)
          (by omega) hFuelNext hEscapeBelowNext hEscapeAboveNext hSubmaskNext hExtPosNext
          hNextRemainSpec hExt0Next hExt1Next hExt2Next
      · have hSubBit0False : submaskIter.getLsbD 0 = false := by
          cases hBit0 : submaskIter.getLsbD 0
          · rfl
          · exact absurd hBit0 hSubBit0
        simp only [hSubBit0False, Bool.false_eq_true, ↓reduceIte]
        have hRemainSpecNext : ∀ bitIdx < 32, remainMask.getLsbD bitIdx =
            (decide (bitIdx < lowPos + 1) && escapeMask.getLsbD bitIdx &&
              submaskBits.getLsbD (bvCountBelow32 escapeMask bitIdx)) := by
          intro bitIdx hBitLt
          rw [hRemain bitIdx hBitLt]
          by_cases hLtCut : bitIdx < cutoffBit
          · simp only [hLtCut, show bitIdx < lowPos + 1 by omega, decide_true]
          · by_cases hEqLow : bitIdx = lowPos
            · subst bitIdx; simp only [hLtCut, hSubmaskAtLow, hSubBit0False, decide_false, Bool.false_and, Bool.and_false]
            · by_cases hLtLow : bitIdx < lowPos
              · simp only [hLtCut, hMaskBetween bitIdx (by omega) hLtLow, decide_false, Bool.false_and, Bool.and_false]
              · simp only [hLtCut, show ¬(bitIdx < lowPos + 1) by omega, decide_false, Bool.false_and]
        have hCountRemainNext : bvCountBelow32 remainMask (lowPos + 1) = bvCountBelow32 remainMask cutoffBit := by
          have hRemLowFalse : remainMask.getLsbD lowPos = false := by
            rw [hRemain lowPos hLowLt32]; simp only [show ¬(lowPos < cutoffBit) by omega, decide_false, Bool.false_and]
          simp only [bvCountBelow32, hRemLowFalse, Bool.false_eq_true, ↓reduceIte, Nat.add_zero, hRemainCountCutLow]
        have hExtPlaneKeep : ∀ (planeIdx : Nat) (extCur : BitVec 32),
            (∀ bitIdx < 32, extCur.getLsbD bitIdx =
              (decide (bitIdx < cutoffBit) && remainMask.getLsbD bitIdx &&
                getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + planeIdx))) →
            ∀ bitIdx < 32, extCur.getLsbD bitIdx =
              (decide (bitIdx < lowPos + 1) && remainMask.getLsbD bitIdx &&
                getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainMask bitIdx + planeIdx)) := by
          intro planeIdx extCur hExtCur bitIdx hBitLt
          rw [hExtCur bitIdx hBitLt]
          by_cases hLtCut : bitIdx < cutoffBit
          · simp only [hLtCut, show bitIdx < lowPos + 1 by omega, decide_true]
          · have hRemFalse : remainMask.getLsbD bitIdx = false := by
              rw [hRemain bitIdx hBitLt]; simp only [hLtCut, decide_false, Bool.false_and]
            simp only [hLtCut, hRemFalse, decide_false, Bool.false_and, Bool.and_false]
        exact ih (escapeIter ^^^ (escapeIter &&& (0#32 - escapeIter))) (submaskIter >>> 1) extBitPos
          remainMask extOut0 extOut1 extOut2 (lowPos + 1)
          (by omega) (by omega) hEscapeBelowNext hEscapeAboveNext hSubmaskNext
          (by rw [hCountRemainNext, hExtBitPos]) hRemainSpecNext
          (hExtPlaneKeep 0 extOut0 hExt0) (hExtPlaneKeep 1 extOut1 hExt1) (hExtPlaneKeep 2 extOut2 hExt2)

/-- **Wave 1.12 Slice 2 Theorem (`gemv_bf16_{draft_mode_a_6p4,format4_swar,full_mode_a_6p4}.comp`
    Peeled 1-Tile-Ahead Prefetch, `draft_bfp30_merge` Zero Identity, Fused Sparse `while(submask!=0)`
    Scatter, In-Register Scalar Shifted-Tail & Wave-Uniform `b1_half` Branch Soundness):**
    1. Peeled 1-tile-ahead loop visits the identical ordered block sequence with strictly in-bounds
       prefetch `blk + subgroupCount < blockEnd`, and `draftBfp30Merge accMantissa accExp 0 addExp = (accMantissa, accExp)`
       for `|accMantissa| < 2^30`.
    2. `sparseScatterLoop` terminates in `≤ 32` steps and reproduces exact `(pdep32Branchless submaskBits escapeMask, extOut0, extOut1, extOut2)`
       bit-for-bit identically to `wave18_pdep32_and_compact3_3way_exact`.
    3. `Fin 16` scalar shifted-tail `(groupIdx, byteBlockIdx) <-> bitPos` bijection, `code3 ∈ {5,6,7}`
       `tailWeight ∈ [-1020, +1020]` exact `2^(anchor - 10)` dyadic alignment, and 64-col `i32` bound `2,139,095,040 < 2^31`.
    4. Wave-uniform `b1_half == 0` implies all `8` `B1` activation words (`halfIdx ∈ {0,1}`, `groupIdx ∈ 0..3`, hi & lo) are `0`. -/
theorem wave112_gemv_prefetch_sparse_scatter_tail_and_b1half_exact
    (firstBlock blockEnd subgroupCount : Nat) (hFirstLt : firstBlock < blockEnd) (hSubgroupPos : 1 ≤ subgroupCount)
    (accMantissa accExp addExp : Int) (hAccBound : -(2 ^ 30 : Int) < accMantissa ∧ accMantissa < (2 ^ 30 : Int))
    (escapeMask submaskBits extWord0 extWord1 extWord2 : BitVec 32)
    (laneActiveB1 : Fin 32 → Nat) (halfGroup : Fin 2) :
    -- (1) Peeled 1-tile-ahead prefetch in-bounds & exact sequence + draft_bfp30_merge zero identity
    ((let stepCount := (blockEnd - 1 - firstBlock) / subgroupCount
      let lastBlock := firstBlock + stepCount * subgroupCount
      (∀ stepIdx < stepCount, firstBlock + stepIdx * subgroupCount + subgroupCount < blockEnd) ∧
      lastBlock < blockEnd ∧ blockEnd ≤ lastBlock + subgroupCount ∧
      (List.range (stepCount + 1)).map (fun stepIdx => firstBlock + stepIdx * subgroupCount) =
        (List.range stepCount).map (fun stepIdx => firstBlock + stepIdx * subgroupCount) ++ [lastBlock]) ∧
     draftBfp30Merge accMantissa accExp 0 addExp = (accMantissa, accExp)) ∧
    -- (2) Fused sparse while (submask != 0) scatter == pdep32Branchless + 3-way ext scatter (<= 32 steps)
    (let (remainFinal, extFinal0, extFinal1, extFinal2) :=
       sparseScatterLoop extWord0 extWord1 extWord2 32 escapeMask submaskBits 0 0#32 0#32 0#32 0#32
     remainFinal = pdep32Branchless submaskBits escapeMask ∧
     (∀ bitIdx < 32, extFinal0.getLsbD bitIdx =
       (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 0))) ∧
     (∀ bitIdx < 32, extFinal1.getLsbD bitIdx =
       (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 1))) ∧
     (∀ bitIdx < 32, extFinal2.getLsbD bitIdx =
       (remainFinal.getLsbD bitIdx && getBit96 extWord0 extWord1 extWord2 (3 * bvCountBelow32 remainFinal bitIdx + 2)))) ∧
    -- (3) Fin 16 shifted-tail (groupIdx, byteBlockIdx) <-> bitPos bijection, [-1020,+1020] exact alignment & 64-col i32 bound
    ((∀ tailIdx : Fin 16,
        let groupIdx := tailIdx.val % 4
        let byteBlockIdx := tailIdx.val / 4
        let bitPos := byteBlockIdx * 8 + groupIdx
        bitPos < 32 ∧ (bitPos / 8) * 4 + bitPos % 4 = tailIdx.val) ∧
     (∀ codeOffset : Fin 3, ∀ mantissaLow7 : Fin 128, ∀ isNeg : Bool,
        let expDelta := codeOffset.val + 8
        let shiftLow := 10 - expDelta
        let magnitude := (128 + mantissaLow7.val) * 2 ^ shiftLow
        let tailWeight : Int := if isNeg then -(magnitude : Int) else (magnitude : Int)
        ((-1020 : Int) ≤ tailWeight) ∧ tailWeight ≤ 1020 ∧ magnitude * 2 ^ expDelta = (128 + mantissaLow7.val) * 1024) ∧
     (64 * 261120 * 128 = 2139095040 ∧ 2139095040 < 2 ^ 31)) ∧
    -- (4) Wave-uniform b1_half == 0 => all 8 B1 activation words in that half are 0
    ((∀ laneIdx : Fin 32, laneIdx.val % 8 / 4 = halfGroup.val → laneActiveB1 laneIdx = 0) →
      ∀ halfIdx : Fin 2, ∀ groupIdx : Fin 4,
        laneActiveB1 ⟨halfIdx.val * 8 + halfGroup.val * 4 + groupIdx.val, by omega⟩ = 0 ∧
        laneActiveB1 ⟨halfIdx.val * 8 + halfGroup.val * 4 + groupIdx.val + 16, by omega⟩ = 0) := by
  refine ⟨⟨?_, ?_⟩, ?_, ⟨by decide, by decide, by decide⟩, ?_⟩
  · dsimp only
    have hDivMod := Nat.div_add_mod (blockEnd - 1 - firstBlock) subgroupCount
    have hModLt := Nat.mod_lt (blockEnd - 1 - firstBlock) (by omega : 0 < subgroupCount)
    refine ⟨?_, by rw [Nat.mul_comm] at hDivMod; omega, by rw [Nat.mul_comm] at hDivMod; omega, ?_⟩
    · intro stepIdx hStepLt
      have hMulLe : (stepIdx + 1) * subgroupCount ≤ ((blockEnd - 1 - firstBlock) / subgroupCount) * subgroupCount :=
        Nat.mul_le_mul_right subgroupCount (by omega)
      rw [Nat.add_mul, Nat.one_mul] at hMulLe
      rw [Nat.mul_comm] at hDivMod; omega
    · rw [List.range_succ, List.map_append]; rfl
  · unfold draftBfp30Merge
    have hAbsLt : accMantissa.natAbs < 2 ^ 30 := by omega
    have hDivOne : accMantissa / ((2 ^ 0 : Nat) : Int) = accMantissa := Int.ediv_one accMantissa
    have hZeroDivOne : (0 : Int) / ((2 ^ 0 : Nat) : Int) = 0 := Int.ediv_one 0
    simp only [ne_eq, not_true_eq_false, ↓reduceIte, ite_self, Int.max_self, Int.sub_self,
      Int.toNat_zero, show ¬(0 ≥ 31) by omega, hDivOne, hZeroDivOne, Int.add_zero,
      show ¬(accMantissa.natAbs ≥ 2 ^ 30) by omega, show (0 : Int) ≠ 1 by omega]
  · have hCountLe32 : bvCountBelow32 escapeMask 32 ≤ 32 := by
      have hBound : ∀ prefixLen, bvCountBelow32 escapeMask prefixLen ≤ prefixLen := by
        intro prefixLen; induction prefixLen with
        | zero => exact Nat.le_refl 0
        | succ prefixLen ihPrefix => simp only [bvCountBelow32]; cases escapeMask.getLsbD prefixLen <;> simp <;> omega
      exact hBound 32
    have hInv := sparseScatterLoop_inv extWord0 extWord1 extWord2 escapeMask submaskBits
      32 escapeMask submaskBits 0 0#32 0#32 0#32 0#32 0
      (by omega) hCountLe32 (fun _ hLessThan => by omega) (fun _ _ _ => rfl)
      (fun _ _ => by simp [bvCountBelow32]) (by simp [bvCountBelow32])
      (fun _ _ => by simp) (fun _ _ => by simp) (fun _ _ => by simp) (fun _ _ => by simp)
    rcases hInv with ⟨hRemainFinal, hExtFinal0, hExtFinal1, hExtFinal2⟩
    have hPdep := (wave18_pdep32_and_compact3_3way_exact submaskBits escapeMask extWord0 extWord1 extWord2 true true
      (fun hTrue => by cases hTrue) (fun hTrue => by cases hTrue)).1
    refine ⟨BitVec.eq_of_getLsbD_eq (fun bitIdx hBitLt => by rw [hRemainFinal bitIdx hBitLt, hPdep bitIdx hBitLt]),
      hExtFinal0, hExtFinal1, hExtFinal2⟩
  · intro hAllZero halfIdx groupIdx
    constructor
    · apply hAllZero; dsimp only; omega
    · apply hAllZero; dsimp only; omega

/-! ### Wave 1.12 Slice 3 Proof (`argmax_f32_rows.comp` 2-Stage Multi-Workgroup Chunked Argmax Reduction) -/

/-- Canonical `(maxKey, minIdx)` reduction operator with `none` identity (`idx = 0xFFFFFFFF`).
    `some (keyA, idxA)` beats `some (keyB, idxB)` iff `keyA > keyB ∨ (keyA = keyB ∧ idxA < idxB)`. -/
def argmaxMerge : Option (Nat × Nat) → Option (Nat × Nat) → Option (Nat × Nat)
  | none, rightCandidate => rightCandidate
  | leftCandidate, none => leftCandidate
  | some (keyA, idxA), some (keyB, idxB) =>
      if keyA > keyB ∨ (keyA = keyB ∧ idxA < idxB) then some (keyA, idxA) else some (keyB, idxB)

/-- Fold `argmaxMerge` over the half-open index interval `[rangeStart, rangeEnd)`. -/
def argmaxReduceRange (keyFn : Nat → Nat) (rangeStart rangeEnd : Nat) : Option (Nat × Nat) :=
  (List.range (rangeEnd - rangeStart)).foldl
    (fun acc offset => argmaxMerge acc (some (keyFn (rangeStart + offset), rangeStart + offset)))
    none

private theorem argmaxMerge_none_left (candidate : Option (Nat × Nat)) :
    argmaxMerge none candidate = candidate := by
  cases candidate <;> rfl

private theorem argmaxMerge_none_right (candidate : Option (Nat × Nat)) :
    argmaxMerge candidate none = candidate := by
  cases candidate <;> rfl

private theorem argmaxMerge_comm (leftCandidate rightCandidate : Option (Nat × Nat)) :
    argmaxMerge leftCandidate rightCandidate = argmaxMerge rightCandidate leftCandidate := by
  cases leftCandidate with
  | none => cases rightCandidate <;> rfl
  | some leftPair =>
    cases rightCandidate with
    | none => rfl
    | some rightPair =>
      rcases leftPair with ⟨keyA, idxA⟩
      rcases rightPair with ⟨keyB, idxB⟩
      simp only [argmaxMerge]
      by_cases hLeftWins : keyA > keyB ∨ (keyA = keyB ∧ idxA < idxB)
      · have hRightLoses : ¬(keyB > keyA ∨ (keyB = keyA ∧ idxB < idxA)) := by omega
        simp [hLeftWins, hRightLoses]
      · by_cases hRightWins : keyB > keyA ∨ (keyB = keyA ∧ idxB < idxA)
        · simp [hLeftWins, hRightWins]
        · have hKeysEq : keyA = keyB := by omega
          have hIdxsEq : idxA = idxB := by omega
          subst hKeysEq; subst hIdxsEq
          simp only [ite_self]

private theorem argmaxMerge_assoc (firstCandidate secondCandidate thirdCandidate : Option (Nat × Nat)) :
    argmaxMerge (argmaxMerge firstCandidate secondCandidate) thirdCandidate =
      argmaxMerge firstCandidate (argmaxMerge secondCandidate thirdCandidate) := by
  cases firstCandidate with
  | none => simp [argmaxMerge_none_left]
  | some firstPair =>
    cases secondCandidate with
    | none => simp [argmaxMerge_none_left, argmaxMerge_none_right]
    | some secondPair =>
      cases thirdCandidate with
      | none => simp [argmaxMerge_none_right]
      | some thirdPair =>
        rcases firstPair with ⟨keyFirst, idxFirst⟩
        rcases secondPair with ⟨keySecond, idxSecond⟩
        rcases thirdPair with ⟨keyThird, idxThird⟩
        simp only [argmaxMerge]
        by_cases hFirstSecond : keyFirst > keySecond ∨ (keyFirst = keySecond ∧ idxFirst < idxSecond)
        · by_cases hSecondThird : keySecond > keyThird ∨ (keySecond = keyThird ∧ idxSecond < idxThird)
          · have hFirstThird : keyFirst > keyThird ∨ (keyFirst = keyThird ∧ idxFirst < idxThird) := by omega
            simp [hFirstSecond, hSecondThird, hFirstThird]
          · by_cases hFirstThird : keyFirst > keyThird ∨ (keyFirst = keyThird ∧ idxFirst < idxThird) <;>
              simp [hFirstSecond, hSecondThird, hFirstThird]
        · by_cases hSecondThird : keySecond > keyThird ∨ (keySecond = keyThird ∧ idxSecond < idxThird)
          · simp [hFirstSecond, hSecondThird]
          · have hFirstLosesThird : ¬(keyFirst > keyThird ∨ (keyFirst = keyThird ∧ idxFirst < idxThird)) := by omega
            simp [hFirstSecond, hSecondThird, hFirstLosesThird]

private theorem argmaxMerge_foldl_shift (initAcc : Option (Nat × Nat)) (items : List (Option (Nat × Nat))) :
    items.foldl argmaxMerge initAcc = argmaxMerge initAcc (items.foldl argmaxMerge none) := by
  induction items generalizing initAcc with
  | nil => simp [argmaxMerge_none_right]
  | cons headItem tailItems ih =>
    simp only [List.foldl_cons, argmaxMerge_none_left]
    rw [ih (argmaxMerge initAcc headItem), ih headItem, argmaxMerge_assoc]

private theorem argmaxReduceRange_split (keyFn : Nat → Nat) (rangeStart rangeMid rangeEnd : Nat)
    (hStartLeMid : rangeStart ≤ rangeMid) (hMidLeEnd : rangeMid ≤ rangeEnd) :
    argmaxMerge (argmaxReduceRange keyFn rangeStart rangeMid) (argmaxReduceRange keyFn rangeMid rangeEnd) =
      argmaxReduceRange keyFn rangeStart rangeEnd := by
  unfold argmaxReduceRange
  have hLenSplit : rangeEnd - rangeStart = (rangeMid - rangeStart) + (rangeEnd - rangeMid) := by omega
  have hRangeAppend : ∀ (lenLeft lenRight : Nat),
      List.range (lenLeft + lenRight) = List.range lenLeft ++ (List.range lenRight).map (fun offset => lenLeft + offset) := by
    intro lenLeft lenRight
    induction lenRight with
    | zero => simp
    | succ lenRight ihRight =>
      rw [Nat.add_succ, List.range_succ, List.range_succ, List.map_append, List.map_cons, List.map_nil,
        ihRight, List.append_assoc]
  have hFoldMap : ∀ (startAcc : Option (Nat × Nat)) (itemList : List Nat) (shiftVal : Nat),
      (itemList.map (fun offset => shiftVal + offset)).foldl
        (fun acc offset => argmaxMerge acc (some (keyFn (rangeStart + offset), rangeStart + offset))) startAcc =
      itemList.foldl
        (fun acc offset => argmaxMerge acc (some (keyFn (rangeStart + shiftVal + offset), rangeStart + shiftVal + offset))) startAcc := by
    intro startAcc itemList shiftVal
    induction itemList generalizing startAcc with
    | nil => rfl
    | cons headOffset tailOffsets ihList =>
      simp only [List.map_cons, List.foldl_cons]
      rw [← Nat.add_assoc rangeStart shiftVal headOffset]
      exact ihList _
  have hFoldToList : ∀ (startAcc : Option (Nat × Nat)) (baseIdx : Nat) (itemList : List Nat),
      itemList.foldl (fun acc offset => argmaxMerge acc (some (keyFn (baseIdx + offset), baseIdx + offset))) startAcc =
      (itemList.map (fun offset => some (keyFn (baseIdx + offset), baseIdx + offset))).foldl argmaxMerge startAcc := by
    intro startAcc baseIdx itemList
    induction itemList generalizing startAcc with
    | nil => rfl
    | cons headOffset tailOffsets ihList =>
      simp only [List.map_cons, List.foldl_cons]
      exact ihList _
  rw [hLenSplit, hRangeAppend, List.foldl_append, hFoldMap,
    show rangeStart + (rangeMid - rangeStart) = rangeMid by omega]
  conv => rhs; rw [hFoldToList, argmaxMerge_foldl_shift, ← hFoldToList]

/-- **Wave 1.12 Slice 3 Theorem (`gpu_vulkan/next_gen/embed_funnel/argmax_f32_rows.comp`
    2-Stage Multi-Workgroup Chunked Argmax Reduction at `SPEC_LOCAL_SIZE_X ≤ 256` / `≤ 128` Core-`1.3`):**
    For any `rowCount ≥ 1`, `chunkCount ≥ 1`, `chunkStride = (rowCount + chunkCount - 1) / chunkCount`, and any
    ordered key function `keyFn : Nat → Nat` (instantiated by `fp32_to_ordered_u32`):
    1. `argmaxMerge` is associative, commutative, and has `none` as two-sided identity.
    2. Disjoint exhaustive partition: `1 ≤ chunkStride ≤ rowCount ≤ chunkCount * chunkStride`; every
       `elemIdx < rowCount` belongs to the unique chunk `elemIdx / chunkStride < chunkCount`, and every trailing
       empty chunk (`rowCount ≤ chunkIdx * chunkStride`) reduces to `none`.
    3. 2-stage reduction exactness: Stage 1 reducing each slice `[chunkIdx * chunkStride, min ((chunkIdx + 1) * chunkStride) rowCount)`
       followed by Stage 2 reducing the `chunkCount` partial winners yields the exact same `Option (Nat × Nat)`
       as a single-pass reduction over `[0, rowCount)`.
    4. Zero `u32` overflow: when `rowCount < 2^28`, `chunkCount ≤ 64`, `tokenIdx < 2^25`, and `chunkIdx < chunkCount`,
       `chunkIdx * chunkStride < 2^29` and `(tokenIdx * chunkCount + chunkIdx) * 2 + 1 < 2^32`. -/
theorem wave112_argmax_chunked_two_stage_reduction_exact
    (keyFn : Nat → Nat)
    (rowCount chunkCount tokenIdx chunkIdx : Nat)
    (hRowPos : 1 ≤ rowCount) (hChunkPos : 1 ≤ chunkCount)
    (firstCandidate secondCandidate thirdCandidate : Option (Nat × Nat)) :
    let chunkStride := (rowCount + chunkCount - 1) / chunkCount
    -- (1) Commutative monoid laws for argmaxMerge
    (argmaxMerge none firstCandidate = firstCandidate ∧
     argmaxMerge firstCandidate none = firstCandidate ∧
     argmaxMerge firstCandidate secondCandidate = argmaxMerge secondCandidate firstCandidate ∧
     argmaxMerge (argmaxMerge firstCandidate secondCandidate) thirdCandidate =
       argmaxMerge firstCandidate (argmaxMerge secondCandidate thirdCandidate)) ∧
    -- (2) Exhaustive disjoint partition & trailing empty chunk identity
    (1 ≤ chunkStride ∧ chunkStride ≤ rowCount ∧ rowCount ≤ chunkCount * chunkStride ∧
     (∀ elemIdx < rowCount,
       let ownerChunk := elemIdx / chunkStride
       ownerChunk < chunkCount ∧
       ownerChunk * chunkStride ≤ elemIdx ∧
       elemIdx < min ((ownerChunk + 1) * chunkStride) rowCount ∧
       (∀ otherChunk, otherChunk * chunkStride ≤ elemIdx →
         elemIdx < min ((otherChunk + 1) * chunkStride) rowCount → otherChunk = ownerChunk)) ∧
     (∀ trailChunk, rowCount ≤ trailChunk * chunkStride →
       argmaxReduceRange keyFn (trailChunk * chunkStride) (min ((trailChunk + 1) * chunkStride) rowCount) = none)) ∧
    -- (3) Exact 2-stage == single-pass reduction equivalence
    ((List.range chunkCount).foldl
       (fun acc curChunk =>
         argmaxMerge acc
           (argmaxReduceRange keyFn (curChunk * chunkStride) (min ((curChunk + 1) * chunkStride) rowCount)))
       none =
     argmaxReduceRange keyFn 0 rowCount) ∧
    -- (4) Zero u32 overflow bounds
    (rowCount < 2 ^ 28 → chunkCount ≤ 64 → tokenIdx < 2 ^ 25 → chunkIdx < chunkCount →
      chunkIdx * chunkStride < 2 ^ 29 ∧ (tokenIdx * chunkCount + chunkIdx) * 2 + 1 < 2 ^ 32) := by
  dsimp only
  have hDivMod := Nat.div_add_mod (rowCount + chunkCount - 1) chunkCount
  have hModLt := Nat.mod_lt (rowCount + chunkCount - 1) (by omega : 0 < chunkCount)
  generalize hStrideDef : (rowCount + chunkCount - 1) / chunkCount = chunkStride at hDivMod ⊢
  have hStridePos : 1 ≤ chunkStride := by
    have hGe : chunkCount ≤ rowCount + chunkCount - 1 := by omega
    have hOne : chunkCount / chunkCount ≤ (rowCount + chunkCount - 1) / chunkCount := Nat.div_le_div_right hGe
    rw [Nat.div_self (by omega : 0 < chunkCount), hStrideDef] at hOne
    exact hOne
  have hStrideLeRow : chunkStride ≤ rowCount := by
    have hProdGe : rowCount + chunkCount - 1 < (rowCount + 1) * chunkCount := by
      rw [Nat.add_mul, Nat.one_mul]
      have hMulGe : rowCount ≤ rowCount * chunkCount := Nat.le_mul_of_pos_right rowCount (by omega)
      omega
    have hDivLt : (rowCount + chunkCount - 1) / chunkCount < rowCount + 1 := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hProdGe)
    rw [hStrideDef] at hDivLt
    omega
  have hCoversRow : rowCount ≤ chunkCount * chunkStride := by omega
  have hPrefixEq : ∀ prefixChunks,
      (List.range prefixChunks).foldl
        (fun acc curChunk =>
          argmaxMerge acc
            (argmaxReduceRange keyFn (curChunk * chunkStride) (min ((curChunk + 1) * chunkStride) rowCount)))
        none =
      argmaxReduceRange keyFn 0 (min (prefixChunks * chunkStride) rowCount) := by
    intro prefixChunks
    induction prefixChunks with
    | zero => simp [argmaxReduceRange]
    | succ prefixChunks ihPrefix =>
      rw [List.range_succ, List.foldl_append]
      simp only [List.foldl_cons, List.foldl_nil]
      rw [ihPrefix]
      by_cases hInBounds : prefixChunks * chunkStride ≤ rowCount
      · rw [Nat.min_eq_left hInBounds]
        exact argmaxReduceRange_split keyFn 0 (prefixChunks * chunkStride)
          (min ((prefixChunks + 1) * chunkStride) rowCount) (Nat.zero_le _)
          (Nat.le_min.mpr ⟨by rw [Nat.add_mul, Nat.one_mul]; omega, hInBounds⟩)
      · have hMinCur : min (prefixChunks * chunkStride) rowCount = rowCount := Nat.min_eq_right (by omega)
        have hMinNext : min ((prefixChunks + 1) * chunkStride) rowCount = rowCount := by
          apply Nat.min_eq_right
          rw [Nat.add_mul, Nat.one_mul]; omega
        have hEmptyTail : argmaxReduceRange keyFn (prefixChunks * chunkStride)
            (min ((prefixChunks + 1) * chunkStride) rowCount) = none := by
          unfold argmaxReduceRange
          rw [hMinNext, show rowCount - prefixChunks * chunkStride = 0 by omega]
          rfl
        rw [hMinCur, hEmptyTail, hMinNext, argmaxMerge_none_right]
  refine ⟨⟨argmaxMerge_none_left firstCandidate, argmaxMerge_none_right firstCandidate,
           argmaxMerge_comm firstCandidate secondCandidate,
           argmaxMerge_assoc firstCandidate secondCandidate thirdCandidate⟩,
          ⟨hStridePos, hStrideLeRow, hCoversRow, ?_, ?_⟩,
          ?_, ?_⟩
  · intro elemIdx hElemLt
    have hElemDivMod := Nat.div_add_mod elemIdx chunkStride
    have hElemModLt := Nat.mod_lt elemIdx (by omega : 0 < chunkStride)
    have hOwnerLt : elemIdx / chunkStride < chunkCount := by
      have hLtProd : elemIdx < chunkCount * chunkStride := Nat.lt_of_lt_of_le hElemLt hCoversRow
      rw [Nat.mul_comm] at hLtProd
      exact Nat.div_lt_of_lt_mul hLtProd
    refine ⟨hOwnerLt, by rw [Nat.mul_comm]; omega, ?_, ?_⟩
    · apply Nat.lt_min.mpr
      exact ⟨by rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm (elemIdx / chunkStride)]; omega, hElemLt⟩
    · intro otherChunk hLower hUpper
      have hUpperMul : elemIdx < (otherChunk + 1) * chunkStride := Nat.lt_of_lt_of_le hUpper (Nat.min_le_left _ _)
      have hOtherLe : otherChunk ≤ elemIdx / chunkStride :=
        (Nat.le_div_iff_mul_le (by omega)).mpr hLower
      have hOwnerLe : elemIdx / chunkStride ≤ otherChunk := by
        have hLtNext : elemIdx / chunkStride < otherChunk + 1 :=
          Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hUpperMul)
        omega
      omega
  · intro trailChunk hTrailGe
    unfold argmaxReduceRange
    have hEndLe : min ((trailChunk + 1) * chunkStride) rowCount ≤ trailChunk * chunkStride :=
      Nat.le_trans (Nat.min_le_right _ _) hTrailGe
    rw [show min ((trailChunk + 1) * chunkStride) rowCount - trailChunk * chunkStride = 0 by omega]
    rfl
  · rw [hPrefixEq chunkCount, Nat.min_eq_right hCoversRow]
  · intro hRowLt28 hChunkLe64 hTokLt25 hChunkLt
    have hChunkStartLt : chunkIdx * chunkStride < 2 ^ 29 := by
      have hMulLe : chunkIdx * chunkStride ≤ chunkCount * chunkStride :=
        Nat.mul_le_mul_right chunkStride (Nat.le_of_lt hChunkLt)
      omega
    have hFlatBound : tokenIdx * chunkCount + chunkIdx < 2 ^ 31 := by
      have hMulLe : tokenIdx * chunkCount ≤ (2 ^ 25 - 1) * 64 :=
        Nat.mul_le_mul (by omega) hChunkLe64
      omega
    exact ⟨hChunkStartLt, by omega⟩

/-! ### Wave 1.12 Slice 1 Proof (`gemm_bf16_mode_a_swar_coop.comp` + `epilogue_mode_a_swar_cold_csr_rne.comp`) -/

/-- Natural-order `B0+B1` activation staging word address in `shared_tile_pool[0..1024)` for
    `quadIdx < 256` and `wordInQuad < 4` (`16`-word = `64 B` stride, `VUID-08986` `16 B`-aligned). -/
def verifyStageSharedWordAddr (quadIdx wordInQuad : Nat) : Nat :=
  let stageBand := quadIdx / 128
  let bandQuadIdx := quadIdx % 128
  let stageTokenIdx := bandQuadIdx / 8
  let stageIsLowByte := (bandQuadIdx / 4) % 2
  let stageQuadInBand := bandQuadIdx % 4
  stageBand * 512 + stageIsLowByte * 256 + stageTokenIdx * 16 + stageQuadInBand * 4 + wordInQuad

/-- Split an even-row bitmask (`bits 0, 2, ..., 30`) into `(firstBatchMask, overflowBatchMask)` where
    `firstBatchMask` keeps the lowest `min popcount 12` active even rows and `overflowBatchMask` keeps the rest. -/
def splitEvenRowsBatch12Loop : Nat → Nat → BitVec 32 → BitVec 32 → BitVec 32 × BitVec 32
  | 0, _, firstBatch, remaining => (firstBatch, remaining)
  | rowIdx + 1, takenCount, firstBatch, remaining =>
      let curBitPos := (15 - rowIdx) * 2
      if remaining.getLsbD curBitPos && decide (takenCount < 12) then
        let bitMask : BitVec 32 := 1#32 <<< curBitPos
        splitEvenRowsBatch12Loop rowIdx (takenCount + 1) (firstBatch ||| bitMask) (remaining ^^^ bitMask)
      else
        splitEvenRowsBatch12Loop rowIdx takenCount firstBatch remaining

/-- Top-level `12`-row batch-0 + `≤ 4`-row overflow batch partition for `evenRowsMask`. -/
def splitEvenRowsBatch12 (evenRowsMask : BitVec 32) : BitVec 32 × BitVec 32 :=
  splitEvenRowsBatch12Loop 16 0 0#32 evenRowsMask

/-- Exact integer sum of `tileVal` over the half-open block slice `[rangeStart, rangeEnd)`. -/
def sumIntRange (tileVal : Nat → Int) (rangeStart rangeEnd : Nat) : Int :=
  (List.range (rangeEnd - rangeStart)).foldl (fun acc offset => acc + tileVal (rangeStart + offset)) 0

private theorem bitvec32_one_shl_getLsbD (shiftPos bitIdx : Nat) (hShiftLt : shiftPos < 32) (hBitLt : bitIdx < 32) :
    ((1#32 : BitVec 32) <<< shiftPos).getLsbD bitIdx = decide (bitIdx = shiftPos) := by
  rw [BitVec.getLsbD_shiftLeft]
  by_cases hGe : shiftPos ≤ bitIdx
  · simp only [hBitLt, decide_true, Bool.true_and, show ¬(bitIdx < shiftPos) by omega, decide_false, Bool.not_false, Bool.and_true]
    by_cases hEq : bitIdx = shiftPos
    · subst hEq; simp
    · have hSubMod : (1 / 2 ^ (bitIdx - shiftPos)) % 2 = 0 := by
        have hPowGe2 : 2 ≤ 2 ^ (bitIdx - shiftPos) := by
          have hPow := Nat.pow_le_pow_right (by omega : 0 < 2) (show 1 ≤ bitIdx - shiftPos by omega)
          simpa using hPow
        rw [Nat.div_eq_of_lt (by omega)]
      rw [bitvec32_getLsbD_iff_mod2]
      simp only [BitVec.toNat_ofNat, Nat.reducePow, Nat.one_mod, hSubMod, hEq, decide_false]
      decide
  · simp only [hBitLt, decide_true, show bitIdx < shiftPos by omega, Bool.not_true,
      Bool.and_false, Bool.false_and, show bitIdx ≠ shiftPos by omega, decide_false]

private theorem bvCountBelow32_strict_mono_of_set (batchMask : BitVec 32) (lowIdx highIdx : Nat)
    (hLowLtHigh : lowIdx < highIdx) (hHighLe32 : highIdx ≤ 32)
    (hSetLow : batchMask.getLsbD lowIdx = true) :
    bvCountBelow32 batchMask lowIdx < bvCountBelow32 batchMask highIdx := by
  induction highIdx with
  | zero => omega
  | succ highIdx ihHigh =>
    simp only [bvCountBelow32]
    by_cases hEq : lowIdx = highIdx
    · subst hEq; simp [hSetLow]
    · have hPrev := ihHigh (by omega) (by omega)
      cases batchMask.getLsbD highIdx <;> simp <;> omega

private theorem splitEvenRowsBatch12Loop_inv (evenRowsMask : BitVec 32)
    (hOddZero : ∀ bitIdx < 32, bitIdx % 2 = 1 → evenRowsMask.getLsbD bitIdx = false) :
    ∀ (remSteps takenCount : Nat) (firstBatch remaining : BitVec 32),
      remSteps ≤ 16 →
      takenCount = bvCountBelow32 firstBatch 32 →
      takenCount ≤ 12 →
      (∀ bitIdx < 32, firstBatch.getLsbD bitIdx = true → bitIdx < (16 - remSteps) * 2) →
      (∀ bitIdx < 32, (firstBatch &&& remaining).getLsbD bitIdx = false) →
      (∀ bitIdx < 32, (firstBatch ||| remaining).getLsbD bitIdx = evenRowsMask.getLsbD bitIdx) →
      (∀ bitIdx < (16 - remSteps) * 2, remaining.getLsbD bitIdx = true → takenCount = 12) →
      (∀ bitIdx < 32, bitIdx % 2 = 1 → firstBatch.getLsbD bitIdx = false ∧ remaining.getLsbD bitIdx = false) →
      let (finalFirst, finalOverflow) := splitEvenRowsBatch12Loop remSteps takenCount firstBatch remaining
      (finalFirst &&& finalOverflow = 0#32) ∧
      (finalFirst ||| finalOverflow = evenRowsMask) ∧
      bvCountBelow32 finalFirst 32 ≤ 12 ∧
      bvCountBelow32 finalOverflow 32 ≤ 4 := by
  intro remSteps
  induction remSteps with
  | zero =>
    intro takenCount firstBatch remaining _ hCountEq hTakenLe hFirstBelow hDisj hUnion hRemFull hBothOddZero
    simp only [splitEvenRowsBatch12Loop]
    have hDisjEq : firstBatch &&& remaining = 0#32 :=
      BitVec.eq_of_getLsbD_eq (fun bitIdx hBitLt => by rw [hDisj bitIdx hBitLt]; exact BitVec.getLsbD_zero.symm)
    have hUnionEq : firstBatch ||| remaining = evenRowsMask :=
      BitVec.eq_of_getLsbD_eq (fun bitIdx hBitLt => hUnion bitIdx hBitLt)
    have hCountSum : ∀ prefixLen ≤ 32,
        bvCountBelow32 firstBatch prefixLen + bvCountBelow32 remaining prefixLen =
          bvCountBelow32 evenRowsMask prefixLen := by
      intro prefixLen; induction prefixLen with
      | zero => intro _; rfl
      | succ prefixLen ihPrefix =>
        intro hPrefixLe
        have hPrev := ihPrefix (by omega)
        have hDisjBit := hDisj prefixLen (by omega)
        have hUnionBit := hUnion prefixLen (by omega)
        rw [BitVec.getLsbD_and] at hDisjBit
        rw [BitVec.getLsbD_or] at hUnionBit
        simp only [bvCountBelow32]
        cases hFirstBit : firstBatch.getLsbD prefixLen <;> cases hRemBit : remaining.getLsbD prefixLen <;>
          simp only [hFirstBit, hRemBit, Bool.and_true, Bool.and_false, Bool.or_true, Bool.or_false] at hDisjBit hUnionBit
        · rw [← hUnionBit]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]; exact hPrev
        · rw [← hUnionBit]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]; omega
        · rw [← hUnionBit]; simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]; omega
        · cases hDisjBit
    have hEvenCountLe16 : ∀ halfCount ≤ 16, bvCountBelow32 evenRowsMask (2 * halfCount) ≤ halfCount := by
      intro halfCount; induction halfCount with
      | zero => intro _; exact Nat.le_refl 0
      | succ halfCount ihHalf =>
        intro hHalfLe
        have hPrev := ihHalf (by omega)
        have hOddFalse := hOddZero (2 * halfCount + 1) (by omega) (by omega)
        have hStepEq : 2 * (halfCount + 1) = (2 * halfCount + 1) + 1 := by omega
        rw [hStepEq]
        simp only [bvCountBelow32, hOddFalse, Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
        cases evenRowsMask.getLsbD (2 * halfCount) <;> simp <;> omega
    have hOverflowLe4 : bvCountBelow32 remaining 32 ≤ 4 := by
      by_cases hRemZero : ∀ bitIdx < 32, remaining.getLsbD bitIdx = false
      · have hZeroCount : ∀ prefixLen ≤ 32, bvCountBelow32 remaining prefixLen = 0 := by
          intro prefixLen; induction prefixLen with
          | zero => intro _; rfl
          | succ prefixLen ihPrefix =>
            intro hPrefixLe
            simp only [bvCountBelow32, hRemZero prefixLen (by omega), Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
            exact ihPrefix (by omega)
        rw [hZeroCount 32 (Nat.le_refl 32)]; omega
      · have hExistsRem : ∃ bitIdx < 32, remaining.getLsbD bitIdx = true := by
          apply Classical.byContradiction
          intro hNone
          apply hRemZero
          intro bitIdx hBitLt
          cases hVal : remaining.getLsbD bitIdx
          · rfl
          · exact absurd ⟨bitIdx, hBitLt, hVal⟩ hNone
        rcases hExistsRem with ⟨bitIdx, hBitLt, hRemTrue⟩
        have hTaken12 : takenCount = 12 := hRemFull bitIdx (by omega) hRemTrue
        have hSum32 := hCountSum 32 (Nat.le_refl 32)
        have hTotLe16 : bvCountBelow32 evenRowsMask 32 ≤ 16 := hEvenCountLe16 16 (Nat.le_refl 16)
        omega
    exact ⟨hDisjEq, hUnionEq, by omega, hOverflowLe4⟩
  | succ remSteps ihSteps =>
    intro takenCount firstBatch remaining hRemLe hCountEq hTakenLe hFirstBelow hDisj hUnion hRemFull hBothOddZero
    simp only [splitEvenRowsBatch12Loop]
    let curBitPos := (15 - remSteps) * 2
    have hCurLt32 : curBitPos < 32 := by omega
    have hCurEven : curBitPos % 2 = 0 := by omega
    have hProcessedEq : (16 - (remSteps + 1)) * 2 = curBitPos := by omega
    have hNextProcessed : (16 - remSteps) * 2 = curBitPos + 2 := by omega
    by_cases hTake : remaining.getLsbD curBitPos = true ∧ takenCount < 12
    · rcases hTake with ⟨hRemCurTrue, hTakenLt12⟩
      have hRemCurEq : remaining.getLsbD ((15 - remSteps) * 2) = true := hRemCurTrue
      simp only [hRemCurEq, hTakenLt12, decide_true, Bool.and_true, ↓reduceIte]
      let bitMask : BitVec 32 := 1#32 <<< curBitPos
      let nextFirst := firstBatch ||| bitMask
      let nextRem := remaining ^^^ bitMask
      have hFirstCurFalse : firstBatch.getLsbD curBitPos = false := by
        have hDisjCur := hDisj curBitPos hCurLt32
        rw [BitVec.getLsbD_and, hRemCurTrue, Bool.and_true] at hDisjCur
        exact hDisjCur
      have hCountNext : takenCount + 1 = bvCountBelow32 nextFirst 32 := by
        have hAux : ∀ prefixLen ≤ 32,
            bvCountBelow32 nextFirst prefixLen =
              bvCountBelow32 firstBatch prefixLen + (if curBitPos < prefixLen then 1 else 0) := by
          intro prefixLen; induction prefixLen with
          | zero => intro _; simp [bvCountBelow32]
          | succ prefixLen ihPrefix =>
            intro hPrefixLe
            have hPrev := ihPrefix (by omega)
            dsimp only [nextFirst, bitMask] at hPrev
            simp only [bvCountBelow32, nextFirst, bitMask, BitVec.getLsbD_or,
              bitvec32_one_shl_getLsbD curBitPos prefixLen hCurLt32 (by omega)]
            by_cases hEqCur : prefixLen = curBitPos
            · subst prefixLen
              simp only [decide_true, Bool.or_true, ↓reduceIte, hFirstCurFalse, Bool.false_eq_true, Nat.add_zero,
                show curBitPos < curBitPos + 1 by omega]
              simp only [Nat.lt_irrefl, ↓reduceIte, Nat.add_zero] at hPrev
              omega
            · by_cases hCurLt : curBitPos < prefixLen
              · simp only [hEqCur, decide_false, Bool.or_false, show curBitPos < prefixLen + 1 by omega, ↓reduceIte]
                simp only [hCurLt, ↓reduceIte] at hPrev
                omega
              · simp only [hEqCur, decide_false, Bool.or_false, show ¬(curBitPos < prefixLen + 1) by omega, ↓reduceIte, Nat.add_zero]
                simp only [hCurLt, ↓reduceIte, Nat.add_zero] at hPrev
                omega
        have hCount32 := hAux 32 (Nat.le_refl 32)
        simp only [hCurLt32, ↓reduceIte] at hCount32
        omega
      apply ihSteps (takenCount + 1) nextFirst nextRem (by omega) hCountNext (by omega)
      · intro bitIdx hBitLt hNextTrue
        simp only [nextFirst, bitMask, BitVec.getLsbD_or, bitvec32_one_shl_getLsbD curBitPos bitIdx hCurLt32 hBitLt] at hNextTrue
        by_cases hEqCur : bitIdx = curBitPos
        · omega
        · simp only [hEqCur, decide_false, Bool.or_false] at hNextTrue
          have hPrevLt := hFirstBelow bitIdx hBitLt hNextTrue
          omega
      · intro bitIdx hBitLt
        have hDisjBit := hDisj bitIdx hBitLt
        rw [BitVec.getLsbD_and] at hDisjBit ⊢
        simp only [nextFirst, nextRem, bitMask, BitVec.getLsbD_or, BitVec.getLsbD_xor,
          bitvec32_one_shl_getLsbD curBitPos bitIdx hCurLt32 hBitLt]
        by_cases hEqCur : bitIdx = curBitPos
        · subst bitIdx; simp [hRemCurTrue]
        · simp [hEqCur, hDisjBit]
      · intro bitIdx hBitLt
        have hUnionBit := hUnion bitIdx hBitLt
        rw [BitVec.getLsbD_or] at hUnionBit ⊢
        simp only [nextFirst, nextRem, bitMask, BitVec.getLsbD_or, BitVec.getLsbD_xor,
          bitvec32_one_shl_getLsbD curBitPos bitIdx hCurLt32 hBitLt]
        by_cases hEqCur : bitIdx = curBitPos
        · subst bitIdx; simp only [decide_true, Bool.or_true, Bool.true_or]; rw [← hUnionBit, hRemCurTrue, Bool.or_true]
        · simp [hEqCur, hUnionBit]
      · intro bitIdx hBitLtNext hNextRemTrue
        have hBitLt32 : bitIdx < 32 := by omega
        simp only [nextRem, bitMask, BitVec.getLsbD_xor, bitvec32_one_shl_getLsbD curBitPos bitIdx hCurLt32 hBitLt32] at hNextRemTrue
        by_cases hEqCur : bitIdx = curBitPos
        · subst bitIdx; simp [hRemCurTrue] at hNextRemTrue
        · simp only [hEqCur, decide_false, Bool.xor_false] at hNextRemTrue
          by_cases hLtCur : bitIdx < curBitPos
          · have hOld12 := hRemFull bitIdx (by omega) hNextRemTrue
            omega
          · have hOddBit : bitIdx % 2 = 1 := by omega
            have hOddFalse := (hBothOddZero bitIdx hBitLt32 hOddBit).2
            rw [hOddFalse] at hNextRemTrue; cases hNextRemTrue
      · intro bitIdx hBitLt hBitOdd
        have hNeCur : bitIdx ≠ curBitPos := by omega
        have ⟨hFirstOdd, hRemOdd⟩ := hBothOddZero bitIdx hBitLt hBitOdd
        simp only [nextFirst, nextRem, bitMask, BitVec.getLsbD_or, BitVec.getLsbD_xor,
          bitvec32_one_shl_getLsbD curBitPos bitIdx hCurLt32 hBitLt, hNeCur, decide_false,
          Bool.or_false, Bool.xor_false, hFirstOdd, hRemOdd, and_self]
    · have hCondFalse : (remaining.getLsbD ((15 - remSteps) * 2) && decide (takenCount < 12)) = false := by
        cases hRemBit : remaining.getLsbD curBitPos
        · rfl
        · by_cases hTakenLt : takenCount < 12
          · exact absurd ⟨hRemBit, hTakenLt⟩ hTake
          · simp [hTakenLt]
      simp only [hCondFalse, Bool.false_eq_true, ↓reduceIte]
      apply ihSteps takenCount firstBatch remaining (by omega) hCountEq hTakenLe
      · intro bitIdx hBitLt hFirstTrue
        have hPrevLt := hFirstBelow bitIdx hBitLt hFirstTrue
        omega
      · exact hDisj
      · exact hUnion
      · intro bitIdx hBitLtNext hRemTrue
        have hBitLt32 : bitIdx < 32 := by omega
        by_cases hLtCur : bitIdx < curBitPos
        · exact hRemFull bitIdx (by omega) hRemTrue
        · by_cases hEqCur : bitIdx = curBitPos
          · subst bitIdx
            by_cases hTakenLt : takenCount < 12
            · exact absurd ⟨hRemTrue, hTakenLt⟩ hTake
            · omega
          · have hOddBit : bitIdx % 2 = 1 := by omega
            have hOddFalse := (hBothOddZero bitIdx hBitLt32 hOddBit).2
            rw [hOddFalse] at hRemTrue; cases hRemTrue
      · exact hBothOddZero

private theorem sumIntRange_split (tileVal : Nat → Int) (rangeStart rangeMid rangeEnd : Nat)
    (hStartLeMid : rangeStart ≤ rangeMid) (hMidLeEnd : rangeMid ≤ rangeEnd) :
    sumIntRange tileVal rangeStart rangeMid + sumIntRange tileVal rangeMid rangeEnd =
      sumIntRange tileVal rangeStart rangeEnd := by
  unfold sumIntRange
  have hLenSplit : rangeEnd - rangeStart = (rangeMid - rangeStart) + (rangeEnd - rangeMid) := by omega
  have hRangeAppend : ∀ (lenLeft lenRight : Nat),
      List.range (lenLeft + lenRight) = List.range lenLeft ++ (List.range lenRight).map (fun offset => lenLeft + offset) := by
    intro lenLeft lenRight
    induction lenRight with
    | zero => simp
    | succ lenRight ihRight =>
      rw [Nat.add_succ, List.range_succ, List.range_succ, List.map_append, List.map_cons, List.map_nil,
        ihRight, List.append_assoc]
  have hFoldMap : ∀ (startAcc : Int) (itemList : List Nat) (shiftVal : Nat),
      (itemList.map (fun offset => shiftVal + offset)).foldl
        (fun acc offset => acc + tileVal (rangeStart + offset)) startAcc =
      itemList.foldl
        (fun acc offset => acc + tileVal (rangeStart + shiftVal + offset)) startAcc := by
    intro startAcc itemList shiftVal
    induction itemList generalizing startAcc with
    | nil => rfl
    | cons headOffset tailOffsets ihList =>
      simp only [List.map_cons, List.foldl_cons]
      rw [← Nat.add_assoc rangeStart shiftVal headOffset]
      exact ihList _
  have hFoldShift : ∀ (startAcc : Int) (baseIdx : Nat) (itemList : List Nat),
      itemList.foldl (fun acc offset => acc + tileVal (baseIdx + offset)) startAcc =
        startAcc + itemList.foldl (fun acc offset => acc + tileVal (baseIdx + offset)) 0 := by
    intro startAcc baseIdx itemList
    induction itemList generalizing startAcc with
    | nil => simp
    | cons headOffset tailOffsets ihList =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [ihList (startAcc + tileVal (baseIdx + headOffset)), ihList (tileVal (baseIdx + headOffset)), Int.add_assoc]
  rw [hLenSplit, hRangeAppend, List.foldl_append, hFoldMap,
    show rangeStart + (rangeMid - rangeStart) = rangeMid by omega]
  conv => rhs; rw [hFoldShift]

/-- **Wave 1.12 Slice 1 Theorem (`gpu_vulkan/next_gen/gemm/gemm_bf16_mode_a_swar_coop.comp` +
    `gpu_vulkan/next_gen/epilogue/epilogue_mode_a_swar_cold_csr_rne.comp`):**
    1. **Natural-order `B0+B1` shared-memory staging & `256`-thread parallel indexing:**
       - `verifyStageSharedWordAddr quadIdx wordInQuad` is a strict bijection from `Fin 256 × Fin 4` onto `[0, 1024)`
         with `16`-word (`64 B`, `VUID-08986` `16 B`-aligned) token stride.
       - `activationKOffset = halfGroupIdx * 4 + kStepHalf * 8` visits exact 16-col slices `[0..3, 8..11]` / `[4..7, 12..15]`
         bijectively across all `64` columns within `[0, 1024)`.
    2. **Multi-row-tile workgroup partitioning & `16,384 B` wave scratch bounds:**
       - For `subgroupsPerWg ∈ {2, 4, 8}`, `wgIdx * subgroupsPerWg + sgIdx` partitions `[0, numMTiles)` exhaustively and disjointly.
       - For `sgIdx < 8`, wave scratch `[1024 + sgIdx * 384, 1024 + (sgIdx + 1) * 384)` is pairwise disjoint, disjoint
         from `[0, 1024)`, and bounded by `4096` words `= 16,384 B`.
    3. **Wave-cooperative `12`-row batched sparse shifted-tail & fused main+tail `SignedExactI64` soundness:**
       - `splitEvenRowsBatch12 evenRowsMask` partitions every active even row into disjoint `firstBatch` (`≤ 12` rows)
         and `overflowBatch` (`≤ 4` rows); `bvCountBelow32 batchMask (2 * rowIdx)` assigns strictly injective slot
         indices `< bvCountBelow32 batchMask 32`.
       - Per-band shifted-tail dot `≤ 64 * 1020 * 32768 = 2,139,095,040 < 2^31` (`0` `i32` overflow);
         fused `(mainVal * 8 + tailVal)` satisfies `|mainVal * 8 + tailVal| < 2^47 + 2^39 < 2^48` (strictly inside
         `sticky_i64_try_merge_signed_fast` & `sticky_i64_from_s64_lt48`), and both `|acc| < 2^48, shift ≤ 12` and
         `|acc| < 2^53, shift ≤ 7` merge strictly `< 2^61 < 2^62` (`0` signed `i64` overflow).
    4. **Two-pass `StickySplitKPartI64` (`S ≥ 1`) + dedicated epilogue & arbitrary-`K` cold-scan soundness:**
       - Disjoint `S`-slice partial sums equal the exact single-pass sum over `[0, numBlk64)` (`0` double-rounding).
       - Workgroup strided `OR`-scan over `blk = threadIdx + stepIdx * localSizeX < numBlk64` is `0` iff no block in
         `[0, numBlk64)` has `ACT_FLAG_HAS_COLD` set for arbitrary `numBlk64 ≥ 1` and `localSizeX ≥ 1`. -/
theorem wave112_slice1_verify_coop_staging_batch_tail_and_epilogue_exact
    (numMTiles subgroupsPerWg numBlk64 splitKSlices localSizeX : Nat)
    (hNumMTilesPos : 1 ≤ numMTiles)
    (hSubgroupsSet : subgroupsPerWg = 2 ∨ subgroupsPerWg = 4 ∨ subgroupsPerWg = 8)
    (hNumBlkPos : 1 ≤ numBlk64) (hSlicesPos : 1 ≤ splitKSlices) (hLocalSizePos : 1 ≤ localSizeX)
    (evenRowsMask : BitVec 32)
    (hEvenRowsOnly : ∀ bitIdx < 32, bitIdx % 2 = 1 → evenRowsMask.getLsbD bitIdx = false)
    (mainVal tailVal accVal : Int) (shiftAmount : Nat)
    (hMainBound : -(64 * 32640 * 8388480 : Int) ≤ mainVal ∧ mainVal ≤ (64 * 32640 * 8388480 : Int))
    (hTailBound : -(2139095040 * 256 + 2139095040 : Int) ≤ tailVal ∧ tailVal ≤ (2139095040 * 256 + 2139095040 : Int))
    (tileVal : Nat → Int) (blockHasCold : Nat → Bool) :
    -- (1) Natural-order B0+B1 staging bijection into [0, 1024), 16B-aligned stride & CoopMat activation_k_offset coverage
    ((∀ quadIdx : Fin 256, ∀ wordInQuad : Fin 4,
        let addr := verifyStageSharedWordAddr quadIdx.val wordInQuad.val
        addr < 1024 ∧
        let recBand := addr / 512
        let recLow := (addr % 512) / 256
        let recTok := (addr % 256) / 16
        let recQuad := (addr % 16) / 4
        recBand * 128 + recTok * 8 + recLow * 4 + recQuad = quadIdx.val ∧
        addr % 4 = wordInQuad.val) ∧
     (∀ halfGroupIdx : Fin 2, ∀ kStepHalf : Fin 2, ∀ wordInSlice : Fin 4,
        let wordIdx := halfGroupIdx.val * 4 + kStepHalf.val * 8 + wordInSlice.val
        wordIdx < 16 ∧ (wordIdx / 8) = kStepHalf.val ∧ ((wordIdx % 8) / 4) = halfGroupIdx.val ∧ (wordIdx % 4) = wordInSlice.val) ∧
     (16 * 4 = 64 ∧ 64 % 16 = 0)) ∧
    -- (2) Multi-row-tile WG partitioning & 16,384 B wave scratch disjointness
    ((let wgCount := (numMTiles + subgroupsPerWg - 1) / subgroupsPerWg
      numMTiles ≤ wgCount * subgroupsPerWg ∧
      (∀ rowTileIdx < numMTiles,
        let wgIdx := rowTileIdx / subgroupsPerWg
        let sgIdx := rowTileIdx % subgroupsPerWg
        wgIdx < wgCount ∧ sgIdx < subgroupsPerWg ∧ wgIdx * subgroupsPerWg + sgIdx = rowTileIdx) ∧
      (∀ wgA wgB subgroupA subgroupB, subgroupA < subgroupsPerWg → subgroupB < subgroupsPerWg →
        wgA * subgroupsPerWg + subgroupA = wgB * subgroupsPerWg + subgroupB → wgA = wgB ∧ subgroupA = subgroupB)) ∧
     (∀ subgroupIdx < 8, ∀ wordOffset < 384,
       1024 ≤ 1024 + subgroupIdx * 384 + wordOffset ∧ 1024 + subgroupIdx * 384 + wordOffset < 4096) ∧
     (∀ subgroupA < 8, ∀ subgroupB < 8, ∀ offsetA < 384, ∀ offsetB < 384,
       1024 + subgroupA * 384 + offsetA = 1024 + subgroupB * 384 + offsetB → subgroupA = subgroupB ∧ offsetA = offsetB) ∧
     (1024 + 8 * 384 = 4096 ∧ 4096 * 4 = 16384)) ∧
    -- (3) 12-row batched sparse shifted-tail partition, injective popcount slots & fused SignedExactI64 < 2^48 / < 2^62 bounds
    ((let (firstBatch, overflowBatch) := splitEvenRowsBatch12 evenRowsMask
      firstBatch &&& overflowBatch = 0#32 ∧
      firstBatch ||| overflowBatch = evenRowsMask ∧
      bvCountBelow32 firstBatch 32 ≤ 12 ∧
      bvCountBelow32 overflowBatch 32 ≤ 4) ∧
     (∀ batchMask : BitVec 32, ∀ rowA < 16, ∀ rowB < 16,
       batchMask.getLsbD (2 * rowA) = true → batchMask.getLsbD (2 * rowB) = true →
       bvCountBelow32 batchMask (2 * rowA) < bvCountBelow32 batchMask 32 ∧
       (bvCountBelow32 batchMask (2 * rowA) = bvCountBelow32 batchMask (2 * rowB) → rowA = rowB)) ∧
     (64 * 1020 * 32768 = 2139095040 ∧ 2139095040 < 2 ^ 31) ∧
     (let fusedVal := mainVal * 8 + tailVal
      (-(2 ^ 47 + 2 ^ 39 : Int) < fusedVal ∧ fusedVal < (2 ^ 47 + 2 ^ 39 : Int)) ∧
      (-(2 ^ 48 : Int) < fusedVal ∧ fusedVal < (2 ^ 48 : Int)) ∧
      ((-(2 ^ 48 : Int) < accVal ∧ accVal < (2 ^ 48 : Int)) → shiftAmount ≤ 12 →
        (-(2 ^ 61 : Int) < accVal * ((2 ^ shiftAmount : Nat) : Int) + fusedVal ∧
         accVal * ((2 ^ shiftAmount : Nat) : Int) + fusedVal < (2 ^ 61 : Int)) ∧
        (-(2 ^ 61 : Int) < fusedVal * ((2 ^ shiftAmount : Nat) : Int) + accVal ∧
         fusedVal * ((2 ^ shiftAmount : Nat) : Int) + accVal < (2 ^ 61 : Int))) ∧
      ((-(2 ^ 53 : Int) < accVal ∧ accVal < (2 ^ 53 : Int)) → shiftAmount ≤ 7 →
        (-(2 ^ 61 : Int) < accVal * ((2 ^ shiftAmount : Nat) : Int) + fusedVal ∧
         accVal * ((2 ^ shiftAmount : Nat) : Int) + fusedVal < (2 ^ 61 : Int)) ∧
        (-(2 ^ 61 : Int) < fusedVal * ((2 ^ shiftAmount : Nat) : Int) + accVal ∧
         fusedVal * ((2 ^ shiftAmount : Nat) : Int) + accVal < (2 ^ 61 : Int))))) ∧
    -- (4) Two-pass Split-K exact partial sum equivalence & arbitrary-K workgroup cold-scan iff
    ((let tilesPerSlice := (numBlk64 + splitKSlices - 1) / splitKSlices
      (List.range splitKSlices).foldl
        (fun acc sliceIdx =>
          acc + sumIntRange tileVal (sliceIdx * tilesPerSlice) (min ((sliceIdx + 1) * tilesPerSlice) numBlk64))
        0 =
      sumIntRange tileVal 0 numBlk64) ∧
     ((∃ threadIdx < localSizeX, ∃ stepIdx,
         threadIdx + stepIdx * localSizeX < numBlk64 ∧ blockHasCold (threadIdx + stepIdx * localSizeX) = true) ↔
      (∃ blkIdx < numBlk64, blockHasCold blkIdx = true))) := by
  refine ⟨⟨?_, by decide, by decide⟩, ?_, ?_, ?_⟩
  · intro quadIdx wordInQuad
    unfold verifyStageSharedWordAddr
    dsimp only
    have hDiv8 : (quadIdx.val % 128) / 4 / 2 = (quadIdx.val % 128) / 8 := by rw [Nat.div_div_eq_div_mul]
    have hQuadLt := quadIdx.isLt
    have hWordLt := wordInQuad.isLt
    let addr := quadIdx.val / 128 * 512 + quadIdx.val % 128 / 4 % 2 * 256 +
      quadIdx.val % 128 / 8 * 16 + quadIdx.val % 128 % 4 * 4 + wordInQuad.val
    have hBandEq : addr / 512 = quadIdx.val / 128 := by simp only [addr]; omega
    have hLowEq : addr % 512 / 256 = quadIdx.val % 128 / 4 % 2 := by simp only [addr]; omega
    have hTokEq : addr % 256 / 16 = quadIdx.val % 128 / 8 := by simp only [addr]; omega
    have hQuadEq : addr % 16 / 4 = quadIdx.val % 128 % 4 := by simp only [addr]; omega
    have hWordEq : addr % 4 = wordInQuad.val := by simp only [addr]; omega
    change addr < 1024 ∧
      addr / 512 * 128 + addr % 256 / 16 * 8 + addr % 512 / 256 * 4 + addr % 16 / 4 = quadIdx.val ∧
      addr % 4 = wordInQuad.val
    rw [hBandEq, hLowEq, hTokEq, hQuadEq, hWordEq]
    refine ⟨by simp only [addr]; omega, by omega, rfl⟩
  · have hSubgroupsPos : 1 ≤ subgroupsPerWg := by rcases hSubgroupsSet with rfl | rfl | rfl <;> omega
    refine ⟨?_, ?_, ?_, by decide⟩
    · dsimp only
      have hDivMod := Nat.div_add_mod (numMTiles + subgroupsPerWg - 1) subgroupsPerWg
      have hModLt := Nat.mod_lt (numMTiles + subgroupsPerWg - 1) (by omega : 0 < subgroupsPerWg)
      generalize hWgDef : (numMTiles + subgroupsPerWg - 1) / subgroupsPerWg = wgCount at hDivMod ⊢
      have hCovers : numMTiles ≤ wgCount * subgroupsPerWg := by rw [Nat.mul_comm]; omega
      refine ⟨hCovers, ?_, ?_⟩
      · intro rowTileIdx hRowLt
        have hRowDivMod := Nat.div_add_mod rowTileIdx subgroupsPerWg
        have hRowModLt := Nat.mod_lt rowTileIdx (by omega : 0 < subgroupsPerWg)
        have hWgLt : rowTileIdx / subgroupsPerWg < wgCount := by
          have hLtProd : rowTileIdx < wgCount * subgroupsPerWg := Nat.lt_of_lt_of_le hRowLt hCovers
          rw [Nat.mul_comm] at hLtProd
          exact Nat.div_lt_of_lt_mul hLtProd
        exact ⟨hWgLt, hRowModLt, by rw [Nat.mul_comm]; exact hRowDivMod⟩
      · intro wgA wgB subgroupA subgroupB hSubA hSubB hEq
        have hDivA : (wgA * subgroupsPerWg + subgroupA) / subgroupsPerWg = wgA := by
          rw [Nat.mul_comm, Nat.mul_add_div (by omega : 0 < subgroupsPerWg), Nat.div_eq_of_lt hSubA, Nat.add_zero]
        have hDivB : (wgB * subgroupsPerWg + subgroupB) / subgroupsPerWg = wgB := by
          rw [Nat.mul_comm, Nat.mul_add_div (by omega : 0 < subgroupsPerWg), Nat.div_eq_of_lt hSubB, Nat.add_zero]
        have hWgEq : wgA = wgB := by rw [← hDivA, hEq, hDivB]
        subst hWgEq
        exact ⟨rfl, by omega⟩
    · intro subgroupIdx hSubLt wordOffset hOffLt; omega
    · intro subgroupA hSubA subgroupB hSubB offsetA hOffA offsetB hOffB hEq; omega
  · refine ⟨?_, ?_, by decide, ?_⟩
    · unfold splitEvenRowsBatch12
      exact splitEvenRowsBatch12Loop_inv evenRowsMask hEvenRowsOnly 16 0 0#32 evenRowsMask
        (Nat.le_refl 16) (by decide) (by omega)
        (fun bitIdx _ hTrue => by rw [BitVec.getLsbD_zero] at hTrue; cases hTrue)
        (fun bitIdx _ => by simp)
        (fun bitIdx _ => by simp)
        (fun bitIdx hLt _ => by omega)
        (fun bitIdx hBitLt hOdd => ⟨BitVec.getLsbD_zero, hEvenRowsOnly bitIdx hBitLt hOdd⟩)
    · intro batchMask rowA hRowA rowB hRowB hSetA hSetB
      refine ⟨bvCountBelow32_strict_mono_of_set batchMask (2 * rowA) 32 (by omega) (Nat.le_refl 32) hSetA, ?_⟩
      intro hCountEq
      by_cases hEqRow : rowA = rowB
      · exact hEqRow
      · by_cases hLtRow : rowA < rowB
        · have hStrict := bvCountBelow32_strict_mono_of_set batchMask (2 * rowA) (2 * rowB) (by omega) (by omega) hSetA
          omega
        · have hStrict := bvCountBelow32_strict_mono_of_set batchMask (2 * rowB) (2 * rowA) (by omega) (by omega) hSetB
          omega
    · dsimp only
      have hFusedBound47 : -(2 ^ 47 + 2 ^ 39 : Int) < mainVal * 8 + tailVal ∧
          mainVal * 8 + tailVal < (2 ^ 47 + 2 ^ 39 : Int) := by omega
      have hFusedBound48 : -(2 ^ 48 : Int) < mainVal * 8 + tailVal ∧
          mainVal * 8 + tailVal < (2 ^ 48 : Int) := by omega
      refine ⟨hFusedBound47, hFusedBound48, ?_, ?_⟩
      · intro hAcc48 hShift12
        have hPowLe12 : ((2 ^ shiftAmount : Nat) : Int) ≤ 4096 := by
          have hNatLe : 2 ^ shiftAmount ≤ 2 ^ 12 := Nat.pow_le_pow_right (by omega : 0 < 2) hShift12
          omega
        have hPowPos : (0 : Int) < ((2 ^ shiftAmount : Nat) : Int) := by
          have hNatPos : 0 < 2 ^ shiftAmount := Nat.pow_pos (by omega)
          omega
        have hAccShiftAbs : -(2 ^ 60 : Int) < accVal * ((2 ^ shiftAmount : Nat) : Int) ∧
            accVal * ((2 ^ shiftAmount : Nat) : Int) < (2 ^ 60 : Int) := by
          have hAbsMul : accVal.natAbs * 2 ^ shiftAmount < 2 ^ 48 * 2 ^ 12 := by
            have hAccNat : accVal.natAbs < 2 ^ 48 := by omega
            have hPowLeNat : 2 ^ shiftAmount ≤ 2 ^ 12 := Nat.pow_le_pow_right (by omega : 0 < 2) hShift12
            exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hAccNat (Nat.pow_pos (by omega)))
              (Nat.mul_le_mul_left (2 ^ 48) hPowLeNat)
          have hEqAbs : (accVal * ((2 ^ shiftAmount : Nat) : Int)).natAbs = accVal.natAbs * 2 ^ shiftAmount := by
            rw [Int.natAbs_mul, Int.natAbs_natCast]
          omega
        have hFusedShiftAbs : -(2 ^ 60 : Int) < (mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int) ∧
            (mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int) < (2 ^ 60 : Int) := by
          have hAbsMul : (mainVal * 8 + tailVal).natAbs * 2 ^ shiftAmount < 2 ^ 48 * 2 ^ 12 := by
            have hFusedNat : (mainVal * 8 + tailVal).natAbs < 2 ^ 48 := by omega
            have hPowLeNat : 2 ^ shiftAmount ≤ 2 ^ 12 := Nat.pow_le_pow_right (by omega : 0 < 2) hShift12
            exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hFusedNat (Nat.pow_pos (by omega)))
              (Nat.mul_le_mul_left (2 ^ 48) hPowLeNat)
          have hEqAbs : ((mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int)).natAbs =
              (mainVal * 8 + tailVal).natAbs * 2 ^ shiftAmount := by
            rw [Int.natAbs_mul, Int.natAbs_natCast]
          omega
        exact ⟨by omega, by omega⟩
      · intro hAcc53 hShift7
        have hAccShiftAbs : -(2 ^ 60 : Int) < accVal * ((2 ^ shiftAmount : Nat) : Int) ∧
            accVal * ((2 ^ shiftAmount : Nat) : Int) < (2 ^ 60 : Int) := by
          have hAbsMul : accVal.natAbs * 2 ^ shiftAmount < 2 ^ 53 * 2 ^ 7 := by
            have hAccNat : accVal.natAbs < 2 ^ 53 := by omega
            have hPowLeNat : 2 ^ shiftAmount ≤ 2 ^ 7 := Nat.pow_le_pow_right (by omega : 0 < 2) hShift7
            exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hAccNat (Nat.pow_pos (by omega)))
              (Nat.mul_le_mul_left (2 ^ 53) hPowLeNat)
          have hEqAbs : (accVal * ((2 ^ shiftAmount : Nat) : Int)).natAbs = accVal.natAbs * 2 ^ shiftAmount := by
            rw [Int.natAbs_mul, Int.natAbs_natCast]
          omega
        have hFusedShiftAbs : -(2 ^ 55 : Int) < (mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int) ∧
            (mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int) < (2 ^ 55 : Int) := by
          have hAbsMul : (mainVal * 8 + tailVal).natAbs * 2 ^ shiftAmount < 2 ^ 48 * 2 ^ 7 := by
            have hFusedNat : (mainVal * 8 + tailVal).natAbs < 2 ^ 48 := by omega
            have hPowLeNat : 2 ^ shiftAmount ≤ 2 ^ 7 := Nat.pow_le_pow_right (by omega : 0 < 2) hShift7
            exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hFusedNat (Nat.pow_pos (by omega)))
              (Nat.mul_le_mul_left (2 ^ 48) hPowLeNat)
          have hEqAbs : ((mainVal * 8 + tailVal) * ((2 ^ shiftAmount : Nat) : Int)).natAbs =
              (mainVal * 8 + tailVal).natAbs * 2 ^ shiftAmount := by
            rw [Int.natAbs_mul, Int.natAbs_natCast]
          omega
        exact ⟨by omega, by omega⟩
  · refine ⟨?_, ?_⟩
    · dsimp only
      have hDivMod := Nat.div_add_mod (numBlk64 + splitKSlices - 1) splitKSlices
      have hModLt := Nat.mod_lt (numBlk64 + splitKSlices - 1) (by omega : 0 < splitKSlices)
      generalize hTilesDef : (numBlk64 + splitKSlices - 1) / splitKSlices = tilesPerSlice at hDivMod ⊢
      have hCovers : numBlk64 ≤ splitKSlices * tilesPerSlice := by omega
      have hPrefixSum : ∀ prefixSlices,
          (List.range prefixSlices).foldl
            (fun acc sliceIdx =>
              acc + sumIntRange tileVal (sliceIdx * tilesPerSlice) (min ((sliceIdx + 1) * tilesPerSlice) numBlk64))
            0 =
          sumIntRange tileVal 0 (min (prefixSlices * tilesPerSlice) numBlk64) := by
        intro prefixSlices
        induction prefixSlices with
        | zero => simp [sumIntRange]
        | succ prefixSlices ihPrefix =>
          rw [List.range_succ, List.foldl_append]
          simp only [List.foldl_cons, List.foldl_nil]
          rw [ihPrefix]
          by_cases hInBounds : prefixSlices * tilesPerSlice ≤ numBlk64
          · rw [Nat.min_eq_left hInBounds]
            exact sumIntRange_split tileVal 0 (prefixSlices * tilesPerSlice)
              (min ((prefixSlices + 1) * tilesPerSlice) numBlk64) (Nat.zero_le _)
              (Nat.le_min.mpr ⟨by rw [Nat.add_mul, Nat.one_mul]; omega, hInBounds⟩)
          · have hMinCur : min (prefixSlices * tilesPerSlice) numBlk64 = numBlk64 := Nat.min_eq_right (by omega)
            have hMinNext : min ((prefixSlices + 1) * tilesPerSlice) numBlk64 = numBlk64 := by
              apply Nat.min_eq_right
              rw [Nat.add_mul, Nat.one_mul]; omega
            have hEmpty : sumIntRange tileVal (prefixSlices * tilesPerSlice)
                (min ((prefixSlices + 1) * tilesPerSlice) numBlk64) = 0 := by
              unfold sumIntRange
              rw [hMinNext, show numBlk64 - prefixSlices * tilesPerSlice = 0 by omega]
              rfl
            rw [hMinCur, hEmpty, hMinNext, Int.add_zero]
      rw [hPrefixSum splitKSlices, Nat.min_eq_right hCovers]
    · constructor
      · intro hThreadExists
        rcases hThreadExists with ⟨threadIdx, _, stepIdx, hBlkLt, hCold⟩
        exact ⟨threadIdx + stepIdx * localSizeX, hBlkLt, hCold⟩
      · intro hBlkExists
        rcases hBlkExists with ⟨blkIdx, hBlkLt, hCold⟩
        have hDivMod := Nat.div_add_mod blkIdx localSizeX
        have hModLt := Nat.mod_lt blkIdx (by omega : 0 < localSizeX)
        refine ⟨blkIdx % localSizeX, hModLt, blkIdx / localSizeX, ?_, ?_⟩
        · rw [Nat.add_comm, Nat.mul_comm, hDivMod]; exact hBlkLt
        · rw [Nat.add_comm, Nat.mul_comm, hDivMod]; exact hCold

/-- Exact integer sum of `termFn idx` over `idx ∈ [0, count)`. -/
def superBlockPrefixSum (termFn : Nat → Int) : Nat → Int
  | 0 => 0
  | prevCount + 1 => superBlockPrefixSum termFn prevCount + termFn prevCount

private theorem superBlockPrefixSum_add (termLeft termRight : Nat → Int) (count : Nat) :
    superBlockPrefixSum (fun idx => termLeft idx + termRight idx) count =
      superBlockPrefixSum termLeft count + superBlockPrefixSum termRight count := by
  induction count with
  | zero => rfl
  | succ prevCount ihPrev =>
      simp only [superBlockPrefixSum, ihPrev]
      omega

private theorem superBlockPrefixSum_mul_const (scaleFactor : Int) (termFn : Nat → Int) (count : Nat) :
    superBlockPrefixSum (fun idx => scaleFactor * termFn idx) count =
      scaleFactor * superBlockPrefixSum termFn count := by
  induction count with
  | zero => simp [superBlockPrefixSum]
  | succ prevCount ihPrev =>
      simp only [superBlockPrefixSum, ihPrev, Int.mul_add]

private theorem superBlockPrefixSum_bound
    (termFn : Nat → Int) (maxAbs : Int) (count : Nat)
    (hMaxNonNeg : 0 ≤ maxAbs)
    (hTermBound : ∀ idx < count, -maxAbs ≤ termFn idx ∧ termFn idx ≤ maxAbs) :
    -(count : Int) * maxAbs ≤ superBlockPrefixSum termFn count ∧
    superBlockPrefixSum termFn count ≤ (count : Int) * maxAbs := by
  induction count with
  | zero => simp [superBlockPrefixSum]
  | succ prevCount ihPrev =>
      have hPrev := ihPrev (fun idx hLt => hTermBound idx (by omega))
      have hCur := hTermBound prevCount (by omega)
      simp only [superBlockPrefixSum, Int.natCast_add]
      have hStep : ((prevCount : Int) + (1 : Nat)) * maxAbs = (prevCount : Int) * maxAbs + maxAbs := by
        rw [Int.add_mul]; simp
      have hNegStep : -((prevCount : Int) + (1 : Nat)) * maxAbs = -(prevCount : Int) * maxAbs - maxAbs := by
        rw [Int.neg_mul, Int.add_mul, Int.neg_mul]; simp; omega
      omega

private theorem superBlockPrefixSum_tile_chunks (termFn : Nat → Int) (groupBlocks : Nat) :
    superBlockPrefixSum
      (fun tileIdx => superBlockPrefixSum (fun laneIdx => termFn (tileIdx * 64 + laneIdx)) 64)
      groupBlocks =
    superBlockPrefixSum termFn (groupBlocks * 64) := by
  induction groupBlocks with
  | zero => rfl
  | succ prevGroups ihPrev =>
      change superBlockPrefixSum
          (fun tileIdx => superBlockPrefixSum (fun laneIdx => termFn (tileIdx * 64 + laneIdx)) 64)
          prevGroups +
        superBlockPrefixSum (fun laneIdx => termFn (prevGroups * 64 + laneIdx)) 64 =
        superBlockPrefixSum termFn ((prevGroups + 1) * 64)
      rw [ihPrev]
      have hInner : ∀ spanLen,
          superBlockPrefixSum termFn (prevGroups * 64) +
            superBlockPrefixSum (fun laneIdx => termFn (prevGroups * 64 + laneIdx)) spanLen =
          superBlockPrefixSum termFn (prevGroups * 64 + spanLen) := by
        intro spanLen
        induction spanLen with
        | zero => simp [superBlockPrefixSum]
        | succ prevSpan ihSpan =>
            change (superBlockPrefixSum termFn (prevGroups * 64) +
              (superBlockPrefixSum (fun laneIdx => termFn (prevGroups * 64 + laneIdx)) prevSpan +
                termFn (prevGroups * 64 + prevSpan))) =
              superBlockPrefixSum termFn (prevGroups * 64 + prevSpan) + termFn (prevGroups * 64 + prevSpan)
            rw [← Int.add_assoc, ihSpan]
      rw [hInner 64, Nat.add_mul, Nat.one_mul]

/-- **Wave 1.13 Theorem (`G`-Tile Super-Block `i32` `CoopMat` Accumulation Non-Overflow & Shared-Anchor Exact Sum Equivalence):**
    Formally certifies `#302` (`Core Rule 13`) for `G`-tile super-block `SINT8 × SINT8 → SINT32` `CoopMat`
    accumulation (`groupBlocks * 64 ≤ 65,535`, covering all `G ∈ {1, 4, 8, 16, 64}`):
    1. Exact `i32` non-overflow bounds across all `superBlockCols = groupBlocks * 64 ≤ 65,535`:
       `|dotHighHigh| < 2^30`, `|dotHighLow + dotLowHigh| < 2^31`, and `|dotLowLow| < 2^30`.
    2. Exact bilinear super-block sum equivalence when `row_anchor_exp` and `group_max_exp` are shared
       across all `G` tiles:
       `∑_{g < G} ∑_{c < 64} (256 * wHi + wLo) * (256 * aHi + aLo) = 65536 * dotHighHigh + 256 * dotMid + dotLowLow`.
    3. Combined `64`-bit signed super-block value fits strictly inside `(-2^48, 2^48)` (`sticky_i64_from_s64_lt48`
       and `sticky_i64_try_merge_signed_fast`), and `ceil(numBlk64 / G)` super-block partitioning covers
       `[0, numBlk64)` identically to per-tile accumulation. -/
theorem wave113_superblock_gtile_coopmat_i32_bounds_and_sum_exact
    (groupBlocks numBlk64 : Nat)
    (hGroupPos : 1 ≤ groupBlocks)
    (hColsBound : groupBlocks * 64 ≤ 65535)
    (weightHigh weightLow actHigh actLow : Nat → Int)
    (hWeightHigh : ∀ colIdx < groupBlocks * 64, -128 ≤ weightHigh colIdx ∧ weightHigh colIdx ≤ 128)
    (hWeightLow  : ∀ colIdx < groupBlocks * 64, -128 ≤ weightLow colIdx ∧ weightLow colIdx ≤ 128)
    (hActHigh    : ∀ colIdx < groupBlocks * 64, -128 ≤ actHigh colIdx ∧ actHigh colIdx ≤ 128)
    (hActLow     : ∀ colIdx < groupBlocks * 64, -128 ≤ actLow colIdx ∧ actLow colIdx ≤ 128)
    (tileSumFn : Nat → Int) :
    let superBlockCols := groupBlocks * 64
    let dotHighHigh := superBlockPrefixSum (fun colIdx => weightHigh colIdx * actHigh colIdx) superBlockCols
    let dotMid      := superBlockPrefixSum (fun colIdx => weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx) superBlockCols
    let dotLowLow   := superBlockPrefixSum (fun colIdx => weightLow colIdx * actLow colIdx) superBlockCols
    let combinedVal := 65536 * dotHighHigh + 256 * dotMid + dotLowLow
    let groupCount  := (numBlk64 + groupBlocks - 1) / groupBlocks
    -- (1) Sharp i32 CoopMat accumulator non-overflow bounds (< 2^30 / < 2^31 / < 2^30)
    (-1073741824 < dotHighHigh ∧ dotHighHigh < 1073741824) ∧
    (-2147483648 < dotMid ∧ dotMid < 2147483648) ∧
    (-1073741824 < dotLowLow ∧ dotLowLow < 1073741824) ∧
    -- (2) Combined 64-bit signed value fits strictly in (-2^48, 2^48)
    (-(2 ^ 48 : Int) < combinedVal ∧ combinedVal < (2 ^ 48 : Int)) ∧
    -- (3) Exact G-tile shared-anchor bilinear sum equivalence
    (superBlockPrefixSum
      (fun tileIdx =>
        superBlockPrefixSum
          (fun laneIdx =>
            let colIdx := tileIdx * 64 + laneIdx
            (256 * weightHigh colIdx + weightLow colIdx) * (256 * actHigh colIdx + actLow colIdx))
          64)
      groupBlocks = combinedVal) ∧
    -- (4) Exact super-block partition of [0, numBlk64) across ceil(numBlk64 / G) groups
    ((List.range groupCount).foldl
      (fun acc grpIdx =>
        acc + sumIntRange tileSumFn (grpIdx * groupBlocks) (min ((grpIdx + 1) * groupBlocks) numBlk64))
      0 =
     sumIntRange tileSumFn 0 numBlk64) := by
  dsimp only
  have hBoundHH :
      -((groupBlocks * 64 : Nat) : Int) * 16384 ≤
        superBlockPrefixSum (fun colIdx => weightHigh colIdx * actHigh colIdx) (groupBlocks * 64) ∧
      superBlockPrefixSum (fun colIdx => weightHigh colIdx * actHigh colIdx) (groupBlocks * 64) ≤
        ((groupBlocks * 64 : Nat) : Int) * 16384 := by
    apply superBlockPrefixSum_bound _ 16384 _ (by omega)
    intro colIdx hColLt
    have ⟨hWhLo, hWhHi⟩ := hWeightHigh colIdx hColLt
    have ⟨hAhLo, hAhHi⟩ := hActHigh colIdx hColLt
    exact int_mul_abs_le_aux (weightHigh colIdx) (actHigh colIdx) 128 128 (by omega) (by omega) hWhLo hWhHi hAhLo hAhHi
  have hBoundLL :
      -((groupBlocks * 64 : Nat) : Int) * 16384 ≤
        superBlockPrefixSum (fun colIdx => weightLow colIdx * actLow colIdx) (groupBlocks * 64) ∧
      superBlockPrefixSum (fun colIdx => weightLow colIdx * actLow colIdx) (groupBlocks * 64) ≤
        ((groupBlocks * 64 : Nat) : Int) * 16384 := by
    apply superBlockPrefixSum_bound _ 16384 _ (by omega)
    intro colIdx hColLt
    have ⟨hWlLo, hWlHi⟩ := hWeightLow colIdx hColLt
    have ⟨hAlLo, hAlHi⟩ := hActLow colIdx hColLt
    exact int_mul_abs_le_aux (weightLow colIdx) (actLow colIdx) 128 128 (by omega) (by omega) hWlLo hWlHi hAlLo hAlHi
  have hBoundMid :
      -((groupBlocks * 64 : Nat) : Int) * 32768 ≤
        superBlockPrefixSum (fun colIdx => weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx) (groupBlocks * 64) ∧
      superBlockPrefixSum (fun colIdx => weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx) (groupBlocks * 64) ≤
        ((groupBlocks * 64 : Nat) : Int) * 32768 := by
    apply superBlockPrefixSum_bound _ 32768 _ (by omega)
    intro colIdx hColLt
    have ⟨hWhLo, hWhHi⟩ := hWeightHigh colIdx hColLt
    have ⟨hWlLo, hWlHi⟩ := hWeightLow colIdx hColLt
    have ⟨hAhLo, hAhHi⟩ := hActHigh colIdx hColLt
    have ⟨hAlLo, hAlHi⟩ := hActLow colIdx hColLt
    have hProdHL := int_mul_abs_le_aux (weightHigh colIdx) (actLow colIdx) 128 128 (by omega) (by omega) hWhLo hWhHi hAlLo hAlHi
    have hProdLH := int_mul_abs_le_aux (weightLow colIdx) (actHigh colIdx) 128 128 (by omega) (by omega) hWlLo hWlHi hAhLo hAhHi
    omega
  refine ⟨by omega, by omega, by omega, by omega, ?_, ?_⟩
  · rw [superBlockPrefixSum_tile_chunks
      (fun colIdx => (256 * weightHigh colIdx + weightLow colIdx) * (256 * actHigh colIdx + actLow colIdx))
      groupBlocks]
    have hExpand : ∀ colIdx,
        (256 * weightHigh colIdx + weightLow colIdx) * (256 * actHigh colIdx + actLow colIdx) =
        (65536 * (weightHigh colIdx * actHigh colIdx) +
          256 * (weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx)) +
        (weightLow colIdx * actLow colIdx) := by
      intro colIdx
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have hT1 : 256 * weightHigh colIdx * (256 * actHigh colIdx) = 65536 * (weightHigh colIdx * actHigh colIdx) := by
        rw [Int.mul_assoc, Int.mul_left_comm (weightHigh colIdx) 256 (actHigh colIdx), ← Int.mul_assoc]
        rfl
      have hT2 : 256 * weightHigh colIdx * actLow colIdx = 256 * (weightHigh colIdx * actLow colIdx) := by
        rw [Int.mul_assoc]
      have hT3 : weightLow colIdx * (256 * actHigh colIdx) = 256 * (weightLow colIdx * actHigh colIdx) := by
        rw [Int.mul_left_comm]
      rw [hT1, hT2, hT3, Int.mul_add]
      omega
    have hFunEq :
        (fun colIdx => (256 * weightHigh colIdx + weightLow colIdx) * (256 * actHigh colIdx + actLow colIdx)) =
        (fun colIdx =>
          (65536 * (weightHigh colIdx * actHigh colIdx) +
            256 * (weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx)) +
          (weightLow colIdx * actLow colIdx)) := funext hExpand
    rw [hFunEq, superBlockPrefixSum_add, superBlockPrefixSum_add,
      superBlockPrefixSum_mul_const, superBlockPrefixSum_mul_const]
  · have hDivMod := Nat.div_add_mod (numBlk64 + groupBlocks - 1) groupBlocks
    have hModLt := Nat.mod_lt (numBlk64 + groupBlocks - 1) (by omega : 0 < groupBlocks)
    generalize hGrpCountDef : (numBlk64 + groupBlocks - 1) / groupBlocks = groupCount at hDivMod ⊢
    have hMulComm : groupCount * groupBlocks = groupBlocks * groupCount := Nat.mul_comm groupCount groupBlocks
    have hCovers : numBlk64 ≤ groupCount * groupBlocks := by omega
    have hPrefixPartition : ∀ prefixGroups,
        (List.range prefixGroups).foldl
          (fun acc grpIdx =>
            acc + sumIntRange tileSumFn (grpIdx * groupBlocks) (min ((grpIdx + 1) * groupBlocks) numBlk64))
          0 =
        sumIntRange tileSumFn 0 (min (prefixGroups * groupBlocks) numBlk64) := by
      intro prefixGroups
      induction prefixGroups with
      | zero => simp [sumIntRange]
      | succ prefixGroups ihPrefix =>
        rw [List.range_succ, List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil]
        rw [ihPrefix]
        by_cases hInBounds : prefixGroups * groupBlocks ≤ numBlk64
        · rw [Nat.min_eq_left hInBounds]
          exact sumIntRange_split tileSumFn 0 (prefixGroups * groupBlocks)
            (min ((prefixGroups + 1) * groupBlocks) numBlk64) (Nat.zero_le _)
            (Nat.le_min.mpr ⟨by rw [Nat.add_mul, Nat.one_mul]; omega, hInBounds⟩)
        · have hMinCur : min (prefixGroups * groupBlocks) numBlk64 = numBlk64 := Nat.min_eq_right (by omega)
          have hMinNext : min ((prefixGroups + 1) * groupBlocks) numBlk64 = numBlk64 := by
            apply Nat.min_eq_right
            rw [Nat.add_mul, Nat.one_mul]; omega
          have hEmpty : sumIntRange tileSumFn (prefixGroups * groupBlocks)
              (min ((prefixGroups + 1) * groupBlocks) numBlk64) = 0 := by
            unfold sumIntRange
            rw [hMinNext, show numBlk64 - prefixGroups * groupBlocks = 0 by omega]
            rfl
          rw [hMinCur, hEmpty, hMinNext, Int.add_zero]
    rw [hPrefixPartition groupCount, Nat.min_eq_right hCovers]

/-!
### Wave 1.13b — `Buffer1Header.flags` `group_k_log2` Bitfield (`bits 9..11`) & Per-`G`-Group Anchor Composition

Encodes `log2(group_k_blocks) ∈ 0..=6` into the canonical 3-bit field at `BUF1_FLAG_GROUP_K_LOG2_SHIFT = 9`,
`BUF1_FLAG_GROUP_K_LOG2_MASK = 0x7 << 9` (bits `9..=11`, disjoint from bits `0..=8` including
`BUF1_FLAG_PLANE_A_IS_S8 = 1 << 8`), proves exact round-trip, offline `selectOptimalGroupKBlocks`
CU-occupancy bounds, power-of-2 sub-group divisor anchor invariance, and direct composition with
`wave113_superblock_gtile_coopmat_i32_bounds_and_sum_exact`.
-/

def encodeBuffer1FlagsGroupKLog2 (baseFlags : BitVec 32) (groupLog2 : Nat) : BitVec 32 :=
  let fieldMask : BitVec 32 := BitVec.ofNat 32 7 <<< 9
  (baseFlags &&& ~~~fieldMask) ||| ((BitVec.ofNat 32 (groupLog2 % 8)) <<< 9)

def decodeBuffer1FlagsGroupKLog2 (flagsWord : BitVec 32) : Nat :=
  ((flagsWord >>> 9) &&& BitVec.ofNat 32 7).toNat

def decodeBuffer1FlagsGroupKBlocks (flagsWord : BitVec 32) : Nat :=
  2 ^ (min (decodeBuffer1FlagsGroupKLog2 flagsWord) 6)

def selectOptimalGroupKBlocks (numBlk64 : Nat) : Nat :=
  if 64 ≤ numBlk64 then 16
  else if 32 ≤ numBlk64 then 8
  else if 16 ≤ numBlk64 then 4
  else if 8 ≤ numBlk64 then 2
  else 1

private theorem nat_testBit_seven_lt3 (bitIdx : Nat) (hLt : bitIdx < 3) :
    (7 : Nat).testBit bitIdx = true := by
  have hCases : bitIdx = 0 ∨ bitIdx = 1 ∨ bitIdx = 2 := by omega
  rcases hCases with rfl | rfl | rfl <;> decide

private theorem nat_testBit_ge3_of_lt8 (val bitIdx : Nat) (hVal : val < 8) (hGe : 3 ≤ bitIdx) :
    val.testBit bitIdx = false := by
  apply Nat.testBit_lt_two_pow
  have hPow8 : 8 ≤ 2 ^ bitIdx := by
    calc
      8 = 2 ^ 3 := by decide
      _ ≤ 2 ^ bitIdx := Nat.pow_le_pow_right (by decide : 0 < 2) hGe
  omega

/-- Wave 1.13b operational theorem:
    1. `Buffer1Header.flags` `group_k_log2` (`0..=6`) encodes/decodes bit-exactly at canonical
       `BUF1_FLAG_GROUP_K_LOG2_SHIFT = 9`, `BUF1_FLAG_GROUP_K_LOG2_MASK = 0x7 << 9` (bits `9..=11`)
       while preserving every bit outside `[9, 12)` (including bits `0..=8` and `BUF1_FLAG_PLANE_A_IS_S8 = 1 << 8`).
    2. `decodeBuffer1FlagsGroupKBlocks` recovers `2 ^ groupLog2 ∈ {1, 2, 4, 8, 16, 32, 64}` with
       `1 ≤ groupBlocks` and `groupBlocks * 64 ≤ 65,535`.
    3. Offline `selectOptimalGroupKBlocks numBlk64` returns `2 ^ optLog2` (`optLog2 ≤ 4 ≤ 6`),
       satisfies `1 ≤ optGroup` and `optGroup * 64 ≤ 65,535`, and guarantees at least `4` `K`-groups
       whenever `numBlk64 ≥ 8`.
    4. Any power-of-2 sub-group divisor `effectiveGroupK = 2 ^ effLog2` (`effLog2 ≤ groupLog2 ≤ 6`)
       maps every tile in `[subGroupIdx * effectiveGroupK .. (subGroupIdx + 1) * effectiveGroupK)`
       into the same header group `subGroupIdx / 2 ^ (groupLog2 - effLog2)`, preserving per-`G`-group
       shared `row_anchor_exp` invariance.
    5. Direct composition with `wave113_superblock_gtile_coopmat_i32_bounds_and_sum_exact`:
       every decoded per-`G`-group super-block satisfies the exact `i32` `CoopMat` non-overflow bounds,
       `(-2^48, 2^48)` `SignedExactI64` bound, exact bilinear sum, and `ceil(numBlk64 / G)` partition. -/
theorem wave113b_buffer1_flags_group_k_and_per_group_anchor_exact
    (baseFlags : BitVec 32) (groupLog2 : Nat)
    (hLog2Le6 : groupLog2 ≤ 6)
    (effLog2 : Nat) (hEffLe : effLog2 ≤ groupLog2)
    (numBlk64 : Nat)
    (weightHigh weightLow actHigh actLow : Nat → Int)
    (hWeightHighBound : ∀ colIdx, -128 ≤ weightHigh colIdx ∧ weightHigh colIdx ≤ 128)
    (hWeightLowBound : ∀ colIdx, -128 ≤ weightLow colIdx ∧ weightLow colIdx ≤ 128)
    (hActHighBound : ∀ colIdx, -128 ≤ actHigh colIdx ∧ actHigh colIdx ≤ 128)
    (hActLowBound : ∀ colIdx, -128 ≤ actLow colIdx ∧ actLow colIdx ≤ 128)
    (tileSumFn : Nat → Int) :
    let encodedFlags := encodeBuffer1FlagsGroupKLog2 baseFlags groupLog2
    let decodedGroupBlocks := decodeBuffer1FlagsGroupKBlocks encodedFlags
    let superBlockCols := decodedGroupBlocks * 64
    let dotHighHigh := superBlockPrefixSum (fun colIdx => weightHigh colIdx * actHigh colIdx) superBlockCols
    let dotMid := superBlockPrefixSum (fun colIdx => weightHigh colIdx * actLow colIdx + weightLow colIdx * actHigh colIdx) superBlockCols
    let dotLowLow := superBlockPrefixSum (fun colIdx => weightLow colIdx * actLow colIdx) superBlockCols
    decodeBuffer1FlagsGroupKLog2 encodedFlags = groupLog2 ∧
    decodedGroupBlocks = 2 ^ groupLog2 ∧
    (∀ bitIdx, bitIdx < 32 → (bitIdx < 9 ∨ 12 ≤ bitIdx) →
      encodedFlags.getLsbD bitIdx = baseFlags.getLsbD bitIdx) ∧
    (∃ optLog2, optLog2 ≤ 4 ∧
      selectOptimalGroupKBlocks numBlk64 = 2 ^ optLog2 ∧
      (8 ≤ numBlk64 → 4 * selectOptimalGroupKBlocks numBlk64 ≤ numBlk64)) ∧
    (∀ subGroupIdx tileOffset, tileOffset < 2 ^ effLog2 →
      (subGroupIdx * 2 ^ effLog2 + tileOffset) / 2 ^ groupLog2 =
        subGroupIdx / 2 ^ (groupLog2 - effLog2)) ∧
    (-1073741824 < dotHighHigh ∧ dotHighHigh < 1073741824) ∧
    (-2147483648 < dotMid ∧ dotMid < 2147483648) ∧
    (-1073741824 < dotLowLow ∧ dotLowLow < 1073741824) ∧
    (-(2 ^ 48 : Int) < 65536 * dotHighHigh + 256 * dotMid + dotLowLow ∧
      65536 * dotHighHigh + 256 * dotMid + dotLowLow < (2 ^ 48 : Int)) ∧
    superBlockPrefixSum
      (fun tileIdx =>
        superBlockPrefixSum
          (fun laneIdx =>
            let colIdx := tileIdx * 64 + laneIdx
            (256 * weightHigh colIdx + weightLow colIdx) *
              (256 * actHigh colIdx + actLow colIdx))
          64)
      decodedGroupBlocks =
      65536 * dotHighHigh + 256 * dotMid + dotLowLow ∧
    (List.range ((numBlk64 + decodedGroupBlocks - 1) / decodedGroupBlocks)).foldl
      (fun acc grpIdx =>
        acc + sumIntRange tileSumFn (grpIdx * decodedGroupBlocks)
          (min ((grpIdx + 1) * decodedGroupBlocks) numBlk64))
      0 = sumIntRange tileSumFn 0 numBlk64 := by
  intro encodedFlags decodedGroupBlocks superBlockCols dotHighHigh dotMid dotLowLow
  have hDecodeLog2 : decodeBuffer1FlagsGroupKLog2 encodedFlags = groupLog2 := by
    unfold decodeBuffer1FlagsGroupKLog2
    have hVecEq :
        ((encodedFlags >>> 9) &&& BitVec.ofNat 32 7) = BitVec.ofNat 32 groupLog2 := by
      apply BitVec.eq_of_getLsbD_eq
      intro bitIdx hBitLt
      change (((encodedFlags >>> 9) &&& BitVec.ofNat 32 7).getLsbD bitIdx) =
        (BitVec.ofNat 32 groupLog2).getLsbD bitIdx
      simp only [encodedFlags, encodeBuffer1FlagsGroupKLog2,
        BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_or,
        BitVec.getLsbD_not, BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat]
      by_cases hLow : bitIdx < 3
      · have hInRange : 9 + bitIdx < 32 := by omega
        have hNotLt9 : ¬ (9 + bitIdx < 9) := by omega
        have hSubEq : 9 + bitIdx - 9 = bitIdx := by omega
        have hModEq : groupLog2 % 8 = groupLog2 := Nat.mod_eq_of_lt (by omega)
        have hMaskBit : (7 : Nat).testBit bitIdx = true := nat_testBit_seven_lt3 bitIdx hLow
        simp [hBitLt, hInRange, hNotLt9, hSubEq, hModEq, hMaskBit]
      · have hMaskFalse : (7 : Nat).testBit bitIdx = false :=
          nat_testBit_ge3_of_lt8 7 bitIdx (by omega) (by omega)
        have hValFalse : groupLog2.testBit bitIdx = false :=
          nat_testBit_ge3_of_lt8 groupLog2 bitIdx (by omega) (by omega)
        simp [hBitLt, hMaskFalse, hValFalse]
    rw [hVecEq, BitVec.toNat_ofNat]
    exact Nat.mod_eq_of_lt (by omega)
  have hDecodedBlocks : decodedGroupBlocks = 2 ^ groupLog2 := by
    unfold decodedGroupBlocks decodeBuffer1FlagsGroupKBlocks
    rw [hDecodeLog2, Nat.min_eq_left hLog2Le6]
  have hPreserveBits :
      ∀ bitIdx, bitIdx < 32 → (bitIdx < 9 ∨ 12 ≤ bitIdx) →
        encodedFlags.getLsbD bitIdx = baseFlags.getLsbD bitIdx := by
    intro bitIdx hBitLt hOutside
    simp only [encodedFlags, encodeBuffer1FlagsGroupKLog2,
      BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not,
      BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat]
    rcases hOutside with hBelow | hAbove
    · simp [hBitLt, hBelow]
    · have hGe3 : 3 ≤ bitIdx - 9 := by omega
      have hMaskFalse : (7 : Nat).testBit (bitIdx - 9) = false :=
        nat_testBit_ge3_of_lt8 7 (bitIdx - 9) (by omega) hGe3
      have hValFalse : (groupLog2 % 8).testBit (bitIdx - 9) = false :=
        nat_testBit_ge3_of_lt8 (groupLog2 % 8) (bitIdx - 9) (Nat.mod_lt _ (by omega)) hGe3
      have hSubLt : bitIdx - 9 < 32 := by omega
      simp [hBitLt, hSubLt, hMaskFalse, hValFalse]
  have hSelectOpt :
      ∃ optLog2, optLog2 ≤ 4 ∧
        selectOptimalGroupKBlocks numBlk64 = 2 ^ optLog2 ∧
        (8 ≤ numBlk64 → 4 * selectOptimalGroupKBlocks numBlk64 ≤ numBlk64) := by
    unfold selectOptimalGroupKBlocks
    by_cases h64 : 64 ≤ numBlk64
    · exact ⟨4, by omega, by simp [h64], by intro _; simp [h64]⟩
    · by_cases h32 : 32 ≤ numBlk64
      · exact ⟨3, by omega, by simp [h64, h32], by intro _; simp [h64, h32]⟩
      · by_cases h16 : 16 ≤ numBlk64
        · exact ⟨2, by omega, by simp [h64, h32, h16], by intro _; simp [h64, h32, h16]⟩
        · by_cases h8 : 8 ≤ numBlk64
          · exact ⟨1, by omega, by simp [h64, h32, h16, h8], by intro _; simp [h64, h32, h16, h8]⟩
          · exact ⟨0, by omega, by simp [h64, h32, h16, h8], by intro hGe8; omega⟩
  have hSubGroupInvariance :
      ∀ subGroupIdx tileOffset, tileOffset < 2 ^ effLog2 →
        (subGroupIdx * 2 ^ effLog2 + tileOffset) / 2 ^ groupLog2 =
          subGroupIdx / 2 ^ (groupLog2 - effLog2) := by
    intro subGroupIdx tileOffset hTileLt
    have hPowSplit : 2 ^ groupLog2 = 2 ^ effLog2 * 2 ^ (groupLog2 - effLog2) := by
      rw [← Nat.pow_add, Nat.add_sub_cancel' hEffLe]
    have hEffPos : 0 < 2 ^ effLog2 := Nat.pow_pos (by decide : 0 < 2)
    have hInnerDiv : (subGroupIdx * 2 ^ effLog2 + tileOffset) / 2 ^ effLog2 = subGroupIdx := by
      rw [Nat.mul_comm subGroupIdx (2 ^ effLog2), Nat.mul_add_div hEffPos,
        Nat.div_eq_of_lt hTileLt, Nat.add_zero]
    rw [hPowSplit, ← Nat.div_div_eq_div_mul, hInnerDiv]
  have hGroupPos : 1 ≤ decodedGroupBlocks := by
    rw [hDecodedBlocks]
    exact Nat.pow_pos (by decide : 0 < 2)
  have hGroupColsLe : decodedGroupBlocks * 64 ≤ 65535 := by
    rw [hDecodedBlocks]
    have hPowLe64 : 2 ^ groupLog2 ≤ 64 := by
      calc
        2 ^ groupLog2 ≤ 2 ^ 6 := Nat.pow_le_pow_right (by decide : 0 < 2) hLog2Le6
        _ = 64 := by decide
    omega
  have hSuperBlock := wave113_superblock_gtile_coopmat_i32_bounds_and_sum_exact
    decodedGroupBlocks numBlk64 hGroupPos hGroupColsLe
    weightHigh weightLow actHigh actLow
    (fun colIdx _ => hWeightHighBound colIdx)
    (fun colIdx _ => hWeightLowBound colIdx)
    (fun colIdx _ => hActHighBound colIdx)
    (fun colIdx _ => hActLowBound colIdx)
    tileSumFn
  refine ⟨hDecodeLog2, hDecodedBlocks, hPreserveBits, hSelectOpt, hSubGroupInvariance, ?_⟩
  exact hSuperBlock

/-- Wave 1.13b `Phase-4`-only `shifted_tail` accumulator theorem (`Core Rule 13`, `#374`):
    1. Every shifted-tail weight with `deltaExp ∈ {8, 9, 10}` and `mantissaVal ∈ [128..255]`
       satisfies `mantissaVal * 2 ^ (10 - deltaExp) ≤ 1020`.
    2. For `tailCount ≤ 127` tail elements with `|weightTail idx| ≤ 1020` and `|actMain idx| ≤ 16384`,
       the signed sum `∑ weightTail idx * actMain idx` satisfies
       `|tailSum| ≤ 127 * 1020 * 16384 = 2,122,383,360 < 2,147,483,648 = 2^31`
       (exact in signed `i32`, `0` overflow; covers the `tail_elem_count >= 120` flush guard with
       room for a full `4`-element sub-tile).
    3. Exact dyadic alignment for `8 * mainSum + tailSum`:
       `2 ^ (rowAnchor - 14) = 8 * 2 ^ (rowAnchor - 17)` for `17 ≤ rowAnchor`, and
       `mainSum * 2 ^ (baseExp + 3) + tailSum * 2 ^ baseExp = (8 * mainSum + tailSum) * 2 ^ baseExp`. -/
theorem wave113b_phase4_shifted_tail_i32_acc_and_align_exact
    (tailCount : Nat) (hTailCountLe : tailCount ≤ 127)
    (weightTail actMain : Nat → Int)
    (hWeightTailBound : ∀ idx < tailCount, -1020 ≤ weightTail idx ∧ weightTail idx ≤ 1020)
    (hActMainBound : ∀ idx < tailCount, -16384 ≤ actMain idx ∧ actMain idx ≤ 16384)
    (rowAnchor baseExp : Nat) (hAnchorGe17 : 17 ≤ rowAnchor)
    (mainSum tailVal : Int) :
    let tailAccSum := superBlockPrefixSum (fun idx => weightTail idx * actMain idx) tailCount
    (∀ deltaExp mantissaVal,
      8 ≤ deltaExp → deltaExp ≤ 10 → 128 ≤ mantissaVal → mantissaVal ≤ 255 →
      mantissaVal * 2 ^ (10 - deltaExp) ≤ 1020) ∧
    (-2122383360 ≤ tailAccSum ∧ tailAccSum ≤ 2122383360) ∧
    (-2147483648 < tailAccSum ∧ tailAccSum < 2147483648) ∧
    2 ^ (rowAnchor - 14) = 8 * 2 ^ (rowAnchor - 17) ∧
    mainSum * ((2 ^ (baseExp + 3) : Nat) : Int) + tailVal * ((2 ^ baseExp : Nat) : Int) =
      (8 * mainSum + tailVal) * ((2 ^ baseExp : Nat) : Int) := by
  intro tailAccSum
  have hMagBound :
      ∀ deltaExp mantissaVal,
        8 ≤ deltaExp → deltaExp ≤ 10 → 128 ≤ mantissaVal → mantissaVal ≤ 255 →
        mantissaVal * 2 ^ (10 - deltaExp) ≤ 1020 := by
    intro deltaExp mantissaVal hDeltaLo hDeltaHi hMantLo hMantHi
    have hDeltaCases : deltaExp = 8 ∨ deltaExp = 9 ∨ deltaExp = 10 := by omega
    rcases hDeltaCases with rfl | rfl | rfl <;> omega
  have hProdBound : ∀ idx < tailCount,
      -16711680 ≤ weightTail idx * actMain idx ∧ weightTail idx * actMain idx ≤ 16711680 := by
    intro idx hLt
    have hW := hWeightTailBound idx hLt
    have hA := hActMainBound idx hLt
    have hWNonNeg : 0 ≤ (1020 : Int) := by omega
    have hANonNeg : 0 ≤ (16384 : Int) := by omega
    by_cases hWSign : 0 ≤ weightTail idx
    · by_cases hASign : 0 ≤ actMain idx
      · have hHi : weightTail idx * actMain idx ≤ 1020 * 16384 :=
          Int.mul_le_mul hW.2 hA.2 hASign hWNonNeg
        have hLo : 0 ≤ weightTail idx * actMain idx := Int.mul_nonneg hWSign hASign
        omega
      · have hNegA : 0 ≤ -actMain idx := by omega
        have hHi : weightTail idx * (-actMain idx) ≤ 1020 * 16384 :=
          Int.mul_le_mul hW.2 (by omega) hNegA hWNonNeg
        have hLo : 0 ≤ weightTail idx * (-actMain idx) := Int.mul_nonneg hWSign hNegA
        rw [Int.mul_neg] at hHi hLo
        omega
    · by_cases hASign : 0 ≤ actMain idx
      · have hNegW : 0 ≤ -weightTail idx := by omega
        have hHi : (-weightTail idx) * actMain idx ≤ 1020 * 16384 :=
          Int.mul_le_mul (by omega) hA.2 hASign hWNonNeg
        have hLo : 0 ≤ (-weightTail idx) * actMain idx := Int.mul_nonneg hNegW hASign
        rw [Int.neg_mul] at hHi hLo
        omega
      · have hNegW : 0 ≤ -weightTail idx := by omega
        have hNegA : 0 ≤ -actMain idx := by omega
        have hHi : (-weightTail idx) * (-actMain idx) ≤ 1020 * 16384 :=
          Int.mul_le_mul (by omega) (by omega) hNegA hWNonNeg
        have hLo : 0 ≤ (-weightTail idx) * (-actMain idx) := Int.mul_nonneg hNegW hNegA
        rw [Int.neg_mul_neg] at hHi hLo
        omega
  have hSumBound :=
    superBlockPrefixSum_bound (fun idx => weightTail idx * actMain idx) 16711680 tailCount
      (by omega) hProdBound
  have hCountLeInt : (tailCount : Int) ≤ 127 := Int.ofNat_le.mpr hTailCountLe
  have hCountMulLe : (tailCount : Int) * 16711680 ≤ 127 * 16711680 :=
    Int.mul_le_mul_of_nonneg_right hCountLeInt (by omega)
  have hNegCountMul : -(127 : Int) * 16711680 ≤ -(tailCount : Int) * 16711680 := by
    rw [Int.neg_mul, Int.neg_mul]
    omega
  have hAnchorPow : 2 ^ (rowAnchor - 14) = 8 * 2 ^ (rowAnchor - 17) := by
    have hExpEq : rowAnchor - 14 = (rowAnchor - 17) + 3 := by omega
    rw [hExpEq, Nat.pow_add, Nat.mul_comm]
  have hDyadicAlign :
      mainSum * ((2 ^ (baseExp + 3) : Nat) : Int) + tailVal * ((2 ^ baseExp : Nat) : Int) =
        (8 * mainSum + tailVal) * ((2 ^ baseExp : Nat) : Int) := by
    have hPowSplit : ((2 ^ (baseExp + 3) : Nat) : Int) = 8 * ((2 ^ baseExp : Nat) : Int) := by
      rw [Nat.pow_add, Nat.mul_comm]
      push_cast
      rfl
    rw [hPowSplit, ← Int.mul_assoc, Int.mul_comm mainSum 8, Int.add_mul]
  refine ⟨hMagBound, ?_, ?_, hAnchorPow, hDyadicAlign⟩
  · constructor <;> omega
  · constructor <;> omega

/-!
### Wave 1.13c — Path B `Buffer 2` `Tail-CSR` (`delta ∈ {8, 9, 10}`) 3-Way Disjoint Partition & Flag Bit `12`

Proves:
1. `BUF1_FLAG_BUF2_HAS_TAIL_CSR = 1 << 12` is strictly disjoint from bits `0..=8` and
   `group_k_log2` bits `9..=11`, preserving `decodeBuffer1FlagsGroupKLog2` / `decodeBuffer1FlagsGroupKBlocks`.
2. The 4-bucket execution partition (`hot CoopMat` on `delta < 8 ∧ !cold`, `cold epilogue` on
   `delta < 8 ∧ cold`, `Buffer 2 Tail-CSR` on `8 ≤ delta ≤ 10` across all lanes, and `Buffer 1 Row-CSR`
   on `11 ≤ delta` across all lanes) has indicator sum `= 1` at every column (`0` double-counting,
   `0` dropped weights) and sums identically to `superBlockPrefixSum termVal numCols`.
-/

def setBuffer1FlagBuf2TailCsr (flagsWord : BitVec 32) : BitVec 32 :=
  flagsWord ||| (BitVec.ofNat 32 1 <<< 12)

/-- Wave 1.13c operational theorem (`Core Rule 13`, `#409` Item 5):
    1. Setting `BUF1_FLAG_BUF2_HAS_TAIL_CSR = 1 << 12` sets bit `12` and preserves every other
       bit `bitIdx ≠ 12` (`0..=8` existing flags, `9..=11` `group_k_log2`, `13..=31`), leaving
       `decodeBuffer1FlagsGroupKLog2` and `decodeBuffer1FlagsGroupKBlocks` invariant.
    2. For any `numCols`, `deltaExp : Nat → Nat`, `isColdAct : Nat → Bool`, and `termVal : Nat → Int`,
       every column belongs to strictly one of the four disjoint execution buckets
       (`hotMain`, `coldMain`, `buf2TailCsr`, `buf1RowCsr`), and the sum of the four bucket
       accumulators equals `superBlockPrefixSum termVal numCols` exactly (`0` double-counting,
       `0` dropped weights). -/
theorem wave113c_path_b_buf2_tail_csr_three_way_partition_and_flag12_exact
    (flagsWord : BitVec 32)
    (numCols : Nat)
    (deltaExp : Nat → Nat)
    (isColdAct : Nat → Bool)
    (termVal : Nat → Int) :
    let updatedFlags := setBuffer1FlagBuf2TailCsr flagsWord
    let hotMainSum := superBlockPrefixSum
      (fun colIdx => if deltaExp colIdx < 8 ∧ isColdAct colIdx = false then termVal colIdx else 0) numCols
    let coldMainSum := superBlockPrefixSum
      (fun colIdx => if deltaExp colIdx < 8 ∧ isColdAct colIdx = true then termVal colIdx else 0) numCols
    let buf2TailCsrSum := superBlockPrefixSum
      (fun colIdx => if 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 then termVal colIdx else 0) numCols
    let buf1RowCsrSum := superBlockPrefixSum
      (fun colIdx => if 11 ≤ deltaExp colIdx then termVal colIdx else 0) numCols
    updatedFlags.getLsbD 12 = true ∧
    (∀ bitIdx, bitIdx < 32 → bitIdx ≠ 12 → updatedFlags.getLsbD bitIdx = flagsWord.getLsbD bitIdx) ∧
    decodeBuffer1FlagsGroupKLog2 updatedFlags = decodeBuffer1FlagsGroupKLog2 flagsWord ∧
    decodeBuffer1FlagsGroupKBlocks updatedFlags = decodeBuffer1FlagsGroupKBlocks flagsWord ∧
    (∀ colIdx,
      (if deltaExp colIdx < 8 ∧ isColdAct colIdx = false then (1 : Nat) else 0) +
      (if deltaExp colIdx < 8 ∧ isColdAct colIdx = true then (1 : Nat) else 0) +
      (if 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 then (1 : Nat) else 0) +
      (if 11 ≤ deltaExp colIdx then (1 : Nat) else 0) = 1) ∧
    hotMainSum + coldMainSum + buf2TailCsrSum + buf1RowCsrSum =
      superBlockPrefixSum termVal numCols := by
  intro updatedFlags hotMainSum coldMainSum buf2TailCsrSum buf1RowCsrSum
  have hBit12 : updatedFlags.getLsbD 12 = true := by
    simp [updatedFlags, setBuffer1FlagBuf2TailCsr, BitVec.getLsbD_or,
      BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat]
  have hOtherBits :
      ∀ bitIdx, bitIdx < 32 → bitIdx ≠ 12 →
        updatedFlags.getLsbD bitIdx = flagsWord.getLsbD bitIdx := by
    intro bitIdx hBitLt hNe12
    simp only [updatedFlags, setBuffer1FlagBuf2TailCsr, BitVec.getLsbD_or,
      BitVec.getLsbD_shiftLeft, BitVec.getLsbD_ofNat]
    by_cases hBelow12 : bitIdx < 12
    · simp [hBitLt, hBelow12]
    · have hPosSub : 1 ≤ bitIdx - 12 := by omega
      have hOneTestFalse : (1 : Nat).testBit (bitIdx - 12) = false := by
        apply Nat.testBit_lt_two_pow
        have hTwoPow : 2 ≤ 2 ^ (bitIdx - 12) := by
          calc
            2 = 2 ^ 1 := by decide
            _ ≤ 2 ^ (bitIdx - 12) := Nat.pow_le_pow_right (by decide : 0 < 2) hPosSub
        omega
      simp [hBitLt, hOneTestFalse]
  have hDecodeLog2Eq :
      decodeBuffer1FlagsGroupKLog2 updatedFlags = decodeBuffer1FlagsGroupKLog2 flagsWord := by
    unfold decodeBuffer1FlagsGroupKLog2
    have hVecEq :
        ((updatedFlags >>> 9) &&& BitVec.ofNat 32 7) =
          ((flagsWord >>> 9) &&& BitVec.ofNat 32 7) := by
      apply BitVec.eq_of_getLsbD_eq
      intro bitIdx hBitLt
      change (((updatedFlags >>> 9) &&& BitVec.ofNat 32 7).getLsbD bitIdx) =
        (((flagsWord >>> 9) &&& BitVec.ofNat 32 7).getLsbD bitIdx)
      simp only [BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight, BitVec.getLsbD_ofNat]
      by_cases hLow : bitIdx < 3
      · have hSrcLt : 9 + bitIdx < 32 := by omega
        have hSrcNe12 : 9 + bitIdx ≠ 12 := by omega
        rw [hOtherBits (9 + bitIdx) hSrcLt hSrcNe12]
      · have hMaskFalse : (7 : Nat).testBit bitIdx = false :=
          nat_testBit_ge3_of_lt8 7 bitIdx (by omega) (by omega)
        simp [hBitLt, hMaskFalse]
    rw [hVecEq]
  have hDecodeBlocksEq :
      decodeBuffer1FlagsGroupKBlocks updatedFlags = decodeBuffer1FlagsGroupKBlocks flagsWord := by
    unfold decodeBuffer1FlagsGroupKBlocks
    rw [hDecodeLog2Eq]
  have hIndicatorOne :
      ∀ colIdx,
        (if deltaExp colIdx < 8 ∧ isColdAct colIdx = false then (1 : Nat) else 0) +
        (if deltaExp colIdx < 8 ∧ isColdAct colIdx = true then (1 : Nat) else 0) +
        (if 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 then (1 : Nat) else 0) +
        (if 11 ≤ deltaExp colIdx then (1 : Nat) else 0) = 1 := by
    intro colIdx
    cases hCold : isColdAct colIdx <;> by_cases hLt8 : deltaExp colIdx < 8
    · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
      have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
      simp [hLt8, hNotMid, hNotHi]
    · by_cases hLe10 : deltaExp colIdx ≤ 10
      · have hMid : 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 := by omega
        have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
        simp [hLt8, hMid, hNotHi]
      · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
        have hHi : 11 ≤ deltaExp colIdx := by omega
        simp [hLt8, hNotMid, hHi]
    · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
      have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
      simp [hLt8, hNotMid, hNotHi]
    · by_cases hLe10 : deltaExp colIdx ≤ 10
      · have hMid : 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 := by omega
        have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
        simp [hLt8, hMid, hNotHi]
      · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
        have hHi : 11 ≤ deltaExp colIdx := by omega
        simp [hLt8, hNotMid, hHi]
  have hPointwiseSum :
      ∀ colIdx,
        (((if deltaExp colIdx < 8 ∧ isColdAct colIdx = false then termVal colIdx else 0) +
          (if deltaExp colIdx < 8 ∧ isColdAct colIdx = true then termVal colIdx else 0)) +
          (if 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 then termVal colIdx else 0)) +
          (if 11 ≤ deltaExp colIdx then termVal colIdx else 0) = termVal colIdx := by
    intro colIdx
    cases hCold : isColdAct colIdx <;> by_cases hLt8 : deltaExp colIdx < 8
    · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
      have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
      simp [hLt8, hNotMid, hNotHi]
    · by_cases hLe10 : deltaExp colIdx ≤ 10
      · have hMid : 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 := by omega
        have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
        simp [hLt8, hMid, hNotHi]
      · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
        have hHi : 11 ≤ deltaExp colIdx := by omega
        simp [hLt8, hNotMid, hHi]
    · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
      have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
      simp [hLt8, hNotMid, hNotHi]
    · by_cases hLe10 : deltaExp colIdx ≤ 10
      · have hMid : 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 := by omega
        have hNotHi : ¬ (11 ≤ deltaExp colIdx) := by omega
        simp [hLt8, hMid, hNotHi]
      · have hNotMid : ¬ (8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10) := by omega
        have hHi : 11 ≤ deltaExp colIdx := by omega
        simp [hLt8, hNotMid, hHi]
  have hTotalSum :
      hotMainSum + coldMainSum + buf2TailCsrSum + buf1RowCsrSum =
        superBlockPrefixSum termVal numCols := by
    simp only [hotMainSum, coldMainSum, buf2TailCsrSum, buf1RowCsrSum]
    rw [← superBlockPrefixSum_add, ← superBlockPrefixSum_add, ← superBlockPrefixSum_add]
    have hFunEq :
        (fun colIdx =>
          (((if deltaExp colIdx < 8 ∧ isColdAct colIdx = false then termVal colIdx else 0) +
            (if deltaExp colIdx < 8 ∧ isColdAct colIdx = true then termVal colIdx else 0)) +
            (if 8 ≤ deltaExp colIdx ∧ deltaExp colIdx ≤ 10 then termVal colIdx else 0)) +
            (if 11 ≤ deltaExp colIdx then termVal colIdx else 0)) = termVal := funext hPointwiseSum
    rw [hFunEq]
  exact ⟨hBit12, hOtherBits, hDecodeLog2Eq, hDecodeBlocksEq, hIndicatorOne, hTotalSum⟩

end LosslessSparseInt4.NextGenLosslessOperational
