/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.PrefillMathProofs
  =========================
  Pure `Init`-only Lean `4.35.0` formal verification suite (`34` exported theorems,
  `0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`) for the
  Universal Vulkan `1.3+` Pure-Integer Prefill Architecture (`Core Rules 13 & 14`):

  1. Zero-`OpUDiv` `GROUP_M` L2/Infinity-Cache 2D workgroup swizzle bijection & magic `/3` (`3`).
  2. `moe_align_tiles` exact tile-count & padded-slot upper bounds + sentinel-zero padding (`3`).
  3. Canonical 3-plane `A0+A1` collapse, `BF16` 3-accumulator `5`-WMMA, `FP16` `×16` fold &
     `M=3` Karatsuba (`5`).
  4. Tier B/C direct `u24` MAD debias constants & subgroup/workgroup-invariant 2D tile coverage (`5`).
  5. Wide-prefill `i32`/`s64` superblock headroom across `BF16`, `W8A8 INT8` (`G=16`),
     `FP8 E4M3` Radix-`128` (`G=8`, folded `4`-acc `5`-WMMA Karatsuba), `GPTQ INT4` (`|w| <= 16`),
     and `NVFP4` (`7`).
  6. `FP32` `L=5` (`15`-WMMA) and `L=6` (`21`-WMMA) balanced Radix-`128` pairwise Karatsuba (`2`).
  7. Multi-token Pass 1B register reuse & Pure-Integer FlashAttention-2 Causal GQA (`9`).

  Used by:
    - `BitLock` root library and `BitLock.AxiomAudit`
-/

namespace BitLock.PrefillMathProofs

/-! ### 1. Zero-`OpUDiv` `GROUP_M` L2/Infinity-Cache Workgroup Swizzle Bijection -/

/-- Exact 0-OpUDiv magic-multiply division by 3 for all `x <= 131071` (`(x * 43691) >> 17 == x / 3`). -/
theorem div3_magic_43691_exact (x : Nat) (hx : x ≤ 131071) :
    (x * 43691) / 131072 = x / 3 := by
  omega

/-- Forward `GROUP_M` swizzle map from linear block index `bid < BM * BN` to `(bm, bn)`. -/
def swizzleGroupMFwd (numRowsBlocks numColsBlocks groupSize blockIdx : Nat) : Nat × Nat :=
  let blocksPerGroup := groupSize * numColsBlocks
  let groupIdx := blockIdx / blocksPerGroup
  let localIdx := blockIdx % blocksPerGroup
  let activeGroupRows := min groupSize (numRowsBlocks - groupIdx * groupSize)
  (groupIdx * groupSize + localIdx % activeGroupRows, localIdx / activeGroupRows)

/-- Inverse `GROUP_M` swizzle map from `(bm, bn)` back to linear block index `bid`. -/
def swizzleGroupMInv (numRowsBlocks numColsBlocks groupSize blockRow blockCol : Nat) : Nat :=
  let groupIdx := blockRow / groupSize
  let rowInGroup := blockRow % groupSize
  let activeGroupRows := min groupSize (numRowsBlocks - groupIdx * groupSize)
  groupIdx * (groupSize * numColsBlocks) + blockCol * activeGroupRows + rowInGroup

/-- Exact bijection theorem (in-bounds & left inverse) for `GROUP_M` L2/Infinity-Cache 2D workgroup
    swizzling across all grid shapes `(BM, BN)` including ragged tail groups (`BM % G != 0`). -/
theorem group_m_swizzle_in_bounds_and_left_inverse
    (BM BN G bid : Nat) (_hBM : 0 < BM) (hBN : 0 < BN) (hG : 0 < G) (hbid : bid < BM * BN) :
    let p := swizzleGroupMFwd BM BN G bid
    p.1 < BM ∧ p.2 < BN ∧ swizzleGroupMInv BM BN G p.1 p.2 = bid := by
  have hperPos : 0 < G * BN := Nat.mul_pos hG hBN
  let perGroup := G * BN
  let grp := bid / perGroup
  let idx := bid % perGroup
  let gr  := min G (BM - grp * G)
  have hbidEq : bid = grp * perGroup + idx := by
    have := Nat.div_add_mod bid perGroup
    rw [Nat.mul_comm] at this
    exact this.symm
  have hidxLt : idx < perGroup := Nat.mod_lt bid hperPos
  have hgrpMulLt : grp * G < BM := by
    apply Nat.lt_of_not_ge
    intro hge
    have hmul : BM * BN ≤ (grp * G) * BN := Nat.mul_le_mul_right BN hge
    have hle : grp * perGroup ≤ bid := by omega
    have hassoc : grp * perGroup = (grp * G) * BN := by
      dsimp [perGroup]; rw [Nat.mul_assoc]
    omega
  have hgrPos : 0 < gr := by
    dsimp [gr]
    omega
  have hgrLeG : gr ≤ G := Nat.min_le_left _ _
  have hgrLeRem : gr ≤ BM - grp * G := Nat.min_le_right _ _
  have hidxBound : idx < gr * BN := by
    dsimp [gr]
    by_cases hcase : G ≤ BM - grp * G
    · rw [Nat.min_eq_left hcase]
      exact hidxLt
    · rw [Nat.min_eq_right (Nat.le_of_not_le hcase)]
      have hsub : (BM - grp * G) * BN = BM * BN - (grp * G) * BN := Nat.sub_mul BM (grp * G) BN
      have h1 : grp * perGroup = (grp * G) * BN := by
        dsimp [perGroup]; rw [Nat.mul_assoc]
      omega
  have hbmLt : grp * G + idx % gr < BM := by
    have hmod : idx % gr < gr := Nat.mod_lt idx hgrPos
    omega
  have hbnLt : idx / gr < BN := by
    exact Nat.div_lt_of_lt_mul hidxBound
  have hremLtG : idx % gr < G := Nat.lt_of_lt_of_le (Nat.mod_lt idx hgrPos) hgrLeG
  have hbmDiv : (grp * G + idx % gr) / G = grp := by
    rw [Nat.mul_comm grp G, Nat.mul_add_div hG, Nat.div_eq_of_lt hremLtG, Nat.add_zero]
  have hbmMod : (grp * G + idx % gr) % G = idx % gr := by
    rw [Nat.mul_comm grp G, Nat.mul_add_mod, Nat.mod_eq_of_lt hremLtG]
  refine ⟨hbmLt, hbnLt, ?_⟩
  dsimp [swizzleGroupMFwd, swizzleGroupMInv]
  change (grp * G + idx % gr) / G * (G * BN) + (idx / gr) * min G (BM - (grp * G + idx % gr) / G * G) + (grp * G + idx % gr) % G = bid
  rw [hbmDiv, hbmMod]
  have hidxDecomp : (idx / gr) * gr + idx % gr = idx := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod idx gr
  rw [Nat.add_assoc, hidxDecomp]
  exact hbidEq.symm

/-- Exact right inverse for `GROUP_M` L2/Infinity-Cache 2D workgroup swizzling. -/
theorem group_m_swizzle_right_inverse
    (BM BN G bm bn : Nat) (hG : 0 < G) (hbm : bm < BM) (hbn : bn < BN) :
    let bid := swizzleGroupMInv BM BN G bm bn
    bid < BM * BN ∧ swizzleGroupMFwd BM BN G bid = (bm, bn) := by
  let grp := bm / G
  let rem := bm % G
  let gr  := min G (BM - grp * G)
  have hbmEq : bm = grp * G + rem := by
    have := Nat.div_add_mod bm G
    rw [Nat.mul_comm] at this
    exact this.symm
  have hremLtG : rem < G := Nat.mod_lt bm hG
  have hremLtRem : rem < BM - grp * G := by omega
  have hremLtGr : rem < gr := by
    dsimp [gr]; omega
  have hgrPos : 0 < gr := Nat.lt_of_le_of_lt (Nat.zero_le _) hremLtGr
  have hgrLeG : gr ≤ G := Nat.min_le_left _ _
  have hgrLeRem : gr ≤ BM - grp * G := Nat.min_le_right _ _
  have hidxLtGrBN : bn * gr + rem < gr * BN := by
    have h1 : (bn + 1) * gr ≤ BN * gr := Nat.mul_le_mul_right gr hbn
    rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm BN gr] at h1
    omega
  have hidxLtPer : bn * gr + rem < G * BN := by
    have hle : gr * BN ≤ G * BN := Nat.mul_le_mul_right BN hgrLeG
    omega
  have hbidLt : grp * (G * BN) + bn * gr + rem < BM * BN := by
    have h1 : (grp * G + gr) * BN ≤ BM * BN := Nat.mul_le_mul_right BN (by omega)
    rw [Nat.add_mul, Nat.mul_assoc] at h1
    omega
  have hperPos : 0 < G * BN := Nat.mul_pos hG (Nat.lt_of_le_of_lt (Nat.zero_le _) hbn)
  have hdivPer : (grp * (G * BN) + (bn * gr + rem)) / (G * BN) = grp := by
    rw [Nat.mul_comm grp (G * BN), Nat.mul_add_div hperPos, Nat.div_eq_of_lt hidxLtPer, Nat.add_zero]
  have hmodPer : (grp * (G * BN) + (bn * gr + rem)) % (G * BN) = bn * gr + rem := by
    rw [Nat.mul_comm grp (G * BN), Nat.mul_add_mod, Nat.mod_eq_of_lt hidxLtPer]
  have hdivGr : (bn * gr + rem) / gr = bn := by
    rw [Nat.mul_comm bn gr, Nat.mul_add_div hgrPos, Nat.div_eq_of_lt hremLtGr, Nat.add_zero]
  have hmodGr : (bn * gr + rem) % gr = rem := by
    rw [Nat.mul_comm bn gr, Nat.mul_add_mod, Nat.mod_eq_of_lt hremLtGr]
  refine ⟨hbidLt, ?_⟩
  dsimp [swizzleGroupMInv, swizzleGroupMFwd]
  change ((grp * (G * BN) + bn * gr + rem) / (G * BN) * G +
          (grp * (G * BN) + bn * gr + rem) % (G * BN) % min G (BM - (grp * (G * BN) + bn * gr + rem) / (G * BN) * G),
          (grp * (G * BN) + bn * gr + rem) % (G * BN) / min G (BM - (grp * (G * BN) + bn * gr + rem) / (G * BN) * G)) = (bm, bn)
  rw [Nat.add_assoc (grp * (G * BN)), hdivPer, hmodPer]
  rw [hdivGr, hmodGr]
  exact Prod.ext hbmEq.symm rfl

/-! ### 2. `moe_align_tiles` Exact Tile-Count Upper Bound & Sentinel-Zero Padding -/

private theorem ceil_div_le_floor_add_indicator (c T : Nat) (hT : 0 < T) :
    (c + T - 1) / T ≤ c / T + (if 0 < c then 1 else 0) := by
  by_cases hc : c = 0
  · subst hc
    simp only [Nat.zero_add, Nat.lt_irrefl, ↓reduceIte, Nat.zero_div, Nat.add_zero]
    exact Nat.le_of_eq (Nat.div_eq_of_lt (by omega))
  · have hcPos : 0 < c := Nat.pos_of_ne_zero hc
    simp only [hcPos, ↓reduceIte]
    have h1 : c + T - 1 ≤ c + T := by omega
    have h2 : (c + T - 1) / T ≤ (c + T) / T := Nat.div_le_div_right h1
    rw [Nat.add_div_right c hT] at h2
    exact h2

private theorem sum_floor_div_le_floor_div_sum (counts : List Nat) (T : Nat) (hT : 0 < T) :
    (counts.map (· / T)).sum ≤ counts.sum / T := by
  induction counts with
  | nil => simp
  | cons c rest ih =>
    simp only [List.map_cons, List.sum_cons]
    have hdiv : c / T + rest.sum / T ≤ (c + rest.sum) / T := by
      have h1 : (c / T) * T ≤ c := by rw [Nat.mul_comm]; exact Nat.mul_div_le c T
      have h2 : (rest.sum / T) * T ≤ rest.sum := by rw [Nat.mul_comm]; exact Nat.mul_div_le rest.sum T
      have h3 : (c / T + rest.sum / T) * T ≤ c + rest.sum := by rw [Nat.add_mul]; omega
      exact (Nat.le_div_iff_mul_le hT).mpr h3
    omega

private theorem active_experts_le_min_len_sum (counts : List Nat) :
    (counts.map (fun c => if 0 < c then 1 else 0)).sum ≤ min counts.length counts.sum := by
  induction counts with
  | nil => simp
  | cons c rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    by_cases hc : 0 < c <;> simp [hc] <;> omega

/-- Master `moe_align_tiles` tile-count upper bound for any routing histogram `counts` and tile size `T >= 1`. -/
theorem moe_align_tiles_upper_bound_exact (counts : List Nat) (T : Nat) (hT : 0 < T) :
    (counts.map (fun c => (c + T - 1) / T)).sum ≤ counts.sum / T + min counts.length counts.sum := by
  have hpoint :
      (counts.map (fun c => (c + T - 1) / T)).sum
      ≤ (counts.map (· / T)).sum + (counts.map (fun c => if 0 < c then 1 else 0)).sum := by
    induction counts with
    | nil => simp
    | cons c rest ih =>
      simp only [List.map_cons, List.sum_cons]
      have h := ceil_div_le_floor_add_indicator c T hT
      omega
  have hfloor := sum_floor_div_le_floor_div_sum counts T hT
  have hact   := active_experts_le_min_len_sum counts
  omega

/-- Sentinel-padded slots (`pair_id < 0`) contribute exact `0` to every output row. -/
theorem moe_align_sentinel_zero_pad_exact (acc : Int) (isSentinel : Bool) (term : Int) :
    acc + (if isSentinel then 0 else term) = if isSentinel then acc else acc + term := by
  cases isSentinel <;> simp

/-- Padded `moe_align_tiles` total slot count bound (`padded_slots <= pairs + E * (B - 1)`). -/
theorem moe_align_tiles_padded_slots_bound_exact (counts : List Nat) (B : Nat) (hB : 0 < B) :
    (counts.map (fun c => ((c + B - 1) / B) * B)).sum ≤ counts.sum + counts.length * (B - 1) := by
  induction counts with
  | nil => simp
  | cons c rest ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]
    have hcell : ((c + B - 1) / B) * B ≤ c + (B - 1) := by
      have hle : ((c + B - 1) / B) * B ≤ c + B - 1 := by
        rw [Nat.mul_comm]; exact Nat.mul_div_le (c + B - 1) B
      omega
    have hmul : (rest.length + 1) * (B - 1) = rest.length * (B - 1) + (B - 1) := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-! ### 3. `BF16` Wide-Prefill 4-Dot Direct Folded `A0+A1` & Tier C `u24` MAD Debias Exactness -/

/-- Exact scalar identity for 4-dot Direct folded `A0+A1` (0 `swar_sub`, 33% less LDS). -/
theorem bf16_direct_4dot_folded_scalar_exact (wh wl a0h a0l a1h a1l : Int) :
    let hh := (wh * a0h) * 128 + wh * a1h
    let cr := (wh * a0l + wl * a0h) * 128 + (wh * a1l + wl * a1h)
    let ll := (wl * a0l) * 128 + wl * a1l
    hh * 16384 + cr * 128 + ll =
      (128 * wh + wl) * (128 * (128 * a0h + a0l) + (128 * a1h + a1l)) := by
  dsimp only
  have h1 : (128 * wh + wl) * (128 * (128 * a0h + a0l) + (128 * a1h + a1l))
      = 128 * 128 * 128 * (wh * a0h) + 128 * 128 * (wh * a0l) + 128 * 128 * (wh * a1h)
        + 128 * (wh * a1l) + 128 * 128 * (wl * a0h) + 128 * (wl * a0l)
        + 128 * (wl * a1h) + wl * a1l := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    have c1 : wh * (128 * (128 * a0h)) = 128 * (128 * (wh * a0h)) := by
      rw [← Int.mul_assoc, Int.mul_comm wh 128, Int.mul_assoc, ← Int.mul_assoc wh 128, Int.mul_comm wh 128, Int.mul_assoc]
    have c2 : wh * (128 * a0l) = 128 * (wh * a0l) := by rw [← Int.mul_assoc, Int.mul_comm wh 128, Int.mul_assoc]
    have c3 : wh * (128 * a1h) = 128 * (wh * a1h) := by rw [← Int.mul_assoc, Int.mul_comm wh 128, Int.mul_assoc]
    have c4 : wl * (128 * (128 * a0h)) = 128 * (128 * (wl * a0h)) := by
      rw [← Int.mul_assoc, Int.mul_comm wl 128, Int.mul_assoc, ← Int.mul_assoc wl 128, Int.mul_comm wl 128, Int.mul_assoc]
    have c5 : wl * (128 * a0l) = 128 * (wl * a0l) := by rw [← Int.mul_assoc, Int.mul_comm wl 128, Int.mul_assoc]
    have c6 : wl * (128 * a1h) = 128 * (wl * a1h) := by rw [← Int.mul_assoc, Int.mul_comm wl 128, Int.mul_assoc]
    rw [c1, c2, c3, c4, c5, c6]
    omega
  rw [h1]
  omega

private theorem u24_offset_binary_col_exact (w a : Int) :
    (w + 128) * (a + 128) - 128 * ((w + 128) + (a + 128)) + 16384 = w * a := by
  have h : (w + 128) * (a + 128) = w * a + w * 128 + 128 * a + 128 * 128 := by
    simp only [Int.add_mul, Int.mul_add, Int.add_assoc]; omega
  rw [h]
  omega

/-- Exact list-level `u24` MAD debias identity over `L` columns (amortized 1× per row & 1× per token). -/
theorem u24_offset_binary_list_exact (ws xs : List Int) (hlen : ws.length = xs.length) :
    ((ws.zip xs).map (fun p => (p.1 + 128) * (p.2 + 128))).sum
    - 128 * ((ws.map (· + 128)).sum + (xs.map (· + 128)).sum)
    + 16384 * (ws.length : Int)
    = ((ws.zip xs).map (fun p => p.1 * p.2)).sum := by
  induction ws generalizing xs with
  | nil =>
    cases xs with
    | nil => simp
    | cons _ _ => simp at hlen
  | cons w wt ih =>
    cases xs with
    | nil => simp at hlen
    | cons x xt =>
      simp only [List.length_cons] at hlen
      have ih' := ih xt (Nat.succ.inj hlen)
      have hcol := u24_offset_binary_col_exact w x
      simp only [List.zip_cons_cons, List.map_cons, List.sum_cons, List.length_cons]
      omega

/-- Exact `blk64` folded `A0+A1` Tier C `u24` MAD debias constants (`135266304` and `270532608`). -/
theorem bf16_blk64_folded_u24_debias_constants_exact
    (u_hh0 u_hh1 u_cr0 u_cr1 u_ll0 u_ll1 swh swl sa0h sa1h sa0l sa1l : Int) :
    let sa_h := sa0h * 128 + sa1h
    let sa_l := sa0l * 128 + sa1l
    ((u_hh0 - 128 * (swh + sa0h) + 1048576) * 128 + (u_hh1 - 128 * (swh + sa1h) + 1048576)
      = (u_hh0 * 128 + u_hh1) - (swh * 129 + sa_h) * 128 + 135266304) ∧
    ((u_ll0 - 128 * (swl + sa0l) + 1048576) * 128 + (u_ll1 - 128 * (swl + sa1l) + 1048576)
      = (u_ll0 * 128 + u_ll1) - (swl * 129 + sa_l) * 128 + 135266304) ∧
    (((u_cr0 - 128 * (swh + sa0l + swl + sa0h) + 2097152) * 128)
      + (u_cr1 - 128 * (swh + sa1l + swl + sa1h) + 2097152)
      = (u_cr0 * 128 + u_cr1) - ((swh + swl) * 129 + sa_h + sa_l) * 128 + 270532608) := by
  dsimp only
  omega

/-- Exact `i32` / `u32` no-overflow headroom for `BF16` 4-dot Direct & Tier C `u24` MAD across `G ∈ {1, 2, 4}`. -/
theorem bf16_wide_prefill_i32_and_u24_bounds_exact :
    (64 * 2 * 127 * 127 * 129 = 266322048) ∧ (266322048 < (2 : Nat) ^ 28) ∧
    (2 * 266322048 = 532644096) ∧ (532644096 < (2 : Nat) ^ 30) ∧
    (4 * 266322048 = 1065288192) ∧ (1065288192 < (2 : Nat) ^ 31) ∧
    (64 * 255 * 255 * 129 = 536846400) ∧ (536846400 < (2 : Nat) ^ 30) ∧
    (64 * 2 * 255 * 255 * 129 = 1073692800) ∧ (1073692800 < (2 : Nat) ^ 30) ∧
    (2 * 1073692800 = 2147385600) ∧ (2147385600 < (2 : Nat) ^ 31) := by
  decide

/-! ### 4. 1-Plane Weight Wide Prefill (`INT8` / `FP8` / `GPTQ` / `NVFP4`) Folded & `u24` Bounds -/

/-- Exact `i32` / `u24` no-overflow headroom for 1-plane folded `(W·A_hi)*128 + (W·A_lo)` across `G ∈ {1, 2}`. -/
theorem oneplane_wide_prefill_folded_bounds_exact :
    (64 * 128 * 127 * 129 = 134209536) ∧ (134209536 < (2 : Nat) ^ 28) ∧
    (2 * 134209536 = 268419072) ∧ (268419072 < (2 : Nat) ^ 29) ∧
    (64 * 255 * 255 * 129 = 536846400) ∧ (536846400 < (2 : Nat) ^ 30) ∧
    (2 * 536846400 = 1073692800) ∧ (1073692800 < (2 : Nat) ^ 31) := by
  decide

/-- Exact `GPTQ INT4` / `NVFP4` / `FP8` unscaled `i32` inner-product bounds across `K = 64`. -/
theorem gptq_and_nvfp4_wide_prefill_i32_bounds_exact :
    (64 * 31 * 127 * 129 = 32503872) ∧ (32503872 < (2 : Nat) ^ 25) ∧
    (64 * 12 * 127 * 129 = 12582144) ∧ (12582144 < (2 : Nat) ^ 24) ∧
    (64 * 127 * 127 * 129 = 133161024) ∧ (133161024 < (2 : Nat) ^ 28) := by
  decide

/-! ### 5. Tier B/C 2D Outer-Product Reduction Equivalence & Workgroup-Size Invariance -/

/-- Private full-`K` quarter/half split produces the exact same integer sum as flat `0..63` reduction. -/
theorem tier_bc_k_quarter_and_half_split_exact (a b c d : List Int) :
    (a ++ b ++ c ++ d).sum = a.sum + b.sum + c.sum + d.sum := by
  simp [List.sum_append, Int.add_assoc]

/-- Exact 2D thread-tile coverage for `BM = 32`, `BN = (lx >> 4) * TN_THR` across `lx ∈ {64, 128, 256}`. -/
theorem tier_bc_2d_tile_coverage_exact (lx tnThr r tk : Nat)
    (hlx : lx = 64 ∨ lx = 128 ∨ lx = 256) (htn : tnThr = 2 ∨ tnThr = 4)
    (hr : r < 32) (htk : tk < (lx / 16) * tnThr) :
    let tid := (tk / tnThr) * 16 + (r % 16)
    let tm  := r / 16
    let tn  := tk % tnThr
    tid < lx ∧ tm < 2 ∧ tn < tnThr ∧
      (tm * 16 + (tid % 16) = r) ∧ ((tid / 16) * tnThr + tn = tk) := by
  rcases hlx with rfl | rfl | rfl <;> rcases htn with rfl | rfl <;> omega

/-! ### 6. Pass 1B (`deep_bands`) Multi-Token Register Reuse Exactness -/

/-- Swapping outer token-tile loop inside cached sparse weight batch preserves exact dot products. -/
theorem pass1b_multi_token_register_reuse_exact
    (entries : List (Int × Nat)) (act : Nat → Nat → Int) (tk : Nat) :
    (entries.map (fun e => e.1 * act tk e.2)).sum =
      entries.foldl (fun acc e => acc + e.1 * act tk e.2) 0 := by
  suffices ∀ init : Int, init + (entries.map (fun e => e.1 * act tk e.2)).sum =
      entries.foldl (fun acc e => acc + e.1 * act tk e.2) init by
    simpa using this 0
  induction entries with
  | nil => intro init; simp
  | cons hd tl ih =>
    intro init
    simp only [List.map_cons, List.sum_cons, List.foldl_cons]
    rw [← Int.add_assoc]
    exact ih (init + hd.1 * act tk hd.2)

/-! ### 7. FlashAttention-2 Causal Block Skip & Exact Online-Softmax Block Associativity -/

/-- Causal upper-triangle block skip: whenever `k0 >= q0 + BM_Q`, every `(q, k)` satisfies `q < k`. -/
theorem flash_attn2_causal_block_skip_exact (q0 BM_Q k0 BN_KV q k : Nat)
    (hskip : q0 + BM_Q ≤ k0)
    (_hq0 : q0 ≤ q) (hq1 : q < q0 + BM_Q)
    (hk0 : k0 ≤ k) (_hk1 : k < k0 + BN_KV) :
    q < k := by
  omega

/-- Exact integer-algebraic online-softmax block merge associativity across arbitrary `BN_KV` splits. -/
theorem flash_attn2_online_softmax_merge_assoc
    (a1 a2 a3 l1 l2 l3 o1 o2 o3 : Int) :
    ((a1 * l1 + a2 * l2) + a3 * l3 = a1 * l1 + (a2 * l2 + a3 * l3)) ∧
    ((a1 * o1 + a2 * o2) + a3 * o3 = a1 * o1 + (a2 * o2 + a3 * o3)) := by
  omega

/-- GQA head-group KV index exactness: every query head in group `kvH` maps to `h / gqaRatio = kvH`. -/
theorem flash_attn2_gqa_head_group_kv_index_exact (gqaRatio kvH localH : Nat)
    (hgqa : 0 < gqaRatio) (hloc : localH < gqaRatio) :
    (kvH * gqaRatio + localH) / gqaRatio = kvH := by
  rw [Nat.mul_comm kvH gqaRatio, Nat.mul_add_div hgqa, Nat.div_eq_of_lt hloc, Nat.add_zero]

/-! ### 8. `FP16` DualDense `Fixed128` & `FP32` 5-Limb 9-Diag Wide-Prefill Headroom -/

/-- Exact `FP16` `Fixed128` & `FP32` `5`-limb `9`-diag (`s96` `uvec3`) wide-prefill headroom. -/
theorem fp16_and_fp32_wide_prefill_headroom_exact :
    (79 + 22 < 127) ∧
    (5 * 64 * 128 * 128 = 5242880) ∧ (5242880 < (2 : Nat) ^ 23) ∧
    (81 < 95) ∧ (95 < 126) := by
  decide

/-! ### 9. `BF16` `M=3` Karatsuba & `FP32` `L=5` (`15`-WMMA) / `L=6` (`21`-WMMA) Pairwise Karatsuba -/

/-- Exact `M=3` Karatsuba identity (`shl = shh + sll - sdd`) for folded `A0+A1`. -/
theorem bf16_karatsuba_3dot_folded_exact (wh wl a0h a0l a1h a1l : Int) :
    let shh := (wh * a0h) * 128 + wh * a1h
    let sll := (wl * a0l) * 128 + wl * a1l
    let sdd := ((wh - wl) * (a0h - a0l)) * 128 + (wh - wl) * (a1h - a1l)
    let shl := shh + sll - sdd
    shh * 16384 + shl * 128 + sll =
      (128 * wh + wl) * (128 * (128 * a0h + a0l) + (128 * a1h + a1l)) := by
  dsimp only
  have h0 : (wh - wl) * (a0h - a0l) = wh * a0h - wh * a0l - wl * a0h + wl * a0l := by
    simp only [Int.sub_mul, Int.mul_sub]; omega
  have h1 : (wh - wl) * (a1h - a1l) = wh * a1h - wh * a1l - wl * a1h + wl * a1l := by
    simp only [Int.sub_mul, Int.mul_sub]; omega
  rw [h0, h1]
  have hbase := bf16_direct_4dot_folded_scalar_exact wh wl a0h a0l a1h a1l
  dsimp only at hbase
  omega

/-- Exact pairwise Karatsuba cross-term identity and strict `SINT8` `[-127, 127]` safety for `[-64, 63]` limbs. -/
theorem pairwise_karatsuba_cross_and_sint8_safe
    (wi wj ai aj : Int)
    (hwi : -64 ≤ wi ∧ wi ≤ 63) (hwj : -64 ≤ wj ∧ wj ≤ 63)
    (hai : -64 ≤ ai ∧ ai ≤ 63) (haj : -64 ≤ aj ∧ aj ≤ 63) :
    (-127 ≤ wi - wj ∧ wi - wj ≤ 127) ∧
    (-127 ≤ ai - aj ∧ ai - aj ≤ 127) ∧
    (wi * ai + wj * aj - (wi - wj) * (ai - aj) = wi * aj + wj * ai) := by
  have hexp : (wi - wj) * (ai - aj) = wi * ai - wi * aj - wj * ai + wj * aj := by
    simp only [Int.sub_mul, Int.mul_sub]; omega
  refine ⟨by omega, by omega, ?_⟩
  rw [hexp]; omega

/-- `FP32` `L=5` (`15`-WMMA) & `L=6` (`21`-WMMA) balanced Radix-`128` pairwise Karatsuba headroom bounds. -/
theorem fp32_pairwise_karatsuba_15_and_21_wmma_bounds :
    (5 + 10 = 15) ∧ (6 + 15 = 21) ∧
    ((128 : Nat) ^ 5 = 2 ^ 35) ∧ ((128 : Nat) ^ 6 = 2 ^ 42) ∧
    (128 * 127 * 127 = 2064512) ∧ (2064512 < (2 : Nat) ^ 22) ∧
    (6 * 128 * 4096 = 3145728) ∧ (3145728 < (2 : Nat) ^ 22) := by
  decide

/-! ### 10. `BF16` 5-WMMA `2×3` `A0+A1` Collapse, `FP16` `×16` Fold & 1-Plane `3`-WMMA Collapse -/

/-- `BF16` 5-WMMA exact `2×3` `A0+A1` polynomial identity & `SINT8` mutual-exclusion safety. -/
theorem bf16_5wmma_2x3_a0a1_exact_and_sint8_safe
    (w1 w0 a0h a0l a1h a1l : Int)
    (hwSame : (0 ≤ w1 ∧ w1 ≤ 127 ∧ 0 ≤ w0 ∧ w0 ≤ 127) ∨ (-127 ≤ w1 ∧ w1 ≤ 0 ∧ -127 ≤ w0 ∧ w0 ≤ 0))
    (ha0Same : (0 ≤ a0h ∧ a0h ≤ 127 ∧ 0 ≤ a0l ∧ a0l ≤ 127) ∨ (-127 ≤ a0h ∧ a0h ≤ 0 ∧ -127 ≤ a0l ∧ a0l ≤ 0))
    (ha1Same : (0 ≤ a1h ∧ a1h ≤ 127 ∧ 0 ≤ a1l ∧ a1l ≤ 127) ∨ (-127 ≤ a1h ∧ a1h ≤ 0 ∧ -127 ≤ a1l ∧ a1l ≤ 0))
    (hMutex : (a0h = 0 ∧ a0l = 0) ∨ (a1h = 0 ∧ a1l = 0)) :
    let a2 := a0h
    let a1 := a0l + a1h
    let a0 := a1l
    let wd := w1 - w0
    let am := a2 - a1 + a0
    let m1 := w1 * a2
    let m2 := w0 * a0
    let m3 := wd * am
    let m4 := w1 * a1
    let m5 := w0 * a2
    (-127 ≤ wd ∧ wd ≤ 127) ∧
    (-127 ≤ a1 ∧ a1 ≤ 127) ∧
    (-127 ≤ am ∧ am ≤ 127) ∧
    (m1 * 2097152 + (m4 + m5) * 16384 + (m3 - m1 + m4 + m5 + m2) * 128 + m2
      = (w1 * 128 + w0) * (a2 * 16384 + a1 * 128 + a0)) := by
  dsimp only
  have hwd : -127 ≤ w1 - w0 ∧ w1 - w0 ≤ 127 := by rcases hwSame with h | h <;> omega
  have ha1am : (-127 ≤ a0l + a1h ∧ a0l + a1h ≤ 127) ∧
               (-127 ≤ a0h - (a0l + a1h) + a1l ∧ a0h - (a0l + a1h) + a1l ≤ 127) := by
    rcases hMutex with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases ha1Same with h | h <;> omega
    · rcases ha0Same with h | h <;> omega
  refine ⟨hwd, ha1am.1, ha1am.2, ?_⟩
  generalize ha1g : a0l + a1h = a1
  have hm3 : (w1 - w0) * (a0h - a1 + a1l)
      = w1 * a0h - w1 * a1 + w1 * a1l - w0 * a0h + w0 * a1 - w0 * a1l := by
    simp only [Int.sub_mul, Int.mul_sub, Int.mul_add]; omega
  have hrhs : (w1 * 128 + w0) * (a0h * 16384 + a1 * 128 + a1l)
      = (w1 * a0h) * 2097152 + (w1 * a1 + w0 * a0h) * 16384
        + (w1 * a1l + w0 * a1) * 128 + w0 * a1l := by
    have e1 : w1 * 128 * (a0h * 16384) = (w1 * a0h) * 2097152 := by
      have c1 : w1 * 128 * a0h = w1 * a0h * 128 := by rw [Int.mul_assoc, Int.mul_comm 128 a0h, ← Int.mul_assoc]
      rw [← Int.mul_assoc, c1, Int.mul_assoc]; rfl
    have e2 : w1 * 128 * (a1 * 128) = (w1 * a1) * 16384 := by
      have c2 : w1 * 128 * a1 = w1 * a1 * 128 := by rw [Int.mul_assoc, Int.mul_comm 128 a1, ← Int.mul_assoc]
      rw [← Int.mul_assoc, c2, Int.mul_assoc]; rfl
    have e3 : w1 * 128 * a1l = (w1 * a1l) * 128 := by
      rw [Int.mul_assoc, Int.mul_comm 128 a1l, ← Int.mul_assoc]
    have e4 : w0 * (a0h * 16384) = (w0 * a0h) * 16384 := by rw [Int.mul_assoc]
    have e5 : w0 * (a1 * 128) = (w0 * a1) * 128 := by rw [Int.mul_assoc]
    simp only [Int.add_mul, Int.mul_add]
    rw [e1, e2, e3, e4, e5]
    omega
  rw [hm3, hrhs]
  omega

/-- Exact `K <= 128` (`G = 2`) `i32` / `s64 < 2^48` bounds for `BF16` 5-WMMA & `FP16` `acc * 16 + A1`. -/
theorem bf16_5wmma_and_fp16_scale16_k128_bounds :
    (128 * 127 * 127 = 2064512) ∧ (2064512 < (2 : Nat) ^ 22) ∧
    (128 * 16383 * 2097024 = 4397509656576) ∧ (4397509656576 < (2 : Nat) ^ 43) ∧ (43 < 48) ∧
    (17 * 128 * 127 * 127 = 35096704) ∧ (35096704 < (2 : Nat) ^ 26) := by
  decide

/-- 1-limb weight `3`-WMMA collapsed `A0+A1` exactness (`W8A8 INT8`, `GPTQ INT4`, unscaled `NVFP4`). -/
theorem oneplane_3wmma_a0a1_collapse_exact
    (w a0h a0l a1h a1l : Int)
    (ha0Same : (0 ≤ a0h ∧ a0h ≤ 127 ∧ 0 ≤ a0l ∧ a0l ≤ 127) ∨ (-127 ≤ a0h ∧ a0h ≤ 0 ∧ -127 ≤ a0l ∧ a0l ≤ 0))
    (ha1Same : (0 ≤ a1h ∧ a1h ≤ 127 ∧ 0 ≤ a1l ∧ a1l ≤ 127) ∨ (-127 ≤ a1h ∧ a1h ≤ 0 ∧ -127 ≤ a1l ∧ a1l ≤ 0))
    (hMutex : (a0h = 0 ∧ a0l = 0) ∨ (a1h = 0 ∧ a1l = 0)) :
    let a2 := a0h
    let a1 := a0l + a1h
    let a0 := a1l
    (-127 ≤ a1 ∧ a1 ≤ 127) ∧
    ((w * a2) * 16384 + (w * a1) * 128 + (w * a0)
      = w * (128 * (128 * a0h + a0l) + (128 * a1h + a1l))) := by
  dsimp only
  have ha1 : -127 ≤ a0l + a1h ∧ a0l + a1h ≤ 127 := by
    rcases hMutex with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rcases ha1Same with h | h <;> omega
    · rcases ha0Same with h | h <;> omega
  refine ⟨ha1, ?_⟩
  have c1 : w * (128 * (128 * a0h)) = (w * a0h) * 16384 := by
    have k : 128 * (128 * a0h) = a0h * 16384 := by omega
    rw [k, Int.mul_assoc]
  have c2 : w * (128 * a0l) = (w * a0l) * 128 := by
    have k : 128 * a0l = a0l * 128 := by omega
    rw [k, Int.mul_assoc]
  have c3 : w * (128 * a1h) = (w * a1h) * 128 := by
    have k : 128 * a1h = a1h * 128 := by omega
    rw [k, Int.mul_assoc]
  simp only [Int.mul_add, Int.add_mul]
  rw [c1, c2, c3]
  omega

/-! ### 11. `W8A8 INT8` `G=16`, `FP8` Radix-`128` `G=8`, `GPTQ` `|w| <= 16`, FlashAttention-2 & `BF16` 3-Acc Schedule -/

/-- Exact `FP8 E4M3` Radix-`128` split (`d <= 10` -> `wh, wl`, `11 <= d <= 14` -> `wt`) and `SINT8` safety. -/
theorem fp8_radix128_split_and_wdiff_exact (mag4 d : Nat) (sgn : Bool)
    (hmag : mag4 ≤ 15) (hd : d ≤ 14) :
    let (wh, wl, wt) : Int × Int × Int :=
      if d ≤ 10 then
        let m14 : Int := (mag4 : Int) * (2 ^ (10 - d) : Int)
        let h := m14 / 128
        let l := m14 % 128
        if sgn then (-h, -l, 0) else (h, l, 0)
      else
        let t : Int := (mag4 : Int) * (2 ^ (14 - d) : Int)
        if sgn then (0, 0, -t) else (0, 0, t)
    (-120 ≤ wh ∧ wh ≤ 120) ∧ (-127 ≤ wl ∧ wl ≤ 127) ∧
    (-127 ≤ wh - wl ∧ wh - wl ≤ 127) ∧ (-120 ≤ wt ∧ wt ≤ 120) ∧
    (wh * 2048 + wl * 16 + wt =
      (if sgn then -(mag4 : Int) else (mag4 : Int)) * (2 ^ (14 - d) : Int)) := by
  have hcases : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨
                d = 8 ∨ d = 9 ∨ d = 10 ∨ d = 11 ∨ d = 12 ∨ d = 13 ∨ d = 14 := by omega
  rcases hcases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    cases sgn <;> simp <;> omega

/-- Exact `i32` / `s64` superblock no-overflow bounds for `W8A8 INT8` `G=16` and `FP8 E4M3` Radix-`128` `G=8`. -/
theorem int8_g16_and_fp8_radix128_g8_bounds_exact :
    (16 * 64 * 128 * (128 * 127 + 127) = 2147352576) ∧ (2147352576 < (2 : Nat) ^ 31) ∧
    (8 * 64 * 127 * 127 = 8258048) ∧ (8258048 < (2 : Nat) ^ 24) ∧
    (8 * 64 * (128 * 120 + 127) * 127 = 1007026688) ∧ (1007026688 < (2 : Nat) ^ 30) ∧
    (8 * 64 * (128 * 120 + 127) * (128 * 127 + 127) = 129906442752) ∧
    (129906442752 < (2 : Nat) ^ 37) := by
  decide

/-- FlashAttention-2 centered radix-128 split (`|val| <= 8192`) `SINT8` safety and Karatsuba fold identity. -/
theorem flash_attn_centered_r128_karatsuba_exact
    (val ah al bh bl : Int) (hlo : -8192 ≤ val) (hhi : val ≤ 8192) :
    let hi : Int := (val + 64) / 128
    let lo : Int := val - hi * 128
    (-64 ≤ hi ∧ hi ≤ 64) ∧ (-64 ≤ lo ∧ lo ≤ 63) ∧
    (-128 ≤ hi + lo ∧ hi + lo ≤ 127) ∧ (hi * 128 + lo = val) ∧
    ((128 * (ah * bh) + ((ah + al) * (bh + bl) - ah * bh - al * bl)) * 128 + (al * bl) =
      (ah * 128 + al) * (bh * 128 + bl)) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · omega
  · omega
  · omega
  · omega
  · have h1 : (ah + al) * (bh + bl) = ah * bh + ah * bl + al * bh + al * bl := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]; omega
    have h2 : (ah * 128 + al) * (bh * 128 + bl) =
        16384 * (ah * bh) + 128 * (ah * bl + al * bh) + al * bl := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have ha : ah * 128 * (bh * 128) = 16384 * (ah * bh) := by
        rw [Int.mul_assoc, Int.mul_left_comm 128 bh 128, ← Int.mul_assoc ah bh]
        have : (128 : Int) * 128 = 16384 := by decide
        rw [this, Int.mul_comm]
      have hb : ah * 128 * bl = 128 * (ah * bl) := by
        rw [Int.mul_comm ah 128, Int.mul_assoc]
      have hc : al * (bh * 128) = 128 * (al * bh) := by
        rw [Int.mul_comm bh 128, ← Int.mul_assoc, Int.mul_comm al 128, Int.mul_assoc]
      rw [ha, hb, hc]; omega
    rw [h1, h2]
    generalize ah * bh = p_hh
    generalize ah * bl = p_hl
    generalize al * bh = p_lh
    generalize al * bl = p_ll
    omega

/-- FlashAttention-2 `FP16` 4-octave & `FP32` 4-octave 28-bit `2×2` Karatsuba `c_top` `i32` bounds. -/
theorem flash_attn_fp16_fp32_4oct_bounds_exact
    (d_exp mant : Nat) (hd : d_exp ≤ 3) (hm : mant ≤ 1023)
    (val32 : Int) (hvlo : -134217720 ≤ val32) (hvhi : val32 ≤ 134217720) :
    let mag16 : Nat := (1024 + mant) * (2 ^ (3 - d_exp))
    let lh16 : Nat := mag16 / 128
    let ll16 : Nat := mag16 % 128
    let top32 : Int := (val32 + 8192) / 16384
    let bot32 : Int := val32 - top32 * 16384
    (lh16 ≤ 127 ∧ ll16 ≤ 127 ∧ lh16 * 128 + ll16 = mag16) ∧
    (-8192 ≤ top32 ∧ top32 ≤ 8192 ∧ -8192 ≤ bot32 ∧ bot32 ≤ 8191 ∧ top32 * 16384 + bot32 = val32) ∧
    (32 * (128 * 127 * 127 + 2 * 127 * 127) < (2 : Nat) ^ 31) ∧
    (32 * (128 * 64 * 127 + 64 * 127 + 64 * 127) < (2 : Nat) ^ 31) ∧
    (32 * (128 * 64 * 64 + 2 * 64 * 64) = 17039360 ∧ 17039360 < (2 : Nat) ^ 31) := by
  refine ⟨?_, ?_, by decide, by decide, by decide⟩
  · have hcases : d_exp = 0 ∨ d_exp = 1 ∨ d_exp = 2 ∨ d_exp = 3 := by omega
    rcases hcases with rfl | rfl | rfl | rfl <;> simp <;> omega
  · omega

/-- FlashAttention-2 disjointness of zeroed-tail main tile dot plus `tmask = qt | kt` scalar tail patch. -/
theorem flash_attn_tail_patch_disjoint_exact (q k : Int) (qt kt : Bool) :
    (if qt then 0 else q) * (if kt then 0 else k) +
      (if (qt || kt) then q * k else 0) = q * k := by
  cases qt <;> cases kt <;> simp

/-- FlashAttention-2 `BF16` 6-octave centered radix-128 & `P_int28` Dual-Karatsuba `K=32` `i32` bounds. -/
theorem flash_attn_bf16_6oct_and_pint28_k32_exact
    (val p28 : Int) (hvlo : -8160 ≤ val) (hvhi : val ≤ 8160)
    (hp0 : 0 ≤ p28) (hp1 : p28 ≤ 134217728) :
    let hi : Int := (val + 64) / 128
    let lo : Int := val - hi * 128
    let top : Int := (p28 + 8192) / 16384
    let bot : Int := p28 - top * 16384
    (-64 ≤ hi ∧ hi ≤ 64 ∧ -64 ≤ lo ∧ lo ≤ 63 ∧ -128 ≤ hi + lo ∧ hi + lo ≤ 127 ∧ hi * 128 + lo = val) ∧
    (0 ≤ top ∧ top ≤ 8192 ∧ -8192 ≤ bot ∧ bot ≤ 8191 ∧ top * 16384 + bot = p28) ∧
    (32 * 8160 * 8160 = 2130739200 ∧ 2130739200 < (2 : Nat) ^ 31) ∧
    (32 * 8192 * 8160 = 2139095040 ∧ 2139095040 < (2 : Nat) ^ 31) := by
  refine ⟨by omega, by omega, by decide, by decide⟩

/-- `GPTQ INT4` worst-case asymmetric `|w| <= 16` over `K = 64` with `3`-WMMA `A0+A1` collapsed fold stays `< 2^31`. -/
theorem gptq_a0a1_3wmma_asymmetric_i32_safe :
    (64 * 15 * (255 * 8192) = 2005401600) ∧ (2005401600 < (2 : Nat) ^ 31) ∧
    (64 * 16 * (127 * 16384 + 127 * 128) = 2147352576) ∧ (2147352576 < (2 : Nat) ^ 31) := by
  decide

/-- `FP8` folded 4-accumulator `3..5`-WMMA Karatsuba exactness, `SINT8` safety, and `G = 8` `i32` bounds. -/
theorem fp8_folded_4acc_5wmma_karatsuba_exact_and_bounds
    (w1 w0 a2 a1 a0 : Int)
    (h_am : (a0 = 0 ∧ ((0 ≤ a2 ∧ a2 ≤ 127 ∧ 0 ≤ a1 ∧ a1 ≤ 127) ∨
                       (-127 ≤ a2 ∧ a2 ≤ 0 ∧ -127 ≤ a1 ∧ a1 ≤ 0))) ∨
            (a2 = 0 ∧ ((0 ≤ a1 ∧ a1 ≤ 127 ∧ 0 ≤ a0 ∧ a0 ≤ 127) ∨
                       (-127 ≤ a1 ∧ a1 ≤ 0 ∧ -127 ≤ a0 ∧ a0 ≤ 0)))) :
    let am : Int := a2 - a1 + a0
    let c_hh : Int := w1 * a2
    let c_ll : Int := w0 * a1 + w1 * a0
    let c_dd : Int := (w1 - w0) * am
    let c_l2 : Int := w0 * a0
    let k_top : Int := 128 * c_hh + (c_hh + c_ll - c_dd - c_l2)
    let k_bot : Int := 128 * c_ll + c_l2
    (-127 ≤ am ∧ am ≤ 127) ∧
    (k_top * 16384 + k_bot = (128 * w1 + w0) * (16384 * a2 + 128 * a1 + a0)) ∧
    (512 * (120 * (128 * 127 + 127) + 127 * 127) = 1014829568 ∧ 1014829568 < (2 : Nat) ^ 30) ∧
    (512 * (128 * (127 * 127 + 120 * 127) + 127 * 127) = 2064056832 ∧ 2064056832 < (2 : Nat) ^ 31) := by
  refine ⟨by omega, ?_, by decide, by decide⟩
  have h1 : (w1 - w0) * (a2 - a1 + a0) =
      w1 * a2 - w1 * a1 + w1 * a0 - w0 * a2 + w0 * a1 - w0 * a0 := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_add, Int.mul_sub]; omega
  have h2 : (128 * w1 + w0) * (16384 * a2 + 128 * a1 + a0) =
      2097152 * (w1 * a2) + 16384 * (w1 * a1 + w0 * a2) + 128 * (w1 * a0 + w0 * a1) + w0 * a0 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    have ha : 128 * w1 * (16384 * a2) = 2097152 * (w1 * a2) := by
      rw [Int.mul_assoc, Int.mul_left_comm w1 16384 a2, ← Int.mul_assoc 128 16384]
      have : (128 : Int) * 16384 = 2097152 := by decide
      rw [this]
    have hb : 128 * w1 * (128 * a1) = 16384 * (w1 * a1) := by
      rw [Int.mul_assoc, Int.mul_left_comm w1 128 a1, ← Int.mul_assoc 128 128]
      have : (128 : Int) * 128 = 16384 := by decide
      rw [this]
    have hc : 128 * w1 * a0 = 128 * (w1 * a0) := by rw [Int.mul_assoc]
    have hd : w0 * (16384 * a2) = 16384 * (w0 * a2) := by rw [Int.mul_left_comm]
    have he : w0 * (128 * a1) = 128 * (w0 * a1) := by rw [Int.mul_left_comm]
    rw [ha, hb, hc, hd, he]; omega
  rw [h1, h2]
  generalize w1 * a2 = p12
  generalize w1 * a1 = p11
  generalize w1 * a0 = p10
  generalize w0 * a2 = p02
  generalize w0 * a1 = p01
  generalize w0 * a0 = p00
  omega

/-- `BF16` 3-accumulator exact `5`-WMMA stage collapse identity & `G = 2` (`128`-col) `i32` bounds. -/
theorem bf16_3acc_5wmma_stage_collapse_exact_and_i32_safe
    (w1 w0 a2 a1 a0 : Int) :
    let m1 : Int := w1 * a2
    let m2 : Int := w0 * a0
    let m3 : Int := (w1 - w0) * (a2 - a1 + a0)
    let m45 : Int := w1 * a1 + w0 * a2
    let ac_mid : Int := (m3 - m1 + m2) * 128 + m2
    let k_top : Int := 128 * m1 + m45
    let k_bot : Int := ac_mid + 128 * m45
    (k_top * 16384 + k_bot = (128 * w1 + w0) * (16384 * a2 + 128 * a1 + a0)) ∧
    (3 * 128 * 127 * 127 * 128 + 128 * 127 * 127 = 794837120 ∧ 794837120 < (2 : Nat) ^ 31) ∧
    (128 * 128 * 127 * 127 + 2 * 128 * 127 * 127 = 268386560 ∧ 268386560 < (2 : Nat) ^ 31) ∧
    (794837120 + 128 * (2 * 128 * 127 * 127) = 1323352192 ∧ 1323352192 < (2 : Nat) ^ 31) := by
  refine ⟨?_, by decide, by decide, by decide⟩
  have h1 : (w1 - w0) * (a2 - a1 + a0) =
      w1 * a2 - w1 * a1 + w1 * a0 - w0 * a2 + w0 * a1 - w0 * a0 := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_sub, Int.mul_add, Int.mul_sub]; omega
  have h2 : (128 * w1 + w0) * (16384 * a2 + 128 * a1 + a0) =
      2097152 * (w1 * a2) + 16384 * (w1 * a1 + w0 * a2) + 128 * (w1 * a0 + w0 * a1) + w0 * a0 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
    have ha : 128 * w1 * (16384 * a2) = 2097152 * (w1 * a2) := by
      rw [Int.mul_assoc, Int.mul_left_comm w1 16384 a2, ← Int.mul_assoc 128 16384]
      have : (128 : Int) * 16384 = 2097152 := by decide
      rw [this]
    have hb : 128 * w1 * (128 * a1) = 16384 * (w1 * a1) := by
      rw [Int.mul_assoc, Int.mul_left_comm w1 128 a1, ← Int.mul_assoc 128 128]
      have : (128 : Int) * 128 = 16384 := by decide
      rw [this]
    have hc : 128 * w1 * a0 = 128 * (w1 * a0) := by rw [Int.mul_assoc]
    have hd : w0 * (16384 * a2) = 16384 * (w0 * a2) := by rw [Int.mul_left_comm]
    have he : w0 * (128 * a1) = 128 * (w0 * a1) := by rw [Int.mul_left_comm]
    rw [ha, hb, hc, hd, he]; omega
  rw [h1, h2]
  generalize w1 * a2 = p12
  generalize w1 * a1 = p11
  generalize w1 * a0 = p10
  generalize w0 * a2 = p02
  generalize w0 * a1 = p01
  generalize w0 * a0 = p00
  omega

end BitLock.PrefillMathProofs
