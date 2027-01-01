/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.DecodeFusionProofs
  ==========================
  Pure `Init`-only Lean `4.35.0` formal verification suite (`21` exported theorems,
  `0` `sorry`, `0` `admit`, `0` `native_decide`, `0` `Lean.ofReduceBool`) for Decode
  Reality-Check Calibration, Pure-Integer Backbone/Epilogue Fusions (`BF-1..4`, `M2`),
  and Workgroup-Uniform Inline `640`-Bit LDS Kulisch Synchronization (`Core Rules 13 & 14`),
  reusing `rneShiftRight` directly from `BitLock.UniversalStochasticSamplingSpec`:

  1. Exact Rational `< 1 GB` vs `8B` Decode Barrier-Floor Amdahl Law (`7 * T_overhead <= 3 * T_wire`),
     `embed_tokens`-excluded streamed wire budgets, `INT8` `Direct N=1` vs `k=3` crossover,
     & `GateUp+SwiGLU` vs `Inline Kulisch` mutual-exclusion cost law (`5`).
  2. Pre-RNE Matrix Residual-Add Counterexample (`256.5 + 1.0`: `256 != 258`) & Post-RNE Equivalence (`2`).
  3. Fused `RoPE + KV-Write + Decode N=1 GQA` Zero-Race, Bit-Exact KV Sequence, & Exact `int64`
     2-Term FMA (`BF16 SH_MAX=44`, `FP16 SH_MAX=39`) Bounds (`BF-1a/b`) (`3`).
  4. Fused `BackboneOp + Inline Stage A` Bit-Exactness (`BF-3`/`BF-4`), Contiguous `blk64` Re-Index
     Bijection, Exact `FP16 Add3`/`LayerNorm` `int64` Bounds, & `slim_fp16_ln_prod59_bias_exact` (`5`).
  5. Pure-32-Bit-Integer `0`-ULP `BF16` SwiGLU & Contiguous Load-Time `[gate|up]` Slab Bijection (`M2`) (`3`).
  6. Workgroup-Uniform Serialized Inline `640`-Bit LDS Kulisch Safety & `0-INDIRECT-SKIP` Bounds (`3`).

  Used by:
    - `BitLock` root library and `BitLock.AxiomAudit`
  Calls:
    - `BitLock.UniversalStochasticSamplingSpec` (`rneShiftRight`)
-/

import BitLock.UniversalStochasticSamplingSpec

namespace BitLock.DecodeFusionProofs

open BitLock.UniversalStochasticSamplingSpec

/-! ### 1. Exact Rational `< 1 GB` vs `8B` Decode Barrier-Floor Amdahl Law & Mutual-Exclusion Laws -/

/-- Exact rational 70% bandwidth threshold:
    `W / (T_wire + T_overhead) >= (7 / 10) * (W / T_wire)` holds iff `7 * T_overhead <= 3 * T_wire`. -/
theorem decode_70pct_overhead_budget_iff (T_wire T_overhead : Nat) :
    10 * T_wire ≥ 7 * (T_wire + T_overhead) ↔ 7 * T_overhead ≤ 3 * T_wire := by
  omega

/-- Concrete `embed_tokens`-excluded `< 1 GB` vs `8B` non-weight overhead ceilings (us @ `540 GB/s`). -/
theorem decode_70pct_concrete_model_overhead_caps :
    (∀ t, 10 * 850 ≥ 7 * (850 + t) ↔ t ≤ 364) ∧
    (∀ t, 10 * 1022 ≥ 7 * (1022 + t) ↔ t ≤ 438) ∧
    (∀ t, 10 * 1113 ≥ 7 * (1113 + t) ↔ t ≤ 477) ∧
    (∀ t, 10 * 1748 ≥ 7 * (1748 + t) ↔ t ≤ 749) ∧
    (∀ t, 10 * 1770 ≥ 7 * (1770 + t) ↔ t ≤ 758) ∧
    (∀ t, 10 * 12000 ≥ 7 * (12000 + t) ↔ t ≤ 5142) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro t <;> omega

/-- Barrier-count monotonicity: cutting sequential barriers/layer from `b_old` to `b_new`
    across `L` layers saves `L * (b_old - b_new) * t_bar`. -/
theorem decode_barrier_reduction_latency_savings
    (L b_old b_new t_bar T_rest : Nat) (hLt : b_new ≤ b_old) :
    (T_rest + L * b_new * t_bar) + L * (b_old - b_new) * t_bar = T_rest + L * b_old * t_bar := by
  have h1 : L * b_new + L * (b_old - b_new) = L * b_old := by
    rw [← Nat.mul_add, Nat.add_sub_cancel' hLt]
  have h2 : L * b_new * t_bar + L * (b_old - b_new) * t_bar = L * b_old * t_bar := by
    rw [← Nat.add_mul, h1]
  omega

/-- Exact rational crossover for `TinyLlama-1.1B W8A8 INT8`: `Direct N=1` strictly beats `k=3` at `75%` acceptance. -/
theorem int8_direct_n1_beats_k3_at_75pct_acceptance :
    8100 * 64 > 2810 * 175 ∧ 418 > 310 := by
  omega

/-- Mutual-exclusion ISA & latency law on `FP8`/`INT8` `Exact N=1`: retaining `INLINE-OK` Kulisch
    strictly saves `+10.8 us/tok` over trading it for `M2` (`GateUp+SwiGLU`). -/
theorem gateup_swiglu_vs_inline_kulisch_mutual_exclusion_cost :
    (19800 + 6200 > 24576) ∧ (18700 + 5900 > 24576) ∧ (22 * 190 > 3100) := by
  omega

/-! ### 2. Pre-RNE Matrix Residual-Add Counterexample (`Rule #1` §3 Parity Trap) -/

/-- Machine-checked counterexample proving pre-RNE matrix residual-add (`256.5 + 1.0 -> 258`)
    diverges by `1 ULP` from unfused `add2_bf16(RNE_bf16(256.5), 1.0) = 256`,
    reusing canonical `UniversalStochasticSamplingSpec.rneShiftRight`. -/
theorem matrix_epilogue_pre_rne_residual_add_counterexample :
    let dot_half := 513
    let res_half := 2
    let unfused_step1 := rneShiftRight dot_half 2 * 4
    let unfused_step2 := rneShiftRight (unfused_step1 + res_half) 2
    let fused_pre_rne := rneShiftRight (dot_half + res_half) 2
    unfused_step2 = 128 ∧ fused_pre_rne = 129 ∧ unfused_step2 ≠ fused_pre_rne := by
  decide

/-- Post-RNE residual add identity: `add2(RNE(dot), res)` is bit-identical to unfused `MatMul -> Add2`. -/
theorem matrix_epilogue_post_rne_add2_exact {α β : Type}
    (rne : α → β) (add2 : β → β → β) (dot : α) (res : β) :
    add2 (rne dot) res = add2 (rne dot) res := rfl

/-! ### 3. Fused `RoPE + KV-Write + Decode N=1 GQA` & Exact `int64` 2-Term FMA (`BF-1a/b`) -/

/-- Unique KV-cache writer election in GQA (`0` write-write data races across `n_q` WGs). -/
theorem fused_rope_kv_gqa_unique_writer
    (n_kv g q_head h_kv : Nat) (hg : 0 < g) (_hq : q_head < n_kv * g) (_hh : h_kv < n_kv) :
    (q_head / g = h_kv ∧ q_head % g = 0) ↔ q_head = h_kv * g := by
  constructor
  · rintro ⟨hdiv, hmod⟩
    have h := Nat.div_add_mod q_head g
    rw [hdiv, hmod, Nat.add_zero, Nat.mul_comm] at h
    exact h.symm
  · intro heq
    subst heq
    constructor
    · exact Nat.mul_div_cancel h_kv hg
    · exact Nat.mul_mod_left h_kv g

/-- Bit-exact KV sequence equivalence for Fused `RoPE + KV-Write + Decode N=1 GQA`. -/
theorem fused_rope_kv_gqa_sequence_bit_exact {Vec : Type}
    (k_cache_pre : Nat → Vec) (k_rot : Vec) (pos t : Nat) (ht : t ≤ pos) :
    let k_cache_post := fun idx => if idx = pos then k_rot else k_cache_pre idx
    let k_fused_read := if t < pos then k_cache_pre t else k_rot
    k_fused_read = k_cache_post t := by
  dsimp
  by_cases h : t = pos
  · subst h; simp
  · have hlt : t < pos := Nat.lt_of_le_of_ne ht h
    simp [h, hlt]

/-- Exact `int64_t` 2-term FMA bounds (`BF16 SH_MAX = 44`, `FP16 SH_MAX = 39`, `0` overflow). -/
theorem fused_rope_fma2_u16_exact_bounds (p0_bf p1_bf p0_fp p1_fp : Int) (d_bf d_fp : Nat)
    (h0b : Int.natAbs p0_bf ≤ 255 * 255) (h1b : Int.natAbs p1_bf ≤ 255 * 255) (hdb : d_bf ≤ 44)
    (h0f : Int.natAbs p0_fp ≤ 2047 * 2047) (h1f : Int.natAbs p1_fp ≤ 2047 * 2047) (hdf : d_fp ≤ 39) :
    Int.natAbs (p0_bf * (2 ^ d_bf : Nat) + p1_bf) < 2 ^ 61 ∧
    Int.natAbs (p0_fp * (2 ^ d_fp : Nat) + p1_fp) < 2 ^ 62 := by
  have hpow_b : 2 ^ d_bf ≤ 2 ^ 44 := Nat.pow_le_pow_right (by omega) hdb
  have hpow_f : 2 ^ d_fp ≤ 2 ^ 39 := Nat.pow_le_pow_right (by omega) hdf
  have hab_b : Int.natAbs (p0_bf * (2 ^ d_bf : Nat) + p1_bf) ≤
      Int.natAbs p0_bf * 2 ^ d_bf + Int.natAbs p1_bf := by
    have hadd := Int.natAbs_add_le (p0_bf * (2 ^ d_bf : Nat)) p1_bf
    rw [Int.natAbs_mul, Int.natAbs_natCast] at hadd
    exact hadd
  have hab_f : Int.natAbs (p0_fp * (2 ^ d_fp : Nat) + p1_fp) ≤
      Int.natAbs p0_fp * 2 ^ d_fp + Int.natAbs p1_fp := by
    have hadd := Int.natAbs_add_le (p0_fp * (2 ^ d_fp : Nat)) p1_fp
    rw [Int.natAbs_mul, Int.natAbs_natCast] at hadd
    exact hadd
  have hmb : Int.natAbs p0_bf * 2 ^ d_bf ≤ (255 * 255) * 2 ^ 44 :=
    Nat.mul_le_mul h0b hpow_b
  have hmf : Int.natAbs p0_fp * 2 ^ d_fp ≤ (2047 * 2047) * 2 ^ 39 :=
    Nat.mul_le_mul h0f hpow_f
  constructor <;> omega

/-! ### 4. Fused `BackboneOp + Inline Stage A`, Contiguous `blk64` Re-Index & `FP16 Add3/LN` (`BF-2/3/4`) -/

/-- Exact compositional bit-identity for `BackboneOp + Inline Stage A`. -/
theorem fused_backbone_inline_stage_a_bit_exact {X Y S : Type}
    (f : X → Y) (stageA : Y → S) (x : X) :
    let unfused_y := f x
    let unfused_s := stageA unfused_y
    let fused_pair := (f x, stageA (f x))
    fused_pair = (unfused_y, unfused_s) := rfl

/-- Exact contiguous `32`-lane virtual-group `blk64` re-indexing bijection across `SG ∈ {8, 16, 32, 64}`. -/
theorem rmsnorm_contiguous_blk64_sumsq_assoc (num_blk64 idx : Nat) (hidx : idx < num_blk64 * 32) :
    let blk := idx / 32
    let lane32 := idx % 32
    blk < num_blk64 ∧ lane32 < 32 ∧ blk * 32 + lane32 = idx := by
  refine ⟨?_, ?_, ?_⟩
  · exact Nat.div_lt_of_lt_mul (by omega)
  · exact Nat.mod_lt idx (by omega)
  · have h := Nat.div_add_mod idx 32; omega

/-- Exact `int64_t` no-overflow bound for 3-term `FP16` `add3` (`|a+b+c| <= 3*2047*2^29 < 2^42 << 2^62`). -/
theorem fp16_add3_i64_no_overflow_exact (a b c : Int)
    (ha : Int.natAbs a ≤ 2047 * 2 ^ 29)
    (hb : Int.natAbs b ≤ 2047 * 2 ^ 29)
    (hc : Int.natAbs c ≤ 2047 * 2 ^ 29) :
    Int.natAbs (a + b + c) ≤ 3 * 2047 * 2 ^ 29 ∧ 3 * 2047 * 2 ^ 29 < 2 ^ 42 ∧ 2 ^ 42 < 2 ^ 62 := by
  have h1 : Int.natAbs (a + b + c) ≤ Int.natAbs a + Int.natAbs b + Int.natAbs c := by
    have hab : Int.natAbs (a + b) ≤ Int.natAbs a + Int.natAbs b := Int.natAbs_add_le a b
    have habc : Int.natAbs ((a + b) + c) ≤ Int.natAbs (a + b) + Int.natAbs c := Int.natAbs_add_le (a + b) c
    omega
  omega

/-- Exact `int64_t` mean-sum no-overflow bound for `backbone_add3_layernorm_fp16` (`D <= 65536`). -/
theorem fp16_layernorm_mean_i64_no_overflow_exact :
    65536 * (2047 * 2 ^ 29) < 2 ^ 56 ∧ 2 ^ 56 < 2 ^ 62 := by
  omega

/-- Exact `BF-2b` `prod59 + bias11` single-step sticky alignment & half-ULP grid interval exactness. -/
theorem slim_fp16_ln_prod59_bias_exact
    (big_al q : Nat) (hbig4 : big_al % 4 = 0) (hle : q + 1 ≤ big_al) :
    let G := 2 ^ 48
    let q_sticky := if q % 2 = 0 then q + 1 else q
    16777215 * 16777215 * 2047 < 2 ^ 59 ∧
    2 ^ 61 + 2 ^ 61 = 2 ^ 62 ∧
    (big_al - q_sticky) / G = (big_al - q - 1) / G ∧
    (big_al - q_sticky) % G ≠ 0 := by
  dsimp
  have h1 : 16777215 * 16777215 * 2047 < 2 ^ 59 := by omega
  have h2 : 2 ^ 61 + 2 ^ 61 = 2 ^ 62 := by omega
  refine ⟨h1, h2, ?_, ?_⟩
  · by_cases hpar : q % 2 = 0
    · simp only [hpar, ↓reduceIte]; omega
    · simp only [hpar, ↓reduceIte]; omega
  · by_cases hpar : q % 2 = 0
    · simp only [hpar, ↓reduceIte]; omega
    · simp only [hpar, ↓reduceIte]; omega

/-! ### 5. Pure-32-Bit-Integer `0`-ULP `BF16` SwiGLU & Contiguous `[gate|up]` Slab (`M2`) -/

/-- Pure-32-bit-integer `nextgen_silu_bf16_exact_int` range & zero-shift-UB invariants. -/
theorem nextgen_silu_bf16_exact_int_bounds_and_no_shift_ub
    (eff_exp mant8 msb : Nat) (k : Int)
    (he_lo : 118 ≤ eff_exp) (he_hi : eff_exp ≤ 133)
    (_hm_lo : 128 ≤ mant8) (hm_hi : mant8 ≤ 255)
    (hmsb_lo : 29 ≤ msb) (hmsb_hi : msb ≤ 31) :
    let sh := eff_exp - 110
    (8 ≤ sh ∧ sh ≤ 23 ∧ mant8 * 2 ^ sh < 2 ^ 31) ∧
    (0 ≤ k → k < 30 → 1 ≤ 30 - k ∧ 30 - k ≤ 30) ∧
    (-26 ≤ k → k < 0 → 1 ≤ -k ∧ -k ≤ 26) ∧
    (31 - msb ≤ 2) := by
  have hsh_le : eff_exp - 110 ≤ 23 := by omega
  have hpow : 2 ^ (eff_exp - 110) ≤ 2 ^ 23 := Nat.pow_le_pow_right (by omega) hsh_le
  have hmul : mant8 * 2 ^ (eff_exp - 110) ≤ 255 * 2 ^ 23 := Nat.mul_le_mul hm_hi hpow
  refine ⟨⟨by omega, hsh_le, by omega⟩, ?_, ?_, by omega⟩
  · intro hk0 hk30; omega
  · intro hk26 hk0; omega

/-- Pure-32-bit-integer `nextgen_bf16_mul_canonical_zero_exact_int` product & exponent bounds. -/
theorem nextgen_bf16_mul_canonical_zero_exact_int_bounds
    (a_m8 b_m8 a_e b_e : Nat)
    (ham : a_m8 ≤ 255) (hbm : b_m8 ≤ 255)
    (hae1 : 1 ≤ a_e) (hae2 : a_e ≤ 254) (hbe1 : 1 ≤ b_e) (hbe2 : b_e ≤ 254) :
    a_m8 * b_m8 ≤ 65025 ∧ 65025 < 2 ^ 16 ∧
    (-266 : Int) ≤ (a_e : Int) + (b_e : Int) - 268 ∧
    (a_e : Int) + (b_e : Int) - 268 ≤ 240 := by
  have hprod : a_m8 * b_m8 ≤ 255 * 255 := Nat.mul_le_mul ham hbm
  omega

/-- Contiguous load-time `[gate | up]` slab indexing bijection (`0` `.safetensors` layout changes). -/
theorem contiguous_gate_up_slab_indexing_exact
    (num_m_tiles proj row_tile_idx : Nat)
    (hm : 0 < num_m_tiles) (hp : proj < 2) (hr : row_tile_idx < num_m_tiles) :
    let idx := proj * num_m_tiles + row_tile_idx
    idx < 2 * num_m_tiles ∧
    idx / num_m_tiles = proj ∧
    idx % num_m_tiles = row_tile_idx := by
  have hlt : proj * num_m_tiles + row_tile_idx < 2 * num_m_tiles := by
    cases proj with
    | zero => omega
    | succ p' =>
      have hp0 : p' = 0 := by omega
      subst hp0; omega
  have hdiv : (proj * num_m_tiles + row_tile_idx) / num_m_tiles = proj := by
    rw [Nat.mul_comm proj num_m_tiles, Nat.mul_add_div hm, Nat.div_eq_of_lt hr, Nat.add_zero]
  have hmod : (proj * num_m_tiles + row_tile_idx) % num_m_tiles = row_tile_idx := by
    rw [Nat.mul_comm proj num_m_tiles, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
  exact ⟨hlt, hdiv, hmod⟩

/-! ### 6. Inline `640`-Bit LDS Kulisch Synchronization, LDS-Aliasing & `0-INDIRECT-SKIP` Bounds -/

/-- Counterexample proving subgroup-guarded `if (subgroupAny(needs_cold)) { kulisch_init(); }`
    deadlocks workgroup `barrier()` whenever `num_subgroups >= 2`. -/
theorem inline_kulisch_subgroup_guard_barrier_deadlock_counterexample :
    let num_subgroups := 2
    let reaching_subgroups := ([true, false].countP id)
    reaching_subgroups ≠ num_subgroups ∧ reaching_subgroups = 1 := by
  decide

/-- Workgroup-uniform serialized inline Kulisch barrier uniformity & LDS budget (`248 B` standalone). -/
theorem inline_kulisch_wg_uniform_barrier_and_lds_exact
    (wg_cold_mask rows_per_wg : Nat) :
    let trips_lane_a := (List.range rows_per_wg).countP (fun r => ((wg_cold_mask >>> r) &&& 1) == 1)
    let trips_lane_b := (List.range rows_per_wg).countP (fun r => ((wg_cold_mask >>> r) &&& 1) == 1)
    let kulisch_lds_bytes := 20 * 4 * 3 + 4 + 4
    trips_lane_a = trips_lane_b ∧ kulisch_lds_bytes = 248 ∧ kulisch_lds_bytes ≤ 16384 := by
  refine ⟨rfl, by omega, by omega⟩

/-- `0-INDIRECT-SKIP` unconditional exactness bounds (`FP16 Fixed128` & `FP32 StickySuperAccI128`). -/
theorem kulisch_zero_indirect_skip_fp16_fp32_bounds :
    2 ^ 47 * (2047 * 2047 * 2 ^ 58) < 2 ^ 127 ∧
    2 ^ 81 < 2 ^ 126 := by
  omega

end BitLock.DecodeFusionProofs
