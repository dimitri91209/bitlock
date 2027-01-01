/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.VulkanPortableRuntime
  ========================================
  Pure `Init`-only Lean `4.35.0` formal verification of the cross-vendor Vulkan `1.3+` /
  SPIR-V `1.6` portable compute runtime (`GENERAL_VULKAN_IMPLEMENTATION_PLAN.md` §8,
  `Core Rule 13`), proving fourteen primary theorems before shader authoring:

    1. **`vulkan_subgroup_reduce_agnostic_exact`:**
       For every power-of-two subgroup size `S ∈ {8, 16, 32, 64, 128}` and workgroup size
       `W ∈ {128, 256}`, `(sg, lane) <-> sg * S + lane` bijectively partitions `Fin W` into
       `W / S` subgroups (`1 <= W / S <= 32`), and two-level subgroup + shared-memory
       reductions produce identical exact integer sums, identical `StickyAccI32` canonical
       states and single-final-RNE `BF16`/`FP16` outputs, identical `StickyAccI64` /
       `StickySuperAccI128` multi-chunk dyadic sums (`exactSplitKSum`), identical power-of-two
       non-associative pairwise binary-tree schedules, and identical `b64_seq4_alltree` /
       `b64_256_w8_tree` non-contracted `FP32` trees across all valid subgroup widths.

    2. **`vulkan_coopmat_mnk_tiling_bijection`:**
       For every vendor `VK_KHR_cooperative_matrix` tile shape `(mc, kc)` with `mc ∈ {8, 16}`
       and `kc ∈ {8, 16, 32, 64}` (and arbitrary column tile `nc` dividing `nCols`), tiling
       a `[16 x 64]` `V3LT` weight tile into `(16 / mc) x (64 / kc)` sub-tiles is an exact
       bijection with `0` skipped or duplicated elements, preserves exact integer inner
       products across all `(16 / mc) * mc = 16` rows and `(64 / kc) * kc = 64` columns,
       and stays strictly within signed `32`-bit `SINT32` bounds (`<= 4,161,600 < 2^31`).

    3. **`vulkan_uvec2_emulated_i64_sticky_exact`:**
       Emulated `uvec2 (lo, hi)` `64`-bit arithmetic (`Profile_Core13` GPUs without
       `shaderInt64`) using GLSL `uaddCarry`, `usubBorrow`, two's-complement negation,
       arithmetic right shift, and sticky right shift is bit-for-bit isomorphic to native
       `BitVec 64` / `Int64` `StickyAccI64` across all `62`-bit inputs (`|y| < 2^62`),
       preserving exact `stickyShr` and single-step `rneGridIndex` equivalence.

    4. **`vulkan_opsdot_eq_vdot4_exact`:**
       SPIR-V `OpSDot` / `OpSUDot` / `OpUDot` (`GL_EXT_integer_dot_product` `dotPacked4x8EXT`,
       `PackedVectorFormat4x8Bit`) packed `4x8`-bit -> `i32` dot products equal exact integer
       inner products over `16`-element and `64`-element `V3LT` slices, match RDNA 4 `V_DOT`
       (`sudot4`) and `16x16` `WMMA` column-`0` identically across all `4` `(aSigned, bSigned)`
       modes in both `Int` and `BitVec 32`, and satisfy identical non-overflow bounds (`K = 64`
       tiles, `W8A8 INT8 x INT8` up to `K = 131,071`, `INT4 x INT8` up to `K = 2,097,151`).

    5. **`vulkan_umulextended_divmod_exact`:**
       GLSL `umulExtended(x, recip_m, q0, lo)` decomposes the exact `64`-bit product
       `x * recip_m = q0 * 2^32 + lo`, agrees identically with `bv32MulHi x recip_m`,
       and together with branchless `uint(r0 >= d)` correction computes exact `(x / d, x % d)`
       for all `x < 2^32` and `1 <= d < 2^32`, bridging directly to `decode4D` chains and
       grouped `Conv3d`/`Conv2d`/`Conv1d` `im2col + GEMM + NHWC -> NCHW` equivalence.

    6. **`vulkan_reusable_cmdbuf_counter_reset_exact`:**
       Induction over `R >= 1` sequential reusable `VkCommandBuffer` graph replays proves
       that self-resetting acquire-release atomic arrival counters (`Pass-2` `wg_done_counter`
       with auxiliary survivor counter `n_surv_out`, and `E`-expert `MoE` bucket counters)
       start and terminate every replay at `0` with `0` `vkCmdFillBuffer` clears, fire the
       unique `G`-th arriving workgroup after all `G` partials are written, and preserve
       exact counter resets across arbitrary per-replay arrival permutations.

    7. **`vulkan_sticky_i64_and_u128_merge_no_overflow_exact`:**
       Refutes naive signed `BitVec 64` two's-complement sticky merging (showing explicit
       signed wrap at `hi = (2^62 - 1, 1)`, `lo = (3, 0)` and false bit-`0` sticky carry for
       `sh_hi = 0` at `hi = (2^62 - 1, 1)`, `lo = (1, 0)`) and proves exact overflow-free
       unsigned sign-magnitude merging (`headroom = W - 2 - msb` clamped at `0`, `sh_hi = d`
       or `headroom + 1 >= 1`, `shr_ovf ∈ {0, 1, 2}`) for both `StickyAccI64` (`W = 62`,
       `u64`/`uvec2` `<= 3 * 2^62 - 3 < 2^64`, `normMag < 2^62 < 2^63`, odd canonicalization)
       and `StickySuperAccI128` (`W = 126`, `u128` `<= 3 * 2^126 - 3 < 2^128`, `normMag < 2^126`
       and `rh < 2^62` closure), establishing the exact single-step `stickyShr` identity with
       zero false sticky carry across all signed inputs and exponent gaps `d >= 0`.

    8. **`vulkan_fp16_two_window_csr_i64_exact`:**
       Certifies the fixed `(-48, -19)` two-window `int64` `FP16 x FP16` `NAT_CSR` reduction in
       `gpu_vulkan/gemv/gemv_fp16_fast.comp:804-920`: every finite non-zero IEEE-754 `FP16`
       pair `(h_w, h_x)` decomposes into `1 <= u11_w, u11_x <= 2047 < 2^11` and `-48 <= ew + ex <= 10`
       with `u11_w * u11_x <= 4,190,209 < 2^22`, single-element shifted terms `< 2^50` (`v_lo`) and
       `< 2^51` (`v_hi`), zero signed-`i64` or `62`-bit window overflow across any `N <= 1,024`
       pairs (`|v_lo| < 2^60 < 2^62`, `|v_hi| < 2^61 < 2^62`), exact infinite-precision integer
       sum identity `v_lo + v_hi * 2^29 = ∑ p_i * 2^(ep_i + 48)`, and exact single-step
       `StickyAccI64Canonical` closure and `RNE` preservation in `fp16TwoWinFinalize`.

    9. **`vulkan_bf16_fp16_gidx_single_i64_mul_exact`:**
       Certifies the single-`i64` `bitlock_i64_mul_i32_i32` `.g_idx` `GPTQ` column product in
       `gpu_vulkan/gemv/gemv_prequant_vdot.comp` (`raw_per_col_gidx`): every finite non-zero
       `BF16` or `FP16` element unpacked by `unpack_word_to_dyadic_int` factors exactly as
       `el.sig24 = sig11 * 2^13` (`1024 <= sig11 < 2^11`), `w_x = w_eff * sgn_el * sig11` stays
       strictly inside signed `i32` (`<= 1,048,064 < 2^20 < 2^31` for `|w_eff| <= 512`),
       `prodFast < 2^44 < 2^62` and `prodOld < 2^57 < 2^62` (`0` sticky shift in `scale_i64_by_u32_vk`),
       and `stickyAccI64Canonicalize ⟨prodFast, el.exp_top + sc_exp_top - 33⟩` equals
       `stickyAccI64Canonicalize ⟨prodOld, (el.exp_top - 23) + (sc_exp_top - 23 + tz)⟩` identically.

   10. **`vulkan_gidx_8col_bounded_span_i64_sum_exact`:**
       Certifies the `8`-column bounded-span exact `i64` shift-and-add reduction for `.g_idx`
       `GPTQ` (`gpu_vulkan/gemv/gemv_prequant_vdot.comp`): for any `1 <= B`, `B + S <= 57`,
       base exponent `eBase`, and `<= 8` column terms `(p_i, e_i)` with `p_i = 0` or
       `(|p_i| < 2^B ∧ eBase <= e_i <= eBase + S)`, every shifted term `t_i` satisfies
       `|t_i| < 2^57`, every partial prefix sum and final `sum8 = ∑ t_i` satisfies
       `|sum8| < 2^60 < 2^62` with `0` signed `i64` wraparound, every active step of
       `stickyAccI64MergeU64` satisfies `msbHi + d <= 59 < 60` (`fits = true`, `shrOvf = 0`),
       and both raw and zero-skipping `stickyAccI64MergeU64` folds produce the bit-for-bit
       identical `StickyAccI64State` (`acc` and `exp2` equal) to `stickyAccI64Canonicalize ⟨sum8, eBase⟩`
       across all `3` concrete `.g_idx` `GPTQ` regimes `(B = 30, S = 27)`, `(B = 39, S = 18)`,
       and `(B = 44, S = 13)`.

   11. **`vulkan_nvfp4_swar_qb_ballot_skip_exact`:**
       Certifies the `32`-bit SWAR `0x44444444` `NVFP4` (`E2M1`) `q_b` activity mask across all
       `2^32` packed-`8` words (`((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) != 0#32`
       iff `∃ k : Fin 8, 6 <= ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat`), connects directly to
       `nvfp4_qb_active_iff_top2_mag` (`ExactFunnelAndDirectLayout.lean:554`), and proves exact
       subgroup-all `q_b` dot-product skip invariance (`0` dot-product drift when every lane in a
       subgroup has `mask == 0#32`).

    12. **`vulkan_gddr6_multislice_vs_packed_float_roofline_law`:**
       Exact rational (`10 fs` units, `0` float rounding) unified GDDR6 + Matrix-Core / SWAR-VALU
       roofline theorem across all batch/token counts `nTokens >= 1`:
       (1) all four register-accumulated multi-slice integer formats (`subfmt 9` `1,424 B` `306.2 TOPS`,
           `subfmt 10` `1,600 B` `255.2 TOPS`, `subfmt 11` `1,728 B` `255.2 TOPS`, `subfmt 20` `1,936 B`
           `208.8 TOPS`) strictly beat native `BF16` (`2,048 B`, `191.4 TFLOPS`) for ALL `nTokens >= 1`
           and ALL `bw10 > 0`;
       (2) packed-float `subfmt 22` (`1,424 B`, `191.4 TFLOPS` + `5,120` Wave32 `u32` SWAR unpack ops
           at `24.0 TOPS`) degrades strictly slower than uncompressed native `BF16` (`2,048 B`) on
           `540.0 GB/s` GDDR6 iff `nTokens >= 335` (`1x` tile unpack) / `nTokens >= 17` (per-token unpack);
       (3) `subfmt 9` (`1,424 B`, `306.2 TOPS`) is Pareto-superior to `subfmt 22` across ALL `nTokens >= 1`
           (tying in GDDR6 for `1 <= nTokens <= 226` and strictly beating `subfmt 22` iff `nTokens >= 227`
           under `1x` unpack / `nTokens >= 12` per-token unpack, refuting `<`-only byte tie-breaking),
           while `subfmt 10/11/20` obey exact GDDR6 ordering at `nTokens = 1` and strictly beat `subfmt 22`
           iff `nTokens >= 257 / 280 / 316` (`1x` unpack) and `nTokens >= 14 / 15 / 17` (per-token unpack);
       (4) evaluating `max(T_mem, T_cmp(1))` at `nTokens = 1` on `540.0 GB/s` GDDR6 erases `tops10`
           sensitivity completely for all `tileBytes >= 1,424` and `tops10 >= 8` (`>= 0.8 TOPS`), and
           `8 * kCols` (`kCols <= 8,388,608`) fits inside `64 MiB` `L3` where GDDR6 billing overestimates
           `H_64` activation-slicer memory latency by `>= 4x` whenever `bwL3 >= 4 * bwGddr6`.

    13. **`vulkan_perm_k_dense_int4_unscaled_gidx_bounded_span_and_scale_exact`:**
        Certifies zero-`BFP24`-truncation permuted `.g_idx` `GPTQ` `subfmt 2` exact `BF16`/`FP16`
        bounded-span `i64` decoding (`gpu_vulkan/gemv/gemv_gptq_fast.comp`):
        (1) `subfmt 2` `+8` bias hoist exact identity `(qv - 8) - (qz - 8) = qv - qz`;
        (2) concrete `>= 16`-octave unrotated `BF16` `BFP24` truncation counterexample
            (`4 * rneGridIndex 2 129 = 128 != 129`);
        (3) unscaled `(B = 19, S = 38, WMax = 256)` `8`-column bounded-span exact `i64` sum
            (`|w_x| <= 524,032 < 2^19`, `|sum8_u| < 2^60 < i64WindowLimit`);
        (4) hoisted `8`-column `FP16`/`BF16` companion scale factorization (`B = 30, S = 27`)
            proving `sum8_u * sc_odd = gidxBoundedSpanSumAt (eBase + eSc) terms_sc` and bit-for-bit
            identical canonical `StickyAccI64` state (`gidxBoundedSpanSumAt_mul_scale_exact`).

    14. **`vulkan_spec_const_dynamic_sizing_and_soa_exact`:**
        Certifies universal dynamic `VulkanSpecConstants` (`constant_id = 0..5`) workgroup/subgroup
        specialization sizing, block-major `SoA` `52`-word (`208 B`) `x_slice_buf` indexing, and
        two-half `int32 -> int64` `CoopMat` limb assembly (`Phase V.67`, `Core Rule 13` & `Core Rule 16`):
        (1) dynamic `(S, W)` specialization invariance (`vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact`)
            across all `S ∈ {8, 16, 32, 64, 128}`, `W ∈ {64, 128, 256}` with `S ∣ W`: `K_SPLITS = W / 32 ∈ {2, 4, 8}`,
            `SLOT_PASSES = 8 / K_SPLITS ∈ {1, 2, 4}` (`K_SPLITS * SLOT_PASSES = 8`), exact bijection
            `(sp, k_split) <-> kw = k_split + sp * K_SPLITS ∈ Fin 8`, `100%` identical `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`
            `StickyAccI64` and `ℤ` reductions across all `(S, W)`, bijective `[0, eff_n)` partitioning under
            `PASS_TOKENS = W / 32` (`outer_passes = ceil(eff_n / PASS_TOKENS)`), and monotonic shared-memory
            sizing achieving worst-case `<= 16,384 B` at `W = 256`;
        (2) block-major `SoA` `52`-word (`208 B`) `x_slice_buf` bijection
            `(blk64, plane, tok, w) <-> blk64 * n_chunk * 52 + plane_off + tok * stride + w`
            with `0` overlap across `b2`, `b1`, `b0`, and `aux` for all `0 <= tok < n_chunk`;
        (3) exact two-half `int32 -> int64` limb assembly `(top32 << 16) + bot32 == 256^3*d2 + 256^2*d1 + 256*d0 + dn1`
            with `|top32| <= 272,613,376 < 2^29 < 2^31` and `|bot32| <= 1,600,127,040 < 2^31` (`0` `SINT32` or
            `BitVec 64` wraparound across centered `^ 0x80` `[b2 | b1 ^ 0x80]` `CoopMat` passes in both
            `hb0 = true` and `hb0 = false` modes).

  Used by:
    - `BitLock` root library and `BitLock.AxiomAudit`
    - Certifies `gpu_vulkan/` (`Phase V.0`–`Phase V.6`) before shader code authoring.

  Calls:
    - `BitLock.Rdna4RuntimeAndSubformats`
-/

import BitLock.Rdna4RuntimeAndSubformats
import BitLock.NextGenSubtractiveRadix128

namespace BitLock.VulkanPortableRuntime

open BitLock
open BitLock.Rdna4VdotAndFloatTrees
open BitLock.Rdna4ConvIm2colEquivalence

private theorem mul_add_lt_of_lt {a b i j : Nat} (hi : i < a) (hj : j < b) :
    i * b + j < a * b := by
  have h1 := (encode2D_decode2D_bijection a b).1 i j hi hj
  exact h1.1

/-! ## 1. Subgroup-Size-Agnostic Two-Level Reduction (`S ∈ {8, 16, 32, 64, 128}`) -/

/-- Supported Vulkan power-of-two subgroup sizes across Intel, Arm Mali, NVIDIA, AMD, MoltenVK, and Adreno. -/
def ValidVulkanSubgroupSize (S : Nat) : Prop :=
  S = 8 ∨ S = 16 ∨ S = 32 ∨ S = 64 ∨ S = 128

/-- Supported Vulkan compute workgroup invocation counts (`128` Core-`1.3` minimum, `256` desktop). -/
def ValidVulkanWorkgroupSize (W : Nat) : Prop :=
  W = 128 ∨ W = 256

theorem vulkan_subgroup_divides_workgroup (S W : Nat)
    (hS : ValidVulkanSubgroupSize S) (hW : ValidVulkanWorkgroupSize W) :
    0 < S ∧ 1 ≤ W / S ∧ W / S ≤ 32 ∧ (W / S) * S = W := by
  rcases hS with rfl | rfl | rfl | rfl | rfl <;>
  rcases hW with rfl | rfl <;> decide

/-- Two-level subgroup-then-workgroup integer sum over `W = (W / S) * S` lanes. -/
def twoLevelFinSum (S W : Nat) (hDiv : (W / S) * S = W) (f : Fin W → Int) : Int :=
  finSum (W / S) (fun sg =>
    finSum S (fun lane =>
      f ⟨sg.val * S + lane.val, by
        have h1 := mul_add_lt_of_lt sg.isLt lane.isLt
        omega⟩))

theorem twoLevelFinSum_eq_flat (S W : Nat) (hDiv : (W / S) * S = W) (f : Fin W → Int) :
    twoLevelFinSum S W hDiv f = finSum W f := by
  unfold twoLevelFinSum
  have hSplit := finSum_mul_split (W / S) S (fun idx : Fin ((W / S) * S) => f ⟨idx.val, by omega⟩)
  rw [← hSplit]
  exact (finSum_cast_eq hDiv.symm f).symm

/-- Build a left-associated `StickyMergeTree` over `n` terms `g 0 .. g (n - 1)`. -/
def stickyTreeOfFin : (n : Nat) → (Fin n → Int × Int) → StickyMergeTree
  | 0, _ => StickyMergeTree.empty
  | n + 1, g =>
    StickyMergeTree.node
      (stickyTreeOfFin n (fun i => g ⟨i.val, by omega⟩))
      (StickyMergeTree.leaf (g ⟨n, Nat.lt_succ_self n⟩).1 (g ⟨n, Nat.lt_succ_self n⟩).2)

/-- Helper folding the first `m <= W / S` subgroups into a two-level `StickyMergeTree`. -/
def twoLevelStickyMergeTreeGo (S W : Nat) (hDiv : (W / S) * S = W)
    (g : Fin W → Int × Int) : (m : Nat) → m ≤ W / S → StickyMergeTree
  | 0, _ => StickyMergeTree.empty
  | m' + 1, hm =>
    let sgTree := stickyTreeOfFin S (fun lane =>
      g ⟨m' * S + lane.val, by
        have h1 := mul_add_lt_of_lt (a := W / S) (b := S) (i := m') (j := lane.val) (by omega) lane.isLt
        omega⟩)
    StickyMergeTree.node (twoLevelStickyMergeTreeGo S W hDiv g m' (by omega)) sgTree

/-- Build a two-level subgroup-then-workgroup `StickyMergeTree` grouping `W` lanes into `W / S` subgroups of `S`. -/
def twoLevelStickyMergeTree (S W : Nat) (hDiv : (W / S) * S = W)
    (g : Fin W → Int × Int) : StickyMergeTree :=
  twoLevelStickyMergeTreeGo S W hDiv g (W / S) (Nat.le_refl _)

/-- Signed dyadic integer value of a single `(c, e)` term aligned to `eBase`. -/
def termDyadicValAt (eBase : Int) (t : Int × Int) : Int :=
  if t.1 == 0 then 0 else t.1 * ((2 ^ (t.2 - eBase).toNat : Nat) : Int)

/-- Magnitude of a single `(c, e)` term aligned to `eBase`. -/
def termDyadicAbsAt (eBase : Int) (t : Int × Int) : Nat :=
  if t.1 == 0 then 0 else t.1.natAbs * 2 ^ (t.2 - eBase).toNat

/-- Natural-number finite sum `∑_{i < n} f i`. -/
def finSumNat : (n : Nat) → (Fin n → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSumNat n (fun i => f ⟨i.val, by omega⟩) + f ⟨n, Nat.lt_succ_self n⟩

private theorem finSumNat_cast_eq {n m : Nat} (hEq : n = m) (f : Fin m → Nat) :
    finSumNat n (fun i => f ⟨i.val, by omega⟩) = finSumNat m f := by
  subst hEq; rfl

private theorem finSumNat_add_split (a b : Nat) (f : Fin (a + b) → Nat) :
    finSumNat (a + b) f =
      finSumNat a (fun i => f ⟨i.val, by omega⟩) +
      finSumNat b (fun j => f ⟨a + j.val, by omega⟩) := by
  induction b with
  | zero => simp [finSumNat]
  | succ b ih =>
    change finSumNat (a + b) (fun i => f ⟨i.val, by omega⟩) + f ⟨a + b, by omega⟩ =
      finSumNat a (fun i => f ⟨i.val, by omega⟩) +
      (finSumNat b (fun j => f ⟨a + j.val, by omega⟩) + f ⟨a + b, by omega⟩)
    have hI := ih (fun i => f ⟨i.val, by omega⟩)
    dsimp only [] at hI
    rw [hI]
    omega

private theorem finSumNat_mul_split (a b : Nat) (f : Fin (a * b) → Nat) :
    finSumNat (a * b) f =
      finSumNat a (fun i => finSumNat b (fun j =>
        f ⟨i.val * b + j.val, mul_add_lt_of_lt i.isLt j.isLt⟩)) := by
  induction a with
  | zero =>
    rw [← finSumNat_cast_eq (Nat.zero_mul b).symm f]
    rfl
  | succ a ih =>
    have hMul : (a + 1) * b = a * b + b := by rw [Nat.add_mul, Nat.one_mul]
    rw [← finSumNat_cast_eq hMul.symm f, finSumNat_add_split, ih]
    rfl

theorem stickyTreeOfFin_spec (eBase : Int) (n : Nat) (g : Fin n → Int × Int) :
    treeDyadicSumAt eBase (stickyTreeOfFin n g) = finSum n (fun i => termDyadicValAt eBase (g i)) ∧
    treeDyadicAbsSumAt eBase (stickyTreeOfFin n g) = finSumNat n (fun i => termDyadicAbsAt eBase (g i)) ∧
    ((∀ i : Fin n, (g i).1.natAbs < i29NormLimit ∧ ((g i).1 ≠ 0 → eBase ≤ (g i).2)) →
      TreeLeavesValidAt eBase (stickyTreeOfFin n g)) := by
  induction n with
  | zero =>
    exact ⟨rfl, rfl, fun _ => trivial⟩
  | succ n ih =>
    have hSub := ih (fun i => g ⟨i.val, by omega⟩)
    refine ⟨?_, ?_, ?_⟩
    · simp only [stickyTreeOfFin, treeDyadicSumAt, finSum]
      rw [hSub.1]
      rfl
    · simp only [stickyTreeOfFin, treeDyadicAbsSumAt, finSumNat]
      rw [hSub.2.1]
      rfl
    · intro hVal
      refine ⟨hSub.2.2 (fun i => hVal ⟨i.val, by omega⟩), hVal ⟨n, Nat.lt_succ_self n⟩⟩

theorem twoLevelStickyMergeTree_spec (eBase : Int) (S W : Nat) (hDiv : (W / S) * S = W)
    (g : Fin W → Int × Int) :
    treeDyadicSumAt eBase (twoLevelStickyMergeTree S W hDiv g) =
      finSum W (fun i => termDyadicValAt eBase (g i)) ∧
    treeDyadicAbsSumAt eBase (twoLevelStickyMergeTree S W hDiv g) =
      finSumNat W (fun i => termDyadicAbsAt eBase (g i)) ∧
    ((∀ i : Fin W, (g i).1.natAbs < i29NormLimit ∧ ((g i).1 ≠ 0 → eBase ≤ (g i).2)) →
      TreeLeavesValidAt eBase (twoLevelStickyMergeTree S W hDiv g)) := by
  have hGo : ∀ (m : Nat) (hm : m ≤ W / S),
      treeDyadicSumAt eBase (twoLevelStickyMergeTreeGo S W hDiv g m hm) =
        finSum m (fun sg => finSum S (fun lane => termDyadicValAt eBase
          (g ⟨sg.val * S + lane.val, by
            have h1 := mul_add_lt_of_lt (a := W / S) (b := S) (i := sg.val) (j := lane.val) (by omega) lane.isLt
            omega⟩))) ∧
      treeDyadicAbsSumAt eBase (twoLevelStickyMergeTreeGo S W hDiv g m hm) =
        finSumNat m (fun sg => finSumNat S (fun lane => termDyadicAbsAt eBase
          (g ⟨sg.val * S + lane.val, by
            have h1 := mul_add_lt_of_lt (a := W / S) (b := S) (i := sg.val) (j := lane.val) (by omega) lane.isLt
            omega⟩))) ∧
      ((∀ i : Fin W, (g i).1.natAbs < i29NormLimit ∧ ((g i).1 ≠ 0 → eBase ≤ (g i).2)) →
        TreeLeavesValidAt eBase (twoLevelStickyMergeTreeGo S W hDiv g m hm)) := by
    intro m hm
    induction m with
    | zero => exact ⟨rfl, rfl, fun _ => trivial⟩
    | succ m' ih =>
      have hPrev := ih (by omega)
      have hSg := stickyTreeOfFin_spec eBase S (fun lane =>
        g ⟨m' * S + lane.val, by
          have h1 := mul_add_lt_of_lt (a := W / S) (b := S) (i := m') (j := lane.val) (by omega) lane.isLt
          omega⟩)
      refine ⟨?_, ?_, ?_⟩
      · unfold twoLevelStickyMergeTreeGo
        simp only [treeDyadicSumAt, finSum]
        rw [hPrev.1, hSg.1]
      · unfold twoLevelStickyMergeTreeGo
        simp only [treeDyadicAbsSumAt, finSumNat]
        rw [hPrev.2.1, hSg.2.1]
      · intro hVal
        unfold twoLevelStickyMergeTreeGo
        exact ⟨hPrev.2.2 hVal, hSg.2.2 (fun lane => hVal _)⟩
  have hFull := hGo (W / S) (Nat.le_refl _)
  refine ⟨?_, ?_, hFull.2.2⟩
  · unfold twoLevelStickyMergeTree
    rw [hFull.1]
    exact twoLevelFinSum_eq_flat S W hDiv (fun i => termDyadicValAt eBase (g i))
  · unfold twoLevelStickyMergeTree
    rw [hFull.2.1]
    have hS := finSumNat_mul_split (W / S) S
      (fun idx : Fin ((W / S) * S) => termDyadicAbsAt eBase (g ⟨idx.val, by omega⟩))
    rw [← hS]
    exact finSumNat_cast_eq hDiv (fun i => termDyadicAbsAt eBase (g i))

/-- Power-of-two balanced binary tree reduction over `2^k` elements `f 0 .. f (2^k - 1)`
    (exact parenthesization for any possibly non-associative binary operator `op`). -/
def reducePow2Tree {α : Type} (op : α → α → α) : Nat → (Nat → α) → α
  | 0, f => f 0
  | k + 1, f => reducePow2Tree op k (fun i => op (f (2 * i)) (f (2 * i + 1)))

theorem reducePow2Tree_two_level_exact {α : Type} (op : α → α → α) (a b : Nat) (f : Nat → α) :
    reducePow2Tree op b (fun sg =>
      reducePow2Tree op a (fun lane => f (sg * 2 ^ a + lane))) =
    reducePow2Tree op (a + b) f := by
  induction a generalizing f with
  | zero =>
    simp only [Nat.zero_add, Nat.pow_zero, Nat.mul_one, Nat.add_zero, reducePow2Tree]
  | succ a' ih =>
    have hStep :
        (fun sg => reducePow2Tree op (a' + 1) (fun lane => f (sg * 2 ^ (a' + 1) + lane))) =
        (fun sg => reducePow2Tree op a' (fun lane =>
          op (f (2 * (sg * 2 ^ a' + lane))) (f (2 * (sg * 2 ^ a' + lane) + 1)))) := by
      funext sg
      change reducePow2Tree op a' (fun lane =>
          op (f (sg * 2 ^ (a' + 1) + 2 * lane)) (f (sg * 2 ^ (a' + 1) + (2 * lane + 1)))) =
        reducePow2Tree op a' (fun lane =>
          op (f (2 * (sg * 2 ^ a' + lane))) (f (2 * (sg * 2 ^ a' + lane) + 1)))
      congr 1
      funext lane
      have hL : sg * 2 ^ (a' + 1) + 2 * lane = 2 * (sg * 2 ^ a' + lane) := by
        rw [Nat.pow_succ, ← Nat.mul_assoc]; omega
      have hR : sg * 2 ^ (a' + 1) + (2 * lane + 1) = 2 * (sg * 2 ^ a' + lane) + 1 := by
        rw [Nat.pow_succ, ← Nat.mul_assoc]; omega
      rw [hL, hR]
    rw [hStep, ih (fun i => op (f (2 * i)) (f (2 * i + 1)))]
    have hAdd : a' + 1 + b = (a' + b) + 1 := by omega
    rw [hAdd]
    rfl

/-- **Primary Theorem 1 (`vulkan_subgroup_reduce_agnostic_exact`):**
    For any valid Vulkan subgroup sizes `S1, S2 ∈ {8, 16, 32, 64, 128}` and workgroup size
    `W ∈ {128, 256}`:
    1. `(sg, lane) <-> sg * S + lane` is an exact bijection `Fin (W / S) x Fin S <-> Fin W`
       with `1 <= W / S <= 32`,
    2. Two-level subgroup + workgroup integer sums match `finSum W` identically across `S1, S2`,
       and multi-subgroup `Split-K` chunk partitions (`StickyAccI64` / `StickySuperAccI128`)
       preserve `exactSplitKSum` identically,
    3. Two-level `StickyAccI32` tree reductions across `S1` and `S2` evaluate to the identical
       canonical `StickyAccI32State` and identical single-final-RNE `BF16` and `FP16` outputs
       whenever `dyadicAbsSumAt < 2^29`,
    4. Balanced power-of-two pairwise reductions are parenthesization-identical for any binary
       operator `op`, and `b64_seq4_alltree` / `b64_256_w8_tree` non-contracted `FP32` trees
       produce bit-identical reference results independent of subgroup arrival permutation. -/
theorem vulkan_subgroup_reduce_agnostic_exact :
    -- (1) Exact subgroup x lane <-> workgroup bijection across S ∈ {8,16,32,64,128}, W ∈ {128,256}
    (∀ S W : Nat, ValidVulkanSubgroupSize S → ValidVulkanWorkgroupSize W →
      0 < S ∧ 1 ≤ W / S ∧ W / S ≤ 32 ∧ (W / S) * S = W ∧
      (∀ sg lane : Nat, sg < W / S → lane < S →
        encode2D S sg lane < W ∧ decode2D S (encode2D S sg lane) = (sg, lane)) ∧
      (∀ tid : Nat, tid < W →
        (decode2D S tid).1 < W / S ∧ (decode2D S tid).2 < S ∧
        encode2D S (decode2D S tid).1 (decode2D S tid).2 = tid)) ∧
    -- (2) Two-level integer sum & `StickyAccI64`/`StickySuperAccI128` `exactSplitKSum` invariance
    ((∀ (S1 S2 W : Nat) (hS1 : ValidVulkanSubgroupSize S1) (hS2 : ValidVulkanSubgroupSize S2)
        (hW : ValidVulkanWorkgroupSize W) (f : Fin W → Int),
        twoLevelFinSum S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 f =
          finSum W f ∧
        twoLevelFinSum S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 f =
          twoLevelFinSum S2 W (vulkan_subgroup_divides_workgroup S2 W hS2 hW).2.2.2 f) ∧
     (∀ parts1 parts2 : List (List (Int × Nat)),
        parts1.flatten = parts2.flatten →
        exactSplitKSum parts1 = exactSplitKSum parts2)) ∧
    -- (3) Two-level `StickyAccI32` exact state & `BF16`/`FP16` single-final-RNE invariance across `S1, S2`
    (∀ (S1 S2 W : Nat) (hS1 : ValidVulkanSubgroupSize S1) (hS2 : ValidVulkanSubgroupSize S2)
        (hW : ValidVulkanWorkgroupSize W) (eBase : Int) (g : Fin W → Int × Int),
      (∀ i : Fin W, (g i).1.natAbs < i29NormLimit ∧ ((g i).1 ≠ 0 → eBase ≤ (g i).2)) →
      finSumNat W (fun i => termDyadicAbsAt eBase (g i)) < i29NormLimit →
      let t1 := twoLevelStickyMergeTree S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 g
      let t2 := twoLevelStickyMergeTree S2 W (vulkan_subgroup_divides_workgroup S2 W hS2 hW).2.2.2 g
      evalStickyMergeTree t1 = evalStickyMergeTree t2 ∧
      rneStickyI32ToBf16Bits (evalStickyMergeTree t1) = rneStickyI32ToBf16Bits (evalStickyMergeTree t2) ∧
      rneStickyI32ToF16Bits (evalStickyMergeTree t1) = rneStickyI32ToF16Bits (evalStickyMergeTree t2)) ∧
    -- (4) Exact power-of-two pairwise tree & `b64_seq4_alltree` / `b64_256_w8_tree` invariance
    ((∀ {α : Type} (op : α → α → α) (a b : Nat) (f : Nat → α),
        reducePow2Tree op b (fun sg =>
          reducePow2Tree op a (fun lane => f (sg * 2 ^ a + lane))) =
        reducePow2Tree op (a + b) f) ∧
     (∀ {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α),
        chunks.length ≤ 1024 →
        ∀ (p1 p1Inv p2 p2Inv : ∀ (b : List α), Fin b.length → Fin b.length),
          (∀ b x, p1 b (p1Inv b x) = x) →
          (∀ b x, p2 b (p2Inv b x) = x) →
          ∀ (lds0 ldsCross : Nat → α),
            b64Seq4AlltreeGpuExec addOp zero chunks p1 lds0 ldsCross =
              b64Seq4AlltreeRef addOp zero chunks ∧
            b64Seq4AlltreeGpuExec addOp zero chunks p1 lds0 ldsCross =
              b64Seq4AlltreeGpuExec addOp zero chunks p2 lds0 ldsCross) ∧
     (∀ {α : Type} (addOp : α → α → α) (zero : α) (chunks : List α)
        (p1 p1Inv p2 p2Inv : Fin 8 → Fin 8),
        (∀ x, p1 (p1Inv x) = x) →
        (∀ x, p2 (p2Inv x) = x) →
        ∀ (lds0 : Nat → α),
          b64256W8TreeGpuExec addOp zero chunks p1 lds0 =
            b64256W8TreeRef addOp zero chunks ∧
          b64256W8TreeGpuExec addOp zero chunks p1 lds0 =
            b64256W8TreeGpuExec addOp zero chunks p2 lds0)) := by
  refine ⟨?_, ⟨?_, ?_⟩, ?_, ⟨reducePow2Tree_two_level_exact, ?_, ?_⟩⟩
  · intro S W hS hW
    have hDiv := vulkan_subgroup_divides_workgroup S W hS hW
    have hBij := encode2D_decode2D_bijection (W / S) S
    refine ⟨hDiv.1, hDiv.2.1, hDiv.2.2.1, hDiv.2.2.2, ?_, ?_⟩
    · intro sg lane hsg hlane
      have h := hBij.1 sg lane hsg hlane
      rw [hDiv.2.2.2] at h
      exact h
    · intro tid htid
      exact hBij.2 tid (by rw [hDiv.2.2.2]; exact htid)
  · intro S1 S2 W hS1 hS2 hW f
    have h1 := twoLevelFinSum_eq_flat S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 f
    have h2 := twoLevelFinSum_eq_flat S2 W (vulkan_subgroup_divides_workgroup S2 W hS2 hW).2.2.2 f
    exact ⟨h1, h1.trans h2.symm⟩
  · intro p1 p2 hFlat
    rw [exactSplitKSum_eq_flatten p1, exactSplitKSum_eq_flatten p2, hFlat]
  · intro S1 S2 W hS1 hS2 hW eBase g hValid hAbs
    dsimp only []
    have h1 := twoLevelStickyMergeTree_spec eBase S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 g
    have h2 := twoLevelStickyMergeTree_spec eBase S2 W (vulkan_subgroup_divides_workgroup S2 W hS2 hW).2.2.2 g
    have hOrd := stickyAccI32Merge_dyadic_order_independent.1 eBase
      (twoLevelStickyMergeTree S1 W (vulkan_subgroup_divides_workgroup S1 W hS1 hW).2.2.2 g)
      (twoLevelStickyMergeTree S2 W (vulkan_subgroup_divides_workgroup S2 W hS2 hW).2.2.2 g)
      (h1.2.2 hValid) (h2.2.2 hValid)
      (by rw [h1.2.1]; exact hAbs) (by rw [h2.2.1]; exact hAbs)
      (by rw [h1.1, h2.1])
    exact ⟨hOrd.2.1, hOrd.2.2.1, hOrd.2.2.2⟩
  · intro α addOp zero chunks hMax p1 p1Inv p2 p2Inv hS1 hS2 lds0 ldsCross
    have h1 := b64Seq4AlltreeGpuExec_eq_ref addOp zero chunks hMax p1 p1Inv hS1 lds0 ldsCross
    have h2 := b64Seq4AlltreeGpuExec_eq_ref addOp zero chunks hMax p2 p2Inv hS2 lds0 ldsCross
    exact ⟨h1, h1.trans h2.symm⟩
  · intro α addOp zero chunks p1 p1Inv p2 p2Inv hS1 hS2 lds0
    have h1 := b64256W8TreeGpuExec_eq_ref addOp zero chunks p1 p1Inv hS1 lds0
    have h2 := b64256W8TreeGpuExec_eq_ref addOp zero chunks p2 p2Inv hS2 lds0
    exact ⟨h1, h1.trans h2.symm⟩

/-! ## 2. Dynamic Vendor Cooperative-Matrix `(M_c, N_c, K_c)` Tiling Bijection -/

/-- Vendor `VK_KHR_cooperative_matrix` `M_c` dimensions dividing `V3LT` `16`-row tiles (`8` Intel XMX, `16` NVIDIA/AMD). -/
def ValidCoopMatM (mc : Nat) : Prop :=
  mc = 8 ∨ mc = 16

/-- Vendor `VK_KHR_cooperative_matrix` `K_c` dimensions dividing `V3LT` `64`-column tiles. -/
def ValidCoopMatK (kc : Nat) : Prop :=
  kc = 8 ∨ kc = 16 ∨ kc = 32 ∨ kc = 64

theorem vulkan_coopmat_divides_v3lt (mc kc : Nat)
    (hmc : ValidCoopMatM mc) (hkc : ValidCoopMatK kc) :
    0 < mc ∧ 0 < kc ∧ (16 / mc) * mc = 16 ∧ (64 / kc) * kc = 64 := by
  rcases hmc with rfl | rfl <;>
  rcases hkc with rfl | rfl | rfl | rfl <;> decide

/-- Exact integer cooperative-matrix sub-tile accumulation over `(64 / kc)` `K`-subtiles for a `[16 x 64]` tile. -/
def coopMatTileDot (mc kc : Nat) (hM : (16 / mc) * mc = 16) (hK : (64 / kc) * kc = 64)
    (W : Fin 16 → Fin 64 → Int) (X : Fin 64 → Int)
    (mTile : Fin (16 / mc)) (mLocal : Fin mc) : Int :=
  let row : Fin 16 := ⟨mTile.val * mc + mLocal.val, by
    have h1 := mul_add_lt_of_lt mTile.isLt mLocal.isLt
    omega⟩
  finSum (64 / kc) (fun kTile =>
    finSum kc (fun kLocal =>
      let col : Fin 64 := ⟨kTile.val * kc + kLocal.val, by
        have h1 := mul_add_lt_of_lt kTile.isLt kLocal.isLt
        omega⟩
      W row col * X col))

/-- **Primary Theorem 2 (`vulkan_coopmat_mnk_tiling_bijection`):**
    Dynamic vendor cooperative-matrix shapes `(mc, kc)` (`mc ∈ {8, 16}`, `kc ∈ {8, 16, 32, 64}`)
    and column tile counts `nc` (`1 <= nc`, `nTiles * nc = nCols`):
    1. Partition `[16 x 64]` `V3LT` weight tiles bijectively into `(16 / mc) x (64 / kc)` sub-tiles
       with `0` skipped or duplicated coordinates, and partition flat `1024`-element tiles identically,
    2. Partition `[16 x nCols]` output tiles bijectively along `(nTile, nLocal) <-> col`,
    3. Compute exact integer inner products matching flat `finSum 64` row-by-row for every `(mTile, mLocal)`,
    4. Guarantee signed `32`-bit `SINT32` `coopMatMulAdd` non-overflow across every `[16 x 64]` tile
       of `8`-bit operands (`|dot| <= 64 * 255 * 255 = 4,161,600 < 2^31`). -/
theorem vulkan_coopmat_mnk_tiling_bijection :
    -- (1) Exact `[16 x 64]` `V3LT` coordinate and `1024`-element flat tile bijection
    (∀ mc kc : Nat, ValidCoopMatM mc → ValidCoopMatK kc →
      (16 / mc) * mc = 16 ∧ (64 / kc) * kc = 64 ∧
      (∀ mTile mLocal kTile kLocal : Nat,
        mTile < 16 / mc → mLocal < mc → kTile < 64 / kc → kLocal < kc →
        let row := encode2D mc mTile mLocal
        let col := encode2D kc kTile kLocal
        row < 16 ∧ col < 64 ∧ encode2D 64 row col < 1024 ∧
        decode2D mc row = (mTile, mLocal) ∧
        decode2D kc col = (kTile, kLocal) ∧
        decode2D 64 (encode2D 64 row col) = (row, col)) ∧
      (∀ flat : Nat, flat < 1024 →
        let (row, col) := decode2D 64 flat
        let (mTile, mLocal) := decode2D mc row
        let (kTile, kLocal) := decode2D kc col
        row < 16 ∧ col < 64 ∧
        mTile < 16 / mc ∧ mLocal < mc ∧ kTile < 64 / kc ∧ kLocal < kc ∧
        encode2D 64 (encode2D mc mTile mLocal) (encode2D kc kTile kLocal) = flat)) ∧
    -- (2) Exact column-tile `N_c` bijection for batched `GEMM` / `MoE`
    (∀ nTiles nc : Nat,
      (∀ nTile nLocal : Nat, nTile < nTiles → nLocal < nc →
        encode2D nc nTile nLocal < nTiles * nc ∧
        decode2D nc (encode2D nc nTile nLocal) = (nTile, nLocal)) ∧
      (∀ col : Nat, col < nTiles * nc →
        (decode2D nc col).1 < nTiles ∧ (decode2D nc col).2 < nc ∧
        encode2D nc (decode2D nc col).1 (decode2D nc col).2 = col)) ∧
    -- (3) Exact integer inner product equivalence across all `(mc, kc)` shapes
    (∀ (mc kc : Nat) (hmc : ValidCoopMatM mc) (hkc : ValidCoopMatK kc)
        (W : Fin 16 → Fin 64 → Int) (X : Fin 64 → Int)
        (mTile : Fin (16 / mc)) (mLocal : Fin mc),
      let hDiv := vulkan_coopmat_divides_v3lt mc kc hmc hkc
      let row : Fin 16 := ⟨mTile.val * mc + mLocal.val, by
        have h1 := mul_add_lt_of_lt mTile.isLt mLocal.isLt
        have _hM := hDiv.2.2.1
        omega⟩
      coopMatTileDot mc kc hDiv.2.2.1 hDiv.2.2.2 W X mTile mLocal =
        finSum 64 (fun k => W row k * X k)) ∧
    -- (4) `SINT32` non-overflow across full `K = 64` `8`-bit tile inner products
    (∀ (W : Fin 16 → Fin 64 → Int) (X : Fin 64 → Int) (row : Fin 16),
      (∀ k, (W row k).natAbs ≤ 255) →
      (∀ k, (X k).natAbs ≤ 255) →
      (finSum 64 (fun k => W row k * X k)).natAbs ≤ 4161600 ∧
      (bv32OfSigned (finSum 64 (fun k => W row k * X k))).toInt =
        finSum 64 (fun k => W row k * X k)) := by
  refine ⟨?_, encode2D_decode2D_bijection, ?_, ?_⟩
  · intro mc kc hmc hkc
    have hDiv := vulkan_coopmat_divides_v3lt mc kc hmc hkc
    have hM := encode2D_decode2D_bijection (16 / mc) mc
    have hK := encode2D_decode2D_bijection (64 / kc) kc
    have hF := encode2D_decode2D_bijection 16 64
    refine ⟨hDiv.2.2.1, hDiv.2.2.2, ?_, ?_⟩
    · intro mTile mLocal kTile kLocal hmT hmL hkT hkL
      have hr := hM.1 mTile mLocal hmT hmL
      have hc := hK.1 kTile kLocal hkT hkL
      rw [hDiv.2.2.1] at hr
      rw [hDiv.2.2.2] at hc
      have hf := hF.1 (encode2D mc mTile mLocal) (encode2D kc kTile kLocal) hr.1 hc.1
      exact ⟨hr.1, hc.1, hf.1, hr.2, hc.2, hf.2⟩
    · intro flat hflat
      have hf := hF.2 flat hflat
      have hr := hM.2 (decode2D 64 flat).1 (by rw [hDiv.2.2.1]; exact hf.1)
      have hc := hK.2 (decode2D 64 flat).2 (by rw [hDiv.2.2.2]; exact hf.2.1)
      dsimp only []
      refine ⟨hf.1, hf.2.1, hr.1, hr.2.1, hc.1, hc.2.1, ?_⟩
      rw [hr.2.2, hc.2.2, hf.2.2]
  · intro mc kc hmc hkc W X mTile mLocal
    dsimp only [coopMatTileDot]
    have hDiv := vulkan_coopmat_divides_v3lt mc kc hmc hkc
    let row : Fin 16 := ⟨mTile.val * mc + mLocal.val, by
      have h1 := mul_add_lt_of_lt mTile.isLt mLocal.isLt
      have hM := hDiv.2.2.1
      omega⟩
    have hK := hDiv.2.2.2
    have hSplit := finSum_mul_split (64 / kc) kc (fun idx : Fin ((64 / kc) * kc) =>
      W row ⟨idx.val, by omega⟩ * X ⟨idx.val, by omega⟩)
    rw [← hSplit]
    exact (finSum_cast_eq hK.symm (fun k : Fin 64 => W row k * X k)).symm
  · intro W X row hW hX
    have hBnd : (finSum 64 (fun k => W row k * X k)).natAbs ≤ 4161600 :=
      dotN_natAbs_bound 64 (W row) X 255 255 hW hX
    refine ⟨hBnd, bv32OfSigned_toInt_exact _ (by omega) (by omega)⟩

/-! ## 3. Emulated `uvec2 (lo, hi)` `64`-Bit Arithmetic & `StickyAccI64` Isomorphism -/

/-- Portable `Profile_Core13` `uvec2` representation `(lo, hi)` of a `64`-bit integer (`0` `shaderInt64`). -/
abbrev UVec2 := BitVec 32 × BitVec 32

/-- Decode `uvec2 (lo, hi)` into a `BitVec 64` (`hi * 2^32 + lo`). -/
def uvec2ToU64 (p : UVec2) : BitVec 64 :=
  BitVec.ofNat 64 (p.2.toNat * 2 ^ 32 + p.1.toNat)

/-- Encode a `BitVec 64` into `uvec2 (lo, hi)`. -/
def u64ToUVec2 (x : BitVec 64) : UVec2 :=
  (x.truncate 32, (x >>> 32).truncate 32)

/-- GLSL `uaddCarry(a.x, b.x, carry)`: exact `32`-bit carry-chain `64`-bit addition. -/
def uvec2Add (a b : UVec2) : UVec2 :=
  let sumLo := a.1 + b.1
  let carry : BitVec 32 := if a.1.toNat + b.1.toNat ≥ 2 ^ 32 then 1#32 else 0#32
  (sumLo, a.2 + b.2 + carry)

/-- GLSL `usubBorrow(a.x, b.x, borrow)`: exact `32`-bit borrow-chain `64`-bit subtraction. -/
def uvec2Sub (a b : UVec2) : UVec2 :=
  let diffLo := a.1 - b.1
  let borrow : BitVec 32 := if a.1 < b.1 then 1#32 else 0#32
  (diffLo, a.2 - b.2 - borrow)

/-- Emulated `64`-bit two's-complement negation (`0 - a`). -/
def uvec2Neg (a : UVec2) : UVec2 :=
  uvec2Sub (0#32, 0#32) a

/-- Emulated `64`-bit logical right shift `a >>> s` for `s < 64`. -/
def uvec2Shr (s : Nat) (a : UVec2) : UVec2 :=
  if s == 0 then a
  else if s < 32 then
    ((a.1 >>> s) ||| (a.2 <<< (32 - s)), a.2 >>> s)
  else if s == 32 then
    (a.2, 0#32)
  else
    (a.2 >>> (s - 32), 0#32)

/-- Emulated `64`-bit arithmetic right shift `a.sshiftRight s` for `s < 64`. -/
def uvec2Asr (s : Nat) (a : UVec2) : UVec2 :=
  let signFill : BitVec 32 := if a.2.msb then 0xFFFFFFFF#32 else 0#32
  if s == 0 then a
  else if s < 32 then
    ((a.1 >>> s) ||| (a.2 <<< (32 - s)), a.2.sshiftRight s)
  else if s == 32 then
    (a.2, signFill)
  else
    (a.2.sshiftRight (s - 32), signFill)

/-- Emulated `64`-bit unsigned right shift with sticky-OR LSB (`stickyShrNat s u`) for `s < 64`. -/
def uvec2StickyShrU64 (s : Nat) (a : UVec2) : UVec2 :=
  if s == 0 then a
  else if s < 32 then
    let maskLo : BitVec 32 := BitVec.ofNat 32 (2 ^ s - 1)
    let dropped : Bool := (a.1 &&& maskLo) != 0#32
    let shiftedLo := (a.1 >>> s) ||| (a.2 <<< (32 - s))
    (shiftedLo ||| (if dropped then 1#32 else 0#32), a.2 >>> s)
  else if s == 32 then
    let dropped : Bool := a.1 != 0#32
    (a.2 ||| (if dropped then 1#32 else 0#32), 0#32)
  else
    let k := s - 32
    let maskHi : BitVec 32 := BitVec.ofNat 32 (2 ^ k - 1)
    let dropped : Bool := a.1 != 0#32 || (a.2 &&& maskHi) != 0#32
    ((a.2 >>> k) ||| (if dropped then 1#32 else 0#32), 0#32)

/-- Emulated signed `64`-bit sticky right shift on `uvec2` (`sign-magnitude` matching `stickyShr`). -/
def uvec2StickyShrI64 (s : Nat) (a : UVec2) : UVec2 :=
  if a.2.msb then
    uvec2Neg (uvec2StickyShrU64 s (uvec2Neg a))
  else
    uvec2StickyShrU64 s a

theorem uvec2_u64_bijection :
    (∀ x : BitVec 64, uvec2ToU64 (u64ToUVec2 x) = x) ∧
    (∀ p : UVec2, u64ToUVec2 (uvec2ToU64 p) = p) := by
  constructor
  · intro x
    unfold uvec2ToU64 u64ToUVec2
    apply BitVec.eq_of_toNat_eq
    have hxLt : x.toNat < 2 ^ 64 := x.isLt
    have hLo : (x.truncate 32).toNat = x.toNat % 2 ^ 32 := BitVec.toNat_setWidth 32 x
    have hHi : ((x >>> 32).truncate 32).toNat = x.toNat / 2 ^ 32 := by
      rw [BitVec.toNat_setWidth 32 (x >>> 32), BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
      have hDivLt : x.toNat / 2 ^ 32 < 2 ^ 32 := by omega
      exact Nat.mod_eq_of_lt hDivLt
    rw [BitVec.toNat_ofNat, hLo, hHi]
    have hDecomp : x.toNat / 2 ^ 32 * 2 ^ 32 + x.toNat % 2 ^ 32 = x.toNat := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod x.toNat (2 ^ 32)
    rw [hDecomp, Nat.mod_eq_of_lt hxLt]
  · intro p
    rcases p with ⟨lo, hi⟩
    unfold uvec2ToU64 u64ToUVec2
    have hLoLt : lo.toNat < 2 ^ 32 := lo.isLt
    have hHiLt : hi.toNat < 2 ^ 32 := hi.isLt
    have hSumLt : hi.toNat * 2 ^ 32 + lo.toNat < 2 ^ 64 := by omega
    apply Prod.ext
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hSumLt]
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hLoLt]
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt hSumLt, Nat.shiftRight_eq_div_pow]
      have hDiv : (hi.toNat * 2 ^ 32 + lo.toNat) / 2 ^ 32 = hi.toNat := by
        rw [Nat.mul_comm, Nat.mul_add_div (by decide), Nat.div_eq_of_lt hLoLt, Nat.add_zero]
      rw [hDiv, Nat.mod_eq_of_lt hHiLt]

theorem uvec2ToU64_toNat (p : UVec2) :
    (uvec2ToU64 p).toNat = p.2.toNat * 2 ^ 32 + p.1.toNat := by
  unfold uvec2ToU64
  have hLo := p.1.isLt
  have hHi := p.2.isLt
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]

theorem uvec2Add_eq_u64 (a b : UVec2) :
    uvec2ToU64 (uvec2Add a b) = uvec2ToU64 a + uvec2ToU64 b := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_add, uvec2ToU64_toNat, uvec2ToU64_toNat]
  unfold uvec2Add
  dsimp only []
  have ha1 := a.1.isLt; have ha2 := a.2.isLt; have hb1 := b.1.isLt; have hb2 := b.2.isLt
  rw [BitVec.toNat_add, BitVec.toNat_add, BitVec.toNat_add]
  by_cases hC : a.1.toNat + b.1.toNat ≥ 2 ^ 32
  · simp only [hC, ↓reduceIte, show (1#32 : BitVec 32).toNat = 1 by decide]
    have hLoMod : (a.1.toNat + b.1.toNat) % 2 ^ 32 = a.1.toNat + b.1.toNat - 2 ^ 32 := by omega
    rw [hLoMod]
    have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    omega
  · simp only [hC, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide, Nat.add_zero]
    have hLoMod : (a.1.toNat + b.1.toNat) % 2 ^ 32 = a.1.toNat + b.1.toNat := Nat.mod_eq_of_lt (by omega)
    rw [hLoMod]
    have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    omega

theorem uvec2Sub_eq_u64 (a b : UVec2) :
    uvec2ToU64 (uvec2Sub a b) = uvec2ToU64 a - uvec2ToU64 b := by
  apply BitVec.eq_of_toNat_eq
  rw [uvec2ToU64_toNat, BitVec.toNat_sub, uvec2ToU64_toNat, uvec2ToU64_toNat]
  unfold uvec2Sub
  dsimp only []
  have ha1 := a.1.isLt; have ha2 := a.2.isLt; have hb1 := b.1.isLt; have hb2 := b.2.isLt
  rw [BitVec.toNat_sub, BitVec.toNat_sub, BitVec.toNat_sub]
  by_cases hB : a.1 < b.1
  · have hBLt : a.1.toNat < b.1.toNat := BitVec.lt_def.mp hB
    simp only [hB, ↓reduceIte, show (1#32 : BitVec 32).toNat = 1 by decide]
    have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    omega
  · have hBGe : b.1.toNat ≤ a.1.toNat := by
      have := mt BitVec.lt_def.mpr hB; omega
    simp only [hB, ↓reduceIte, show (0#32 : BitVec 32).toNat = 0 by decide]
    have hPow64 : (2 ^ 64 : Nat) = 2 ^ 32 * 2 ^ 32 := by decide
    omega

theorem uvec2Neg_eq_u64 (a : UVec2) :
    uvec2ToU64 (uvec2Neg a) = -(uvec2ToU64 a) := by
  unfold uvec2Neg
  rw [uvec2Sub_eq_u64]
  have hZero : uvec2ToU64 (0#32, 0#32) = 0#64 := by decide
  rw [hZero, BitVec.zero_sub]

theorem uvec2Shr_eq_u64 (s : Nat) (hs : s < 64) (a : UVec2) :
    uvec2ToU64 (uvec2Shr s a) = (uvec2ToU64 a) >>> s := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ushiftRight, uvec2ToU64_toNat, Nat.shiftRight_eq_div_pow]
  have ha1 := a.1.isLt; have ha2 := a.2.isLt
  unfold uvec2Shr
  by_cases hs0 : s = 0
  · subst hs0
    simp only [beq_self_eq_true, ↓reduceIte, uvec2ToU64_toNat, Nat.pow_zero, Nat.div_one]
  · have hbs0 : (s == 0) = false := beq_false_of_ne hs0
    simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
    by_cases hs32 : s < 32
    · simp only [hs32, ↓reduceIte, uvec2ToU64_toNat]
      have hPow32 : 2 ^ 32 = 2 ^ s * 2 ^ (32 - s) := by
        rw [← Nat.pow_add]; congr 1; omega
      have hLoDivLt : a.1.toNat / 2 ^ s < 2 ^ (32 - s) := by
        rw [hPow32] at ha1; exact Nat.div_lt_of_lt_mul ha1
      have hOrComm : ∀ x y : Nat, (x ||| y) = (y ||| x) := by
        intro x y; apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
      have hLoShift : ((a.1 >>> s) ||| (a.2 <<< (32 - s))).toNat =
          (a.2.toNat % 2 ^ s) * 2 ^ (32 - s) + a.1.toNat / 2 ^ s := by
        rw [BitVec.toNat_or, BitVec.toNat_ushiftRight, BitVec.toNat_shiftLeft,
            Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
        have hModMul : (a.2.toNat * 2 ^ (32 - s)) % 2 ^ 32 = (a.2.toNat % 2 ^ s) * 2 ^ (32 - s) := by
          have hDecomp : a.2.toNat = a.2.toNat / 2 ^ s * 2 ^ s + a.2.toNat % 2 ^ s := by
            rw [Nat.mul_comm]; exact (Nat.div_add_mod _ _).symm
          conv => lhs; rw [hDecomp]
          rw [Nat.add_mul, Nat.mul_assoc, ← hPow32, Nat.add_comm, Nat.add_mul_mod_self_right]
          have hLt : (a.2.toNat % 2 ^ s) * 2 ^ (32 - s) < 2 ^ 32 := by
            rw [hPow32]
            exact Nat.mul_lt_mul_of_pos_right (Nat.mod_lt _ (Nat.two_pow_pos s)) (Nat.two_pow_pos (32 - s))
          exact Nat.mod_eq_of_lt hLt
        rw [hModMul, hOrComm]
        have hSh := shiftLeft_or_eq_mul_add (a.2.toNat % 2 ^ s) (a.1.toNat / 2 ^ s) (32 - s) hLoDivLt
        rw [Nat.shiftLeft_eq] at hSh
        exact hSh
      rw [hLoShift, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
      have hDecomp : a.2.toNat * 2 ^ 32 + a.1.toNat =
          ((a.2.toNat / 2 ^ s) * 2 ^ 32 + ((a.2.toNat % 2 ^ s) * 2 ^ (32 - s) + a.1.toNat / 2 ^ s)) * 2 ^ s +
            a.1.toNat % 2 ^ s := by
        have hHiD := Nat.div_add_mod a.2.toNat (2 ^ s)
        have hLoD := Nat.div_add_mod a.1.toNat (2 ^ s)
        have hExpand :
            ((a.2.toNat / 2 ^ s) * 2 ^ 32 + ((a.2.toNat % 2 ^ s) * 2 ^ (32 - s) + a.1.toNat / 2 ^ s)) * 2 ^ s =
            (2 ^ s * (a.2.toNat / 2 ^ s) + a.2.toNat % 2 ^ s) * 2 ^ 32 + 2 ^ s * (a.1.toNat / 2 ^ s) := by
          rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
          have t1 : (a.2.toNat / 2 ^ s * 2 ^ 32) * 2 ^ s = (2 ^ s * (a.2.toNat / 2 ^ s)) * 2 ^ 32 := by
            rw [Nat.mul_assoc, Nat.mul_comm (2 ^ 32), ← Nat.mul_assoc, Nat.mul_comm _ (2 ^ s)]
          have t2 : ((a.2.toNat % 2 ^ s) * 2 ^ (32 - s)) * 2 ^ s = (a.2.toNat % 2 ^ s) * 2 ^ 32 := by
            rw [Nat.mul_assoc, Nat.mul_comm (2 ^ (32 - s)), ← hPow32]
          have t3 : (a.1.toNat / 2 ^ s) * 2 ^ s = 2 ^ s * (a.1.toNat / 2 ^ s) := Nat.mul_comm _ _
          rw [t1, t2, t3, Nat.add_assoc]
        rw [hExpand, hHiD, Nat.add_assoc, hLoD]
      have hRemLt : a.1.toNat % 2 ^ s < 2 ^ s := Nat.mod_lt _ (Nat.two_pow_pos s)
      rw [hDecomp, Nat.mul_comm _ (2 ^ s), Nat.mul_add_div (Nat.two_pow_pos s),
          Nat.div_eq_of_lt hRemLt, Nat.add_zero]
    · simp only [hs32, ↓reduceIte]
      by_cases hsEq : s = 32
      · subst hsEq
        simp only [beq_self_eq_true, ↓reduceIte, uvec2ToU64_toNat,
                   show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.zero_add]
        rw [Nat.mul_comm a.2.toNat (2 ^ 32), Nat.mul_add_div (by decide), Nat.div_eq_of_lt ha1, Nat.add_zero]
      · have hbsEq : (s == 32) = false := beq_false_of_ne hsEq
        simp only [hbsEq, Bool.false_eq_true, ↓reduceIte, uvec2ToU64_toNat,
                   show (0#32 : BitVec 32).toNat = 0 by decide, Nat.zero_mul, Nat.zero_add,
                   BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
        have hPowSplit : 2 ^ s = 2 ^ 32 * 2 ^ (s - 32) := by
          rw [← Nat.pow_add]; congr 1; omega
        rw [hPowSplit, ← Nat.div_div_eq_div_mul, Nat.mul_comm a.2.toNat (2 ^ 32),
            Nat.mul_add_div (by decide), Nat.div_eq_of_lt ha1, Nat.add_zero]

private theorem bv_getLsbD_of_ge {w : Nat} (x : BitVec w) {i : Nat} (h : w ≤ i) :
    x.getLsbD i = false := by
  rw [BitVec.getLsbD]
  exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by omega) h))

theorem uvec2Asr_eq_u64 (s : Nat) (hs : s < 64) (a : UVec2) :
    uvec2ToU64 (uvec2Asr s a) = (uvec2ToU64 a).sshiftRight s := by
  have hMsbEq : (uvec2ToU64 a).msb = a.2.msb := by
    rw [BitVec.msb_eq_decide, BitVec.msb_eq_decide, uvec2ToU64_toNat]
    have ha1 := a.1.isLt; have ha2 := a.2.isLt
    have hP63 : (2 ^ 63 : Nat) = 2 ^ 31 * 2 ^ 32 := by decide
    have hIff : (2 ^ 63 ≤ a.2.toNat * 2 ^ 32 + a.1.toNat) ↔ (2 ^ 31 ≤ a.2.toNat) := by omega
    simp [hIff]
  by_cases hNeg : a.2.msb = false
  · have hU64Msb : (uvec2ToU64 a).msb = false := by rw [hMsbEq, hNeg]
    have hSsr : (uvec2ToU64 a).sshiftRight s = (uvec2ToU64 a) >>> s := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      rw [BitVec.getLsbD_sshiftRight, BitVec.getLsbD_ushiftRight]
      have hNotGe : ¬(64 ≤ i) := by omega
      by_cases hsi : s + i < 64
      · simp [hNotGe, hsi]
      · have hOut : (uvec2ToU64 a).getLsbD (s + i) = false := bv_getLsbD_of_ge _ (by omega)
        simp [hNotGe, hsi, hU64Msb, hOut]
    rw [hSsr, ← uvec2Shr_eq_u64 s hs a]
    unfold uvec2Asr uvec2Shr
    simp only [hNeg, Bool.false_eq_true, ↓reduceIte]
    have hHiSsr : ∀ k, a.2.sshiftRight k = a.2 >>> k := by
      intro k
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      rw [BitVec.getLsbD_sshiftRight, BitVec.getLsbD_ushiftRight]
      have hNotGe : ¬(32 ≤ i) := by omega
      by_cases hki : k + i < 32
      · simp [hNotGe, hki]
      · have hOut : a.2.getLsbD (k + i) = false := bv_getLsbD_of_ge _ (by omega)
        simp [hNotGe, hki, hNeg, hOut]
    by_cases hs0 : s = 0
    · subst hs0; rfl
    · have hbs0 : (s == 0) = false := beq_false_of_ne hs0
      simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
      by_cases hs32 : s < 32
      · simp only [hs32, ↓reduceIte, hHiSsr]
      · simp only [hs32, ↓reduceIte]
        by_cases hsEq : s = 32
        · subst hsEq; rfl
        · have hbsEq : (s == 32) = false := beq_false_of_ne hsEq
          simp only [hbsEq, Bool.false_eq_true, ↓reduceIte, hHiSsr]
  · have hNegTrue : a.2.msb = true := by cases h : a.2.msb <;> simp_all
    have hU64Msb : (uvec2ToU64 a).msb = true := by rw [hMsbEq, hNegTrue]
    have hBitU64 : ∀ (p : UVec2) (j : Nat), j < 64 →
        (uvec2ToU64 p).getLsbD j = if j < 32 then p.1.getLsbD j else p.2.getLsbD (j - 32) := by
      intro p j hj
      rw [BitVec.getLsbD_eq_getElem hj, BitVec.getElem_eq_testBit_toNat, uvec2ToU64_toNat]
      have hp1 := p.1.isLt
      have hOrEq : p.2.toNat * 2 ^ 32 + p.1.toNat = (p.2.toNat <<< 32) ||| p.1.toNat :=
        (shiftLeft_or_eq_mul_add p.2.toNat p.1.toNat 32 hp1).symm
      rw [hOrEq, Nat.testBit_or, Nat.testBit_shiftLeft]
      by_cases hj32 : j < 32
      · simp only [hj32, ↓reduceIte, show ¬(32 ≤ j) by omega, decide_false, Bool.false_and, Bool.false_or]
        rw [BitVec.getLsbD_eq_getElem hj32, BitVec.getElem_eq_testBit_toNat]
      · simp only [hj32, ↓reduceIte, show 32 ≤ j by omega, decide_true, Bool.true_and]
        have hp1False : p.1.toNat.testBit j = false := by
          have hPow : 2 ^ 32 ≤ 2 ^ j := Nat.pow_le_pow_right (by omega) (by omega)
          exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hp1 hPow)
        rw [hp1False, Bool.or_false, BitVec.getLsbD_eq_getElem (by omega), BitVec.getElem_eq_testBit_toNat]
    apply BitVec.eq_of_getLsbD_eq
    intro i hi
    have hNotGe64 : ¬(64 ≤ i) := by omega
    rw [hBitU64 _ i hi, BitVec.getLsbD_sshiftRight]
    unfold uvec2Asr
    simp only [hNegTrue, ↓reduceIte, hNotGe64, decide_false, Bool.not_false, Bool.true_and]
    by_cases hs0 : s = 0
    · subst hs0
      simp only [beq_self_eq_true, ↓reduceIte, Nat.zero_add, hi, hBitU64 a i hi]
    · have hbs0 : (s == 0) = false := beq_false_of_ne hs0
      simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
      by_cases hs32 : s < 32
      · simp only [hs32, ↓reduceIte]
        by_cases hi32 : i < 32
        · simp only [hi32, ↓reduceIte, BitVec.getLsbD_or, BitVec.getLsbD_ushiftRight,
                     BitVec.getLsbD_shiftLeft, show s + i < 64 by omega,
                     hBitU64 a (s + i) (by omega)]
          by_cases hsi : s + i < 32
          · have hNotGe : ¬(32 - s ≤ i) := by omega
            simp [hsi, hNotGe]
          · have hNotLt : ¬(i < 32 - s) := by omega
            have hSubEq : i - (32 - s) = s + i - 32 := by omega
            have hOut : a.1.getLsbD (s + i) = false := bv_getLsbD_of_ge a.1 (by omega)
            simp [hsi, hNotLt, hSubEq, hOut]
        · have hNotGe32 : ¬(32 ≤ i - 32) := by omega
          simp only [hi32, ↓reduceIte, BitVec.getLsbD_sshiftRight, hNotGe32, decide_false,
                     Bool.not_false, Bool.true_and]
          by_cases hsi64 : s + i < 64
          · have hNotLt32 : ¬(s + i < 32) := by omega
            have hSub : s + (i - 32) = s + i - 32 := by omega
            have hSubLt : s + i - 32 < 32 := by omega
            simp only [hsi64, ↓reduceIte, hNotLt32, hBitU64 a (s + i) hsi64, hSub, hSubLt]
          · have hNotLt32 : ¬(s + (i - 32) < 32) := by omega
            simp only [hsi64, ↓reduceIte, hNotLt32, hNegTrue, hU64Msb]
      · simp only [hs32, ↓reduceIte]
        by_cases hsEq : s = 32
        · subst hsEq
          simp only [beq_self_eq_true, ↓reduceIte]
          by_cases hi32 : i < 32
          · have hLt64 : 32 + i < 64 := by omega
            have hNot32 : ¬(32 + i < 32) := by omega
            have hSub : 32 + i - 32 = i := by omega
            simp only [hi32, ↓reduceIte, hLt64, hNot32, hBitU64 a (32 + i) hLt64, hSub]
          · have hNot64 : ¬(32 + i < 64) := by omega
            simp only [hi32, ↓reduceIte, hNot64, hU64Msb]
            rw [BitVec.getLsbD_eq_getElem (by omega), BitVec.getElem_eq_testBit_toNat,
                show (0xFFFFFFFF#32 : BitVec 32).toNat = 2 ^ 32 - 1 by decide,
                Nat.testBit_two_pow_sub_one]
            exact decide_eq_true (by omega)
        · have hbsEq : (s == 32) = false := beq_false_of_ne hsEq
          simp only [hbsEq, Bool.false_eq_true, ↓reduceIte]
          by_cases hi32 : i < 32
          · have hNotGe32 : ¬(32 ≤ i) := by omega
            simp only [hi32, ↓reduceIte, BitVec.getLsbD_sshiftRight, hNotGe32, decide_false,
                       Bool.not_false, Bool.true_and]
            by_cases hsi64 : s + i < 64
            · have hNot32 : ¬(s + i < 32) := by omega
              have hSub : s - 32 + i = s + i - 32 := by omega
              have hSubLt : s + i - 32 < 32 := by omega
              simp only [hsi64, ↓reduceIte, hNot32, hBitU64 a (s + i) hsi64, hSub, hSubLt]
            · have hNot32 : ¬(s - 32 + i < 32) := by omega
              simp only [hsi64, ↓reduceIte, hNot32, hNegTrue, hU64Msb]
          · have hNot64 : ¬(s + i < 64) := by omega
            simp only [hi32, ↓reduceIte, hNot64, hU64Msb]
            rw [BitVec.getLsbD_eq_getElem (by omega), BitVec.getElem_eq_testBit_toNat,
                show (0xFFFFFFFF#32 : BitVec 32).toNat = 2 ^ 32 - 1 by decide,
                Nat.testBit_two_pow_sub_one]
            exact decide_eq_true (by omega)

theorem uvec2StickyShrU64_exact (s : Nat) (hs : s < 64) (a : UVec2) :
    (uvec2ToU64 (uvec2StickyShrU64 s a)).toNat = stickyShrNat s (uvec2ToU64 a).toNat := by
  have hVal := uvec2ToU64_toNat a
  have ha1 := a.1.isLt; have ha2 := a.2.isLt
  have hShrEq := uvec2Shr_eq_u64 s hs a
  have hShrNat : (uvec2ToU64 (uvec2Shr s a)).toNat = (uvec2ToU64 a).toNat >>> s := by
    rw [hShrEq, BitVec.toNat_ushiftRight]
  have hOrBit0 : ∀ (p : UVec2) (d : Bool),
      (uvec2ToU64 (p.1 ||| (if d then 1#32 else 0#32), p.2)).toNat =
        (uvec2ToU64 p).toNat ||| (if d then 1 else 0) := by
    intro p d
    rw [uvec2ToU64_toNat, uvec2ToU64_toNat]
    dsimp only []
    cases d
    · simp
    · simp only [↓reduceIte, BitVec.toNat_or, show (1#32 : BitVec 32).toNat = 1 by decide]
      have hOrLt : p.1.toNat ||| 1 < 2 ^ 32 := by
        have hp1 := p.1.isLt
        rw [nat_or_one_eq]
        by_cases hE : p.1.toNat % 2 = 0
        · simp [hE]; omega
        · simp [hE]; omega
      have hOr1 := shiftLeft_or_eq_mul_add p.2.toNat (p.1.toNat ||| 1) 32 hOrLt
      have hOr0 := shiftLeft_or_eq_mul_add p.2.toNat p.1.toNat 32 p.1.isLt
      rw [← hOr1, ← hOr0]
      apply Nat.eq_of_testBit_eq
      intro i
      simp [Nat.testBit_or, Bool.or_assoc]
  unfold stickyShrNat
  rw [Nat.and_two_pow_sub_one_eq_mod]
  unfold uvec2StickyShrU64
  by_cases hs0 : s = 0
  · subst hs0
    simp only [beq_self_eq_true, ↓reduceIte, Nat.pow_zero, Nat.mod_one, Nat.shiftRight_zero]
    simp
  · have hbs0 : (s == 0) = false := beq_false_of_ne hs0
    simp only [hbs0, Bool.false_eq_true, ↓reduceIte]
    by_cases hs32 : s < 32
    · simp only [hs32, ↓reduceIte]
      have hDropEq : ((a.1 &&& BitVec.ofNat 32 (2 ^ s - 1)) != 0#32) =
          !((uvec2ToU64 a).toNat % 2 ^ s == 0) := by
        have hPow32 : 2 ^ 32 = 2 ^ s * 2 ^ (32 - s) := by
          rw [← Nat.pow_add]; congr 1; omega
        have hMod : (uvec2ToU64 a).toNat % 2 ^ s = a.1.toNat % 2 ^ s := by
          rw [hVal, hPow32, Nat.mul_comm (2 ^ s), ← Nat.mul_assoc, Nat.add_comm, Nat.add_mul_mod_self_right]
        have hMaskLt : 2 ^ s - 1 < 2 ^ 32 := by
          have : 2 ^ s < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hs32
          omega
        have hAndNat : (a.1 &&& BitVec.ofNat 32 (2 ^ s - 1)).toNat = a.1.toNat % 2 ^ s := by
          rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hMaskLt, Nat.and_two_pow_sub_one_eq_mod]
        rw [hMod]
        by_cases hZ : a.1.toNat % 2 ^ s = 0
        · have hBvZ : a.1 &&& BitVec.ofNat 32 (2 ^ s - 1) = 0#32 :=
            BitVec.eq_of_toNat_eq (by rw [hAndNat, hZ]; decide)
          simp [hBvZ, hZ]
        · have hBvNe : a.1 &&& BitVec.ofNat 32 (2 ^ s - 1) ≠ 0#32 := fun hEq =>
            hZ (by have := congrArg BitVec.toNat hEq; rw [hAndNat] at this; exact this)
          have hb1 : ((a.1 &&& BitVec.ofNat 32 (2 ^ s - 1)) == 0#32) = false := beq_false_of_ne hBvNe
          have hb2 : (a.1.toNat % 2 ^ s == 0) = false := beq_false_of_ne hZ
          simp [bne, hb1, hb2]
      have hShrUnfold : uvec2Shr s a = ((a.1 >>> s) ||| (a.2 <<< (32 - s)), a.2 >>> s) := by
        unfold uvec2Shr; simp [hbs0, hs32]
      rw [hOrBit0 ((a.1 >>> s) ||| (a.2 <<< (32 - s)), a.2 >>> s), ← hShrUnfold, hShrNat, hDropEq]
      cases ((uvec2ToU64 a).toNat % 2 ^ s == 0) <;> simp
    · simp only [hs32, ↓reduceIte]
      by_cases hsEq : s = 32
      · subst hsEq
        simp only [beq_self_eq_true, ↓reduceIte]
        have hMod32 : (uvec2ToU64 a).toNat % 2 ^ 32 = a.1.toNat := by
          rw [hVal, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ha1]
        have hDropEq : (a.1 != 0#32) = !((uvec2ToU64 a).toNat % 2 ^ 32 == 0) := by
          rw [hMod32]
          by_cases hZ : a.1.toNat = 0
          · have hBvZ : a.1 = 0#32 := BitVec.eq_of_toNat_eq (by rw [hZ]; decide)
            simp [hBvZ]
          · have hBvNe : a.1 ≠ 0#32 := fun hEq => hZ (by rw [hEq]; decide)
            simp [bne, beq_false_of_ne hBvNe, beq_false_of_ne hZ]
        have hShrUnfold : uvec2Shr 32 a = (a.2, 0#32) := by unfold uvec2Shr; simp
        rw [hOrBit0 (a.2, 0#32), ← hShrUnfold, hShrNat, hDropEq]
        cases ((uvec2ToU64 a).toNat % 2 ^ 32 == 0) <;> simp
      · have hbsEq : (s == 32) = false := beq_false_of_ne hsEq
        simp only [hbsEq, Bool.false_eq_true, ↓reduceIte]
        let k := s - 32
        have hkLt : k < 32 := by omega
        have hPowSplit : 2 ^ s = 2 ^ 32 * 2 ^ k := by
          rw [← Nat.pow_add]; congr 1; omega
        have hModS : (uvec2ToU64 a).toNat % 2 ^ s = (a.2.toNat % 2 ^ k) * 2 ^ 32 + a.1.toNat := by
          rw [hVal, hPowSplit]
          have hDecomp : a.2.toNat = a.2.toNat / 2 ^ k * 2 ^ k + a.2.toNat % 2 ^ k := by
            rw [Nat.mul_comm]; exact (Nat.div_add_mod _ _).symm
          conv => lhs; rw [hDecomp]
          rw [Nat.add_mul, Nat.mul_assoc, Nat.mul_comm (2 ^ k) (2 ^ 32), Nat.add_assoc,
              Nat.add_comm ((a.2.toNat / 2 ^ k) * _), Nat.add_mul_mod_self_right]
          have hLt : (a.2.toNat % 2 ^ k) * 2 ^ 32 + a.1.toNat < 2 ^ 32 * 2 ^ k := by
            have h1 := mul_add_lt_of_lt (Nat.mod_lt a.2.toNat (Nat.two_pow_pos k)) ha1
            rw [Nat.mul_comm (2 ^ 32) (2 ^ k)]
            exact h1
          exact Nat.mod_eq_of_lt hLt
        have hMaskLt : 2 ^ k - 1 < 2 ^ 32 := by
          have : 2 ^ k < 2 ^ 32 := Nat.pow_lt_pow_right (by omega) hkLt
          omega
        have hAndHi : (a.2 &&& BitVec.ofNat 32 (2 ^ k - 1)).toNat = a.2.toNat % 2 ^ k := by
          rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hMaskLt, Nat.and_two_pow_sub_one_eq_mod]
        have hDropEq : (a.1 != 0#32 || (a.2 &&& BitVec.ofNat 32 (2 ^ k - 1)) != 0#32) =
            !((uvec2ToU64 a).toNat % 2 ^ s == 0) := by
          rw [hModS]
          by_cases hZ : a.1.toNat = 0 ∧ a.2.toNat % 2 ^ k = 0
          · have h1 : a.1 = 0#32 := BitVec.eq_of_toNat_eq (by rw [hZ.1]; decide)
            have h2 : a.2 &&& BitVec.ofNat 32 (2 ^ k - 1) = 0#32 :=
              BitVec.eq_of_toNat_eq (by rw [hAndHi, hZ.2]; decide)
            simp [h1, h2, hZ.2]
          · have hSumNe : (a.2.toNat % 2 ^ k) * 2 ^ 32 + a.1.toNat ≠ 0 := by omega
            have hOrTrue : (a.1 != 0#32 || (a.2 &&& BitVec.ofNat 32 (2 ^ k - 1)) != 0#32) = true := by
              by_cases h1 : a.1.toNat = 0
              · have h2 : a.2.toNat % 2 ^ k ≠ 0 := fun h => hZ ⟨h1, h⟩
                have hBv2 : a.2 &&& BitVec.ofNat 32 (2 ^ k - 1) ≠ 0#32 := fun hEq =>
                  h2 (by have := congrArg BitVec.toNat hEq; rw [hAndHi] at this; exact this)
                simp [bne, beq_false_of_ne hBv2]
              · have hBv1 : a.1 ≠ 0#32 := fun hEq => h1 (by rw [hEq]; decide)
                simp [bne, beq_false_of_ne hBv1]
            rw [hOrTrue, beq_false_of_ne hSumNe]
            rfl
        have hShrUnfold : uvec2Shr s a = (a.2 >>> k, 0#32) := by
          unfold uvec2Shr; simp [hbs0, hs32, hbsEq, k]
        rw [hOrBit0 (a.2 >>> k, 0#32), ← hShrUnfold, hShrNat, hDropEq]
        cases ((uvec2ToU64 a).toNat % 2 ^ s == 0) <;> simp

theorem uvec2StickyShrI64_exact (s : Nat) (hs : s < 64) (y : Int) (hy : y.natAbs < i64WindowLimit) :
    (uvec2ToU64 (uvec2StickyShrI64 s (u64ToUVec2 (bv64OfSigned y)))).toInt = stickyShr s y := by
  have hyBound : -9223372036854775808 ≤ y ∧ y ≤ 9223372036854775807 := by
    unfold i64WindowLimit at hy; omega
  have hBvToInt : (bv64OfSigned y).toInt = y := bv64OfSigned_toInt_exact y hyBound.1 hyBound.2
  have hMsb : (u64ToUVec2 (bv64OfSigned y)).2.msb = decide (y < 0) := by
    have h64 : (uvec2ToU64 (u64ToUVec2 (bv64OfSigned y))).msb = (bv64OfSigned y).msb := by
      rw [uvec2_u64_bijection.1]
    have hMsb2 : (uvec2ToU64 (u64ToUVec2 (bv64OfSigned y))).msb = (u64ToUVec2 (bv64OfSigned y)).2.msb := by
      rw [BitVec.msb_eq_decide, BitVec.msb_eq_decide, uvec2ToU64_toNat]
      have ha1 := (u64ToUVec2 (bv64OfSigned y)).1.isLt
      have ha2 := (u64ToUVec2 (bv64OfSigned y)).2.isLt
      have hIff : (2 ^ 63 ≤ (u64ToUVec2 (bv64OfSigned y)).2.toNat * 2 ^ 32 + (u64ToUVec2 (bv64OfSigned y)).1.toNat) ↔
          (2 ^ 31 ≤ (u64ToUVec2 (bv64OfSigned y)).2.toNat) := by omega
      simp [hIff]
    rw [← hMsb2, h64, BitVec.msb_eq_toInt, hBvToInt]
  have hNonNegToNat : ∀ z : Int, 0 ≤ z → z < 2 ^ 63 → (bv64OfSigned z).toNat = z.natAbs := by
    intro z hz0 hzLt
    have hToInt := bv64OfSigned_toInt_exact z (by omega) (by omega)
    have hEq := BitVec.toInt_eq_toNat_cond (bv64OfSigned z)
    have hLt64 := (bv64OfSigned z).isLt
    by_cases hHalf : 2 * (bv64OfSigned z).toNat < 2 ^ 64
    · simp only [hHalf, ↓reduceIte] at hEq
      omega
    · simp only [hHalf, ↓reduceIte] at hEq
      omega
  unfold uvec2StickyShrI64
  rw [hMsb]
  by_cases hyNeg : y < 0
  · simp only [hyNeg, decide_true, ↓reduceIte]
    have hNegBv : uvec2ToU64 (uvec2Neg (u64ToUVec2 (bv64OfSigned y))) = bv64OfSigned (-y) := by
      rw [uvec2Neg_eq_u64, uvec2_u64_bijection.1]
      apply BitVec.eq_of_toInt_eq
      rw [bv64OfSigned_toInt_exact (-y) (by unfold i64WindowLimit at hy; omega) (by unfold i64WindowLimit at hy; omega)]
      rw [BitVec.toInt_neg, hBvToInt]
      have hMod : (-y).bmod (2 ^ 64) = -y := by
        rw [Int.bmod_eq_of_le_mul_two] <;> (unfold i64WindowLimit at hy; omega)
      exact hMod
    have hPosNat : (bv64OfSigned (-y)).toNat = y.natAbs := by
      have h1 := hNonNegToNat (-y) (by omega) (by unfold i64WindowLimit at hy; omega)
      rw [Int.natAbs_neg] at h1
      exact h1
    have hResNat : (uvec2ToU64 (uvec2StickyShrU64 s (uvec2Neg (u64ToUVec2 (bv64OfSigned y))))).toNat =
        stickyShrNat s y.natAbs := by
      rw [uvec2StickyShrU64_exact s hs, hNegBv, hPosNat]
    have hShrBound : (stickyShr s (y.natAbs : Int)).natAbs < i64WindowLimit := by
      have hWiden : (y.natAbs : Int).natAbs < 2 ^ (62 + s) := by
        unfold i64WindowLimit at hy
        exact Nat.lt_of_lt_of_le hy (Nat.pow_le_pow_right (by omega) (by omega))
      exact stickyShr_window_bound 62 s (by omega) (y.natAbs : Int) hWiden
    have hShrNatLt : stickyShrNat s y.natAbs < 2 ^ 62 := by
      have hEq := stickyShrNat_eq_stickyShr s y.natAbs
      unfold i64WindowLimit at hShrBound
      omega
    rw [uvec2Neg_eq_u64, BitVec.toInt_neg]
    have hInnerToInt :
        (uvec2ToU64 (uvec2StickyShrU64 s (uvec2Neg (u64ToUVec2 (bv64OfSigned y))))).toInt =
          (stickyShrNat s y.natAbs : Int) := by
      rw [BitVec.toInt_eq_toNat_cond, hResNat]
      have hHalf : 2 * stickyShrNat s y.natAbs < 2 ^ 64 := by omega
      simp only [hHalf, ↓reduceIte]
    rw [hInnerToInt]
    have hMod : (-((stickyShrNat s y.natAbs : Int))).bmod (2 ^ 64) = -((stickyShrNat s y.natAbs : Int)) := by
      rw [Int.bmod_eq_of_le_mul_two] <;> omega
    rw [hMod, stickyShrNat_eq_stickyShr s y.natAbs]
    have hyEq : (y.natAbs : Int) = -y := by omega
    rw [hyEq, stickyShr_neg, Int.neg_neg]
  · simp only [hyNeg, decide_false, Bool.false_eq_true, ↓reduceIte]
    have hResNat : (uvec2ToU64 (uvec2StickyShrU64 s (u64ToUVec2 (bv64OfSigned y)))).toNat =
        stickyShrNat s y.natAbs := by
      rw [uvec2StickyShrU64_exact s hs, uvec2_u64_bijection.1,
          hNonNegToNat y (by omega) (by unfold i64WindowLimit at hy; omega)]
    have hShrBound : (stickyShr s (y.natAbs : Int)).natAbs < i64WindowLimit := by
      have hWiden : (y.natAbs : Int).natAbs < 2 ^ (62 + s) := by
        unfold i64WindowLimit at hy
        exact Nat.lt_of_lt_of_le hy (Nat.pow_le_pow_right (by omega) (by omega))
      exact stickyShr_window_bound 62 s (by omega) (y.natAbs : Int) hWiden
    have hShrNatLt : stickyShrNat s y.natAbs < 2 ^ 62 := by
      have hEq := stickyShrNat_eq_stickyShr s y.natAbs
      unfold i64WindowLimit at hShrBound
      omega
    rw [BitVec.toInt_eq_toNat_cond, hResNat]
    have hHalf : 2 * stickyShrNat s y.natAbs < 2 ^ 64 := by omega
    simp only [hHalf, ↓reduceIte]
    rw [stickyShrNat_eq_stickyShr s y.natAbs]
    have hyEq : (y.natAbs : Int) = y := by omega
    rw [hyEq]

/-- **Primary Theorem 3 (`vulkan_uvec2_emulated_i64_sticky_exact`):**
    Complete bit-for-bit isomorphism between `Profile_Core13` emulated `uvec2 (lo, hi)` `64`-bit
    arithmetic (GLSL `uaddCarry`/`usubBorrow`/`>>>`/`sshiftRight`/sticky shift, `0` `shaderInt64`)
    and native `BitVec 64` / `Int64` `StickyAccI64`:
    1. Exact bijection `uvec2 <-> BitVec 64`,
    2. Exact homomorphisms for `uvec2Add`, `uvec2Sub`, `uvec2Neg`, `uvec2Shr`, and `uvec2Asr`,
    3. Exact signed `62`-bit addition/subtraction (`0` overflow for `|x|, |y| < 2^62`),
    4. Exact unsigned `uvec2StickyShrU64 == stickyShrNat` and signed `uvec2StickyShrI64 == stickyShr`
       preserving `rneGridIndex` single-step RNE equivalence (`sticky_i64_dtype_matched_rne_exact`). -/
theorem vulkan_uvec2_emulated_i64_sticky_exact :
    -- (1) Exact bijection `uvec2 <-> BitVec 64`
    ((∀ x : BitVec 64, uvec2ToU64 (u64ToUVec2 x) = x) ∧
     (∀ p : UVec2, u64ToUVec2 (uvec2ToU64 p) = p)) ∧
    -- (2) Exact carry/borrow/shift homomorphisms
    ((∀ a b : UVec2, uvec2ToU64 (uvec2Add a b) = uvec2ToU64 a + uvec2ToU64 b) ∧
     (∀ a b : UVec2, uvec2ToU64 (uvec2Sub a b) = uvec2ToU64 a - uvec2ToU64 b) ∧
     (∀ a : UVec2, uvec2ToU64 (uvec2Neg a) = -(uvec2ToU64 a)) ∧
     (∀ s : Nat, s < 64 → ∀ a : UVec2, uvec2ToU64 (uvec2Shr s a) = (uvec2ToU64 a) >>> s) ∧
     (∀ s : Nat, s < 64 → ∀ a : UVec2, uvec2ToU64 (uvec2Asr s a) = (uvec2ToU64 a).sshiftRight s)) ∧
    -- (3) Exact `62`-bit signed addition & subtraction without overflow
    (∀ x y : Int, x.natAbs < i64WindowLimit → y.natAbs < i64WindowLimit →
      (uvec2ToU64 (uvec2Add (u64ToUVec2 (bv64OfSigned x)) (u64ToUVec2 (bv64OfSigned y)))).toInt = x + y ∧
      (uvec2ToU64 (uvec2Sub (u64ToUVec2 (bv64OfSigned x)) (u64ToUVec2 (bv64OfSigned y)))).toInt = x - y) ∧
    -- (4) Exact unsigned/signed sticky right shift & `rneGridIndex` single-step RNE equivalence
    ((∀ s : Nat, s < 64 → ∀ a : UVec2,
        (uvec2ToU64 (uvec2StickyShrU64 s a)).toNat = stickyShrNat s (uvec2ToU64 a).toNat) ∧
     (∀ s : Nat, s < 64 → ∀ y : Int, y.natAbs < i64WindowLimit →
        (uvec2ToU64 (uvec2StickyShrI64 s (u64ToUVec2 (bv64OfSigned y)))).toInt = stickyShr s y ∧
        (∀ K : Int, 0 < K →
          rneGridIndex (2 * K) (uvec2ToU64 (uvec2StickyShrI64 s (u64ToUVec2 (bv64OfSigned y)))).toInt =
            rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) y))) := by
  refine ⟨uvec2_u64_bijection,
          ⟨uvec2Add_eq_u64, uvec2Sub_eq_u64, uvec2Neg_eq_u64, uvec2Shr_eq_u64, uvec2Asr_eq_u64⟩,
          ?_, ⟨uvec2StickyShrU64_exact, ?_⟩⟩
  · intro x y hx hy
    unfold i64WindowLimit at hx hy
    rw [uvec2Add_eq_u64, uvec2Sub_eq_u64, uvec2_u64_bijection.1, uvec2_u64_bijection.1]
    have hxEq : (bv64OfSigned x).toInt = x := bv64OfSigned_toInt_exact x (by omega) (by omega)
    have hyEq : (bv64OfSigned y).toInt = y := bv64OfSigned_toInt_exact y (by omega) (by omega)
    have hAB := bv64_add_sub_of_result_bounds (bv64OfSigned x) (bv64OfSigned y)
    rw [hxEq, hyEq] at hAB
    exact ⟨hAB.1 (by omega) (by omega), hAB.2 (by omega) (by omega)⟩
  · intro s hs y hy
    have hEq := uvec2StickyShrI64_exact s hs y hy
    refine ⟨hEq, ?_⟩
    intro K hK
    rw [hEq]
    exact (rneGridIndex_stickyShr_exact K hK s y).symm

/-! ## 4. SPIR-V `OpSDot` / `OpSUDot` / `OpUDot` Equivalence to RDNA 4 `V_DOT` & `WMMA` -/

/-- Exact SPIR-V `OpSDot` (`true, true`) / `OpSUDot` (`true, false`) / `OpUDot` (`false, false`)
    packed `4x8`-bit integer dot product (`GL_EXT_integer_dot_product` `dotPacked4x8EXT`) over `Int`. -/
def spirvDotPacked4x8Int (aSigned bSigned : Bool) (a b : BitVec 32) (acc : Int) : Int :=
  acc + finSum 4 (fun j => unpackByteSigned aSigned a j * unpackByteSigned bSigned b j)

/-- Modulo-`2^32` SPIR-V `OpSDot`/`OpSUDot`/`OpUDot` (`PackedVectorFormat4x8Bit`) over `BitVec 32`. -/
def spirvDotPacked4x8Bv32 (aSigned bSigned : Bool) (a b acc : BitVec 32) : BitVec 32 :=
  acc + bv32OfSigned (finSum 4 (fun j => unpackByteSigned aSigned a j * unpackByteSigned bSigned b j))

/-- Chain `4` SPIR-V `OpSDot`/`OpSUDot`/`OpUDot` calls across a `16`-element row slice (`Int`). -/
def spirvDot16RowInt (aSigned bSigned : Bool) (w x : Fin 16 → Int) : Int :=
  let step (q : Fin 4) (acc : Int) : Int :=
    let va := pack4BytesToU32
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 0, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 1, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 2, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 3, by omega⟩))
    let vb := pack4BytesToU32
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 0, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 1, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 2, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 3, by omega⟩))
    spirvDotPacked4x8Int aSigned bSigned va vb acc
  step 3 (step 2 (step 1 (step 0 0)))

/-- Chain `4` SPIR-V `OpSDot`/`OpSUDot`/`OpUDot` calls across a `16`-element row slice (`BitVec 32`). -/
def spirvDot16RowBv32 (aSigned bSigned : Bool) (w x : Fin 16 → Int) : BitVec 32 :=
  let step (q : Fin 4) (acc : BitVec 32) : BitVec 32 :=
    let va := pack4BytesToU32
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 0, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 1, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 2, by omega⟩))
      (encodeByteSigned aSigned (w ⟨q.val * 4 + 3, by omega⟩))
    let vb := pack4BytesToU32
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 0, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 1, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 2, by omega⟩))
      (encodeByteSigned bSigned (x ⟨q.val * 4 + 3, by omega⟩))
    spirvDotPacked4x8Bv32 aSigned bSigned va vb acc
  step 3 (step 2 (step 1 (step 0 0#32)))

/-- **Primary Theorem 4 (`vulkan_opsdot_eq_vdot4_exact`):**
    1. SPIR-V `OpSDot`/`OpSUDot`/`OpUDot` (`spirvDotPacked4x8Int` & `spirvDotPacked4x8Bv32`)
       is definitionally and extensionally identical to RDNA 4 `v_dot4_i32_iu8` (`sudot4Int` &
       `sudot4Bv32`) across all `4` `(aSigned, bSigned)` modes,
    2. Chaining `4` `OpSDot`/`OpSUDot`/`OpUDot` calls over any `16`-element `V3LT` row slice
       equals `finSum 16 (w_k * x_k)`, equals RDNA 4 `vdot4K16MergedInt`/`vdot4K16MergedBv32`,
       and equals `16x16` `WMMA` column `0` (`wmma16x16Int W X row 0`) in both `Int` and `BitVec 32`
       with zero `i32` overflow,
    3. Full `K = 64` `V3LT` slices (`<= 4,161,600 < 2^31`), fixed-scale `W8A8 INT8 x INT8` up to
       `K = 131,071` (`<= 2,147,467,264 < 2^31`), and `INT4 x INT8` up to `K = 2,097,151`
       (`<= 2,147,482,624 < 2^31`) stay strictly inside signed `BitVec 32` without overflow. -/
theorem vulkan_opsdot_eq_vdot4_exact :
    -- (1) Single-instruction identity: SPIR-V `OpSDot`/`OpSUDot`/`OpUDot` == RDNA 4 `v_dot4_i32_iu8`
    ((∀ aSigned bSigned a b acc,
        spirvDotPacked4x8Int aSigned bSigned a b acc = sudot4Int aSigned a bSigned b acc) ∧
     (∀ aSigned bSigned a b acc,
        spirvDotPacked4x8Bv32 aSigned bSigned a b acc = sudot4Bv32 aSigned a bSigned b acc)) ∧
    -- (2) `16`-element slice: SPIR-V `OpSDot` chain == RDNA 4 `V_DOT` == `WMMA` column `0` (`Int` & `BitVec 32`)
    (∀ (aSigned bSigned : Bool) (W X : Fin 16 → Fin 16 → Int),
      (∀ r k, if aSigned then -128 ≤ W r k ∧ W r k ≤ 127 else 0 ≤ W r k ∧ W r k ≤ 255) →
      (∀ k, if bSigned then -128 ≤ X k 0 ∧ X k 0 ≤ 127 else 0 ≤ X k 0 ∧ X k 0 ≤ 255) →
      (∀ k c, c ≠ 0 → X k c = 0) →
      ∀ row : Fin 16,
        spirvDot16RowInt aSigned bSigned (W row) (fun k => X k 0) = wmma16x16Int W X row 0 ∧
        spirvDot16RowInt aSigned bSigned (W row) (fun k => X k 0) =
          vdot4K16MergedInt aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) ∧
        spirvDot16RowBv32 aSigned bSigned (W row) (fun k => X k 0) =
          vdot4K16MergedBv32 aSigned bSigned W (fun k => X k 0) (wave32Lane 0 row) ∧
        (spirvDot16RowBv32 aSigned bSigned (W row) (fun k => X k 0)).toInt =
          wmma16x16Int W X row 0) ∧
    -- (3) Exact `BitVec 32` non-overflow bounds for `V3LT` `K=64`, `W8A8 INT8`, and `INT4 x INT8`
    (64 * 255 * 255 < 2 ^ 31 ∧
     131071 * 128 * 128 < 2 ^ 31 ∧
     2097151 * 8 * 128 < 2 ^ 31) := by
  refine ⟨⟨fun _ _ _ _ _ => rfl, fun _ _ _ _ _ => rfl⟩, ?_, by decide⟩
  intro aSigned bSigned W X hW hX hXRest row
  have hRdna := rdna4_wave32_vdot_permlanex16_eq_wmma_col0_exact.2.1 aSigned bSigned W X hW hX hXRest row
  have hQuad : ∀ q : Fin 4,
      let va := pack4BytesToU32
        (encodeByteSigned aSigned (W row ⟨q.val * 4 + 0, by omega⟩))
        (encodeByteSigned aSigned (W row ⟨q.val * 4 + 1, by omega⟩))
        (encodeByteSigned aSigned (W row ⟨q.val * 4 + 2, by omega⟩))
        (encodeByteSigned aSigned (W row ⟨q.val * 4 + 3, by omega⟩))
      let vb := pack4BytesToU32
        (encodeByteSigned bSigned (X ⟨q.val * 4 + 0, by omega⟩ 0))
        (encodeByteSigned bSigned (X ⟨q.val * 4 + 1, by omega⟩ 0))
        (encodeByteSigned bSigned (X ⟨q.val * 4 + 2, by omega⟩ 0))
        (encodeByteSigned bSigned (X ⟨q.val * 4 + 3, by omega⟩ 0))
      finSum 4 (fun j => unpackByteSigned aSigned va j * unpackByteSigned bSigned vb j) =
        finSum 4 (fun j => W row ⟨q.val * 4 + j.val, by omega⟩ * X ⟨q.val * 4 + j.val, by omega⟩ 0) := by
    intro q
    dsimp only []
    have hWq := unpackByteSigned_pack4 aSigned
      (W row ⟨q.val * 4 + 0, by omega⟩) (W row ⟨q.val * 4 + 1, by omega⟩)
      (W row ⟨q.val * 4 + 2, by omega⟩) (W row ⟨q.val * 4 + 3, by omega⟩)
      (hW row _) (hW row _) (hW row _) (hW row _)
    have hXq := unpackByteSigned_pack4 bSigned
      (X ⟨q.val * 4 + 0, by omega⟩ 0) (X ⟨q.val * 4 + 1, by omega⟩ 0)
      (X ⟨q.val * 4 + 2, by omega⟩ 0) (X ⟨q.val * 4 + 3, by omega⟩ 0)
      (hX _) (hX _) (hX _) (hX _)
    dsimp only [] at hWq hXq
    simp only [finSum]
    have hw0 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = W row ⟨q.val * 4 + 0, by omega⟩ := hWq.1
    have hw1 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = W row ⟨q.val * 4 + 1, by omega⟩ := hWq.2.1
    have hw2 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = W row ⟨q.val * 4 + 2, by omega⟩ := hWq.2.2.1
    have hw3 : unpackByteSigned aSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = W row ⟨q.val * 4 + 3, by omega⟩ := hWq.2.2.2
    have hx0 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨0, by decide⟩ = X ⟨q.val * 4 + 0, by omega⟩ 0 := hXq.1
    have hx1 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨1, by decide⟩ = X ⟨q.val * 4 + 1, by omega⟩ 0 := hXq.2.1
    have hx2 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨2, by decide⟩ = X ⟨q.val * 4 + 2, by omega⟩ 0 := hXq.2.2.1
    have hx3 : unpackByteSigned bSigned (pack4BytesToU32 _ _ _ _) ⟨3, by decide⟩ = X ⟨q.val * 4 + 3, by omega⟩ 0 := hXq.2.2.2
    rw [hw0, hw1, hw2, hw3, hx0, hx1, hx2, hx3]
  have hIntEq : spirvDot16RowInt aSigned bSigned (W row) (fun k => X k 0) = wmma16x16Int W X row 0 := by
    unfold spirvDot16RowInt spirvDotPacked4x8Int wmma16x16Int dotN
    dsimp only []
    rw [hQuad 0, hQuad 1, hQuad 2, hQuad 3]
    have hSplit := finSum_mul_split 4 4 (fun idx : Fin (4 * 4) => W row idx * X idx 0)
    change 0 + _ + _ + _ + _ = finSum 16 (fun k => W row k * X k 0)
    rw [show finSum 16 (fun k => W row k * X k 0) = finSum (4 * 4) (fun k => W row k * X k 0) by rfl, hSplit]
    simp only [finSum]
    rfl
  have hBvEq : spirvDot16RowBv32 aSigned bSigned (W row) (fun k => X k 0) =
      bv32OfSigned (wmma16x16Int W X row 0) := by
    rw [← hIntEq]
    unfold spirvDot16RowBv32 spirvDot16RowInt spirvDotPacked4x8Bv32 spirvDotPacked4x8Int
    dsimp only []
    have hZero : (0#32 : BitVec 32) = bv32OfSigned 0 := rfl
    rw [hZero, ← bv32OfSigned_add, ← bv32OfSigned_add, ← bv32OfSigned_add, ← bv32OfSigned_add]
  refine ⟨hIntEq, hIntEq.trans hRdna.1.symm, hBvEq.trans hRdna.2.1.symm, ?_⟩
  rw [hBvEq, ← hRdna.2.1]
  exact hRdna.2.2.1

/-! ## 5. GLSL `umulExtended` Branchless `divmod` & Grouped `Conv3d`/`2d`/`1d` Bridge -/

/-- Exact GLSL `umulExtended(x, y, msb, lsb)` specification returning `(msb, lsb) : BitVec 32 × BitVec 32`. -/
def glslUmulExtended (x y : BitVec 32) : BitVec 32 × BitVec 32 :=
  let prod64 : BitVec 64 := x.zeroExtend 64 * y.zeroExtend 64
  ((prod64 >>> 32).truncate 32, prod64.truncate 32)

/-- GLSL `conv3d_im2col_{b16,b32}.comp` branchless one-step reciprocal `divmod` via `umulExtended`. -/
def vulkanUmulExtendedDivmod (x d : BitVec 32) : BitVec 32 × BitVec 32 :=
  let recipM := bv32DivmodRecipCoeff d
  let (q0, _lo) := glslUmulExtended x recipM
  let r0 := x - q0 * d
  let adj : BitVec 32 := if d ≤ r0 then 1#32 else 0#32
  (q0 + adj, r0 - adj * d)

theorem glslUmulExtended_spec (x y : BitVec 32) :
    (glslUmulExtended x y).1 = bv32MulHi x y ∧
    (glslUmulExtended x y).1.toNat * 2 ^ 32 + (glslUmulExtended x y).2.toNat = x.toNat * y.toNat := by
  refine ⟨rfl, ?_⟩
  unfold glslUmulExtended
  dsimp only []
  have hxLt := x.isLt; have hyLt := y.isLt
  have hProdLt : x.toNat * y.toNat < 2 ^ 64 := by
    have hLe : x.toNat * y.toNat ≤ (2 ^ 32 - 1) * (2 ^ 32 - 1) :=
      Nat.mul_le_mul (by omega) (by omega)
    have hCap : (2 ^ 32 - 1) * (2 ^ 32 - 1) < 2 ^ 64 := by decide
    omega
  have hx64 : (x.zeroExtend 64).toNat = x.toNat := BitVec.toNat_setWidth_of_le (by omega)
  have hy64 : (y.zeroExtend 64).toNat = y.toNat := BitVec.toNat_setWidth_of_le (by omega)
  have hProdToNat : (x.zeroExtend 64 * y.zeroExtend 64).toNat = x.toNat * y.toNat := by
    rw [BitVec.toNat_mul, hx64, hy64, Nat.mod_eq_of_lt hProdLt]
  have hMsb : (((x.zeroExtend 64 * y.zeroExtend 64) >>> 32).truncate 32).toNat =
      (x.toNat * y.toNat) / 2 ^ 32 := by
    rw [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, hProdToNat, Nat.shiftRight_eq_div_pow]
    have hDivLt : (x.toNat * y.toNat) / 2 ^ 32 < 2 ^ 32 := by omega
    exact Nat.mod_eq_of_lt hDivLt
  have hLsb : ((x.zeroExtend 64 * y.zeroExtend 64).truncate 32).toNat =
      (x.toNat * y.toNat) % 2 ^ 32 := by
    rw [BitVec.toNat_setWidth, hProdToNat]
  rw [hMsb, hLsb, Nat.mul_comm ((x.toNat * y.toNat) / 2 ^ 32) (2 ^ 32)]
  exact Nat.div_add_mod (x.toNat * y.toNat) (2 ^ 32)

/-- **Primary Theorem 5 (`vulkan_umulextended_divmod_exact`):**
    1. GLSL `umulExtended(x, y, msb, lsb)` equals `bv32MulHi x y` on `msb` and satisfies exact
       `64`-bit product decomposition `msb * 2^32 + lsb = x * y`,
    2. `vulkanUmulExtendedDivmod x d` (using `recip_m = min(2^32 / d, 2^32 - 1)` and branchless
       `adj = uint(r0 >= d)`) computes exact `(x / d, x % d)` with zero `64`-bit or `32`-bit
       overflow/underflow for all `x, d : BitVec 32` with `1#32 <= d`,
    3. Bridges directly to `decode4D` `divmod` chains and grouped `Conv3d`/`Conv2d`/`Conv1d`
       `im2col + GEMM + NHWC -> NCHW` exact equivalence (`conv3d_im2col_gemm_transpose_exact_equivalence`). -/
theorem vulkan_umulextended_divmod_exact :
    -- (1) Exact GLSL `umulExtended` specification
    (∀ x y : BitVec 32,
      (glslUmulExtended x y).1 = bv32MulHi x y ∧
      (glslUmulExtended x y).1.toNat * 2 ^ 32 + (glslUmulExtended x y).2.toNat = x.toNat * y.toNat) ∧
    -- (2) Exact branchless `umulExtended` reciprocal `divmod` over all `x < 2^32`, `1 <= d < 2^32`
    (∀ x d : BitVec 32, 1#32 ≤ d →
      let recipM := bv32DivmodRecipCoeff d
      let (q0, _lo) := glslUmulExtended x recipM
      let r0 := x - q0 * d
      q0.toNat * d.toNat ≤ x.toNat ∧
      r0.toNat < 2 * d.toNat ∧
      vulkanUmulExtendedDivmod x d = (x / d, x % d) ∧
      (vulkanUmulExtendedDivmod x d).1.toNat = x.toNat / d.toNat ∧
      (vulkanUmulExtendedDivmod x d).2.toNat = x.toNat % d.toNat) ∧
    -- (3) Direct grouped `Conv3d`/`Conv2d`/`Conv1d` `im2col + GEMM + NHWC -> NCHW` equivalence
    (∀ (cfg : Conv3dShape) (x w5d : Nat → Nat → Nat → Nat → Nat → Int)
        (b cOut s : Nat),
      s < cfg.sOut →
      conv3dDirectInt cfg x w5d b cOut s = nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s ∧
      conv3dDirectInt cfg x w5d b cOut s =
        conv3dDirectOrdered cfg 0 (· * ·) (List.foldl (· + ·) 0) x w5d b cOut s ∧
      nhwcToNchw cfg (im2colGemmNhwcInt cfg x w5d) b cOut s =
        nhwcToNchw cfg (im2colGemmNhwcOrdered cfg 0 (· * ·) (List.foldl (· + ·) 0) x w5d) b cOut s) := by
  refine ⟨glslUmulExtended_spec, ?_, fun cfg => conv3d_im2col_gemm_transpose_exact_equivalence cfg⟩
  intro x d hd
  have hBv := bv32_divmod_mul_hi_one_step_exact x d hd
  dsimp only [] at hBv ⊢
  have hEqStep : vulkanUmulExtendedDivmod x d = bv32DivmodStep x d := by
    unfold vulkanUmulExtendedDivmod bv32DivmodStep
    change (bv32MulHi x (bv32DivmodRecipCoeff d) +
              (if d ≤ x - bv32MulHi x (bv32DivmodRecipCoeff d) * d then 1#32 else 0#32),
            (x - bv32MulHi x (bv32DivmodRecipCoeff d) * d) -
              (if d ≤ x - bv32MulHi x (bv32DivmodRecipCoeff d) * d then 1#32 else 0#32) * d) =
           (if d ≤ x - bv32MulHi x (bv32DivmodRecipCoeff d) * d then
              (bv32MulHi x (bv32DivmodRecipCoeff d) + 1#32,
               (x - bv32MulHi x (bv32DivmodRecipCoeff d) * d) - d)
            else
              (bv32MulHi x (bv32DivmodRecipCoeff d),
               x - bv32MulHi x (bv32DivmodRecipCoeff d) * d))
    by_cases hCmp : d ≤ x - bv32MulHi x (bv32DivmodRecipCoeff d) * d
    · simp only [hCmp, ↓reduceIte, BitVec.one_mul]
    · simp only [hCmp, ↓reduceIte, BitVec.zero_mul, BitVec.add_zero, BitVec.sub_zero]
  rw [hEqStep]
  exact ⟨hBv.2.1, hBv.2.2.1, hBv.2.2.2.1, hBv.2.2.2.2.2.1, hBv.2.2.2.2.2.2⟩

/-! ## 6. Reusable `VkCommandBuffer` Graph Self-Resetting Atomic Counter Induction -/

/-- State of a Vulkan reusable `VkCommandBuffer` dispatch with `wg_done_counter` (`counter`),
    an auxiliary atomic output/bucket counter (`auxCounter`, e.g., `Pass-2` `n_surv_out` or
    `MoE` bucket offset), partial-visibility flags (`partialsWritten`), and cumulative replays. -/
structure VkReusableGraphState (G : Nat) where
  counter : Nat
  auxCounter : Nat
  winnerFires : Nat
  partialsWritten : Fin G → Bool

/-- Single workgroup acquire-release arrival (`atomicAdd` + `memoryBarrierBuffer()`) inside
    a reusable `VkCommandBuffer` dispatch; only the unique `G`-th arriving workgroup performs
    final reduction/compaction and resets both `counter := 0` and `auxCounter := 0`. -/
def vkGraphWgArrive (G : Nat) (st : VkReusableGraphState G) (wg : Fin G) (auxInc : Nat) :
    VkReusableGraphState G × (Nat × Bool) :=
  let written' : Fin G → Bool := fun i => if i = wg then true else st.partialsWritten i
  let done := st.counter + 1
  let aux' := st.auxCounter + auxInc
  if done == G then
    ({ counter := 0, auxCounter := 0, winnerFires := st.winnerFires + 1, partialsWritten := written' },
     (done, true))
  else
    ({ counter := done, auxCounter := aux', winnerFires := st.winnerFires, partialsWritten := written' },
     (done, false))

/-- Execute the first `k` workgroup arrivals of one reusable `VkCommandBuffer` replay. -/
def vkGraphReplayPrefix (G : Nat) (perm : Fin G → Fin G) (auxIncs : Fin G → Nat)
    (initCtr initAux initWins : Nat) : Nat → VkReusableGraphState G × List (Nat × Bool)
  | 0 =>
    ({ counter := initCtr, auxCounter := initAux, winnerFires := initWins,
       partialsWritten := fun _ => false }, [])
  | k + 1 =>
    let (stPrev, logPrev) := vkGraphReplayPrefix G perm auxIncs initCtr initAux initWins k
    if hk : k < G then
      let wg := perm ⟨k, hk⟩
      let (stNext, ev) := vkGraphWgArrive G stPrev wg (auxIncs wg)
      (stNext, logPrev ++ [ev])
    else
      (stPrev, logPrev)

/-- Execute a single complete `G`-workgroup replay of a reusable `VkCommandBuffer` (`0` `vkCmdFillBuffer`). -/
def vkGraphSingleReplay (G : Nat) (perm : Fin G → Fin G) (auxIncs : Fin G → Nat)
    (initCtr initAux initWins : Nat) : VkReusableGraphState G × List (Nat × Bool) :=
  vkGraphReplayPrefix G perm auxIncs initCtr initAux initWins G

/-- Execute `R` consecutive reusable `VkCommandBuffer` replays carrying `(counter, auxCounter, winnerFires)`
    directly from replay `r` into replay `r + 1` with `0` `vkCmdFillBuffer` clears between submissions. -/
def vkGraphSequentialReplays (G : Nat) (perms : Nat → (Fin G → Fin G))
    (auxIncs : Nat → (Fin G → Nat)) : Nat → Nat × Nat × Nat
  | 0 => (0, 0, 0)
  | r + 1 =>
    let (ctr, aux, wins) := vkGraphSequentialReplays G perms auxIncs r
    let (stEnd, _) := vkGraphSingleReplay G (perms r) (auxIncs r) ctr aux wins
    (stEnd.counter, stEnd.auxCounter, stEnd.winnerFires)

private theorem vkGraphWgArrive_partialsWritten (G : Nat) (st : VkReusableGraphState G)
    (wg : Fin G) (auxInc : Nat) (w : Fin G) :
    (vkGraphWgArrive G st wg auxInc).1.partialsWritten w =
      if w = wg then true else st.partialsWritten w := by
  unfold vkGraphWgArrive
  dsimp only []
  cases (st.counter + 1 == G) <;> rfl

theorem vkGraphReplayPrefix_invariant (G : Nat) (hG : 1 ≤ G)
    (perm permInv : Fin G → Fin G) (hSurj : ∀ x, perm (permInv x) = x)
    (auxIncs : Fin G → Nat) (initWins : Nat) (k : Nat) (hk : k ≤ G) :
    let (st, log) := vkGraphReplayPrefix G perm auxIncs 0 0 initWins k
    (k < G → st.counter = k ∧ st.winnerFires = initWins) ∧
    (k = G → st.counter = 0 ∧ st.auxCounter = 0 ∧ st.winnerFires = initWins + 1 ∧
      ∀ w : Fin G, st.partialsWritten w = true) ∧
    log.length = k ∧
    (∀ idx : Nat, idx < k → listGetOr (0, false) log idx = (idx + 1, decide (idx + 1 = G))) ∧
    (∀ w : Fin G, st.partialsWritten w = true ↔ ∃ m : Fin G, m.val < k ∧ perm m = w) := by
  induction k with
  | zero =>
    unfold vkGraphReplayPrefix
    refine ⟨fun _ => ⟨rfl, rfl⟩, fun hEq => False.elim (by omega), rfl,
            fun idx hIdx => False.elim (by omega), ?_⟩
    intro w
    constructor
    · intro hF; cases hF
    · rintro ⟨m, hm, _⟩; omega
  | succ k' ih =>
    have hk'Lt : k' < G := by omega
    have hPrev := ih (by omega)
    unfold vkGraphReplayPrefix
    simp only [hk'Lt, ↓reduceDIte]
    let prev := vkGraphReplayPrefix G perm auxIncs 0 0 initWins k'
    let stPrev := prev.1
    let logPrev := prev.2
    have hPreState : stPrev.counter = k' ∧ stPrev.winnerFires = initWins := hPrev.1 hk'Lt
    have hLogLenPre : logPrev.length = k' := hPrev.2.2.1
    have hLogGet : ∀ idx, idx < k' → listGetOr (0, false) logPrev idx = (idx + 1, decide (idx + 1 = G)) :=
      hPrev.2.2.2.1
    have hWrittenPre : ∀ w : Fin G, stPrev.partialsWritten w = true ↔ ∃ m : Fin G, m.val < k' ∧ perm m = w :=
      hPrev.2.2.2.2
    have hWrittenNext : ∀ w : Fin G,
        (vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩) (auxIncs (perm ⟨k', hk'Lt⟩))).1.partialsWritten w = true ↔
          ∃ m : Fin G, m.val < k' + 1 ∧ perm m = w := by
      intro w
      rw [vkGraphWgArrive_partialsWritten]
      by_cases hEqW : w = perm ⟨k', hk'Lt⟩
      · subst hEqW
        simp only [↓reduceIte, true_iff]
        exact ⟨⟨k', hk'Lt⟩, Nat.lt_succ_self k', rfl⟩
      · simp only [hEqW, ↓reduceIte, hWrittenPre w]
        constructor
        · rintro ⟨m, hm, hpm⟩
          exact ⟨m, Nat.lt_succ_of_lt hm, hpm⟩
        · rintro ⟨m, hm, hpm⟩
          by_cases hmk : m.val = k'
          · have hmEq : m = ⟨k', hk'Lt⟩ := Fin.ext hmk
            rw [hmEq] at hpm
            exact False.elim (hEqW hpm.symm)
          · exact ⟨m, by omega, hpm⟩
    have hLogNextLen : (logPrev ++ [(vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩)
        (auxIncs (perm ⟨k', hk'Lt⟩))).2]).length = k' + 1 := by
      simp [hLogLenPre]
    have hLogNextGet : ∀ idx : Nat, idx < k' + 1 →
        listGetOr (0, false) (logPrev ++ [(vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩)
          (auxIncs (perm ⟨k', hk'Lt⟩))).2]) idx = (idx + 1, decide (idx + 1 = G)) := by
      intro idx hIdx
      by_cases hLast : idx = k'
      · subst hLast
        have hAt := listGetOr_append_singleton_at (0, false) logPrev
          (vkGraphWgArrive G stPrev (perm ⟨idx, hk'Lt⟩) (auxIncs (perm ⟨idx, hk'Lt⟩))).2
        rw [hLogLenPre] at hAt
        rw [hAt]
        unfold vkGraphWgArrive
        dsimp only []
        rw [hPreState.1]
        by_cases hWin : idx + 1 = G
        · simp [hWin]
        · simp [hWin]
      · have hLt : idx < logPrev.length := by rw [hLogLenPre]; omega
        rw [listGetOr_append_left (0, false) logPrev _ idx hLt]
        exact hLogGet idx (by omega)
    refine ⟨?_, ?_, hLogNextLen, hLogNextGet, hWrittenNext⟩
    · intro hkNextLt
      unfold vkGraphWgArrive
      dsimp only []
      rw [hPreState.1, hPreState.2]
      have hNe : k' + 1 ≠ G := by omega
      simp only [beq_false_of_ne hNe, Bool.false_eq_true, ↓reduceIte]
      exact ⟨trivial, trivial⟩
    · intro hkNextEq
      have hEqB : (stPrev.counter + 1 == G) = true := beq_iff_eq.mpr (by rw [hPreState.1]; omega)
      have hAllW : ∀ w : Fin G,
          (vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩) (auxIncs (perm ⟨k', hk'Lt⟩))).1.partialsWritten w = true := by
        intro w
        exact (hWrittenNext w).mpr ⟨permInv w, by omega, hSurj w⟩
      refine ⟨?_, ?_, ?_, hAllW⟩
      · change (vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩) (auxIncs (perm ⟨k', hk'Lt⟩))).1.counter = 0
        unfold vkGraphWgArrive; dsimp only []; simp only [hEqB, ↓reduceIte]
      · change (vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩) (auxIncs (perm ⟨k', hk'Lt⟩))).1.auxCounter = 0
        unfold vkGraphWgArrive; dsimp only []; simp only [hEqB, ↓reduceIte]
      · change (vkGraphWgArrive G stPrev (perm ⟨k', hk'Lt⟩) (auxIncs (perm ⟨k', hk'Lt⟩))).1.winnerFires = initWins + 1
        unfold vkGraphWgArrive; dsimp only []; simp only [hEqB, ↓reduceIte, hPreState.2]

/-- **Primary Theorem 6 (`vulkan_reusable_cmdbuf_counter_reset_exact`):**
    Inductive verification over `R >= 1` (and `R = 0`) sequential reusable `VkCommandBuffer`
    graph replays for any `G >= 1`, arbitrary per-replay arrival permutations `(perms, permInvs)`,
    and arbitrary per-workgroup auxiliary counter increments `auxIncs` (`Pass-2` `n_surv_out`
    or `MoE` bucket counters), plus direct composition with `moe_stage_bf16_rne_and_self_resetting_counter_exact`:
    1. Across every replay `r < R`, arrivals `0 .. G - 2` observe `done < G` and `isWinner = false`,
    2. The unique `G`-th arriving workgroup sees all `G` partials written, fires exclusively once,
       and resets both `counter = 0` and `auxCounter = 0` (`0` `vkCmdFillBuffer` needed),
    3. After `R` consecutive graph replays (`R >= 1`), `vkGraphSequentialReplays` terminates with
       `(counter, auxCounter, winnerFires) = (0, 0, R)`, and any bank of `E` independent `MoE`
       counters maintains `(0, 0, R)` simultaneously across all `e < E`. -/
theorem vulkan_reusable_cmdbuf_counter_reset_exact :
    -- (1) Single-replay & `R`-replay induction with both `wg_done_counter` and `auxCounter` reset
    (∀ (G : Nat), 1 ≤ G → ∀ (R : Nat)
        (perms permInvs : Nat → (Fin G → Fin G))
        (auxIncs : Nat → (Fin G → Nat)),
      (∀ r x, perms r (permInvs r x) = x) →
      (∀ r,
        let (stEnd, log) := vkGraphSingleReplay G (perms r) (auxIncs r) 0 0 0
        stEnd.counter = 0 ∧
        stEnd.auxCounter = 0 ∧
        stEnd.winnerFires = 1 ∧
        (∀ w : Fin G, stEnd.partialsWritten w = true) ∧
        log.length = G ∧
        (∀ idx : Nat, idx + 1 < G → listGetOr (0, false) log idx = (idx + 1, false)) ∧
        listGetOr (0, false) log (G - 1) = (G, true)) ∧
      vkGraphSequentialReplays G perms auxIncs R = (0, 0, R) ∧
      runSequentialReplays G perms R = (0, R)) ∧
    -- (2) Multi-counter `E`-expert `MoE` bank invariance across `R >= 1` reusable command-buffer replays
    (∀ (E G : Nat), 1 ≤ G → ∀ (R : Nat), 1 ≤ R →
        ∀ (perms permInvs : Fin E → Nat → (Fin G → Fin G))
          (auxIncs : Fin E → Nat → (Fin G → Nat)),
      (∀ e r x, perms e r (permInvs e r x) = x) →
      ∀ e : Fin E,
        vkGraphSequentialReplays G (perms e) (auxIncs e) R = (0, 0, R)) := by
  have hMain : ∀ (G : Nat), 1 ≤ G → ∀ (R : Nat)
      (perms permInvs : Nat → (Fin G → Fin G))
      (auxIncs : Nat → (Fin G → Nat)),
      (∀ r x, perms r (permInvs r x) = x) →
      (∀ r,
        let (stEnd, log) := vkGraphSingleReplay G (perms r) (auxIncs r) 0 0 0
        stEnd.counter = 0 ∧
        stEnd.auxCounter = 0 ∧
        stEnd.winnerFires = 1 ∧
        (∀ w : Fin G, stEnd.partialsWritten w = true) ∧
        log.length = G ∧
        (∀ idx : Nat, idx + 1 < G → listGetOr (0, false) log idx = (idx + 1, false)) ∧
        listGetOr (0, false) log (G - 1) = (G, true)) ∧
      vkGraphSequentialReplays G perms auxIncs R = (0, 0, R) ∧
      runSequentialReplays G perms R = (0, R) := by
    intro G hG R perms permInvs auxIncs hSurj
    refine ⟨?_, ?_, (moe_stage_bf16_rne_and_self_resetting_counter_exact.2.2 G hG R perms permInvs hSurj).2⟩
    · intro r
      have hInv := vkGraphReplayPrefix_invariant G hG (perms r) (permInvs r) (hSurj r) (auxIncs r) 0 G (Nat.le_refl G)
      dsimp only [vkGraphSingleReplay] at hInv ⊢
      refine ⟨(hInv.2.1 rfl).1, (hInv.2.1 rfl).2.1, (hInv.2.1 rfl).2.2.1, (hInv.2.1 rfl).2.2.2,
              hInv.2.2.1, ?_, ?_⟩
      · intro idx hIdx
        have hAt := hInv.2.2.2.1 idx (by omega)
        have hNe : idx + 1 ≠ G := by omega
        simp only [hNe, decide_false] at hAt
        exact hAt
      · have hAt := hInv.2.2.2.1 (G - 1) (by omega)
        have hEq : G - 1 + 1 = G := by omega
        simp only [hEq, decide_true] at hAt
        exact hAt
    · induction R with
      | zero => rfl
      | succ r ih =>
        unfold vkGraphSequentialReplays
        rw [ih]
        dsimp only []
        have hInv := vkGraphReplayPrefix_invariant G hG (perms r) (permInvs r) (hSurj r) (auxIncs r) r G (Nat.le_refl G)
        have hEnd := hInv.2.1 rfl
        change ((vkGraphSingleReplay G (perms r) (auxIncs r) 0 0 r).1.counter,
                (vkGraphSingleReplay G (perms r) (auxIncs r) 0 0 r).1.auxCounter,
                (vkGraphSingleReplay G (perms r) (auxIncs r) 0 0 r).1.winnerFires) = (0, 0, r + 1)
        exact Prod.ext hEnd.1 (Prod.ext hEnd.2.1 hEnd.2.2.1)
  refine ⟨hMain, ?_⟩
  intro E G hG R _hR perms permInvs auxIncs hSurj e
  exact (hMain G hG R (perms e) (permInvs e) (auxIncs e) (hSurj e)).2.1

/-! ## 7. `StickyAccI64` & `StickySuperAccI128` Unsigned Sign-Magnitude Overflow-Free Merge -/

/-- Exact 0-indexed MSB position `⌊log₂ u⌋ = bitLen u - 1` for positive natural integers `u > 0`. -/
def natMsb (u : Nat) : Nat :=
  bitLen u - 1

theorem natMsb_spec (u : Nat) (hPos : 0 < u) :
    2 ^ natMsb u ≤ u ∧ u < 2 ^ (natMsb u + 1) ∧
    (∀ W : Nat, 1 ≤ W → u < 2 ^ W → natMsb u ≤ W - 1) := by
  obtain ⟨k, hkLo, hkHi⟩ :=
    Rdna4PackedFloatUnpack.exists_pow_range_of_pos u u hPos (Nat.lt_pow_self (Nat.le_refl 2))
  have hLen : bitLen u = k + 1 := bitLen_eq_of_two_pow_range k u hkLo hkHi
  have hMsb : natMsb u = k := by unfold natMsb; omega
  rw [hMsb]
  refine ⟨hkLo, hkHi, ?_⟩
  intro W hW hLt
  have hLe := bitLen_le_of_lt_two_pow W u hLt
  omega

/-- Concrete counterexample witnesses refuting naive two's-complement signed `BitVec 64`
    addition and naive `sh_hi = 0` alignment at `msb = 61`, `d = 1`:
    1. For `hi = (2^62 - 1, 1)` (`msb = 61 < 62`) and `lo = (3, 0)` (`d = 1`),
       `(BitVec.ofInt 64 (2^62 - 1) <<< 1) + BitVec.ofInt 64 3` wraps negative to `-(2^63) + 1 < 0`,
       whereas the exact integer sum is `(2^62 - 1) * 2 + 3 = 2^63 + 1 > 0`.
    2. For `hi = (2^62 - 1, 1)` (`msb = 61`) and `lo = (1, 0)` (`d = 1`), naive `sh_hi = 0`
       produces `(2^62 - 1) + stickyShr 1 1 = 2^62`, representing `2^63` instead of `2^63 - 1`,
       differing from exact `stickyShr 1 ((2^62 - 1) * 2 + 1) = 2^62 - 1` and overflowing `< 2^62`. -/
theorem signed_i64_naive_merge_overflow_and_shHi0_counterexamples :
    -- (1) Naive signed `BitVec 64` two's-complement overflow at `hi = (2^62 - 1, 1)`, `lo = (3, 0)`
    (natMsb (2 ^ 62 - 1) = 61 ∧ 61 < 62 ∧
     ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt = -(2 ^ 63) + 1 ∧
     ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt < 0 ∧
     (2 ^ 62 - 1 : Int) * 2 + 3 = 2 ^ 63 + 1 ∧
     0 < (2 ^ 62 - 1 : Int) * 2 + 3 ∧
     ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt ≠ (2 ^ 62 - 1 : Int) * 2 + 3) ∧
    -- (2) Naive `sh_hi = 0` false sticky carry at bit `0` (`hi = (2^62 - 1, 1)`, `lo = (1, 0)`)
    (stickyShr 1 1 = 1 ∧
     stickyShr32 1 1 = 1 ∧
     (uvec2ToU64 (uvec2StickyShrI64 1 (u64ToUVec2 (bv64OfSigned 1)))).toInt = 1 ∧
     (2 ^ 62 - 1 : Int) + stickyShr 1 1 = 2 ^ 62 ∧
     ((2 ^ 62 - 1 : Int) + stickyShr 1 1) * 2 = 2 ^ 63 ∧
     (2 ^ 62 - 1 : Int) * 2 + 1 = 2 ^ 63 - 1 ∧
     stickyShr 1 ((2 ^ 62 - 1 : Int) * 2 + 1) = 2 ^ 62 - 1 ∧
     (2 ^ 62 - 1 : Int) + stickyShr 1 1 ≠ stickyShr 1 ((2 ^ 62 - 1 : Int) * 2 + 1) ∧
     ¬ (((2 ^ 62 - 1 : Int) + stickyShr 1 1).natAbs < 2 ^ 62)) := by
  have hMsb61 : natMsb (2 ^ 62 - 1) = 61 := by
    unfold natMsb
    have hLen : bitLen (2 ^ 62 - 1) = 62 :=
      bitLen_eq_of_two_pow_range 61 (2 ^ 62 - 1) (by decide) (by decide)
    omega
  refine ⟨⟨hMsb61, by decide, by decide, by decide, by decide, by decide, by decide⟩,
          ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩⟩

/-- Intermediate and post-normalization outputs of the generalized unsigned sign-magnitude
    `W`-bit sticky merge step (`W = 62` for `StickyAccI64`, `W = 126` for `StickySuperAccI128`). -/
structure StickySignMagStepResult where
  headroom : Nat
  fits : Bool
  shHi : Nat
  hiMagAl : Nat
  loMagAl : Nat
  sumNeg : Bool
  absSum : Nat
  shrOvf : Nat
  normMag : Nat
  normSum : Int
  deriving DecidableEq, Repr

/-- Generalized unsigned sign-magnitude `W`-bit sticky merge core (`W >= 2`):
    - `headroom = if msbHi < W - 2 then (W - 2) - msbHi else 0`
    - `fits = decide (d <= headroom)`
    - `shHi = if fits then d else headroom + 1` (`!fits -> 1 <= shHi`, guaranteeing `hiMagAl` even!)
    - Unsigned `(hiMagAl, loMagAl)` add/sub with zero underflow and `absSum <= 3 * 2^W - 3 < 2^(W + 2)`
    - `shrOvf ∈ {0, 1, 2}` sticky normalization guaranteeing `normMag < 2^W`. -/
def stickySignMagMergeCore (W : Nat) (hiAcc loAcc : Int) (d : Nat) : StickySignMagStepResult :=
  let magHi : Nat := hiAcc.natAbs
  let magLo : Nat := loAcc.natAbs
  let msbHi : Nat := natMsb magHi
  let headroom : Nat := if msbHi < W - 2 then (W - 2) - msbHi else 0
  let fits : Bool := decide (d ≤ headroom)
  let shHi : Nat := if fits then d else headroom + 1
  let hiMagAl : Nat := magHi * 2 ^ shHi
  let loMagAl : Nat := if fits then magLo else stickyShrNat (d - shHi) magLo
  let hiNeg : Bool := decide (hiAcc < 0)
  let loNeg : Bool := decide (loAcc < 0)
  let (sumNeg, absSum) : Bool × Nat :=
    if hiNeg == loNeg then
      (hiNeg, hiMagAl + loMagAl)
    else if loMagAl ≤ hiMagAl then
      (hiNeg, hiMagAl - loMagAl)
    else
      (loNeg, loMagAl - hiMagAl)
  let shrOvf : Nat :=
    if 2 ^ (W + 1) ≤ absSum then 2
    else if 2 ^ W ≤ absSum then 1
    else 0
  let normMag : Nat := stickyShrNat shrOvf absSum
  let normSum : Int := if sumNeg then -(normMag : Int) else (normMag : Int)
  { headroom, fits, shHi, hiMagAl, loMagAl, sumNeg, absSum, shrOvf, normMag, normSum }

/-- **Universal `W`-Bit Unsigned Sign-Magnitude Sticky Merge Theorem (`stickySignMagMergeCore_exact`):**
    For every window width `W >= 2` (`W = 62` for `StickyAccI64`, `W = 126` for `StickySuperAccI128`),
    all `hiAcc ≠ 0`, `|hiAcc| < 2^W`, `|loAcc| < 2^W`, and any exponent gap `d >= 0`:
    1. `shHi <= d` and `!fits -> 1 <= shHi ∧ hiMagAl % 2 = 0` (`bit 0 == 0`, zero false sticky carry),
    2. `hiMagAl <= 2^(W + 1) - 2 < 2^(W + 1)` and `loMagAl < 2^W`,
    3. `absSum <= 3 * 2^W - 3 < 2^(W + 2)` (zero `(W + 2)`-bit unsigned overflow or underflow),
    4. `shrOvf ∈ {0, 1, 2}`, `normMag < 2^W`, `normSum.natAbs = normMag`,
    5. `normSum = stickyShr (d - shHi + shrOvf) (hiAcc * 2^d + loAcc)` unconditionally. -/
theorem stickySignMagMergeCore_exact (W : Nat) (hW : 2 ≤ W)
    (hiAcc loAcc : Int) (hHiNe : hiAcc ≠ 0)
    (hHiLt : hiAcc.natAbs < 2 ^ W) (hLoLt : loAcc.natAbs < 2 ^ W) (d : Nat) :
    let r := stickySignMagMergeCore W hiAcc loAcc d
    r.shHi ≤ d ∧
    (r.fits = false → 1 ≤ r.shHi ∧ r.hiMagAl % 2 = 0) ∧
    r.hiMagAl ≤ 2 ^ (W + 1) - 2 ∧
    r.hiMagAl < 2 ^ (W + 1) ∧
    r.loMagAl < 2 ^ W ∧
    r.absSum ≤ 3 * 2 ^ W - 3 ∧
    r.absSum < 2 ^ (W + 2) ∧
    (r.shrOvf = 0 ∨ r.shrOvf = 1 ∨ r.shrOvf = 2) ∧
    r.normMag < 2 ^ W ∧
    r.normSum.natAbs = r.normMag ∧
    r.normSum = stickyShr (d - r.shHi + r.shrOvf) (hiAcc * ((2 ^ d : Nat) : Int) + loAcc) := by
  dsimp only [stickySignMagMergeCore]
  let magHi : Nat := hiAcc.natAbs
  let magLo : Nat := loAcc.natAbs
  let msbHi : Nat := natMsb magHi
  let headroom : Nat := if msbHi < W - 2 then (W - 2) - msbHi else 0
  let fits : Bool := decide (d ≤ headroom)
  let shHi : Nat := if fits then d else headroom + 1
  let hiMagAl : Nat := magHi * 2 ^ shHi
  let loMagAl : Nat := if fits then magLo else stickyShrNat (d - shHi) magLo
  let hiNeg : Bool := decide (hiAcc < 0)
  let loNeg : Bool := decide (loAcc < 0)
  let p :=
    if hiNeg == loNeg then
      (hiNeg, hiMagAl + loMagAl)
    else if loMagAl ≤ hiMagAl then
      (hiNeg, hiMagAl - loMagAl)
    else
      (loNeg, loMagAl - hiMagAl)
  let sumNeg : Bool := p.1
  let absSum : Nat := p.2
  let shrOvf : Nat :=
    if 2 ^ (W + 1) ≤ absSum then 2
    else if 2 ^ W ≤ absSum then 1
    else 0
  let normMag : Nat := stickyShrNat shrOvf absSum
  let normSum : Int := if sumNeg then -(normMag : Int) else (normMag : Int)
  have hHiPos : 0 < magHi := Int.natAbs_pos.mpr hHiNe
  have hMsb := natMsb_spec magHi hHiPos
  have hMsbLe : msbHi ≤ W - 1 := hMsb.2.2 W (by omega) hHiLt
  have hPowWGe4 : 4 ≤ 2 ^ W := by
    have h4 : (4 : Nat) = 2 ^ 2 := rfl
    rw [h4]
    exact Nat.pow_le_pow_right (by omega) hW
  have hPowW1 : 2 ^ (W + 1) = 2 * 2 ^ W := by rw [Nat.pow_succ, Nat.mul_comm]
  have hPowW2 : 2 ^ (W + 2) = 4 * 2 ^ W := by
    rw [show W + 2 = (W + 1) + 1 by omega, Nat.pow_succ, hPowW1]; omega
  have hShLeD : shHi ≤ d := by
    dsimp only [shHi, fits]
    by_cases hd : d ≤ headroom <;> simp [hd] <;> omega
  have hNotFitsEven : fits = false → 1 ≤ shHi ∧ hiMagAl % 2 = 0 := by
    intro hF
    have hShPos : 1 ≤ shHi := by
      dsimp only [shHi]
      rw [hF]
      simp only [Bool.false_eq_true, ↓reduceIte]
      omega
    refine ⟨hShPos, ?_⟩
    dsimp only [hiMagAl]
    have hPowEven : 2 ^ shHi = 2 * 2 ^ (shHi - 1) := by
      have hEq : shHi = (shHi - 1) + 1 := by omega
      calc
        2 ^ shHi = 2 ^ ((shHi - 1) + 1) := congrArg (2 ^ ·) hEq
        _ = 2 * 2 ^ (shHi - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
    rw [hPowEven, ← Nat.mul_assoc, Nat.mul_comm magHi 2, Nat.mul_assoc]
    omega
  have hHiMagAlLe : hiMagAl ≤ 2 ^ (W + 1) - 2 := by
    dsimp only [hiMagAl]
    by_cases hSmall : msbHi < W - 2
    · have hHr : headroom = (W - 2) - msbHi := by dsimp only [headroom]; simp [hSmall]
      have hExpLe : (msbHi + 1) + shHi ≤ W := by
        dsimp only [shHi, fits]
        by_cases hd : d ≤ headroom <;> simp [hd] <;> omega
      have hMulLt : magHi * 2 ^ shHi < 2 ^ ((msbHi + 1) + shHi) := by
        rw [Nat.pow_add]
        exact Nat.mul_lt_mul_of_pos_right hMsb.2.1 (Nat.two_pow_pos shHi)
      have hLtW : magHi * 2 ^ shHi < 2 ^ W :=
        Nat.lt_of_lt_of_le hMulLt (Nat.pow_le_pow_right (by omega) hExpLe)
      omega
    · have hHr : headroom = 0 := by dsimp only [headroom]; simp [hSmall]
      by_cases hf : fits = true
      · have hSh0 : shHi = 0 := by
          have hd0 : d ≤ headroom := of_decide_eq_true hf
          dsimp only [shHi]; simp [hf]; omega
        rw [hSh0, Nat.pow_zero, Nat.mul_one]
        omega
      · have hfF : fits = false := Bool.eq_false_iff.mpr hf
        have hSh1 : shHi = 1 := by
          dsimp only [shHi]; rw [hfF, hHr]; simp
        rw [hSh1, Nat.pow_one]
        omega
  have hHiMagAlLt : hiMagAl < 2 ^ (W + 1) := by omega
  have hLoMagAlLt : loMagAl < 2 ^ W := by
    dsimp only [loMagAl]
    by_cases hf : fits = true
    · simp only [hf, ↓reduceIte]; exact hLoLt
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      have hCast := stickyShrNat_eq_stickyShr (d - shHi) magLo
      have hWiden : (magLo : Int).natAbs < 2 ^ (W + (d - shHi)) :=
        Nat.lt_of_lt_of_le hLoLt (Nat.pow_le_pow_right (by omega) (by omega))
      have hBnd := stickyShr_window_bound W (d - shHi) (by omega) (magLo : Int) hWiden
      rw [← hCast] at hBnd
      exact hBnd
  have hAbsSumLe : absSum ≤ 3 * 2 ^ W - 3 := by
    dsimp only [absSum, p]
    cases hSame : (hiNeg == loNeg)
    · simp only [Bool.false_eq_true, ↓reduceIte]
      by_cases hGe : loMagAl ≤ hiMagAl
      · simp only [hGe, ↓reduceIte]; omega
      · simp only [hGe, ↓reduceIte]; omega
    · simp only [↓reduceIte]; omega
  have hAbsSumLt : absSum < 2 ^ (W + 2) := by omega
  have hShrOvfCases : shrOvf = 0 ∨ shrOvf = 1 ∨ shrOvf = 2 := by
    dsimp only [shrOvf]
    split
    · exact Or.inr (Or.inr rfl)
    · split
      · exact Or.inr (Or.inl rfl)
      · exact Or.inl rfl
  have hNormMagLt : normMag < 2 ^ W := by
    dsimp only [normMag]
    have hCast := stickyShrNat_eq_stickyShr shrOvf absSum
    have hBnd : (stickyShr shrOvf (absSum : Int)).natAbs < 2 ^ W := by
      dsimp only [shrOvf]
      by_cases hGe1 : 2 ^ (W + 1) ≤ absSum
      · simp only [hGe1, ↓reduceIte]
        exact stickyShr_window_bound W 2 (by omega) (absSum : Int) hAbsSumLt
      · simp only [hGe1, ↓reduceIte]
        by_cases hGe0 : 2 ^ W ≤ absSum
        · simp only [hGe0, ↓reduceIte]
          exact stickyShr_window_bound W 1 (by omega) (absSum : Int) (Nat.lt_of_not_le hGe1)
        · simp only [hGe0, ↓reduceIte]
          have hZ0 : stickyShr 0 (absSum : Int) = (absSum : Int) := by
            unfold stickyShr
            change (if (absSum : Int) % 1 == 0 then (absSum : Int) / 1 else _) = (absSum : Int)
            rw [Int.emod_one, Int.ediv_one]; rfl
          rw [hZ0]
          exact Nat.lt_of_not_le hGe0
    rw [← hCast] at hBnd
    exact hBnd
  have hNormAbs : normSum.natAbs = normMag := by
    dsimp only [normSum]
    by_cases hS : sumNeg = true <;> simp [hS]
  have hHiSigned : (if hiNeg then -(hiMagAl : Int) else (hiMagAl : Int)) =
      hiAcc * ((2 ^ shHi : Nat) : Int) := by
    dsimp only [hiNeg, hiMagAl, magHi]
    by_cases hN : hiAcc < 0
    · simp only [hN, decide_true, ↓reduceIte]
      have hEq : (hiAcc.natAbs : Int) = -hiAcc := by omega
      rw [Int.natCast_mul, hEq, Int.neg_mul, Int.neg_neg]
    · simp only [hN, decide_false, Bool.false_eq_true, ↓reduceIte]
      have hEq : (hiAcc.natAbs : Int) = hiAcc := by omega
      rw [Int.natCast_mul, hEq]
  have hLoSigned : (if loNeg then -(loMagAl : Int) else (loMagAl : Int)) =
      if fits then loAcc else stickyShr (d - shHi) loAcc := by
    dsimp only [loNeg, loMagAl, magLo]
    by_cases hf : fits = true
    · simp only [hf, ↓reduceIte]
      by_cases hN : loAcc < 0
      · simp only [hN, decide_true, ↓reduceIte]; omega
      · simp only [hN, decide_false, Bool.false_eq_true, ↓reduceIte]; omega
    · simp only [hf, Bool.false_eq_true, ↓reduceIte]
      by_cases hN : loAcc < 0
      · simp only [hN, decide_true, ↓reduceIte]
        have hEq : (loAcc.natAbs : Int) = -loAcc := by omega
        rw [stickyShrNat_eq_stickyShr, ← stickyShr_neg, hEq, Int.neg_neg]
      · simp only [hN, decide_false, Bool.false_eq_true, ↓reduceIte]
        have hEq : (loAcc.natAbs : Int) = loAcc := by omega
        rw [stickyShrNat_eq_stickyShr, hEq]
  have hCombineSignMag : ∀ (hn ln : Bool) (hm lm : Nat),
      let q :=
        if hn == ln then (hn, hm + lm)
        else if lm ≤ hm then (hn, hm - lm)
        else (ln, lm - hm)
      (if q.1 then -(q.2 : Int) else (q.2 : Int)) =
        (if hn then -(hm : Int) else (hm : Int)) + (if ln then -(lm : Int) else (lm : Int)) := by
    intro hn ln hm lm
    cases hn <;> cases ln
    · simp only [beq_self_eq_true, ↓reduceIte, Bool.false_eq_true, Int.natCast_add]
    · simp only [show (false == true) = false by decide, Bool.false_eq_true, ↓reduceIte]
      by_cases hGe : lm ≤ hm
      · simp only [hGe, ↓reduceIte, Bool.false_eq_true]; omega
      · simp only [hGe, ↓reduceIte]; omega
    · simp only [show (true == false) = false by decide, Bool.false_eq_true, ↓reduceIte]
      by_cases hGe : lm ≤ hm
      · simp only [hGe, ↓reduceIte]; omega
      · simp only [hGe, ↓reduceIte, Bool.false_eq_true]; omega
    · simp only [beq_self_eq_true, ↓reduceIte, Int.natCast_add]; omega
  have hSignedSum : (if sumNeg then -(absSum : Int) else (absSum : Int)) =
      hiAcc * ((2 ^ shHi : Nat) : Int) + (if fits then loAcc else stickyShr (d - shHi) loAcc) := by
    rw [← hHiSigned, ← hLoSigned]
    exact hCombineSignMag hiNeg loNeg hiMagAl loMagAl
  have hNormEq : normSum =
      stickyShr shrOvf (hiAcc * ((2 ^ shHi : Nat) : Int) + (if fits then loAcc else stickyShr (d - shHi) loAcc)) := by
    rw [← hSignedSum]
    have hSignShr : ∀ (sn : Bool),
        (if sn then -(stickyShrNat shrOvf absSum : Int) else (stickyShrNat shrOvf absSum : Int)) =
          stickyShr shrOvf (if sn then -(absSum : Int) else (absSum : Int)) := by
      intro sn
      cases sn
      · simp only [Bool.false_eq_true, ↓reduceIte]
        exact stickyShrNat_eq_stickyShr shrOvf absSum
      · simp only [↓reduceIte]
        rw [stickyShrNat_eq_stickyShr shrOvf absSum, ← stickyShr_neg]
    exact hSignShr sumNeg
  have hExactSticky :
      normSum = stickyShr (d - shHi + shrOvf) (hiAcc * ((2 ^ d : Nat) : Int) + loAcc) := by
    rw [hNormEq]
    by_cases hf : fits = true
    · have hShD : shHi = d := by dsimp only [shHi]; simp [hf]
      simp only [hf, ↓reduceIte, hShD, Nat.sub_self, Nat.zero_add]
    · have hfF : fits = false := Bool.eq_false_iff.mpr hf
      have hShPos : 1 ≤ shHi := (hNotFitsEven hfF).1
      simp only [hfF, Bool.false_eq_true, ↓reduceIte]
      let s : Nat := d - shHi
      have hsAdd : s + 1 ≤ d := by dsimp only [s]; omega
      have hDS : d - s = shHi := by dsimp only [s]; omega
      have hAligned := stickyShr_add_aligned_exact hiAcc loAcc s d hsAdd
      rw [hDS] at hAligned
      rw [hAligned, stickyShr_comp s shrOvf]
  exact ⟨hShLeD, hNotFitsEven, hHiMagAlLe, hHiMagAlLt, hLoMagAlLt, hAbsSumLe, hAbsSumLt,
         hShrOvfCases, hNormMagLt, hNormAbs, hExactSticky⟩

/-- `64`-bit signed dynamic sticky integer accumulator state `(acc, exp2)` representing `acc * 2^exp2`
    with post-normalize invariant `|acc| < 2^62` (`i64WindowLimit`). -/
structure StickyAccI64State where
  acc : Int
  exp2 : Int
  deriving DecidableEq, Repr

/-- Canonical zero state `0 * 2^0` of `StickyAccI64State`. -/
def stickyAccI64Zero : StickyAccI64State :=
  ⟨0, 0⟩

/-- Canonical post-normalize invariant on `StickyAccI64State`:
    `|acc| < 2^62`, canonical zero `(0, 0)`, and odd significand `|acc| % 2 = 1` whenever `acc ≠ 0`. -/
def StickyAccI64Canonical (st : StickyAccI64State) : Prop :=
  st.acc.natAbs < i64WindowLimit ∧
  (st.acc = 0 → st.exp2 = 0) ∧
  (st.acc ≠ 0 → st.acc.natAbs % 2 = 1)

/-- Branchless odd-significand canonicalizer for `StickyAccI64State` via `natCtz 64`. -/
def stickyAccI64Canonicalize (v : StickyAccI64State) : StickyAccI64State :=
  if v.acc == 0 then stickyAccI64Zero
  else
    let mag : Nat := v.acc.natAbs
    let tz : Nat := natCtz 64 mag
    let cMag : Nat := mag / 2 ^ tz
    let cOut : Int := if v.acc < 0 then -(cMag : Int) else (cMag : Int)
    ⟨cOut, v.exp2 + (tz : Int)⟩

theorem stickyAccI64Canonicalize_spec (v : StickyAccI64State)
    (hBnd : v.acc.natAbs < i64WindowLimit) :
    let res := stickyAccI64Canonicalize v
    StickyAccI64Canonical res ∧
    (v.acc = 0 ↔ res.acc = 0) ∧
    (v.acc ≠ 0 →
      v.exp2 ≤ res.exp2 ∧
      res.acc * ((2 ^ (res.exp2 - v.exp2).toNat : Nat) : Int) = v.acc) := by
  dsimp only []
  unfold stickyAccI64Canonicalize
  by_cases hv0 : v.acc = 0
  · have hb0 : (v.acc == 0) = true := beq_iff_eq.mpr hv0
    simp only [hb0, ↓reduceIte]
    exact ⟨⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩,
           ⟨fun _ => rfl, fun _ => hv0⟩,
           fun hNe => False.elim (hNe hv0)⟩
  · have hb0 : (v.acc == 0) = false := beq_false_of_ne hv0
    simp only [hb0, Bool.false_eq_true, ↓reduceIte]
    let mag : Nat := v.acc.natAbs
    have hMagPos : 0 < mag := Int.natAbs_pos.mpr hv0
    have hMagLt64 : mag < 2 ^ 64 := Nat.lt_trans hBnd (by decide)
    let tz : Nat := natCtz 64 mag
    let cMag : Nat := mag / 2 ^ tz
    have hCtz := natCtz_spec 64 mag
    have hOdd := hCtz.2 hMagPos hMagLt64
    let cOut : Int := if v.acc < 0 then -(cMag : Int) else (cMag : Int)
    have hcAbs : cOut.natAbs = cMag := by dsimp only [cOut]; split <;> simp
    have hcNe0 : cOut ≠ 0 := by
      intro hEq
      have hAbs0 : cOut.natAbs = 0 := by rw [hEq]; rfl
      rw [hcAbs] at hAbs0
      have hPosC : 0 < cMag := hOdd.2.1
      omega
    have hMulInt : (cMag : Int) * ((2 ^ tz : Nat) : Int) = (mag : Int) := by
      rw [← Int.natCast_mul, hCtz.1]
    have hcMul : cOut * ((2 ^ tz : Nat) : Int) = v.acc := by
      dsimp only [cOut]
      by_cases hNeg : v.acc < 0
      · have hvEq : v.acc = -(mag : Int) := by dsimp only [mag]; omega
        simp only [hNeg, ↓reduceIte]
        rw [Int.neg_mul, hMulInt, ← hvEq]
      · have hvEq : v.acc = (mag : Int) := by dsimp only [mag]; omega
        simp only [hNeg, ↓reduceIte]
        rw [hMulInt, ← hvEq]
    have hCanon : StickyAccI64Canonical ⟨cOut, v.exp2 + (tz : Int)⟩ := by
      refine ⟨?_, fun hZ => False.elim (hcNe0 hZ), fun _ => ?_⟩
      · change cOut.natAbs < i64WindowLimit
        rw [hcAbs]; exact Nat.lt_of_le_of_lt hOdd.2.2 hBnd
      · change cOut.natAbs % 2 = 1
        rw [hcAbs]; exact hOdd.1
    refine ⟨hCanon,
            ⟨fun hZ => False.elim (hv0 hZ), fun hZ => False.elim (hcNe0 hZ)⟩,
            fun _ => ⟨by omega, ?_⟩⟩
    have hSub : (v.exp2 + (tz : Int) - v.exp2).toNat = tz := by omega
    change cOut * ((2 ^ (v.exp2 + (tz : Int) - v.exp2).toNat : Nat) : Int) = v.acc
    rw [hSub, hcMul]

/-- Overflow-free unsigned `u64` / `uvec2` sign-magnitude merge for `StickyAccI64State`:
    aligns `hi` and `lo` via `stickySignMagMergeCore 62` (`headroom = if msbHi < 60 then 60 - msbHi else 0`,
    `shHi = if fits then d else headroom + 1`, `shrOvf ∈ {0, 1, 2}`), converts `normMag < 2^62 < 2^63`
    back to signed `i64` with `0` wrap, and exits through `stickyAccI64Canonicalize`. -/
def stickyAccI64MergeU64 (a b : StickyAccI64State) : StickyAccI64State :=
  if a.acc == 0 then stickyAccI64Canonicalize b
  else if b.acc == 0 then stickyAccI64Canonicalize a
  else
    let swap : Bool := decide (b.exp2 > a.exp2)
    let hi : StickyAccI64State := if swap then b else a
    let lo : StickyAccI64State := if swap then a else b
    let d : Nat := (hi.exp2 - lo.exp2).toNat
    let r := stickySignMagMergeCore 62 hi.acc lo.acc d
    let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
    if r.normMag == 0 then stickyAccI64Zero
    else stickyAccI64Canonicalize ⟨r.normSum, eOut + (r.shrOvf : Int)⟩

theorem stickyAccI64MergeU64_spec (a b : StickyAccI64State)
    (ha : a.acc.natAbs < i64WindowLimit) (hb : b.acc.natAbs < i64WindowLimit) :
    StickyAccI64Canonical (stickyAccI64MergeU64 a b) ∧
    (a.acc ≠ 0 → b.acc ≠ 0 →
      let swap : Bool := decide (b.exp2 > a.exp2)
      let hi : StickyAccI64State := if swap then b else a
      let lo : StickyAccI64State := if swap then a else b
      let d : Nat := (hi.exp2 - lo.exp2).toNat
      let r := stickySignMagMergeCore 62 hi.acc lo.acc d
      let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
      r.hiMagAl < 2 ^ 63 ∧
      r.hiMagAl < 2 ^ 64 ∧
      r.loMagAl < 2 ^ 62 ∧
      r.loMagAl < 2 ^ 64 ∧
      r.absSum ≤ 3 * 2 ^ 62 - 3 ∧
      r.absSum < 2 ^ 64 ∧
      (r.fits = false → 1 ≤ r.shHi ∧ r.hiMagAl % 2 = 0) ∧
      (uvec2ToU64 (uvec2Add (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
        (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl + r.loMagAl ∧
      (r.loMagAl ≤ r.hiMagAl →
        (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
          (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl - r.loMagAl) ∧
      (r.hiMagAl < r.loMagAl →
        (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl))
          (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl)))).toNat = r.loMagAl - r.hiMagAl) ∧
      (uvec2ToU64 (uvec2StickyShrU64 r.shrOvf (u64ToUVec2 (BitVec.ofNat 64 r.absSum)))).toNat =
        r.normMag ∧
      r.normMag < 2 ^ 62 ∧
      r.normMag < 2 ^ 63 ∧
      (bv64OfSigned r.normSum).toInt = r.normSum ∧
      eOut + (r.shrOvf : Int) = lo.exp2 + ((d - r.shHi + r.shrOvf : Nat) : Int) ∧
      r.normSum = stickyShr (d - r.shHi + r.shrOvf) (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc)) := by
  by_cases ha0 : a.acc = 0
  · have hba0 : (a.acc == 0) = true := beq_iff_eq.mpr ha0
    unfold stickyAccI64MergeU64
    simp only [hba0, ↓reduceIte]
    exact ⟨(stickyAccI64Canonicalize_spec b hb).1, fun hNe => False.elim (hNe ha0)⟩
  · have hba0 : (a.acc == 0) = false := beq_false_of_ne ha0
    by_cases hb0 : b.acc = 0
    · have hbb0 : (b.acc == 0) = true := beq_iff_eq.mpr hb0
      unfold stickyAccI64MergeU64
      simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
      exact ⟨(stickyAccI64Canonicalize_spec a ha).1, fun _ hNe => False.elim (hNe hb0)⟩
    · have hbb0 : (b.acc == 0) = false := beq_false_of_ne hb0
      let swap : Bool := decide (b.exp2 > a.exp2)
      let hi : StickyAccI64State := if swap then b else a
      let lo : StickyAccI64State := if swap then a else b
      have hHiNe : hi.acc ≠ 0 := by dsimp only [hi]; cases swap; exact ha0; exact hb0
      have hHiLt : hi.acc.natAbs < 2 ^ 62 := by dsimp only [hi]; cases swap; exact ha; exact hb
      have hLoLt : lo.acc.natAbs < 2 ^ 62 := by dsimp only [lo]; cases swap; exact hb; exact ha
      have hLoLeHi : lo.exp2 ≤ hi.exp2 := by
        dsimp only [hi, lo, swap]
        by_cases hGt : b.exp2 > a.exp2 <;> simp [hGt] <;> omega
      let d : Nat := (hi.exp2 - lo.exp2).toNat
      let r := stickySignMagMergeCore 62 hi.acc lo.acc d
      let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
      have hCore := stickySignMagMergeCore_exact 62 (by decide) hi.acc lo.acc hHiNe hHiLt hLoLt d
      have hHiLt63 : r.hiMagAl < 2 ^ 63 := hCore.2.2.2.1
      have hHiLt64 : r.hiMagAl < 2 ^ 64 :=
        Nat.lt_trans hHiLt63 (Nat.pow_lt_pow_right (by omega) (by omega))
      have hLoLt62 : r.loMagAl < 2 ^ 62 := hCore.2.2.2.2.1
      have hLoLt64 : r.loMagAl < 2 ^ 64 :=
        Nat.lt_trans hLoLt62 (Nat.pow_lt_pow_right (by omega) (by omega))
      have hAbsLe : r.absSum ≤ 3 * 2 ^ 62 - 3 := hCore.2.2.2.2.2.1
      have hAbsLt64 : r.absSum < 2 ^ 64 := hCore.2.2.2.2.2.2.1
      have hShrCases : r.shrOvf = 0 ∨ r.shrOvf = 1 ∨ r.shrOvf = 2 := hCore.2.2.2.2.2.2.2.1
      have hShrOvfLt64 : r.shrOvf < 64 := by
        rcases hShrCases with h0 | h1 | h2 <;> omega
      have hNormLt62 : r.normMag < 2 ^ 62 := hCore.2.2.2.2.2.2.2.2.1
      have hNormLt63 : r.normMag < 2 ^ 63 :=
        Nat.lt_trans hNormLt62 (Nat.pow_lt_pow_right (by omega) (by omega))
      have hNormAbs : r.normSum.natAbs = r.normMag := hCore.2.2.2.2.2.2.2.2.2.1
      have hSumAddLt64 : r.hiMagAl + r.loMagAl < 2 ^ 64 := by
        have hHiLe : r.hiMagAl ≤ 2 ^ 63 - 2 := hCore.2.2.1
        omega
      have hUVecAdd :
          (uvec2ToU64 (uvec2Add (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
            (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl + r.loMagAl := by
        rw [uvec2Add_eq_u64, uvec2_u64_bijection.1, uvec2_u64_bijection.1,
            BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hHiLt64, Nat.mod_eq_of_lt hLoLt64, Nat.mod_eq_of_lt hSumAddLt64]
      have hUVecSubHi : r.loMagAl ≤ r.hiMagAl →
          (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
            (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl - r.loMagAl := by
        intro hGe
        rw [uvec2Sub_eq_u64, uvec2_u64_bijection.1, uvec2_u64_bijection.1,
            BitVec.toNat_sub, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hHiLt64, Nat.mod_eq_of_lt hLoLt64]
        omega
      have hUVecSubLo : r.hiMagAl < r.loMagAl →
          (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl))
            (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl)))).toNat = r.loMagAl - r.hiMagAl := by
        intro hLt
        rw [uvec2Sub_eq_u64, uvec2_u64_bijection.1, uvec2_u64_bijection.1,
            BitVec.toNat_sub, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt hHiLt64, Nat.mod_eq_of_lt hLoLt64]
        omega
      have hUVecShr :
          (uvec2ToU64 (uvec2StickyShrU64 r.shrOvf (u64ToUVec2 (BitVec.ofNat 64 r.absSum)))).toNat =
            r.normMag := by
        rw [uvec2StickyShrU64_exact r.shrOvf hShrOvfLt64, uvec2_u64_bijection.1,
            BitVec.toNat_ofNat, Nat.mod_eq_of_lt hAbsLt64]
        rfl
      have hBvWrap : (bv64OfSigned r.normSum).toInt = r.normSum := by
        have hLoBnd : -9223372036854775808 ≤ r.normSum := by omega
        have hHiBnd : r.normSum ≤ 9223372036854775807 := by omega
        exact bv64OfSigned_toInt_exact r.normSum hLoBnd hHiBnd
      have hExpEq : eOut + (r.shrOvf : Int) = lo.exp2 + ((d - r.shHi + r.shrOvf : Nat) : Int) := by
        have hShLeD : r.shHi ≤ d := hCore.1
        dsimp only [eOut]
        by_cases hf : r.fits = true
        · have hShD : r.shHi = d := by
            change (if r.fits then d else r.headroom + 1) = d
            simp [hf]
          simp only [hf, ↓reduceIte, hShD, Nat.sub_self, Nat.zero_add]
        · have hfF : r.fits = false := by cases h : r.fits <;> simp_all
          have hShHr : r.shHi = r.headroom + 1 := by
            change (if r.fits then d else r.headroom + 1) = r.headroom + 1
            simp [hfF]
          simp only [hfF, Bool.false_eq_true, ↓reduceIte]
          dsimp only [d] at hShLeD hShHr ⊢
          omega
      have hCanon : StickyAccI64Canonical (stickyAccI64MergeU64 a b) := by
        unfold stickyAccI64MergeU64
        simp only [hba0, hbb0, Bool.false_eq_true, ↓reduceIte]
        change StickyAccI64Canonical
          (if r.normMag == 0 then stickyAccI64Zero
           else stickyAccI64Canonicalize ⟨r.normSum, eOut + (r.shrOvf : Int)⟩)
        by_cases hZ : r.normMag = 0
        · have hbZ : (r.normMag == 0) = true := beq_iff_eq.mpr hZ
          simp only [hbZ, ↓reduceIte]
          exact ⟨by decide, fun _ => rfl, fun hNe => False.elim (hNe rfl)⟩
        · have hbZ : (r.normMag == 0) = false := beq_false_of_ne hZ
          simp only [hbZ, Bool.false_eq_true, ↓reduceIte]
          exact (stickyAccI64Canonicalize_spec ⟨r.normSum, eOut + (r.shrOvf : Int)⟩
            (by change r.normSum.natAbs < i64WindowLimit; rw [hNormAbs]; exact hNormLt62)).1
      exact ⟨hCanon, fun _ _ =>
        ⟨hHiLt63, hHiLt64, hLoLt62, hLoLt64, hAbsLe, hAbsLt64, hCore.2.1,
         hUVecAdd, hUVecSubHi, hUVecSubLo, hUVecShr, hNormLt62, hNormLt63,
         hBvWrap, hExpEq, hCore.2.2.2.2.2.2.2.2.2.2⟩⟩

/-- Strict `126`-bit dynamic window limit `2^126` for `StickySuperAccI128` (`rh < 2^62`). -/
def i128WindowLimit : Nat :=
  2 ^ 126

/-- Unsigned `u128` sign-magnitude merge step for `StickySuperAccI128` (`W = 126`, `shrOvf ∈ {0, 1, 2}`). -/
def stickySuperAccU128MergeStep (signedA signedB : Int) (d : Nat) : StickySignMagStepResult :=
  stickySignMagMergeCore 126 signedA signedB d

theorem stickySuperAccU128MergeStep_spec (signedA signedB : Int)
    (hAPos : 0 < signedA.natAbs) (hALt : signedA.natAbs < i128WindowLimit)
    (hBPos : 0 < signedB.natAbs) (hBLt : signedB.natAbs < i128WindowLimit) (d : Nat) :
    let msbA := natMsb signedA.natAbs
    let r := stickySuperAccU128MergeStep signedA signedB d
    msbA ≤ 125 ∧
    r.headroom = (if msbA < 124 then 124 - msbA else 0) ∧
    r.fits = decide (d ≤ r.headroom) ∧
    r.shHi = (if r.fits then d else r.headroom + 1) ∧
    (r.fits = false → 1 ≤ r.shHi ∧ r.hiMagAl % 2 = 0) ∧
    r.hiMagAl < 2 ^ 127 ∧
    r.loMagAl < 2 ^ 126 ∧
    r.absSum ≤ 3 * 2 ^ 126 - 3 ∧
    r.absSum < 2 ^ 128 ∧
    r.shrOvf = (if 2 ^ 127 ≤ r.absSum then 2 else if 2 ^ 126 ≤ r.absSum then 1 else 0) ∧
    (r.shrOvf = 0 ∨ r.shrOvf = 1 ∨ r.shrOvf = 2) ∧
    r.normMag < 2 ^ 126 ∧
    r.normMag / 2 ^ 64 < 2 ^ 62 ∧
    (r.shrOvf ≠ 0 →
      let (rh, rl) := u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)
      rh < 2 ^ 62 ∧ rl < 2 ^ 64 ∧ u128Val rh rl = r.normMag) ∧
    r.normSum = stickyShr (d - r.shHi + r.shrOvf) (signedA * ((2 ^ d : Nat) : Int) + signedB) := by
  have _hBPos := hBPos
  have hANe : signedA ≠ 0 := Int.natAbs_pos.mp hAPos
  have hMsbLe : natMsb signedA.natAbs ≤ 125 :=
    (natMsb_spec signedA.natAbs hAPos).2.2 126 (by decide) hALt
  have hCore := stickySignMagMergeCore_exact 126 (by decide) signedA signedB hANe hALt hBLt d
  let r := stickySuperAccU128MergeStep signedA signedB d
  have hNormLt126 : r.normMag < 2 ^ 126 := hCore.2.2.2.2.2.2.2.2.1
  have hPow126 : (2 ^ 126 : Nat) = 2 ^ 62 * 2 ^ 64 := by rw [← Nat.pow_add]
  have hPow128 : (2 ^ 128 : Nat) = 2 ^ 64 * 2 ^ 64 := by rw [← Nat.pow_add]
  have hRhLt62 : r.normMag / 2 ^ 64 < 2 ^ 62 := by
    have hLt : r.normMag < 2 ^ 64 * 2 ^ 62 := by rw [Nat.mul_comm, ← hPow126]; exact hNormLt126
    exact Nat.div_lt_of_lt_mul hLt
  have hShrCases : r.shrOvf = 0 ∨ r.shrOvf = 1 ∨ r.shrOvf = 2 := hCore.2.2.2.2.2.2.2.1
  have hPair : r.shrOvf ≠ 0 →
      let (rh, rl) := u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)
      rh < 2 ^ 62 ∧ rl < 2 ^ 64 ∧ u128Val rh rl = r.normMag := by
    intro hNe0
    have hsLo : 1 ≤ r.shrOvf := by
      rcases hShrCases with h0 | h1 | h2 <;> omega
    have hsHi : r.shrOvf ≤ 63 := by
      rcases hShrCases with h0 | h1 | h2 <;> omega
    have hAbsLt128 : r.absSum < 2 ^ 128 := hCore.2.2.2.2.2.2.1
    have hHi64Lt : r.absSum / 2 ^ 64 < 2 ^ 64 := by
      rw [hPow128] at hAbsLt128
      exact Nat.div_lt_of_lt_mul hAbsLt128
    have hLo64Lt : r.absSum % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt r.absSum (Nat.two_pow_pos 64)
    have hExact := u128StickyShrPair_exact r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)
      hsLo hsHi hHi64Lt hLo64Lt
    have hDecomp : u128Val (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64) = r.absSum := by
      unfold u128Val
      rw [Nat.mul_comm (r.absSum / 2 ^ 64) (2 ^ 64)]
      exact Nat.div_add_mod r.absSum (2 ^ 64)
    dsimp only [] at hExact ⊢
    rw [hDecomp, ← stickyShrNat_eq_stickyShr] at hExact
    have hValEq : u128Val (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).1
        (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).2 = r.normMag :=
      Int.ofNat.inj hExact.2.2
    have hRhLt : (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).1 < 2 ^ 62 := by
      have hLt126 : u128Val (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).1
          (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).2 < 2 ^ 126 := by
        rw [hValEq]; exact hNormLt126
      unfold u128Val at hLt126
      rw [hPow126] at hLt126
      have hMulLt : (u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)).1 * 2 ^ 64 <
          2 ^ 62 * 2 ^ 64 :=
        Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hLt126
      exact Nat.lt_of_mul_lt_mul_right hMulLt
    exact ⟨hRhLt, hExact.2.1, hValEq⟩
  exact ⟨hMsbLe, rfl, rfl, rfl, hCore.2.1, hCore.2.2.2.1, hCore.2.2.2.2.1,
         hCore.2.2.2.2.2.1, hCore.2.2.2.2.2.2.1, rfl, hCore.2.2.2.2.2.2.2.1,
         hNormLt126, hRhLt62, hPair, hCore.2.2.2.2.2.2.2.2.2.2⟩

/-- **Primary Theorem 7 (`vulkan_sticky_i64_and_u128_merge_no_overflow_exact`):**
    Complete formal verification of overflow-free unsigned sign-magnitude sticky merging for
    both `StickyAccI64` (`u64` / `uvec2`, `W = 62`) and `StickySuperAccI128` (`u128`, `W = 126`):
    1. **Refutation of Naive Signed-`i64` Merging & `sh_hi = 0`:**
       - At `hi = (2^62 - 1, 1)` (`msb = 61 < 62`) and `lo = (3, 0)` (`d = 1`), two's-complement
         `(BitVec.ofInt 64 (2^62 - 1) <<< 1) + BitVec.ofInt 64 3` wraps to `-(2^63) + 1 < 0`,
         whereas the exact integer sum is `(2^62 - 1) * 2 + 3 = 2^63 + 1 > 0`.
       - At `hi = (2^62 - 1, 1)` and `lo = (1, 0)` (`d = 1`), naive `sh_hi = 0` produces a false
         sticky carry at bit `0`: `(2^62 - 1) + stickyShr 1 1 = 2^62` (value `2^63`, violating
         `< 2^62` and differing from exact `stickyShr 1 (2^63 - 1) = 2^62 - 1`).
    2. **`StickyAccI64` Unsigned `u64`/`uvec2` Sign-Magnitude Merge (`stickyAccI64MergeU64`):**
       Across all `|a.acc| < 2^62`, `|b.acc| < 2^62`:
       - `hiMagAl < 2^63 < 2^64`, `loMagAl < 2^62 < 2^64`, `absSum <= 3 * 2^62 - 3 < 2^64`
         (`0` `u64`/`uvec2` overflow or underflow, exact `uvec2Add`/`uvec2Sub`/`uvec2StickyShrU64`),
       - `!fits -> 1 <= shHi ∧ hiMagAl % 2 = 0` (`bit 0 == 0` -> zero false sticky carry),
       - `normMag < 2^62 < 2^63` (`(bv64OfSigned normSum).toInt = normSum`, zero `i64` wrap),
       - Canonicalized output satisfies `StickyAccI64Canonical` (`|res.acc| < 2^62`,
         `res.acc = 0 -> res.exp2 = 0`, `res.acc ≠ 0 -> res.acc.natAbs % 2 = 1`),
       - Pre-canonicalize `(normSum, eOut + shrOvf)` satisfies the exact single-step identity
         `normSum = stickyShr (d - shHi + shrOvf) (hi.acc * 2^d + lo.acc)`.
    3. **`StickySuperAccI128` Unsigned `u128` Sign-Magnitude Merge (`shrOvf ∈ {0, 1, 2}`):**
       Across all `0 < |signedA| < 2^126` (`msbA <= 125`), `0 < |signedB| < 2^126`, `d >= 0`:
       - `aMagAl < 2^127`, `bMagAl < 2^126`, `absSum <= 3 * 2^126 - 3 < 2^128` (`0` `u128` overflow),
       - `normMag = stickyShrNat shrOvf absSum < 2^126` with `rh = normMag / 2^64 < 2^62` closure
         (and exact `u128StickyShrPair` `rh < 2^62` closure for `shrOvf ∈ {1, 2}`),
       - `normSum = stickyShr (d - shLeft + shrOvf) (signedA * 2^d + signedB)`. -/
theorem vulkan_sticky_i64_and_u128_merge_no_overflow_exact :
    -- (1) Signed-`i64` overflow & `sh_hi = 0` false sticky carry refutations
    ((natMsb (2 ^ 62 - 1) = 61 ∧ 61 < 62 ∧
      ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt = -(2 ^ 63) + 1 ∧
      ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt < 0 ∧
      (2 ^ 62 - 1 : Int) * 2 + 3 = 2 ^ 63 + 1 ∧
      0 < (2 ^ 62 - 1 : Int) * 2 + 3 ∧
      ((BitVec.ofInt 64 (2 ^ 62 - 1) <<< 1) + BitVec.ofInt 64 3).toInt ≠ (2 ^ 62 - 1 : Int) * 2 + 3) ∧
     (stickyShr 1 1 = 1 ∧
      stickyShr32 1 1 = 1 ∧
      (uvec2ToU64 (uvec2StickyShrI64 1 (u64ToUVec2 (bv64OfSigned 1)))).toInt = 1 ∧
      (2 ^ 62 - 1 : Int) + stickyShr 1 1 = 2 ^ 62 ∧
      ((2 ^ 62 - 1 : Int) + stickyShr 1 1) * 2 = 2 ^ 63 ∧
      (2 ^ 62 - 1 : Int) * 2 + 1 = 2 ^ 63 - 1 ∧
      stickyShr 1 ((2 ^ 62 - 1 : Int) * 2 + 1) = 2 ^ 62 - 1 ∧
      (2 ^ 62 - 1 : Int) + stickyShr 1 1 ≠ stickyShr 1 ((2 ^ 62 - 1 : Int) * 2 + 1) ∧
      ¬ (((2 ^ 62 - 1 : Int) + stickyShr 1 1).natAbs < 2 ^ 62))) ∧
    -- (2) `StickyAccI64` unsigned `u64`/`uvec2` sign-magnitude merge non-overflow, canonical closure & exactness
    (∀ a b : StickyAccI64State,
      a.acc.natAbs < i64WindowLimit → b.acc.natAbs < i64WindowLimit →
      StickyAccI64Canonical (stickyAccI64MergeU64 a b) ∧
      (a.acc ≠ 0 → b.acc ≠ 0 →
        let swap : Bool := decide (b.exp2 > a.exp2)
        let hi : StickyAccI64State := if swap then b else a
        let lo : StickyAccI64State := if swap then a else b
        let d : Nat := (hi.exp2 - lo.exp2).toNat
        let r := stickySignMagMergeCore 62 hi.acc lo.acc d
        let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
        r.hiMagAl < 2 ^ 63 ∧
        r.hiMagAl < 2 ^ 64 ∧
        r.loMagAl < 2 ^ 62 ∧
        r.loMagAl < 2 ^ 64 ∧
        r.absSum ≤ 3 * 2 ^ 62 - 3 ∧
        r.absSum < 2 ^ 64 ∧
        (r.fits = false → 1 ≤ r.shHi ∧ r.hiMagAl % 2 = 0) ∧
        (uvec2ToU64 (uvec2Add (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
          (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl + r.loMagAl ∧
        (r.loMagAl ≤ r.hiMagAl →
          (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl))
            (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl)))).toNat = r.hiMagAl - r.loMagAl) ∧
        (r.hiMagAl < r.loMagAl →
          (uvec2ToU64 (uvec2Sub (u64ToUVec2 (BitVec.ofNat 64 r.loMagAl))
            (u64ToUVec2 (BitVec.ofNat 64 r.hiMagAl)))).toNat = r.loMagAl - r.hiMagAl) ∧
        (uvec2ToU64 (uvec2StickyShrU64 r.shrOvf (u64ToUVec2 (BitVec.ofNat 64 r.absSum)))).toNat =
          r.normMag ∧
        r.normMag < 2 ^ 62 ∧
        r.normMag < 2 ^ 63 ∧
        (bv64OfSigned r.normSum).toInt = r.normSum ∧
        eOut + (r.shrOvf : Int) = lo.exp2 + ((d - r.shHi + r.shrOvf : Nat) : Int) ∧
        r.normSum = stickyShr (d - r.shHi + r.shrOvf) (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc))) ∧
    -- (3) `StickySuperAccI128` unsigned `u128` sign-magnitude merge non-overflow, `rh < 2^62` closure & exactness
    (∀ (signedA signedB : Int) (d : Nat),
      0 < signedA.natAbs → signedA.natAbs < i128WindowLimit →
      0 < signedB.natAbs → signedB.natAbs < i128WindowLimit →
      let msbA := natMsb signedA.natAbs
      let r := stickySuperAccU128MergeStep signedA signedB d
      msbA ≤ 125 ∧
      r.headroom = (if msbA < 124 then 124 - msbA else 0) ∧
      r.fits = decide (d ≤ r.headroom) ∧
      r.shHi = (if r.fits then d else r.headroom + 1) ∧
      (r.fits = false → 1 ≤ r.shHi ∧ r.hiMagAl % 2 = 0) ∧
      r.hiMagAl < 2 ^ 127 ∧
      r.loMagAl < 2 ^ 126 ∧
      r.absSum ≤ 3 * 2 ^ 126 - 3 ∧
      r.absSum < 2 ^ 128 ∧
      r.shrOvf = (if 2 ^ 127 ≤ r.absSum then 2 else if 2 ^ 126 ≤ r.absSum then 1 else 0) ∧
      (r.shrOvf = 0 ∨ r.shrOvf = 1 ∨ r.shrOvf = 2) ∧
      r.normMag < 2 ^ 126 ∧
      r.normMag / 2 ^ 64 < 2 ^ 62 ∧
      (r.shrOvf ≠ 0 →
        let (rh, rl) := u128StickyShrPair r.shrOvf (r.absSum / 2 ^ 64) (r.absSum % 2 ^ 64)
        rh < 2 ^ 62 ∧ rl < 2 ^ 64 ∧ u128Val rh rl = r.normMag) ∧
      r.normSum = stickyShr (d - r.shHi + r.shrOvf) (signedA * ((2 ^ d : Nat) : Int) + signedB)) :=
  ⟨signed_i64_naive_merge_overflow_and_shHi0_counterexamples,
   stickyAccI64MergeU64_spec,
   fun signedA signedB d hAPos hALt hBPos hBLt =>
     stickySuperAccU128MergeStep_spec signedA signedB hAPos hALt hBPos hBLt d⟩

/-! ## 8. Fixed `(-48, -19)` Two-Window `FP16` `NAT_CSR` `i64` Reduction (`gemv_fp16_fast.comp`) -/

private theorem stickyShrNat_exact_mul_two_pow (k m : Nat) :
    stickyShrNat k (m * 2 ^ k) = m := by
  unfold stickyShrNat
  rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
      Nat.mul_div_cancel m (Nat.two_pow_pos k)]
  have hMod0 : (m * 2 ^ k) % 2 ^ k = 0 := by
    have h := Nat.add_mul_mod_self_right 0 m (2 ^ k)
    simp only [Nat.zero_add, Nat.zero_mod] at h
    exact h
  rw [hMod0]
  simp only [beq_self_eq_true, ↓reduceIte]
  apply Nat.eq_of_testBit_eq
  intro i
  simp

/-- Exact scale-invariance of signed `stickyShr`: multiplying an integer `x` by `2^k` (`0` low bits)
    and sticky-shifting right by `s + k` equals `stickyShr s x` identically. -/
theorem stickyShr_mul_two_pow (s k : Nat) (x : Int) :
    stickyShr (s + k) (x * ((2 ^ k : Nat) : Int)) = stickyShr s x := by
  have hExact : stickyShr k (x * ((2 ^ k : Nat) : Int)) = x := by
    by_cases hNeg : x < 0
    · have hxEq : x = -(x.natAbs : Int) := by omega
      rw [hxEq, Int.neg_mul, stickyShr_neg, ← Int.natCast_mul,
          ← stickyShrNat_eq_stickyShr, stickyShrNat_exact_mul_two_pow]
    · have hxEq : x = (x.natAbs : Int) := by omega
      rw [hxEq, ← Int.natCast_mul, ← stickyShrNat_eq_stickyShr,
          stickyShrNat_exact_mul_two_pow]
  rw [Nat.add_comm s k, ← stickyShr_comp k s, hExact]

/-- Exact scale-invariance of unsigned `stickyShrNat`: `(m * 2^k)` sticky-shifted by `s + k` equals `stickyShrNat s m`. -/
theorem stickyShrNat_mul_two_pow (s k m : Nat) :
    stickyShrNat (s + k) (m * 2 ^ k) = stickyShrNat s m := by
  have h : ((stickyShrNat (s + k) (m * 2 ^ k) : Nat) : Int) = ((stickyShrNat s m : Nat) : Int) := by
    rw [stickyShrNat_eq_stickyShr, stickyShrNat_eq_stickyShr, Int.natCast_mul,
        stickyShr_mul_two_pow]
  exact Int.ofNat.inj h

private theorem stickyShrNat_eq_zero_iff (s m : Nat) :
    stickyShrNat s m = 0 ↔ m = 0 := by
  constructor
  · intro hZ
    by_cases hm0 : m = 0
    · exact hm0
    · exfalso
      unfold stickyShrNat at hZ
      rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod] at hZ
      by_cases hRem : m % 2 ^ s = 0
      · have hb : (m % 2 ^ s == 0) = true := beq_iff_eq.mpr hRem
        simp only [hb, ↓reduceIte] at hZ
        have hOr : (m / 2 ^ s ||| 0) = m / 2 ^ s := by
          apply Nat.eq_of_testBit_eq; intro i; simp
        rw [hOr] at hZ
        have hDivMod := (Nat.div_add_mod m (2 ^ s)).symm
        rw [hZ, Nat.mul_zero, Nat.zero_add, hRem] at hDivMod
        exact hm0 hDivMod
      · have hb : (m % 2 ^ s == 0) = false := beq_false_of_ne hRem
        simp only [hb, Bool.false_eq_true, ↓reduceIte] at hZ
        have hBit := congrArg (fun n => Nat.testBit n 0) hZ
        simp at hBit
  · intro hm0; subst hm0; unfold stickyShrNat; simp

private theorem stickyShr_eq_zero_iff (s : Nat) (x : Int) :
    stickyShr s x = 0 ↔ x = 0 := by
  by_cases hNeg : x < 0
  · have hxEq : x = -(x.natAbs : Int) := by omega
    have hPos : x.natAbs ≠ 0 := by omega
    constructor
    · intro hZ
      rw [hxEq, stickyShr_neg, ← stickyShrNat_eq_stickyShr] at hZ
      have hNat0 : stickyShrNat s x.natAbs = 0 := by omega
      exact False.elim (hPos ((stickyShrNat_eq_zero_iff s x.natAbs).mp hNat0))
    · intro hx0; omega
  · have hxEq : x = (x.natAbs : Int) := by omega
    rw [hxEq, ← stickyShrNat_eq_stickyShr]
    constructor
    · intro hZ
      have hNat0 : stickyShrNat s x.natAbs = 0 := Int.ofNat.inj hZ
      have hm0 := (stickyShrNat_eq_zero_iff s x.natAbs).mp hNat0
      omega
    · intro hZ
      have hm0 : x.natAbs = 0 := by omega
      rw [hm0, (stickyShrNat_eq_zero_iff s 0).mpr rfl]; rfl

/-- Uniqueness of canonical `StickyAccI64Canonical` states representing the same dyadic value:
    if `s1.acc * 2^k1 = s2.acc * 2^k2` and `s1.exp2 - k1 = s2.exp2 - k2` (when non-zero), then `s1 = s2`. -/
theorem stickyAccI64Canonical_eq_of_dyadic_eq (s1 s2 : StickyAccI64State) (k1 k2 : Nat)
    (hC1 : StickyAccI64Canonical s1) (hC2 : StickyAccI64Canonical s2)
    (hVal : s1.acc * ((2 ^ k1 : Nat) : Int) = s2.acc * ((2 ^ k2 : Nat) : Int))
    (hExp : s1.acc ≠ 0 → s1.exp2 - (k1 : Int) = s2.exp2 - (k2 : Int)) :
    s1 = s2 := by
  rcases s1 with ⟨a1, e1⟩
  rcases s2 with ⟨a2, e2⟩
  dsimp only [] at hC1 hC2 hVal hExp
  by_cases ha1 : a1 = 0
  · subst ha1
    simp only [Int.zero_mul] at hVal
    have hAbs2 : a2.natAbs * 2 ^ k2 = 0 := by
      have h := congrArg Int.natAbs hVal.symm
      simpa [Int.natAbs_mul] using h
    have ha2Abs0 : a2.natAbs = 0 := by
      by_cases hPos : 0 < a2.natAbs
      · exact False.elim (Nat.ne_of_gt (Nat.mul_pos hPos (Nat.two_pow_pos k2)) hAbs2)
      · omega
    have ha2 : a2 = 0 := by omega
    have he1 : e1 = 0 := hC1.2.1 rfl
    have he2 : e2 = 0 := hC2.2.1 ha2
    rw [he1, ha2, he2]
  · have ha2 : a2 ≠ 0 := by
      intro hZ
      rw [hZ, Int.zero_mul] at hVal
      have hAbs1 : a1.natAbs * 2 ^ k1 = 0 := by
        have h := congrArg Int.natAbs hVal
        simpa [Int.natAbs_mul] using h
      exact Nat.ne_of_gt (Nat.mul_pos (Int.natAbs_pos.mpr ha1) (Nat.two_pow_pos k1)) hAbs1
    have hAbsEq : a1.natAbs * 2 ^ k1 = a2.natAbs * 2 ^ k2 := by
      have h := congrArg Int.natAbs hVal
      simpa [Int.natAbs_mul] using h
    have hOdd1 : a1.natAbs % 2 = 1 := hC1.2.2 ha1
    have hOdd2 : a2.natAbs % 2 = 1 := hC2.2.2 ha2
    have hkEq : k1 = k2 := by
      by_cases hLt : k1 < k2
      · exfalso
        let d : Nat := k2 - k1 - 1
        have hk2 : k2 = k1 + (d + 1) := by omega
        have hPow : 2 ^ k2 = (2 * 2 ^ d) * 2 ^ k1 := by
          rw [hk2, Nat.pow_add, Nat.pow_succ, Nat.mul_comm (2 ^ d) 2, Nat.mul_comm]
        rw [hPow, ← Nat.mul_assoc] at hAbsEq
        have hDiv := congrArg (· / 2 ^ k1) hAbsEq
        rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k1),
            Nat.mul_div_cancel _ (Nat.two_pow_pos k1),
            ← Nat.mul_assoc, Nat.mul_comm a2.natAbs 2, Nat.mul_assoc] at hDiv
        generalize a2.natAbs * 2 ^ d = m at hDiv
        omega
      · by_cases hGt : k2 < k1
        · exfalso
          let d : Nat := k1 - k2 - 1
          have hk1 : k1 = k2 + (d + 1) := by omega
          have hPow : 2 ^ k1 = (2 * 2 ^ d) * 2 ^ k2 := by
            rw [hk1, Nat.pow_add, Nat.pow_succ, Nat.mul_comm (2 ^ d) 2, Nat.mul_comm]
          rw [hPow, ← Nat.mul_assoc] at hAbsEq
          have hDiv := congrArg (· / 2 ^ k2) hAbsEq
          rw [Nat.mul_div_cancel _ (Nat.two_pow_pos k2),
              Nat.mul_div_cancel _ (Nat.two_pow_pos k2),
              ← Nat.mul_assoc, Nat.mul_comm a1.natAbs 2, Nat.mul_assoc] at hDiv
          generalize a1.natAbs * 2 ^ d = m at hDiv
          omega
        · omega
    subst hkEq
    have heEq : e1 = e2 := by
      have hE := hExp ha1
      omega
    have hDiff0 : (a1 - a2) * ((2 ^ k1 : Nat) : Int) = 0 := by
      rw [Int.sub_mul, hVal, Int.sub_self]
    have hDiffAbs0 : (a1 - a2).natAbs * 2 ^ k1 = 0 := by
      have h := congrArg Int.natAbs hDiff0
      simpa [Int.natAbs_mul] using h
    have hDiffZ : (a1 - a2).natAbs = 0 := by
      by_cases hPos : 0 < (a1 - a2).natAbs
      · exact False.elim (Nat.ne_of_gt (Nat.mul_pos hPos (Nat.two_pow_pos k1)) hDiffAbs0)
      · omega
    have haEq : a1 = a2 := by omega
    rw [haEq, heEq]

/-- Canonicalization invariance of `stickyAccI64Canonicalize` across equal dyadic representations:
    any two bounded `< 2^62` states `(v1.acc, v1.exp2)` and `(v2.acc, v2.exp2)` satisfying
    `v1.acc * 2^k1 = v2.acc * 2^k2` at aligned base exponent `v1.exp2 - k1 = v2.exp2 - k2`
    canonicalize to the exact same `StickyAccI64State`. -/
theorem stickyAccI64Canonicalize_eq_of_dyadic_eq (v1 v2 : StickyAccI64State) (k1 k2 : Nat)
    (hB1 : v1.acc.natAbs < i64WindowLimit) (hB2 : v2.acc.natAbs < i64WindowLimit)
    (hVal : v1.acc * ((2 ^ k1 : Nat) : Int) = v2.acc * ((2 ^ k2 : Nat) : Int))
    (hExp : v1.exp2 - (k1 : Int) = v2.exp2 - (k2 : Int)) :
    stickyAccI64Canonicalize v1 = stickyAccI64Canonicalize v2 := by
  have hS1 := stickyAccI64Canonicalize_spec v1 hB1
  have hS2 := stickyAccI64Canonicalize_spec v2 hB2
  dsimp only [] at hS1 hS2
  generalize hs1Def : stickyAccI64Canonicalize v1 = s1 at hS1 ⊢
  generalize hs2Def : stickyAccI64Canonicalize v2 = s2 at hS2 ⊢
  by_cases hv1 : v1.acc = 0
  · have hs10 : s1.acc = 0 := hS1.2.1.mp hv1
    have hv2Abs0 : v2.acc.natAbs * 2 ^ k2 = 0 := by
      rw [hv1, Int.zero_mul] at hVal
      have h := congrArg Int.natAbs hVal.symm
      simpa [Int.natAbs_mul] using h
    have hv20 : v2.acc = 0 := by
      by_cases hPos : 0 < v2.acc.natAbs
      · exact False.elim (Nat.ne_of_gt (Nat.mul_pos hPos (Nat.two_pow_pos k2)) hv2Abs0)
      · omega
    have hs20 : s2.acc = 0 := hS2.2.1.mp hv20
    exact stickyAccI64Canonical_eq_of_dyadic_eq s1 s2 0 0 hS1.1 hS2.1
      (by simp [hs10, hs20]) (fun hNe => False.elim (hNe hs10))
  · have hv2 : v2.acc ≠ 0 := by
      intro hZ
      rw [hZ, Int.zero_mul] at hVal
      have hAbs1 : v1.acc.natAbs * 2 ^ k1 = 0 := by
        have h := congrArg Int.natAbs hVal
        simpa [Int.natAbs_mul] using h
      exact Nat.ne_of_gt (Nat.mul_pos (Int.natAbs_pos.mpr hv1) (Nat.two_pow_pos k1)) hAbs1
    have h1 := hS1.2.2 hv1
    have h2 := hS2.2.2 hv2
    have h1Le : v1.exp2 ≤ s1.exp2 := h1.1
    have h2Le : v2.exp2 ≤ s2.exp2 := h2.1
    let t1 : Nat := (s1.exp2 - v1.exp2).toNat
    let t2 : Nat := (s2.exp2 - v2.exp2).toNat
    have hCombVal : s1.acc * ((2 ^ (t1 + k1) : Nat) : Int) = s2.acc * ((2 ^ (t2 + k2) : Nat) : Int) := by
      rw [Nat.pow_add, Nat.pow_add, Int.natCast_mul, Int.natCast_mul,
          ← Int.mul_assoc, ← Int.mul_assoc, h1.2, h2.2, hVal]
    have hCombExp : s1.acc ≠ 0 → s1.exp2 - ((t1 + k1 : Nat) : Int) = s2.exp2 - ((t2 + k2 : Nat) : Int) := by
      intro _
      have ht1 : (t1 : Int) = s1.exp2 - v1.exp2 := by dsimp only [t1]; omega
      have ht2 : (t2 : Int) = s2.exp2 - v2.exp2 := by dsimp only [t2]; omega
      omega
    exact stickyAccI64Canonical_eq_of_dyadic_eq s1 s2 (t1 + k1) (t2 + k2) hS1.1 hS2.1 hCombVal hCombExp

private theorem stickyAccI64Canonicalize_idem (s : StickyAccI64State)
    (hCs : StickyAccI64Canonical s) :
    stickyAccI64Canonicalize s = s := by
  have hSpec := stickyAccI64Canonicalize_spec s hCs.1
  dsimp only [] at hSpec
  generalize hsDef : stickyAccI64Canonicalize s = r at hSpec ⊢
  by_cases hs0 : s.acc = 0
  · have hr0 : r.acc = 0 := hSpec.2.1.mp hs0
    exact stickyAccI64Canonical_eq_of_dyadic_eq r s 0 0 hSpec.1 hCs
      (by simp [hs0, hr0]) (fun hNe => False.elim (hNe hr0))
  · have h1 := hSpec.2.2 hs0
    have hOdd := hCs.2.2 hs0
    have hLe : s.exp2 ≤ r.exp2 := h1.1
    let tz : Nat := (r.exp2 - s.exp2).toNat
    have hMul : r.acc * ((2 ^ tz : Nat) : Int) = s.acc := h1.2
    have htz0 : tz = 0 := by
      by_cases hPos : 0 < tz
      · exfalso
        have hAbs := congrArg Int.natAbs hMul
        simp only [Int.natAbs_mul, Int.natAbs_natCast] at hAbs
        have hEv : 2 ^ tz = 2 * 2 ^ (tz - 1) := by
          conv => lhs; rw [show tz = (tz - 1) + 1 by omega, Nat.pow_succ, Nat.mul_comm]
        rw [hEv, ← Nat.mul_assoc, Nat.mul_comm r.acc.natAbs 2, Nat.mul_assoc] at hAbs
        generalize r.acc.natAbs * 2 ^ (tz - 1) = m at hAbs
        omega
      · omega
    exact stickyAccI64Canonical_eq_of_dyadic_eq r s 0 0 hSpec.1 hCs
      (by rw [htz0] at hMul; rw [hMul, show ((2 ^ 0 : Nat) : Int) = 1 from rfl, Int.mul_one])
      (fun _ => by have htzEq : (tz : Int) = r.exp2 - s.exp2 := by dsimp only [tz]; omega
                   omega)

/-- Extracted `11`-bit `FP16` significand matching `gemv_fp16_fast.comp:835,838`:
    `(er == 0u) ? hm : (0x400u | (hm & 0x3FFu))` where `er = hm >> 10u`. -/
def fp16U11 (hm : Nat) : Nat :=
  if (hm >>> 10) == 0 then hm else 0x400 ||| (hm &&& 0x3FF)

/-- Extracted `FP16` unbiased LSB exponent matching `gemv_fp16_fast.comp:836,839`:
    `(er == 0u) ? -24 : (int(er) - 25)` where `er = hm >> 10u`. -/
def fp16Exp2 (hm : Nat) : Int :=
  if (hm >>> 10) == 0 then -24 else ((hm >>> 10 : Nat) : Int) - 25

/-- Sign multiplier `(((h_w ^ h_x) & 0x8000u) != 0u) ? -1 : 1` in `gemv_fp16_fast.comp:840`. -/
def fp16PairSign (hw hx : Nat) : Int :=
  if ((hw ^^^ hx) &&& 0x8000) != 0 then -1 else 1

/-- Exact `22`-bit signed `FP16 x FP16` significand product `p = sgn * int(u11_w * u11_x)`. -/
def fp16PairProd (hw hx : Nat) : Int :=
  fp16PairSign hw hx * ((fp16U11 (hw &&& 0x7FFF) * fp16U11 (hx &&& 0x7FFF) : Nat) : Int)

/-- Combined `FP16 x FP16` base-`2` LSB exponent `ep = ew + ex ∈ [-48, +10]`. -/
def fp16PairExp (hw hx : Nat) : Int :=
  fp16Exp2 (hw &&& 0x7FFF) + fp16Exp2 (hx &&& 0x7FFF)

/-- Packed `16`-bit IEEE-754 `FP16` (`binary16`) weight/activation pair `(h_w, h_x)`. -/
structure Fp16CsrPair where
  hw : Nat
  hx : Nat
  deriving DecidableEq, Repr

/-- Finite non-zero `FP16` pair domain (`1 <= hm_w < 0x7C00`, `1 <= hm_x < 0x7C00`) after
    the `hm >= 0x7C00` non-finite guard and `hm == 0` zero skip in `gemv_fp16_fast.comp:827-833`. -/
def ValidFiniteNzFp16Pair (q : Fp16CsrPair) : Prop :=
  1 ≤ (q.hw &&& 0x7FFF) ∧ (q.hw &&& 0x7FFF) < 0x7C00 ∧
  1 ≤ (q.hx &&& 0x7FFF) ∧ (q.hx &&& 0x7FFF) < 0x7C00

/-- Single-element `(-48, -19)` two-window `int64` update matching `accum_packed_csr_fp16_two_win_i64`
    (`gemv_fp16_fast.comp:841-847`). -/
def fp16TwoWinStep (acc : Int × Int) (q : Fp16CsrPair) : Int × Int :=
  let p := fp16PairProd q.hw q.hx
  let ep := fp16PairExp q.hw q.hx
  if ep < -19 then
    (acc.1 + p * ((2 ^ (ep + 48).toNat : Nat) : Int), acc.2)
  else
    (acc.1, acc.2 + p * ((2 ^ (ep + 19).toNat : Nat) : Int))

/-- Two-window `(v_lo, v_hi)` accumulation over an arbitrary list of finite non-zero `FP16` pairs. -/
def fp16TwoWinAccum (pairs : List Fp16CsrPair) : Int × Int :=
  pairs.foldl fp16TwoWinStep (0, 0)

/-- Exact infinite-precision integer sum scaled at exponent `-48` (`∑_i p_i * 2^(ep_i + 48)`). -/
def fp16ExactScaledSumAtNeg48 (pairs : List Fp16CsrPair) : Int :=
  pairs.foldl (fun s q =>
    s + fp16PairProd q.hw q.hx * ((2 ^ (fp16PairExp q.hw q.hx + 48).toNat : Nat) : Int)) 0

/-- Exact lane-`0` canonicalizer and merge matching `gemv_fp16_fast.comp:911-915`:
    `ca = canonicalize(from_i64(v_lo, -48))`; if `v_hi != 0`, `chi = canonicalize(from_i64(v_hi, -19))`,
    `ca = is_zero(ca.acc) ? chi : merge(chi, ca)`. -/
def fp16TwoWinFinalize (vLo vHi : Int) : StickyAccI64State :=
  let ca := stickyAccI64Canonicalize ⟨vLo, -48⟩
  if vHi == 0 then ca
  else
    let chi := stickyAccI64Canonicalize ⟨vHi, -19⟩
    if ca.acc == 0 then chi else stickyAccI64MergeU64 chi ca

private theorem fp16_mag_u11_exp_spec (hm : Nat) (hLo : 1 ≤ hm) (hHi : hm < 0x7C00) :
    let er := hm / 1024
    (er = 0 → fp16U11 hm = hm ∧ fp16Exp2 hm = -24 ∧ 1 ≤ fp16U11 hm ∧ fp16U11 hm ≤ 1023) ∧
    (er ≠ 0 → 1 ≤ er ∧ er ≤ 30 ∧ fp16U11 hm = 1024 + hm % 1024 ∧
      fp16Exp2 hm = (er : Int) - 25 ∧ 1024 ≤ fp16U11 hm ∧ fp16U11 hm ≤ 2047) ∧
    1 ≤ fp16U11 hm ∧ fp16U11 hm ≤ 2047 ∧ -24 ≤ fp16Exp2 hm ∧ fp16Exp2 hm ≤ 5 := by
  dsimp only []
  have hShr : hm >>> 10 = hm / 1024 := Nat.shiftRight_eq_div_pow hm 10
  have hAnd : hm &&& 0x3FF = hm % 1024 := by
    change hm &&& (2 ^ 10 - 1) = hm % 2 ^ 10
    exact Nat.and_two_pow_sub_one_eq_mod hm 10
  have hOr : 0x400 ||| (hm % 1024) = 1024 + hm % 1024 := by
    have h := shiftLeft_or_eq_mul_add 1 (hm % 1024) 10 (Nat.mod_lt hm (by decide))
    simpa using h
  have hU11Eq : fp16U11 hm = if (hm / 1024) == 0 then hm else 1024 + hm % 1024 := by
    unfold fp16U11; rw [hShr, hAnd, hOr]
  have hExpEq : fp16Exp2 hm = if (hm / 1024) == 0 then -24 else ((hm / 1024 : Nat) : Int) - 25 := by
    unfold fp16Exp2; rw [hShr]
  by_cases hEr0 : hm / 1024 = 0
  · have hb0 : (hm / 1024 == 0) = true := beq_iff_eq.mpr hEr0
    have hU : fp16U11 hm = hm := by rw [hU11Eq, hb0]; rfl
    have hE : fp16Exp2 hm = -24 := by rw [hExpEq, hb0]; rfl
    exact ⟨fun _ => ⟨hU, hE, by rw [hU]; exact hLo, by rw [hU]; omega⟩,
           fun hNe => False.elim (hNe hEr0),
           by rw [hU]; exact hLo, by rw [hU]; omega, by rw [hE]; omega, by rw [hE]; omega⟩
  · have hb0 : (hm / 1024 == 0) = false := beq_false_of_ne hEr0
    have hU : fp16U11 hm = 1024 + hm % 1024 := by rw [hU11Eq, hb0]; rfl
    have hE : fp16Exp2 hm = ((hm / 1024 : Nat) : Int) - 25 := by rw [hExpEq, hb0]; rfl
    have hModLt : hm % 1024 < 1024 := Nat.mod_lt hm (by decide)
    exact ⟨fun hZ => False.elim (hEr0 hZ),
           fun _ => ⟨by omega, by omega, hU, hE, by rw [hU]; omega, by rw [hU]; omega⟩,
           by rw [hU]; omega, by rw [hU]; omega, by rw [hE]; omega, by rw [hE]; omega⟩

/-- Single-pair `22`-bit product, `[-48, +10]` exponent range, `< 2^50` / `< 2^51` shifted term
    bounds, and exact `-48`-scaled step additivity for `fp16TwoWinStep`. -/
theorem fp16TwoWinStep_bounds_and_scaled_eq (q : Fp16CsrPair) (hValid : ValidFiniteNzFp16Pair q)
    (lo0 hi0 : Int) :
    let hmw := q.hw &&& 0x7FFF
    let hmx := q.hx &&& 0x7FFF
    let u11w := fp16U11 hmw
    let u11x := fp16U11 hmx
    let p := fp16PairProd q.hw q.hx
    let ep := fp16PairExp q.hw q.hx
    let (lo1, hi1) := fp16TwoWinStep (lo0, hi0) q
    1 ≤ u11w * u11x ∧ u11w * u11x ≤ 4190209 ∧ u11w * u11x < 2 ^ 22 ∧
    -48 ≤ ep ∧ ep ≤ 10 ∧ 0 ≤ ep + 48 ∧
    0 < p.natAbs ∧ p.natAbs = u11w * u11x ∧ p.natAbs < 2 ^ 22 ∧ (bv32OfSigned p).toInt = p ∧
    (ep < -19 →
      let shLo := (ep + 48).toNat
      let tLo := p * ((2 ^ shLo : Nat) : Int)
      shLo ≤ 28 ∧ (shLo : Int) = ep + 48 ∧
      tLo.natAbs ≤ 4190209 * 2 ^ 28 ∧ tLo.natAbs < 2 ^ 50 ∧ (bv64OfSigned tLo).toInt = tLo) ∧
    (¬ (ep < -19) →
      let shHi := (ep + 19).toNat
      let tHi := p * ((2 ^ shHi : Nat) : Int)
      shHi ≤ 29 ∧ (shHi : Int) = ep + 19 ∧
      tHi.natAbs ≤ 4190209 * 2 ^ 29 ∧ tHi.natAbs < 2 ^ 51 ∧ (bv64OfSigned tHi).toInt = tHi) ∧
    lo1.natAbs ≤ lo0.natAbs + 4190209 * 2 ^ 28 ∧
    hi1.natAbs ≤ hi0.natAbs + 4190209 * 2 ^ 29 ∧
    lo1 + hi1 * ((2 ^ 29 : Nat) : Int) =
      (lo0 + hi0 * ((2 ^ 29 : Nat) : Int)) + p * ((2 ^ (ep + 48).toNat : Nat) : Int) := by
  dsimp only []
  have hW := fp16_mag_u11_exp_spec (q.hw &&& 0x7FFF) hValid.1 hValid.2.1
  have hX := fp16_mag_u11_exp_spec (q.hx &&& 0x7FFF) hValid.2.2.1 hValid.2.2.2
  have hEpDef : fp16PairExp q.hw q.hx = fp16Exp2 (q.hw &&& 0x7FFF) + fp16Exp2 (q.hx &&& 0x7FFF) := rfl
  have hSgnAbs : (fp16PairSign q.hw q.hx).natAbs = 1 := by
    unfold fp16PairSign; split <;> rfl
  have hpAbs0 : (fp16PairProd q.hw q.hx).natAbs =
      fp16U11 (q.hw &&& 0x7FFF) * fp16U11 (q.hx &&& 0x7FFF) := by
    unfold fp16PairProd
    rw [Int.natAbs_mul, hSgnAbs, Nat.one_mul, Int.natAbs_natCast]
  generalize hu11w : fp16U11 (q.hw &&& 0x7FFF) = u11w at hW hpAbs0 ⊢
  generalize hu11x : fp16U11 (q.hx &&& 0x7FFF) = u11x at hX hpAbs0 ⊢
  generalize hp : fp16PairProd q.hw q.hx = p at hpAbs0 ⊢
  generalize hep : fp16PairExp q.hw q.hx = ep at hEpDef ⊢
  have hProdLo : 1 ≤ u11w * u11x := Nat.mul_pos hW.2.2.1 hX.2.2.1
  have hProdHi : u11w * u11x ≤ 4190209 := by
    have h := Nat.mul_le_mul hW.2.2.2.1 hX.2.2.2.1
    omega
  have hProdLt22 : u11w * u11x < 2 ^ 22 := by omega
  have hEpLo : -48 ≤ ep := by omega
  have hEpHi : ep ≤ 10 := by omega
  have hpBv32 : (bv32OfSigned p).toInt = p :=
    bv32OfSigned_toInt_exact p (by omega) (by omega)
  have hBranchLo : ep < -19 →
      (ep + 48).toNat ≤ 28 ∧ ((ep + 48).toNat : Int) = ep + 48 ∧
      (p * ((2 ^ (ep + 48).toNat : Nat) : Int)).natAbs ≤ 4190209 * 2 ^ 28 ∧
      (p * ((2 ^ (ep + 48).toNat : Nat) : Int)).natAbs < 2 ^ 50 ∧
      (bv64OfSigned (p * ((2 ^ (ep + 48).toNat : Nat) : Int))).toInt =
        p * ((2 ^ (ep + 48).toNat : Nat) : Int) := by
    intro hLt
    have hShLe : (ep + 48).toNat ≤ 28 := by omega
    have hPowLe : 2 ^ (ep + 48).toNat ≤ 2 ^ 28 := Nat.pow_le_pow_right (by omega) hShLe
    have htAbs : (p * ((2 ^ (ep + 48).toNat : Nat) : Int)).natAbs ≤ 4190209 * 2 ^ 28 := by
      rw [Int.natAbs_mul, hpAbs0, Int.natAbs_natCast]
      exact Nat.mul_le_mul hProdHi hPowLe
    generalize p * ((2 ^ (ep + 48).toNat : Nat) : Int) = tLo at htAbs ⊢
    exact ⟨hShLe, by omega, htAbs, by omega, bv64OfSigned_toInt_exact tLo (by omega) (by omega)⟩
  have hBranchHi : ¬ (ep < -19) →
      (ep + 19).toNat ≤ 29 ∧ ((ep + 19).toNat : Int) = ep + 19 ∧
      (p * ((2 ^ (ep + 19).toNat : Nat) : Int)).natAbs ≤ 4190209 * 2 ^ 29 ∧
      (p * ((2 ^ (ep + 19).toNat : Nat) : Int)).natAbs < 2 ^ 51 ∧
      (bv64OfSigned (p * ((2 ^ (ep + 19).toNat : Nat) : Int))).toInt =
        p * ((2 ^ (ep + 19).toNat : Nat) : Int) := by
    intro hGe
    have hShLe : (ep + 19).toNat ≤ 29 := by omega
    have hPowLe : 2 ^ (ep + 19).toNat ≤ 2 ^ 29 := Nat.pow_le_pow_right (by omega) hShLe
    have htAbs : (p * ((2 ^ (ep + 19).toNat : Nat) : Int)).natAbs ≤ 4190209 * 2 ^ 29 := by
      rw [Int.natAbs_mul, hpAbs0, Int.natAbs_natCast]
      exact Nat.mul_le_mul hProdHi hPowLe
    generalize p * ((2 ^ (ep + 19).toNat : Nat) : Int) = tHi at htAbs ⊢
    exact ⟨hShLe, by omega, htAbs, by omega, bv64OfSigned_toInt_exact tHi (by omega) (by omega)⟩
  have hStepDef : fp16TwoWinStep (lo0, hi0) q =
      if ep < -19 then (lo0 + p * ((2 ^ (ep + 48).toNat : Nat) : Int), hi0)
      else (lo0, hi0 + p * ((2 ^ (ep + 19).toNat : Nat) : Int)) := by
    unfold fp16TwoWinStep
    dsimp only []
    rw [hp, hep]
  have hStep :
      (fp16TwoWinStep (lo0, hi0) q).1.natAbs ≤ lo0.natAbs + 4190209 * 2 ^ 28 ∧
      (fp16TwoWinStep (lo0, hi0) q).2.natAbs ≤ hi0.natAbs + 4190209 * 2 ^ 29 ∧
      (fp16TwoWinStep (lo0, hi0) q).1 + (fp16TwoWinStep (lo0, hi0) q).2 * ((2 ^ 29 : Nat) : Int) =
        (lo0 + hi0 * ((2 ^ 29 : Nat) : Int)) + p * ((2 ^ (ep + 48).toNat : Nat) : Int) := by
    rw [hStepDef]
    by_cases hLt : ep < -19
    · simp only [hLt, ↓reduceIte]
      have hB := (hBranchLo hLt).2.2.1
      have hAddAbs := Int.natAbs_add_le lo0 (p * ((2 ^ (ep + 48).toNat : Nat) : Int))
      generalize p * ((2 ^ (ep + 48).toNat : Nat) : Int) = tLo at hB hAddAbs ⊢
      exact ⟨by omega, by omega, by omega⟩
    · simp only [hLt, ↓reduceIte]
      have hB := (hBranchHi hLt).2.2.1
      have hAddAbs := Int.natAbs_add_le hi0 (p * ((2 ^ (ep + 19).toNat : Nat) : Int))
      have hExpSplit : (ep + 48).toNat = (ep + 19).toNat + 29 := by omega
      have hPowSplit : ((2 ^ (ep + 48).toNat : Nat) : Int) =
          ((2 ^ (ep + 19).toNat : Nat) : Int) * ((2 ^ 29 : Nat) : Int) := by
        rw [hExpSplit, Nat.pow_add, Int.natCast_mul]
      rw [hPowSplit, ← Int.mul_assoc]
      generalize p * ((2 ^ (ep + 19).toNat : Nat) : Int) = tHi at hB hAddAbs ⊢
      exact ⟨by omega, by omega, by omega⟩
  exact ⟨hProdLo, hProdHi, hProdLt22, hEpLo, hEpHi, by omega,
         by omega, hpAbs0, by omega, hpBv32, hBranchLo, hBranchHi,
         hStep.1, hStep.2.1, hStep.2.2⟩

private theorem fp16TwoWinFold_aux :
    ∀ (xs : List Fp16CsrPair) (lo0 hi0 s0 : Int),
      (∀ q ∈ xs, ValidFiniteNzFp16Pair q) →
      lo0 + hi0 * ((2 ^ 29 : Nat) : Int) = s0 →
      let (vLo, vHi) := xs.foldl fp16TwoWinStep (lo0, hi0)
      let sEnd := xs.foldl (fun s q =>
        s + fp16PairProd q.hw q.hx * ((2 ^ (fp16PairExp q.hw q.hx + 48).toNat : Nat) : Int)) s0
      vLo.natAbs ≤ lo0.natAbs + xs.length * (4190209 * 2 ^ 28) ∧
      vHi.natAbs ≤ hi0.natAbs + xs.length * (4190209 * 2 ^ 29) ∧
      vLo + vHi * ((2 ^ 29 : Nat) : Int) = sEnd := by
  intro xs
  induction xs with
  | nil =>
    intro lo0 hi0 s0 _ hInit
    dsimp only [List.foldl, List.length]
    exact ⟨by omega, by omega, hInit⟩
  | cons q rest ih =>
    intro lo0 hi0 s0 hAll hInit
    have hQ : ValidFiniteNzFp16Pair q := hAll q (List.Mem.head rest)
    have hRest : ∀ r ∈ rest, ValidFiniteNzFp16Pair r :=
      fun r hr => hAll r (List.Mem.tail q hr)
    have hStep := fp16TwoWinStep_bounds_and_scaled_eq q hQ lo0 hi0
    dsimp only [] at hStep
    rcases hPair : fp16TwoWinStep (lo0, hi0) q with ⟨lo1, hi1⟩
    rw [hPair] at hStep
    dsimp only [] at hStep
    let s1 := s0 + fp16PairProd q.hw q.hx * ((2 ^ (fp16PairExp q.hw q.hx + 48).toNat : Nat) : Int)
    have hInit1 : lo1 + hi1 * ((2 ^ 29 : Nat) : Int) = s1 := by
      dsimp only [s1]
      rw [← hInit]
      exact hStep.2.2.2.2.2.2.2.2.2.2.2.2.2.2
    have hLo1 : lo1.natAbs ≤ lo0.natAbs + 4190209 * 2 ^ 28 := hStep.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hHi1 : hi1.natAbs ≤ hi0.natAbs + 4190209 * 2 ^ 29 := hStep.2.2.2.2.2.2.2.2.2.2.2.2.2.1
    have hSub := ih lo1 hi1 s1 hRest hInit1
    dsimp only [] at hSub
    simp only [List.foldl_cons, List.length_cons, hPair]
    rcases hEndPair : List.foldl fp16TwoWinStep (lo1, hi1) rest with ⟨endLo, endHi⟩
    rw [hEndPair] at hSub
    dsimp only [] at hSub ⊢
    have hMulLo : (rest.length + 1) * (4190209 * 2 ^ 28) =
        4190209 * 2 ^ 28 + rest.length * (4190209 * 2 ^ 28) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    have hMulHi : (rest.length + 1) * (4190209 * 2 ^ 29) =
        4190209 * 2 ^ 29 + rest.length * (4190209 * 2 ^ 29) := by
      rw [Nat.add_mul, Nat.one_mul, Nat.add_comm]
    exact ⟨by omega, by omega, hSub.2.2⟩

private theorem stickySignMag_fits_absSum (hiAcc loAcc : Int) (d : Nat)
    (hFits : (stickySignMagMergeCore 62 hiAcc loAcc d).fits = true) :
    (stickySignMagMergeCore 62 hiAcc loAcc d).shHi = d ∧
    (stickySignMagMergeCore 62 hiAcc loAcc d).absSum =
      (hiAcc * ((2 ^ d : Nat) : Int) + loAcc).natAbs := by
  have hdLe : d ≤ (if natMsb hiAcc.natAbs < 62 - 2 then 62 - 2 - natMsb hiAcc.natAbs else 0) :=
    of_decide_eq_true hFits
  have hSh : (stickySignMagMergeCore 62 hiAcc loAcc d).shHi = d := by
    unfold stickySignMagMergeCore
    simp [decide_eq_true hdLe]
  refine ⟨hSh, ?_⟩
  unfold stickySignMagMergeCore
  simp only [decide_eq_true hdLe, ↓reduceIte]
  have hHiMul : hiAcc * ((2 ^ d : Nat) : Int) =
      if hiAcc < 0 then -((hiAcc.natAbs * 2 ^ d : Nat) : Int) else ((hiAcc.natAbs * 2 ^ d : Nat) : Int) := by
    by_cases hN : hiAcc < 0
    · simp only [hN, ↓reduceIte, Int.natCast_mul]
      have hEq : (hiAcc.natAbs : Int) = -hiAcc := by omega
      rw [hEq, Int.neg_mul, Int.neg_neg]
    · simp only [hN, ↓reduceIte, Int.natCast_mul]
      have hEq : (hiAcc.natAbs : Int) = hiAcc := by omega
      rw [hEq]
  rw [hHiMul]
  generalize hiAcc.natAbs * 2 ^ d = hm
  by_cases hN1 : hiAcc < 0 <;> by_cases hN2 : loAcc < 0
  · simp only [hN1, hN2, decide_true, beq_self_eq_true, ↓reduceIte]; omega
  · simp only [hN1, hN2, decide_true, decide_false,
               show (true == false) = false by decide, Bool.false_eq_true, ↓reduceIte]
    split <;> omega
  · simp only [hN1, hN2, decide_false, decide_true,
               show (false == true) = false by decide, Bool.false_eq_true, ↓reduceIte]
    split <;> omega
  · simp only [hN1, hN2, decide_false, beq_self_eq_true, ↓reduceIte]; omega

private theorem orderedMerge_at_base_exact (eBase : Int) (hi lo : StickyAccI64State) (exactSum : Int)
    (hHiNe : hi.acc ≠ 0) (hHiLt : hi.acc.natAbs < 2 ^ 62) (hLoLt : lo.acc.natAbs < 2 ^ 62)
    (hLoLeHi : lo.exp2 ≤ hi.exp2) (hLoGeBase : eBase ≤ lo.exp2)
    (hSumScaled : (hi.acc * ((2 ^ (hi.exp2 - lo.exp2).toNat : Nat) : Int) + lo.acc) *
      ((2 ^ (lo.exp2 - eBase).toNat : Nat) : Int) = exactSum) :
    let d : Nat := (hi.exp2 - lo.exp2).toNat
    let r := stickySignMagMergeCore 62 hi.acc lo.acc d
    let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
    let out := if r.normMag == 0 then stickyAccI64Zero
               else stickyAccI64Canonicalize ⟨r.normSum, eOut + (r.shrOvf : Int)⟩
    (out.acc = 0 ↔ exactSum = 0) ∧
    (∃ k : Nat,
      (stickyShr k exactSum).natAbs < i64WindowLimit ∧
      out = stickyAccI64Canonicalize ⟨stickyShr k exactSum, eBase + (k : Int)⟩ ∧
      (∀ K : Int, 0 < K →
        rneGridIndex (2 * K) (stickyShr k exactSum) =
          rneGridIndex ((2 * K) * ((2 ^ k : Nat) : Int)) exactSum)) ∧
    (natMsb hi.acc.natAbs < 60 → d ≤ 60 - natMsb hi.acc.natAbs → exactSum.natAbs < i64WindowLimit →
      r.fits = true ∧ r.shrOvf = 0 ∧ out = stickyAccI64Canonicalize ⟨exactSum, eBase⟩) := by
  dsimp only []
  generalize hdDef : (hi.exp2 - lo.exp2).toNat = d at hSumScaled ⊢
  generalize heLoDef : (lo.exp2 - eBase).toNat = eLoOff at hSumScaled ⊢
  have hdInt : (d : Int) = hi.exp2 - lo.exp2 := by omega
  have heLoInt : (eLoOff : Int) = lo.exp2 - eBase := by omega
  have hCore := stickySignMagMergeCore_exact 62 (by decide) hi.acc lo.acc hHiNe hHiLt hLoLt d
  dsimp only [] at hCore
  have hHeadroomDef : (stickySignMagMergeCore 62 hi.acc lo.acc d).headroom =
      (if natMsb hi.acc.natAbs < 60 then 60 - natMsb hi.acc.natAbs else 0) := rfl
  have hFitsDef : (stickySignMagMergeCore 62 hi.acc lo.acc d).fits =
      decide (d ≤ (stickySignMagMergeCore 62 hi.acc lo.acc d).headroom) := rfl
  have hShHiDef : (stickySignMagMergeCore 62 hi.acc lo.acc d).shHi =
      (if (stickySignMagMergeCore 62 hi.acc lo.acc d).fits then d
       else (stickySignMagMergeCore 62 hi.acc lo.acc d).headroom + 1) := rfl
  have hShrOvfDef : (stickySignMagMergeCore 62 hi.acc lo.acc d).shrOvf =
      (if 2 ^ 63 ≤ (stickySignMagMergeCore 62 hi.acc lo.acc d).absSum then 2
       else if 2 ^ 62 ≤ (stickySignMagMergeCore 62 hi.acc lo.acc d).absSum then 1 else 0) := rfl
  have hFitsAbs : (stickySignMagMergeCore 62 hi.acc lo.acc d).fits = true →
      (stickySignMagMergeCore 62 hi.acc lo.acc d).shHi = d ∧
      (stickySignMagMergeCore 62 hi.acc lo.acc d).absSum =
        (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs :=
    stickySignMag_fits_absSum hi.acc lo.acc d
  generalize hrDef : stickySignMagMergeCore 62 hi.acc lo.acc d = r at hCore hHeadroomDef hFitsDef hShHiDef hShrOvfDef hFitsAbs ⊢
  let mShift : Nat := d - r.shHi + r.shrOvf
  let kTot : Nat := mShift + eLoOff
  have hShLeD : r.shHi ≤ d := hCore.1
  have hNormLt62 : r.normMag < 2 ^ 62 := hCore.2.2.2.2.2.2.2.2.1
  have hNormAbs : r.normSum.natAbs = r.normMag := hCore.2.2.2.2.2.2.2.2.2.1
  have hNormSticky : r.normSum = stickyShr mShift (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) :=
    hCore.2.2.2.2.2.2.2.2.2.2
  have hNormEq : r.normSum = stickyShr kTot exactSum := by
    rw [← hSumScaled, hNormSticky]
    exact (stickyShr_mul_two_pow mShift eLoOff (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc)).symm
  have hExpTot : (if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1) + (r.shrOvf : Int) =
      eBase + (kTot : Int) := by
    dsimp only [kTot, mShift]
    by_cases hf : r.fits = true
    · have hShD : r.shHi = d := by rw [hShHiDef, hf]; simp
      simp only [hf, ↓reduceIte, hShD, Nat.sub_self, Nat.zero_add]
      omega
    · have hfF : r.fits = false := Bool.eq_false_iff.mpr hf
      have hShHr : r.shHi = r.headroom + 1 := by rw [hShHiDef, hfF]; simp
      simp only [hfF, Bool.false_eq_true, ↓reduceIte]
      omega
  have hNormBnd : (stickyShr kTot exactSum).natAbs < i64WindowLimit := by
    unfold i64WindowLimit
    rw [← hNormEq, hNormAbs]
    exact hNormLt62
  have hOutEq :
      (if r.normMag == 0 then stickyAccI64Zero
       else stickyAccI64Canonicalize ⟨r.normSum, (if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1) + (r.shrOvf : Int)⟩) =
        stickyAccI64Canonicalize ⟨stickyShr kTot exactSum, eBase + (kTot : Int)⟩ := by
    rw [← hNormEq, ← hExpTot]
    by_cases hZ : r.normMag = 0
    · have hNS0 : r.normSum = 0 := by omega
      simp only [beq_iff_eq.mpr hZ, ↓reduceIte, hNS0]
      unfold stickyAccI64Canonicalize
      simp
    · simp only [beq_false_of_ne hZ, Bool.false_eq_true, ↓reduceIte]
  have hZeroIff :
      (if r.normMag == 0 then stickyAccI64Zero
       else stickyAccI64Canonicalize ⟨r.normSum, (if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1) + (r.shrOvf : Int)⟩).acc = 0 ↔
        exactSum = 0 := by
    rw [hOutEq]
    have hCSpec := stickyAccI64Canonicalize_spec ⟨stickyShr kTot exactSum, eBase + (kTot : Int)⟩ hNormBnd
    exact hCSpec.2.1.symm.trans (stickyShr_eq_zero_iff kTot exactSum)
  refine ⟨hZeroIff,
          ⟨kTot, hNormBnd, hOutEq,
           fun K hKPos => (rneGridIndex_stickyShr_exact K hKPos kTot exactSum).symm⟩, ?_⟩
  intro hMsbLt60 hdFits hExBnd
  have hHrEq : r.headroom = 60 - natMsb hi.acc.natAbs := by
    rw [hHeadroomDef]; simp [hMsbLt60]
  have hFitsTrue : r.fits = true := by
    rw [hFitsDef, hHrEq]; exact decide_eq_true hdFits
  have hFA := hFitsAbs hFitsTrue
  have hAbsLt62 : r.absSum < 2 ^ 62 := by
    have hMulAbs : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs * 2 ^ eLoOff = exactSum.natAbs := by
      have h := congrArg Int.natAbs hSumScaled
      simpa [Int.natAbs_mul] using h
    have hLe : (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs ≤
        (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc).natAbs * 2 ^ eLoOff :=
      Nat.le_mul_of_pos_right _ (Nat.two_pow_pos eLoOff)
    rw [hFA.2]
    unfold i64WindowLimit at hExBnd
    omega
  have hShrOvf0 : r.shrOvf = 0 := by
    rw [hShrOvfDef]
    have h1 : ¬ (2 ^ 63 ≤ r.absSum) := by omega
    have h2 : ¬ (2 ^ 62 ≤ r.absSum) := by omega
    simp [h1, h2]
  have hmShift0 : mShift = 0 := by dsimp only [mShift]; omega
  have hkTotEq : kTot = eLoOff := by dsimp only [kTot]; rw [hmShift0, Nat.zero_add]
  have hShr0 : stickyShr 0 (hi.acc * ((2 ^ d : Nat) : Int) + lo.acc) =
      hi.acc * ((2 ^ d : Nat) : Int) + lo.acc := by
    unfold stickyShr
    change (if _ % 1 == 0 then _ / 1 else _) = _
    rw [Int.emod_one, Int.ediv_one]; rfl
  have hShrEx : stickyShr kTot exactSum = hi.acc * ((2 ^ d : Nat) : Int) + lo.acc := by
    rw [← hNormEq, hNormSticky, hmShift0, hShr0]
  refine ⟨hFitsTrue, hShrOvf0, ?_⟩
  rw [hOutEq, hShrEx, hkTotEq]
  exact stickyAccI64Canonicalize_eq_of_dyadic_eq
    ⟨hi.acc * ((2 ^ d : Nat) : Int) + lo.acc, eBase + (eLoOff : Int)⟩
    ⟨exactSum, eBase⟩ eLoOff 0
    (by rw [← hShrEx, ← hkTotEq]; exact hNormBnd) hExBnd
    (by rw [hSumScaled, show ((2 ^ 0 : Nat) : Int) = 1 from rfl, Int.mul_one])
    (by dsimp only []; omega)

private theorem orderedMerge_twoWin_exact (hi lo : StickyAccI64State) (exactSum : Int)
    (hHiNe : hi.acc ≠ 0) (hHiLt : hi.acc.natAbs < 2 ^ 62) (hLoLt : lo.acc.natAbs < 2 ^ 62)
    (hLoLeHi : lo.exp2 ≤ hi.exp2) (hLoGe48 : -48 ≤ lo.exp2)
    (hSumScaled : (hi.acc * ((2 ^ (hi.exp2 - lo.exp2).toNat : Nat) : Int) + lo.acc) *
      ((2 ^ (lo.exp2 + 48).toNat : Nat) : Int) = exactSum) :
    let d : Nat := (hi.exp2 - lo.exp2).toNat
    let r := stickySignMagMergeCore 62 hi.acc lo.acc d
    let eOut : Int := if r.fits then lo.exp2 else hi.exp2 - (r.headroom : Int) - 1
    let out := if r.normMag == 0 then stickyAccI64Zero
               else stickyAccI64Canonicalize ⟨r.normSum, eOut + (r.shrOvf : Int)⟩
    (out.acc = 0 ↔ exactSum = 0) ∧
    (∃ k : Nat,
      (stickyShr k exactSum).natAbs < i64WindowLimit ∧
      out = stickyAccI64Canonicalize ⟨stickyShr k exactSum, -48 + (k : Int)⟩ ∧
      (∀ K : Int, 0 < K →
        rneGridIndex (2 * K) (stickyShr k exactSum) =
          rneGridIndex ((2 * K) * ((2 ^ k : Nat) : Int)) exactSum)) ∧
    (natMsb hi.acc.natAbs < 60 → d ≤ 60 - natMsb hi.acc.natAbs → exactSum.natAbs < i64WindowLimit →
      out = stickyAccI64Canonicalize ⟨exactSum, -48⟩) := by
  have hSub48 : lo.exp2 - (-48) = lo.exp2 + 48 := by omega
  have hGen := orderedMerge_at_base_exact (-48) hi lo exactSum hHiNe hHiLt hLoLt hLoLeHi hLoGe48
    (by rw [hSub48]; exact hSumScaled)
  dsimp only [] at hGen ⊢
  exact ⟨hGen.1, hGen.2.1, fun h1 h2 h3 => (hGen.2.2 h1 h2 h3).2.2⟩

/-- Exact specification of `fp16TwoWinFinalize` (`gemv_fp16_fast.comp:911-915`):
    1. Matches `stickyAccI64MergeU64 (stickyAccI64Canonicalize ⟨vHi, -19⟩) (stickyAccI64Canonicalize ⟨vLo, -48⟩)`
       across ALL zero/non-zero combinations (`vLo = 0` with `chi`, `vHi = 0`, and opposite-sign cancellation to `⟨0, 0⟩`),
    2. Satisfies `StickyAccI64Canonical` and `(res.acc = 0 ↔ vLo + vHi * 2^29 = 0)`,
    3. Equals a single-step `stickyShr k (vLo + vHi * 2^29)` canonicalization (`0` intermediate rounding drift,
       preserving exact single-step `rneGridIndex` across all rounding grids `2 * K`),
    4. Whenever `|vHi| < 2^32`, `|vLo| < 2^60`, and `|vLo + vHi * 2^29| < 2^62`, equals the un-shifted
       exact canonicalization `stickyAccI64Canonicalize ⟨vLo + vHi * 2^29, -48⟩` (`k = 0`). -/
theorem fp16TwoWinFinalize_spec (vLo vHi : Int)
    (hLo : vLo.natAbs < i64WindowLimit) (hHi : vHi.natAbs < i64WindowLimit) :
    let exactSum : Int := vLo + vHi * ((2 ^ 29 : Nat) : Int)
    let chi := stickyAccI64Canonicalize ⟨vHi, -19⟩
    let ca := stickyAccI64Canonicalize ⟨vLo, -48⟩
    let res := fp16TwoWinFinalize vLo vHi
    chi.acc.natAbs < i64WindowLimit ∧
    ca.acc.natAbs < i64WindowLimit ∧
    res = stickyAccI64MergeU64 chi ca ∧
    StickyAccI64Canonical res ∧
    (res.acc = 0 ↔ exactSum = 0) ∧
    (∃ k : Nat,
      (stickyShr k exactSum).natAbs < i64WindowLimit ∧
      res = stickyAccI64Canonicalize ⟨stickyShr k exactSum, -48 + (k : Int)⟩ ∧
      (∀ K : Int, 0 < K →
        rneGridIndex (2 * K) (stickyShr k exactSum) =
          rneGridIndex ((2 * K) * ((2 ^ k : Nat) : Int)) exactSum)) ∧
    (vHi.natAbs < 2 ^ 32 → vLo.natAbs < 2 ^ 60 → exactSum.natAbs < i64WindowLimit →
      res = stickyAccI64Canonicalize ⟨exactSum, -48⟩) := by
  dsimp only []
  have hChiSpec := stickyAccI64Canonicalize_spec ⟨vHi, -19⟩ hHi
  have hCaSpec := stickyAccI64Canonicalize_spec ⟨vLo, -48⟩ hLo
  dsimp only [] at hChiSpec hCaSpec
  have hFinDef : fp16TwoWinFinalize vLo vHi =
      (if vHi == 0 then stickyAccI64Canonicalize ⟨vLo, -48⟩
       else if (stickyAccI64Canonicalize ⟨vLo, -48⟩).acc == 0 then stickyAccI64Canonicalize ⟨vHi, -19⟩
       else stickyAccI64MergeU64 (stickyAccI64Canonicalize ⟨vHi, -19⟩) (stickyAccI64Canonicalize ⟨vLo, -48⟩)) := rfl
  generalize hChiDef : stickyAccI64Canonicalize ⟨vHi, -19⟩ = chi at hChiSpec hFinDef ⊢
  generalize hCaDef : stickyAccI64Canonicalize ⟨vLo, -48⟩ = ca at hCaSpec hFinDef ⊢
  generalize hExDef : vLo + vHi * ((2 ^ 29 : Nat) : Int) = exactSum at ⊢
  have hEqMerge : fp16TwoWinFinalize vLo vHi = stickyAccI64MergeU64 chi ca := by
    rw [hFinDef]
    by_cases hvHi0 : vHi = 0
    · have hbHi : (vHi == 0) = true := beq_iff_eq.mpr hvHi0
      have hChi0 : chi.acc = 0 := hChiSpec.2.1.mp hvHi0
      simp only [hbHi, ↓reduceIte]
      unfold stickyAccI64MergeU64
      simp only [beq_iff_eq.mpr hChi0, ↓reduceIte]
      exact (stickyAccI64Canonicalize_idem ca hCaSpec.1).symm
    · have hbHi : (vHi == 0) = false := beq_false_of_ne hvHi0
      have hChiNe : chi.acc ≠ 0 := fun hZ => hvHi0 (hChiSpec.2.1.mpr hZ)
      simp only [hbHi, Bool.false_eq_true, ↓reduceIte]
      by_cases hCa0 : ca.acc = 0
      · simp only [beq_iff_eq.mpr hCa0, ↓reduceIte]
        unfold stickyAccI64MergeU64
        simp only [beq_false_of_ne hChiNe, beq_iff_eq.mpr hCa0, Bool.false_eq_true, ↓reduceIte]
        exact (stickyAccI64Canonicalize_idem chi hChiSpec.1).symm
      · simp only [beq_false_of_ne hCa0, Bool.false_eq_true, ↓reduceIte]
  have hMergeSpec := stickyAccI64MergeU64_spec chi ca hChiSpec.1.1 hCaSpec.1.1
  have hCanon : StickyAccI64Canonical (fp16TwoWinFinalize vLo vHi) := by
    rw [hEqMerge]; exact hMergeSpec.1
  have hShr0 : ∀ x : Int, stickyShr 0 x = x := by
    intro x; unfold stickyShr
    change (if x % 1 == 0 then x / 1 else _) = x
    rw [Int.emod_one, Int.ediv_one]; rfl
  refine ⟨hChiSpec.1.1, hCaSpec.1.1, hEqMerge, hCanon, ?_⟩
  by_cases hvHi0 : vHi = 0
  · have hExEq : exactSum = vLo := by omega
    have hFinEq : fp16TwoWinFinalize vLo vHi = ca := by
      rw [hFinDef]; simp [hvHi0]
    rw [hFinEq, hExEq]
    exact ⟨hCaSpec.2.1.symm,
           ⟨0, by rw [hShr0]; exact hLo, by rw [hShr0, ← hCaDef]; rfl,
            fun K _ => by rw [hShr0]; simp⟩,
           fun _ _ _ => hCaDef.symm⟩
  · by_cases hvLo0 : vLo = 0
    · have hExEq : exactSum = vHi * ((2 ^ 29 : Nat) : Int) := by omega
      have hCa0 : ca.acc = 0 := hCaSpec.2.1.mp hvLo0
      have hFinEq : fp16TwoWinFinalize vLo vHi = chi := by
        rw [hFinDef]; simp [beq_false_of_ne hvHi0, beq_iff_eq.mpr hCa0]
      have hShr29 : stickyShr 29 exactSum = vHi := by
        rw [hExEq]
        have h := stickyShr_mul_two_pow 0 29 vHi
        rw [Nat.zero_add, hShr0] at h
        exact h
      rw [hFinEq]
      refine ⟨?_, ⟨29, by rw [hShr29]; exact hHi, by rw [hShr29, ← hChiDef]; rfl,
              fun K hKPos => (rneGridIndex_stickyShr_exact K hKPos 29 exactSum).symm⟩, ?_⟩
      · constructor
        · intro hChi0
          exact False.elim (hvHi0 (hChiSpec.2.1.mpr hChi0))
        · intro hEx0
          have h0 : stickyShr 29 (0 : Int) = 0 := by unfold stickyShr; simp
          have h := congrArg (stickyShr 29) hEx0
          rw [hShr29, h0] at h
          exact False.elim (hvHi0 h)
      · intro _ _ hExBnd
        rw [← hChiDef]
        exact stickyAccI64Canonicalize_eq_of_dyadic_eq ⟨vHi, -19⟩ ⟨exactSum, -48⟩ 29 0 hHi hExBnd
          (by rw [hExEq, show ((2 ^ 0 : Nat) : Int) = 1 from rfl, Int.mul_one])
          (by dsimp only []; omega)
    · have hChiNe : chi.acc ≠ 0 := fun hZ => hvHi0 (hChiSpec.2.1.mpr hZ)
      have hCaNe : ca.acc ≠ 0 := fun hZ => hvLo0 (hCaSpec.2.1.mpr hZ)
      have hChiVal := hChiSpec.2.2 hvHi0
      have hCaVal := hCaSpec.2.2 hvLo0
      have hChiGe : -19 ≤ chi.exp2 := hChiVal.1
      have hCaGe : -48 ≤ ca.exp2 := hCaVal.1
      generalize htzHiDef : (chi.exp2 - (-19)).toNat = tzHi at hChiVal ⊢
      generalize htzLoDef : (ca.exp2 - (-48)).toNat = tzLo at hCaVal ⊢
      have htzHiInt : (tzHi : Int) = chi.exp2 + 19 := by omega
      have htzLoInt : (tzLo : Int) = ca.exp2 + 48 := by omega
      have hChiMul : chi.acc * ((2 ^ tzHi : Nat) : Int) = vHi := hChiVal.2
      have hCaMul : ca.acc * ((2 ^ tzLo : Nat) : Int) = vLo := hCaVal.2
      have hChiScaled : chi.acc * ((2 ^ (tzHi + 29) : Nat) : Int) = vHi * ((2 ^ 29 : Nat) : Int) := by
        rw [Nat.pow_add, Int.natCast_mul, ← Int.mul_assoc, hChiMul]
      have hMsbChiBound : vHi.natAbs < 2 ^ 32 → natMsb chi.acc.natAbs + tzHi ≤ 31 := by
        intro hHi32
        have hM1 := (natMsb_spec chi.acc.natAbs (Int.natAbs_pos.mpr hChiNe)).1
        have hAbsMul : chi.acc.natAbs * 2 ^ tzHi = vHi.natAbs := by
          have h := congrArg Int.natAbs hChiMul
          simpa [Int.natAbs_mul] using h
        have hPowLt : 2 ^ (natMsb chi.acc.natAbs + tzHi) < 2 ^ 32 := by
          rw [Nat.pow_add]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ tzHi) hM1) (by rw [hAbsMul]; exact hHi32)
        by_cases hGt32 : 32 ≤ natMsb chi.acc.natAbs + tzHi
        · exact False.elim (Nat.not_le_of_gt hPowLt (Nat.pow_le_pow_right (by omega) hGt32))
        · omega
      have hMsbCaBound : vLo.natAbs < 2 ^ 60 → natMsb ca.acc.natAbs + tzLo ≤ 59 := by
        intro hLo60
        have hM1 := (natMsb_spec ca.acc.natAbs (Int.natAbs_pos.mpr hCaNe)).1
        have hAbsMul : ca.acc.natAbs * 2 ^ tzLo = vLo.natAbs := by
          have h := congrArg Int.natAbs hCaMul
          simpa [Int.natAbs_mul] using h
        have hPowLt : 2 ^ (natMsb ca.acc.natAbs + tzLo) < 2 ^ 60 := by
          rw [Nat.pow_add]
          exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ tzLo) hM1) (by rw [hAbsMul]; exact hLo60)
        by_cases hGt60 : 60 ≤ natMsb ca.acc.natAbs + tzLo
        · exact False.elim (Nat.not_le_of_gt hPowLt (Nat.pow_le_pow_right (by omega) hGt60))
        · omega
      rw [hEqMerge]
      unfold stickyAccI64MergeU64
      simp only [beq_false_of_ne hChiNe, beq_false_of_ne hCaNe, Bool.false_eq_true, ↓reduceIte]
      by_cases hGt : ca.exp2 > chi.exp2
      · simp only [decide_eq_true hGt, ↓reduceIte]
        have hSumOrd : (ca.acc * ((2 ^ (ca.exp2 - chi.exp2).toNat : Nat) : Int) + chi.acc) *
            ((2 ^ (chi.exp2 + 48).toNat : Nat) : Int) = exactSum := by
          have hdEq : (ca.exp2 - chi.exp2).toNat + (chi.exp2 + 48).toNat = tzLo := by omega
          have hLoEq : (chi.exp2 + 48).toNat = tzHi + 29 := by omega
          rw [Int.add_mul, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add,
              hdEq, hLoEq, hCaMul, hChiScaled, hExDef]
        have hOrd := orderedMerge_twoWin_exact ca chi exactSum hCaNe hCaSpec.1.1 hChiSpec.1.1
          (by omega) (by omega) hSumOrd
        dsimp only [] at hOrd
        refine ⟨hOrd.1, hOrd.2.1, ?_⟩
        intro _ hLo60 hExBnd
        have hM := hMsbCaBound hLo60
        exact hOrd.2.2 (by omega) (by omega) hExBnd
      · simp only [decide_eq_false hGt, Bool.false_eq_true, ↓reduceIte]
        have hSumOrd : (chi.acc * ((2 ^ (chi.exp2 - ca.exp2).toNat : Nat) : Int) + ca.acc) *
            ((2 ^ (ca.exp2 + 48).toNat : Nat) : Int) = exactSum := by
          have hdEq : (chi.exp2 - ca.exp2).toNat + (ca.exp2 + 48).toNat = tzHi + 29 := by omega
          have hLoEq : (ca.exp2 + 48).toNat = tzLo := by omega
          rw [Int.add_mul, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add,
              hdEq, hLoEq, hChiScaled, hCaMul, Int.add_comm, hExDef]
        have hOrd := orderedMerge_twoWin_exact chi ca exactSum hChiNe hChiSpec.1.1 hCaSpec.1.1
          (by omega) hCaGe hSumOrd
        dsimp only [] at hOrd
        refine ⟨hOrd.1, hOrd.2.1, ?_⟩
        intro hHi32 _ hExBnd
        have hM := hMsbChiBound hHi32
        exact hOrd.2.2 (by omega) (by omega) hExBnd

/-- **Primary Theorem 8 (`vulkan_fp16_two_window_csr_i64_exact`):**
    Complete formal verification of the fixed `(-48, -19)` two-window `int64` `FP16 x FP16`
    `NAT_CSR` reduction in `gpu_vulkan/gemv/gemv_fp16_fast.comp:804-920`:
    1. **(a) Exact `22`-Bit Significand Product & `[-48, +10]` Exponent Span:**
       Every finite non-zero IEEE-754 `FP16` (`binary16`) pair `(h_w, h_x)` (`1 <= hm_w, hm_x < 0x7C00`)
       satisfies `1 <= u11_w * u11_x <= 2047 * 2047 = 4,190,209 < 2^22`, `-48 <= ew + ex <= 10`,
       and `p.natAbs < 2^22` (`0` `i32` overflow),
    2. **(b) Two-Window Shift Bounds (`ep < -19` vs `ep >= -19`):**
       For `ep < -19`, `sh_lo = ep + 48 ∈ [0, 28]` and `|p * 2^sh_lo| <= 4,190,209 * 2^28 < 2^50`;
       for `ep >= -19`, `sh_hi = ep + 19 ∈ [0, 29]` and `|p * 2^sh_hi| <= 4,190,209 * 2^29 < 2^51`,
    3. **(c) `N <= 1,024` Non-Overflow, Exact Infinite-Precision Sum & `StickyAccI64Canonical` Merge:**
       Across ANY list `pairs` of `N <= 1,024` finite non-zero `FP16` pairs, `(v_lo, v_hi) = fp16TwoWinAccum pairs`
       satisfies `|v_lo| <= N * (4,190,209 * 2^28) <= N * (2^50 - 1) < 2^60 < 2^62` (`i64WindowLimit`) and
       `|v_hi| <= N * (4,190,209 * 2^29) <= N * (2^51 - 1) < 2^61 < 2^62` (`0` signed `i64` or `62`-bit
       window overflow), `v_lo + v_hi * 2^29 = ∑_i p_i * 2^(ep_i + 48)` (with every `ep_i + 48 >= 0`),
       and `fp16TwoWinFinalize v_lo v_hi` equals `stickyAccI64MergeU64 (stickyAccI64Canonicalize ⟨v_hi, -19⟩)
       (stickyAccI64Canonicalize ⟨v_lo, -48⟩)`, satisfies `StickyAccI64Canonical`, preserves exact zero
       iff the infinite-precision sum is zero, and equals a single-step `stickyShr k` canonicalization of
       the exact infinite-precision sum (`0`-ULP single-step `RNE` exact; `k = 0` whenever `|v_hi| < 2^32`
       and `|exactSum| < 2^62`). -/
theorem vulkan_fp16_two_window_csr_i64_exact :
    -- (a) & (b) Single finite non-zero `FP16` pair bounds & `(-48, -19)` window split
    (∀ q : Fp16CsrPair, ValidFiniteNzFp16Pair q →
      let hmw := q.hw &&& 0x7FFF
      let hmx := q.hx &&& 0x7FFF
      let u11w := fp16U11 hmw
      let u11x := fp16U11 hmx
      let p := fp16PairProd q.hw q.hx
      let ep := fp16PairExp q.hw q.hx
      1 ≤ u11w * u11x ∧ u11w * u11x ≤ 2047 * 2047 ∧ 2047 * 2047 = 4190209 ∧ u11w * u11x < 2 ^ 22 ∧
      -48 ≤ ep ∧ ep ≤ 10 ∧ 0 ≤ ep + 48 ∧
      0 < p.natAbs ∧ p.natAbs < 2 ^ 22 ∧ (bv32OfSigned p).toInt = p ∧
      (ep < -19 →
        (ep + 48).toNat ≤ 28 ∧ ((ep + 48).toNat : Int) = ep + 48 ∧
        (p * ((2 ^ (ep + 48).toNat : Nat) : Int)).natAbs < 2 ^ 50) ∧
      (¬ (ep < -19) →
        (ep + 19).toNat ≤ 29 ∧ ((ep + 19).toNat : Int) = ep + 19 ∧
        (p * ((2 ^ (ep + 19).toNat : Nat) : Int)).natAbs < 2 ^ 51)) ∧
    -- (c) Arbitrary `N <= 1024` finite non-zero `FP16` pair list non-overflow, exact sum & canonical merge
    (∀ pairs : List Fp16CsrPair,
      pairs.length ≤ 1024 →
      (∀ q ∈ pairs, ValidFiniteNzFp16Pair q) →
      let (vLo, vHi) := fp16TwoWinAccum pairs
      let exactSum := fp16ExactScaledSumAtNeg48 pairs
      let chi := stickyAccI64Canonicalize ⟨vHi, -19⟩
      let ca := stickyAccI64Canonicalize ⟨vLo, -48⟩
      let merged := fp16TwoWinFinalize vLo vHi
      vLo.natAbs ≤ pairs.length * (4190209 * 2 ^ 28) ∧
      vLo.natAbs ≤ pairs.length * (2 ^ 50 - 1) ∧
      vLo.natAbs < 2 ^ 60 ∧
      vLo.natAbs < i64WindowLimit ∧
      (bv64OfSigned vLo).toInt = vLo ∧
      vHi.natAbs ≤ pairs.length * (4190209 * 2 ^ 29) ∧
      vHi.natAbs ≤ pairs.length * (2 ^ 51 - 1) ∧
      vHi.natAbs < 2 ^ 61 ∧
      vHi.natAbs < i64WindowLimit ∧
      (bv64OfSigned vHi).toInt = vHi ∧
      vLo + vHi * ((2 ^ 29 : Nat) : Int) = exactSum ∧
      chi.acc.natAbs < i64WindowLimit ∧
      ca.acc.natAbs < i64WindowLimit ∧
      merged = stickyAccI64MergeU64 chi ca ∧
      StickyAccI64Canonical merged ∧
      (merged.acc = 0 ↔ exactSum = 0) ∧
      (∃ k : Nat,
        (stickyShr k exactSum).natAbs < i64WindowLimit ∧
        merged = stickyAccI64Canonicalize ⟨stickyShr k exactSum, -48 + (k : Int)⟩ ∧
        (∀ K : Int, 0 < K →
          rneGridIndex (2 * K) (stickyShr k exactSum) =
            rneGridIndex ((2 * K) * ((2 ^ k : Nat) : Int)) exactSum)) ∧
      (vHi.natAbs < 2 ^ 32 → exactSum.natAbs < i64WindowLimit →
        merged = stickyAccI64Canonicalize ⟨exactSum, -48⟩)) := by
  refine ⟨?_, ?_⟩
  · intro q hValid
    have hS := fp16TwoWinStep_bounds_and_scaled_eq q hValid 0 0
    exact ⟨hS.1, hS.2.1, rfl, hS.2.2.1, hS.2.2.2.1, hS.2.2.2.2.1, hS.2.2.2.2.2.1,
           hS.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.2.1, hS.2.2.2.2.2.2.2.2.2.1,
           fun hLt => ⟨(hS.2.2.2.2.2.2.2.2.2.2.1 hLt).1,
                       (hS.2.2.2.2.2.2.2.2.2.2.1 hLt).2.1,
                       (hS.2.2.2.2.2.2.2.2.2.2.1 hLt).2.2.2.1⟩,
           fun hGe => ⟨(hS.2.2.2.2.2.2.2.2.2.2.2.1 hGe).1,
                       (hS.2.2.2.2.2.2.2.2.2.2.2.1 hGe).2.1,
                       (hS.2.2.2.2.2.2.2.2.2.2.2.1 hGe).2.2.2.1⟩⟩
  · intro pairs hLen hAll
    have hFold := fp16TwoWinFold_aux pairs 0 0 0 hAll rfl
    change (let (vLo, vHi) := fp16TwoWinAccum pairs
            vLo.natAbs ≤ Int.natAbs 0 + pairs.length * (4190209 * 2 ^ 28) ∧
            vHi.natAbs ≤ Int.natAbs 0 + pairs.length * (4190209 * 2 ^ 29) ∧
            vLo + vHi * ((2 ^ 29 : Nat) : Int) = fp16ExactScaledSumAtNeg48 pairs) at hFold
    rcases hAcc : fp16TwoWinAccum pairs with ⟨vLo, vHi⟩
    rw [hAcc] at hFold
    dsimp only [] at hFold ⊢
    generalize fp16ExactScaledSumAtNeg48 pairs = exactSum at hFold ⊢
    have hLoBnd1 : vLo.natAbs ≤ pairs.length * (4190209 * 2 ^ 28) := by
      have h := hFold.1; omega
    have hHiBnd1 : vHi.natAbs ≤ pairs.length * (4190209 * 2 ^ 29) := by
      have h := hFold.2.1; omega
    have hLoBnd2 : vLo.natAbs ≤ pairs.length * (2 ^ 50 - 1) :=
      Nat.le_trans hLoBnd1 (Nat.mul_le_mul_left pairs.length (by decide))
    have hHiBnd2 : vHi.natAbs ≤ pairs.length * (2 ^ 51 - 1) :=
      Nat.le_trans hHiBnd1 (Nat.mul_le_mul_left pairs.length (by decide))
    have hLoMax : pairs.length * (4190209 * 2 ^ 28) ≤ 1024 * (4190209 * 2 ^ 28) :=
      Nat.mul_le_mul_right _ hLen
    have hHiMax : pairs.length * (4190209 * 2 ^ 29) ≤ 1024 * (4190209 * 2 ^ 29) :=
      Nat.mul_le_mul_right _ hLen
    have hLoLt60 : vLo.natAbs < 2 ^ 60 := by omega
    have hHiLt61 : vHi.natAbs < 2 ^ 61 := by omega
    have hLoWin : vLo.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
    have hHiWin : vHi.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
    have hFin := fp16TwoWinFinalize_spec vLo vHi hLoWin hHiWin
    dsimp only [] at hFin
    rw [hFold.2.2] at hFin
    exact ⟨hLoBnd1, hLoBnd2, hLoLt60, hLoWin,
           bv64OfSigned_toInt_exact vLo (by omega) (by omega),
           hHiBnd1, hHiBnd2, hHiLt61, hHiWin,
           bv64OfSigned_toInt_exact vHi (by omega) (by omega),
           hFold.2.2, hFin.1, hFin.2.1, hFin.2.2.1, hFin.2.2.2.1,
           hFin.2.2.2.2.1, hFin.2.2.2.2.2.1,
           fun hHi32 hExBnd => hFin.2.2.2.2.2.2 hHi32 hLoLt60 hExBnd⟩

/-! ## 9. `BF16` / `FP16` `.g_idx` Single-`i64`-Multiply Equivalence (`gemv_prequant_vdot.comp`) -/

/-- Exact `BF16` magnitude unpacker in `unpack_word_to_dyadic_int`
    (`gpu_vulkan/include/integer_float_bijections.glsl:447-465`):
    normal `(0x80 | m) << 16`, subnormal `(m << (clz32(m) - 24)) << 16`. -/
def unpackBf16MagToDyadic (hm : Nat) : Nat × Int :=
  let e := (hm >>> 7) &&& 0xFF
  let m := hm &&& 0x7F
  if e != 0 then
    ((0x80 ||| m) <<< 16, (e : Int) - 127)
  else
    let lz := clz32 (BitVec.ofNat 32 m) - 24
    ((m <<< lz) <<< 16, -126 - (lz : Int))

/-- Exact `FP16` magnitude unpacker in `unpack_word_to_dyadic_int`
    (`gpu_vulkan/include/integer_float_bijections.glsl:466-484`):
    normal `(0x400 | m) << 13`, subnormal `(m << (clz32(m) - 21)) << 13`. -/
def unpackFp16MagToDyadic (hm : Nat) : Nat × Int :=
  let e := (hm >>> 10) &&& 0x1F
  let m := hm &&& 0x3FF
  if e != 0 then
    ((0x400 ||| m) <<< 13, (e : Int) - 15)
  else
    let lz := clz32 (BitVec.ofNat 32 m) - 21
    ((m <<< lz) <<< 13, -14 - (lz : Int))

/-- Exact `11`-bit `sig11` factorization (`sig24 = sig11 * 2^13`, `1024 <= sig11 < 2^11`) across
    all finite non-zero `BF16` (`1 <= hm < 0x7F80`) and `FP16` (`1 <= hm < 0x7C00`) magnitudes
    unpacked by `unpack_word_to_dyadic_int`. -/
theorem unpackBf16Fp16ToDyadicSig11_spec :
    (∀ hm : Nat, 1 ≤ hm → hm < 0x7F80 →
      let (sig24, _) := unpackBf16MagToDyadic hm
      let sig11 := sig24 >>> 13
      1024 ≤ sig11 ∧ sig11 < 2 ^ 11 ∧ sig24 = sig11 * 2 ^ 13 ∧ sig24 < 2 ^ 24) ∧
    (∀ hm : Nat, 1 ≤ hm → hm < 0x7C00 →
      let (sig24, _) := unpackFp16MagToDyadic hm
      let sig11 := sig24 >>> 13
      1024 ≤ sig11 ∧ sig11 < 2 ^ 11 ∧ sig24 = sig11 * 2 ^ 13 ∧ sig24 < 2 ^ 24) := by
  refine ⟨?_, ?_⟩
  · intro hm hLo hHi
    unfold unpackBf16MagToDyadic
    dsimp only []
    have hE : (hm >>> 7) &&& 0xFF = hm / 128 := by
      rw [Nat.shiftRight_eq_div_pow, show (0xFF : Nat) = 2 ^ 8 - 1 from rfl,
          Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega)]
    have hM : hm &&& 0x7F = hm % 128 := by
      change hm &&& (2 ^ 7 - 1) = hm % 2 ^ 7
      exact Nat.and_two_pow_sub_one_eq_mod hm 7
    rw [hE, hM]
    by_cases he0 : hm / 128 = 0
    · simp only [he0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      let m := hm % 128
      have hmEq : m = hm := by dsimp only [m]; omega
      have hmPos : 0 < m := by omega
      have hmLt7 : m < 2 ^ 7 := by dsimp only [m]; exact Nat.mod_lt hm (by decide)
      have hmLt32 : m < 2 ^ 32 := Nat.lt_trans hmLt7 (by decide)
      have hMsb := natMsb_spec m hmPos
      have hMsbLe6 : natMsb m ≤ 6 := hMsb.2.2 7 (by decide) hmLt7
      have hBitLen : bitLen m = natMsb m + 1 := bitLen_eq_of_two_pow_range (natMsb m) m hMsb.1 hMsb.2.1
      have hClz : clz32 (BitVec.ofNat 32 m) = 31 - natMsb m := by
        unfold clz32
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hmLt32, hBitLen]
        omega
      let lz := clz32 (BitVec.ofNat 32 m) - 24
      have hlzEq : lz = 7 - natMsb m := by dsimp only [lz]; omega
      have hShiftLo : 128 ≤ m * 2 ^ lz := by
        have h1 := Nat.mul_le_mul_right (2 ^ lz) hMsb.1
        rw [← Nat.pow_add, show natMsb m + lz = 7 by omega] at h1
        exact h1
      have hShiftHi : m * 2 ^ lz < 256 := by
        have h1 := Nat.mul_lt_mul_of_pos_right hMsb.2.1 (Nat.two_pow_pos lz)
        rw [← Nat.pow_add, show natMsb m + 1 + lz = 8 by omega] at h1
        exact h1
      have hSig24 : ((m <<< lz) <<< 16) = ((m * 2 ^ lz) * 8) * 2 ^ 13 := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
        have h16 : (2 ^ 16 : Nat) = 8 * 2 ^ 13 := rfl
        rw [h16, ← Nat.mul_assoc]
      have hSig11 : (((m <<< lz) <<< 16) >>> 13) = (m * 2 ^ lz) * 8 := by
        rw [hSig24, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide)]
      rw [hSig11, hSig24]
      exact ⟨by omega, by omega, rfl, by omega⟩
    · have hbNe : ((hm / 128) != 0) = true := bne_iff_ne.mpr he0
      simp only [hbNe, ↓reduceIte]
      let m := hm % 128
      have hmLt : m < 128 := Nat.mod_lt hm (by decide)
      have hOr : 0x80 ||| m = 128 + m := by
        have h := shiftLeft_or_eq_mul_add 1 m 7 hmLt
        simpa using h
      have hSig24 : ((0x80 ||| m) <<< 16) = ((128 + m) * 8) * 2 ^ 13 := by
        rw [hOr, Nat.shiftLeft_eq]
        have h16 : (2 ^ 16 : Nat) = 8 * 2 ^ 13 := rfl
        rw [h16, ← Nat.mul_assoc]
      have hSig11 : (((0x80 ||| m) <<< 16) >>> 13) = (128 + m) * 8 := by
        rw [hSig24, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide)]
      rw [hSig11, hSig24]
      exact ⟨by omega, by omega, rfl, by omega⟩
  · intro hm hLo hHi
    unfold unpackFp16MagToDyadic
    dsimp only []
    have hE : (hm >>> 10) &&& 0x1F = hm / 1024 := by
      rw [Nat.shiftRight_eq_div_pow, show (0x1F : Nat) = 2 ^ 5 - 1 from rfl,
          Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega)]
    have hM : hm &&& 0x3FF = hm % 1024 := by
      change hm &&& (2 ^ 10 - 1) = hm % 2 ^ 10
      exact Nat.and_two_pow_sub_one_eq_mod hm 10
    rw [hE, hM]
    by_cases he0 : hm / 1024 = 0
    · simp only [he0, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]
      let m := hm % 1024
      have hmEq : m = hm := by dsimp only [m]; omega
      have hmPos : 0 < m := by omega
      have hmLt10 : m < 2 ^ 10 := by dsimp only [m]; exact Nat.mod_lt hm (by decide)
      have hmLt32 : m < 2 ^ 32 := Nat.lt_trans hmLt10 (by decide)
      have hMsb := natMsb_spec m hmPos
      have hMsbLe9 : natMsb m ≤ 9 := hMsb.2.2 10 (by decide) hmLt10
      have hBitLen : bitLen m = natMsb m + 1 := bitLen_eq_of_two_pow_range (natMsb m) m hMsb.1 hMsb.2.1
      have hClz : clz32 (BitVec.ofNat 32 m) = 31 - natMsb m := by
        unfold clz32
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hmLt32, hBitLen]
        omega
      let lz := clz32 (BitVec.ofNat 32 m) - 21
      have hlzEq : lz = 10 - natMsb m := by dsimp only [lz]; omega
      have hShiftLo : 1024 ≤ m * 2 ^ lz := by
        have h1 := Nat.mul_le_mul_right (2 ^ lz) hMsb.1
        rw [← Nat.pow_add, show natMsb m + lz = 10 by omega] at h1
        exact h1
      have hShiftHi : m * 2 ^ lz < 2048 := by
        have h1 := Nat.mul_lt_mul_of_pos_right hMsb.2.1 (Nat.two_pow_pos lz)
        rw [← Nat.pow_add, show natMsb m + 1 + lz = 11 by omega] at h1
        exact h1
      have hSig24 : ((m <<< lz) <<< 13) = (m * 2 ^ lz) * 2 ^ 13 := by
        rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq]
      have hSig11 : (((m <<< lz) <<< 13) >>> 13) = m * 2 ^ lz := by
        rw [hSig24, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide)]
      rw [hSig11, hSig24]
      exact ⟨by omega, by omega, rfl, by omega⟩
    · have hbNe : ((hm / 1024) != 0) = true := bne_iff_ne.mpr he0
      simp only [hbNe, ↓reduceIte]
      let m := hm % 1024
      have hmLt : m < 1024 := Nat.mod_lt hm (by decide)
      have hOr : 0x400 ||| m = 1024 + m := by
        have h := shiftLeft_or_eq_mul_add 1 m 10 hmLt
        simpa using h
      have hSig24 : ((0x400 ||| m) <<< 13) = (1024 + m) * 2 ^ 13 := by
        rw [hOr, Nat.shiftLeft_eq]
      have hSig11 : (((0x400 ||| m) <<< 13) >>> 13) = 1024 + m := by
        rw [hSig24, Nat.shiftRight_eq_div_pow, Nat.mul_div_cancel _ (by decide)]
      rw [hSig11, hSig24]
      exact ⟨by omega, by omega, rfl, by omega⟩

/-- **Primary Theorem 9 (`vulkan_bf16_fp16_gidx_single_i64_mul_exact`):**
    Complete formal verification of the single-`i64` `bitlock_i64_mul_i32_i32` `.g_idx` `GPTQ`
    per-column product in `gpu_vulkan/gemv/gemv_prequant_vdot.comp` (`raw_per_col_gidx`):
    1. **Exact `11`-Bit Significand Factorization (`unpackBf16Fp16ToDyadicSig11_spec`):**
       Every finite non-zero `BF16` (`1 <= hm < 0x7F80`) or `FP16` (`1 <= hm < 0x7C00`) activation
       unpacked by `unpack_word_to_dyadic_int` satisfies `1024 <= sig11 < 2^11` and `el.sig24 = sig11 * 2^13 < 2^24`,
    2. **(a) Signed `i32` Non-Overflow of `w_x` & `sc_s24`:**
       For every `1 <= sig11 < 2^11`, `|w_eff| <= 512`, and `1 <= sc_sig24 < 2^24`,
       `w_x = w_eff * (sgn_el * sig11)` satisfies `w_x.natAbs <= 512 * 2047 = 1,048,064 < 2^20 < 2^31`
       (`(bv32OfSigned w_x).toInt = w_x`, `(bv32OfSigned sc_s24).toInt = sc_s24`, `0` signed `32`-bit wrap),
    3. **(b) `62`-Bit Window Non-Overflow & Zero Sticky Shift in `scale_i64_by_u32_vk`:**
       `prodFast = w_x * (sgn_sc * sc_sig24)` satisfies `prodFast.natAbs < 2^44 < 2^62` (`i64WindowLimit`),
       and `prodOld = (w_eff * (sgn_el * el.sig24)) * (sgn_sc * sc_u)` (`tz = natCtz 32 sc_sig24`,
       `sc_u = sc_sig24 / 2^tz`) satisfies `prodOld.natAbs < 2^57 < 2^62` (`0` sticky right-shift truncation
       in `scale_i64_by_u32_vk`, exact `1:1` integer product),
    4. **(c) Exact Dyadic Scaling & Identical Canonical `StickyAccI64Canonical` State:**
       At common base exponent `el.exp_top + sc_exp_top - 46`, `prodFast * 2^13 = prodOld * 2^tz`
       (i.e. `prodFast * 2^(el.exp_top + sc_exp_top - 33) = prodOld * 2^((el.exp_top - 23) + (sc_exp_top - 23 + tz))`),
       and `stickyAccI64Canonicalize ⟨prodFast, el.exp_top + sc_exp_top - 33⟩` equals
       `stickyAccI64Canonicalize ⟨prodOld, (el.exp_top - 23) + (sc_exp_top - 23 + tz)⟩` identically. -/
theorem vulkan_bf16_fp16_gidx_single_i64_mul_exact :
    -- (0) Bit-exact `sig24 = sig11 * 2^13` factorization across all finite non-zero `BF16` and `FP16`
    ((∀ hm : Nat, 1 ≤ hm → hm < 0x7F80 →
        let (sig24, _) := unpackBf16MagToDyadic hm
        let sig11 := sig24 >>> 13
        1024 ≤ sig11 ∧ sig11 < 2 ^ 11 ∧ sig24 = sig11 * 2 ^ 13 ∧ sig24 < 2 ^ 24) ∧
     (∀ hm : Nat, 1 ≤ hm → hm < 0x7C00 →
        let (sig24, _) := unpackFp16MagToDyadic hm
        let sig11 := sig24 >>> 13
        1024 ≤ sig11 ∧ sig11 < 2 ^ 11 ∧ sig24 = sig11 * 2 ^ 13 ∧ sig24 < 2 ^ 24)) ∧
    -- (a), (b), (c) Exact `i32` / `i64` bounds, zero `scale_i64_by_u32_vk` shift, & identical `StickyAccI64Canonical` output
    (∀ (sig11 sc_sig24 : Nat) (w_eff sgn_el sgn_sc el_exp_top sc_exp_top : Int),
      1 ≤ sig11 → sig11 < 2 ^ 11 →
      w_eff.natAbs ≤ 512 →
      (sgn_el = 1 ∨ sgn_el = -1) →
      (sgn_sc = 1 ∨ sgn_sc = -1) →
      1 ≤ sc_sig24 → sc_sig24 < 2 ^ 24 →
      let el_sig24 : Nat := sig11 * 2 ^ 13
      let tz : Nat := natCtz 32 sc_sig24
      let sc_u : Nat := sc_sig24 / 2 ^ tz
      let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
      let sc_s24 : Int := sgn_sc * (sc_sig24 : Int)
      let prodFast : Int := w_x * sc_s24
      let prodOld : Int := (w_eff * (sgn_el * (el_sig24 : Int))) * (sgn_sc * (sc_u : Int))
      let eFast : Int := el_exp_top + sc_exp_top - 33
      let eOld : Int := (el_exp_top - 23) + (sc_exp_top - 23 + (tz : Int))
      -- (a) `w_x` and `sc_s24` fit strictly in signed `i32` (`< 2^20 < 2^31` and `< 2^24 < 2^31`)
      (el_sig24 < 2 ^ 24 ∧
       tz ≤ 23 ∧
       sc_u * 2 ^ tz = sc_sig24 ∧
       sc_u % 2 = 1 ∧
       w_x.natAbs ≤ 512 * 2047 ∧
       512 * 2047 = 1048064 ∧
       w_x.natAbs < 2 ^ 20 ∧
       w_x.natAbs < 2 ^ 31 ∧
       (bv32OfSigned w_x).toInt = w_x ∧
       (bv32OfSigned sc_s24).toInt = sc_s24) ∧
      -- (b) `prodFast < 2^44 < 2^62` and `prodOld < 2^57 < 2^62` (`0` sticky shift in `scale_i64_by_u32_vk`)
      (prodFast.natAbs < 2 ^ 44 ∧
       prodFast.natAbs < i64WindowLimit ∧
       (bv64OfSigned prodFast).toInt = prodFast ∧
       prodOld.natAbs < 2 ^ 57 ∧
       prodOld.natAbs < i64WindowLimit ∧
       (bv64OfSigned prodOld).toInt = prodOld) ∧
      -- (c) Exact dyadic factor equality & identical canonical `StickyAccI64Canonical` state
      (eFast - 13 = eOld - (tz : Int) ∧
       prodFast * ((2 ^ 13 : Nat) : Int) = prodOld * ((2 ^ tz : Nat) : Int) ∧
       (tz ≤ 13 → prodFast * ((2 ^ (13 - tz) : Nat) : Int) = prodOld) ∧
       (13 ≤ tz → prodFast = prodOld * ((2 ^ (tz - 13) : Nat) : Int)) ∧
       StickyAccI64Canonical (stickyAccI64Canonicalize ⟨prodFast, eFast⟩) ∧
       StickyAccI64Canonical (stickyAccI64Canonicalize ⟨prodOld, eOld⟩) ∧
       stickyAccI64Canonicalize ⟨prodFast, eFast⟩ = stickyAccI64Canonicalize ⟨prodOld, eOld⟩)) := by
  refine ⟨unpackBf16Fp16ToDyadicSig11_spec, ?_⟩
  intro sig11 sc_sig24 w_eff sgn_el sgn_sc el_exp_top sc_exp_top
    hSigLo hSigHi hW hSgnEl hSgnSc hScLo hScHi
  dsimp only []
  let el_sig24 : Nat := sig11 * 2 ^ 13
  let tz : Nat := natCtz 32 sc_sig24
  let sc_u : Nat := sc_sig24 / 2 ^ tz
  let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
  let sc_s24 : Int := sgn_sc * (sc_sig24 : Int)
  let prodFast : Int := w_x * sc_s24
  let prodOld : Int := (w_eff * (sgn_el * (el_sig24 : Int))) * (sgn_sc * (sc_u : Int))
  let eFast : Int := el_exp_top + sc_exp_top - 33
  let eOld : Int := (el_exp_top - 23) + (sc_exp_top - 23 + (tz : Int))
  have hElLt24 : el_sig24 < 2 ^ 24 := by dsimp only [el_sig24]; omega
  have hScLt32 : sc_sig24 < 2 ^ 32 := Nat.lt_trans hScHi (by decide)
  have hCtz := natCtz_spec 32 sc_sig24
  have hScOdd := hCtz.2 hScLo hScLt32
  have hScMul : sc_u * 2 ^ tz = sc_sig24 := hCtz.1
  have hTzLe23 : tz ≤ 23 := by
    have hPowLe : 2 ^ tz ≤ sc_sig24 := by
      rw [← hScMul]
      have h1 := Nat.mul_le_mul_right (2 ^ tz) hScOdd.2.1
      simpa using h1
    have hPowLt : 2 ^ tz < 2 ^ 24 := Nat.lt_of_le_of_lt hPowLe hScHi
    by_cases hGt : 24 ≤ tz
    · exact False.elim (Nat.not_le_of_gt hPowLt (Nat.pow_le_pow_right (by omega) hGt))
    · omega
  have hSgnElAbs : sgn_el.natAbs = 1 := by rcases hSgnEl with rfl | rfl <;> rfl
  have hSgnScAbs : sgn_sc.natAbs = 1 := by rcases hSgnSc with rfl | rfl <;> rfl
  have hWxAbs : w_x.natAbs = w_eff.natAbs * sig11 := by
    dsimp only [w_x]
    rw [Int.natAbs_mul, Int.natAbs_mul, hSgnElAbs, Nat.one_mul, Int.natAbs_natCast]
  have hWxLe : w_x.natAbs ≤ 512 * 2047 := by
    rw [hWxAbs]
    exact Nat.mul_le_mul hW (by omega)
  have hWxLt20 : w_x.natAbs < 2 ^ 20 := by omega
  have hWxLt31 : w_x.natAbs < 2 ^ 31 := by omega
  have hScAbs : sc_s24.natAbs = sc_sig24 := by
    dsimp only [sc_s24]
    rw [Int.natAbs_mul, hSgnScAbs, Nat.one_mul, Int.natAbs_natCast]
  have hWxBv : (bv32OfSigned w_x).toInt = w_x :=
    bv32OfSigned_toInt_exact w_x (by omega) (by omega)
  have hScBv : (bv32OfSigned sc_s24).toInt = sc_s24 :=
    bv32OfSigned_toInt_exact sc_s24 (by omega) (by omega)
  have hFastLt44 : prodFast.natAbs < 2 ^ 44 := by
    dsimp only [prodFast]
    rw [Int.natAbs_mul, hScAbs, show (2 ^ 44 : Nat) = 2 ^ 20 * 2 ^ 24 from rfl]
    exact Nat.mul_lt_mul_of_lt_of_lt hWxLt20 hScHi
  have hFastWin : prodFast.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
  have hFastBv : (bv64OfSigned prodFast).toInt = prodFast :=
    bv64OfSigned_toInt_exact prodFast (by omega) (by omega)
  have hScULt24 : sc_u < 2 ^ 24 := Nat.lt_of_le_of_lt hScOdd.2.2 hScHi
  have hOldLt57 : prodOld.natAbs < 2 ^ 57 := by
    dsimp only [prodOld]
    rw [Int.natAbs_mul, Int.natAbs_mul, Int.natAbs_mul, Int.natAbs_mul,
        hSgnElAbs, hSgnScAbs, Nat.one_mul, Nat.one_mul,
        Int.natAbs_natCast, Int.natAbs_natCast]
    have h1 : w_eff.natAbs * el_sig24 < 2 ^ 9 * 2 ^ 24 := by
      have h := Nat.mul_le_mul_right el_sig24 hW
      have h2 := Nat.mul_lt_mul_of_pos_left hElLt24 (by decide : 0 < 2 ^ 9)
      omega
    rw [show (2 ^ 57 : Nat) = (2 ^ 9 * 2 ^ 24) * 2 ^ 24 from rfl]
    exact Nat.mul_lt_mul_of_lt_of_lt h1 hScULt24
  have hOldWin : prodOld.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
  have hOldBv : (bv64OfSigned prodOld).toInt = prodOld :=
    bv64OfSigned_toInt_exact prodOld (by omega) (by omega)
  let core : Int := w_eff * (sgn_el * (sig11 : Int)) * (sgn_sc * (sc_u : Int))
  have hFastCore : prodFast = core * ((2 ^ tz : Nat) : Int) := by
    dsimp only [prodFast, w_x, sc_s24, core]
    have hScInt : (sc_sig24 : Int) = (sc_u : Int) * ((2 ^ tz : Nat) : Int) := by
      rw [← Int.natCast_mul, hScMul]
    rw [hScInt, ← Int.mul_assoc sgn_sc (sc_u : Int), ← Int.mul_assoc]
  have hOldCore : prodOld = core * ((2 ^ 13 : Nat) : Int) := by
    dsimp only [prodOld, el_sig24, core]
    rw [Int.natCast_mul, ← Int.mul_assoc sgn_el (sig11 : Int),
        ← Int.mul_assoc w_eff (sgn_el * (sig11 : Int)),
        Int.mul_assoc (w_eff * (sgn_el * (sig11 : Int))),
        Int.mul_comm ((2 ^ 13 : Nat) : Int) (sgn_sc * (sc_u : Int)),
        ← Int.mul_assoc]
  have hFactorEq : prodFast * ((2 ^ 13 : Nat) : Int) = prodOld * ((2 ^ tz : Nat) : Int) :=
    calc prodFast * ((2 ^ 13 : Nat) : Int)
        = (core * ((2 ^ tz : Nat) : Int)) * ((2 ^ 13 : Nat) : Int) := congrArg (· * _) hFastCore
      _ = core * (((2 ^ tz : Nat) : Int) * ((2 ^ 13 : Nat) : Int)) :=
          Int.mul_assoc core ((2 ^ tz : Nat) : Int) ((2 ^ 13 : Nat) : Int)
      _ = core * (((2 ^ 13 : Nat) : Int) * ((2 ^ tz : Nat) : Int)) :=
          congrArg (core * ·) (Int.mul_comm ((2 ^ tz : Nat) : Int) ((2 ^ 13 : Nat) : Int))
      _ = (core * ((2 ^ 13 : Nat) : Int)) * ((2 ^ tz : Nat) : Int) :=
          (Int.mul_assoc core ((2 ^ 13 : Nat) : Int) ((2 ^ tz : Nat) : Int)).symm
      _ = prodOld * ((2 ^ tz : Nat) : Int) := congrArg (· * _) hOldCore.symm
  have hLe13 : tz ≤ 13 → prodFast * ((2 ^ (13 - tz) : Nat) : Int) = prodOld := fun hLe =>
    have hPow13 : ((2 ^ tz : Nat) : Int) * ((2 ^ (13 - tz) : Nat) : Int) = ((2 ^ 13 : Nat) : Int) := by
      rw [← Int.natCast_mul, ← Nat.pow_add, show tz + (13 - tz) = 13 by omega]
    calc prodFast * ((2 ^ (13 - tz) : Nat) : Int)
        = (core * ((2 ^ tz : Nat) : Int)) * ((2 ^ (13 - tz) : Nat) : Int) := congrArg (· * _) hFastCore
      _ = core * (((2 ^ tz : Nat) : Int) * ((2 ^ (13 - tz) : Nat) : Int)) :=
          Int.mul_assoc core ((2 ^ tz : Nat) : Int) ((2 ^ (13 - tz) : Nat) : Int)
      _ = core * ((2 ^ 13 : Nat) : Int) := congrArg (core * ·) hPow13
      _ = prodOld := hOldCore.symm
  have hGe13 : 13 ≤ tz → prodFast = prodOld * ((2 ^ (tz - 13) : Nat) : Int) := fun hGe =>
    have hPowTz : ((2 ^ tz : Nat) : Int) = ((2 ^ 13 : Nat) : Int) * ((2 ^ (tz - 13) : Nat) : Int) := by
      rw [← Int.natCast_mul, ← Nat.pow_add, show 13 + (tz - 13) = tz by omega]
    calc prodFast
        = core * ((2 ^ tz : Nat) : Int) := hFastCore
      _ = core * (((2 ^ 13 : Nat) : Int) * ((2 ^ (tz - 13) : Nat) : Int)) := congrArg (core * ·) hPowTz
      _ = (core * ((2 ^ 13 : Nat) : Int)) * ((2 ^ (tz - 13) : Nat) : Int) :=
          (Int.mul_assoc core ((2 ^ 13 : Nat) : Int) ((2 ^ (tz - 13) : Nat) : Int)).symm
      _ = prodOld * ((2 ^ (tz - 13) : Nat) : Int) := congrArg (· * _) hOldCore.symm
  have hExpBase : eFast - 13 = eOld - (tz : Int) := by dsimp only [eFast, eOld]; omega
  have hCanonEq : stickyAccI64Canonicalize ⟨prodFast, eFast⟩ = stickyAccI64Canonicalize ⟨prodOld, eOld⟩ :=
    stickyAccI64Canonicalize_eq_of_dyadic_eq ⟨prodFast, eFast⟩ ⟨prodOld, eOld⟩ 13 tz
      hFastWin hOldWin hFactorEq hExpBase
  exact ⟨⟨hElLt24, hTzLe23, hScMul, hScOdd.1, hWxLe, rfl, hWxLt20, hWxLt31, hWxBv, hScBv⟩,
         ⟨hFastLt44, hFastWin, hFastBv, hOldLt57, hOldWin, hOldBv⟩,
         ⟨hExpBase, hFactorEq, hLe13, hGe13,
          (stickyAccI64Canonicalize_spec ⟨prodFast, eFast⟩ hFastWin).1,
          (stickyAccI64Canonicalize_spec ⟨prodOld, eOld⟩ hOldWin).1,
          hCanonEq⟩⟩

/-! ## 10. `.g_idx` `GPTQ` `8`-Column Bounded-Span Exact `i64` Shift-and-Add (`gemv_prequant_vdot.comp`) -/

/-- Shifted integer term at common base exponent `eBase`:
    `0` when `p = 0`, otherwise `p * 2^(e - eBase)`. -/
def gidxShiftedTermAt (eBase : Int) (te : Int × Int) : Int :=
  if te.1 == 0 then 0 else te.1 * ((2 ^ (te.2 - eBase).toNat : Nat) : Int)

/-- Exact infinite-precision integer sum of shifted terms at `eBase`. -/
def gidxBoundedSpanSumAt (eBase : Int) (terms : List (Int × Int)) : Int :=
  terms.foldl (fun s te => s + gidxShiftedTermAt eBase te) 0

/-- Left-to-right `StickyAccI64` merge fold feeding raw un-canonicalized `⟨p_i, e_i⟩`
    directly into `stickyAccI64MergeU64` starting from `stickyAccI64Zero`. -/
def gidxRawMergeFold (terms : List (Int × Int)) : StickyAccI64State :=
  terms.foldl (fun acc te => stickyAccI64MergeU64 acc ⟨te.1, te.2⟩) stickyAccI64Zero

/-- Left-to-right `StickyAccI64` merge fold skipping zero products `p_i = 0` and feeding
    raw un-canonicalized `⟨p_i, e_i⟩` into `stickyAccI64MergeU64` (`gemv_prequant_vdot.comp:1707-1717`). -/
def gidxSkipZeroMergeFold (terms : List (Int × Int)) : StickyAccI64State :=
  terms.foldl (fun acc te =>
    if te.1 == 0 then acc else stickyAccI64MergeU64 acc ⟨te.1, te.2⟩) stickyAccI64Zero

/-- Hardware two's-complement `BitVec 64` (`int64_t` / `uvec2`) accumulator fold at `eBase`. -/
def gidxBv64SumFold (eBase : Int) (terms : List (Int × Int)) : BitVec 64 :=
  terms.foldl (fun bv te => bv + bv64OfSigned (gidxShiftedTermAt eBase te)) 0

private theorem gidxShiftedTermAt_bound (B S : Nat) (_hBPos : 1 ≤ B) (hBS : B + S ≤ 57)
    (eBase : Int) (te : Int × Int)
    (hValid : te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int))) :
    let t := gidxShiftedTermAt eBase te
    te.1.natAbs < 2 ^ B ∧
    te.1.natAbs < 2 ^ 57 ∧
    te.1.natAbs < i64WindowLimit ∧
    t.natAbs ≤ 2 ^ 57 - 1 ∧
    t.natAbs < 2 ^ 57 ∧
    (bv64OfSigned t).toInt = t := by
  dsimp only []
  have hPowBPos : 0 < 2 ^ B := Nat.two_pow_pos B
  have hPowBLe57 : 2 ^ B ≤ 2 ^ 57 := Nat.pow_le_pow_right (by omega) (by omega)
  by_cases hp0 : te.1 = 0
  · have hb0 : (te.1 == 0) = true := beq_iff_eq.mpr hp0
    have ht0 : gidxShiftedTermAt eBase te = 0 := by unfold gidxShiftedTermAt; simp [hb0]
    rw [ht0, hp0]
    unfold i64WindowLimit
    exact ⟨hPowBPos, by decide, by decide, by decide, by decide,
           bv64OfSigned_toInt_exact 0 (by decide) (by decide)⟩
  · have hbNe : (te.1 == 0) = false := beq_false_of_ne hp0
    rcases hValid with hZ | ⟨hpLtB, heLo, heHi⟩
    · exact False.elim (hp0 hZ)
    · let sh : Nat := (te.2 - eBase).toNat
      have hShLe : sh ≤ S := by dsimp only [sh]; omega
      have htEq : gidxShiftedTermAt eBase te = te.1 * ((2 ^ sh : Nat) : Int) := by
        unfold gidxShiftedTermAt; simp [hbNe, sh]
      have hMulLtBS : te.1.natAbs * 2 ^ sh < 2 ^ (B + S) := by
        have h1 : te.1.natAbs * 2 ^ sh < 2 ^ B * 2 ^ sh :=
          Nat.mul_lt_mul_of_pos_right hpLtB (Nat.two_pow_pos sh)
        have h2 : 2 ^ B * 2 ^ sh ≤ 2 ^ B * 2 ^ S :=
          Nat.mul_le_mul_left (2 ^ B) (Nat.pow_le_pow_right (by omega) hShLe)
        rw [Nat.pow_add]
        exact Nat.lt_of_lt_of_le h1 h2
      have hPowBSLe57 : 2 ^ (B + S) ≤ 2 ^ 57 := Nat.pow_le_pow_right (by omega) hBS
      have htAbs : (gidxShiftedTermAt eBase te).natAbs < 2 ^ 57 := by
        rw [htEq, Int.natAbs_mul, Int.natAbs_natCast]
        exact Nat.lt_of_lt_of_le hMulLtBS hPowBSLe57
      have hpLt57 : te.1.natAbs < 2 ^ 57 := Nat.lt_of_lt_of_le hpLtB hPowBLe57
      have hpWin : te.1.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
      generalize gidxShiftedTermAt eBase te = t at htAbs ⊢
      exact ⟨hpLtB, hpLt57, hpWin, by omega, htAbs,
             bv64OfSigned_toInt_exact t (by omega) (by omega)⟩

private theorem msb_add_shift_le_59_of_mul_lt_60 (x : Int) (sh : Nat)
    (hxNe : x ≠ 0) (hLt : x.natAbs * 2 ^ sh < 2 ^ 60) :
    natMsb x.natAbs + sh ≤ 59 := by
  have hM1 := (natMsb_spec x.natAbs (Int.natAbs_pos.mpr hxNe)).1
  have hPowLt : 2 ^ (natMsb x.natAbs + sh) < 2 ^ 60 := by
    rw [Nat.pow_add]
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2 ^ sh) hM1) hLt
  by_cases hGe : 60 ≤ natMsb x.natAbs + sh
  · exact False.elim (Nat.not_le_of_gt hPowLt (Nat.pow_le_pow_right (by omega) hGe))
  · omega

private theorem gidxBoundedSpanStep_exact (B S : Nat) (hBPos : 1 ≤ B) (hBS : B + S ≤ 57)
    (eBase sPrev : Int) (te : Int × Int)
    (hValid : te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int)))
    (hPrevLt60 : sPrev.natAbs < 2 ^ 60)
    (hNextLt60 : (sPrev + gidxShiftedTermAt eBase te).natAbs < 2 ^ 60) :
    let accPrev := stickyAccI64Canonicalize ⟨sPrev, eBase⟩
    let sNext := sPrev + gidxShiftedTermAt eBase te
    stickyAccI64MergeU64 accPrev ⟨te.1, te.2⟩ = stickyAccI64Canonicalize ⟨sNext, eBase⟩ ∧
    (if te.1 == 0 then accPrev else stickyAccI64MergeU64 accPrev ⟨te.1, te.2⟩) =
      stickyAccI64Canonicalize ⟨sNext, eBase⟩ ∧
    (accPrev.acc ≠ 0 → te.1 ≠ 0 →
      let swap : Bool := decide (te.2 > accPrev.exp2)
      let hi : StickyAccI64State := if swap then ⟨te.1, te.2⟩ else accPrev
      let lo : StickyAccI64State := if swap then accPrev else ⟨te.1, te.2⟩
      let d : Nat := (hi.exp2 - lo.exp2).toNat
      let r := stickySignMagMergeCore 62 hi.acc lo.acc d
      natMsb hi.acc.natAbs + d ≤ 59 ∧
      natMsb hi.acc.natAbs < 60 ∧
      r.fits = true ∧
      r.shrOvf = 0 ∧
      r.absSum < 2 ^ 60) := by
  dsimp only []
  have hPrevWin : sPrev.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
  have hNextWin : (sPrev + gidxShiftedTermAt eBase te).natAbs < i64WindowLimit := by
    unfold i64WindowLimit; omega
  have hPrevSpec := stickyAccI64Canonicalize_spec ⟨sPrev, eBase⟩ hPrevWin
  dsimp only [] at hPrevSpec
  have hTBnd := gidxShiftedTermAt_bound B S hBPos hBS eBase te hValid
  dsimp only [] at hTBnd
  generalize hAccDef : stickyAccI64Canonicalize ⟨sPrev, eBase⟩ = accPrev at hPrevSpec ⊢
  rcases te with ⟨p, e⟩
  dsimp only [] at hValid hTBnd hNextLt60 hNextWin ⊢
  by_cases hp0 : p = 0
  · have hbP0 : (p == 0) = true := beq_iff_eq.mpr hp0
    have ht0 : gidxShiftedTermAt eBase (p, e) = 0 := by unfold gidxShiftedTermAt; simp [hbP0]
    rw [ht0, Int.add_zero]
    have hRawEq : stickyAccI64MergeU64 accPrev ⟨p, e⟩ = accPrev := by
      unfold stickyAccI64MergeU64
      by_cases ha0 : accPrev.acc = 0
      · have hs0 : sPrev = 0 := hPrevSpec.2.1.mpr ha0
        simp only [beq_iff_eq.mpr ha0, ↓reduceIte]
        rw [← hAccDef, hs0, hp0]
        unfold stickyAccI64Canonicalize
        simp
      · simp only [beq_false_of_ne ha0, hbP0, Bool.false_eq_true, ↓reduceIte]
        exact stickyAccI64Canonicalize_idem accPrev hPrevSpec.1
    refine ⟨by rw [hRawEq, hAccDef], by simp [hbP0, hAccDef], ?_⟩
    intro _ hpNe
    exact False.elim (hpNe hp0)
  · have hbPNe : (p == 0) = false := beq_false_of_ne hp0
    rcases hValid with hZ | ⟨_hpLtB, heLo, _heHi⟩
    · exact False.elim (hp0 hZ)
    · let shB : Nat := (e - eBase).toNat
      have hShBInt : (shB : Int) = e - eBase := by dsimp only [shB]; omega
      have htEq : gidxShiftedTermAt eBase (p, e) = p * ((2 ^ shB : Nat) : Int) := by
        unfold gidxShiftedTermAt; simp [hbPNe, shB]
      have hpWin : p.natAbs < i64WindowLimit := hTBnd.2.2.1
      have hpLt62 : p.natAbs < 2 ^ 62 := hpWin
      by_cases ha0 : accPrev.acc = 0
      · have hs0 : sPrev = 0 := hPrevSpec.2.1.mpr ha0
        have hMergeZ : stickyAccI64MergeU64 accPrev ⟨p, e⟩ = stickyAccI64Canonicalize ⟨p, e⟩ := by
          unfold stickyAccI64MergeU64
          simp [beq_iff_eq.mpr ha0]
        have hCanEq : stickyAccI64Canonicalize ⟨p, e⟩ =
            stickyAccI64Canonicalize ⟨sPrev + gidxShiftedTermAt eBase (p, e), eBase⟩ := by
          have hSumEq : sPrev + gidxShiftedTermAt eBase (p, e) = p * ((2 ^ shB : Nat) : Int) := by
            rw [hs0, Int.zero_add, htEq]
          exact stickyAccI64Canonicalize_eq_of_dyadic_eq ⟨p, e⟩
            ⟨sPrev + gidxShiftedTermAt eBase (p, e), eBase⟩ shB 0 hpWin hNextWin
            (by rw [hSumEq, show ((2 ^ 0 : Nat) : Int) = 1 from rfl, Int.mul_one])
            (by dsimp only []; omega)
        refine ⟨by rw [hMergeZ, hCanEq], by simp [hbPNe, hMergeZ, hCanEq], ?_⟩
        intro haNe _
        exact False.elim (haNe ha0)
      · have hsNe : sPrev ≠ 0 := fun hZ => ha0 (hPrevSpec.2.1.mp hZ)
        have hPrevVal := hPrevSpec.2.2 hsNe
        have heALo : eBase ≤ accPrev.exp2 := hPrevVal.1
        let tzA : Nat := (accPrev.exp2 - eBase).toNat
        have hTzAInt : (tzA : Int) = accPrev.exp2 - eBase := by dsimp only [tzA]; omega
        have hAMul : accPrev.acc * ((2 ^ tzA : Nat) : Int) = sPrev := hPrevVal.2
        have hAAbsMul : accPrev.acc.natAbs * 2 ^ tzA = sPrev.natAbs := by
          have h := congrArg Int.natAbs hAMul
          simpa [Int.natAbs_mul] using h
        have hMsbA : natMsb accPrev.acc.natAbs + tzA ≤ 59 :=
          msb_add_shift_le_59_of_mul_lt_60 accPrev.acc tzA ha0 (by rw [hAAbsMul]; exact hPrevLt60)
        have hPAbsMul : p.natAbs * 2 ^ shB = (gidxShiftedTermAt eBase (p, e)).natAbs := by
          have h := congrArg Int.natAbs htEq
          simpa [Int.natAbs_mul] using h.symm
        have hMsbP : natMsb p.natAbs + shB ≤ 59 :=
          msb_add_shift_le_59_of_mul_lt_60 p shB hp0
            (by rw [hPAbsMul]; exact Nat.lt_trans hTBnd.2.2.2.2.1 (by decide))
        let sNext := sPrev + gidxShiftedTermAt eBase (p, e)
        by_cases hGt : e > accPrev.exp2
        · have hdAdd : (e - accPrev.exp2).toNat + tzA = shB := by omega
          have hSumOrd : (p * ((2 ^ (e - accPrev.exp2).toNat : Nat) : Int) + accPrev.acc) *
              ((2 ^ (accPrev.exp2 - eBase).toNat : Nat) : Int) = sNext := by
            change (p * ((2 ^ (e - accPrev.exp2).toNat : Nat) : Int) + accPrev.acc) *
              ((2 ^ tzA : Nat) : Int) = sPrev + gidxShiftedTermAt eBase (p, e)
            rw [Int.add_mul, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add,
                hdAdd, hAMul, htEq, Int.add_comm]
          have hOrd := orderedMerge_at_base_exact eBase ⟨p, e⟩ accPrev sNext
            hp0 hpLt62 hPrevSpec.1.1 (show accPrev.exp2 ≤ e by omega) heALo hSumOrd
          dsimp only [] at hOrd
          have hStep := hOrd.2.2 (by omega) (by omega) hNextWin
          have hMergeEq : stickyAccI64MergeU64 accPrev ⟨p, e⟩ = stickyAccI64Canonicalize ⟨sNext, eBase⟩ := by
            unfold stickyAccI64MergeU64
            simp only [beq_false_of_ne ha0, hbPNe, Bool.false_eq_true, decide_eq_true hGt, ↓reduceIte]
            exact hStep.2.2
          have hFA := stickySignMag_fits_absSum p accPrev.acc (e - accPrev.exp2).toNat hStep.1
          have hAbsLt60 : (stickySignMagMergeCore 62 p accPrev.acc (e - accPrev.exp2).toNat).absSum < 2 ^ 60 := by
            have hMulAbs : (p * ((2 ^ (e - accPrev.exp2).toNat : Nat) : Int) + accPrev.acc).natAbs * 2 ^ tzA =
                sNext.natAbs := by
              have h := congrArg Int.natAbs hSumOrd
              simpa [Int.natAbs_mul] using h
            have hLe := Nat.le_mul_of_pos_right
              (p * ((2 ^ (e - accPrev.exp2).toNat : Nat) : Int) + accPrev.acc).natAbs (Nat.two_pow_pos tzA)
            rw [hFA.2]
            dsimp only [sNext] at hMulAbs
            omega
          refine ⟨hMergeEq, by simp only [hbPNe, Bool.false_eq_true, ↓reduceIte]; exact hMergeEq, ?_⟩
          intro _ _
          simp only [decide_eq_true hGt, ↓reduceIte]
          exact ⟨by omega, by omega, hStep.1, hStep.2.1, hAbsLt60⟩
        · have hdAdd : (accPrev.exp2 - e).toNat + shB = tzA := by omega
          have hSumOrd : (accPrev.acc * ((2 ^ (accPrev.exp2 - e).toNat : Nat) : Int) + p) *
              ((2 ^ (e - eBase).toNat : Nat) : Int) = sNext := by
            change (accPrev.acc * ((2 ^ (accPrev.exp2 - e).toNat : Nat) : Int) + p) *
              ((2 ^ shB : Nat) : Int) = sPrev + gidxShiftedTermAt eBase (p, e)
            rw [Int.add_mul, Int.mul_assoc, ← Int.natCast_mul, ← Nat.pow_add,
                hdAdd, hAMul, htEq]
          have hOrd := orderedMerge_at_base_exact eBase accPrev ⟨p, e⟩ sNext
            ha0 hPrevSpec.1.1 hpLt62 (show e ≤ accPrev.exp2 by omega) (show eBase ≤ e from heLo) hSumOrd
          dsimp only [] at hOrd
          have hStep := hOrd.2.2 (by omega) (by omega) hNextWin
          have hMergeEq : stickyAccI64MergeU64 accPrev ⟨p, e⟩ = stickyAccI64Canonicalize ⟨sNext, eBase⟩ := by
            unfold stickyAccI64MergeU64
            simp only [beq_false_of_ne ha0, hbPNe, Bool.false_eq_true, decide_eq_false hGt, ↓reduceIte]
            exact hStep.2.2
          have hFA := stickySignMag_fits_absSum accPrev.acc p (accPrev.exp2 - e).toNat hStep.1
          have hAbsLt60 : (stickySignMagMergeCore 62 accPrev.acc p (accPrev.exp2 - e).toNat).absSum < 2 ^ 60 := by
            have hMulAbs : (accPrev.acc * ((2 ^ (accPrev.exp2 - e).toNat : Nat) : Int) + p).natAbs * 2 ^ shB =
                sNext.natAbs := by
              have h := congrArg Int.natAbs hSumOrd
              simpa [Int.natAbs_mul] using h
            have hLe := Nat.le_mul_of_pos_right
              (accPrev.acc * ((2 ^ (accPrev.exp2 - e).toNat : Nat) : Int) + p).natAbs (Nat.two_pow_pos shB)
            rw [hFA.2]
            dsimp only [sNext] at hMulAbs
            omega
          refine ⟨hMergeEq, by simp only [hbPNe, Bool.false_eq_true, ↓reduceIte]; exact hMergeEq, ?_⟩
          intro _ _
          simp only [decide_eq_false hGt, Bool.false_eq_true, ↓reduceIte]
          exact ⟨by omega, by omega, hStep.1, hStep.2.1, hAbsLt60⟩

private theorem gidxBoundedSpanFold_aux (B S : Nat) (hBPos : 1 ≤ B) (hBS : B + S ≤ 57)
    (eBase : Int) :
    ∀ (xs : List (Int × Int)) (s0 : Int) (bv0 : BitVec 64),
      (∀ te ∈ xs, te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int))) →
      s0.natAbs + xs.length * (2 ^ 57 - 1) < 2 ^ 60 →
      bv0.toInt = s0 →
      let sEnd := xs.foldl (fun s te => s + gidxShiftedTermAt eBase te) s0
      let acc0 := stickyAccI64Canonicalize ⟨s0, eBase⟩
      sEnd.natAbs ≤ s0.natAbs + xs.length * (2 ^ 57 - 1) ∧
      sEnd.natAbs < 2 ^ 60 ∧
      (xs.foldl (fun bv te => bv + bv64OfSigned (gidxShiftedTermAt eBase te)) bv0).toInt = sEnd ∧
      xs.foldl (fun acc te => stickyAccI64MergeU64 acc ⟨te.1, te.2⟩) acc0 =
        stickyAccI64Canonicalize ⟨sEnd, eBase⟩ ∧
      xs.foldl (fun acc te =>
          if te.1 == 0 then acc else stickyAccI64MergeU64 acc ⟨te.1, te.2⟩) acc0 =
        stickyAccI64Canonicalize ⟨sEnd, eBase⟩ := by
  intro xs
  induction xs with
  | nil =>
    intro s0 bv0 _ hCap hBv0
    dsimp only [List.foldl, List.length]
    exact ⟨by omega, by omega, hBv0, rfl, rfl⟩
  | cons te rest ih =>
    intro s0 bv0 hAll hCap hBv0
    have hTe := hAll te (List.Mem.head rest)
    have hRest : ∀ r ∈ rest, r.1 = 0 ∨ (r.1.natAbs < 2 ^ B ∧ eBase ≤ r.2 ∧ r.2 ≤ eBase + (S : Int)) :=
      fun r hr => hAll r (List.Mem.tail te hr)
    have hTBnd := gidxShiftedTermAt_bound B S hBPos hBS eBase te hTe
    dsimp only [] at hTBnd
    let t := gidxShiftedTermAt eBase te
    let s1 := s0 + t
    have hLenMul : (te :: rest).length * (2 ^ 57 - 1) =
        (2 ^ 57 - 1) + rest.length * (2 ^ 57 - 1) := by
      rw [List.length_cons, Nat.add_mul, Nat.one_mul, Nat.add_comm]
    have hAddAbs := Int.natAbs_add_le s0 t
    have htLe : t.natAbs ≤ 2 ^ 57 - 1 := hTBnd.2.2.2.1
    have hs0Lt60 : s0.natAbs < 2 ^ 60 := by omega
    have hs1Le : s1.natAbs ≤ s0.natAbs + (2 ^ 57 - 1) := by dsimp only [s1]; omega
    have hs1Cap : s1.natAbs + rest.length * (2 ^ 57 - 1) < 2 ^ 60 := by omega
    have hs1Lt60 : s1.natAbs < 2 ^ 60 := by omega
    let bv1 := bv0 + bv64OfSigned t
    have hBv1 : bv1.toInt = s1 := by
      dsimp only [bv1, s1]
      have hAdd := (bv64_add_sub_of_result_bounds bv0 (bv64OfSigned t)).1
      rw [hBv0, hTBnd.2.2.2.2.2] at hAdd
      exact hAdd (by omega) (by omega)
    have hStep := gidxBoundedSpanStep_exact B S hBPos hBS eBase s0 te hTe hs0Lt60 hs1Lt60
    dsimp only [] at hStep
    have hSub := ih s1 bv1 hRest hs1Cap hBv1
    dsimp only [] at hSub
    simp only [List.foldl_cons]
    change _ ∧ _ ∧
      (rest.foldl (fun bv x => bv + bv64OfSigned (gidxShiftedTermAt eBase x)) bv1).toInt = _ ∧
      rest.foldl (fun acc x => stickyAccI64MergeU64 acc ⟨x.1, x.2⟩)
        (stickyAccI64MergeU64 (stickyAccI64Canonicalize ⟨s0, eBase⟩) ⟨te.1, te.2⟩) = _ ∧
      rest.foldl (fun acc x => if x.1 == 0 then acc else stickyAccI64MergeU64 acc ⟨x.1, x.2⟩)
        (if te.1 == 0 then stickyAccI64Canonicalize ⟨s0, eBase⟩
         else stickyAccI64MergeU64 (stickyAccI64Canonicalize ⟨s0, eBase⟩) ⟨te.1, te.2⟩) = _
    rw [hStep.2.1, hStep.1]
    have hSubLe : (rest.foldl (fun s x => s + gidxShiftedTermAt eBase x) (s0 + gidxShiftedTermAt eBase te)).natAbs ≤
        s1.natAbs + rest.length * (2 ^ 57 - 1) := hSub.1
    exact ⟨by omega, hSub.2.1, hSub.2.2.1, hSub.2.2.2.1, hSub.2.2.2.2⟩

private theorem gidxBoundedSpan_main (B S : Nat) (hBPos : 1 ≤ B) (hBS : B + S ≤ 57)
    (eBase : Int) (terms : List (Int × Int)) (hLen : terms.length ≤ 8)
    (hAll : ∀ te ∈ terms, te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int))) :
    let sum8 := gidxBoundedSpanSumAt eBase terms
    let rawFold := gidxRawMergeFold terms
    let skipFold := gidxSkipZeroMergeFold terms
    let canon := stickyAccI64Canonicalize ⟨sum8, eBase⟩
    (∀ te ∈ terms,
      let t := gidxShiftedTermAt eBase te
      t.natAbs < 2 ^ 57 ∧ (bv64OfSigned t).toInt = t) ∧
    sum8.natAbs ≤ terms.length * (2 ^ 57 - 1) ∧
    sum8.natAbs < 2 ^ 60 ∧
    sum8.natAbs < i64WindowLimit ∧
    (bv64OfSigned sum8).toInt = sum8 ∧
    (gidxBv64SumFold eBase terms).toInt = sum8 ∧
    (∀ pref suff : List (Int × Int), terms = pref ++ suff →
      let prefSum := gidxBoundedSpanSumAt eBase pref
      prefSum.natAbs < 2 ^ 60 ∧
      prefSum.natAbs < i64WindowLimit ∧
      (bv64OfSigned prefSum).toInt = prefSum ∧
      (gidxBv64SumFold eBase pref).toInt = prefSum) ∧
    (∀ (pref suff : List (Int × Int)) (p e : Int), terms = pref ++ (p, e) :: suff →
      let prevAcc := gidxRawMergeFold pref
      prevAcc = gidxSkipZeroMergeFold pref ∧
      (prevAcc.acc ≠ 0 → p ≠ 0 →
        let swap : Bool := decide (e > prevAcc.exp2)
        let hi : StickyAccI64State := if swap then ⟨p, e⟩ else prevAcc
        let lo : StickyAccI64State := if swap then prevAcc else ⟨p, e⟩
        let d : Nat := (hi.exp2 - lo.exp2).toNat
        let r := stickySignMagMergeCore 62 hi.acc lo.acc d
        natMsb hi.acc.natAbs + d ≤ 59 ∧
        natMsb hi.acc.natAbs < 60 ∧
        r.fits = true ∧
        r.shrOvf = 0 ∧
        r.absSum < 2 ^ 60)) ∧
    rawFold = canon ∧
    skipFold = canon ∧
    canon = (if sum8 == 0 then stickyAccI64Zero else stickyAccI64Canonicalize ⟨sum8, eBase⟩) ∧
    StickyAccI64Canonical rawFold ∧
    StickyAccI64Canonical skipFold ∧
    (sum8 = 0 ↔ rawFold.acc = 0) ∧
    (sum8 = 0 ↔ skipFold.acc = 0) := by
  dsimp only []
  have hInitCanon : stickyAccI64Canonicalize ⟨0, eBase⟩ = stickyAccI64Zero := rfl
  have hCap : (0 : Int).natAbs + terms.length * (2 ^ 57 - 1) < 2 ^ 60 := by
    have hMulLe : terms.length * (2 ^ 57 - 1) ≤ 8 * (2 ^ 57 - 1) := Nat.mul_le_mul_right _ hLen
    change 0 + terms.length * (2 ^ 57 - 1) < 2 ^ 60
    omega
  have hFold := gidxBoundedSpanFold_aux B S hBPos hBS eBase terms 0 0 hAll hCap rfl
  dsimp only [] at hFold
  rw [hInitCanon] at hFold
  change (gidxBoundedSpanSumAt eBase terms).natAbs ≤ 0 + terms.length * (2 ^ 57 - 1) ∧
    (gidxBoundedSpanSumAt eBase terms).natAbs < 2 ^ 60 ∧
    (gidxBv64SumFold eBase terms).toInt = gidxBoundedSpanSumAt eBase terms ∧
    gidxRawMergeFold terms = stickyAccI64Canonicalize ⟨gidxBoundedSpanSumAt eBase terms, eBase⟩ ∧
    gidxSkipZeroMergeFold terms = stickyAccI64Canonicalize ⟨gidxBoundedSpanSumAt eBase terms, eBase⟩ at hFold
  let sum8 := gidxBoundedSpanSumAt eBase terms
  have hSumWin : sum8.natAbs < i64WindowLimit := by
    unfold i64WindowLimit; have := hFold.2.1; omega
  have hCSpec := stickyAccI64Canonicalize_spec ⟨sum8, eBase⟩ hSumWin
  dsimp only [] at hCSpec
  have hIfZero : stickyAccI64Canonicalize ⟨sum8, eBase⟩ =
      (if sum8 == 0 then stickyAccI64Zero else stickyAccI64Canonicalize ⟨sum8, eBase⟩) := by
    by_cases hz : sum8 = 0
    · rw [hz]; rfl
    · simp only [beq_false_of_ne hz, Bool.false_eq_true, ↓reduceIte]
  refine ⟨?_, by have := hFold.1; omega, hFold.2.1, hSumWin,
          bv64OfSigned_toInt_exact sum8 (by have := hFold.2.1; omega) (by have := hFold.2.1; omega),
          hFold.2.2.1, ?_, ?_,
          hFold.2.2.2.1, hFold.2.2.2.2, hIfZero,
          by rw [hFold.2.2.2.1]; exact hCSpec.1,
          by rw [hFold.2.2.2.2]; exact hCSpec.1,
          by rw [hFold.2.2.2.1]; exact hCSpec.2.1,
          by rw [hFold.2.2.2.2]; exact hCSpec.2.1⟩
  · intro te hMem
    have hB := gidxShiftedTermAt_bound B S hBPos hBS eBase te (hAll te hMem)
    exact ⟨hB.2.2.2.2.1, hB.2.2.2.2.2⟩
  · intro pref suff hEq
    have hPrefLen : pref.length ≤ 8 := by
      have hL := congrArg List.length hEq
      rw [List.length_append] at hL
      omega
    have hPrefAll : ∀ te ∈ pref, te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int)) := by
      intro te hMem
      apply hAll te
      rw [hEq]
      exact List.mem_append.mpr (Or.inl hMem)
    have hPrefCap : (0 : Int).natAbs + pref.length * (2 ^ 57 - 1) < 2 ^ 60 := by
      have hMulLe : pref.length * (2 ^ 57 - 1) ≤ 8 * (2 ^ 57 - 1) := Nat.mul_le_mul_right _ hPrefLen
      change 0 + pref.length * (2 ^ 57 - 1) < 2 ^ 60
      omega
    have hPF := gidxBoundedSpanFold_aux B S hBPos hBS eBase pref 0 0 hPrefAll hPrefCap rfl
    dsimp only [] at hPF
    let prefSum := gidxBoundedSpanSumAt eBase pref
    have hPLT : prefSum.natAbs < 2 ^ 60 := hPF.2.1
    exact ⟨hPLT, by unfold i64WindowLimit; omega,
           bv64OfSigned_toInt_exact prefSum (by omega) (by omega), hPF.2.2.1⟩
  · intro pref suff p e hEq
    have hPrefLen7 : pref.length ≤ 7 := by
      have hL := congrArg List.length hEq
      rw [List.length_append, List.length_cons] at hL
      omega
    have hPrefAll : ∀ te ∈ pref, te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int)) := by
      intro te hMem
      apply hAll te
      rw [hEq]
      exact List.mem_append.mpr (Or.inl hMem)
    have hTeValid : p = 0 ∨ (p.natAbs < 2 ^ B ∧ eBase ≤ e ∧ e ≤ eBase + (S : Int)) := by
      apply hAll (p, e)
      rw [hEq]
      exact List.mem_append.mpr (Or.inr (List.Mem.head suff))
    have hPrefCap : (0 : Int).natAbs + pref.length * (2 ^ 57 - 1) < 2 ^ 60 := by
      have hMulLe : pref.length * (2 ^ 57 - 1) ≤ 7 * (2 ^ 57 - 1) := Nat.mul_le_mul_right _ hPrefLen7
      change 0 + pref.length * (2 ^ 57 - 1) < 2 ^ 60
      omega
    have hPF := gidxBoundedSpanFold_aux B S hBPos hBS eBase pref 0 0 hPrefAll hPrefCap rfl
    dsimp only [] at hPF
    rw [hInitCanon] at hPF
    change (gidxBoundedSpanSumAt eBase pref).natAbs ≤ 0 + pref.length * (2 ^ 57 - 1) ∧
      (gidxBoundedSpanSumAt eBase pref).natAbs < 2 ^ 60 ∧
      (gidxBv64SumFold eBase pref).toInt = gidxBoundedSpanSumAt eBase pref ∧
      gidxRawMergeFold pref = stickyAccI64Canonicalize ⟨gidxBoundedSpanSumAt eBase pref, eBase⟩ ∧
      gidxSkipZeroMergeFold pref = stickyAccI64Canonicalize ⟨gidxBoundedSpanSumAt eBase pref, eBase⟩ at hPF
    let sPrev := gidxBoundedSpanSumAt eBase pref
    have hsPrev7 : sPrev.natAbs ≤ 7 * (2 ^ 57 - 1) := by
      have h1 := hPF.1
      have h2 : pref.length * (2 ^ 57 - 1) ≤ 7 * (2 ^ 57 - 1) := Nat.mul_le_mul_right _ hPrefLen7
      omega
    have hTBnd := gidxShiftedTermAt_bound B S hBPos hBS eBase (p, e) hTeValid
    have hAddAbs := Int.natAbs_add_le sPrev (gidxShiftedTermAt eBase (p, e))
    have hsNextLt60 : (sPrev + gidxShiftedTermAt eBase (p, e)).natAbs < 2 ^ 60 := by
      have htLe := hTBnd.2.2.2.1
      omega
    have hSt := gidxBoundedSpanStep_exact B S hBPos hBS eBase sPrev (p, e) hTeValid hPF.2.1 hsNextLt60
    dsimp only [] at hSt
    rw [← hPF.2.2.2.1] at hSt
    exact ⟨hPF.2.2.2.1.trans hPF.2.2.2.2.symm, hSt.2.2⟩

private theorem gidxRegime_col_and_fold (B S WMax ScLim : Nat)
    (hBPos : 1 ≤ B) (hBS : B + S ≤ 57)
    (hProdLim : WMax * 2047 * (ScLim - 1) < 2 ^ B)
    (hWxI32 : WMax * 2047 < 2 ^ 31)
    (hScI32 : ScLim ≤ 2 ^ 24) (hScPos : 1 ≤ ScLim) :
    (∀ (w_eff sc_s24 sgn_el : Int) (sig11 : Nat),
      w_eff.natAbs ≤ WMax →
      1 ≤ sig11 → sig11 < 2 ^ 11 →
      (sgn_el = 1 ∨ sgn_el = -1) →
      sc_s24.natAbs < ScLim →
      let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
      let prod : Int := w_x * sc_s24
      w_x.natAbs ≤ WMax * 2047 ∧
      (bv32OfSigned w_x).toInt = w_x ∧
      (bv32OfSigned sc_s24).toInt = sc_s24 ∧
      prod.natAbs < 2 ^ B ∧
      prod.natAbs < i64WindowLimit ∧
      (bv64OfSigned prod).toInt = prod) ∧
    (∀ (eBase : Int) (cols : List (Int × Int × Int × Int)),
      cols.length ≤ 8 →
      (∀ c ∈ cols,
        (c.1 * c.2.1) * c.2.2.1 = 0 ∨
        (c.1.natAbs ≤ WMax ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
         c.2.2.1.natAbs < ScLim ∧ eBase ≤ c.2.2.2 ∧ c.2.2.2 ≤ eBase + (S : Int))) →
      let terms := cols.map (fun c => ((c.1 * c.2.1) * c.2.2.1, c.2.2.2))
      let sum8 := gidxBoundedSpanSumAt eBase terms
      sum8.natAbs < 2 ^ 60 ∧
      sum8.natAbs < i64WindowLimit ∧
      (bv64OfSigned sum8).toInt = sum8 ∧
      (gidxBv64SumFold eBase terms).toInt = sum8 ∧
      gidxRawMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
      gidxSkipZeroMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
      StickyAccI64Canonical (gidxSkipZeroMergeFold terms) ∧
      (sum8 = 0 ↔ (gidxSkipZeroMergeFold terms).acc = 0)) := by
  have hPowBLe57 : 2 ^ B ≤ 2 ^ 57 := Nat.pow_le_pow_right (by omega) (by omega)
  refine ⟨?_, ?_⟩
  · intro w_eff sc_s24 sgn_el sig11 hW _hSigLo hSigHi hSgn hSc
    dsimp only []
    have hSgnAbs : sgn_el.natAbs = 1 := by rcases hSgn with rfl | rfl <;> rfl
    let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
    let prod : Int := w_x * sc_s24
    have hWxAbs : w_x.natAbs = w_eff.natAbs * sig11 := by
      dsimp only [w_x]
      rw [Int.natAbs_mul, Int.natAbs_mul, hSgnAbs, Nat.one_mul, Int.natAbs_natCast]
    have hWxLe : w_x.natAbs ≤ WMax * 2047 := by
      rw [hWxAbs]; exact Nat.mul_le_mul hW (by omega)
    have hWxLt31 : w_x.natAbs < 2 ^ 31 := Nat.lt_of_le_of_lt hWxLe hWxI32
    have hScLt31 : sc_s24.natAbs < 2 ^ 31 := by omega
    have hProdLe : prod.natAbs ≤ WMax * 2047 * (ScLim - 1) := by
      dsimp only [prod]
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul hWxLe (by omega)
    have hProdLtB : prod.natAbs < 2 ^ B := Nat.lt_of_le_of_lt hProdLe hProdLim
    have hProdLt57 : prod.natAbs < 2 ^ 57 := Nat.lt_of_lt_of_le hProdLtB hPowBLe57
    have hProdWin : prod.natAbs < i64WindowLimit := by unfold i64WindowLimit; omega
    exact ⟨hWxLe,
           bv32OfSigned_toInt_exact w_x (by omega) (by omega),
           bv32OfSigned_toInt_exact sc_s24 (by omega) (by omega),
           hProdLtB, hProdWin,
           bv64OfSigned_toInt_exact prod (by omega) (by omega)⟩
  · intro eBase cols hLen hCols
    dsimp only []
    let terms := cols.map (fun c => ((c.1 * c.2.1) * c.2.2.1, c.2.2.2))
    have hTermsLen : terms.length ≤ 8 := by dsimp only [terms]; rw [List.length_map]; exact hLen
    have hTermsAll : ∀ te ∈ terms,
        te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int)) := by
      intro te hMem
      rcases List.mem_map.mp hMem with ⟨c, hcMem, rfl⟩
      rcases hCols c hcMem with hZ | ⟨hW, _hALo, hAHi, hSc, heLo, heHi⟩
      · exact Or.inl hZ
      · right
        have hProdLe : ((c.1 * c.2.1) * c.2.2.1).natAbs ≤ WMax * 2047 * (ScLim - 1) := by
          rw [Int.natAbs_mul, Int.natAbs_mul]
          exact Nat.mul_le_mul (Nat.mul_le_mul hW (by omega)) (by omega)
        exact ⟨Nat.lt_of_le_of_lt hProdLe hProdLim, heLo, heHi⟩
    have hMain := gidxBoundedSpan_main B S hBPos hBS eBase terms hTermsLen hTermsAll
    dsimp only [] at hMain
    exact ⟨hMain.2.2.1, hMain.2.2.2.1, hMain.2.2.2.2.1, hMain.2.2.2.2.2.1,
           hMain.2.2.2.2.2.2.2.2.1, hMain.2.2.2.2.2.2.2.2.2.1,
           hMain.2.2.2.2.2.2.2.2.2.2.2.2.1, hMain.2.2.2.2.2.2.2.2.2.2.2.2.2.2⟩

/-- **Primary Theorem 10 (`vulkan_gidx_8col_bounded_span_i64_sum_exact`):**
    Complete `Init`-only Lean `4.35.0` formal verification of the `8`-column bounded-span exact
    `i64` shift-and-add reduction for `.g_idx` `GPTQ` in `gpu_vulkan/gemv/gemv_prequant_vdot.comp`
    (`Core Rule 13`, `Phase V.55B`):
    1. **Universal `B + S <= 57` (`1 <= B`) `W - 2 = 60` Headroom & `BitVec 64` Non-Overflow Law:**
       For every `1 <= B`, `B + S <= 57`, `eBase : Int`, and `terms : List (Int × Int)` with
       `terms.length <= 8` where each `(p_i, e_i) ∈ terms` satisfies
       `p_i = 0 ∨ (p_i.natAbs < 2^B ∧ eBase <= e_i ∧ e_i <= eBase + S)`:
       - Every shifted term `t_i = gidxShiftedTermAt eBase (p_i, e_i)` satisfies `t_i.natAbs < 2^57`
         and `(bv64OfSigned t_i).toInt = t_i`,
       - Every partial prefix sum `prefSum` and final `sum8 = gidxBoundedSpanSumAt eBase terms`
         satisfies `sum8.natAbs < 2^60 < 2^62 = i64WindowLimit`, `(bv64OfSigned sum8).toInt = sum8`,
         and `(gidxBv64SumFold eBase terms).toInt = sum8` (`0` signed `i64` wraparound anywhere),
    2. **Bit-for-Bit Equivalence with `8`-Step `stickyAccI64MergeU64` Left-Fold (`fits = true`, `shrOvf = 0`):**
       Folding `stickyAccI64MergeU64` left-to-right from `stickyAccI64Zero` over raw un-canonicalized
       `⟨p_i, e_i⟩` (`gidxRawMergeFold terms`) AND skipping zero terms (`gidxSkipZeroMergeFold terms`):
       - Satisfies `natMsb hi.acc.natAbs + d <= 59 < 60`, `fits = true`, `shrOvf = 0`, and
         `r.absSum < 2^60` at **every** active merge step (`prevAcc.acc ≠ 0` and `p_i ≠ 0`),
       - Produces the **exact bit-for-bit identical `StickyAccI64State`** (`acc` and `exp2` equal)
         to `stickyAccI64Canonicalize ⟨sum8, eBase⟩` (and `if sum8 == 0 then stickyAccI64Zero else
         stickyAccI64Canonicalize ⟨sum8, eBase⟩`), satisfying `StickyAccI64Canonical` and
         `sum8 = 0 ↔ fold.acc = 0`,
    3. **Concrete Instantiations Across All `3` `.g_idx` `GPTQ` Hardware Regimes:**
       - **`(B = 30, S = 27)`:** `|w_eff| <= 256`, `1 <= sig11 < 2^11`, `|sc_s24| < 2048`
         (`|prod| < 2^30`, `(bv32OfSigned prod).toInt = prod`, `0` `i32` wrap, span `<= 27`),
       - **`(B = 39, S = 18)`:** `|w_eff| <= 16`, `1 <= sig11 < 2^11`, `|sc_s24| < 2^24`
         (`|prod| < 2^39`, standard `4`-bit `GPTQ` weights with full `24`-bit `FP32` scales, span `<= 18`),
       - **`(B = 44, S = 13)`:** `|w_eff| <= 512`, `1 <= sig11 < 2^11`, `|sc_s24| < 2^24`
         (`|prod| < 2^44`, full `|w_eff| <= 512` domain with full `24`-bit `FP32` scales, span `<= 13`). -/
theorem vulkan_gidx_8col_bounded_span_i64_sum_exact :
    -- (1) & (2) Universal `1 <= B`, `B + S <= 57`, `<= 8`-term exact `i64` sum & `StickyAccI64` fold identity
    (∀ (B S : Nat), 1 ≤ B → B + S ≤ 57 →
      ∀ (eBase : Int) (terms : List (Int × Int)),
        terms.length ≤ 8 →
        (∀ te ∈ terms, te.1 = 0 ∨ (te.1.natAbs < 2 ^ B ∧ eBase ≤ te.2 ∧ te.2 ≤ eBase + (S : Int))) →
        let sum8 := gidxBoundedSpanSumAt eBase terms
        let rawFold := gidxRawMergeFold terms
        let skipFold := gidxSkipZeroMergeFold terms
        let canon := stickyAccI64Canonicalize ⟨sum8, eBase⟩
        (∀ te ∈ terms,
          let t := gidxShiftedTermAt eBase te
          t.natAbs < 2 ^ 57 ∧ (bv64OfSigned t).toInt = t) ∧
        sum8.natAbs ≤ terms.length * (2 ^ 57 - 1) ∧
        sum8.natAbs < 2 ^ 60 ∧
        sum8.natAbs < i64WindowLimit ∧
        (bv64OfSigned sum8).toInt = sum8 ∧
        (gidxBv64SumFold eBase terms).toInt = sum8 ∧
        (∀ pref suff : List (Int × Int), terms = pref ++ suff →
          let prefSum := gidxBoundedSpanSumAt eBase pref
          prefSum.natAbs < 2 ^ 60 ∧
          prefSum.natAbs < i64WindowLimit ∧
          (bv64OfSigned prefSum).toInt = prefSum ∧
          (gidxBv64SumFold eBase pref).toInt = prefSum) ∧
        (∀ (pref suff : List (Int × Int)) (p e : Int), terms = pref ++ (p, e) :: suff →
          let prevAcc := gidxRawMergeFold pref
          prevAcc = gidxSkipZeroMergeFold pref ∧
          (prevAcc.acc ≠ 0 → p ≠ 0 →
            let swap : Bool := decide (e > prevAcc.exp2)
            let hi : StickyAccI64State := if swap then ⟨p, e⟩ else prevAcc
            let lo : StickyAccI64State := if swap then prevAcc else ⟨p, e⟩
            let d : Nat := (hi.exp2 - lo.exp2).toNat
            let r := stickySignMagMergeCore 62 hi.acc lo.acc d
            natMsb hi.acc.natAbs + d ≤ 59 ∧
            natMsb hi.acc.natAbs < 60 ∧
            r.fits = true ∧
            r.shrOvf = 0 ∧
            r.absSum < 2 ^ 60)) ∧
        rawFold = canon ∧
        skipFold = canon ∧
        canon = (if sum8 == 0 then stickyAccI64Zero else stickyAccI64Canonicalize ⟨sum8, eBase⟩) ∧
        StickyAccI64Canonical rawFold ∧
        StickyAccI64Canonical skipFold ∧
        (sum8 = 0 ↔ rawFold.acc = 0) ∧
        (sum8 = 0 ↔ skipFold.acc = 0)) ∧
    -- (3a) Regime `(B = 30, S = 27)`: `|w_eff| <= 256`, `1 <= sig11 < 2^11`, `|sc_s24| < 2048`
    ((∀ (w_eff sc_s24 sgn_el : Int) (sig11 : Nat),
        w_eff.natAbs ≤ 256 → 1 ≤ sig11 → sig11 < 2 ^ 11 →
        (sgn_el = 1 ∨ sgn_el = -1) → sc_s24.natAbs < 2048 →
        let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
        let prod : Int := w_x * sc_s24
        w_x.natAbs ≤ 256 * 2047 ∧
        (bv32OfSigned w_x).toInt = w_x ∧
        (bv32OfSigned sc_s24).toInt = sc_s24 ∧
        prod.natAbs < 2 ^ 30 ∧
        (bv32OfSigned prod).toInt = prod ∧
        prod.natAbs < i64WindowLimit ∧
        (bv64OfSigned prod).toInt = prod) ∧
     (∀ (eBase : Int) (cols : List (Int × Int × Int × Int)),
        cols.length ≤ 8 →
        (∀ c ∈ cols,
          (c.1 * c.2.1) * c.2.2.1 = 0 ∨
          (c.1.natAbs ≤ 256 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
           c.2.2.1.natAbs < 2048 ∧ eBase ≤ c.2.2.2 ∧ c.2.2.2 ≤ eBase + 27)) →
        let terms := cols.map (fun c => ((c.1 * c.2.1) * c.2.2.1, c.2.2.2))
        let sum8 := gidxBoundedSpanSumAt eBase terms
        sum8.natAbs < 2 ^ 60 ∧ sum8.natAbs < i64WindowLimit ∧
        (bv64OfSigned sum8).toInt = sum8 ∧ (gidxBv64SumFold eBase terms).toInt = sum8 ∧
        gidxRawMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        gidxSkipZeroMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        StickyAccI64Canonical (gidxSkipZeroMergeFold terms) ∧
        (sum8 = 0 ↔ (gidxSkipZeroMergeFold terms).acc = 0))) ∧
    -- (3b) Regime `(B = 39, S = 18)`: `|w_eff| <= 16`, `1 <= sig11 < 2^11`, `|sc_s24| < 2^24`
    ((∀ (w_eff sc_s24 sgn_el : Int) (sig11 : Nat),
        w_eff.natAbs ≤ 16 → 1 ≤ sig11 → sig11 < 2 ^ 11 →
        (sgn_el = 1 ∨ sgn_el = -1) → sc_s24.natAbs < 2 ^ 24 →
        let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
        let prod : Int := w_x * sc_s24
        w_x.natAbs ≤ 16 * 2047 ∧
        (bv32OfSigned w_x).toInt = w_x ∧
        (bv32OfSigned sc_s24).toInt = sc_s24 ∧
        prod.natAbs < 2 ^ 39 ∧
        prod.natAbs < i64WindowLimit ∧
        (bv64OfSigned prod).toInt = prod) ∧
     (∀ (eBase : Int) (cols : List (Int × Int × Int × Int)),
        cols.length ≤ 8 →
        (∀ c ∈ cols,
          (c.1 * c.2.1) * c.2.2.1 = 0 ∨
          (c.1.natAbs ≤ 16 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
           c.2.2.1.natAbs < 2 ^ 24 ∧ eBase ≤ c.2.2.2 ∧ c.2.2.2 ≤ eBase + 18)) →
        let terms := cols.map (fun c => ((c.1 * c.2.1) * c.2.2.1, c.2.2.2))
        let sum8 := gidxBoundedSpanSumAt eBase terms
        sum8.natAbs < 2 ^ 60 ∧ sum8.natAbs < i64WindowLimit ∧
        (bv64OfSigned sum8).toInt = sum8 ∧ (gidxBv64SumFold eBase terms).toInt = sum8 ∧
        gidxRawMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        gidxSkipZeroMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        StickyAccI64Canonical (gidxSkipZeroMergeFold terms) ∧
        (sum8 = 0 ↔ (gidxSkipZeroMergeFold terms).acc = 0))) ∧
    -- (3c) Regime `(B = 44, S = 13)`: `|w_eff| <= 512`, `1 <= sig11 < 2^11`, `|sc_s24| < 2^24`
    ((∀ (w_eff sc_s24 sgn_el : Int) (sig11 : Nat),
        w_eff.natAbs ≤ 512 → 1 ≤ sig11 → sig11 < 2 ^ 11 →
        (sgn_el = 1 ∨ sgn_el = -1) → sc_s24.natAbs < 2 ^ 24 →
        let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
        let prod : Int := w_x * sc_s24
        w_x.natAbs ≤ 512 * 2047 ∧
        (bv32OfSigned w_x).toInt = w_x ∧
        (bv32OfSigned sc_s24).toInt = sc_s24 ∧
        prod.natAbs < 2 ^ 44 ∧
        prod.natAbs < i64WindowLimit ∧
        (bv64OfSigned prod).toInt = prod) ∧
     (∀ (eBase : Int) (cols : List (Int × Int × Int × Int)),
        cols.length ≤ 8 →
        (∀ c ∈ cols,
          (c.1 * c.2.1) * c.2.2.1 = 0 ∨
          (c.1.natAbs ≤ 512 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
           c.2.2.1.natAbs < 2 ^ 24 ∧ eBase ≤ c.2.2.2 ∧ c.2.2.2 ≤ eBase + 13)) →
        let terms := cols.map (fun c => ((c.1 * c.2.1) * c.2.2.1, c.2.2.2))
        let sum8 := gidxBoundedSpanSumAt eBase terms
        sum8.natAbs < 2 ^ 60 ∧ sum8.natAbs < i64WindowLimit ∧
        (bv64OfSigned sum8).toInt = sum8 ∧ (gidxBv64SumFold eBase terms).toInt = sum8 ∧
        gidxRawMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        gidxSkipZeroMergeFold terms = stickyAccI64Canonicalize ⟨sum8, eBase⟩ ∧
        StickyAccI64Canonical (gidxSkipZeroMergeFold terms) ∧
        (sum8 = 0 ↔ (gidxSkipZeroMergeFold terms).acc = 0))) := by
  have hR30 := gidxRegime_col_and_fold 30 27 256 2048
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have hR39 := gidxRegime_col_and_fold 39 18 16 (2 ^ 24)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have hR44 := gidxRegime_col_and_fold 44 13 512 (2 ^ 24)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  refine ⟨fun B S hBPos hBS eBase terms hLen hAll =>
            gidxBoundedSpan_main B S hBPos hBS eBase terms hLen hAll,
          ⟨?_, hR30.2⟩, hR39, hR44⟩
  intro w_eff sc_s24 sgn_el sig11 hW hSigLo hSigHi hSgn hSc
  have hCol := hR30.1 w_eff sc_s24 sgn_el sig11 hW hSigLo hSigHi hSgn hSc
  dsimp only [] at hCol ⊢
  have hProdLt30 : ((w_eff * (sgn_el * (sig11 : Int))) * sc_s24).natAbs < 2 ^ 30 := hCol.2.2.2.1
  exact ⟨hCol.1, hCol.2.1, hCol.2.2.1, hProdLt30,
         bv32OfSigned_toInt_exact _ (by omega) (by omega),
         hCol.2.2.2.2.1, hCol.2.2.2.2.2⟩

/-! ## 11. `NVFP4` Packed-`8` SWAR `0x44444444` `q_b` Subgroup Ballot Skip (`Phase V.58`) -/

/-- Extract the `k`-th `4`-bit `NVFP4` (`E2M1`) code nibble (`k in 0..7`) from a `32`-bit word
    packing `8` consecutive `NVFP4` weights. -/
def extractNvfp4PackedNib (packed8 : BitVec 32) (k : Fin 8) : Fin 16 :=
  ⟨((packed8 >>> (4 * k.val)) &&& 0xF#32).toNat, by
    rw [BitVec.toNat_and]
    change _ &&& (2 ^ 4 - 1) < 16
    rw [Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)⟩

/-- Hardware `32`-bit SWAR mask testing whether any of the `8` packed `NVFP4` (`E2M1`) nibbles in
    `packed8` has magnitude code `>= 6` (`|v| in {4.0, 6.0}`, bits `2` and `1` both `1`). -/
def nvfp4SwarQbActiveMask (packed8 : BitVec 32) : BitVec 32 :=
  (packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)

private theorem mask44444444_testBit_slot (k : Fin 8) :
    (0x44444444 : Nat).testBit (4 * k.val + 2) = true := by
  revert k; decide

private theorem mask44444444_testBit_nonSlot (i : Fin 32) (h : i.val % 4 ≠ 2) :
    (0x44444444 : Nat).testBit i.val = false := by
  revert h i; decide

private theorem fin8_ge6_iff_bits21 (m : Fin 8) :
    6 ≤ m.val ↔ (m.val.testBit 2 = true ∧ m.val.testBit 1 = true) := by
  revert m; decide

private theorem nvfp4SwarMask_slot_iff_ge6 (packed8 : BitVec 32) (k : Fin 8) :
    ((nvfp4SwarQbActiveMask packed8).toNat).testBit (4 * k.val + 2) = true ↔
      6 ≤ ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat := by
  let x := packed8.toNat
  have hMaskNat : (nvfp4SwarQbActiveMask packed8).toNat =
      (x &&& 0x44444444) &&& (((x <<< 1) % 2 ^ 32) &&& 0x44444444) := by
    unfold nvfp4SwarQbActiveMask
    rw [BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_shiftLeft]
    rfl
  have hSlotLt32 : 4 * k.val + 2 < 32 := by omega
  have hSlotDec : decide (4 * k.val + 2 < 32) = true := decide_eq_true hSlotLt32
  have hShlBit : (x <<< 1).testBit (4 * k.val + 2) = x.testBit (4 * k.val + 1) := by
    have hIdx : 4 * k.val + 2 = (4 * k.val + 1) + 1 := by omega
    rw [hIdx, Nat.testBit_add, Nat.shiftLeft_eq]
    have hDiv : (x * 2 ^ 1) / 2 ^ 1 = x := by omega
    rw [hDiv]
  have hMaskBit : ((nvfp4SwarQbActiveMask packed8).toNat).testBit (4 * k.val + 2) =
      (x.testBit (4 * k.val + 2) && x.testBit (4 * k.val + 1)) := by
    rw [hMaskNat, Nat.testBit_and, Nat.testBit_and, Nat.testBit_and,
        mask44444444_testBit_slot k, Nat.testBit_mod_two_pow, hSlotDec,
        Bool.true_and, Bool.and_true, Bool.and_true, hShlBit]
  let mag3 := ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat
  have hMag3Eq : mag3 = (x >>> (4 * k.val)) &&& 7 := by
    dsimp only [mag3, x]
    rw [BitVec.toNat_and, BitVec.toNat_ushiftRight]
    rfl
  have hMag3Lt8 : mag3 < 8 := by
    rw [hMag3Eq]
    change _ &&& (2 ^ 3 - 1) < 8
    rw [Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_lt _ (by decide)
  have hMagBit2 : mag3.testBit 2 = x.testBit (4 * k.val + 2) := by
    rw [hMag3Eq, Nat.testBit_and, show (7 : Nat).testBit 2 = true by decide, Bool.and_true,
        Nat.shiftRight_eq_div_pow, ← Nat.testBit_add x 2 (4 * k.val), Nat.add_comm 2 (4 * k.val)]
  have hMagBit1 : mag3.testBit 1 = x.testBit (4 * k.val + 1) := by
    rw [hMag3Eq, Nat.testBit_and, show (7 : Nat).testBit 1 = true by decide, Bool.and_true,
        Nat.shiftRight_eq_div_pow, ← Nat.testBit_add x 1 (4 * k.val), Nat.add_comm 1 (4 * k.val)]
  rw [hMaskBit, Bool.and_eq_true]
  have hFin8 := fin8_ge6_iff_bits21 ⟨mag3, hMag3Lt8⟩
  dsimp only [] at hFin8
  rw [hMagBit2, hMagBit1] at hFin8
  exact hFin8.symm

/-- **Primary Theorem 11 (`vulkan_nvfp4_swar_qb_ballot_skip_exact`, `Phase V.58`):**
    Complete `2^32` machine-checked verification of the `32`-bit SWAR `0x44444444` `NVFP4` (`E2M1`)
    `q_b` activity mask and subgroup ballot skip:
    1. **Exact `BitVec 32` SWAR Equivalence:** For ALL `packed8 : BitVec 32`,
       `((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) != 0#32` (both in
       `Prop` `≠ 0#32` and `Bool` `!= 0#32 = true`, and equivalently `(packed8 &&& (packed8 <<< 1)) &&& 0x44444444#32`)
       holds if and only if `∃ k : Fin 8, 6 <= ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat`.
    2. **Direct Bridge to `nvfp4_qb_active_iff_top2_mag` (`ExactFunnelAndDirectLayout.lean:554`):**
       Across all `8` packed `NVFP4` nibbles, the SWAR mask is non-zero iff at least one nibble has
       `lutNibbleSigned lutPosB c_k ≠ 0` (`qbActiveBit c_k = 1`), and equals `0#32` iff all `8`
       nibbles satisfy `lutNibbleSigned lutPosB c_k = 0` (`qbActiveBit c_k = 0`).
    3. **Subgroup-All `q_b` Dot-Product Skip Exactness:** Whenever `subgroupAll(mask == 0u)` holds
       across all `S` lanes of a subgroup, skipping the second `q_b` integer dot product preserves
       the exact `2 * E2M1` inner product `∑ e2m1TwiceVal(c_k) * x_k = ∑ qa_k * x_k` on every lane
       with zero error. -/
theorem vulkan_nvfp4_swar_qb_ballot_skip_exact :
    -- (1) Exact `BitVec 32` SWAR `0x44444444` equivalence (`Prop` `≠`, `Bool` `!=`, and single-mask form)
    (∀ packed8 : BitVec 32,
      (((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) ≠ 0#32 ↔
        ∃ k : Fin 8, 6 ≤ ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat) ∧
      ((((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) != 0#32) = true ↔
        ∃ k : Fin 8, 6 ≤ ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat) ∧
      ((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) =
        ((packed8 &&& (packed8 <<< 1)) &&& 0x44444444#32)) ∧
    -- (2) Direct bridge to `nvfp4_qb_active_iff_top2_mag` & `qbActiveBit` across all `8` nibbles
    (∀ packed8 : BitVec 32,
      (((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) ≠ 0#32 ↔
        ∃ k : Fin 8, lutNibbleSigned lutPosB (extractNvfp4PackedNib packed8 k) ≠ 0) ∧
      (((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) = 0#32 ↔
        ∀ k : Fin 8,
          lutNibbleSigned lutPosB (extractNvfp4PackedNib packed8 k) = 0 ∧
          qbActiveBit (extractNvfp4PackedNib packed8 k) = 0)) ∧
    -- (3) Subgroup-all (`subgroupAll(mask == 0u)`) exact `q_b` dot-product skip across arbitrary `S`
    (∀ (S : Nat) (lanes : Fin S → BitVec 32) (x : Fin S → Fin 8 → Int),
      (∀ lane : Fin S,
        ((lanes lane &&& 0x44444444#32) &&& ((lanes lane <<< 1) &&& 0x44444444#32)) = 0#32) →
      ∀ lane : Fin S,
        vecDot
          (fun k => if hk : k < 8 then e2m1TwiceVal (extractNvfp4PackedNib (lanes lane) ⟨k, hk⟩) else 0)
          (fun k => if hk : k < 8 then x lane ⟨k, hk⟩ else 0) 8 =
        vecDot
          (fun k => if hk : k < 8 then lutNibbleSigned lutPosA (extractNvfp4PackedNib (lanes lane) ⟨k, hk⟩) else 0)
          (fun k => if hk : k < 8 then x lane ⟨k, hk⟩ else 0) 8) := by
  have hMainIff : ∀ packed8 : BitVec 32,
      nvfp4SwarQbActiveMask packed8 ≠ 0#32 ↔
        ∃ k : Fin 8, 6 ≤ ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat := by
    intro packed8
    constructor
    · intro hNe
      by_cases hEx : ∃ k : Fin 8, 6 ≤ ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat
      · exact hEx
      · exfalso
        have hZeroNat : (nvfp4SwarQbActiveMask packed8).toNat = 0 := by
          apply Nat.eq_of_testBit_eq
          intro i
          rw [Nat.zero_testBit]
          by_cases hi32 : i < 32
          · by_cases hMod2 : i % 4 = 2
            · let k : Fin 8 := ⟨i / 4, by omega⟩
              have hiEq : 4 * k.val + 2 = i := by dsimp only [k]; omega
              rw [← hiEq]
              apply Bool.eq_false_iff.mpr
              intro hBitTrue
              exact hEx ⟨k, (nvfp4SwarMask_slot_iff_ge6 packed8 k).mp hBitTrue⟩
            · unfold nvfp4SwarQbActiveMask
              rw [BitVec.toNat_and, BitVec.toNat_and, Nat.testBit_and, Nat.testBit_and]
              have hFalse : (0x44444444#32).toNat.testBit i = false :=
                mask44444444_testBit_nonSlot ⟨i, hi32⟩ hMod2
              rw [hFalse, Bool.and_false, Bool.false_and]
          · apply Nat.testBit_lt_two_pow
            exact Nat.lt_of_lt_of_le (nvfp4SwarQbActiveMask packed8).isLt
              (Nat.pow_le_pow_right (by omega) (by omega))
        exact hNe (BitVec.eq_of_toNat_eq hZeroNat)
    · rintro ⟨k, hkGe6⟩ hEq0
      have hBitTrue := (nvfp4SwarMask_slot_iff_ge6 packed8 k).mpr hkGe6
      have hToNat0 : (nvfp4SwarQbActiveMask packed8).toNat = 0 := by rw [hEq0]; rfl
      rw [hToNat0, Nat.zero_testBit] at hBitTrue
      cases hBitTrue
  have hNibMod8 : ∀ (packed8 : BitVec 32) (k : Fin 8),
      (extractNvfp4PackedNib packed8 k).val % 8 =
        ((packed8 >>> (4 * k.val)) &&& 0x7#32).toNat := by
    intro packed8 k
    dsimp only [extractNvfp4PackedNib]
    rw [BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_ushiftRight]
    change (((packed8.toNat >>> (4 * k.val)) &&& (2 ^ 4 - 1)) % 8) =
      ((packed8.toNat >>> (4 * k.val)) &&& (2 ^ 3 - 1))
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod]
    omega
  refine ⟨?_, ?_, ?_⟩
  · intro packed8
    have hIff := hMainIff packed8
    unfold nvfp4SwarQbActiveMask at hIff
    refine ⟨hIff, ?_, ?_⟩
    · rw [bne_iff_ne]; exact hIff
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_and, BitVec.toNat_and, BitVec.toNat_and,
          BitVec.toNat_and, BitVec.toNat_and]
      apply Nat.eq_of_testBit_eq
      intro i
      simp only [Nat.testBit_and]
      cases (packed8.toNat.testBit i) <;>
        cases ((packed8 <<< 1).toNat.testBit i) <;>
        cases ((0x44444444#32).toNat.testBit i) <;> rfl
  · intro packed8
    have hIff := hMainIff packed8
    unfold nvfp4SwarQbActiveMask at hIff
    constructor
    · rw [hIff]
      constructor
      · rintro ⟨k, hk⟩
        refine ⟨k, (nvfp4_qb_active_iff_top2_mag (extractNvfp4PackedNib packed8 k)).1.mpr ?_⟩
        rw [hNibMod8]; exact hk
      · rintro ⟨k, hkNe⟩
        refine ⟨k, ?_⟩
        have hGe := (nvfp4_qb_active_iff_top2_mag (extractNvfp4PackedNib packed8 k)).1.mp hkNe
        rw [← hNibMod8]; exact hGe
    · constructor
      · intro hEq0 k
        have hNotEx : ¬ ∃ j : Fin 8, 6 ≤ ((packed8 >>> (4 * j.val)) &&& 0x7#32).toNat := by
          intro hEx
          exact (hIff.mpr hEx) hEq0
        have hLt6 : ¬ (6 ≤ (extractNvfp4PackedNib packed8 k).val % 8) := by
          rw [hNibMod8]
          exact fun hGe => hNotEx ⟨k, hGe⟩
        have hQb := nvfp4_qb_active_iff_top2_mag (extractNvfp4PackedNib packed8 k)
        have hQbZero : lutNibbleSigned lutPosB (extractNvfp4PackedNib packed8 k) = 0 := by
          by_cases hNz : lutNibbleSigned lutPosB (extractNvfp4PackedNib packed8 k) = 0
          · exact hNz
          · exact False.elim (hLt6 (hQb.1.mp hNz))
        refine ⟨hQbZero, ?_⟩
        rw [hQb.2]
        simp [hLt6]
      · intro hAllZero
        by_cases hEq0 : ((packed8 &&& 0x44444444#32) &&& ((packed8 <<< 1) &&& 0x44444444#32)) = 0#32
        · exact hEq0
        · rcases hIff.mp hEq0 with ⟨k, hkGe⟩
          have hNz := (nvfp4_qb_active_iff_top2_mag (extractNvfp4PackedNib packed8 k)).1.mpr
            (by rw [hNibMod8]; exact hkGe)
          exact False.elim (hNz (hAllZero k).1)
  · intro S lanes x hAllLanes lane
    have hZeroMask := hAllLanes lane
    have hNotEx : ¬ ∃ j : Fin 8, 6 ≤ ((lanes lane >>> (4 * j.val)) &&& 0x7#32).toNat := by
      intro hEx
      have hNe := (hMainIff (lanes lane)).mpr hEx
      unfold nvfp4SwarQbActiveMask at hNe
      exact hNe hZeroMask
    apply vecDot_eq_of_pointwise
    intro k hkLt8
    simp only [hkLt8, ↓reduceDIte]
    let c := extractNvfp4PackedNib (lanes lane) ⟨k, hkLt8⟩
    have hSumEq : lutNibbleSigned lutPosA c + lutNibbleSigned lutPosB c = e2m1TwiceVal c :=
      (nvfp4_inreg_lut_bijection c).2.2.1
    have hQbZero : lutNibbleSigned lutPosB c = 0 := by
      by_cases hNz : lutNibbleSigned lutPosB c = 0
      · exact hNz
      · have hGe := (nvfp4_qb_active_iff_top2_mag c).1.mp hNz
        dsimp only [c] at hGe
        rw [hNibMod8] at hGe
        exact False.elim (hNotEx ⟨⟨k, hkLt8⟩, hGe⟩)
    change e2m1TwiceVal c = lutNibbleSigned lutPosA c
    omega

/-! ## 12. Unified GDDR6 & Matrix-Core Roofline Law (`Multi-Slice Int` vs `Packed-Float SWAR`) -/

/-- Exact rational latency `(num / den)` in units of `10^-11` seconds (`10 fs`), avoiding all float rounding:
    - `tileBytes` at `bw10` (`0.1 GB/s = 10^8 B/s`) takes `(1000 * tileBytes) / bw10` (`10 fs`),
    - `ops` at `tops10` (`0.1 TOPS = 10^11 ops/s`) takes `ops / tops10` (`10 fs`). -/
structure PosRat10fs where
  num : Nat
  den : Nat
  deriving DecidableEq, Repr

/-- Exact cross-multiplied non-strict rational inequality `a <= b`. -/
def rat10fsLe (a b : PosRat10fs) : Prop :=
  a.num * b.den ≤ b.num * a.den

/-- Exact cross-multiplied strict rational inequality `a < b`. -/
def rat10fsLt (a b : PosRat10fs) : Prop :=
  a.num * b.den < b.num * a.den

/-- Exact cross-multiplied rational equality `a == b`. -/
def rat10fsEq (a b : PosRat10fs) : Prop :=
  a.num * b.den = b.num * a.den

/-- Exact rational addition `(a.num * b.den + b.num * a.den) / (a.den * b.den)`. -/
def rat10fsAdd (a b : PosRat10fs) : PosRat10fs :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den⟩

/-- Exact rational roofline maximum `max(a, b)`. -/
def rat10fsMax (a b : PosRat10fs) : PosRat10fs :=
  if a.num * b.den ≤ b.num * a.den then b else a

/-- GDDR6 `[16 x 64]` tile memory transfer time `(1000 * tileBytes) / bw10` (`10 fs`). -/
def gddr6TileMem10fs (tileBytes bw10 : Nat) : PosRat10fs :=
  ⟨1000 * tileBytes, bw10⟩

/-- Zero-unpack `[16 x 64]` Matrix-Core roofline time `max(T_mem, (2048 * nTokens) / tops10)` (`10 fs`). -/
def directIntTileRoofline10fs (tileBytes bw10 tops10 nTokens : Nat) : PosRat10fs :=
  rat10fsMax (gddr6TileMem10fs tileBytes bw10) ⟨2048 * nTokens, tops10⟩

/-- Packed-float SWAR (`subfmt 22`) `[16 x 64]` roofline time `max(T_mem, T_swar + T_wmma)` (`10 fs`). -/
def swarFloatTileRoofline10fs (tileBytes bw10 wmmaTops10 swarOps valuTops10 nTokens : Nat) : PosRat10fs :=
  rat10fsMax (gddr6TileMem10fs tileBytes bw10)
    (rat10fsAdd ⟨swarOps, valuTops10⟩ ⟨2048 * nTokens, wmmaTops10⟩)

private theorem cancel_pos_right {a b c : Nat} (_hc : 0 < c) (h : a * c < b * c) : a < b := by
  rw [Nat.mul_comm a c, Nat.mul_comm b c] at h
  exact Nat.lt_of_mul_lt_mul_left h

/-- Monotonicity of exact rational `max`: if `a1 < a2` and `b1 < b2` (with positive denominators),
    then `max(a1, b1) < max(a2, b2)`. -/
theorem rat10fsMax_lt_of_lt_of_lt (a1 b1 a2 b2 : PosRat10fs)
    (_ha1 : 0 < a1.den) (hb1 : 0 < b1.den) (ha2 : 0 < a2.den) (hb2 : 0 < b2.den)
    (ha : rat10fsLt a1 a2) (hb : rat10fsLt b1 b2) :
    rat10fsLt (rat10fsMax a1 b1) (rat10fsMax a2 b2) := by
  unfold rat10fsMax rat10fsLt at *
  by_cases h1 : a1.num * b1.den ≤ b1.num * a1.den <;>
    by_cases h2 : a2.num * b2.den ≤ b2.num * a2.den
  · simp only [h1, h2, ↓reduceIte]
    exact hb
  · simp only [h1, h2, ↓reduceIte]
    have h2gt : b2.num * a2.den < a2.num * b2.den := Nat.lt_of_not_le h2
    have hm1 : b1.num * b2.den * a2.den < b2.num * b1.den * a2.den :=
      Nat.mul_lt_mul_of_pos_right hb ha2
    have hm2 : b2.num * a2.den * b1.den < a2.num * b2.den * b1.den :=
      Nat.mul_lt_mul_of_pos_right h2gt hb1
    have hMid : b2.num * b1.den * a2.den = b2.num * a2.den * b1.den := by
      rw [Nat.mul_assoc, Nat.mul_comm b1.den a2.den, ← Nat.mul_assoc]
    have hLhs : b1.num * b2.den * a2.den = b1.num * a2.den * b2.den := by
      rw [Nat.mul_assoc, Nat.mul_comm b2.den a2.den, ← Nat.mul_assoc]
    have hRhs : a2.num * b2.den * b1.den = a2.num * b1.den * b2.den := by
      rw [Nat.mul_assoc, Nat.mul_comm b2.den b1.den, ← Nat.mul_assoc]
    have hChain : b1.num * a2.den * b2.den < a2.num * b1.den * b2.den := by
      rw [← hLhs, ← hRhs]
      exact Nat.lt_trans hm1 (by rw [hMid]; exact hm2)
    exact cancel_pos_right hb2 hChain
  · simp only [h1, h2, ↓reduceIte]
    have hm1 : a1.num * a2.den * b2.den < a2.num * a1.den * b2.den :=
      Nat.mul_lt_mul_of_pos_right ha hb2
    have hm2 : a2.num * b2.den * a1.den ≤ b2.num * a2.den * a1.den :=
      Nat.mul_le_mul_right a1.den h2
    have hMid : a2.num * a1.den * b2.den = a2.num * b2.den * a1.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a1.den b2.den, ← Nat.mul_assoc]
    have hLhs : a1.num * a2.den * b2.den = a1.num * b2.den * a2.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a2.den b2.den, ← Nat.mul_assoc]
    have hRhs : b2.num * a2.den * a1.den = b2.num * a1.den * a2.den := by
      rw [Nat.mul_assoc, Nat.mul_comm a2.den a1.den, ← Nat.mul_assoc]
    have hChain : a1.num * b2.den * a2.den < b2.num * a1.den * a2.den := by
      rw [← hLhs, ← hRhs]
      exact Nat.lt_of_lt_of_le hm1 (by rw [hMid]; exact hm2)
    exact cancel_pos_right ha2 hChain
  · simp only [h1, h2, ↓reduceIte]
    exact ha

/-- **Primary Theorem 12 (`vulkan_gddr6_multislice_vs_packed_float_roofline_law`):**
    Unified exact rational (`10 fs` units) GDDR6 (`540.0 GB/s` = `5400`) & RDNA 4 Matrix-Core /
    Wave32 `u32` VALU (`24.0 TOPS` = `240`) roofline law comparing register-accumulated multi-slice
    integer tiles (`subfmt 9` `1424 B` `306.2 TOPS`, `subfmt 10` `1600 B` `255.2 TOPS`, `subfmt 11`
    `1728 B` `255.2 TOPS`, `subfmt 20` `1936 B` `208.8 TOPS`) against SWAR packed-float `subfmt 22`
    (`1424 B`, `191.4 TFLOPS` + `5120` SWAR VALU ops) and native `BF16` (`2048 B`, `191.4 TFLOPS`). -/
theorem vulkan_gddr6_multislice_vs_packed_float_roofline_law :
    -- (1) Universal all-`N`, all-bandwidth strict dominance of `subfmt 9/10/11/20` over native `BF16`
    (∀ (bw10 nTokens : Nat), 0 < bw10 → 1 ≤ nTokens →
      (∀ (tileBytes tops10 : Nat), tileBytes < 2048 → 1914 < tops10 →
        rat10fsLt (directIntTileRoofline10fs tileBytes bw10 tops10 nTokens)
                  (directIntTileRoofline10fs 2048 bw10 1914 nTokens)) ∧
      rat10fsLt (directIntTileRoofline10fs 1424 bw10 3062 nTokens)
                (directIntTileRoofline10fs 2048 bw10 1914 nTokens) ∧
      rat10fsLt (directIntTileRoofline10fs 1600 bw10 2552 nTokens)
                (directIntTileRoofline10fs 2048 bw10 1914 nTokens) ∧
      rat10fsLt (directIntTileRoofline10fs 1728 bw10 2552 nTokens)
                (directIntTileRoofline10fs 2048 bw10 1914 nTokens) ∧
      rat10fsLt (directIntTileRoofline10fs 1936 bw10 2088 nTokens)
                (directIntTileRoofline10fs 2048 bw10 1914 nTokens)) ∧
    -- (2) `subfmt 22` SWAR unpack compute inversion above the GDDR6 ridge (`N >= 335` 1x, `N >= 17` per-tok)
    (∀ nTokens : Nat, 1 ≤ nTokens →
      (rat10fsLt (directIntTileRoofline10fs 2048 5400 1914 nTokens)
                 (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ↔ 335 ≤ nTokens) ∧
      (rat10fsLt (directIntTileRoofline10fs 2048 5400 1914 nTokens)
                 (swarFloatTileRoofline10fs 1424 5400 1914 (5120 * nTokens) 240 nTokens) ↔ 17 ≤ nTokens)) ∧
    -- (3) Exact GDDR6 `N = 1` ordering, `subfmt 9` Pareto superiority, & exact multi-slice `N*` crossovers
    ((rat10fsEq (directIntTileRoofline10fs 1424 5400 3062 1)
                (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 1) ∧
      rat10fsLt (directIntTileRoofline10fs 1424 5400 3062 1)
                (directIntTileRoofline10fs 1600 5400 2552 1) ∧
      rat10fsLt (directIntTileRoofline10fs 1600 5400 2552 1)
                (directIntTileRoofline10fs 1728 5400 2552 1) ∧
      rat10fsLt (directIntTileRoofline10fs 1728 5400 2552 1)
                (directIntTileRoofline10fs 1936 5400 2088 1) ∧
      rat10fsLt (directIntTileRoofline10fs 1936 5400 2088 1)
                (directIntTileRoofline10fs 2048 5400 1914 1)) ∧
     (∀ nTokens : Nat, 1 ≤ nTokens →
       rat10fsLe (directIntTileRoofline10fs 1424 5400 3062 nTokens)
                 (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1424 5400 3062 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ↔ 227 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1600 5400 2552 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ↔ 257 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1728 5400 2552 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ↔ 280 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1936 5400 2088 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 5120 240 nTokens) ↔ 316 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1424 5400 3062 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 (5120 * nTokens) 240 nTokens) ↔ 12 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1600 5400 2552 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 (5120 * nTokens) 240 nTokens) ↔ 14 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1728 5400 2552 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 (5120 * nTokens) 240 nTokens) ↔ 15 ≤ nTokens) ∧
       (rat10fsLt (directIntTileRoofline10fs 1936 5400 2088 nTokens)
                  (swarFloatTileRoofline10fs 1424 5400 1914 (5120 * nTokens) 240 nTokens) ↔ 17 ≤ nTokens))) ∧
    -- (4) Refutation of overly-conservative `N = 1` TOPS erasure & GDDR6-billed `L3` `H_64` slicer heuristics
    ((∀ (tileBytes tops10 : Nat), 1424 ≤ tileBytes → 8 ≤ tops10 →
        rat10fsEq (directIntTileRoofline10fs tileBytes 5400 tops10 1)
                  (gddr6TileMem10fs tileBytes 5400)) ∧
     (∀ (kCols bwGddr6 bwL3 : Nat), 1 ≤ kCols → kCols ≤ 8388608 → 0 < bwGddr6 → 4 * bwGddr6 ≤ bwL3 →
        8 * kCols ≤ 67108864 ∧
        rat10fsLe ⟨1000 * (8 * kCols), bwL3⟩ ⟨250 * (8 * kCols), bwGddr6⟩)) := by
  have hDom : ∀ (tileBytes bw10 tops10 nTokens : Nat),
      0 < bw10 → 1 ≤ nTokens → tileBytes < 2048 → 1914 < tops10 →
      rat10fsLt (directIntTileRoofline10fs tileBytes bw10 tops10 nTokens)
                (directIntTileRoofline10fs 2048 bw10 1914 nTokens) := by
    intro tileBytes bw10 tops10 nTokens hBw hTok hBytes hTops
    apply rat10fsMax_lt_of_lt_of_lt _ _ _ _ hBw (by dsimp only []; omega) hBw (by dsimp only []; omega)
    · unfold rat10fsLt gddr6TileMem10fs
      dsimp only []
      exact Nat.mul_lt_mul_of_pos_right (by omega : 1000 * tileBytes < 1000 * 2048) hBw
    · unfold rat10fsLt
      dsimp only []
      exact Nat.mul_lt_mul_of_pos_left hTops (by omega : 0 < 2048 * nTokens)
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro bw10 nTokens hBw hTok
    refine ⟨fun b t hb ht => hDom b bw10 t nTokens hBw hTok hb ht,
            hDom 1424 bw10 3062 nTokens hBw hTok (by decide) (by decide),
            hDom 1600 bw10 2552 nTokens hBw hTok (by decide) (by decide),
            hDom 1728 bw10 2552 nTokens hBw hTok (by decide) (by decide),
            hDom 1936 bw10 2088 nTokens hBw hTok (by decide) (by decide)⟩
  · intro nTokens _hTok
    unfold directIntTileRoofline10fs swarFloatTileRoofline10fs gddr6TileMem10fs
      rat10fsMax rat10fsAdd rat10fsLt
    dsimp only []
    simp only [Nat.reduceMul]
    constructor
    · split <;> split <;> dsimp only [] <;> (try simp only [Nat.reduceMul]) <;> omega
    · split <;> split <;> dsimp only [] <;> (try simp only [Nat.reduceMul]) <;> omega
  · refine ⟨?_, ?_⟩
    · unfold directIntTileRoofline10fs swarFloatTileRoofline10fs gddr6TileMem10fs
        rat10fsMax rat10fsAdd rat10fsEq rat10fsLt
      dsimp only []
      refine ⟨by decide, by decide, by decide, by decide, by decide⟩
    · intro nTokens _hTok
      unfold directIntTileRoofline10fs swarFloatTileRoofline10fs gddr6TileMem10fs
        rat10fsMax rat10fsAdd rat10fsLe rat10fsLt
      dsimp only []
      simp only [Nat.reduceMul]
      refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
        (split <;> split <;> dsimp only [] <;> (try simp only [Nat.reduceMul]) <;> omega)
  · refine ⟨?_, ?_⟩
    · intro tileBytes tops10 hBytes hTops
      unfold directIntTileRoofline10fs gddr6TileMem10fs rat10fsMax rat10fsEq
      dsimp only []
      have hProd : 1000 * 1424 * 8 ≤ 1000 * tileBytes * tops10 :=
        Nat.mul_le_mul (by omega) hTops
      have hNotLe : ¬ (1000 * tileBytes * tops10 ≤ 2048 * 1 * 5400) := by omega
      simp only [hNotLe, ↓reduceIte]
    · intro kCols bwGddr6 bwL3 _hkLo hkHi _hBwPos hBwL3
      refine ⟨by omega, ?_⟩
      unfold rat10fsLe
      dsimp only []
      have hScale : 1000 * (8 * kCols) * bwGddr6 = 250 * (8 * kCols) * (4 * bwGddr6) := by
        have h1000 : (1000 : Nat) = 250 * 4 := rfl
        rw [h1000, Nat.mul_assoc 250 4 (8 * kCols), Nat.mul_comm 4 (8 * kCols),
            ← Nat.mul_assoc 250 (8 * kCols) 4, Nat.mul_assoc (250 * (8 * kCols)) 4 bwGddr6]
      rw [hScale]
      exact Nat.mul_le_mul_left (250 * (8 * kCols)) hBwL3

/-! ## 13. Permuted `.g_idx` `GPTQ` `subfmt 2` Unscaled `i64` Bounded-Span & Hoisted Scale (`Phase V.62`) -/

private theorem gidxShiftedTermAt_mul_scale (eBase eSc sc : Int) (te : Int × Int) :
    gidxShiftedTermAt eBase te * sc =
      gidxShiftedTermAt (eBase + eSc) (te.1 * sc, te.2 + eSc) := by
  by_cases hp : te.1 = 0
  · have hb0 : (te.1 == 0) = true := beq_iff_eq.mpr hp
    have hpSc0 : te.1 * sc = 0 := by rw [hp, Int.zero_mul]
    have hbSc0 : (te.1 * sc == 0) = true := beq_iff_eq.mpr hpSc0
    unfold gidxShiftedTermAt
    simp [hb0, hbSc0]
  · have hbNe : (te.1 == 0) = false := beq_false_of_ne hp
    by_cases hsc : sc = 0
    · unfold gidxShiftedTermAt
      simp [hbNe, hsc]
    · have hpScNe : te.1 * sc ≠ 0 := Int.mul_ne_zero hp hsc
      have hbScNe : (te.1 * sc == 0) = false := beq_false_of_ne hpScNe
      have hExpEq : (te.2 + eSc) - (eBase + eSc) = te.2 - eBase := by omega
      unfold gidxShiftedTermAt
      simp only [hbNe, hbScNe, Bool.false_eq_true, ↓reduceIte]
      rw [hExpEq]
      rw [Int.mul_assoc, Int.mul_comm ((2 ^ (te.2 - eBase).toNat : Nat) : Int) sc, ← Int.mul_assoc]

private theorem gidxBoundedSpanSumAt_foldl_mul_scale (eBase eSc sc s0 : Int)
    (terms : List (Int × Int)) :
    terms.foldl (fun s te => s + gidxShiftedTermAt eBase te) s0 * sc =
      (terms.map (fun te => (te.1 * sc, te.2 + eSc))).foldl
        (fun s te => s + gidxShiftedTermAt (eBase + eSc) te) (s0 * sc) := by
  induction terms generalizing s0 with
  | nil => rfl
  | cons te rest ih =>
    simp only [List.map_cons, List.foldl_cons]
    have hInit : (s0 + gidxShiftedTermAt eBase te) * sc =
        s0 * sc + gidxShiftedTermAt (eBase + eSc) (te.1 * sc, te.2 + eSc) := by
      rw [Int.add_mul, gidxShiftedTermAt_mul_scale]
    rw [← hInit]
    exact ih (s0 + gidxShiftedTermAt eBase te)

/-- Exact linearity of bounded-span `8`-column shifted integer summation under an arbitrary
    common `(sc, eSc)` group scale factor (`Core Rule 13`, `Phase V.62`). -/
theorem gidxBoundedSpanSumAt_mul_scale_exact (eBase eSc sc : Int) (terms : List (Int × Int)) :
    gidxBoundedSpanSumAt eBase terms * sc =
      gidxBoundedSpanSumAt (eBase + eSc) (terms.map (fun te => (te.1 * sc, te.2 + eSc))) := by
  unfold gidxBoundedSpanSumAt
  have h := gidxBoundedSpanSumAt_foldl_mul_scale eBase eSc sc 0 terms
  rwa [Int.zero_mul] at h

/-- **Primary Theorem 13 (`vulkan_perm_k_dense_int4_unscaled_gidx_bounded_span_and_scale_exact`):**
    Formal verification of zero-`BFP24`-truncation permuted `.g_idx` `GPTQ` `subfmt 2`
    exact `BF16`/`FP16` decoding in `gpu_vulkan/gemv/gemv_gptq_fast.comp`:
    1. **`subfmt 2` `+8` Bias Hoist Identity:** `(qv - 8) - (qz - 8) = qv - qz`.
    2. **Unrotated `>= 16`-Octave `BF16` `BFP24` Truncation Witness:** `4 * rneGridIndex 2 129 = 128 ≠ 129`
       (when an unrotated `64`-col `SwiGLU`/`RoPE` block spans `>= 16` octaves, `BFP24` truncates `sig11`).
    3. **Unscaled `(B = 19, S = 38, WMax = 256)` Exact `8`-Column `i64` Reduction:**
       For `|w_eff| <= 256`, `1 <= sig11 < 2^11`, and span `<= 38`, `w_x` fits in `19` bits (`< 2^19`),
       and `sum8_u` stays strictly `< 2^60 < i64WindowLimit` with exact `StickyAccI64` equivalence.
    4. **Hoisted `8`-Column `FP16`/`BF16` Companion Scale Factorization (`B = 30, S = 27`):**
       When all `<= 8` columns in a `blk64` sub-group share uniform scale `(sc_odd, eSc)` with
       `|sc_odd| < 2048` and exponent span `<= 27`, scaling `sum8_u * sc_odd` once after the
       `8`-column integer sum produces the **exact same `StickyAccI64Canonical` state** and
       non-overflowing `64`-bit integer value as per-column companion scaling (`gidxBoundedSpanSumAt_mul_scale_exact`). -/
theorem vulkan_perm_k_dense_int4_unscaled_gidx_bounded_span_and_scale_exact :
    -- (1) `subfmt 2` `+8` bias hoist exact identity
    (∀ qv qz : Int, (qv - 8) - (qz - 8) = qv - qz) ∧
    -- (2) Concrete `>= 16`-octave `BF16` `BFP24` truncation counterexample
    (4 * rneGridIndex 2 129 = 128 ∧ 4 * rneGridIndex 2 129 ≠ 129) ∧
    -- (3) Unscaled `(B = 19, S = 38, WMax = 256)` exact `8`-column `i64` sum & fold
    ((∀ (w_eff sgn_el : Int) (sig11 : Nat),
        w_eff.natAbs ≤ 256 → 1 ≤ sig11 → sig11 < 2 ^ 11 → (sgn_el = 1 ∨ sgn_el = -1) →
        let w_x : Int := w_eff * (sgn_el * (sig11 : Int))
        w_x.natAbs ≤ 256 * 2047 ∧
        w_x.natAbs < 2 ^ 19 ∧
        (bv32OfSigned w_x).toInt = w_x ∧
        w_x.natAbs < i64WindowLimit ∧
        (bv64OfSigned w_x).toInt = w_x) ∧
     (∀ (eBase : Int) (cols : List (Int × Int × Int)),
        cols.length ≤ 8 →
        (∀ c ∈ cols,
          c.1 * c.2.1 = 0 ∨
          (c.1.natAbs ≤ 256 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
           eBase ≤ c.2.2 ∧ c.2.2 ≤ eBase + 38)) →
        let terms_u := cols.map (fun c => (c.1 * c.2.1, c.2.2))
        let sum8_u := gidxBoundedSpanSumAt eBase terms_u
        sum8_u.natAbs < 2 ^ 60 ∧ sum8_u.natAbs < i64WindowLimit ∧
        (bv64OfSigned sum8_u).toInt = sum8_u ∧ (gidxBv64SumFold eBase terms_u).toInt = sum8_u ∧
        gidxRawMergeFold terms_u = stickyAccI64Canonicalize ⟨sum8_u, eBase⟩ ∧
        gidxSkipZeroMergeFold terms_u = stickyAccI64Canonicalize ⟨sum8_u, eBase⟩ ∧
        StickyAccI64Canonical (gidxSkipZeroMergeFold terms_u) ∧
        (sum8_u = 0 ↔ (gidxSkipZeroMergeFold terms_u).acc = 0))) ∧
    -- (4) Hoisted `(B = 30, S = 27)` uniform companion scale factorization exactness
    (∀ (eBase eSc sc_odd : Int) (cols : List (Int × Int × Int)),
      sc_odd.natAbs < 2048 →
      cols.length ≤ 8 →
      (∀ c ∈ cols,
        c.1 * c.2.1 = 0 ∨
        (c.1.natAbs ≤ 256 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
         eBase ≤ c.2.2 ∧ c.2.2 ≤ eBase + 27)) →
      let terms_u := cols.map (fun c => (c.1 * c.2.1, c.2.2))
      let sum8_u := gidxBoundedSpanSumAt eBase terms_u
      let terms_sc := cols.map (fun c => ((c.1 * c.2.1) * sc_odd, c.2.2 + eSc))
      let sum8_sc := gidxBoundedSpanSumAt (eBase + eSc) terms_sc
      sum8_u.natAbs < 2 ^ 60 ∧
      sum8_u.natAbs < i64WindowLimit ∧
      (bv64OfSigned sum8_u).toInt = sum8_u ∧
      sum8_u * sc_odd = sum8_sc ∧
      (sum8_u * sc_odd).natAbs < 2 ^ 60 ∧
      (sum8_u * sc_odd).natAbs < i64WindowLimit ∧
      (bv64OfSigned (sum8_u * sc_odd)).toInt = sum8_u * sc_odd ∧
      stickyAccI64Canonicalize ⟨sum8_u * sc_odd, eBase + eSc⟩ = gidxSkipZeroMergeFold terms_sc ∧
      StickyAccI64Canonical (stickyAccI64Canonicalize ⟨sum8_u * sc_odd, eBase + eSc⟩)) := by
  have hR19 := gidxRegime_col_and_fold 19 38 256 2
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have hR30 := gidxRegime_col_and_fold 30 27 256 2048
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)
  have hUnscFold : ∀ (eBase : Int) (cols : List (Int × Int × Int)),
      cols.length ≤ 8 →
      (∀ c ∈ cols,
        c.1 * c.2.1 = 0 ∨
        (c.1.natAbs ≤ 256 ∧ 1 ≤ c.2.1.natAbs ∧ c.2.1.natAbs < 2 ^ 11 ∧
         eBase ≤ c.2.2 ∧ c.2.2 ≤ eBase + 38)) →
      let terms_u := cols.map (fun c => (c.1 * c.2.1, c.2.2))
      let sum8_u := gidxBoundedSpanSumAt eBase terms_u
      sum8_u.natAbs < 2 ^ 60 ∧ sum8_u.natAbs < i64WindowLimit ∧
      (bv64OfSigned sum8_u).toInt = sum8_u ∧ (gidxBv64SumFold eBase terms_u).toInt = sum8_u ∧
      gidxRawMergeFold terms_u = stickyAccI64Canonicalize ⟨sum8_u, eBase⟩ ∧
      gidxSkipZeroMergeFold terms_u = stickyAccI64Canonicalize ⟨sum8_u, eBase⟩ ∧
      StickyAccI64Canonical (gidxSkipZeroMergeFold terms_u) ∧
      (sum8_u = 0 ↔ (gidxSkipZeroMergeFold terms_u).acc = 0) := by
    intro eBase cols hLen hCols
    let cols4 := cols.map (fun c => (c.1, c.2.1, (1 : Int), c.2.2))
    have hLen4 : cols4.length ≤ 8 := by dsimp only [cols4]; rw [List.length_map]; exact hLen
    have hCols4 : ∀ c4 ∈ cols4,
        (c4.1 * c4.2.1) * c4.2.2.1 = 0 ∨
        (c4.1.natAbs ≤ 256 ∧ 1 ≤ c4.2.1.natAbs ∧ c4.2.1.natAbs < 2 ^ 11 ∧
         c4.2.2.1.natAbs < 2 ∧ eBase ≤ c4.2.2.2 ∧ c4.2.2.2 ≤ eBase + (38 : Int)) := by
      intro c4 hcMem
      rcases List.mem_map.mp hcMem with ⟨c, hcOrig, rfl⟩
      rcases hCols c hcOrig with hZ | ⟨hW, hALo, hAHi, heLo, heHi⟩
      · exact Or.inl (by rw [Int.mul_one]; exact hZ)
      · exact Or.inr ⟨hW, hALo, hAHi, show ((1 : Int)).natAbs < 2 by decide, heLo, heHi⟩
    have hRes := hR19.2 eBase cols4 hLen4 hCols4
    dsimp only [] at hRes
    have hTermsEq : cols4.map (fun c4 => ((c4.1 * c4.2.1) * c4.2.2.1, c4.2.2.2)) =
        cols.map (fun c => (c.1 * c.2.1, c.2.2)) := by
      dsimp only [cols4]
      rw [List.map_map]
      apply List.map_congr_left
      intro c _
      exact Prod.ext (Int.mul_one _) rfl
    rwa [hTermsEq] at hRes
  refine ⟨fun qv qz => by omega, by decide, ⟨?_, hUnscFold⟩, ?_⟩
  · intro w_eff sgn_el sig11 hW hSigLo hSigHi hSgn
    have hCol := hR19.1 w_eff 1 sgn_el sig11 hW hSigLo hSigHi hSgn (by decide)
    dsimp only [] at hCol ⊢
    rw [Int.mul_one] at hCol
    exact ⟨hCol.1, hCol.2.2.2.1, hCol.2.1, hCol.2.2.2.2.1, hCol.2.2.2.2.2⟩
  · intro eBase eSc sc_odd cols hScOdd hLen hCols
    have hU := hUnscFold eBase cols hLen (fun c hc => by
      rcases hCols c hc with hZ | ⟨hW, hALo, hAHi, heLo, heHi⟩
      · exact Or.inl hZ
      · exact Or.inr ⟨hW, hALo, hAHi, heLo, by omega⟩)
    let colsSc4 := cols.map (fun c => (c.1, c.2.1, sc_odd, c.2.2 + eSc))
    have hLenSc : colsSc4.length ≤ 8 := by dsimp only [colsSc4]; rw [List.length_map]; exact hLen
    have hColsSc : ∀ c4 ∈ colsSc4,
        (c4.1 * c4.2.1) * c4.2.2.1 = 0 ∨
        (c4.1.natAbs ≤ 256 ∧ 1 ≤ c4.2.1.natAbs ∧ c4.2.1.natAbs < 2 ^ 11 ∧
         c4.2.2.1.natAbs < 2048 ∧ eBase + eSc ≤ c4.2.2.2 ∧ c4.2.2.2 ≤ (eBase + eSc) + (27 : Int)) := by
      intro c4 hcMem
      rcases List.mem_map.mp hcMem with ⟨c, hcOrig, rfl⟩
      rcases hCols c hcOrig with hZ | ⟨hW, hALo, hAHi, heLo, heHi⟩
      · exact Or.inl (by rw [hZ, Int.zero_mul])
      · dsimp only []
        exact Or.inr ⟨hW, hALo, hAHi, hScOdd, by omega, by omega⟩
    have hSc := hR30.2 (eBase + eSc) colsSc4 hLenSc hColsSc
    dsimp only [] at hSc
    have hTermsScEq : colsSc4.map (fun c4 => ((c4.1 * c4.2.1) * c4.2.2.1, c4.2.2.2)) =
        cols.map (fun c => ((c.1 * c.2.1) * sc_odd, c.2.2 + eSc)) := by
      dsimp only [colsSc4]
      rw [List.map_map]
      rfl
    rw [hTermsScEq] at hSc
    dsimp only [] at hU ⊢
    let terms_u := cols.map (fun c => (c.1 * c.2.1, c.2.2))
    let sum8_u := gidxBoundedSpanSumAt eBase terms_u
    let terms_sc := cols.map (fun c => ((c.1 * c.2.1) * sc_odd, c.2.2 + eSc))
    let sum8_sc := gidxBoundedSpanSumAt (eBase + eSc) terms_sc
    have hMulEq : sum8_u * sc_odd = sum8_sc := by
      dsimp only [sum8_u, sum8_sc, terms_u, terms_sc]
      rw [gidxBoundedSpanSumAt_mul_scale_exact eBase eSc sc_odd]
      rw [List.map_map]
      rfl
    have hCanEq : stickyAccI64Canonicalize ⟨sum8_u * sc_odd, eBase + eSc⟩ =
        gidxSkipZeroMergeFold terms_sc := by
      rw [hMulEq]
      exact hSc.2.2.2.2.2.1.symm
    have hCanOk : StickyAccI64Canonical (stickyAccI64Canonicalize ⟨sum8_u * sc_odd, eBase + eSc⟩) := by
      rw [hCanEq]
      exact hSc.2.2.2.2.2.2.1
    exact ⟨hU.1, hU.2.1, hU.2.2.1, hMulEq,
           by rw [hMulEq]; exact hSc.1,
           by rw [hMulEq]; exact hSc.2.1,
           by rw [hMulEq]; exact hSc.2.2.1,
           hCanEq, hCanOk⟩

/-! ## 14. Dynamic `VulkanSpecConstants` Workgroup/Subgroup Sizing, Block-Major `SoA` `x_slice_buf` & Two-Half `int32 -> int64` Limb Assembly (`Phase V.67`) -/

/-- Supported dynamic Vulkan `local_size_x` (`BITLOCK_VK_SPEC_LOCAL_SIZE_X`, `constant_id = 5`)
    workgroup invocation counts across compact (`64`), Core-`1.3` (`128`), and desktop (`256`) GPUs. -/
def ValidVulkanSpecWorkgroupSize (W : Nat) : Prop :=
  W = 64 ∨ W = 128 ∨ W = 256

/-- Map `(sp, kSplit)` (`sp < 8 / (W / 32)`, `kSplit < W / 32`) to `K`-wave index
    `kw = kSplit + sp * (W / 32)`. -/
def specKWaveIdx (W sp kSplit : Nat) : Nat :=
  kSplit + sp * (W / 32)

/-- Inverse `(sp, kSplit)` decode `(kw / (W / 32), kw % (W / 32))` for `kw < 8`. -/
def specKWaveDecode (W kw : Nat) : Nat × Nat :=
  (kw / (W / 32), kw % (W / 32))

/-- Value staged into `s_acc[kw]` when a workgroup of dynamic size `W ∈ {64, 128, 256}` executes
    slot pass `sp = kw / (W / 32)` and `32`-lane group `k_split = kw % (W / 32)`. -/
def specStagedKWaveSlot {α : Type} (W : Nat) (hW : ValidVulkanSpecWorkgroupSize W)
    (r : Fin 8 → α) (kw : Fin 8) : α :=
  r ⟨specKWaveIdx W (specKWaveDecode W kw.val).1 (specKWaveDecode W kw.val).2, by
    have hLt := kw.isLt
    unfold specKWaveIdx specKWaveDecode
    dsimp only []
    rcases hW with rfl | rfl | rfl <;> omega⟩

/-- Fixed balanced `8`-way reduction tree `((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))`
    shared across all dynamic `(S, W)` specialization pairs. -/
def reduceTree8 {α : Type} (op : α → α → α) (r : Fin 8 → α) : α :=
  op (op (op (r ⟨0, by decide⟩) (r ⟨1, by decide⟩))
         (op (r ⟨2, by decide⟩) (r ⟨3, by decide⟩)))
     (op (op (r ⟨4, by decide⟩) (r ⟨5, by decide⟩))
         (op (r ⟨6, by decide⟩) (r ⟨7, by decide⟩)))

/-- Pass-then-outer `8`-wave reduction schedule parameterized by dynamic `W ∈ {64, 128, 256}`:
    - `W = 256` (`K_SPLITS = 8, SLOT_PASSES = 1`): single `8`-way tree;
    - `W = 128` (`K_SPLITS = 4, SLOT_PASSES = 2`): `op (tree4(kw 0..3)) (tree4(kw 4..7))`;
    - `W = 64` (`K_SPLITS = 2, SLOT_PASSES = 4`): `op (op (kw0+kw1) (kw2+kw3)) (op (kw4+kw5) (kw6+kw7))`. -/
def reduceKWaveByWorkgroup {α : Type} (op : α → α → α) (W : Nat) (r : Fin 8 → α) : α :=
  if W == 256 then
    reduceTree8 op r
  else if W == 128 then
    let pass4 (sp : Fin 2) : α :=
      op (op (r ⟨0 + sp.val * 4, by have := sp.isLt; omega⟩)
             (r ⟨1 + sp.val * 4, by have := sp.isLt; omega⟩))
         (op (r ⟨2 + sp.val * 4, by have := sp.isLt; omega⟩)
             (r ⟨3 + sp.val * 4, by have := sp.isLt; omega⟩))
    op (pass4 ⟨0, by decide⟩) (pass4 ⟨1, by decide⟩)
  else
    let pass2 (sp : Fin 4) : α :=
      op (r ⟨0 + sp.val * 2, by have := sp.isLt; omega⟩)
         (r ⟨1 + sp.val * 2, by have := sp.isLt; omega⟩)
    op (op (pass2 ⟨0, by decide⟩) (pass2 ⟨1, by decide⟩))
       (op (pass2 ⟨2, by decide⟩) (pass2 ⟨3, by decide⟩))

/-- Zero-skipping `StickyAccI64` merge operator (`merge_sticky_pair_or_zero` in Vulkan shaders). -/
def stickyAccI64MergeOrZero (lhs rhs : StickyAccI64State) : StickyAccI64State :=
  if rhs.acc == 0 then lhs
  else if lhs.acc == 0 then rhs
  else stickyAccI64MergeU64 lhs rhs

/-- Per-`K`-wave `32`-lane integer reduction across subgroup sizes `S ∈ {8, 16, 32, 64, 128}`:
    `half16` (`0..15` + `16..31`) shuffle fold when `32 ≤ S`, and two-level `s_hfold` subgroup sum otherwise. -/
def specKWave32LaneSum (S : Nat) (f : Fin 32 → Int) : Int :=
  if _h32 : 32 ≤ S then
    finSum 16 (fun i => f ⟨i.val, by omega⟩) +
      finSum 16 (fun i => f ⟨16 + i.val, by omega⟩)
  else if hDiv : (32 / S) * S = 32 then
    twoLevelFinSum S 32 hDiv f
  else
    finSum 32 f

/-- Outer token pass count `ceil(effN / passTokens) = (effN + passTokens - 1) / passTokens`. -/
def specOuterPasses (effN passTokens : Nat) : Nat :=
  (effN + passTokens - 1) / passTokens

/-- Active tokens processed in outer pass `op`: `min(passTokens, effN - op * passTokens)`. -/
def specPassTokensActive (effN passTokens op : Nat) : Nat :=
  min passTokens (effN - op * passTokens)

/-- Dynamic workgroup shared-memory byte footprint `baseBytes + (W / 32) * perWaveBytes`. -/
def specDynamicShmBytes (baseBytes perWaveBytes W : Nat) : Nat :=
  baseBytes + (W / 32) * perWaveBytes

/-- Block-major `SoA` `x_slice_buf` plane base offset in `u32` words within a `blk64` slice of `nChunk` tokens:
    `0` (`b2`), `16 * nChunk` (`b1`), `32 * nChunk` (`b0`), `48 * nChunk` (`aux`). -/
def xSliceSoAPlaneOff (nChunk : Nat) (plane : Fin 4) : Nat :=
  if plane.val == 0 then 0
  else if plane.val == 1 then 16 * nChunk
  else if plane.val == 2 then 32 * nChunk
  else 48 * nChunk

/-- Per-token stride in `u32` words for `plane : Fin 4` (`16` for `b2`/`b1`/`b0`, `4` for `aux`). -/
def xSliceSoAPlaneStride (plane : Fin 4) : Nat :=
  if plane.val < 3 then 16 else 4

/-- Block-major `SoA` `52`-word (`208 B`) `x_slice_buf` flat `u32`-word index
    `blk64 * n_chunk * 52 + plane_off + tok * stride + w`. -/
def xSliceSoAWordIdx (nChunk blk64 : Nat) (plane : Fin 4) (tok w : Nat) : Nat :=
  blk64 * nChunk * 52 + xSliceSoAPlaneOff nChunk plane + tok * xSliceSoAPlaneStride plane + w

/-- Inverse block-major `SoA` `x_slice_buf` coordinate decoder `(blk64, plane, tok, w)`. -/
def xSliceSoADecode (nChunk flatIdx : Nat) : Nat × Fin 4 × Nat × Nat :=
  let blkSpan := nChunk * 52
  let blk64 := flatIdx / blkSpan
  let rem := flatIdx % blkSpan
  if rem < 16 * nChunk then
    (blk64, ⟨0, by decide⟩, rem / 16, rem % 16)
  else if rem < 32 * nChunk then
    let r1 := rem - 16 * nChunk
    (blk64, ⟨1, by decide⟩, r1 / 16, r1 % 16)
  else if rem < 48 * nChunk then
    let r2 := rem - 32 * nChunk
    (blk64, ⟨2, by decide⟩, r2 / 16, r2 % 16)
  else
    let r3 := rem - 48 * nChunk
    (blk64, ⟨3, by decide⟩, r3 / 4, r3 % 4)

private theorem vulkan_spec_subgroup_divides_workgroup (S W : Nat)
    (hS : ValidVulkanSubgroupSize S) (hW : ValidVulkanSpecWorkgroupSize W) (hDvd : S ∣ W) :
    0 < S ∧ 1 ≤ W / S ∧ W / S ≤ 32 ∧ (W / S) * S = W := by
  rcases hDvd with ⟨k, hk⟩
  rcases hS with rfl | rfl | rfl | rfl | rfl <;>
  rcases hW with rfl | rfl | rfl <;>
  first | decide | omega

private theorem specStagedKWaveSlot_eq {α : Type} (W : Nat) (hW : ValidVulkanSpecWorkgroupSize W)
    (r : Fin 8 → α) :
    specStagedKWaveSlot W hW r = r := by
  funext kw
  unfold specStagedKWaveSlot
  congr 1
  apply Fin.ext
  have hLt := kw.isLt
  unfold specKWaveIdx specKWaveDecode
  dsimp only []
  rcases hW with rfl | rfl | rfl <;> omega

private theorem reduceKWaveByWorkgroup_eq_reduceTree8 {α : Type} (op : α → α → α)
    (W : Nat) (hW : ValidVulkanSpecWorkgroupSize W) (r : Fin 8 → α) :
    reduceKWaveByWorkgroup op W r = reduceTree8 op r := by
  rcases hW with rfl | rfl | rfl <;> rfl

private theorem reduceTree8_int_add_eq_finSum (r : Fin 8 → Int) :
    reduceTree8 (· + ·) r = finSum 8 r := by
  simp only [reduceTree8, finSum, Int.zero_add, Int.add_assoc]

private theorem specKWave32LaneSum_eq (S : Nat) (f : Fin 32 → Int) :
    specKWave32LaneSum S f = finSum 32 f := by
  unfold specKWave32LaneSum
  split
  · have h32 : 32 = 16 + 16 := rfl
    rw [finSum_cast_eq h32 f, finSum_split_add 16 16]
  · split
    · next _ hDiv => exact twoLevelFinSum_eq_flat S 32 hDiv f
    · rfl

private theorem stickyAccI64MergeOrZero_canonical (lhs rhs : StickyAccI64State)
    (hL : StickyAccI64Canonical lhs) (hR : StickyAccI64Canonical rhs) :
    StickyAccI64Canonical (stickyAccI64MergeOrZero lhs rhs) := by
  unfold stickyAccI64MergeOrZero
  by_cases hr0 : rhs.acc == 0
  · simp [hr0, hL]
  · simp only [hr0, Bool.false_eq_true, ↓reduceIte]
    by_cases hl0 : lhs.acc == 0
    · simp [hl0, hR]
    · simp only [hl0, Bool.false_eq_true, ↓reduceIte]
      exact (stickyAccI64MergeU64_spec lhs rhs hL.1 hR.1).1

private theorem reduceTree8_stickyAccI64_canonical (r : Fin 8 → StickyAccI64State)
    (hCan : ∀ kw : Fin 8, StickyAccI64Canonical (r kw)) :
    StickyAccI64Canonical (reduceTree8 stickyAccI64MergeOrZero r) := by
  unfold reduceTree8
  exact stickyAccI64MergeOrZero_canonical _ _
    (stickyAccI64MergeOrZero_canonical _ _
      (stickyAccI64MergeOrZero_canonical _ _ (hCan _) (hCan _))
      (stickyAccI64MergeOrZero_canonical _ _ (hCan _) (hCan _)))
    (stickyAccI64MergeOrZero_canonical _ _
      (stickyAccI64MergeOrZero_canonical _ _ (hCan _) (hCan _))
      (stickyAccI64MergeOrZero_canonical _ _ (hCan _) (hCan _)))

private theorem passTokens_bijection_of_consts (P effN : Nat)
    (hP : P = 2 ∨ P = 4 ∨ P = 8) :
    (∀ t : Nat, t < effN →
      t / P < specOuterPasses effN P ∧
      t % P < specPassTokensActive effN P (t / P) ∧
      (t / P) * P + t % P = t) ∧
    (∀ op tokLoc : Nat,
      op < specOuterPasses effN P →
      tokLoc < specPassTokensActive effN P op →
      op * P + tokLoc < effN ∧
      (op * P + tokLoc) / P = op ∧
      (op * P + tokLoc) % P = tokLoc) := by
  rcases hP with rfl | rfl | rfl
  · constructor
    · intro t ht
      change t / 2 < (effN + 2 - 1) / 2 ∧
        t % 2 < (if 2 ≤ effN - (t / 2) * 2 then 2 else effN - (t / 2) * 2) ∧
        (t / 2) * 2 + t % 2 = t
      refine ⟨by omega, ?_, by omega⟩
      split <;> omega
    · intro op tokLoc hop htk
      change op < (effN + 2 - 1) / 2 at hop
      change tokLoc < (if 2 ≤ effN - op * 2 then 2 else effN - op * 2) at htk
      split at htk <;> exact ⟨by omega, by omega, by omega⟩
  · constructor
    · intro t ht
      change t / 4 < (effN + 4 - 1) / 4 ∧
        t % 4 < (if 4 ≤ effN - (t / 4) * 4 then 4 else effN - (t / 4) * 4) ∧
        (t / 4) * 4 + t % 4 = t
      refine ⟨by omega, ?_, by omega⟩
      split <;> omega
    · intro op tokLoc hop htk
      change op < (effN + 4 - 1) / 4 at hop
      change tokLoc < (if 4 ≤ effN - op * 4 then 4 else effN - op * 4) at htk
      split at htk <;> exact ⟨by omega, by omega, by omega⟩
  · constructor
    · intro t ht
      change t / 8 < (effN + 8 - 1) / 8 ∧
        t % 8 < (if 8 ≤ effN - (t / 8) * 8 then 8 else effN - (t / 8) * 8) ∧
        (t / 8) * 8 + t % 8 = t
      refine ⟨by omega, ?_, by omega⟩
      split <;> omega
    · intro op tokLoc hop htk
      change op < (effN + 8 - 1) / 8 at hop
      change tokLoc < (if 8 ≤ effN - op * 8 then 8 else effN - op * 8) at htk
      split at htk <;> exact ⟨by omega, by omega, by omega⟩

/-- **Supporting Lemma (`vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact`, `Phase V.67`):**
    Formal verification of dynamic `VulkanSpecConstants` (`constant_id = 3, 5`) subgroup and workgroup
    specialization sizing across all hardware-detected pairs `(S, W)` with `S ∈ {8, 16, 32, 64, 128}`,
    `W ∈ {64, 128, 256}`, and `S ∣ W`:
    1. **Subgroup & `K`-Wave Geometry:** `(sg, lane) <-> sg * S + lane` bijectively partitions `Fin W`
       into `W / S ∈ [1, 32]` subgroups, while `K_SPLITS = W / 32 ∈ {2, 4, 8}` and
       `SLOT_PASSES = 8 / K_SPLITS ∈ {1, 2, 4}` satisfy `K_SPLITS * SLOT_PASSES = 8` and `32 * K_SPLITS = W`,
       mapping `(sp ∈ [0, SLOT_PASSES), k_split ∈ [0, K_SPLITS))` bijectively onto `Fin 8` via
       `kw = k_split + sp * K_SPLITS` with inverse `(kw / K_SPLITS, kw % K_SPLITS)`.
    2. **Exact `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))` `StickyAccI64` & `ℤ` Tree Invariance Across All `(S, W)`:**
       Staging `(sp, k_split)` partial sums and reducing in `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))` tree order
       (or two-level `reduceKWaveByWorkgroup` pass-then-outer order) yields `100%` bit-for-bit identical
       results across all valid `(S1, W1)` and `(S2, W2)` for any operator `op` — specifically preserving
       canonical `StickyAccI64State` under `stickyAccI64MergeOrZero`, `finSum 8` under `Int.add`, and
       identical `32`-lane `specKWave32LaneSum` + `twoLevelFinSum` inner sums across all `S ∈ {8..128}`.
    3. **Dynamic `PASS_TOKENS = W / 32` Bijective Token Partition & Monotonic `<= 16,384 B` Shared Memory:**
       `outer_passes = ceil(eff_n / PASS_TOKENS)` with `pass_n = min(PASS_TOKENS, eff_n - op * PASS_TOKENS)`
       partitions `[0, eff_n)` bijectively via `t = op * PASS_TOKENS + tok_loc`, and shared-memory usage
       `baseBytes + (W / 32) * perWaveBytes` is monotonically non-decreasing in `W`, attaining its worst case
       at `W = 256 <= 16,384 B` (`8,192 B` `dense`/`patch_epilogue`, `1,120 B` `act_slice`, `10,240 B` `coop`). -/
theorem vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact :
    -- (1) Subgroup x lane bijection & `(sp, k_split) <-> kw ∈ Fin 8` `K`-wave bijection
    (∀ S W : Nat, ValidVulkanSubgroupSize S → ValidVulkanSpecWorkgroupSize W → (S ∣ W) →
      let kSplits := W / 32
      let slotPasses := 8 / kSplits
      0 < S ∧ 1 ≤ W / S ∧ W / S ≤ 32 ∧ (W / S) * S = W ∧
      (∀ sg lane : Nat, sg < W / S → lane < S →
        encode2D S sg lane < W ∧ decode2D S (encode2D S sg lane) = (sg, lane)) ∧
      (∀ tid : Nat, tid < W →
        (decode2D S tid).1 < W / S ∧ (decode2D S tid).2 < S ∧
        encode2D S (decode2D S tid).1 (decode2D S tid).2 = tid) ∧
      (kSplits = 2 ∨ kSplits = 4 ∨ kSplits = 8) ∧
      (slotPasses = 1 ∨ slotPasses = 2 ∨ slotPasses = 4) ∧
      kSplits * slotPasses = 8 ∧ 32 * kSplits = W ∧
      (∀ sp kSplit : Nat, sp < slotPasses → kSplit < kSplits →
        specKWaveIdx W sp kSplit < 8 ∧
        specKWaveDecode W (specKWaveIdx W sp kSplit) = (sp, kSplit)) ∧
      (∀ kw : Nat, kw < 8 →
        (specKWaveDecode W kw).1 < slotPasses ∧
        (specKWaveDecode W kw).2 < kSplits ∧
        specKWaveIdx W (specKWaveDecode W kw).1 (specKWaveDecode W kw).2 = kw)) ∧
    -- (2) Fixed `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))` `StickyAccI64` & `ℤ` reduction invariance across `(S, W)`
    ((∀ {α : Type} (op : α → α → α) (S1 W1 S2 W2 : Nat)
        (_hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (_hD1 : S1 ∣ W1)
        (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
        (r : Fin 8 → α),
        reduceTree8 op (specStagedKWaveSlot W1 hW1 r) = reduceTree8 op r ∧
        reduceKWaveByWorkgroup op W1 r = reduceTree8 op r ∧
        reduceTree8 op (specStagedKWaveSlot W1 hW1 r) =
          reduceTree8 op (specStagedKWaveSlot W2 hW2 r) ∧
        reduceKWaveByWorkgroup op W1 r = reduceKWaveByWorkgroup op W2 r) ∧
     (∀ (S1 W1 S2 W2 : Nat)
        (_hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (_hD1 : S1 ∣ W1)
        (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
        (r : Fin 8 → StickyAccI64State),
        reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W1 hW1 r) =
          reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W2 hW2 r) ∧
        reduceKWaveByWorkgroup stickyAccI64MergeOrZero W1 r =
          reduceTree8 stickyAccI64MergeOrZero r ∧
        ((∀ kw : Fin 8, StickyAccI64Canonical (r kw)) →
          StickyAccI64Canonical (reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W1 hW1 r)))) ∧
     (∀ (S1 W1 S2 W2 : Nat)
        (hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (hD1 : S1 ∣ W1)
        (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
        (lanes : Fin 8 → Fin 32 → Int) (wgVals : Fin W1 → Int),
        reduceTree8 (· + ·) (specStagedKWaveSlot W1 hW1 (fun kw => specKWave32LaneSum S1 (lanes kw))) =
          finSum 8 (fun kw => finSum 32 (lanes kw)) ∧
        reduceTree8 (· + ·) (specStagedKWaveSlot W1 hW1 (fun kw => specKWave32LaneSum S1 (lanes kw))) =
          reduceTree8 (· + ·) (specStagedKWaveSlot W2 hW2 (fun kw => specKWave32LaneSum S2 (lanes kw))) ∧
        twoLevelFinSum S1 W1 (vulkan_spec_subgroup_divides_workgroup S1 W1 hS1 hW1 hD1).2.2.2 wgVals =
          finSum W1 wgVals)) ∧
    -- (3) `PASS_TOKENS = W / 32` bijective `[0, eff_n)` partition & monotonic `W <= 256 <= 16,384 B` shared memory
    ((∀ (W effN : Nat), ValidVulkanSpecWorkgroupSize W →
        let passTokens := W / 32
        (∀ t : Nat, t < effN →
          let op := t / passTokens
          let tokLoc := t % passTokens
          op < specOuterPasses effN passTokens ∧
          tokLoc < specPassTokensActive effN passTokens op ∧
          op * passTokens + tokLoc = t) ∧
        (∀ op tokLoc : Nat,
          op < specOuterPasses effN passTokens →
          tokLoc < specPassTokensActive effN passTokens op →
          let t := op * passTokens + tokLoc
          t < effN ∧ t / passTokens = op ∧ t % passTokens = tokLoc)) ∧
     (∀ baseBytes perWaveBytes W1 W2 : Nat, W1 ≤ W2 →
        specDynamicShmBytes baseBytes perWaveBytes W1 ≤
          specDynamicShmBytes baseBytes perWaveBytes W2) ∧
     (∀ W : Nat, ValidVulkanSpecWorkgroupSize W →
        W ≤ 256 ∧
        (∀ baseBytes perWaveBytes : Nat,
          specDynamicShmBytes baseBytes perWaveBytes 256 ≤ 16384 →
          specDynamicShmBytes baseBytes perWaveBytes W ≤
            specDynamicShmBytes baseBytes perWaveBytes 256 ∧
          specDynamicShmBytes baseBytes perWaveBytes W ≤ 16384) ∧
        specDynamicShmBytes 6144 256 W ≤ 8192 ∧ 8192 ≤ 16384 ∧
        specDynamicShmBytes 0 140 W ≤ 1120 ∧ 1120 ≤ 16384 ∧
        specDynamicShmBytes 0 1280 W ≤ 10240 ∧ 10240 ≤ 16384)) := by
  refine ⟨?_, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩
  · intro S W hS hW hDvd
    have hDiv := vulkan_spec_subgroup_divides_workgroup S W hS hW hDvd
    have hBij := encode2D_decode2D_bijection (W / S) S
    refine ⟨hDiv.1, hDiv.2.1, hDiv.2.2.1, hDiv.2.2.2, ?_, ?_, ?_⟩
    · intro sg lane hsg hlane
      have h := hBij.1 sg lane hsg hlane
      rw [hDiv.2.2.2] at h
      exact h
    · intro tid htid
      exact hBij.2 tid (by rw [hDiv.2.2.2]; exact htid)
    · dsimp only [specKWaveIdx, specKWaveDecode]
      rcases hW with rfl | rfl | rfl
      · refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
        · intro sp kSplit hsp hks
          exact ⟨by omega, Prod.ext (by omega) (by omega)⟩
        · intro kw hkw
          exact ⟨by omega, by omega, by omega⟩
      · refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
        · intro sp kSplit hsp hks
          exact ⟨by omega, Prod.ext (by omega) (by omega)⟩
        · intro kw hkw
          exact ⟨by omega, by omega, by omega⟩
      · refine ⟨by decide, by decide, by decide, by decide, ?_, ?_⟩
        · intro sp kSplit hsp hks
          exact ⟨by omega, Prod.ext (by omega) (by omega)⟩
        · intro kw hkw
          exact ⟨by omega, by omega, by omega⟩
  · intro α op S1 W1 S2 W2 _ hW1 _ _ hW2 _ r
    rw [specStagedKWaveSlot_eq W1 hW1 r, specStagedKWaveSlot_eq W2 hW2 r,
        reduceKWaveByWorkgroup_eq_reduceTree8 op W1 hW1 r,
        reduceKWaveByWorkgroup_eq_reduceTree8 op W2 hW2 r]
    exact ⟨rfl, rfl, rfl, rfl⟩
  · intro S1 W1 S2 W2 _ hW1 _ _ hW2 _ r
    rw [specStagedKWaveSlot_eq W1 hW1 r, specStagedKWaveSlot_eq W2 hW2 r,
        reduceKWaveByWorkgroup_eq_reduceTree8 stickyAccI64MergeOrZero W1 hW1 r]
    exact ⟨rfl, rfl, reduceTree8_stickyAccI64_canonical r⟩
  · intro S1 W1 S2 W2 hS1 hW1 hD1 _ hW2 _ lanes wgVals
    rw [specStagedKWaveSlot_eq W1 hW1, specStagedKWaveSlot_eq W2 hW2,
        reduceTree8_int_add_eq_finSum, reduceTree8_int_add_eq_finSum]
    have hL1 : (fun kw : Fin 8 => specKWave32LaneSum S1 (lanes kw)) =
        (fun kw : Fin 8 => finSum 32 (lanes kw)) := by
      funext kw; exact specKWave32LaneSum_eq S1 (lanes kw)
    have hL2 : (fun kw : Fin 8 => specKWave32LaneSum S2 (lanes kw)) =
        (fun kw : Fin 8 => finSum 32 (lanes kw)) := by
      funext kw; exact specKWave32LaneSum_eq S2 (lanes kw)
    rw [hL1, hL2]
    exact ⟨rfl, rfl,
      twoLevelFinSum_eq_flat S1 W1
        (vulkan_spec_subgroup_divides_workgroup S1 W1 hS1 hW1 hD1).2.2.2 wgVals⟩
  · intro W effN hW
    dsimp only []
    have hP : W / 32 = 2 ∨ W / 32 = 4 ∨ W / 32 = 8 := by
      rcases hW with rfl | rfl | rfl <;> decide
    exact passTokens_bijection_of_consts (W / 32) effN hP
  · intro baseBytes perWaveBytes W1 W2 hLe
    unfold specDynamicShmBytes
    have hDivLe : W1 / 32 ≤ W2 / 32 := by omega
    exact Nat.add_le_add_left (Nat.mul_le_mul_right perWaveBytes hDivLe) baseBytes
  · intro W hW
    have hLe256 : W ≤ 256 := by rcases hW with rfl | rfl | rfl <;> omega
    refine ⟨hLe256, ?_, ?_⟩
    · intro baseBytes perWaveBytes hCap
      have hMono : specDynamicShmBytes baseBytes perWaveBytes W ≤
          specDynamicShmBytes baseBytes perWaveBytes 256 := by
        unfold specDynamicShmBytes
        exact Nat.add_le_add_left (Nat.mul_le_mul_right perWaveBytes (by omega : W / 32 ≤ 256 / 32)) baseBytes
      exact ⟨hMono, Nat.le_trans hMono hCap⟩
    · unfold specDynamicShmBytes
      rcases hW with rfl | rfl | rfl <;> decide

private def xSliceInnerIdx (nChunk : Nat) (plane : Fin 4) (tok w : Nat) : Nat :=
  xSliceSoAPlaneOff nChunk plane + tok * xSliceSoAPlaneStride plane + w

private def xSliceInnerDecode (nChunk rem : Nat) : Fin 4 × Nat × Nat :=
  if rem < 16 * nChunk then
    (⟨0, by decide⟩, rem / 16, rem % 16)
  else if rem < 32 * nChunk then
    let r1 := rem - 16 * nChunk
    (⟨1, by decide⟩, r1 / 16, r1 % 16)
  else if rem < 48 * nChunk then
    let r2 := rem - 32 * nChunk
    (⟨2, by decide⟩, r2 / 16, r2 % 16)
  else
    let r3 := rem - 48 * nChunk
    (⟨3, by decide⟩, r3 / 4, r3 % 4)

private theorem xSliceInner_bijection (nChunk : Nat) :
    (∀ (plane : Fin 4) (tok w : Nat),
      tok < nChunk → w < xSliceSoAPlaneStride plane →
      xSliceInnerIdx nChunk plane tok w < nChunk * 52 ∧
      xSliceInnerDecode nChunk (xSliceInnerIdx nChunk plane tok w) = (plane, tok, w)) ∧
    (∀ rem : Nat, rem < nChunk * 52 →
      let d := xSliceInnerDecode nChunk rem
      d.2.1 < nChunk ∧ d.2.2 < xSliceSoAPlaneStride d.1 ∧
      xSliceInnerIdx nChunk d.1 d.2.1 d.2.2 = rem) := by
  constructor
  · intro plane tok w hTok hW
    rcases plane with ⟨p, hp⟩
    have hpCases : p = 0 ∨ p = 1 ∨ p = 2 ∨ p = 3 := by omega
    rcases hpCases with rfl | rfl | rfl | rfl
    · change w < 16 at hW
      change 0 + tok * 16 + w < nChunk * 52 ∧
        xSliceInnerDecode nChunk (0 + tok * 16 + w) = (⟨0, hp⟩, tok, w)
      have hLt16 : 0 + tok * 16 + w < 16 * nChunk := by omega
      have hQ : (0 + tok * 16 + w) / 16 = tok := by omega
      have hR : (0 + tok * 16 + w) % 16 = w := by omega
      unfold xSliceInnerDecode
      rw [ite_of_pos hLt16, hQ, hR]
      exact ⟨by omega, rfl⟩
    · change w < 16 at hW
      change 16 * nChunk + tok * 16 + w < nChunk * 52 ∧
        xSliceInnerDecode nChunk (16 * nChunk + tok * 16 + w) = (⟨1, hp⟩, tok, w)
      have hNot0 : ¬ (16 * nChunk + tok * 16 + w < 16 * nChunk) := by omega
      have hLt32 : 16 * nChunk + tok * 16 + w < 32 * nChunk := by omega
      have hQ : (16 * nChunk + tok * 16 + w - 16 * nChunk) / 16 = tok := by omega
      have hR : (16 * nChunk + tok * 16 + w - 16 * nChunk) % 16 = w := by omega
      unfold xSliceInnerDecode
      rw [ite_of_neg hNot0, ite_of_pos hLt32]
      dsimp only []
      rw [hQ, hR]
      exact ⟨by omega, rfl⟩
    · change w < 16 at hW
      change 32 * nChunk + tok * 16 + w < nChunk * 52 ∧
        xSliceInnerDecode nChunk (32 * nChunk + tok * 16 + w) = (⟨2, hp⟩, tok, w)
      have hNot0 : ¬ (32 * nChunk + tok * 16 + w < 16 * nChunk) := by omega
      have hNot1 : ¬ (32 * nChunk + tok * 16 + w < 32 * nChunk) := by omega
      have hLt48 : 32 * nChunk + tok * 16 + w < 48 * nChunk := by omega
      have hQ : (32 * nChunk + tok * 16 + w - 32 * nChunk) / 16 = tok := by omega
      have hR : (32 * nChunk + tok * 16 + w - 32 * nChunk) % 16 = w := by omega
      unfold xSliceInnerDecode
      rw [ite_of_neg hNot0, ite_of_neg hNot1, ite_of_pos hLt48]
      dsimp only []
      rw [hQ, hR]
      exact ⟨by omega, rfl⟩
    · change w < 4 at hW
      change 48 * nChunk + tok * 4 + w < nChunk * 52 ∧
        xSliceInnerDecode nChunk (48 * nChunk + tok * 4 + w) = (⟨3, hp⟩, tok, w)
      have hNot0 : ¬ (48 * nChunk + tok * 4 + w < 16 * nChunk) := by omega
      have hNot1 : ¬ (48 * nChunk + tok * 4 + w < 32 * nChunk) := by omega
      have hNot2 : ¬ (48 * nChunk + tok * 4 + w < 48 * nChunk) := by omega
      have hQ : (48 * nChunk + tok * 4 + w - 48 * nChunk) / 4 = tok := by omega
      have hR : (48 * nChunk + tok * 4 + w - 48 * nChunk) % 4 = w := by omega
      unfold xSliceInnerDecode
      rw [ite_of_neg hNot0, ite_of_neg hNot1, ite_of_neg hNot2]
      dsimp only []
      rw [hQ, hR]
      exact ⟨by omega, rfl⟩
  · intro rem hRem
    dsimp only []
    unfold xSliceInnerDecode
    by_cases h0 : rem < 16 * nChunk
    · rw [ite_of_pos h0]
      change rem / 16 < nChunk ∧ rem % 16 < 16 ∧ 0 + (rem / 16) * 16 + rem % 16 = rem
      exact ⟨by omega, by omega, by omega⟩
    · rw [ite_of_neg h0]
      by_cases h1 : rem < 32 * nChunk
      · rw [ite_of_pos h1]
        change (rem - 16 * nChunk) / 16 < nChunk ∧ (rem - 16 * nChunk) % 16 < 16 ∧
          16 * nChunk + ((rem - 16 * nChunk) / 16) * 16 + (rem - 16 * nChunk) % 16 = rem
        exact ⟨by omega, by omega, by omega⟩
      · rw [ite_of_neg h1]
        by_cases h2 : rem < 48 * nChunk
        · rw [ite_of_pos h2]
          change (rem - 32 * nChunk) / 16 < nChunk ∧ (rem - 32 * nChunk) % 16 < 16 ∧
            32 * nChunk + ((rem - 32 * nChunk) / 16) * 16 + (rem - 32 * nChunk) % 16 = rem
          exact ⟨by omega, by omega, by omega⟩
        · rw [ite_of_neg h2]
          change (rem - 48 * nChunk) / 4 < nChunk ∧ (rem - 48 * nChunk) % 4 < 4 ∧
            48 * nChunk + ((rem - 48 * nChunk) / 4) * 4 + (rem - 48 * nChunk) % 4 = rem
          exact ⟨by omega, by omega, by omega⟩

private theorem xSliceSoA_bijection_exact :
    (∀ nChunk : Nat,
      xSliceSoAPlaneOff nChunk ⟨0, by decide⟩ = 0 ∧
      xSliceSoAPlaneStride ⟨0, by decide⟩ = 16 ∧
      xSliceSoAPlaneOff nChunk ⟨1, by decide⟩ = 16 * nChunk ∧
      xSliceSoAPlaneStride ⟨1, by decide⟩ = 16 ∧
      xSliceSoAPlaneOff nChunk ⟨2, by decide⟩ = 32 * nChunk ∧
      xSliceSoAPlaneStride ⟨2, by decide⟩ = 16 ∧
      xSliceSoAPlaneOff nChunk ⟨3, by decide⟩ = 48 * nChunk ∧
      xSliceSoAPlaneStride ⟨3, by decide⟩ = 4 ∧
      16 + 16 + 16 + 4 = 52 ∧ 52 * 4 = 208 ∧ 13 * 4 = 52) ∧
    (∀ (numB64 nChunk blk64 : Nat) (plane : Fin 4) (tok w : Nat),
      blk64 < numB64 → tok < nChunk → w < xSliceSoAPlaneStride plane →
      xSliceSoAWordIdx nChunk blk64 plane tok w < numB64 * nChunk * 52 ∧
      xSliceSoADecode nChunk (xSliceSoAWordIdx nChunk blk64 plane tok w) =
        (blk64, plane, tok, w)) ∧
    (∀ (numB64 nChunk flatIdx : Nat),
      0 < nChunk → flatIdx < numB64 * nChunk * 52 →
      let (blk64, plane, tok, w) := xSliceSoADecode nChunk flatIdx
      blk64 < numB64 ∧ tok < nChunk ∧ w < xSliceSoAPlaneStride plane ∧
      xSliceSoAWordIdx nChunk blk64 plane tok w = flatIdx) ∧
    (∀ (nChunk blk1 blk2 : Nat) (plane1 plane2 : Fin 4) (tok1 w1 tok2 w2 : Nat),
      tok1 < nChunk → w1 < xSliceSoAPlaneStride plane1 →
      tok2 < nChunk → w2 < xSliceSoAPlaneStride plane2 →
      (blk1, plane1, tok1, w1) ≠ (blk2, plane2, tok2, w2) →
      xSliceSoAWordIdx nChunk blk1 plane1 tok1 w1 ≠
        xSliceSoAWordIdx nChunk blk2 plane2 tok2 w2) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro nChunk
    unfold xSliceSoAPlaneOff xSliceSoAPlaneStride
    exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, by decide, by decide, by decide⟩
  · intro numB64 nChunk blk64 plane tok w hBlk hTok hW
    have hIn := (xSliceInner_bijection nChunk).1 plane tok w hTok hW
    have hIdxEq : xSliceSoAWordIdx nChunk blk64 plane tok w =
        encode2D (nChunk * 52) blk64 (xSliceInnerIdx nChunk plane tok w) := by
      unfold xSliceSoAWordIdx xSliceInnerIdx encode2D
      rw [Nat.mul_assoc blk64 nChunk 52]
      omega
    have h2D := (encode2D_decode2D_bijection numB64 (nChunk * 52)).1
      blk64 (xSliceInnerIdx nChunk plane tok w) hBlk hIn.1
    have hSpanEq : numB64 * (nChunk * 52) = numB64 * nChunk * 52 :=
      (Nat.mul_assoc numB64 nChunk 52).symm
    refine ⟨by rw [hIdxEq, ← hSpanEq]; exact h2D.1, ?_⟩
    rw [hIdxEq]
    have hDivMod : decode2D (nChunk * 52) (encode2D (nChunk * 52) blk64 (xSliceInnerIdx nChunk plane tok w)) =
        (blk64, xSliceInnerIdx nChunk plane tok w) := h2D.2
    unfold decode2D at hDivMod
    have hQ : encode2D (nChunk * 52) blk64 (xSliceInnerIdx nChunk plane tok w) / (nChunk * 52) = blk64 :=
      congrArg Prod.fst hDivMod
    have hR : encode2D (nChunk * 52) blk64 (xSliceInnerIdx nChunk plane tok w) % (nChunk * 52) =
        xSliceInnerIdx nChunk plane tok w :=
      congrArg Prod.snd hDivMod
    have hDecEq : ∀ (b rem : Nat),
        (if rem < 16 * nChunk then (b, (⟨0, by decide⟩ : Fin 4), rem / 16, rem % 16)
         else if rem < 32 * nChunk then (b, ⟨1, by decide⟩, (rem - 16 * nChunk) / 16, (rem - 16 * nChunk) % 16)
         else if rem < 48 * nChunk then (b, ⟨2, by decide⟩, (rem - 32 * nChunk) / 16, (rem - 32 * nChunk) % 16)
         else (b, ⟨3, by decide⟩, (rem - 48 * nChunk) / 4, (rem - 48 * nChunk) % 4)) =
        (b, xSliceInnerDecode nChunk rem) := by
      intro b rem
      unfold xSliceInnerDecode
      split <;> try rfl
      split <;> try rfl
      split <;> rfl
    unfold xSliceSoADecode
    dsimp only []
    rw [hDecEq, hQ, hR, hIn.2]
  · intro numB64 nChunk flatIdx _hNPos hFlatLt
    have hSpanEq : numB64 * (nChunk * 52) = numB64 * nChunk * 52 :=
      (Nat.mul_assoc numB64 nChunk 52).symm
    have h2D := (encode2D_decode2D_bijection numB64 (nChunk * 52)).2
      flatIdx (by rw [hSpanEq]; exact hFlatLt)
    unfold decode2D at h2D
    dsimp only [] at h2D
    let blk64 := flatIdx / (nChunk * 52)
    let rem := flatIdx % (nChunk * 52)
    have hIn := (xSliceInner_bijection nChunk).2 rem h2D.2.1
    dsimp only [] at hIn
    have hDecEq : xSliceSoADecode nChunk flatIdx = (blk64, xSliceInnerDecode nChunk rem) := by
      unfold xSliceSoADecode xSliceInnerDecode
      dsimp only [blk64, rem]
      split <;> try rfl
      split <;> try rfl
      split <;> rfl
    rw [hDecEq]
    dsimp only []
    refine ⟨h2D.1, hIn.1, hIn.2.1, ?_⟩
    have hIdxEq : xSliceSoAWordIdx nChunk blk64 (xSliceInnerDecode nChunk rem).1
        (xSliceInnerDecode nChunk rem).2.1 (xSliceInnerDecode nChunk rem).2.2 =
        encode2D (nChunk * 52) blk64 (xSliceInnerIdx nChunk (xSliceInnerDecode nChunk rem).1
          (xSliceInnerDecode nChunk rem).2.1 (xSliceInnerDecode nChunk rem).2.2) := by
      unfold xSliceSoAWordIdx xSliceInnerIdx encode2D
      rw [Nat.mul_assoc blk64 nChunk 52]
      omega
    rw [hIdxEq, hIn.2.2]
    exact h2D.2.2
  · intro nChunk blk1 blk2 plane1 plane2 tok1 w1 tok2 w2 hT1 hW1 hT2 hW2 hNe hEqIdx
    let numB64 := blk1 + blk2 + 1
    have hIn1 := (xSliceInner_bijection nChunk).1 plane1 tok1 w1 hT1 hW1
    have hIn2 := (xSliceInner_bijection nChunk).1 plane2 tok2 w2 hT2 hW2
    have hE1 : xSliceSoAWordIdx nChunk blk1 plane1 tok1 w1 =
        encode2D (nChunk * 52) blk1 (xSliceInnerIdx nChunk plane1 tok1 w1) := by
      unfold xSliceSoAWordIdx xSliceInnerIdx encode2D; rw [Nat.mul_assoc blk1 nChunk 52]; omega
    have hE2 : xSliceSoAWordIdx nChunk blk2 plane2 tok2 w2 =
        encode2D (nChunk * 52) blk2 (xSliceInnerIdx nChunk plane2 tok2 w2) := by
      unfold xSliceSoAWordIdx xSliceInnerIdx encode2D; rw [Nat.mul_assoc blk2 nChunk 52]; omega
    have hDec1 := ((encode2D_decode2D_bijection numB64 (nChunk * 52)).1
      blk1 (xSliceInnerIdx nChunk plane1 tok1 w1) (by dsimp only [numB64]; omega) hIn1.1).2
    have hDec2 := ((encode2D_decode2D_bijection numB64 (nChunk * 52)).1
      blk2 (xSliceInnerIdx nChunk plane2 tok2 w2) (by dsimp only [numB64]; omega) hIn2.1).2
    rw [← hE1] at hDec1
    rw [← hE2, ← hEqIdx] at hDec2
    have hPairEq : (blk1, xSliceInnerIdx nChunk plane1 tok1 w1) =
        (blk2, xSliceInnerIdx nChunk plane2 tok2 w2) := hDec1.symm.trans hDec2
    have hBlkEq : blk1 = blk2 := congrArg Prod.fst hPairEq
    have hRemEq : xSliceInnerIdx nChunk plane1 tok1 w1 = xSliceInnerIdx nChunk plane2 tok2 w2 :=
      congrArg Prod.snd hPairEq
    have hTupEq : (plane1, tok1, w1) = (plane2, tok2, w2) := by
      rw [← hIn1.2, ← hIn2.2, hRemEq]
    subst hBlkEq
    exact hNe (congrArg (Prod.mk blk1) hTupEq)

private theorem bv64_shl16_add_toInt_exact (top32 bot32 : Int)
    (hTop : top32.natAbs < 2 ^ 29) (hBot : bot32.natAbs ≤ 1600127040) :
    ((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt = top32 * 65536 + bot32 := by
  have hShlEq : bv64OfSigned top32 <<< 16 = bv64OfSigned (top32 * 65536) := by
    have hMul65536 : bv64OfSigned top32 <<< 16 = bv64OfSigned top32 * bv64OfSigned 65536 := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_shiftLeft, BitVec.toNat_mul, Nat.shiftLeft_eq]
      have h65536 : (bv64OfSigned 65536).toNat = 2 ^ 16 := by decide
      rw [h65536]
    rw [hMul65536, Rdna4SubformatsAndFunnel.bv64OfSigned_mul_eq]
  rw [hShlEq]
  have hPow29 : (2 ^ 29 : Nat) = 536870912 := by decide
  have hTopSigned : (bv64OfSigned (top32 * 65536)).toInt = top32 * 65536 :=
    bv64OfSigned_toInt_exact (top32 * 65536) (by omega) (by omega)
  have hBotSigned : (bv64OfSigned bot32).toInt = bot32 :=
    bv64OfSigned_toInt_exact bot32 (by omega) (by omega)
  have hAddExact := (bv64_add_sub_of_result_bounds (bv64OfSigned (top32 * 65536)) (bv64OfSigned bot32)).1
    (by rw [hTopSigned, hBotSigned]; omega)
    (by rw [hTopSigned, hBotSigned]; omega)
  rw [hAddExact, hTopSigned, hBotSigned]

private theorem two_half_limbs_from_bounds (d2 d1 d0 dn1 : Int)
    (hd2Abs : d2.natAbs ≤ 1048576)
    (hd1Bnd : -4177920 ≤ d1 ∧ d1 ≤ 4145280)
    (hBotBnd : -534773760 ≤ 256 * d0 + dn1 ∧ 256 * d0 + dn1 ≤ 1600127040) :
    (256 * d2 + d1).natAbs ≤ 272613376 ∧
    (256 * d2 + d1).natAbs < 2 ^ 29 ∧
    (2 ^ 29 : Nat) < 2 ^ 31 ∧
    (256 * d0 + dn1).natAbs ≤ 1600127040 ∧
    1600127040 < 2 ^ 31 ∧
    (bv32OfSigned (256 * d2 + d1)).toInt = 256 * d2 + d1 ∧
    (bv32OfSigned (256 * d0 + dn1)).toInt = 256 * d0 + dn1 ∧
    (256 * d2 + d1) * 65536 + (256 * d0 + dn1) =
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
    ((bv64OfSigned (256 * d2 + d1) <<< 16) + bv64OfSigned (256 * d0 + dn1)).toInt =
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 := by
  have hPow29 : (2 ^ 29 : Nat) = 536870912 := by decide
  have hPow31 : (2 ^ 31 : Nat) = 2147483648 := by decide
  have hTopLe : (256 * d2 + d1).natAbs ≤ 272613376 := by omega
  have hTopLt29 : (256 * d2 + d1).natAbs < 2 ^ 29 := by omega
  have hBotLe : (256 * d0 + dn1).natAbs ≤ 1600127040 := by omega
  have hAlg : (256 * d2 + d1) * 65536 + (256 * d0 + dn1) =
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 := by
    have hp3 : (256 ^ 3 : Int) = 16777216 := rfl
    have hp2 : (256 ^ 2 : Int) = 65536 := rfl
    rw [hp3, hp2]
    omega
  have hBv64 : ((bv64OfSigned (256 * d2 + d1) <<< 16) + bv64OfSigned (256 * d0 + dn1)).toInt =
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 := by
    rw [bv64_shl16_add_toInt_exact (256 * d2 + d1) (256 * d0 + dn1) hTopLt29 hBotLe, hAlg]
  exact ⟨hTopLe, hTopLt29, by decide, hBotLe, by decide,
         bv32OfSigned_toInt_exact (256 * d2 + d1) (by omega) (by omega),
         bv32OfSigned_toInt_exact (256 * d0 + dn1) (by omega) (by omega),
         hAlg, hBv64⟩

private theorem two_half_limbs_no_b0_from_bounds (d2 d1 d0 dn1 : Int)
    (hd2Abs : d2.natAbs ≤ 1048576)
    (hd1Bnd : -4177920 ≤ d1 ∧ d1 ≤ 4145280)
    (hd0Bnd : 0 ≤ d0 ∧ d0 ≤ 4161600)
    (hdn1Zero : dn1 = 0) :
    dn1 = 0 ∧
    d2.natAbs < 2 ^ 29 ∧
    (256 * d1 + d0).natAbs ≤ 1073709120 ∧
    (256 * d1 + d0).natAbs ≤ 1600127040 ∧
    (bv32OfSigned d2).toInt = d2 ∧
    (bv32OfSigned (256 * d1 + d0)).toInt = 256 * d1 + d0 ∧
    ((bv64OfSigned d2 <<< 16) + bv64OfSigned (256 * d1 + d0)).toInt =
      (256 ^ 2 : Int) * d2 + 256 * d1 + d0 ∧
    ((256 ^ 2 : Int) * d2 + 256 * d1 + d0) * 256 =
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 := by
  have hPow29 : (2 ^ 29 : Nat) = 536870912 := by decide
  have hd2Lt29 : d2.natAbs < 2 ^ 29 := by omega
  have hBotLe : (256 * d1 + d0).natAbs ≤ 1073709120 := by omega
  have hBotCap : (256 * d1 + d0).natAbs ≤ 1600127040 := by omega
  have hBv64 : ((bv64OfSigned d2 <<< 16) + bv64OfSigned (256 * d1 + d0)).toInt =
      (256 ^ 2 : Int) * d2 + 256 * d1 + d0 := by
    rw [bv64_shl16_add_toInt_exact d2 (256 * d1 + d0) hd2Lt29 hBotCap]
    have hp2 : (256 ^ 2 : Int) = 65536 := rfl
    rw [hp2]; omega
  refine ⟨hdn1Zero, hd2Lt29, hBotLe, hBotCap,
          bv32OfSigned_toInt_exact d2 (by omega) (by omega),
          bv32OfSigned_toInt_exact (256 * d1 + d0) (by omega) (by omega),
          hBv64, ?_⟩
  rw [hdn1Zero]
  have hp3 : (256 ^ 3 : Int) = 16777216 := rfl
  have hp2 : (256 ^ 2 : Int) = 65536 := rfl
  rw [hp3, hp2]; omega

private theorem bf16_two_half_limb_assembly_exact :
    (∀ d2 d1 d0 dn1 : Int,
      let top32 : Int := 256 * d2 + d1
      let bot32 : Int := 256 * d0 + dn1
      top32 * 65536 + bot32 = (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
      (top32.natAbs < 2 ^ 29 → bot32.natAbs ≤ 1600127040 →
        top32.natAbs < 2 ^ 31 ∧
        bot32.natAbs < 2 ^ 31 ∧
        (bv32OfSigned top32).toInt = top32 ∧
        (bv32OfSigned bot32).toInt = bot32 ∧
        ((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt =
          (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1)) ∧
    (∀ (w_hi b2 : Fin 64 → Int) (w_lo b1 b0 : Fin 64 → Nat),
      (∀ c : Fin 64, -128 ≤ w_hi c ∧ w_hi c ≤ 127) →
      (∀ c : Fin 64, w_lo c < 256) →
      (∀ c : Fin 64, -128 ≤ b2 c ∧ b2 c ≤ 127) →
      (∀ c : Fin 64, b1 c < 256) →
      (∀ c : Fin 64, b0 c < 256) →
      let w_lo_s8 : Fin 64 → Int := fun c => (w_lo c : Int) - 128
      let b1_s8 : Fin 64 → Int := fun c => (b1 c : Int) - 128
      let b0_s8 : Fin 64 → Int := fun c => (b0 c : Int) - 128
      let d2 : Int := finSum 64 (fun c => w_hi c * b2 c)
      let d1 : Int := finSum 64 (fun c => w_hi c * (b1 c : Int) + (w_lo c : Int) * b2 c)
      let d0 : Int := finSum 64 (fun c => w_hi c * (b0 c : Int) + (w_lo c : Int) * (b1 c : Int))
      let dn1 : Int := finSum 64 (fun c => (w_lo c : Int) * (b0 c : Int))
      let top32 : Int := 256 * d2 + d1
      let bot32 : Int := 256 * d0 + dn1
      let raw2 : Int := finSum 64 (fun c => w_hi c * b2 c)
      let raw1 : Int := finSum 64 (fun c => w_hi c * b1_s8 c) + finSum 64 (fun c => w_lo_s8 c * b2 c)
      let raw0 : Int := finSum 64 (fun c => w_lo_s8 c * b1_s8 c) + finSum 64 (fun c => w_hi c * b0_s8 c)
      let rawn1 : Int := finSum 64 (fun c => w_lo_s8 c * b0_s8 c)
      let s_wh : Int := finSum 64 w_hi
      let s_wls : Int := finSum 64 w_lo_s8
      let sb2 : Int := finSum 64 b2
      let sb1 : Int := finSum 64 (fun c => (b1 c : Int))
      let sb0 : Int := finSum 64 (fun c => (b0 c : Int))
      top32.natAbs ≤ 272613376 ∧
      top32.natAbs < 2 ^ 29 ∧
      (2 ^ 29 : Nat) < 2 ^ 31 ∧
      bot32.natAbs ≤ 1600127040 ∧
      1600127040 < 2 ^ 31 ∧
      (bv32OfSigned top32).toInt = top32 ∧
      (bv32OfSigned bot32).toInt = bot32 ∧
      top32 * 65536 + bot32 = (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
      ((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt =
        (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
      (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 =
        finSum 64 (fun c =>
          (256 * w_hi c + (w_lo c : Int)) *
            (65536 * b2 c + 256 * (b1 c : Int) + (b0 c : Int))) ∧
      raw2.natAbs ≤ 1048576 ∧ raw1.natAbs ≤ 2097152 ∧
      raw0.natAbs ≤ 2097152 ∧ rawn1.natAbs ≤ 1048576 ∧
      raw2 = d2 ∧
      raw1 + 128 * (s_wh + sb2) = d1 ∧
      raw0 + 128 * (s_wls + sb1 + s_wh) = d0 ∧
      rawn1 + 128 * (s_wls + sb0) = dn1 ∧
      ((∀ c : Fin 64, b0 c = 0) →
        dn1 = 0 ∧
        d2.natAbs < 2 ^ 29 ∧
        (256 * d1 + d0).natAbs ≤ 1073709120 ∧
        (256 * d1 + d0).natAbs ≤ 1600127040 ∧
        (bv32OfSigned d2).toInt = d2 ∧
        (bv32OfSigned (256 * d1 + d0)).toInt = 256 * d1 + d0 ∧
        ((bv64OfSigned d2 <<< 16) + bv64OfSigned (256 * d1 + d0)).toInt =
          (256 ^ 2 : Int) * d2 + 256 * d1 + d0 ∧
        ((256 ^ 2 : Int) * d2 + 256 * d1 + d0) * 256 =
          (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1)) := by
  constructor
  · intro d2 d1 d0 dn1
    dsimp only []
    have hPow29 : (2 ^ 29 : Nat) = 536870912 := by decide
    have hPow31 : (2 ^ 31 : Nat) = 2147483648 := by decide
    have hAlg : (256 * d2 + d1) * 65536 + (256 * d0 + dn1) =
        (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 := by
      have hp3 : (256 ^ 3 : Int) = 16777216 := rfl
      have hp2 : (256 ^ 2 : Int) = 65536 := rfl
      rw [hp3, hp2]
      omega
    refine ⟨hAlg, ?_⟩
    intro hTop hBot
    have hBv64 := bv64_shl16_add_toInt_exact (256 * d2 + d1) (256 * d0 + dn1) hTop hBot
    rw [hAlg] at hBv64
    exact ⟨by omega, by omega,
           bv32OfSigned_toInt_exact (256 * d2 + d1) (by omega) (by omega),
           bv32OfSigned_toInt_exact (256 * d0 + dn1) (by omega) (by omega),
           hBv64⟩
  · intro w_hi b2 w_lo b1 b0 hwHi hwLo hb2 hb1 hb0
    intro w_lo_s8 b1_s8 b0_s8 d2 d1 d0 dn1 top32 bot32 raw2 raw1 raw0 rawn1 s_wh s_wls sb2 sb1 sb0
    have hwHiAbs : ∀ c : Fin 64, (w_hi c).natAbs ≤ 128 := fun c => by have := hwHi c; omega
    have hb2Abs : ∀ c : Fin 64, (b2 c).natAbs ≤ 128 := fun c => by have := hb2 c; omega
    have hwLoS8Abs : ∀ c : Fin 64, (w_lo_s8 c).natAbs ≤ 128 := fun c => by
      dsimp only [w_lo_s8]; have := hwLo c; omega
    have hb1S8Abs : ∀ c : Fin 64, (b1_s8 c).natAbs ≤ 128 := fun c => by
      dsimp only [b1_s8]; have := hb1 c; omega
    have hb0S8Abs : ∀ c : Fin 64, (b0_s8 c).natAbs ≤ 128 := fun c => by
      dsimp only [b0_s8]; have := hb0 c; omega
    have hd2Abs : d2.natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_hi b2 128 128 hwHiAbs hb2Abs
    have hd1Bnd : -4177920 ≤ d1 ∧ d1 ≤ 4145280 := by
      have hB := finSum_bounds 64 (fun c => w_hi c * (b1 c : Int) + (w_lo c : Int) * b2 c) (-65280) 64770
        (fun c => by
          have h1 := Int.mul_le_mul_of_nonneg_right (hwHi c).1 (by omega : (0 : Int) ≤ (b1 c : Int))
          have h2 : (-128 : Int) * 255 ≤ -128 * (b1 c : Int) := by have := hb1 c; omega
          have h3 := Int.mul_le_mul_of_nonneg_left (hb2 c).1 (by omega : (0 : Int) ≤ (w_lo c : Int))
          have h4 : (w_lo c : Int) * (-128) ≥ 255 * (-128) := by have := hwLo c; omega
          omega)
        (fun c => by
          have h1 := Int.mul_le_mul_of_nonneg_right (hwHi c).2 (by omega : (0 : Int) ≤ (b1 c : Int))
          have h2 : (127 : Int) * (b1 c : Int) ≤ 127 * 255 := by have := hb1 c; omega
          have h3 := Int.mul_le_mul_of_nonneg_left (hb2 c).2 (by omega : (0 : Int) ≤ (w_lo c : Int))
          have h4 : (w_lo c : Int) * 127 ≤ 255 * 127 := by have := hwLo c; omega
          omega)
      change -4177920 ≤ finSum 64 _ ∧ finSum 64 _ ≤ 4145280
      exact ⟨by omega, by omega⟩
    have hBotEqSum : 256 * d0 + dn1 =
        finSum 64 (fun c =>
          256 * (w_hi c * (b0 c : Int) + (w_lo c : Int) * (b1 c : Int)) +
            (w_lo c : Int) * (b0 c : Int)) := by
      dsimp only [d0, dn1]
      rw [← finSum_mul_left, ← finSum_add]
    have hBotBnd : -534773760 ≤ 256 * d0 + dn1 ∧ 256 * d0 + dn1 ≤ 1600127040 := by
      have hB := finSum_bounds 64
        (fun c => 256 * (w_hi c * (b0 c : Int) + (w_lo c : Int) * (b1 c : Int)) +
          (w_lo c : Int) * (b0 c : Int))
        (-8355840) 25001985
        (fun c => by
          have h1 := Int.mul_le_mul_of_nonneg_right (hwHi c).1 (by omega : (0 : Int) ≤ (b0 c : Int))
          have h2 : (-128 : Int) * 255 ≤ -128 * (b0 c : Int) := by have := hb0 c; omega
          have h3 : (0 : Int) ≤ (w_lo c : Int) * (b1 c : Int) := Int.mul_nonneg (by omega) (by omega)
          have h4 : (0 : Int) ≤ (w_lo c : Int) * (b0 c : Int) := Int.mul_nonneg (by omega) (by omega)
          omega)
        (fun c => by
          have h1 := Int.mul_le_mul_of_nonneg_right (hwHi c).2 (by omega : (0 : Int) ≤ (b0 c : Int))
          have h2 : (127 : Int) * (b0 c : Int) ≤ 127 * 255 := by have := hb0 c; omega
          have h3Nat : w_lo c * b1 c ≤ 255 * 255 := Nat.mul_le_mul (by have := hwLo c; omega) (by have := hb1 c; omega)
          have h3 : (w_lo c : Int) * (b1 c : Int) ≤ 65025 := by
            rw [← Int.natCast_mul]; omega
          have h4Nat : w_lo c * b0 c ≤ 255 * 255 := Nat.mul_le_mul (by have := hwLo c; omega) (by have := hb0 c; omega)
          have h4 : (w_lo c : Int) * (b0 c : Int) ≤ 65025 := by
            rw [← Int.natCast_mul]; omega
          omega)
      rw [hBotEqSum]
      exact ⟨by omega, by omega⟩
    have hMainLimbs := two_half_limbs_from_bounds d2 d1 d0 dn1 hd2Abs hd1Bnd hBotBnd
    have hDotEq : (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 =
        finSum 64 (fun c =>
          (256 * w_hi c + (w_lo c : Int)) *
            (65536 * b2 c + 256 * (b1 c : Int) + (b0 c : Int))) := by
      dsimp only [d2, d1, d0, dn1]
      rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left,
          ← finSum_add, ← finSum_add, ← finSum_add]
      apply finSum_congr
      intro c
      let wh := w_hi c
      let wl := (w_lo c : Int)
      let x2 := b2 c
      let x1 := (b1 c : Int)
      let x0 := (b0 c : Int)
      have t_h2 : (256 * wh) * (65536 * x2) = 16777216 * (wh * x2) := by
        calc (256 * wh) * (65536 * x2) = 256 * (wh * (65536 * x2)) := Int.mul_assoc _ _ _
          _ = 256 * (65536 * (wh * x2)) := by rw [← Int.mul_assoc wh 65536, Int.mul_comm wh 65536, Int.mul_assoc]
          _ = 16777216 * (wh * x2) := by rw [← Int.mul_assoc]; rfl
      have t_h1 : (256 * wh) * (256 * x1) = 65536 * (wh * x1) := by
        calc (256 * wh) * (256 * x1) = 256 * (wh * (256 * x1)) := Int.mul_assoc _ _ _
          _ = 256 * (256 * (wh * x1)) := by rw [← Int.mul_assoc wh 256, Int.mul_comm wh 256, Int.mul_assoc]
          _ = 65536 * (wh * x1) := by rw [← Int.mul_assoc]; rfl
      have t_h0 : (256 * wh) * x0 = 256 * (wh * x0) := Int.mul_assoc 256 wh x0
      have t_l2 : wl * (65536 * x2) = 65536 * (wl * x2) := by
        rw [← Int.mul_assoc, Int.mul_comm wl 65536, Int.mul_assoc]
      have t_l1 : wl * (256 * x1) = 256 * (wl * x1) := by
        rw [← Int.mul_assoc, Int.mul_comm wl 256, Int.mul_assoc]
      change (256 ^ 3 : Int) * (wh * x2) + (256 ^ 2 : Int) * (wh * x1 + wl * x2) +
          256 * (wh * x0 + wl * x1) + wl * x0 =
        (256 * wh + wl) * (65536 * x2 + 256 * x1 + x0)
      have hp3 : (256 ^ 3 : Int) = 16777216 := rfl
      have hp2 : (256 ^ 2 : Int) = 65536 := rfl
      rw [hp3, hp2, Int.add_mul (256 * wh) wl,
          Int.mul_add (256 * wh) (65536 * x2 + 256 * x1) x0,
          Int.mul_add (256 * wh) (65536 * x2) (256 * x1),
          Int.mul_add wl (65536 * x2 + 256 * x1) x0,
          Int.mul_add wl (65536 * x2) (256 * x1),
          t_h2, t_h1, t_h0, t_l2, t_l1, Int.mul_add 65536, Int.mul_add 256]
      omega
    have hRaw1A : (finSum 64 (fun c => w_hi c * b1_s8 c)).natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_hi b1_s8 128 128 hwHiAbs hb1S8Abs
    have hRaw1B : (finSum 64 (fun c => w_lo_s8 c * b2 c)).natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_lo_s8 b2 128 128 hwLoS8Abs hb2Abs
    have hRaw0A : (finSum 64 (fun c => w_lo_s8 c * b1_s8 c)).natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_lo_s8 b1_s8 128 128 hwLoS8Abs hb1S8Abs
    have hRaw0B : (finSum 64 (fun c => w_hi c * b0_s8 c)).natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_hi b0_s8 128 128 hwHiAbs hb0S8Abs
    have hRawn1 : rawn1.natAbs ≤ 1048576 :=
      dotN_natAbs_bound 64 w_lo_s8 b0_s8 128 128 hwLoS8Abs hb0S8Abs
    have hRaw1Le : raw1.natAbs ≤ 2097152 :=
      Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hRaw1A hRaw1B)
    have hRaw0Le : raw0.natAbs ≤ 2097152 :=
      Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hRaw0A hRaw0B)
    have hHoistSU : ∀ (s : Fin 64 → Int) (u : Fin 64 → Nat),
        finSum 64 (fun c => s c * ((u c : Int) - 128)) + 128 * finSum 64 s =
          finSum 64 (fun c => s c * (u c : Int)) := by
      intro s u
      rw [← finSum_mul_left, ← finSum_add]
      apply finSum_congr
      intro c
      rw [Int.mul_sub, Int.mul_comm (s c) 128]
      omega
    have hHoistUS : ∀ (u : Fin 64 → Nat) (s : Fin 64 → Int),
        finSum 64 (fun c => ((u c : Int) - 128) * s c) + 128 * finSum 64 s =
          finSum 64 (fun c => (u c : Int) * s c) := by
      intro u s
      rw [← finSum_mul_left, ← finSum_add]
      apply finSum_congr
      intro c
      rw [Int.sub_mul]
      omega
    have hHoistUU : ∀ (u v : Fin 64 → Nat),
        finSum 64 (fun c => ((u c : Int) - 128) * ((v c : Int) - 128)) +
            128 * (finSum 64 (fun c => (u c : Int) - 128) + finSum 64 (fun c => (v c : Int))) =
          finSum 64 (fun c => (u c : Int) * (v c : Int)) := by
      intro u v
      rw [Int.mul_add 128, ← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
      apply finSum_congr
      intro c
      rw [Int.sub_mul, Int.mul_sub (u c : Int), Int.mul_sub 128, Int.mul_comm (u c : Int) 128]
      omega
    have hd1Hoist : raw1 + 128 * (s_wh + sb2) = d1 := by
      dsimp only [raw1, s_wh, sb2, d1, w_lo_s8, b1_s8]
      rw [finSum_add]
      have hA := hHoistSU w_hi b1
      have hB := hHoistUS w_lo b2
      omega
    have hd0Hoist : raw0 + 128 * (s_wls + sb1 + s_wh) = d0 := by
      dsimp only [raw0, s_wls, sb1, s_wh, d0, w_lo_s8, b1_s8, b0_s8]
      rw [finSum_add]
      have hA := hHoistUU w_lo b1
      have hB := hHoistSU w_hi b0
      omega
    have hdn1Hoist : rawn1 + 128 * (s_wls + sb0) = dn1 := by
      dsimp only [rawn1, s_wls, sb0, dn1, w_lo_s8, b0_s8]
      exact hHoistUU w_lo b0
    refine ⟨hMainLimbs.1, hMainLimbs.2.1, hMainLimbs.2.2.1, hMainLimbs.2.2.2.1, hMainLimbs.2.2.2.2.1,
            hMainLimbs.2.2.2.2.2.1, hMainLimbs.2.2.2.2.2.2.1, hMainLimbs.2.2.2.2.2.2.2.1,
            hMainLimbs.2.2.2.2.2.2.2.2, hDotEq,
            hd2Abs, hRaw1Le, hRaw0Le, hRawn1,
            rfl, hd1Hoist, hd0Hoist, hdn1Hoist, ?_⟩
    intro hb0Zero
    have hdn1Zero : dn1 = 0 := by
      dsimp only [dn1]
      have hPt : (fun c : Fin 64 => (w_lo c : Int) * (b0 c : Int)) = (fun _ => 0) := by
        funext c; rw [hb0Zero c]; simp
      rw [hPt, finSum_zero]
    have hd0NoB0 : d0 = finSum 64 (fun c => (w_lo c : Int) * (b1 c : Int)) := by
      dsimp only [d0]
      apply finSum_congr
      intro c
      rw [hb0Zero c]
      simp
    have hd0NoB0Bnd : 0 ≤ d0 ∧ d0 ≤ 4161600 := by
      have hB := finSum_bounds 64 (fun c => (w_lo c : Int) * (b1 c : Int)) 0 65025
        (fun c => Int.mul_nonneg (by omega) (by omega))
        (fun c => by
          have hNat : w_lo c * b1 c ≤ 255 * 255 :=
            Nat.mul_le_mul (by have := hwLo c; omega) (by have := hb1 c; omega)
          rw [← Int.natCast_mul]; omega)
      rw [hd0NoB0]
      exact ⟨by omega, by omega⟩
    exact two_half_limbs_no_b0_from_bounds d2 d1 d0 dn1 hd2Abs hd1Bnd hd0NoB0Bnd hdn1Zero

/-- **Primary Theorem 14 (`vulkan_spec_const_dynamic_sizing_and_soa_exact`, `Phase V.67`):**
    Master formal verification (`Core Rule 13` & `Core Rule 16`, `0 OpTypeFloat`, `0 u128`) unifying:
    1. **Dynamic `VulkanSpecConstants` Workgroup/Subgroup Sizing & `K`-Split Invariance
       (`vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact`):**
       Across all `S ∈ {8, 16, 32, 64, 128}`, `W ∈ {64, 128, 256}` with `S ∣ W`, `(sp, k_split)` maps
       bijectively onto `Fin 8` via `kw = k_split + sp * (W / 32)`, `((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))`
       `StickyAccI64` and `ℤ` reductions are `100%` invariant across `(S, W)`, `PASS_TOKENS = W / 32`
       bijectively partitions `[0, eff_n)`, and shared memory attains its monotonic worst case at
       `W = 256 <= 16,384 B`.
    2. **Block-Major `SoA` `52`-Word (`208 B`) `x_slice_buf` Bijection (`0` Overlap Across `b2, b1, b0, aux`):**
       Mapping `(blk64, plane, tok, w) -> blk64 * n_chunk * 52 + plane_off + tok * stride + w`
       (`b2` at `+0, stride 16`, `b1` at `+16*n_chunk, stride 16`, `b0` at `+32*n_chunk, stride 16`,
       `aux` at `+48*n_chunk, stride 4`) is an exact bijection onto `[0, num_b64 * n_chunk * 52)` with
       `xSliceSoADecode` as two-sided inverse and `0` address overlap across distinct `(blk64, plane, tok, w)`.
    3. **Exact Two-Half `int32 -> int64` Limb Assembly (`(top32 << 16) + bot32`) & Tight `SINT32` Bounds:**
       For all `[16 x 64]` `subfmt 31` tiles (`-128 ≤ w_hi, b2 ≤ 127`, `0 ≤ w_lo, b1, b0 < 256`) and
       centered `^ 0x80` `[b2 | b1 ^ 0x80]` `CoopMat` sums (`raw2, raw1, raw0, rawn1`), `top32 = 256 * d2 + d1`
       satisfies `|top32| ≤ 272,613,376 < 2^29 < 2^31`, `bot32 = 256 * d0 + dn1` satisfies
       `|bot32| ≤ 1,600,127,040 < 2^31`, both decode losslessly from `BitVec 32`, and
       `((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt = 256^3 * d2 + 256^2 * d1 + 256 * d0 + dn1`
       equals the exact `64`-column two-plane dot (including the `hb0 = false` `3`-limb fast shift). -/
theorem vulkan_spec_const_dynamic_sizing_and_soa_exact :
    -- (1) Supporting Lemma (A): dynamic `(S, W)` specialization workgroup, `K`-split, `PASS_TOKENS` & shared-memory invariance
    ((∀ S W : Nat, ValidVulkanSubgroupSize S → ValidVulkanSpecWorkgroupSize W → (S ∣ W) →
        let kSplits := W / 32
        let slotPasses := 8 / kSplits
        0 < S ∧ 1 ≤ W / S ∧ W / S ≤ 32 ∧ (W / S) * S = W ∧
        (∀ sg lane : Nat, sg < W / S → lane < S →
          encode2D S sg lane < W ∧ decode2D S (encode2D S sg lane) = (sg, lane)) ∧
        (∀ tid : Nat, tid < W →
          (decode2D S tid).1 < W / S ∧ (decode2D S tid).2 < S ∧
          encode2D S (decode2D S tid).1 (decode2D S tid).2 = tid) ∧
        (kSplits = 2 ∨ kSplits = 4 ∨ kSplits = 8) ∧
        (slotPasses = 1 ∨ slotPasses = 2 ∨ slotPasses = 4) ∧
        kSplits * slotPasses = 8 ∧ 32 * kSplits = W ∧
        (∀ sp kSplit : Nat, sp < slotPasses → kSplit < kSplits →
          specKWaveIdx W sp kSplit < 8 ∧
          specKWaveDecode W (specKWaveIdx W sp kSplit) = (sp, kSplit)) ∧
        (∀ kw : Nat, kw < 8 →
          (specKWaveDecode W kw).1 < slotPasses ∧
          (specKWaveDecode W kw).2 < kSplits ∧
          specKWaveIdx W (specKWaveDecode W kw).1 (specKWaveDecode W kw).2 = kw)) ∧
     ((∀ {α : Type} (op : α → α → α) (S1 W1 S2 W2 : Nat)
         (_hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (_hD1 : S1 ∣ W1)
         (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
         (r : Fin 8 → α),
         reduceTree8 op (specStagedKWaveSlot W1 hW1 r) = reduceTree8 op r ∧
         reduceKWaveByWorkgroup op W1 r = reduceTree8 op r ∧
         reduceTree8 op (specStagedKWaveSlot W1 hW1 r) =
           reduceTree8 op (specStagedKWaveSlot W2 hW2 r) ∧
         reduceKWaveByWorkgroup op W1 r = reduceKWaveByWorkgroup op W2 r) ∧
      (∀ (S1 W1 S2 W2 : Nat)
         (_hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (_hD1 : S1 ∣ W1)
         (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
         (r : Fin 8 → StickyAccI64State),
         reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W1 hW1 r) =
           reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W2 hW2 r) ∧
         reduceKWaveByWorkgroup stickyAccI64MergeOrZero W1 r =
           reduceTree8 stickyAccI64MergeOrZero r ∧
         ((∀ kw : Fin 8, StickyAccI64Canonical (r kw)) →
           StickyAccI64Canonical (reduceTree8 stickyAccI64MergeOrZero (specStagedKWaveSlot W1 hW1 r)))) ∧
      (∀ (S1 W1 S2 W2 : Nat)
         (hS1 : ValidVulkanSubgroupSize S1) (hW1 : ValidVulkanSpecWorkgroupSize W1) (hD1 : S1 ∣ W1)
         (_hS2 : ValidVulkanSubgroupSize S2) (hW2 : ValidVulkanSpecWorkgroupSize W2) (_hD2 : S2 ∣ W2)
         (lanes : Fin 8 → Fin 32 → Int) (wgVals : Fin W1 → Int),
         reduceTree8 (· + ·) (specStagedKWaveSlot W1 hW1 (fun kw => specKWave32LaneSum S1 (lanes kw))) =
           finSum 8 (fun kw => finSum 32 (lanes kw)) ∧
         reduceTree8 (· + ·) (specStagedKWaveSlot W1 hW1 (fun kw => specKWave32LaneSum S1 (lanes kw))) =
           reduceTree8 (· + ·) (specStagedKWaveSlot W2 hW2 (fun kw => specKWave32LaneSum S2 (lanes kw))) ∧
         twoLevelFinSum S1 W1 (vulkan_spec_subgroup_divides_workgroup S1 W1 hS1 hW1 hD1).2.2.2 wgVals =
           finSum W1 wgVals)) ∧
     ((∀ (W effN : Nat), ValidVulkanSpecWorkgroupSize W →
         let passTokens := W / 32
         (∀ t : Nat, t < effN →
           let op := t / passTokens
           let tokLoc := t % passTokens
           op < specOuterPasses effN passTokens ∧
           tokLoc < specPassTokensActive effN passTokens op ∧
           op * passTokens + tokLoc = t) ∧
         (∀ op tokLoc : Nat,
           op < specOuterPasses effN passTokens →
           tokLoc < specPassTokensActive effN passTokens op →
           let t := op * passTokens + tokLoc
           t < effN ∧ t / passTokens = op ∧ t % passTokens = tokLoc)) ∧
      (∀ baseBytes perWaveBytes W1 W2 : Nat, W1 ≤ W2 →
         specDynamicShmBytes baseBytes perWaveBytes W1 ≤
           specDynamicShmBytes baseBytes perWaveBytes W2) ∧
      (∀ W : Nat, ValidVulkanSpecWorkgroupSize W →
         W ≤ 256 ∧
         (∀ baseBytes perWaveBytes : Nat,
           specDynamicShmBytes baseBytes perWaveBytes 256 ≤ 16384 →
           specDynamicShmBytes baseBytes perWaveBytes W ≤
             specDynamicShmBytes baseBytes perWaveBytes 256 ∧
           specDynamicShmBytes baseBytes perWaveBytes W ≤ 16384) ∧
         specDynamicShmBytes 6144 256 W ≤ 8192 ∧ 8192 ≤ 16384 ∧
         specDynamicShmBytes 0 140 W ≤ 1120 ∧ 1120 ≤ 16384 ∧
         specDynamicShmBytes 0 1280 W ≤ 10240 ∧ 10240 ≤ 16384))) ∧
    -- (2) Block-major `SoA` `52`-word (`208 B`) `x_slice_buf` bijection & `0` plane/token overlap
    ((∀ nChunk : Nat,
        xSliceSoAPlaneOff nChunk ⟨0, by decide⟩ = 0 ∧
        xSliceSoAPlaneStride ⟨0, by decide⟩ = 16 ∧
        xSliceSoAPlaneOff nChunk ⟨1, by decide⟩ = 16 * nChunk ∧
        xSliceSoAPlaneStride ⟨1, by decide⟩ = 16 ∧
        xSliceSoAPlaneOff nChunk ⟨2, by decide⟩ = 32 * nChunk ∧
        xSliceSoAPlaneStride ⟨2, by decide⟩ = 16 ∧
        xSliceSoAPlaneOff nChunk ⟨3, by decide⟩ = 48 * nChunk ∧
        xSliceSoAPlaneStride ⟨3, by decide⟩ = 4 ∧
        16 + 16 + 16 + 4 = 52 ∧ 52 * 4 = 208 ∧ 13 * 4 = 52) ∧
     (∀ (numB64 nChunk blk64 : Nat) (plane : Fin 4) (tok w : Nat),
        blk64 < numB64 → tok < nChunk → w < xSliceSoAPlaneStride plane →
        xSliceSoAWordIdx nChunk blk64 plane tok w < numB64 * nChunk * 52 ∧
        xSliceSoADecode nChunk (xSliceSoAWordIdx nChunk blk64 plane tok w) =
          (blk64, plane, tok, w)) ∧
     (∀ (numB64 nChunk flatIdx : Nat),
        0 < nChunk → flatIdx < numB64 * nChunk * 52 →
        let (blk64, plane, tok, w) := xSliceSoADecode nChunk flatIdx
        blk64 < numB64 ∧ tok < nChunk ∧ w < xSliceSoAPlaneStride plane ∧
        xSliceSoAWordIdx nChunk blk64 plane tok w = flatIdx) ∧
     (∀ (nChunk blk1 blk2 : Nat) (plane1 plane2 : Fin 4) (tok1 w1 tok2 w2 : Nat),
        tok1 < nChunk → w1 < xSliceSoAPlaneStride plane1 →
        tok2 < nChunk → w2 < xSliceSoAPlaneStride plane2 →
        (blk1, plane1, tok1, w1) ≠ (blk2, plane2, tok2, w2) →
        xSliceSoAWordIdx nChunk blk1 plane1 tok1 w1 ≠
          xSliceSoAWordIdx nChunk blk2 plane2 tok2 w2)) ∧
    -- (3) Two-half `int32 -> int64` limb assembly `(top32 << 16) + bot32 == 256^3*d2 + 256^2*d1 + 256*d0 + dn1`
    --     (`|top32| < 2^29 < 2^31`, `|bot32| <= 1,600,127,040 < 2^31`) & `[b2 | b1 ^ 0x80]` bias-hoist parity
    ((∀ d2 d1 d0 dn1 : Int,
        let top32 : Int := 256 * d2 + d1
        let bot32 : Int := 256 * d0 + dn1
        top32 * 65536 + bot32 = (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
        (top32.natAbs < 2 ^ 29 → bot32.natAbs ≤ 1600127040 →
          top32.natAbs < 2 ^ 31 ∧
          bot32.natAbs < 2 ^ 31 ∧
          (bv32OfSigned top32).toInt = top32 ∧
          (bv32OfSigned bot32).toInt = bot32 ∧
          ((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt =
            (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1)) ∧
     (∀ (w_hi b2 : Fin 64 → Int) (w_lo b1 b0 : Fin 64 → Nat),
        (∀ c : Fin 64, -128 ≤ w_hi c ∧ w_hi c ≤ 127) →
        (∀ c : Fin 64, w_lo c < 256) →
        (∀ c : Fin 64, -128 ≤ b2 c ∧ b2 c ≤ 127) →
        (∀ c : Fin 64, b1 c < 256) →
        (∀ c : Fin 64, b0 c < 256) →
        let w_lo_s8 : Fin 64 → Int := fun c => (w_lo c : Int) - 128
        let b1_s8 : Fin 64 → Int := fun c => (b1 c : Int) - 128
        let b0_s8 : Fin 64 → Int := fun c => (b0 c : Int) - 128
        let d2 : Int := finSum 64 (fun c => w_hi c * b2 c)
        let d1 : Int := finSum 64 (fun c => w_hi c * (b1 c : Int) + (w_lo c : Int) * b2 c)
        let d0 : Int := finSum 64 (fun c => w_hi c * (b0 c : Int) + (w_lo c : Int) * (b1 c : Int))
        let dn1 : Int := finSum 64 (fun c => (w_lo c : Int) * (b0 c : Int))
        let top32 : Int := 256 * d2 + d1
        let bot32 : Int := 256 * d0 + dn1
        let raw2 : Int := finSum 64 (fun c => w_hi c * b2 c)
        let raw1 : Int := finSum 64 (fun c => w_hi c * b1_s8 c) + finSum 64 (fun c => w_lo_s8 c * b2 c)
        let raw0 : Int := finSum 64 (fun c => w_lo_s8 c * b1_s8 c) + finSum 64 (fun c => w_hi c * b0_s8 c)
        let rawn1 : Int := finSum 64 (fun c => w_lo_s8 c * b0_s8 c)
        let s_wh : Int := finSum 64 w_hi
        let s_wls : Int := finSum 64 w_lo_s8
        let sb2 : Int := finSum 64 b2
        let sb1 : Int := finSum 64 (fun c => (b1 c : Int))
        let sb0 : Int := finSum 64 (fun c => (b0 c : Int))
        top32.natAbs ≤ 272613376 ∧
        top32.natAbs < 2 ^ 29 ∧
        (2 ^ 29 : Nat) < 2 ^ 31 ∧
        bot32.natAbs ≤ 1600127040 ∧
        1600127040 < 2 ^ 31 ∧
        (bv32OfSigned top32).toInt = top32 ∧
        (bv32OfSigned bot32).toInt = bot32 ∧
        top32 * 65536 + bot32 = (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
        ((bv64OfSigned top32 <<< 16) + bv64OfSigned bot32).toInt =
          (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 ∧
        (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1 =
          finSum 64 (fun c =>
            (256 * w_hi c + (w_lo c : Int)) *
              (65536 * b2 c + 256 * (b1 c : Int) + (b0 c : Int))) ∧
        raw2.natAbs ≤ 1048576 ∧ raw1.natAbs ≤ 2097152 ∧
        raw0.natAbs ≤ 2097152 ∧ rawn1.natAbs ≤ 1048576 ∧
        raw2 = d2 ∧
        raw1 + 128 * (s_wh + sb2) = d1 ∧
        raw0 + 128 * (s_wls + sb1 + s_wh) = d0 ∧
        rawn1 + 128 * (s_wls + sb0) = dn1 ∧
        ((∀ c : Fin 64, b0 c = 0) →
          dn1 = 0 ∧
          d2.natAbs < 2 ^ 29 ∧
          (256 * d1 + d0).natAbs ≤ 1073709120 ∧
          (256 * d1 + d0).natAbs ≤ 1600127040 ∧
          (bv32OfSigned d2).toInt = d2 ∧
          (bv32OfSigned (256 * d1 + d0)).toInt = 256 * d1 + d0 ∧
          ((bv64OfSigned d2 <<< 16) + bv64OfSigned (256 * d1 + d0)).toInt =
            (256 ^ 2 : Int) * d2 + 256 * d1 + d0 ∧
          ((256 ^ 2 : Int) * d2 + 256 * d1 + d0) * 256 =
            (256 ^ 3 : Int) * d2 + (256 ^ 2 : Int) * d1 + 256 * d0 + dn1))) :=
  ⟨vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact,
   xSliceSoA_bijection_exact,
   bf16_two_half_limb_assembly_exact⟩

/-! ## Part 15: Universal Core-1.3 SWAR `sdot2` Counterexample & Offset-Binary `u24` MAD `sdot4` -/

/-- Sign-extend the low 8 bits of a natural byte into `[-128, 127]`. -/
def signExtendByteU8 (byteVal : Nat) : Int :=
  let masked := byteVal % 256
  if masked < 128 then (masked : Int) else (masked : Int) - 256

private theorem prod_abs_le_16256 (lhs rhs : Int)
    (hLhs : -127 ≤ lhs ∧ lhs ≤ 127) (hRhs : -128 ≤ rhs ∧ rhs ≤ 127) :
    -16256 ≤ lhs * rhs ∧ lhs * rhs ≤ 16256 := by
  have h1 : lhs.natAbs ≤ 127 := by omega
  have h2 : rhs.natAbs ≤ 128 := by omega
  have hm : (lhs * rhs).natAbs ≤ 127 * 128 := by
    rw [Int.natAbs_mul]; exact Nat.mul_le_mul h1 h2
  rcases Int.natAbs_eq (lhs * rhs) with hp | hn <;> omega

/-- Exactness of Core-1.3 2-mul SWAR `sdot2` for `|a| <= 127`, plus the `(-128)^4` overflow
    counterexample proving why offset-binary `u24` MAD is required for full `[-128, 127]` `SINT8`. -/
theorem core13_two_mul_swar_sdot2_exact_and_int8_counterexample :
    (∀ a0 a1 b0 b1 : Int,
      -127 ≤ a0 → a0 ≤ 127 →
      -127 ≤ a1 → a1 ≤ 127 →
      -128 ≤ b0 → b0 ≤ 127 →
      -128 ≤ b1 → b1 ≤ 127 →
      let exactP := a0 * b1 + 65536 * (a0 * b0 + a1 * b1);
      -(2 ^ 31 : Int) ≤ exactP ∧ exactP < (2 ^ 31 : Int) ∧
      -(2 ^ 31 : Int) ≤ exactP + 32768 ∧ exactP + 32768 < (2 ^ 31 : Int) ∧
      (exactP + 32768) / 65536 = a0 * b0 + a1 * b1 ∧
      ((a0 + 65536 * a1) * (b1 + 65536 * b0) - exactP) % (2 ^ 32 : Int) = 0) ∧
    (let pOverflow : Int := (-128) * (-128) + 65536 * ((-128) * (-128) + (-128) * (-128));
     pOverflow = 2147500032 ∧ ¬(pOverflow < (2 ^ 31 : Int))) := by
  constructor
  · intro a0 a1 b0 b1 ha0l ha0h ha1l ha1h hb0l hb0h hb1l hb1h
    have hc := prod_abs_le_16256 a0 b1 ⟨ha0l, ha0h⟩ ⟨hb1l, hb1h⟩
    have hd0 := prod_abs_le_16256 a0 b0 ⟨ha0l, ha0h⟩ ⟨hb0l, hb0h⟩
    have hd1 := prod_abs_le_16256 a1 b1 ⟨ha1l, ha1h⟩ ⟨hb1l, hb1h⟩
    have hDiff : (a0 + 65536 * a1) * (b1 + 65536 * b0) - (a0 * b1 + 65536 * (a0 * b0 + a1 * b1)) =
        (2 ^ 32 : Int) * (a1 * b0) := by
      grind
    refine ⟨by omega, by omega, by omega, by omega, ?_, ?_⟩
    · have hDiv : (a0 * b1 + 65536 * (a0 * b0 + a1 * b1) + 32768) =
          (a0 * b0 + a1 * b1) * 65536 + (a0 * b1 + 32768) := by omega
      rw [hDiv, Int.mul_add_ediv_right _ _ (by decide : (65536 : Int) ≠ 0)]
      have hZero : (a0 * b1 + 32768) / 65536 = 0 := by omega
      omega
    · rw [hDiff]; exact Int.mul_emod_right (2 ^ 32) (a1 * b0)
  · omega

private theorem xor128_byte_props (byteVal : Nat) (hByte : byteVal < 256) :
    byteVal ^^^ 128 < 256 ∧
    ((byteVal ^^^ 128 : Nat) : Int) = signExtendByteU8 byteVal + 128 := by
  rw [BitLock.NextGenSubtractiveRadix128.nat_xor_128 byteVal hByte]
  unfold signExtendByteU8
  rw [Nat.mod_eq_of_lt hByte]
  dsimp only
  split <;> omega

/-- Universal Tier-C Core-1.3 offset-binary `u24` MAD signed 4×8-bit dot product exactness
    across all `2^64` packed `SINT8x4` pairs (including `-128`). -/
theorem core13_u24_bias_fold_sdot4_exact
    (a0 a1 a2 a3 b0 b1 b2 b3 : Nat)
    (ha0 : a0 < 256) (ha1 : a1 < 256) (ha2 : a2 < 256) (ha3 : a3 < 256)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    let u0 := a0 ^^^ 128; let u1 := a1 ^^^ 128; let u2 := a2 ^^^ 128; let u3 := a3 ^^^ 128
    let v0 := b0 ^^^ 128; let v1 := b1 ^^^ 128; let v2 := b2 ^^^ 128; let v3 := b3 ^^^ 128
    let dotU : Nat := u0 * v0 + u1 * v1 + u2 * v2 + u3 * v3
    let sumUV : Nat := u0 + u1 + u2 + u3 + v0 + v1 + v2 + v3
    u0 < 256 ∧ u1 < 256 ∧ u2 < 256 ∧ u3 < 256 ∧
    v0 < 256 ∧ v1 < 256 ∧ v2 < 256 ∧ v3 < 256 ∧
    dotU ≤ 260100 ∧
    (dotU : Int) - (sumUV : Int) * 128 + 65536 =
      signExtendByteU8 a0 * signExtendByteU8 b0 +
      signExtendByteU8 a1 * signExtendByteU8 b1 +
      signExtendByteU8 a2 * signExtendByteU8 b2 +
      signExtendByteU8 a3 * signExtendByteU8 b3 := by
  have hu0 := xor128_byte_props a0 ha0
  have hu1 := xor128_byte_props a1 ha1
  have hu2 := xor128_byte_props a2 ha2
  have hu3 := xor128_byte_props a3 ha3
  have hv0 := xor128_byte_props b0 hb0
  have hv1 := xor128_byte_props b1 hb1
  have hv2 := xor128_byte_props b2 hb2
  have hv3 := xor128_byte_props b3 hb3
  have hp0 : (a0 ^^^ 128) * (b0 ^^^ 128) ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  have hp1 : (a1 ^^^ 128) * (b1 ^^^ 128) ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  have hp2 : (a2 ^^^ 128) * (b2 ^^^ 128) ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  have hp3 : (a3 ^^^ 128) * (b3 ^^^ 128) ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  refine ⟨hu0.1, hu1.1, hu2.1, hu3.1, hv0.1, hv1.1, hv2.1, hv3.1, by omega, ?_⟩
  push_cast
  rw [hu0.2, hu1.2, hu2.2, hu3.2, hv0.2, hv1.2, hv2.2, hv3.2]
  grind

end BitLock.VulkanPortableRuntime

namespace BitLock

-- Re-export Module 9 (`VulkanPortableRuntime`) primary & supporting theorems
export VulkanPortableRuntime (
  vulkan_subgroup_reduce_agnostic_exact
  vulkan_coopmat_mnk_tiling_bijection
  vulkan_uvec2_emulated_i64_sticky_exact
  vulkan_opsdot_eq_vdot4_exact
  vulkan_umulextended_divmod_exact
  vulkan_reusable_cmdbuf_counter_reset_exact
  vulkan_sticky_i64_and_u128_merge_no_overflow_exact
  vulkan_fp16_two_window_csr_i64_exact
  vulkan_bf16_fp16_gidx_single_i64_mul_exact
  vulkan_gidx_8col_bounded_span_i64_sum_exact
  vulkan_nvfp4_swar_qb_ballot_skip_exact
  vulkan_gddr6_multislice_vs_packed_float_roofline_law
  vulkan_perm_k_dense_int4_unscaled_gidx_bounded_span_and_scale_exact
  vulkan_spec_const_dynamic_sizing_and_soa_exact
  core13_two_mul_swar_sdot2_exact_and_int8_counterexample
  core13_u24_bias_fold_sdot4_exact
  vulkan_subgroup_divides_workgroup
  twoLevelFinSum_eq_flat
  stickyTreeOfFin_spec
  twoLevelStickyMergeTree_spec
  reducePow2Tree_two_level_exact
  vulkan_coopmat_divides_v3lt
  uvec2_u64_bijection
  uvec2ToU64_toNat
  uvec2Add_eq_u64
  uvec2Sub_eq_u64
  uvec2Neg_eq_u64
  uvec2Shr_eq_u64
  uvec2Asr_eq_u64
  uvec2StickyShrU64_exact
  uvec2StickyShrI64_exact
  glslUmulExtended_spec
  vkGraphReplayPrefix_invariant
  natMsb_spec
  signed_i64_naive_merge_overflow_and_shHi0_counterexamples
  stickySignMagMergeCore_exact
  stickyAccI64Canonicalize_spec
  stickyAccI64MergeU64_spec
  stickySuperAccU128MergeStep_spec
  stickyShr_mul_two_pow
  stickyShrNat_mul_two_pow
  stickyAccI64Canonical_eq_of_dyadic_eq
  stickyAccI64Canonicalize_eq_of_dyadic_eq
  fp16TwoWinStep_bounds_and_scaled_eq
  fp16TwoWinFinalize_spec
  unpackBf16Fp16ToDyadicSig11_spec
  rat10fsMax_lt_of_lt_of_lt
  gidxBoundedSpanSumAt_mul_scale_exact
  vulkan_spec_const_dynamic_wg_and_k_split_invariance_exact
)

end BitLock
