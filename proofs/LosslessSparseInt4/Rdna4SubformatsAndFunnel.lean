/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.Rdna4SubformatsAndFunnel
  ==========================================
  Pure `Init`-only Lean `4.35.0` formalization certifying RDNA 4 (`gfx1201`) `8`/`12`-octave direct
  Matrix-Core subformats (`subfmt 22..25` and `subfmt 19`) and the `ExactFunnel` `subfmt 7`
  variable-width residual container (`u8` `blk_len_m1`), physical-tail `Plane-B`, and `Pass-3`
  exact integer products:

    1. **`eight_octave_de3_tile_bijection_and_byte_bounds` (`subfmt 22..25`):**
       Certifies the `8`-octave `3`-bit exponent-delta (`de3`) direct Wave32 Matrix-Core
       formats across `BF16` (`subfmt 22`, `1,424 < 2,048 B`), `FP16` (`subfmt 23`,
       `1,808 < 2,048 B`), `FP32` (`subfmt 24`, `3,472 < 4,096 B`), and `FP8 E4M3` (`subfmt 25`,
       `912 < 1,024 B`): exact byte budgets derived from swizzled `(va, aux, EXP8_16)` slice
       layouts and compact outlier strip caps (`24, 26, 28, 24` words), disjointness of the
       `+0.0` sentinel `(sign = 0, mant = 0, de3 = 7)` against `-0.0`, nonzero `de3 = 7` normals,
       and `NAT_CSR`-routed `+2^(eTop - 7)`, hardware SWAR guard-bit exponent arithmetic, slice
       packing bijections, and full bit-exact encode/decode round-trip.

    2. **`fp16_twelve_octave_code14_bijection_exact` (`subfmt 19` / `subfmt 16 weight_slice_count=7`):**
       Certifies runtime promotion of `FP16` `7`-slice dyadic tiles (`subfmt 16 -> 19`),
       `1,984 < 2,048 B` tile size, `code14 = (edp1 <<< 10) ||| m10` split/pack bijection across
       `lo8`, `nib4`, `cr2`, `sgn1`, `100%` bit-exact reconstruction across `+0.0` and `12` normal
       octaves, `clz32`-normalized `FP16` subnormals under `2^10` pre-scaling (`1 <= eTop <= 12`
       keeping all exponents strictly normal `1..30`), direct `3`-limb dyadic integer
       equivalence, and `F32_16` vs `EXP8_16` scale-exponent decoding with the `BF16`-only
       post-scale guard.

    3. **`funnel_int8_clz_variable_residual_and_u8_block_tail_exact` (`ExactFunnel subfmt 7 + Plane-B`):**
       Certifies across `BF16` (`P = 7, W = 16`), `FP16` (`P = 10, W = 16`), and `FP32`
       (`P = 23, W = 32`) that `m = 31 - clz32(|q8|) in {0..6}` uniquely determines variable
       residual mantissa width `lo_b = P - m` with `100%` collision-free encode/decode bijection;
       proves per-`blk64` width sum `64 <= sum(bw_j) <= 2048` yields `8 <= ceil(sum(bw_j) / 8) <= 256`
       so `(bit_bytes - 1)` fits bijectively in `u8` (`7..255`), cutting per-`blk64` metadata from
       `8 B/blk64` (`u32` offset + `u32` sub16 header) down to `1 B/blk64` (`7 B/blk64` saved);
       proves physical-tail `Plane-B` `[b_off .. total_len)` preserves `100%` of VRAM metadata
       planes (`Directory`, `Plane-A`, `RowEnvelope`, `W_SUM`, `PLANE_ID_GPU_EXEC_META`) inside
       `[0 .. b_off)` with `0` device-to-host copies; and proves `Pass-3` exact integer products
       `|p_w * p_x| < 2^48 < 2^62` (`24`-bit weight * `BFP24` activation) execute without overflow
       or intermediate rounding in `BitVec 64` (`i64`) before `StickyAccI64` / `StickySuperAccI128`.

    4. **`funnel_multidtype_plane_a_and_fp64_plane_b_exact` (`Phase V.58` Multi-Dtype `Plane-A` & `FP64` `Plane-B`):**
       Extends `FunnelFloatFormat` (`ValidGen`: `7 <= pBits`, `wRaw <= 64`) to cover `{BF16, FP16, FP32, FP64}`;
       certifies the generalized `Plane-A` + variable-width `Plane-B` full-domain bijection parameterized
       by `maxM in {2, 6}` (`4`-bit `INT4` `maxM = 2` with `1 <= |q_a| <= 7` and `8`-bit `INT8` `maxM = 6`
       with `1 <= |q_a| <= 127`) under unified `8`-bit scale exponent bias `141` (`e_top = (mx_exp - bias) + (141 - maxM)`),
       proving `lo_b = pBits - (31 - clz32(|q_a|)) >= 1` and `bw = wRaw` on `q_a = 0`; proves on `FP64`
       (`wRaw = 64, pBits = 52, maxM <= 6`) that `46 <= bw_j <= 64`, `2944 <= sum64Widths bw <= 4096`, and
       `368 <= funnelPlaneBBlockBytes bw <= 512`, so `funnelPlaneBFp64BiasedByte bw = funnelPlaneBBlockBytes bw - 257` lies in
       `111..255` (`< 256`) and recovers `funnelPlaneBBlockBytes bw` bijectively in `u8`; and proves `FP64`
       `Pass-3` `StickySuperAccI128` product bounds (`|p_w| < 2^53`, `|p_x| < 2^53 -> |p_w * p_x| < 2^106 < 2^126`)
       in exact unsigned `64 x 64 -> 128` limb arithmetic + sign-magnitude merge with zero intermediate rounding.

  Used by:
    - `LosslessSparseInt4` verification suite (`Phase 6.05` Part 2 gate before `Phase 6.1` / `6.3`).
    - Certifies `engine/src/codec/{swizzled_matrix_tiles, exact_funnel_planes, gpu_execution_metadata, descriptor_types}.rs`,
      `engine/src/runtime/plan_binder.rs`,
      `gpu_amd/rdna4/common/vop3p_float_unpack.hpp`, and
      `gpu_amd/rdna4/funnel/{funnel_pass1_vdot_wmma, funnel_pass3_exact}.hpp`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel
import LosslessSparseInt4.DirectMatrixCoreAndSuperacc

namespace LosslessSparseInt4.Rdna4SubformatsAndFunnel

/-! ## 1. Foundational Bit-Field Split & `clz32` Helpers -/

/-- Exact `clz32` evaluation from a dyadic power range `[2^k, 2^(k+1))` (`0 <= k <= 31`). -/
theorem clz32_of_two_pow_range (k n : Nat) (hLo : 2 ^ k ≤ n) (hHi : n < 2 ^ (k + 1))
    (_hk : k ≤ 31) :
    clz32 (BitVec.ofNat 32 n) = 31 - k := by
  have hPowLe : 2 ^ (k + 1) ≤ 2 ^ 32 := Nat.pow_le_pow_right (by omega) (by omega)
  have hLt32 : n < 2 ^ 32 := Nat.lt_of_lt_of_le hHi hPowLe
  have hBitLen : bitLen n = k + 1 := bitLen_eq_of_two_pow_range k n hLo hHi
  unfold clz32
  simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hLt32, hBitLen]

/-- Bijective decomposition and recomposition of two packed unsigned bit-fields `(hi, lo)`. -/
theorem packTwoFields_bijection (hiBits loBits : Nat) :
    (∀ hi lo : Nat, hi < 2 ^ hiBits → lo < 2 ^ loBits →
      let packed := (hi <<< loBits) ||| lo
      packed = hi * 2 ^ loBits + lo ∧
      packed < 2 ^ (hiBits + loBits) ∧
      ((packed >>> loBits) &&& (2 ^ hiBits - 1)) = hi ∧
      (packed &&& (2 ^ loBits - 1)) = lo) ∧
    (∀ x : Nat, x < 2 ^ (hiBits + loBits) →
      let hi := (x >>> loBits) &&& (2 ^ hiBits - 1)
      let lo := x &&& (2 ^ loBits - 1)
      hi < 2 ^ hiBits ∧ lo < 2 ^ loBits ∧ ((hi <<< loBits) ||| lo) = x) := by
  constructor
  · intro hi lo hHi hLo
    have hPack : (hi <<< loBits) ||| lo = hi * 2 ^ loBits + lo :=
      shiftLeft_or_eq_mul_add hi lo loBits hLo
    have hPosLo : 0 < 2 ^ loBits := Nat.two_pow_pos loBits
    have hLtSumMul : hi * 2 ^ loBits + lo < 2 ^ (hiBits + loBits) := by
      have hStep : (hi + 1) * 2 ^ loBits ≤ 2 ^ hiBits * 2 ^ loBits :=
        Nat.mul_le_mul_right (2 ^ loBits) (by omega)
      rw [Nat.add_mul, Nat.one_mul, ← Nat.pow_add] at hStep
      omega
    have hLtSum : (hi <<< loBits) ||| lo < 2 ^ (hiBits + loBits) := by
      rw [hPack]; exact hLtSumMul
    have hDiv : (hi * 2 ^ loBits + lo) / 2 ^ loBits = hi := by
      rw [Nat.mul_comm hi (2 ^ loBits), Nat.mul_add_div hPosLo, Nat.div_eq_of_lt hLo, Nat.add_zero]
    have hMod : (hi * 2 ^ loBits + lo) % 2 ^ loBits = lo := by
      rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hLo]
    refine ⟨hPack, hLtSum, ?_, ?_⟩
    · rw [hPack, Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod, hDiv,
          Nat.mod_eq_of_lt hHi]
    · rw [hPack, Nat.and_two_pow_sub_one_eq_mod, hMod]
  · intro x hx
    have hPosLo : 0 < 2 ^ loBits := Nat.two_pow_pos loBits
    have hLoMod : x &&& (2 ^ loBits - 1) = x % 2 ^ loBits :=
      Nat.and_two_pow_sub_one_eq_mod x loBits
    have hDivLt : x / 2 ^ loBits < 2 ^ hiBits := by
      rw [Nat.pow_add, Nat.mul_comm (2 ^ hiBits) (2 ^ loBits)] at hx
      exact Nat.div_lt_of_lt_mul hx
    have hHiDiv : (x >>> loBits) &&& (2 ^ hiBits - 1) = x / 2 ^ loBits := by
      rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
          Nat.mod_eq_of_lt hDivLt]
    have hLoLt : x % 2 ^ loBits < 2 ^ loBits := Nat.mod_lt x hPosLo
    refine ⟨by rw [hHiDiv]; exact hDivLt, by rw [hLoMod]; exact hLoLt, ?_⟩
    rw [hHiDiv, hLoMod, shiftLeft_or_eq_mul_add _ _ loBits hLoLt,
        Nat.mul_comm (x / 2 ^ loBits) (2 ^ loBits), Nat.div_add_mod]

/-! ## 2. `8`-Octave Direct Matrix-Core Subformats (`subfmt 22..25`) -/

/-- Specification of one `[16 x 64]` Wave32 `8`-octave `de3` direct Matrix-Core format
    (`BF16` `subfmt 22`, `FP16` `subfmt 23`, `FP32` `subfmt 24`, `FP8 E4M3` `subfmt 25`). -/
structure EightOctaveTileFormat where
  subfmt          : Nat
  eBits           : Nat
  pBits           : Nat
  maxNormalExp    : Nat
  allowMaxExp     : Bool
  vaSliceCount    : Nat
  auxStride64     : Nat
  compactWordCap  : Nat
  nativeElemBytes : Nat
  deriving DecidableEq, Repr

/-- `BF16` (`subfmt 22`): `5` `va` slices (`sm8` + `deLo2`) + `128 B` `deHi1` aux + `16 B` `EXP8_16`. -/
def eightOctaveBF16 : EightOctaveTileFormat :=
  { subfmt := 22, eBits := 8, pBits := 7, maxNormalExp := 254, allowMaxExp := false,
    vaSliceCount := 5, auxStride64 := 2, compactWordCap := 24, nativeElemBytes := 2 }

/-- `FP16` (`subfmt 23`): `7` `va` slices (`smHi8` + `nib4` + `deHi2`) + `0 B` aux + `16 B` `EXP8_16`. -/
def eightOctaveFP16 : EightOctaveTileFormat :=
  { subfmt := 23, eBits := 5, pBits := 10, maxNormalExp := 30, allowMaxExp := false,
    vaSliceCount := 7, auxStride64 := 0, compactWordCap := 26, nativeElemBytes := 2 }

/-- `FP32` (`subfmt 24`): `13` `va` slices (`smHi8` + `mMid8` + `mLo8` + `deLo2`) + `128 B` aux + `16 B` `EXP8_16`. -/
def eightOctaveFP32 : EightOctaveTileFormat :=
  { subfmt := 24, eBits := 8, pBits := 23, maxNormalExp := 254, allowMaxExp := false,
    vaSliceCount := 13, auxStride64 := 2, compactWordCap := 28, nativeElemBytes := 4 }

/-- `FP8 E4M3` (`subfmt 25`): `3` `va` slices (`sm4` + `deLo2`) + `128 B` `deHi1` aux + `16 B` `EXP8_16`. -/
def eightOctaveFP8E4M3 : EightOctaveTileFormat :=
  { subfmt := 25, eBits := 4, pBits := 3, maxNormalExp := 15, allowMaxExp := true,
    vaSliceCount := 3, auxStride64 := 2, compactWordCap := 24, nativeElemBytes := 1 }

/-- Well-formedness tying `maxNormalExp` to `(2^eBits - 1)` (`FP8 E4M3`) or `(2^eBits - 2)` (IEEE). -/
def EightOctaveTileFormat.Valid (fmt : EightOctaveTileFormat) : Prop :=
  2 ≤ fmt.eBits ∧ 1 ≤ fmt.pBits ∧
  fmt.maxNormalExp = (if fmt.allowMaxExp then 2 ^ fmt.eBits - 1 else 2 ^ fmt.eBits - 2)

theorem eight_octave_canonical_formats_valid :
    eightOctaveBF16.Valid ∧ eightOctaveFP16.Valid ∧
    eightOctaveFP32.Valid ∧ eightOctaveFP8E4M3.Valid := by
  simp [EightOctaveTileFormat.Valid, eightOctaveBF16, eightOctaveFP16,
        eightOctaveFP32, eightOctaveFP8E4M3]

/-- Number of elements in one `[16 x 64]` Wave32 Matrix-Core tile. -/
def wave32TileElems : Nat := 16 * 64

/-- Packed `va` vector bytes (`256 B` per `2`-bit/elem crumb-equivalent slice). -/
def eightOctaveVaBytes (fmt : EightOctaveTileFormat) : Nat :=
  fmt.vaSliceCount * 256

/-- Packed `aux` bytes (`64 B` per half-tile stride unit, `1` bit/elem across `1024` weights = `128 B`). -/
def eightOctaveAuxBytes (fmt : EightOctaveTileFormat) : Nat :=
  fmt.auxStride64 * 64

/-- Per-row `EXP8_16` scale payload size (`16` rows x `1 B`). -/
def exp8ScaleTableBytes : Nat := 16

/-- Base serialized byte size (`va + aux + EXP8_16` scales) of one `[16 x 64]` tile. -/
def eightOctaveBaseTileBytes (fmt : EightOctaveTileFormat) : Nat :=
  eightOctaveVaBytes fmt + eightOctaveAuxBytes fmt + exp8ScaleTableBytes

/-- Packed per-element bit width inside `(va, aux)` (`1` sign + `pBits` mantissa + `3` `de3`). -/
def eightOctaveElemBitWidth (fmt : EightOctaveTileFormat) : Nat :=
  1 + fmt.pBits + 3

/-- Exact serialized bytes including `4`-byte CSR count header + `compactWordCap` outlier `u32` words. -/
def eightOctaveCappedTileBytes (fmt : EightOctaveTileFormat) : Nat :=
  eightOctaveBaseTileBytes fmt + 4 + 4 * fmt.compactWordCap

/-- Uncompressed native byte footprint of one `[16 x 64]` tile. -/
def eightOctaveNativeTileBytes (fmt : EightOctaveTileFormat) : Nat :=
  wave32TileElems * fmt.nativeElemBytes

/-- Machine-checked derivation showing `va + aux` equals exact packed element bits across `1,024` weights
    and both base and outlier-capped tile byte sizes sit strictly below `nativeTileBytes`. -/
theorem eight_octave_tile_byte_bounds_exact :
    (eightOctaveVaBytes eightOctaveBF16 + eightOctaveAuxBytes eightOctaveBF16 =
        (wave32TileElems * eightOctaveElemBitWidth eightOctaveBF16) / 8 ∧
      eightOctaveBaseTileBytes eightOctaveBF16 = 1424 ∧
      eightOctaveCappedTileBytes eightOctaveBF16 = 1524 ∧
      eightOctaveNativeTileBytes eightOctaveBF16 = 2048 ∧
      eightOctaveBaseTileBytes eightOctaveBF16 < eightOctaveNativeTileBytes eightOctaveBF16 ∧
      eightOctaveCappedTileBytes eightOctaveBF16 < eightOctaveNativeTileBytes eightOctaveBF16) ∧
    (eightOctaveVaBytes eightOctaveFP16 + eightOctaveAuxBytes eightOctaveFP16 =
        (wave32TileElems * eightOctaveElemBitWidth eightOctaveFP16) / 8 ∧
      eightOctaveBaseTileBytes eightOctaveFP16 = 1808 ∧
      eightOctaveCappedTileBytes eightOctaveFP16 = 1916 ∧
      eightOctaveNativeTileBytes eightOctaveFP16 = 2048 ∧
      eightOctaveBaseTileBytes eightOctaveFP16 < eightOctaveNativeTileBytes eightOctaveFP16 ∧
      eightOctaveCappedTileBytes eightOctaveFP16 < eightOctaveNativeTileBytes eightOctaveFP16) ∧
    (eightOctaveVaBytes eightOctaveFP32 + eightOctaveAuxBytes eightOctaveFP32 =
        (wave32TileElems * eightOctaveElemBitWidth eightOctaveFP32) / 8 ∧
      eightOctaveBaseTileBytes eightOctaveFP32 = 3472 ∧
      eightOctaveCappedTileBytes eightOctaveFP32 = 3588 ∧
      eightOctaveNativeTileBytes eightOctaveFP32 = 4096 ∧
      eightOctaveBaseTileBytes eightOctaveFP32 < eightOctaveNativeTileBytes eightOctaveFP32 ∧
      eightOctaveCappedTileBytes eightOctaveFP32 < eightOctaveNativeTileBytes eightOctaveFP32) ∧
    (eightOctaveVaBytes eightOctaveFP8E4M3 + eightOctaveAuxBytes eightOctaveFP8E4M3 =
        (wave32TileElems * eightOctaveElemBitWidth eightOctaveFP8E4M3) / 8 ∧
      eightOctaveBaseTileBytes eightOctaveFP8E4M3 = 912 ∧
      eightOctaveCappedTileBytes eightOctaveFP8E4M3 = 1012 ∧
      eightOctaveNativeTileBytes eightOctaveFP8E4M3 = 1024 ∧
      eightOctaveBaseTileBytes eightOctaveFP8E4M3 < eightOctaveNativeTileBytes eightOctaveFP8E4M3 ∧
      eightOctaveCappedTileBytes eightOctaveFP8E4M3 < eightOctaveNativeTileBytes eightOctaveFP8E4M3) := by
  decide

/-- The `+0.0` sentinel tuple `(sign == 0 && mant == 0 && de3 == 7)` used across `subfmt 22..25`
    in both `swizzled_matrix_tiles.rs` (`octave8_delta_exp3_decode_raw`) and `vop3p_float_unpack.hpp`. -/
def isEightOctavePlusZeroSentinel (sign mant de3 : Nat) : Bool :=
  sign == 0 && mant == 0 && de3 == 7

/-- Negative zero (`sign = 1, exp = 0, mant = 0`) predicate (`(raw & mag_mask) == 0 && sign == 1`). -/
def isNegZeroRawForFormat (fmt : EightOctaveTileFormat) (raw : Nat) : Bool :=
  extractSign fmt.eBits fmt.pBits raw == 1 &&
  extractExp fmt.eBits fmt.pBits raw == 0 &&
  extractMan fmt.pBits raw == 0

/-- Reserved `+2^(eTop - 7)` corner (`sign = 0, mant = 0, exp <= eTop, eTop - exp = 7`) routed
    to `NAT_CSR` so `(sign = 0, mant = 0, de3 = 7)` remains uniquely reserved for `+0.0`. -/
def isReservedPosSeventhOctave (fmt : EightOctaveTileFormat) (eTop raw : Nat) : Bool :=
  let sign := extractSign fmt.eBits fmt.pBits raw
  let exp := extractExp fmt.eBits fmt.pBits raw
  let mant := extractMan fmt.pBits raw
  sign == 0 && mant == 0 && exp ≤ eTop && eTop - exp == 7

/-- Exact predicate characterizing finite elements encoded directly inside the `subfmt 22..25`
    swizzled `va`/`aux` tile (`+0.0` or non-reserved normal inside the `8`-octave window).
    Subnormals, `-0.0`, out-of-window normals, and `+2^(eTop - 7)` route to `NAT_CSR` / `tile_neg_zeros`. -/
def isInEightOctaveWindow (fmt : EightOctaveTileFormat) (eTop raw : Nat) : Bool :=
  if eTop == 0 then
    raw == 0
  else if raw == 0 then
    true
  else
    let exp := extractExp fmt.eBits fmt.pBits raw
    1 ≤ exp && exp ≤ eTop && eTop - exp ≤ 7 &&
    eTop ≤ fmt.maxNormalExp &&
    !isReservedPosSeventhOctave fmt eTop raw

/-- Exact `try_tile_octave8_delta_exp3` lane encoder returning `((sign, mant, de3), routedToOutlierOrNegZero)`.
    Notice `+0.0`, `-0.0`, and any outlier all store `(0, 0, 7)` in the swizzled lane, while
    nonzero `-0.0` and non-sentinel outliers flag `routed = true` for `tile_neg_zeros` / `NAT_CSR`. -/
def eightOctaveEncodeLane (fmt : EightOctaveTileFormat) (eTop raw : Nat) :
    (Nat × Nat × Nat) × Bool :=
  let sign := extractSign fmt.eBits fmt.pBits raw
  let exp := extractExp fmt.eBits fmt.pBits raw
  let mant := extractMan fmt.pBits raw
  if raw == 0 then
    ((0, 0, 7), false)
  else if eTop == 0 || isNegZeroRawForFormat fmt raw then
    ((0, 0, 7), true)
  else if 1 ≤ exp && exp ≤ eTop && eTop - exp ≤ 7 &&
      eTop ≤ fmt.maxNormalExp && !isReservedPosSeventhOctave fmt eTop raw then
    ((sign, mant, eTop - exp), false)
  else
    ((0, 0, 7), true)

/-- Exact `octave8_delta_exp3_decode_raw` (`swizzled_matrix_tiles.rs:2625-2656`) reconstructing raw IEEE
    float bits from `(eTop, sign, mant, de3)`. -/
def eightOctaveDecodeRaw (fmt : EightOctaveTileFormat) (eTop sign mant de3 : Nat) : Option Nat :=
  if eTop == 0 || de3 > 7 then
    some 0
  else if sign == 0 && mant == 0 && de3 == 7 then
    some 0
  else if de3 ≥ eTop then
    none
  else
    let exp := eTop - de3
    let maxExp := 2 ^ fmt.eBits - 1
    if !fmt.allowMaxExp && exp ≥ maxExp then
      none
    else
      some (packFloatBits fmt.eBits fmt.pBits (sign &&& 1) exp mant)

/-- Exact `octave8_delta_exp3_decode_dyadic_int` (`swizzled_matrix_tiles.rs:2661-2673`) reconstructing the
    signed `(-1)^sign * ((1 << pBits) | mant) << (7 - de3)` integer (`0` on sentinel/zero row). -/
def eightOctaveDecodeDyadicInt (fmt : EightOctaveTileFormat) (eTop sign mant de3 : Nat) : Int :=
  if eTop == 0 || de3 > 7 || (sign == 0 && mant == 0 && de3 == 7) then
    0
  else
    let mag : Nat := ((2 ^ fmt.pBits + mant) * 2 ^ (7 - de3))
    if sign &&& 1 ≠ 0 then -(mag : Int) else (mag : Int)

/-- `FP32` `outlier_word_cost` (`swizzled_matrix_tiles.rs:2796-2811`): elements whose `sig24` has
    zero low `12` bits (`sig24 &&& 0xFFF = 0`) pack in `1` `20`-bit outlier word; all other finite
    normals with `exp >= 12` pack in `2` words (`hi + lo`). -/
def fp32OutlierWordCost (raw32 : Nat) : Option Nat :=
  let ef := (raw32 >>> 23) &&& 0xFF
  let frac23 := raw32 &&& 0x7FFFFF
  if ef == 255 || (ef == 0 && frac23 ≠ 0) then
    none
  else
    let sig24 := (1 <<< 23) ||| frac23
    if (sig24 &&& 0xFFF) ≠ 0 then
      if ef < 12 then none else some 2
    else
      some 1

/-- Slice pack/unpack helpers for `BF16` (`subfmt 22`) and `FP8 E4M3` (`subfmt 25`) where
    `sm = (sign <<< pBits) ||| mant`, `deLo2 = de3 &&& 3`, `deHi1 = (de3 >>> 2) &&& 1`. -/
def packEightOctaveSmDeSplit (pBits sign mant de3 : Nat) : Nat × Nat × Nat :=
  ((sign <<< pBits) ||| mant, de3 &&& 3, (de3 >>> 2) &&& 1)

def unpackEightOctaveSmDeSplit (pBits sm deLo2 deHi1 : Nat) : Nat × Nat × Nat :=
  ((sm >>> pBits) &&& 1, sm &&& (2 ^ pBits - 1), (deHi1 <<< 2) ||| deLo2)

/-- Slice pack/unpack helpers for `FP16` (`subfmt 23`: `smHi8`, `nib4`, `deHi2`). -/
def packEightOctaveFp16Slices (sign mant de3 : Nat) : Nat × Nat × Nat :=
  ((sign <<< 7) ||| (mant >>> 3), (mant &&& 7) ||| ((de3 &&& 1) <<< 3), (de3 >>> 1) &&& 3)

def unpackEightOctaveFp16Slices (smHi8 nib4 deHi2 : Nat) : Nat × Nat × Nat :=
  let sign := smHi8 >>> 7
  let mant := ((smHi8 &&& 0x7F) <<< 3) ||| (nib4 &&& 7)
  let de3 := ((deHi2 &&& 3) <<< 1) ||| ((nib4 >>> 3) &&& 1)
  (sign, mant, de3)

/-- Slice pack/unpack helpers for `FP32` (`subfmt 24`: `smHi8`, `mMid8`, `mLo8`, `deLo2`, `deHi1`). -/
def packEightOctaveFp32Slices (sign mant de3 : Nat) : Nat × Nat × Nat × Nat × Nat :=
  ((sign <<< 7) ||| (mant >>> 16), (mant >>> 8) &&& 0xFF, mant &&& 0xFF,
   de3 &&& 3, (de3 >>> 2) &&& 1)

def unpackEightOctaveFp32Slices (smHi8 mMid8 mLo8 deLo2 deHi1 : Nat) : Nat × Nat × Nat :=
  let sign := smHi8 >>> 7
  let mant := ((smHi8 &&& 0x7F) <<< 16) ||| (mMid8 <<< 8) ||| mLo8
  let de3 := ((deHi1 &&& 1) <<< 2) ||| (deLo2 &&& 3)
  (sign, mant, de3)

theorem packEightOctaveSmDeSplit_bijection (pBits sign mant de3 : Nat)
    (hs : sign < 2) (hm : mant < 2 ^ pBits) (hd : de3 < 8) :
    let (sm, deLo2, deHi1) := packEightOctaveSmDeSplit pBits sign mant de3
    sm < 2 ^ (1 + pBits) ∧ deLo2 < 4 ∧ deHi1 < 2 ∧
    unpackEightOctaveSmDeSplit pBits sm deLo2 deHi1 = (sign, mant, de3) := by
  have hSm := (packTwoFields_bijection 1 pBits).1 sign mant hs hm
  have hDeRound := (packTwoFields_bijection 1 2).2 de3 hd
  have hMod : ((((de3 >>> 2) &&& 1) <<< 2) ||| (de3 &&& 3)) = de3 := hDeRound.2.2
  have hLoLt : de3 &&& 3 < 4 := by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    omega
  have hHiLt : (de3 >>> 2) &&& 1 < 2 := by
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    omega
  refine ⟨hSm.2.1, hLoLt, hHiLt, ?_⟩
  unfold unpackEightOctaveSmDeSplit
  simp only [hSm.2.2.1, hSm.2.2.2, hMod]

theorem packEightOctaveFp16Slices_bijection (sign mant de3 : Nat)
    (hs : sign < 2) (hm : mant < 1024) (hd : de3 < 8) :
    let (smHi8, nib4, deHi2) := packEightOctaveFp16Slices sign mant de3
    smHi8 < 256 ∧ nib4 < 16 ∧ deHi2 < 4 ∧
    unpackEightOctaveFp16Slices smHi8 nib4 deHi2 = (sign, mant, de3) := by
  have hmSplit := (packTwoFields_bijection 7 3).2 mant hm
  let mHi7 := (mant >>> 3) &&& 0x7F
  let mantLo3 := mant &&& 7
  have hmHiLt : mHi7 < 128 := hmSplit.1
  have hmLoLt : mantLo3 < 8 := hmSplit.2.1
  have hmHiEq : mant >>> 3 = mHi7 := by
    simp only [mHi7]
    rw [show (0x7F : Nat) = 2 ^ 7 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
        Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt (by omega)]
  have hdeSplit := (packTwoFields_bijection 2 1).2 de3 hd
  have hSmHi := (packTwoFields_bijection 1 7).1 sign mHi7 hs hmHiLt
  have hNib := (packTwoFields_bijection 1 3).1 (de3 &&& 1) mantLo3
    (by rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega) hmLoLt
  have hDeHiLt : (de3 >>> 1) &&& 3 < 4 := by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    omega
  have hDeHiAnd : (((de3 >>> 1) &&& 3) &&& 3) = (de3 >>> 1) &&& 3 := by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hDeHiLt]
  have hSmOr : (sign <<< 7) ||| (mant >>> 3) = sign * 128 + (mant >>> 3) := by
    rw [hmHiEq]
    exact hSmHi.1
  have hNibOr : (mant &&& 7) ||| ((de3 &&& 1) <<< 3) = ((de3 &&& 1) <<< 3) ||| mantLo3 :=
    Nat.or_comm _ _
  have hSmHiLt : (sign <<< 7) ||| (mant >>> 3) < 256 := by
    rw [hmHiEq]
    exact hSmHi.2.1
  have hNibLt : (mant &&& 7) ||| ((de3 &&& 1) <<< 3) < 16 := by
    rw [hNibOr]
    exact hNib.2.1
  refine ⟨hSmHiLt, hNibLt, hDeHiLt, ?_⟩
  unfold unpackEightOctaveFp16Slices
  dsimp only
  rw [hNibOr, hSmOr, hNib.1]
  have hSgnBack : (sign * 128 + (mant >>> 3)) >>> 7 = sign := by
    rw [Nat.shiftRight_eq_div_pow, Nat.mul_comm sign 128, Nat.mul_add_div (by decide),
        Nat.div_eq_of_lt (by rw [hmHiEq]; exact hmHiLt), Nat.add_zero]
  have hmHiBack : (sign * 128 + (mant >>> 3)) &&& 0x7F = mant >>> 3 := by
    rw [show (0x7F : Nat) = 2 ^ 7 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
        Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (by rw [hmHiEq]; exact hmHiLt)]
  have hmLoBack : ((de3 &&& 1) * 8 + mantLo3) &&& 7 = mantLo3 := by
    rw [show (7 : Nat) = 2 ^ 3 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
        Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hmLoLt]
  have hDeLoBack : (((de3 &&& 1) * 8 + mantLo3) >>> 3) &&& 1 = de3 &&& 1 := by
    rw [Nat.shiftRight_eq_div_pow, Nat.mul_comm (de3 &&& 1) 8, Nat.mul_add_div (by decide),
        Nat.div_eq_of_lt hmLoLt, Nat.add_zero]
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
        Nat.mod_eq_of_lt (by rw [Nat.and_two_pow_sub_one_eq_mod]; omega)]
  have hmRec : (mHi7 <<< 3) ||| mantLo3 = mant := hmSplit.2.2
  have hDeRec : (((de3 >>> 1) &&& 3) <<< 1) ||| (de3 &&& 1) = de3 := hdeSplit.2.2
  rw [hSgnBack, hmHiBack, hmLoBack, hDeLoBack, hDeHiAnd, hmHiEq, hmRec, hDeRec]

theorem packEightOctaveFp32Slices_bijection (sign mant de3 : Nat)
    (hs : sign < 2) (hm : mant < 8388608) (hd : de3 < 8) :
    let (smHi8, mMid8, mLo8, deLo2, deHi1) := packEightOctaveFp32Slices sign mant de3
    smHi8 < 256 ∧ mMid8 < 256 ∧ mLo8 < 256 ∧ deLo2 < 4 ∧ deHi1 < 2 ∧
    unpackEightOctaveFp32Slices smHi8 mMid8 mLo8 deLo2 deHi1 = (sign, mant, de3) := by
  have hHiSplit := (packTwoFields_bijection 7 16).2 mant hm
  have hMidLoSplit := (packTwoFields_bijection 8 8).2 (mant &&& 65535) (by
    rw [show (65535 : Nat) = 2 ^ 16 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    omega)
  have hmHiEq : mant >>> 16 = (mant >>> 16) &&& 0x7F := by
    rw [show (0x7F : Nat) = 2 ^ 7 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
        Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt (by omega)]
  have hMidEq : (mant >>> 8) &&& 0xFF = ((mant &&& 65535) >>> 8) &&& 255 := by
    change (mant >>> 8) &&& (2 ^ 8 - 1) = ((mant &&& (2 ^ 16 - 1)) >>> 8) &&& (2 ^ 8 - 1)
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
        Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
    omega
  have hLoEq : mant &&& 0xFF = (mant &&& 65535) &&& 255 := by
    change mant &&& (2 ^ 8 - 1) = (mant &&& (2 ^ 16 - 1)) &&& (2 ^ 8 - 1)
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
        Nat.and_two_pow_sub_one_eq_mod]
    omega
  have hSm := (packTwoFields_bijection 1 7).1 sign (mant >>> 16) hs (by rw [hmHiEq]; exact hHiSplit.1)
  have hMidLt : (mant >>> 8) &&& 0xFF < 256 := by
    rw [show (0xFF : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  have hLoLt : mant &&& 0xFF < 256 := by
    rw [show (0xFF : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  have hDeLoLt : de3 &&& 3 < 4 := by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  have hDeHiLt : (de3 >>> 2) &&& 1 < 2 := by
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  refine ⟨hSm.2.1, hMidLt, hLoLt, hDeLoLt, hDeHiLt, ?_⟩
  unfold unpackEightOctaveFp32Slices
  dsimp only
  have hSgnBack : ((sign <<< 7) ||| (mant >>> 16)) >>> 7 = sign := by
    rw [hSm.1, Nat.shiftRight_eq_div_pow, Nat.mul_comm sign 128, Nat.mul_add_div (by decide),
        Nat.div_eq_of_lt (by rw [hmHiEq]; exact hHiSplit.1), Nat.add_zero]
  have hmHiBack : ((sign <<< 7) ||| (mant >>> 16)) &&& 0x7F = (mant >>> 16) &&& 0x7F := by
    rw [hSm.1, ← hmHiEq, show (0x7F : Nat) = 2 ^ 7 - 1 from rfl,
        Nat.and_two_pow_sub_one_eq_mod, Nat.mul_add_mod_self_right,
        Nat.mod_eq_of_lt (by rw [hmHiEq]; exact hHiSplit.1)]
  have hMidLoOr : (((mant >>> 8) &&& 0xFF) <<< 8) ||| (mant &&& 0xFF) = mant &&& 65535 := by
    rw [hMidEq, hLoEq]
    exact hMidLoSplit.2.2
  have hMantAssoc :
      (((mant >>> 16) &&& 0x7F) <<< 16) ||| (((mant >>> 8) &&& 0xFF) <<< 8) ||| (mant &&& 0xFF) =
        mant := by
    have hAssoc :
        (((mant >>> 16) &&& 0x7F) <<< 16) ||| (((mant >>> 8) &&& 0xFF) <<< 8) ||| (mant &&& 0xFF) =
        (((mant >>> 16) &&& 0x7F) <<< 16) ||| ((((mant >>> 8) &&& 0xFF) <<< 8) ||| (mant &&& 0xFF)) := by
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_assoc]
    rw [hAssoc, hMidLoOr]
    exact hHiSplit.2.2
  have hDeLoMod : (de3 &&& 3) &&& 3 = de3 &&& 3 := by
    rw [show (3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hDeLoLt]
  have hDeHiMod : ((de3 >>> 2) &&& 1) &&& 1 = (de3 >>> 2) &&& 1 := by
    rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hDeHiLt]
  have hDeRec := (packTwoFields_bijection 1 2).2 de3 hd
  rw [hSgnBack, hmHiBack, hMantAssoc, hDeLoMod, hDeHiMod, hDeRec.2.2]

/-- Hardware SWAR guard-bit exponent identities verified in `vop3p_float_unpack.hpp`:
    `((eTop ||| 0x100) - de3) &&& 0xFF = eTop - de3` (`BF16` `line 75`) and
    `((eTop ||| 0x40) - de3) &&& 0x1F = eTop - de3` (`FP16` `line 224`). -/
theorem eight_octave_swar_guard_exp_exact :
    (∀ eTop de3 : Nat, de3 < eTop → eTop ≤ 254 →
      (((eTop ||| 256) - de3) &&& 255) = eTop - de3) ∧
    (∀ eTop de3 : Nat, de3 < eTop → eTop ≤ 30 →
      (((eTop ||| 64) - de3) &&& 31) = eTop - de3) := by
  constructor
  · intro eTop de3 hLt hMax
    have hOr : eTop ||| 256 = 256 + eTop := by
      have hAdd := shiftLeft_or_eq_mul_add 1 eTop 8 (by omega)
      rw [Nat.or_comm, show (1 <<< 8 : Nat) = 256 from rfl] at hAdd
      omega
    rw [hOr, show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hDiff : 256 + eTop - de3 = 256 + (eTop - de3) := by omega
    rw [hDiff, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
  · intro eTop de3 hLt hMax
    have hOr : eTop ||| 64 = 64 + eTop := by
      have hAdd := shiftLeft_or_eq_mul_add 1 eTop 6 (by omega)
      rw [Nat.or_comm, show (1 <<< 6 : Nat) = 64 from rfl] at hAdd
      omega
    rw [hOr, show (31 : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
    have hDiff : 64 + eTop - de3 = 2 * 32 + (eTop - de3) := by omega
    rw [hDiff, show (2 ^ 5 : Nat) = 32 from by decide, Nat.mul_add_mod_self_right,
        Nat.mod_eq_of_lt (by omega)]

/-- Helper: extracting bit-fields of `0` yields `(0, 0, 0)`. -/
private theorem extract_zero_fields (eBits pBits : Nat) :
    extractSign eBits pBits 0 = 0 ∧ extractExp eBits pBits 0 = 0 ∧ extractMan pBits 0 = 0 := by
  simp [extractSign, extractExp, extractMan]

/-- **Exported Theorem 1 (`eight_octave_de3_tile_bijection_and_byte_bounds`, `subfmt 22..25`):**
    1. Exact tile byte budget derivation (`va + aux` bit-packing + `16 B` `EXP8_16` scales +
       `4 B` count + `4 * compactWordCap` outlier strip words `< nativeTileBytes`) for `BF16`
       (`1,424 < 2,048 B`), `FP16` (`1,808 < 2,048 B`), `FP32` (`3,472 < 4,096 B`), and
       `FP8 E4M3` (`912 < 1,024 B`).
    2. Complete sentinel disjointness (`isEightOctavePlusZeroSentinel 0 0 7` is never emitted by any
       nonzero in-window normal element, while `-0.0` and reserved `+2^(eTop - 7)` route out of
       the swizzled payload, and both negative `de3 = 7` `(1, eTop - 7, 0)` and nonzero-mantissa
       positive `de3 = 7` `(0, eTop - 7, m >= 1)` encode and decode bit-exactly).
    3. `100%` bit-exact encode/decode bijection across all in-window elements (both directions +
       injectivity) and exact dyadic integer scale identity `dyadicInt * 2^eTop = ±sig * 2^(exp + 7)`.
    4. Exact field-split bijections (`BF16`/`FP8`/`FP16`/`FP32`) and GPU SWAR guard-bit exponent
       identities. -/
theorem eight_octave_de3_tile_bijection_and_byte_bounds :
    (eightOctaveBF16.Valid ∧ eightOctaveFP16.Valid ∧
     eightOctaveFP32.Valid ∧ eightOctaveFP8E4M3.Valid) ∧
    ((eightOctaveBaseTileBytes eightOctaveBF16 = 1424 ∧ eightOctaveBaseTileBytes eightOctaveBF16 < 2048 ∧
      eightOctaveCappedTileBytes eightOctaveBF16 = 1524 ∧ eightOctaveCappedTileBytes eightOctaveBF16 < 2048) ∧
     (eightOctaveBaseTileBytes eightOctaveFP16 = 1808 ∧ eightOctaveBaseTileBytes eightOctaveFP16 < 2048 ∧
      eightOctaveCappedTileBytes eightOctaveFP16 = 1916 ∧ eightOctaveCappedTileBytes eightOctaveFP16 < 2048) ∧
     (eightOctaveBaseTileBytes eightOctaveFP32 = 3472 ∧ eightOctaveBaseTileBytes eightOctaveFP32 < 4096 ∧
      eightOctaveCappedTileBytes eightOctaveFP32 = 3588 ∧ eightOctaveCappedTileBytes eightOctaveFP32 < 4096) ∧
     (eightOctaveBaseTileBytes eightOctaveFP8E4M3 = 912 ∧ eightOctaveBaseTileBytes eightOctaveFP8E4M3 < 1024 ∧
      eightOctaveCappedTileBytes eightOctaveFP8E4M3 = 1012 ∧ eightOctaveCappedTileBytes eightOctaveFP8E4M3 < 1024)) ∧
    (∀ (fmt : EightOctaveTileFormat), fmt.Valid →
      ∀ (eTop raw : Nat), raw < 2 ^ (1 + fmt.eBits + fmt.pBits) →
      (isInEightOctaveWindow fmt eTop raw = true →
        let ((s, m, d), routed) := eightOctaveEncodeLane fmt eTop raw
        routed = false ∧
        d ≤ 7 ∧
        (raw ≠ 0 → isEightOctavePlusZeroSentinel s m d = false) ∧
        eightOctaveDecodeRaw fmt eTop s m d = some raw) ∧
      (isInEightOctaveWindow fmt eTop raw = false →
        let ((s, m, d), routed) := eightOctaveEncodeLane fmt eTop raw
        routed = true ∧ s = 0 ∧ m = 0 ∧ d = 7 ∧
        isEightOctavePlusZeroSentinel s m d = true ∧
        eightOctaveDecodeRaw fmt eTop s m d = some 0 ∧
        eightOctaveDecodeDyadicInt fmt eTop s m d = 0)) ∧
    (∀ (fmt : EightOctaveTileFormat), fmt.Valid →
      ∀ (eTop : Nat), 1 ≤ eTop → eTop ≤ fmt.maxNormalExp →
      let negZero := packFloatBits fmt.eBits fmt.pBits 1 0 0
      isNegZeroRawForFormat fmt negZero = true ∧
      eightOctaveEncodeLane fmt eTop negZero = ((0, 0, 7), true) ∧
      (eTop < 2 ^ fmt.eBits - 1 → 7 ≤ eTop →
        let negDe7 := packFloatBits fmt.eBits fmt.pBits 1 (eTop - 7) 0
        let posDe7Res := packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) 0
        (8 ≤ eTop →
          eightOctaveEncodeLane fmt eTop negDe7 = ((1, 0, 7), false) ∧
          isEightOctavePlusZeroSentinel 1 0 7 = false ∧
          eightOctaveDecodeRaw fmt eTop 1 0 7 = some negDe7 ∧
          eightOctaveEncodeLane fmt eTop posDe7Res = ((0, 0, 7), true)) ∧
        (∀ mant : Nat, 1 ≤ mant → mant < 2 ^ fmt.pBits → 8 ≤ eTop →
          let posDe7Nz := packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) mant
          eightOctaveEncodeLane fmt eTop posDe7Nz = ((0, mant, 7), false) ∧
          isEightOctavePlusZeroSentinel 0 mant 7 = false ∧
          eightOctaveDecodeRaw fmt eTop 0 mant 7 = some posDe7Nz))) ∧
    (∀ (fmt : EightOctaveTileFormat) (eTop sign mant de3 : Nat),
      1 ≤ eTop → eTop ≤ fmt.maxNormalExp →
      sign < 2 → mant < 2 ^ fmt.pBits → de3 ≤ 7 → de3 < eTop →
      (fmt.allowMaxExp = false → eTop - de3 < 2 ^ fmt.eBits - 1) →
      (fmt.allowMaxExp = true → eTop - de3 ≤ 2 ^ fmt.eBits - 1) →
      isEightOctavePlusZeroSentinel sign mant de3 = false →
      (∀ raw : Nat, eightOctaveDecodeRaw fmt eTop sign mant de3 = some raw →
        raw < 2 ^ (1 + fmt.eBits + fmt.pBits) ∧
        raw ≠ 0 ∧
        isInEightOctaveWindow fmt eTop raw = true ∧
        eightOctaveEncodeLane fmt eTop raw = ((sign, mant, de3), false) ∧
        (let absMag : Int := (((2 ^ fmt.pBits + mant) * 2 ^ (eTop - de3) * 2 ^ 7 : Nat) : Int);
         eightOctaveDecodeDyadicInt fmt eTop sign mant de3 * ((2 ^ eTop : Nat) : Int) =
           if sign ≠ 0 then -absMag else absMag))) ∧
    ((∀ eTop de3 : Nat, de3 < eTop → eTop ≤ 254 →
        (((eTop ||| 256) - de3) &&& 255) = eTop - de3) ∧
     (∀ eTop de3 : Nat, de3 < eTop → eTop ≤ 30 →
        (((eTop ||| 64) - de3) &&& 31) = eTop - de3)) := by
  have hBytes :
      (eightOctaveBaseTileBytes eightOctaveBF16 = 1424 ∧ eightOctaveBaseTileBytes eightOctaveBF16 < 2048 ∧
        eightOctaveCappedTileBytes eightOctaveBF16 = 1524 ∧ eightOctaveCappedTileBytes eightOctaveBF16 < 2048) ∧
      (eightOctaveBaseTileBytes eightOctaveFP16 = 1808 ∧ eightOctaveBaseTileBytes eightOctaveFP16 < 2048 ∧
        eightOctaveCappedTileBytes eightOctaveFP16 = 1916 ∧ eightOctaveCappedTileBytes eightOctaveFP16 < 2048) ∧
      (eightOctaveBaseTileBytes eightOctaveFP32 = 3472 ∧ eightOctaveBaseTileBytes eightOctaveFP32 < 4096 ∧
        eightOctaveCappedTileBytes eightOctaveFP32 = 3588 ∧ eightOctaveCappedTileBytes eightOctaveFP32 < 4096) ∧
      (eightOctaveBaseTileBytes eightOctaveFP8E4M3 = 912 ∧ eightOctaveBaseTileBytes eightOctaveFP8E4M3 < 1024 ∧
        eightOctaveCappedTileBytes eightOctaveFP8E4M3 = 1012 ∧ eightOctaveCappedTileBytes eightOctaveFP8E4M3 < 1024) := by
    have h := eight_octave_tile_byte_bounds_exact
    exact ⟨⟨h.1.2.1, by omega, h.1.2.2.1, by omega⟩,
           ⟨h.2.1.2.1, by omega, h.2.1.2.2.1, by omega⟩,
           ⟨h.2.2.1.2.1, by omega, h.2.2.1.2.2.1, by omega⟩,
           ⟨h.2.2.2.2.1, by omega, h.2.2.2.2.2.1, by omega⟩⟩
  refine ⟨eight_octave_canonical_formats_valid, hBytes, ?_, ?_, ?_, eight_octave_swar_guard_exp_exact⟩
  · -- Subgoal 2: Full-domain partition (`isInEightOctaveWindow` vs outlier/`-0.0`)
    intro fmt hValid eTop raw hRawLt
    rcases hValid with ⟨he2, hp1, hMaxNormal⟩
    have hBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw hRawLt
    have hsLt : extractSign fmt.eBits fmt.pBits raw < 2 := hBij.1
    have heLt : extractExp fmt.eBits fmt.pBits raw < 2 ^ fmt.eBits := hBij.2.1
    have hmLt : extractMan fmt.pBits raw < 2 ^ fmt.pBits := hBij.2.2.1
    have hPackBack := hBij.2.2.2
    constructor
    · intro hIn
      by_cases hZero : raw = 0
      · subst hZero
        simp [eightOctaveEncodeLane, isEightOctavePlusZeroSentinel, eightOctaveDecodeRaw]
      · have heTop0 : eTop ≠ 0 := by
          intro h0; subst h0; simp [isInEightOctaveWindow, hZero] at hIn
        unfold isInEightOctaveWindow at hIn
        simp only [heTop0, hZero, beq_iff_eq, ↓reduceIte,
          Bool.and_eq_true, decide_eq_true_eq] at hIn
        rcases hIn with ⟨⟨⟨⟨he1, heLe⟩, hDe7⟩, heMax⟩, hResFalse⟩
        have hNzFalse : isNegZeroRawForFormat fmt raw = false := by
          unfold isNegZeroRawForFormat
          have : extractExp fmt.eBits fmt.pBits raw ≠ 0 := by omega
          simp [this]
        have hEncEq :
            eightOctaveEncodeLane fmt eTop raw =
              ((extractSign fmt.eBits fmt.pBits raw,
                extractMan fmt.pBits raw,
                eTop - extractExp fmt.eBits fmt.pBits raw), false) := by
          unfold eightOctaveEncodeLane
          simp [hZero, heTop0, hNzFalse, he1, heLe, hDe7, heMax, hResFalse]
        rw [hEncEq]
        refine ⟨rfl, hDe7, ?_, ?_⟩
        · intro _
          have hNotRes : ¬ (extractSign fmt.eBits fmt.pBits raw = 0 ∧
              extractMan fmt.pBits raw = 0 ∧
              extractExp fmt.eBits fmt.pBits raw ≤ eTop ∧
              eTop - extractExp fmt.eBits fmt.pBits raw = 7) := by
            unfold isReservedPosSeventhOctave at hResFalse
            intro ⟨hS, hM, hLe, h7⟩
            simp [hS, hM, hLe, h7] at hResFalse
          unfold isEightOctavePlusZeroSentinel
          by_cases hS : extractSign fmt.eBits fmt.pBits raw = 0
          · by_cases hM : extractMan fmt.pBits raw = 0
            · have hNe7 : eTop - extractExp fmt.eBits fmt.pBits raw ≠ 7 := by
                intro h7; exact hNotRes ⟨hS, hM, heLe, h7⟩
              simp [hS, hM, hNe7]
            · simp [hS, hM]
          · simp [hS]
        · unfold eightOctaveDecodeRaw
          have hDeGtF : decide (eTop - extractExp fmt.eBits fmt.pBits raw > 7) = false :=
            decide_eq_false (by omega)
          have hDeLt : ¬ (eTop - extractExp fmt.eBits fmt.pBits raw ≥ eTop) := by omega
          have hNotSent :
              ¬ (extractSign fmt.eBits fmt.pBits raw = 0 ∧
                 extractMan fmt.pBits raw = 0 ∧
                 eTop - extractExp fmt.eBits fmt.pBits raw = 7) := by
            unfold isReservedPosSeventhOctave at hResFalse
            intro ⟨h1, h2, h3⟩
            simp [h1, h2, heLe, h3] at hResFalse
          have hExpBack : eTop - (eTop - extractExp fmt.eBits fmt.pBits raw) =
              extractExp fmt.eBits fmt.pBits raw := by omega
          have hSignAnd : (extractSign fmt.eBits fmt.pBits raw &&& 1) =
              extractSign fmt.eBits fmt.pBits raw := by
            rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
                Nat.mod_eq_of_lt hsLt]
          have heTopF : (eTop == 0) = false := beq_false_of_ne heTop0
          have hAllowCond : (!fmt.allowMaxExp && decide (extractExp fmt.eBits fmt.pBits raw ≥
              2 ^ fmt.eBits - 1)) = false := by
            cases hAllow : fmt.allowMaxExp
            · simp only [hAllow, Bool.false_eq_true, ↓reduceIte] at hMaxNormal
              have hNotGe : ¬ (extractExp fmt.eBits fmt.pBits raw ≥ 2 ^ fmt.eBits - 1) := by omega
              simp [hNotGe]
            · simp
          have hSentF : (extractSign fmt.eBits fmt.pBits raw == 0 &&
              extractMan fmt.pBits raw == 0 &&
              eTop - extractExp fmt.eBits fmt.pBits raw == 7) = false := by
            by_cases h1 : extractSign fmt.eBits fmt.pBits raw = 0
            · by_cases h2 : extractMan fmt.pBits raw = 0
              · have h3 : eTop - extractExp fmt.eBits fmt.pBits raw ≠ 7 := fun h => hNotSent ⟨h1, h2, h⟩
                simp [h1, h2, h3]
              · simp [h1, h2]
            · simp [h1]
          simp only [heTopF, hDeGtF, hSentF, hDeLt, Bool.or_self,
            Bool.false_eq_true, ↓reduceIte, hExpBack, hSignAnd, hPackBack]
          simp only [hAllowCond, Bool.false_eq_true, ↓reduceIte]
    · intro hOut
      by_cases hZero : raw = 0
      · subst hZero
        exfalso
        by_cases he0 : eTop = 0 <;> simp [isInEightOctaveWindow, he0] at hOut
      · have hEncOut : eightOctaveEncodeLane fmt eTop raw = ((0, 0, 7), true) := by
          unfold eightOctaveEncodeLane
          simp only [hZero, beq_iff_eq, ↓reduceIte]
          by_cases heTop0 : eTop = 0
          · simp [heTop0]
          · by_cases hNz : isNegZeroRawForFormat fmt raw = true
            · simp [hNz]
            · have hInFalse :
                  ¬ (1 ≤ extractExp fmt.eBits fmt.pBits raw ∧
                     extractExp fmt.eBits fmt.pBits raw ≤ eTop ∧
                     eTop - extractExp fmt.eBits fmt.pBits raw ≤ 7 ∧
                     eTop ≤ fmt.maxNormalExp ∧
                     isReservedPosSeventhOctave fmt eTop raw = false) := by
                intro hIn
                have hTrue : isInEightOctaveWindow fmt eTop raw = true := by
                  simp [isInEightOctaveWindow, heTop0, hZero, hIn]
                rw [hTrue] at hOut
                cases hOut
              simp [heTop0, hNz]
              intro h1 h2 h3 h4
              cases hR : isReservedPosSeventhOctave fmt eTop raw
              · exfalso; exact hInFalse ⟨h1, h2, by omega, h4, hR⟩
              · rfl
        rw [hEncOut]
        simp [isEightOctavePlusZeroSentinel, eightOctaveDecodeRaw, eightOctaveDecodeDyadicInt]
  · -- Subgoal 3: Negative zero vs negative `de3 = 7` vs reserved `+2^(eTop-7)` vs positive `de3 = 7` nonzero
    intro fmt hValid eTop hePos heMax
    rcases hValid with ⟨he2, hp1, _⟩
    have hEPos : 1 < 2 ^ fmt.eBits := by
      have := Nat.pow_le_pow_right (by omega : 1 ≤ 2) he2
      omega
    have hZeroExpLt : 0 < 2 ^ fmt.eBits := by omega
    have hZeroManLt : 0 < 2 ^ fmt.pBits := Nat.two_pow_pos fmt.pBits
    have hNzBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 1 0 0 (by decide) hZeroExpLt hZeroManLt
    refine ⟨?_, ?_, ?_⟩
    · unfold isNegZeroRawForFormat
      simp [hNzBij.2.1, hNzBij.2.2.1, hNzBij.2.2.2]
    · unfold eightOctaveEncodeLane
      have hNe0 : packFloatBits fmt.eBits fmt.pBits 1 0 0 ≠ 0 := by
        intro hEq
        have hS := hNzBij.2.1
        rw [hEq, (extract_zero_fields fmt.eBits fmt.pBits).1] at hS
        omega
      have hNz : isNegZeroRawForFormat fmt (packFloatBits fmt.eBits fmt.pBits 1 0 0) = true := by
        unfold isNegZeroRawForFormat
        simp [hNzBij.2.1, hNzBij.2.2.1, hNzBij.2.2.2]
      simp [hNe0, hNz]
    · intro hEtLt hGe7
      have hExpLt : eTop - 7 < 2 ^ fmt.eBits := by omega
      have hNegBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 1 (eTop - 7) 0
        (by decide) hExpLt hZeroManLt
      have hResBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 0 (eTop - 7) 0
        (by decide) hExpLt hZeroManLt
      refine ⟨?_, ?_⟩
      · intro hGe8
        have hExpGe1 : 1 ≤ eTop - 7 := by omega
        have hNegNe0 : packFloatBits fmt.eBits fmt.pBits 1 (eTop - 7) 0 ≠ 0 := by
          intro hEq
          have hS := hNegBij.2.1
          rw [hEq, (extract_zero_fields fmt.eBits fmt.pBits).1] at hS
          omega
        have hResNe0 : packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) 0 ≠ 0 := by
          intro hEq
          have hE := hResBij.2.2.1
          rw [hEq, (extract_zero_fields fmt.eBits fmt.pBits).2.1] at hE
          omega
        have hNegEnc : eightOctaveEncodeLane fmt eTop (packFloatBits fmt.eBits fmt.pBits 1 (eTop - 7) 0) =
            ((1, 0, 7), false) := by
          unfold eightOctaveEncodeLane isNegZeroRawForFormat isReservedPosSeventhOctave
          simp only [hNegBij.2.1, hNegBij.2.2.1, hNegBij.2.2.2, hNegNe0, beq_iff_eq, ↓reduceIte]
          have heTop0 : eTop ≠ 0 := by omega
          have heExp0 : ¬ (eTop - 7 = 0) := by omega
          have hSub7 : eTop - (eTop - 7) = 7 := by omega
          simp [heTop0, heExp0, hExpGe1, heMax, hSub7]
        have hResEnc : eightOctaveEncodeLane fmt eTop (packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) 0) =
            ((0, 0, 7), true) := by
          unfold eightOctaveEncodeLane isNegZeroRawForFormat isReservedPosSeventhOctave
          simp only [hResBij.2.1, hResBij.2.2.1, hResBij.2.2.2, hResNe0, beq_iff_eq, ↓reduceIte]
          have heTop0 : eTop ≠ 0 := by omega
          have hSub7 : eTop - (eTop - 7) = 7 := by omega
          simp [heTop0, hSub7]
        have hNegDec : eightOctaveDecodeRaw fmt eTop 1 0 7 =
            some (packFloatBits fmt.eBits fmt.pBits 1 (eTop - 7) 0) := by
          unfold eightOctaveDecodeRaw
          have heTop0 : eTop ≠ 0 := by omega
          have hDeGe : ¬ (7 ≥ eTop) := by omega
          have hAllowCond : (!fmt.allowMaxExp && decide (eTop - 7 ≥ 2 ^ fmt.eBits - 1)) = false := by
            cases fmt.allowMaxExp
            · have hNotGe : ¬ (eTop - 7 ≥ 2 ^ fmt.eBits - 1) := by omega
              simp [hNotGe]
            · simp
          dsimp only
          rw [hAllowCond]
          simp [heTop0, hDeGe]
        exact ⟨hNegEnc, by decide, hNegDec, hResEnc⟩
      · intro mant hm1 hmLt hGe8
        have hPosBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 0 (eTop - 7) mant
          (by decide) hExpLt hmLt
        have hPosNe0 : packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) mant ≠ 0 := by
          intro hEq
          have hM := hPosBij.2.2.2
          rw [hEq, (extract_zero_fields fmt.eBits fmt.pBits).2.2] at hM
          omega
        have hPosEnc : eightOctaveEncodeLane fmt eTop (packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) mant) =
            ((0, mant, 7), false) := by
          unfold eightOctaveEncodeLane isNegZeroRawForFormat isReservedPosSeventhOctave
          simp only [hPosBij.2.1, hPosBij.2.2.1, hPosBij.2.2.2, hPosNe0, beq_iff_eq, ↓reduceIte]
          have heTop0 : eTop ≠ 0 := by omega
          have hmNe0 : mant ≠ 0 := by omega
          have hSub7 : eTop - (eTop - 7) = 7 := by omega
          simp [heTop0, hmNe0, heMax, hSub7, (by omega : 1 ≤ eTop - 7), (by omega : eTop - 7 ≤ eTop)]
        have hSentFalse : isEightOctavePlusZeroSentinel 0 mant 7 = false := by
          unfold isEightOctavePlusZeroSentinel
          have hmNe0 : mant ≠ 0 := by omega
          simp [hmNe0]
        have hPosDec : eightOctaveDecodeRaw fmt eTop 0 mant 7 =
            some (packFloatBits fmt.eBits fmt.pBits 0 (eTop - 7) mant) := by
          unfold eightOctaveDecodeRaw
          have heTop0 : eTop ≠ 0 := by omega
          have hmNe0 : mant ≠ 0 := by omega
          have hDeGe : ¬ (7 ≥ eTop) := by omega
          have hAllowCond : (!fmt.allowMaxExp && decide (eTop - 7 ≥ 2 ^ fmt.eBits - 1)) = false := by
            cases fmt.allowMaxExp
            · have hNotGe : ¬ (eTop - 7 ≥ 2 ^ fmt.eBits - 1) := by omega
              simp [hNotGe]
            · simp
          dsimp only
          rw [hAllowCond]
          simp [heTop0, hmNe0, hDeGe]
        exact ⟨hPosEnc, hSentFalse, hPosDec⟩
  · -- Subgoal 4: Inverse round-trip & exact dyadic scaling
    intro fmt eTop sign mant de3 hePos heMax hsLt hmLt hdLe7 hdLt hAllowF hAllowT hNotSent raw hDec
    have heTop0 : eTop ≠ 0 := by omega
    have hNot7 : ¬ (de3 > 7) := by omega
    have hNotSentParts : ¬ (sign = 0 ∧ mant = 0 ∧ de3 = 7) := by
      unfold isEightOctavePlusZeroSentinel at hNotSent
      intro ⟨h1, h2, h3⟩
      simp [h1, h2, h3] at hNotSent
    have hNotDeGe : ¬ (de3 ≥ eTop) := by omega
    have hAllowFalse : (!fmt.allowMaxExp && decide (2 ^ fmt.eBits - 1 ≤ eTop - de3)) = false := by
      cases hA : fmt.allowMaxExp
      · simp only [Bool.not_false, Bool.true_and, decide_eq_false_iff_not, Nat.not_le]
        exact hAllowF hA
      · simp
    have hSignAnd : sign &&& 1 = sign := by
      rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
    have hExpLtPow : eTop - de3 < 2 ^ fmt.eBits := by
      cases hA : fmt.allowMaxExp
      · have h1 := hAllowF hA; omega
      · have h1 := hAllowT hA; omega
    have hRawEq : raw = packFloatBits fmt.eBits fmt.pBits sign (eTop - de3) mant := by
      unfold eightOctaveDecodeRaw at hDec
      simp only [beq_iff_eq, heTop0, hNot7, hNotDeGe, decide_false, ↓reduceIte,
        Bool.or_false] at hDec
      by_cases hSent : (sign == 0 && mant == 0 && de3 == 7) = true
      · exfalso
        simp only [Bool.and_eq_true, beq_iff_eq] at hSent
        exact hNotSentParts ⟨hSent.1.1, hSent.1.2, hSent.2⟩
      · simp only [hSent, hAllowFalse, Bool.false_eq_true, ↓reduceIte, hSignAnd,
          Option.some.injEq] at hDec
        exact hDec.symm
    subst hRawEq
    have hBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 sign (eTop - de3) mant
      hsLt hExpLtPow hmLt
    have hNe0 : packFloatBits fmt.eBits fmt.pBits sign (eTop - de3) mant ≠ 0 := by
      intro hEq
      have hE := hBij.2.2.1
      rw [hEq, (extract_zero_fields fmt.eBits fmt.pBits).2.1] at hE
      omega
    have hInWin : isInEightOctaveWindow fmt eTop (packFloatBits fmt.eBits fmt.pBits sign (eTop - de3) mant) = true := by
      unfold isInEightOctaveWindow isReservedPosSeventhOctave
      simp only [heTop0, hNe0, beq_iff_eq, ↓reduceIte, hBij.2.1, hBij.2.2.1, hBij.2.2.2,
        Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true']
      refine ⟨⟨⟨⟨by omega, by omega⟩, by omega⟩, heMax⟩, ?_⟩
      by_cases hS0 : sign = 0 <;> by_cases hM0 : mant = 0 <;> by_cases hDe7 : eTop - (eTop - de3) = 7 <;>
        simp [hS0, hM0, hDe7]
      exfalso; exact hNotSentParts ⟨hS0, hM0, by omega⟩
    have hEncBack : eightOctaveEncodeLane fmt eTop (packFloatBits fmt.eBits fmt.pBits sign (eTop - de3) mant) =
        ((sign, mant, de3), false) := by
      unfold eightOctaveEncodeLane isNegZeroRawForFormat isReservedPosSeventhOctave
      have hExpGe1 : 1 ≤ eTop - de3 := by omega
      have hDeBack : eTop - (eTop - de3) = de3 := by omega
      simp [heTop0, hNe0, hBij.2.1, hBij.2.2.1, hBij.2.2.2,
            hExpGe1, hdLe7, heMax, hDeBack]
      have hExpNe0 : eTop - de3 ≠ 0 := by omega
      have hNotCond : (¬ sign = 0 ∨ ¬ mant = 0) ∨ ¬ de3 = 7 := by
        by_cases h1 : sign = 0
        · by_cases h2 : mant = 0
          · right; exact fun h3 => hNotSentParts ⟨h1, h2, h3⟩
          · left; right; exact h2
        · left; left; exact h1
      simp only [hExpNe0, and_false, false_and, ↓reduceIte, hNotCond]
    refine ⟨hBij.1, hNe0, hInWin, hEncBack, ?_⟩
    unfold eightOctaveDecodeDyadicInt
    have hTopF : (eTop == 0) = false := beq_false_of_ne heTop0
    have hDeGtF : decide (de3 > 7) = false := decide_eq_false hNot7
    have hSentFalse : (eTop == 0 || de3 > 7 || (sign == 0 && mant == 0 && de3 == 7)) = false := by
      simp only [hTopF, hDeGtF, Bool.false_or, Bool.and_eq_false_iff]
      by_cases h1 : sign = 0
      · by_cases h2 : mant = 0
        · right; exact beq_false_of_ne (fun h3 => hNotSentParts ⟨h1, h2, h3⟩)
        · left; right; exact beq_false_of_ne h2
      · left; left; exact beq_false_of_ne h1
    simp only [hSentFalse, Bool.false_eq_true, ↓reduceIte, hSignAnd]
    have hPowEq : (2 ^ fmt.pBits + mant) * 2 ^ (7 - de3) * 2 ^ eTop =
        (2 ^ fmt.pBits + mant) * 2 ^ (eTop - de3) * 2 ^ 7 := by
      rw [Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add]
      have hExpSum : (7 - de3) + eTop = (eTop - de3) + 7 := by omega
      rw [hExpSum]
    by_cases hS0 : sign = 0
    · simp only [hS0, ne_eq, not_true_eq_false, ↓reduceIte]
      exact_mod_cast hPowEq
    · simp only [hS0, ne_eq, not_false_eq_true, ↓reduceIte]
      have hNegMul :
          -(((2 ^ fmt.pBits + mant) * 2 ^ (7 - de3) : Nat) : Int) * ((2 ^ eTop : Nat) : Int) =
          -((((2 ^ fmt.pBits + mant) * 2 ^ (7 - de3) * 2 ^ eTop : Nat) : Int)) := by
        rw [Int.neg_mul]
        congr 1
      rw [hNegMul, hPowEq]

/-! ## 3. `12`-Octave `FP16` (`subfmt 19`) — `code14` + `clz32`-Normalized Subnormals -/

/-- Runtime subformat promotion helper matching `gpu_execution_metadata.rs:1328-1340`
    (`subfmt 16` + `vaSlices = 7` + `FP16` -> dispatch `subfmt 19`). -/
def runtimeDispatchSubfmt (subfmt vaSlices elemDtypeIsF16 : Nat) : Nat :=
  if subfmt == 16 then
    if vaSlices == 14 then 18
    else if vaSlices == 7 && elemDtypeIsF16 == 1 then 19
    else 16
  else subfmt

/-- `FP16` `subfmt 19` (`12`-octave) serialized tile byte breakdown (`1,984 < 2,048 B`):
    `7 * 256` `va` bytes (`lo8` `1024 B` + `nib4` `512 B` + `cr2` `256 B`) + `128 B` `sgn1` aux + `64 B` `F32_16` scales. -/
def runtimeDyadicF16BaseTileBytes : Nat := 7 * 256 + 2 * 64 + 16 * 4

/-- Pack `(edp1, m10)` into `14`-bit `code14 = (edp1 <<< 10) ||| m10`. -/
def fp16Code14Pack (edp1 m10 : Nat) : Nat :=
  (edp1 <<< 10) ||| m10

/-- Split `code14` into `lo8` (`8` bits), `nib4` (`4` bits), `cr2` (`2` bits) matching
    `swizzled_matrix_tiles.rs:2487-2489`. -/
def fp16Code14SplitSlices (code14 : Nat) : Nat × Nat × Nat :=
  (code14 &&& 0xFF, (code14 >>> 8) &&& 0xF, (code14 >>> 12) &&& 0x3)

/-- Reassemble `code14` from `(lo8, nib4, cr2)` matching `vop3p_float_unpack.hpp:290`. -/
def fp16Code14JoinSlices (lo8 nib4 cr2 : Nat) : Nat :=
  lo8 ||| (nib4 <<< 8) ||| (cr2 <<< 12)

theorem fp16Code14_slice_bijection (edp1 m10 : Nat) (he : edp1 < 16) (hm : m10 < 1024) :
    let code14 := fp16Code14Pack edp1 m10
    let (lo8, nib4, cr2) := fp16Code14SplitSlices code14
    code14 < 16384 ∧ lo8 < 256 ∧ nib4 < 16 ∧ cr2 < 4 ∧
    fp16Code14JoinSlices lo8 nib4 cr2 = code14 ∧
    ((code14 >>> 10) &&& 0xF) = edp1 ∧
    (code14 &&& 0x3FF) = m10 := by
  have hPack := (packTwoFields_bijection 4 10).1 edp1 m10 he hm
  have hCodeLt : fp16Code14Pack edp1 m10 < 16384 := hPack.2.1
  have hCr2Mid := (packTwoFields_bijection 2 12).2 (fp16Code14Pack edp1 m10) hCodeLt
  have hNibLo := (packTwoFields_bijection 4 8).2 (fp16Code14Pack edp1 m10 &&& 4095) (by
    rw [show (4095 : Nat) = 2 ^ 12 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega)
  have hNibEq : (fp16Code14Pack edp1 m10 >>> 8) &&& 0xF =
      ((fp16Code14Pack edp1 m10 &&& 4095) >>> 8) &&& 15 := by
    change (fp16Code14Pack edp1 m10 >>> 8) &&& (2 ^ 4 - 1) =
      ((fp16Code14Pack edp1 m10 &&& (2 ^ 12 - 1)) >>> 8) &&& (2 ^ 4 - 1)
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod,
        Nat.shiftRight_eq_div_pow, Nat.shiftRight_eq_div_pow]
    omega
  have hLoEq : fp16Code14Pack edp1 m10 &&& 0xFF = (fp16Code14Pack edp1 m10 &&& 4095) &&& 255 := by
    change fp16Code14Pack edp1 m10 &&& (2 ^ 8 - 1) =
      (fp16Code14Pack edp1 m10 &&& (2 ^ 12 - 1)) &&& (2 ^ 8 - 1)
    rw [Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod, Nat.and_two_pow_sub_one_eq_mod]
    omega
  have hLoLt : fp16Code14Pack edp1 m10 &&& 0xFF < 256 := by
    rw [show (0xFF : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  have hNibLt : (fp16Code14Pack edp1 m10 >>> 8) &&& 0xF < 16 := by
    rw [show (0xF : Nat) = 2 ^ 4 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  have hCrLt : (fp16Code14Pack edp1 m10 >>> 12) &&& 0x3 < 4 := by
    rw [show (0x3 : Nat) = 2 ^ 2 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]; omega
  refine ⟨hCodeLt, hLoLt, hNibLt, hCrLt, ?_, hPack.2.2.1, hPack.2.2.2⟩
  unfold fp16Code14JoinSlices
  have hInner : (fp16Code14Pack edp1 m10 &&& 0xFF) ||| (((fp16Code14Pack edp1 m10 >>> 8) &&& 0xF) <<< 8) =
      fp16Code14Pack edp1 m10 &&& 4095 := by
    rw [hLoEq, hNibEq, Nat.or_comm]
    exact hNibLo.2.2
  have hAssoc :
      (fp16Code14Pack edp1 m10 &&& 0xFF) ||| (((fp16Code14Pack edp1 m10 >>> 8) &&& 0xF) <<< 8) |||
        (((fp16Code14Pack edp1 m10 >>> 12) &&& 0x3) <<< 12) =
      fp16Code14Pack edp1 m10 := by
    rw [hInner, Nat.or_comm]
    exact hCr2Mid.2.2
  exact hAssoc

/-- `subfmt 19` encode lane predicate (`+0.0`, `12` normal octaves, or subnormals under `effETop <= 12`). -/
def isInSubfmt19Window (effETop raw : Nat) : Bool :=
  if raw == 0 then
    true
  else if !(1 ≤ effETop && effETop ≤ 30) then
    false
  else
    let exp := extractExp 5 10 raw
    let mant := extractMan 10 raw
    (1 ≤ exp && exp ≤ effETop && effETop - exp ≤ 11) || (exp == 0 && mant ≠ 0 && effETop ≤ 12)

/-- Exact `subfmt 19` encoder (`swizzled_matrix_tiles.rs:2475-2505`) returning `(sign, code14)`. -/
def runtimeDyadicF16EncodeLane (effETop raw : Nat) : Nat × Nat :=
  if (raw &&& 0x7FFF) == 0 then
    (0, 0)
  else
    let sign := extractSign 5 10 raw
    let exp := extractExp 5 10 raw
    let mant := extractMan 10 raw
    if 1 ≤ exp && exp ≤ effETop && effETop - exp ≤ 11 then
      (sign, fp16Code14Pack (effETop - exp + 1) mant)
    else if exp == 0 && mant ≠ 0 && effETop ≤ 12 then
      (sign, fp16Code14Pack 13 mant)
    else
      (0, 0)

/-- Exact `unpack_fp16_runtime_dyadic_pair_u32_rdna4` decoder (`vop3p_float_unpack.hpp:290-304`) returning
    `FP16` `16`-bit bits (`2^10`-prescaled when `1 <= eTop <= 12`, unscaled when `eTop >= 13`). -/
def runtimeDyadicF16DecodeFloat16 (eTop sgn code14 : Nat) : Nat :=
  let prescale19 := 1 ≤ eTop && eTop ≤ 12
  let edp1 := (code14 >>> 10) &&& 0xF
  let m10 := code14 &&& 0x3FF
  if eTop == 0 || edp1 == 0 then
    0
  else if edp1 ≤ 12 then
    let exp5 := (eTop + 1 - edp1) + (if prescale19 then 10 else 0)
    packFloatBits 5 10 (sgn &&& 1) (exp5 &&& 0x1F) m10
  else if edp1 == 13 && m10 ≠ 0 then
    let lz := clz32 (BitVec.ofNat 32 (m10 ||| 1)) - 21
    packFloatBits 5 10 (sgn &&& 1) (11 - lz) ((m10 <<< lz) &&& 0x3FF)
  else
    0

/-- Recover exact un-prescaled `16`-bit `FP16` raw bits from `(eTop, sgn, code14)`, matching the inverse
    of `runtimeDyadicF16EncodeLane`: normals divide out `+10` when `prescale19` and subnormals shift right by `lz`. -/
def runtimeDyadicF16RecoverRaw16 (eTop sgn code14 : Nat) : Nat :=
  let fp16 := runtimeDyadicF16DecodeFloat16 eTop sgn code14
  let edp1 := (code14 >>> 10) &&& 0xF
  let m10 := code14 &&& 0x3FF
  if eTop == 0 || edp1 == 0 then
    0
  else if edp1 ≤ 12 then
    let exp5 := extractExp 5 10 fp16
    let mant := extractMan 10 fp16
    let rawExp := if 1 ≤ eTop && eTop ≤ 12 then exp5 - 10 else exp5
    packFloatBits 5 10 (extractSign 5 10 fp16) rawExp mant
  else if edp1 == 13 && m10 ≠ 0 then
    let exp5 := extractExp 5 10 fp16
    let normMant := extractMan 10 fp16
    let lz := 11 - exp5
    let origMant := ((1 <<< 10) ||| normMant) >>> lz
    packFloatBits 5 10 (extractSign 5 10 fp16) 0 origMant
  else
    0

/-- Exact `3`-limb dyadic integer significand (`swizzled_matrix_tiles.rs:2491, 2501` and
    `vop3p_float_unpack.hpp:720-723`: `(1024 | m10) << (12 - edp1)` for normal, `m10 << (12 - eTop)` for subnormal). -/
def runtimeDyadicF16DecodeDyadicInt (eTop sgn code14 : Nat) : Int :=
  let edp1 := (code14 >>> 10) &&& 0xF
  let m10 := code14 &&& 0x3FF
  if eTop == 0 || edp1 == 0 then
    0
  else
    let mag : Nat :=
      if edp1 ≤ 12 then (1024 + m10) * 2 ^ (12 - edp1)
      else if edp1 == 13 && eTop ≤ 12 then m10 * 2 ^ (12 - eTop)
      else 0
    if sgn &&& 1 ≠ 0 then -(mag : Int) else (mag : Int)

/-- Scale resolvers and guard predicates (`vop3p_float_unpack.hpp:367-432`) for `subfmt 19`. -/
def resolveSubfmt19ETopF32 (scB : Nat) : Nat :=
  if (scB &&& 0x7FFFFFFF) == 0 then 0 else (scB >>> 23) - 91

def resolveSubfmt19ETopExp8 (etRaw : Nat) : Nat :=
  if etRaw > 112 then etRaw - 112 else etRaw

def dyadicNeedsTsPostscale21 (effSub sScf : Nat) : Bool :=
  (effSub == 16) && (sScf ≠ 5) && (sScf ≠ 0)

private theorem lt_two_pow_self (n : Nat) : n < 2 ^ n := by
  induction n with
  | zero => decide
  | succ n ih =>
    have : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    rw [Nat.pow_succ]
    omega

/-- Key bitwise property: setting bit `0` on any positive natural number `m` preserves its `bitLen`! -/
theorem bitLen_or_one_eq (m : Nat) (hmPos : 1 ≤ m) :
    bitLen (m ||| 1) = bitLen m := by
  by_cases hm1 : m = 1
  · subst hm1
    rw [show (1 ||| 1 : Nat) = 1 from rfl]
  · have hRange : ∃ d : Nat, 1 ≤ d ∧ 2 ^ d ≤ m ∧ m < 2 ^ (d + 1) := by
      suffices h : ∀ k n : Nat, 2 ≤ n → n < 2 ^ (k + 1) → ∃ d : Nat, 1 ≤ d ∧ 2 ^ d ≤ n ∧ n < 2 ^ (d + 1) from
        h m m (by omega) (Nat.lt_of_lt_of_le (lt_two_pow_self m)
          (Nat.pow_le_pow_right (by omega) (by omega)))
      intro k
      induction k with
      | zero => intro n h2 hLt; omega
      | succ k ih =>
        intro n h2 hLt
        by_cases hBig : 2 ^ (k + 1) ≤ n
        · exact ⟨k + 1, by omega, hBig, hLt⟩
        · exact ih n h2 (by omega)
    rcases hRange with ⟨d, hd1, hLo, hHi⟩
    have hOrEq := nat_or_one_eq m
    have hPowEven : 2 ^ (d + 1) % 2 = 0 := by
      rw [Nat.pow_succ]; omega
    have hOrGe : m ≤ m ||| 1 := by
      rw [hOrEq]; split <;> omega
    have hOrLt : m ||| 1 < 2 ^ (d + 1) := by
      rw [hOrEq]
      by_cases hEven : m % 2 = 0
      · have hb : (m % 2 == 0) = true := beq_iff_eq.mpr hEven
        simp only [hb, ↓reduceIte]
        omega
      · have hb : (m % 2 == 0) = false := beq_false_of_ne hEven
        simp only [hb, Bool.false_eq_true, ↓reduceIte]
        exact hHi
    rw [bitLen_eq_of_two_pow_range d m hLo hHi,
        bitLen_eq_of_two_pow_range d (m ||| 1) (Nat.le_trans hLo hOrGe) hOrLt]

/-- Existence and uniqueness of `bitLen` degree `d in 0..9` for `1 <= m10 < 1024`. -/
private theorem fp16_subnormal_degree (m10 : Nat) (hm1 : 1 ≤ m10) (hmLt : m10 < 1024) :
    ∃ d : Nat, d ≤ 9 ∧ 2 ^ d ≤ m10 ∧ m10 < 2 ^ (d + 1) := by
  suffices h : ∀ k n : Nat, 1 ≤ n → n < 2 ^ (k + 1) → ∃ d : Nat, d ≤ k ∧ 2 ^ d ≤ n ∧ n < 2 ^ (d + 1) from
    h 9 m10 hm1 hmLt
  intro k
  induction k with
  | zero => intro n h1 hLt; exact ⟨0, Nat.le_refl 0, h1, hLt⟩
  | succ k ih =>
    intro n h1 hLt
    by_cases hBig : 2 ^ (k + 1) ≤ n
    · exact ⟨k + 1, Nat.le_refl _, hBig, hLt⟩
    · rcases ih n h1 (by omega) with ⟨d, hd, hLo, hHi⟩
      exact ⟨d, by omega, hLo, hHi⟩

/-- **Exported Theorem 2 (`fp16_twelve_octave_code14_bijection_exact`, `subfmt 19`):**
    1. Runtime promotion `16 -> 19` (`vaSlices = 7`, `FP16`) and packed tile footprint
       `1,984 B < 2,048 B` (`1024 * 2`).
    2. `code14 = (edp1 <<< 10) ||| m10` split/join slice bijection across `(lo8, nib4, cr2)`.
    3. `100%` exact `subfmt 19` encode/decode round-trip across `+0.0`, `12` normal octaves
       (exact bit-for-bit when `13 <= eTop <= 30`; exact `+10` `2^10`-prescaled normal `FP16`
       with biased exponent in `[11..22] <= 30` when `1 <= eTop <= 12`), and `clz32`-normalized
       `FP16` subnormals (`edp1 = 13`, `lz = clz32 (m10 ||| 1) - 21 = 10 - d`, normal exponent
       `11 - lz = d + 1 in [1..10]`, exact `2^10` scaling `(1024 + normMant) * 2^(d) = m10 * 2^10`,
       and exact `FP16` subnormal bit recovery).
    4. Exact equivalence of `runtimeDyadicF16DecodeDyadicInt` scaled by `2^eTop` with shifted `FP16`
       significands, plus exact `F32_16` / `EXP8_16` scale resolution and `#1494` BF16-only
       postscale21 guard. -/
theorem fp16_twelve_octave_code14_bijection_exact :
    (runtimeDispatchSubfmt 16 7 1 = 19 ∧ runtimeDyadicF16BaseTileBytes = 1984 ∧ runtimeDyadicF16BaseTileBytes < 2048) ∧
    (∀ edp1 m10 : Nat, edp1 < 16 → m10 < 1024 →
      let code14 := fp16Code14Pack edp1 m10
      let (lo8, nib4, cr2) := fp16Code14SplitSlices code14
      code14 < 16384 ∧ lo8 < 256 ∧ nib4 < 16 ∧ cr2 < 4 ∧
      fp16Code14JoinSlices lo8 nib4 cr2 = code14 ∧
      ((code14 >>> 10) &&& 0xF) = edp1 ∧
      (code14 &&& 0x3FF) = m10) ∧
    (∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 30 → raw < 65536 →
      isInSubfmt19Window eTop raw = true →
      let (sgn, code14) := runtimeDyadicF16EncodeLane eTop raw
      let fp16 := runtimeDyadicF16DecodeFloat16 eTop sgn code14
      sgn < 2 ∧ code14 < 16384 ∧
      runtimeDyadicF16RecoverRaw16 eTop sgn code14 = raw ∧
      (eTop ≥ 13 → fp16 = raw) ∧
      (eTop ≤ 12 → raw ≠ 0 →
        1 ≤ extractExp 5 10 fp16 ∧ extractExp 5 10 fp16 ≤ 22 ∧
        (if extractExp 5 10 raw = 0 then
          (1024 + extractMan 10 fp16) * 2 ^ (extractExp 5 10 fp16 - 1) = extractMan 10 raw * 2 ^ 10
        else
          fp16 = packFloatBits 5 10 (extractSign 5 10 raw) (extractExp 5 10 raw + 10) (extractMan 10 raw))) ∧
      (let mag : Int :=
        if raw == 0 then 0
        else if extractExp 5 10 raw = 0 then ((extractMan 10 raw * 2 ^ 12 : Nat) : Int)
        else (((1024 + extractMan 10 raw) * 2 ^ (extractExp 5 10 raw + 11) : Nat) : Int);
       runtimeDyadicF16DecodeDyadicInt eTop sgn code14 * ((2 ^ eTop : Nat) : Int) =
         if raw == 0 then 0 else if extractSign 5 10 raw ≠ 0 then -mag else mag)) ∧
    ((∀ eTop : Nat, 1 ≤ eTop → eTop ≤ 30 →
        let scB := packFloatBits 8 23 0 (eTop + 91) 0
        eTop + 91 < 255 ∧ resolveSubfmt19ETopF32 scB = eTop ∧ resolveSubfmt19ETopF32 0 = 0) ∧
     (∀ eTop : Nat, 1 ≤ eTop → eTop ≤ 30 →
        let etRaw := eTop + 112
        etRaw ≤ 255 ∧ resolveSubfmt19ETopExp8 etRaw = eTop ∧ resolveSubfmt19ETopExp8 0 = 0) ∧
     (∀ sScf : Nat, dyadicNeedsTsPostscale21 19 sScf = false)) := by
  refine ⟨⟨rfl, rfl, by decide⟩, fp16Code14_slice_bijection, ?_, ?_⟩
  · intro eTop raw hePos heMax hRawLt hIn
    have hBij := (packFloatBits_extract_bijection 5 10).1 raw hRawLt
    have hsLt : extractSign 5 10 raw < 2 := hBij.1
    have heLt : extractExp 5 10 raw < 2 ^ 5 := hBij.2.1
    have hmLt : extractMan 10 raw < 1024 := hBij.2.2.1
    have hPackBack := hBij.2.2.2
    by_cases hZero : raw = 0
    · subst hZero
      simp [runtimeDyadicF16EncodeLane, runtimeDyadicF16DecodeFloat16, runtimeDyadicF16RecoverRaw16, runtimeDyadicF16DecodeDyadicInt,
            extractExp, extractMan]
    · have hWinCond :
          (1 ≤ extractExp 5 10 raw ∧ extractExp 5 10 raw ≤ eTop ∧ eTop - extractExp 5 10 raw ≤ 11) ∨
          (extractExp 5 10 raw = 0 ∧ extractMan 10 raw ≠ 0 ∧ eTop ≤ 12) := by
        unfold isInSubfmt19Window at hIn
        have hNzF : (raw == 0) = false := beq_false_of_ne hZero
        have hRangeT : (decide (1 ≤ eTop) && decide (eTop ≤ 30)) = true := by
          simp [hePos, heMax]
        simp only [hNzF, Bool.false_eq_true, ↓reduceIte, hRangeT, Bool.not_true,
          Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hIn
        rcases hIn with ⟨⟨h1, h2⟩, h3⟩ | ⟨⟨h1, h2⟩, h3⟩
        · exact Or.inl ⟨h1, h2, h3⟩
        · exact Or.inr ⟨h1, h2, h3⟩
      have hMagNz : (raw &&& 0x7FFF) ≠ 0 := by
        rw [show (0x7FFF : Nat) = 2 ^ 15 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
        have hMagRel : raw % 32768 = extractExp 5 10 raw * 1024 + extractMan 10 raw := by
          have hMul := (packFloatBits_eq_shift_or 5 10 (extractSign 5 10 raw) (extractExp 5 10 raw)
            (extractMan 10 raw) heLt hmLt).2
          rw [hPackBack, show (2 ^ 5 : Nat) = 32 from by decide,
              show (2 ^ 10 : Nat) = 1024 from by decide] at hMul
          have hExpBound : extractExp 5 10 raw * 1024 + extractMan 10 raw < 32768 := by omega
          have hSplit :
              ((extractSign 5 10 raw * 32 + extractExp 5 10 raw) * 1024 + extractMan 10 raw) =
                (extractSign 5 10 raw) * 32768 + (extractExp 5 10 raw * 1024 + extractMan 10 raw) := by omega
          have hRhs :
              raw % 32768 =
                ((extractSign 5 10 raw * 32 + extractExp 5 10 raw) * 1024 + extractMan 10 raw) % 32768 :=
            congrArg (· % 32768) hMul
          rw [hRhs, hSplit]
          omega
        rw [hMagRel]
        rcases hWinCond with hNorm | hSub <;> omega
      rcases hWinCond with hNorm | hSub
      · -- Case A: Normal 12-octave (`1 <= exp <= eTop`, `eTop - exp <= 11`)
        have hedpLt : eTop - extractExp 5 10 raw + 1 < 16 := by omega
        have hedpLe12 : eTop - extractExp 5 10 raw + 1 ≤ 12 := by omega
        have hC14 := fp16Code14_slice_bijection (eTop - extractExp 5 10 raw + 1) (extractMan 10 raw)
          hedpLt hmLt
        have hEnc : runtimeDyadicF16EncodeLane eTop raw =
            (extractSign 5 10 raw, fp16Code14Pack (eTop - extractExp 5 10 raw + 1) (extractMan 10 raw)) := by
          unfold runtimeDyadicF16EncodeLane
          simp [hMagNz, hNorm]
        rw [hEnc]
        dsimp only
        have hSignAnd : extractSign 5 10 raw &&& 1 = extractSign 5 10 raw := by
          rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
        have heTop0 : eTop ≠ 0 := by omega
        have hExpRawEq : eTop + 1 - (eTop - extractExp 5 10 raw + 1) = extractExp 5 10 raw := by omega
        have hTopOrF : (eTop == 0 || (eTop - extractExp 5 10 raw + 1 == 0)) = false := by
          simp [heTop0]
        have hDecEq :
            runtimeDyadicF16DecodeFloat16 eTop (extractSign 5 10 raw)
              (fp16Code14Pack (eTop - extractExp 5 10 raw + 1) (extractMan 10 raw)) =
            packFloatBits 5 10 (extractSign 5 10 raw)
              (extractExp 5 10 raw + (if eTop ≤ 12 then 10 else 0)) (extractMan 10 raw) := by
          unfold runtimeDyadicF16DecodeFloat16
          simp only [hC14.2.2.2.2.2.1, hC14.2.2.2.2.2.2, hedpLe12, ↓reduceIte,
            hSignAnd, hExpRawEq, hTopOrF, Bool.false_eq_true]
          by_cases he12 : eTop ≤ 12
          · have hAnd1F : (extractExp 5 10 raw + 10) &&& 0x1F = extractExp 5 10 raw + 10 := by
              rw [show (0x1F : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
                  Nat.mod_eq_of_lt (by omega)]
            simp only [hePos, he12, decide_true, Bool.and_self, ↓reduceIte, hAnd1F]
          · have hAnd1F : extractExp 5 10 raw &&& 0x1F = extractExp 5 10 raw := by
              rw [show (0x1F : Nat) = 2 ^ 5 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod,
                  Nat.mod_eq_of_lt (by omega)]
            simp only [he12, decide_false, Bool.and_false, Bool.false_eq_true, ↓reduceIte,
              Nat.add_zero, hAnd1F]
        refine ⟨hsLt, hC14.1, ?_, ?_, ?_, ?_⟩
        · unfold runtimeDyadicF16RecoverRaw16
          simp only [hC14.2.2.2.2.2.1, hedpLe12, ↓reduceIte, hTopOrF, Bool.false_eq_true, hDecEq]
          have hExp5Lt : extractExp 5 10 raw + (if eTop ≤ 12 then 10 else 0) < 32 := by
            split <;> omega
          have hOutBij := (packFloatBits_extract_bijection 5 10).2 (extractSign 5 10 raw)
            (extractExp 5 10 raw + (if eTop ≤ 12 then 10 else 0)) (extractMan 10 raw) hsLt hExp5Lt hmLt
          rw [hOutBij.2.1, hOutBij.2.2.1, hOutBij.2.2.2]
          by_cases he12 : eTop ≤ 12
          · simp [hePos, he12, hPackBack]
          · simp [he12, hPackBack]
        · intro he13
          have hNot12 : ¬ (eTop ≤ 12) := by omega
          simp only [hDecEq, hNot12, ↓reduceIte, Nat.add_zero, hPackBack]
        · intro he12 _
          simp only [hDecEq, he12, ↓reduceIte]
          have hExp5Lt : extractExp 5 10 raw + 10 < 32 := by omega
          have hOutBij := (packFloatBits_extract_bijection 5 10).2 (extractSign 5 10 raw)
            (extractExp 5 10 raw + 10) (extractMan 10 raw) hsLt hExp5Lt hmLt
          have hExpNe0 : ¬ (extractExp 5 10 raw = 0) := by omega
          refine ⟨by rw [hOutBij.2.2.1]; omega, by rw [hOutBij.2.2.1]; omega, ?_⟩
          simp only [hExpNe0, ↓reduceIte]
        · have hExpNe0 : ¬ (extractExp 5 10 raw = 0) := by omega
          simp only [beq_iff_eq, hZero, ↓reduceIte, hExpNe0]
          unfold runtimeDyadicF16DecodeDyadicInt
          simp only [hC14.2.2.2.2.2.1, hC14.2.2.2.2.2.2, hedpLe12, ↓reduceIte,
            hSignAnd, hTopOrF, Bool.false_eq_true]
          have hPowEq : (1024 + extractMan 10 raw) * 2 ^ (12 - (eTop - extractExp 5 10 raw + 1)) * 2 ^ eTop =
              (1024 + extractMan 10 raw) * 2 ^ (extractExp 5 10 raw + 11) := by
            rw [Nat.mul_assoc, ← Nat.pow_add]
            congr 2
            omega
          by_cases hS0 : extractSign 5 10 raw = 0
          · simp only [hS0, ne_eq, not_true_eq_false, ↓reduceIte]
            rw [← Int.natCast_mul, hPowEq]
          · simp only [hS0, ne_eq, not_false_eq_true, ↓reduceIte]
            rw [Int.neg_mul, ← Int.natCast_mul, hPowEq]
      · -- Case B: Subnormal (`exp == 0`, `1 <= mant < 1024`, `1 <= eTop <= 12`, `edp1 = 13`)
        have hNotNorm : ¬ (1 ≤ extractExp 5 10 raw ∧ extractExp 5 10 raw ≤ eTop ∧
            eTop - extractExp 5 10 raw ≤ 11) := by omega
        have hC14 := fp16Code14_slice_bijection 13 (extractMan 10 raw) (by decide) hmLt
        have hEnc : runtimeDyadicF16EncodeLane eTop raw =
            (extractSign 5 10 raw, fp16Code14Pack 13 (extractMan 10 raw)) := by
          unfold runtimeDyadicF16EncodeLane
          simp [hMagNz, hSub]
        rw [hEnc]
        dsimp only
        have hm1 : 1 ≤ extractMan 10 raw := Nat.one_le_iff_ne_zero.mpr hSub.2.1
        rcases fp16_subnormal_degree (extractMan 10 raw) hm1 hmLt with ⟨d, hdLe9, hdLo, hdHi⟩
        have hClz : clz32 (BitVec.ofNat 32 (extractMan 10 raw ||| 1)) = 31 - d := by
          have hBL : bitLen (extractMan 10 raw ||| 1) = d + 1 := by
            rw [bitLen_or_one_eq _ hm1, bitLen_eq_of_two_pow_range d _ hdLo hdHi]
          have hOrLt32 : (extractMan 10 raw ||| 1) < 2 ^ 32 := by
            rw [nat_or_one_eq]; split <;> omega
          have hToNat : (BitVec.ofNat 32 (extractMan 10 raw ||| 1)).toNat = extractMan 10 raw ||| 1 := by
            rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hOrLt32]
          unfold clz32
          rw [hToNat, hBL]
          omega
        have hLzEq : clz32 (BitVec.ofNat 32 (extractMan 10 raw ||| 1)) - 21 = 10 - d := by
          rw [hClz]; omega
        have hShMul : extractMan 10 raw * 2 ^ (10 - d) < 2048 ∧ 1024 ≤ extractMan 10 raw * 2 ^ (10 - d) := by
          have hLow : 2 ^ d * 2 ^ (10 - d) ≤ extractMan 10 raw * 2 ^ (10 - d) :=
            Nat.mul_le_mul_right _ hdLo
          have hUp : extractMan 10 raw * 2 ^ (10 - d) < 2 ^ (d + 1) * 2 ^ (10 - d) :=
            Nat.mul_lt_mul_of_pos_right hdHi (Nat.two_pow_pos _)
          rw [← Nat.pow_add, show d + (10 - d) = 10 from by omega] at hLow
          rw [← Nat.pow_add, show d + 1 + (10 - d) = 11 from by omega] at hUp
          exact ⟨hUp, hLow⟩
        have hNormMantEq : ((extractMan 10 raw <<< (10 - d)) &&& 0x3FF) =
            extractMan 10 raw * 2 ^ (10 - d) - 1024 := by
          rw [Nat.shiftLeft_eq, show (0x3FF : Nat) = 2 ^ 10 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod]
          have : extractMan 10 raw * 2 ^ (10 - d) = 1024 + (extractMan 10 raw * 2 ^ (10 - d) - 1024) := by omega
          rw [this, Nat.add_mod_left, Nat.mod_eq_of_lt (by omega)]
          omega
        have hNormMantLt : ((extractMan 10 raw <<< (10 - d)) &&& 0x3FF) < 1024 := by
          rw [hNormMantEq]; omega
        have hSignAnd : extractSign 5 10 raw &&& 1 = extractSign 5 10 raw := by
          rw [show (1 : Nat) = 2 ^ 1 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hsLt]
        have heTop0 : eTop ≠ 0 := by omega
        have heTopF : (eTop == 0) = false := beq_false_of_ne heTop0
        have hOr13F : (eTop == 0 || (13 == 0)) = false := by simp [heTopF]
        have h13Le12 : ¬ (13 ≤ 12) := by decide
        have h13AndM : (13 == 13 && decide (extractMan 10 raw ≠ 0)) = true := by simp [hSub.2.1]
        have hExpSub : 11 - (10 - d) = d + 1 := by omega
        have hDecEq :
            runtimeDyadicF16DecodeFloat16 eTop (extractSign 5 10 raw)
              (fp16Code14Pack 13 (extractMan 10 raw)) =
            packFloatBits 5 10 (extractSign 5 10 raw) (d + 1)
              (extractMan 10 raw * 2 ^ (10 - d) - 1024) := by
          unfold runtimeDyadicF16DecodeFloat16
          simp only [hC14.2.2.2.2.2.1, hC14.2.2.2.2.2.2, hOr13F, Bool.false_eq_true,
            h13Le12, h13AndM, ↓reduceIte, hLzEq, hNormMantEq, hExpSub, hSignAnd]
        have hDecBij := (packFloatBits_extract_bijection 5 10).2 (extractSign 5 10 raw) (d + 1)
          (extractMan 10 raw * 2 ^ (10 - d) - 1024) hsLt (by omega) (by omega)
        refine ⟨hsLt, hC14.1, ?_, ?_, ?_, ?_⟩
        · unfold runtimeDyadicF16RecoverRaw16
          simp only [hC14.2.2.2.2.2.1, hC14.2.2.2.2.2.2, hOr13F, Bool.false_eq_true,
            h13Le12, h13AndM, ↓reduceIte]
          rw [hDecEq, hDecBij.2.1, hDecBij.2.2.1, hDecBij.2.2.2]
          have hLzBack : 11 - (d + 1) = 10 - d := by omega
          have hOrig : (((1 <<< 10) ||| (extractMan 10 raw * 2 ^ (10 - d) - 1024)) >>> (10 - d)) =
              extractMan 10 raw := by
            rw [shiftLeft_or_eq_mul_add 1 (extractMan 10 raw * 2 ^ (10 - d) - 1024) 10 (by omega),
                Nat.one_mul, show 2 ^ 10 + (extractMan 10 raw * 2 ^ (10 - d) - 1024) =
                  extractMan 10 raw * 2 ^ (10 - d) from by omega,
                Nat.shiftRight_eq_div_pow, Nat.mul_comm _ (2 ^ (10 - d)),
                Nat.mul_div_right _ (Nat.two_pow_pos _)]
          rw [hLzBack, hOrig, ← hSub.1, hPackBack]
        · intro he13; exfalso; omega
        · intro _ _
          rw [hDecEq, hDecBij.2.2.1, hDecBij.2.2.2, hSub.1]
          refine ⟨by omega, by omega, ?_⟩
          simp only [↓reduceIte, Nat.add_sub_cancel]
          have hUnSub : 1024 + (extractMan 10 raw * 2 ^ (10 - d) - 1024) =
              extractMan 10 raw * 2 ^ (10 - d) := by omega
          have hScaled : extractMan 10 raw * 2 ^ (10 - d) * 2 ^ d = extractMan 10 raw * 2 ^ 10 := by
            rw [Nat.mul_assoc, ← Nat.pow_add, show 10 - d + d = 10 from by omega]
          rw [hUnSub, hScaled]
        · simp only [beq_iff_eq, hZero, ↓reduceIte, hSub.1]
          unfold runtimeDyadicF16DecodeDyadicInt
          have h13E : (13 == 13 && decide (eTop ≤ 12)) = true := by simp [hSub.2.2]
          simp only [hC14.2.2.2.2.2.1, hC14.2.2.2.2.2.2, hOr13F, Bool.false_eq_true,
            h13Le12, h13E, ↓reduceIte, hSignAnd]
          have hPowEq : extractMan 10 raw * 2 ^ (12 - eTop) * 2 ^ eTop =
              extractMan 10 raw * 2 ^ 12 := by
            rw [Nat.mul_assoc, ← Nat.pow_add, show 12 - eTop + eTop = 12 from by omega]
          by_cases hS0 : extractSign 5 10 raw = 0
          · simp only [hS0, ne_eq, not_true_eq_false, ↓reduceIte]
            rw [← Int.natCast_mul, hPowEq]
          · simp only [hS0, ne_eq, not_false_eq_true, ↓reduceIte]
            rw [Int.neg_mul, ← Int.natCast_mul, hPowEq]
  · -- Subgoal 4: Scale resolution `F32_16` vs `EXP8_16` and `#1494` guard
    refine ⟨?_, ?_, ?_⟩
    · intro eTop hePos heMax
      have hPack : packFloatBits 8 23 0 (eTop + 91) 0 = (eTop + 91) * 8388608 := by
        have hEq := (packFloatBits_eq_shift_or 8 23 0 (eTop + 91) 0 (by omega) (by decide)).2
        simpa using hEq
      have hLowMask : ((eTop + 91) * 8388608) &&& 0x7FFFFFFF = (eTop + 91) * 8388608 := by
        change ((eTop + 91) * 8388608) &&& (2 ^ 31 - 1) = (eTop + 91) * 8388608
        rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (by omega)]
      have hNz : ((eTop + 91) * 8388608) ≠ 0 := by omega
      have hDiv : ((eTop + 91) * 8388608) >>> 23 = eTop + 91 := by
        rw [Nat.shiftRight_eq_div_pow]
        omega
      refine ⟨by omega, ?_, by decide⟩
      unfold resolveSubfmt19ETopF32
      rw [hPack, hLowMask]
      simp [hNz, hDiv]
    · intro eTop hePos heMax
      refine ⟨by omega, ?_, by decide⟩
      unfold resolveSubfmt19ETopExp8
      simp [show eTop + 112 > 112 from by omega]
    · intro sScf
      simp [dyadicNeedsTsPostscale21]

/-! ## 4. `ExactFunnel` `subfmt 7 + Plane-B u8 + Tail Plane-B + Pass-3` -/

/-- Exact `funnel_plane_b_dtype_params` specification (`exact_funnel_planes.rs:925-931`). -/
structure FunnelFloatFormat where
  eBits        : Nat
  pBits        : Nat
  bias         : Nat
  wRaw         : Nat
  maxNormalExp : Nat
  deriving DecidableEq, Repr

def funnelBF16 : FunnelFloatFormat :=
  { eBits := 8, pBits := 7, bias := 127, wRaw := 16, maxNormalExp := 254 }

def funnelFP16 : FunnelFloatFormat :=
  { eBits := 5, pBits := 10, bias := 15, wRaw := 16, maxNormalExp := 30 }

def funnelFP32 : FunnelFloatFormat :=
  { eBits := 8, pBits := 23, bias := 127, wRaw := 32, maxNormalExp := 254 }

def FunnelFloatFormat.Valid (fmt : FunnelFloatFormat) : Prop :=
  fmt.wRaw = 1 + fmt.eBits + fmt.pBits ∧
  7 ≤ fmt.pBits ∧ fmt.wRaw ≤ 32 ∧
  fmt.maxNormalExp = 2 ^ fmt.eBits - 2

theorem funnel_canonical_formats_valid :
    funnelBF16.Valid ∧ funnelFP16.Valid ∧ funnelFP32.Valid := by
  simp [FunnelFloatFormat.Valid, funnelBF16, funnelFP16, funnelFP32]

/-- Exact `plane_b_residual_bits_for_i8` (`exact_funnel_planes.rs:940-947`):
    `q8 == 0 -> wRaw`, else `lo_b = pBits - min(31 - clz32(|q8|), 6)`. -/
def int8FunnelResidualBitWidth (q8 : Int) (pBits wRaw : Nat) : Nat :=
  if q8 == 0 then
    wRaw
  else
    let aq := q8.natAbs
    let m := min (31 - clz32 (BitVec.ofNat 32 aq)) 6
    pBits - m

/-- Exact predicate checking whether a finite normal float lies inside the `7`-octave
    `subfmt 7` `Plane-A` window (`q8 in [-127..127] \ {0}`, `m in {0..6}`) around `eTop`. -/
def isInSubfmt7Window (fmt : FunnelFloatFormat) (eTop raw : Nat) : Bool :=
  let exp := extractExp fmt.eBits fmt.pBits raw
  (1 ≤ eTop && eTop ≤ 254) && (raw ≠ 0) &&
  (1 ≤ exp && exp ≤ fmt.maxNormalExp) &&
  (eTop + fmt.bias ≤ exp + 141) && (exp + 141 ≤ eTop + fmt.bias + 6)

/-- Exact `try_encode_v3_int8_two_plane_funnel_grid` element encoder (`exact_funnel_planes.rs:1352-1386`). -/
def int8FunnelEncodeElem (fmt : FunnelFloatFormat) (eTop raw : Nat) : Int × Nat :=
  if isInSubfmt7Window fmt eTop raw then
    let sign := extractSign fmt.eBits fmt.pBits raw
    let exp := extractExp fmt.eBits fmt.pBits raw
    let mant := extractMan fmt.pBits raw
    let m := exp + 141 - (eTop + fmt.bias)
    let loB := fmt.pBits - m
    let aq := (1 <<< m) ||| (mant >>> loB)
    let q8 : Int := if sign ≠ 0 then -(aq : Int) else (aq : Int)
    let valBits := mant &&& (2 ^ loB - 1)
    (q8, valBits)
  else
    (0, raw)

/-- Exact `reconstruct_int8_funnel_split3_elem_raw` (`exact_funnel_planes.rs:955-981`). -/
def int8FunnelDecodeElem (fmt : FunnelFloatFormat) (eTop : Nat) (q8 : Int) (valBits : Nat) : Option Nat :=
  if q8 == 0 then
    some valBits
  else
    let aq := q8.natAbs
    if aq == 0 || aq > 127 then
      none
    else
      let sign : Nat := if q8 < 0 then 1 else 0
      let m := 31 - clz32 (BitVec.ofNat 32 aq)
      let loB := fmt.pBits - m
      if eTop + fmt.bias + m < 142 then
        none
      else
        let expIeee := (eTop + fmt.bias + m) - 141
        if expIeee < 1 || expIeee > fmt.maxNormalExp then
          none
        else
          let mant := ((aq &&& (2 ^ m - 1)) <<< loB) ||| valBits
          some (packFloatBits fmt.eBits fmt.pBits sign expIeee mant)

/-- Degree helper `m in 0..6` for `1 <= aq <= 127`. -/
private theorem q8_abs_degree (aq : Nat) (ha1 : 1 ≤ aq) (haLt : aq ≤ 127) :
    ∃ m : Nat, m ≤ 6 ∧ 2 ^ m ≤ aq ∧ aq < 2 ^ (m + 1) := by
  suffices h : ∀ k n : Nat, 1 ≤ n → n < 2 ^ (k + 1) → ∃ m : Nat, m ≤ k ∧ 2 ^ m ≤ n ∧ n < 2 ^ (m + 1) from
    h 6 aq ha1 (by omega)
  intro k
  induction k with
  | zero => intro n h1 hLt; exact ⟨0, Nat.le_refl 0, h1, hLt⟩
  | succ k ih =>
    intro n h1 hLt
    by_cases hBig : 2 ^ (k + 1) ≤ n
    · exact ⟨k + 1, Nat.le_refl _, hBig, hLt⟩
    · rcases ih n h1 (by omega) with ⟨m, hm, hLo, hHi⟩
      exact ⟨m, by omega, hLo, hHi⟩

/-- Sum of `64` column residual bit-widths across one `blk64`. -/
def sum64Widths (bw : Fin 64 → Nat) : Nat :=
  Fin.foldl 64 (fun acc i => acc + bw i) 0

private theorem foldl_bounds (n : Nat) (bw : Fin n → Nat)
    (hBnd : ∀ j : Fin n, 1 ≤ bw j ∧ bw j ≤ 32) :
    n ≤ Fin.foldl n (fun acc i => acc + bw i) 0 ∧
    Fin.foldl n (fun acc i => acc + bw i) 0 ≤ 32 * n := by
  induction n with
  | zero => simp [Fin.foldl]
  | succ n ih =>
    rw [Fin.foldl_succ_last]
    have hInit := ih (fun j => bw j.castSucc) (fun j => hBnd j.castSucc)
    have hLast := hBnd (Fin.last n)
    omega

/-- Number of packed payload bytes `(sum(bw_j) + 7) / 8` for one `blk64`. -/
def funnelPlaneBBlockBytes (bw : Fin 64 → Nat) : Nat :=
  (sum64Widths bw + 7) / 8

/-- Bijective `u8` length byte `blk_len_m1 = bit_bytes - 1` (`Phase 6.1 Plane-B`). -/
def funnelPlaneBBlockLenMinusOne (bw : Fin 64 → Nat) : Nat :=
  funnelPlaneBBlockBytes bw - 1

/-- Pre-Phase-6.1 `Plane-B` metadata bytes: `8 B` header + `(total_b64 + 1) * 4 B` offset table +
    `total_b64 * 4 B` `sub16_hdr` (`= 12 + 8 * total_b64`). -/
def funnelPlaneBLegacyMetaBytes (totalB64 : Nat) : Nat :=
  8 + (totalB64 + 1) * 4 + totalB64 * 4

/-- Phase 6.1 `u8 blk_len_m1` `Plane-B` metadata bytes (unpadded `= 20 + 4 * m_rows + total_b64`):
    `16 B` header + `(m_rows + 1) * 4 B` `row_offs` + `total_b64 * 1 B` `blk_len_m1`. -/
def funnelPlaneBU8MetaBytesUnpadded (mRows totalB64 : Nat) : Nat :=
  16 + (mRows + 1) * 4 + totalB64

/-- Phase 6.1 `u8 blk_len_m1` `Plane-B` metadata bytes (`4`-byte padded `blk_len_m1`). -/
def funnelPlaneBU8MetaBytesPadded4 (mRows totalB64 : Nat) : Nat :=
  16 + (mRows + 1) * 4 + ((totalB64 + 3) / 4) * 4

/-- Abstract `ExactFunnel` V3 plane span covering `Directory` (`tierId = 0xFF`), `Plane-A`, `RowEnvelope`,
    `W_SUM`, `PLANE_ID_GPU_EXEC_META`, and host-mapped `Plane-B`. -/
structure V3PlaneSpan where
  isPlaneB : Bool
  tierId   : Nat
  offset   : Nat
  byteLen  : Nat
  deriving DecidableEq, Repr

/-- Physical-tail `Plane-B` partition invariant: every non-`Plane-B` span sits strictly inside `[0, bOff)`,
    while every `Plane-B` span sits strictly inside the `4`-byte-aligned tail `[bOff, totalLen)`. -/
def V3TailPartition (totalLen bOff : Nat) (planes : List V3PlaneSpan) : Prop :=
  bOff ≤ totalLen ∧
  bOff % 4 = 0 ∧
  ∀ p ∈ planes,
    p.offset + p.byteLen ≤ totalLen ∧
    (p.isPlaneB = false → p.offset + p.byteLen ≤ bOff) ∧
    (p.isPlaneB = true → bOff ≤ p.offset ∧ p.offset + p.byteLen ≤ totalLen)

/-- Assemble exact signed `24`-bit `BFP24` activation `(b2j << 16) | (b1j << 8) | b0j` matching
    `funnel_pass3_exact.hpp:946`. -/
def bfp24SignedValue (b2Signed : Int) (b1 b0 : Nat) : Int :=
  b2Signed * 65536 + (b1 : Int) * 256 + (b0 : Int)

/-- `BitVec 64` product preservation for `bv64OfSigned`: multiplying encoded `i64` operands equals
    encoding the mathematical integer product modulo `2^64`. -/
theorem bv64OfSigned_mul_eq (a b : Int) :
    bv64OfSigned a * bv64OfSigned b = bv64OfSigned (a * b) := by
  unfold bv64OfSigned
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_mul, BitVec.toNat_ofNat, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
  have hMod : (2 ^ 64 : Nat) = 18446744073709551616 := by decide
  rw [hMod]
  have ha0 : 0 ≤ a % 18446744073709551616 := Int.emod_nonneg a (by omega)
  have hb0 : 0 ≤ b % 18446744073709551616 := Int.emod_nonneg b (by omega)
  have hab0 : 0 ≤ (a * b) % 18446744073709551616 := Int.emod_nonneg (a * b) (by omega)
  have haLt : (a % 18446744073709551616).toNat < 18446744073709551616 :=
    (Int.toNat_lt ha0).mpr (Int.emod_lt_of_pos a (by omega))
  have hbLt : (b % 18446744073709551616).toNat < 18446744073709551616 :=
    (Int.toNat_lt hb0).mpr (Int.emod_lt_of_pos b (by omega))
  have habLt : ((a * b) % 18446744073709551616).toNat < 18446744073709551616 :=
    (Int.toNat_lt hab0).mpr (Int.emod_lt_of_pos (a * b) (by omega))
  rw [Nat.mod_eq_of_lt haLt, Nat.mod_eq_of_lt hbLt, Nat.mod_eq_of_lt habLt]
  apply Int.ofNat.inj
  let N := (a % 18446744073709551616).toNat * (b % 18446744073709551616).toNat
  have hMod : ((N % 18446744073709551616 : Nat) : Int) = (a * b) % 18446744073709551616 := by
    have hMulZ : (N : Int) = (a % 18446744073709551616) * (b % 18446744073709551616) := by
      simp only [N, Int.natCast_mul, Int.ofNat_toNat, Int.max_eq_left ha0, Int.max_eq_left hb0]
    have hCast :
        ((18446744073709551616 : Nat) : Int) * ((N / 18446744073709551616 : Nat) : Int) +
          ((N % 18446744073709551616 : Nat) : Int) =
        (a % 18446744073709551616) * (b % 18446744073709551616) := by
      rw [← Int.natCast_mul, ← Int.natCast_add, Nat.div_add_mod, hMulZ]
    have hRLt : ((N % 18446744073709551616 : Nat) : Int) < 18446744073709551616 := by
      have hLtN := Nat.mod_lt N (by decide : 0 < 18446744073709551616)
      omega
    have hEqMod :
        ((N % 18446744073709551616 : Nat) : Int) =
        ((a % 18446744073709551616) * (b % 18446744073709551616)) % 18446744073709551616 := by
      rw [← hCast]
      change ((N % 18446744073709551616 : Nat) : Int) =
        (18446744073709551616 * ((N / 18446744073709551616 : Nat) : Int) +
          ((N % 18446744073709551616 : Nat) : Int)) % 18446744073709551616
      omega
    rw [hEqMod, ← Int.mul_emod]
  have hModCast :
      Int.ofNat ((a % 18446744073709551616).toNat * (b % 18446744073709551616).toNat %
        18446744073709551616) =
      Int.ofNat ((a * b % 18446744073709551616).toNat) := by
    change ((N % 18446744073709551616 : Nat) : Int) = (((a * b % 18446744073709551616).toNat : Nat) : Int)
    rw [hMod, Int.ofNat_toNat, Int.max_eq_left hab0]
  exact hModCast

/-- **Exported Theorem 3 (`funnel_int8_clz_variable_residual_and_u8_block_tail_exact`, `subfmt 7 + Plane-B`):**
    1. Across `BF16` (`P = 7, W = 16`), `FP16` (`P = 10, W = 16`), and `FP32` (`P = 23, W = 32`),
       `m = 31 - clz32(|q8|)` lies in `{0..6}` for all `1 <= |q8| <= 127`, fixing residual bit
       width `lo_b = P - m` (`[1..7]`, `[4..10]`, `[17..23]`, plus `wRaw` when `q8 = 0`, always
       satisfying `1 <= bw <= 32`) and yielding a `100%` collision-free full-domain encode/decode
       bijection (both directions + injectivity across in-window and `q8 = 0` fallback modes).
    2. Across any `64`-weight `blk64` with widths `1 <= bw_j <= 32`, total bit count satisfies
       `64 <= sum <= 2048` and `8 <= funnelPlaneBBlockBytes <= 256`, so `blk_len_m1 = bit_bytes - 1` fits
       bijectively in `u8` (`7..255`), saving `7 B/blk64` (`8 B -> 1 B`) and shrinking total
       metadata strictly whenever `mRows * 4 + 11 < totalB64 * 7` (always true for `blksPerRow >= 2`
       or `mRows >= 4` / `K >= 1024`).
    3. Under `V3TailPartition`, slicing `buf` at `bOff` (`buf.take bOff`) preserves `100%` of every
       VRAM plane (`Directory`, `Plane-A`, `RowEnvelope`, `W_SUM`, `PLANE_ID_GPU_EXEC_META`) byte-for-byte
       with `0` D2H copies, while `buf.drop bOff` contains `100%` of `Plane-B` strictly disjointly;
       and any metadata plane placed `>= bOff` is rejected/truncated by `take bOff`.
    4. Exact `Pass-3` products `p_w * p_x` with `|p_w| < 2^24` and `|p_x| < 2^24` (including all
       `bfp24SignedValue` activations `|p_x| <= 2^23 < 2^24`) satisfy `|p_w * p_x| < 2^48 < 2^62`,
       executing overflow-free in signed `BitVec 64` (`i64`) with `0` intermediate rounding. -/
theorem funnel_int8_clz_variable_residual_and_u8_block_tail_exact :
    (funnelBF16.Valid ∧ funnelFP16.Valid ∧ funnelFP32.Valid ∧
     (∀ (fmt : FunnelFloatFormat), fmt.Valid →
       ∀ q8 : Int, -127 ≤ q8 → q8 ≤ 127 →
         let w := int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw;
         1 ≤ w ∧ w ≤ 32 ∧
         (q8 = 0 → w = fmt.wRaw) ∧
         (q8 ≠ 0 →
           let m := 31 - clz32 (BitVec.ofNat 32 q8.natAbs);
           m ≤ 6 ∧ w = fmt.pBits - m ∧ 1 ≤ w ∧ w ≤ fmt.pBits)) ∧
     (∀ (fmt : FunnelFloatFormat), fmt.Valid →
       ∀ eTop raw : Nat, raw < 2 ^ fmt.wRaw →
         let (q8, valBits) := int8FunnelEncodeElem fmt eTop raw;
         let w := int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw;
         (-127 : Int) ≤ q8 ∧ q8 ≤ 127 ∧
         valBits < 2 ^ w ∧
         (isInSubfmt7Window fmt eTop raw = true → q8 ≠ 0) ∧
         (isInSubfmt7Window fmt eTop raw = false → q8 = 0 ∧ valBits = raw) ∧
         int8FunnelDecodeElem fmt eTop q8 valBits = some raw) ∧
     (∀ (fmt : FunnelFloatFormat), fmt.Valid →
       ∀ (eTop : Nat) (q8 : Int) (valBits : Nat),
         1 ≤ eTop → eTop ≤ 254 →
         q8 ≠ 0 → -127 ≤ q8 → q8 ≤ 127 →
         valBits < 2 ^ (int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw) →
         (∀ raw : Nat, int8FunnelDecodeElem fmt eTop q8 valBits = some raw →
           raw < 2 ^ fmt.wRaw ∧
           isInSubfmt7Window fmt eTop raw = true ∧
           int8FunnelEncodeElem fmt eTop raw = (q8, valBits)))) ∧
    ((∀ bw : Fin 64 → Nat, (∀ j : Fin 64, 1 ≤ bw j ∧ bw j ≤ 32) →
        64 ≤ sum64Widths bw ∧ sum64Widths bw ≤ 2048 ∧
        8 ≤ funnelPlaneBBlockBytes bw ∧ funnelPlaneBBlockBytes bw ≤ 256 ∧
        7 ≤ funnelPlaneBBlockLenMinusOne bw ∧ funnelPlaneBBlockLenMinusOne bw < 256 ∧
        funnelPlaneBBlockLenMinusOne bw + 1 = funnelPlaneBBlockBytes bw) ∧
     (∀ mRows totalB64 : Nat,
        (mRows * 4 + 8 < totalB64 * 7 →
          funnelPlaneBU8MetaBytesUnpadded mRows totalB64 < funnelPlaneBLegacyMetaBytes totalB64 ∧
          funnelPlaneBLegacyMetaBytes totalB64 - funnelPlaneBU8MetaBytesUnpadded mRows totalB64 =
            totalB64 * 7 - (mRows * 4 + 8)) ∧
        (mRows * 4 + 11 < totalB64 * 7 →
          funnelPlaneBU8MetaBytesPadded4 mRows totalB64 < funnelPlaneBLegacyMetaBytes totalB64)) ∧
     (∀ mRows blksPerRow : Nat, 1 ≤ mRows → 16 ≤ blksPerRow →
        funnelPlaneBU8MetaBytesPadded4 mRows (mRows * blksPerRow) < funnelPlaneBLegacyMetaBytes (mRows * blksPerRow))) ∧
    ((∀ (buf : List UInt8) (bOff : Nat) (planes : List V3PlaneSpan),
        V3TailPartition buf.length bOff planes →
        let vramPrefix := buf.take bOff;
        let hostTail := buf.drop bOff;
        vramPrefix.length = bOff ∧ hostTail.length = buf.length - bOff ∧
        (∀ p ∈ planes, p.isPlaneB = false → ∀ k : Nat, k < p.byteLen →
          vramPrefix[p.offset + k]? = buf[p.offset + k]?) ∧
        (∀ p ∈ planes, p.isPlaneB = true → ∀ k : Nat, k < p.byteLen →
          p.offset + k ≥ bOff ∧ hostTail[(p.offset - bOff) + k]? = buf[p.offset + k]?)) ∧
     (∀ (buf : List UInt8) (bOff : Nat) (planes : List V3PlaneSpan) (p : V3PlaneSpan),
        V3TailPartition buf.length bOff planes → p ∈ planes →
        p.byteLen > 0 → bOff ≤ p.offset → p.isPlaneB = true)) ∧
    ((∀ (b2Signed : Int) (b1 b0 : Nat),
        -128 ≤ b2Signed → b2Signed ≤ 127 → b1 < 256 → b0 < 256 →
        let qx := bfp24SignedValue b2Signed b1 b0;
        -(2 ^ 23 : Int) ≤ qx ∧ qx ≤ (2 ^ 23 : Int) - 1 ∧ qx.natAbs ≤ 2 ^ 23 ∧ qx.natAbs < 2 ^ 24) ∧
     (∀ pW pX : Int, pW.natAbs < 2 ^ 24 → pX.natAbs < 2 ^ 24 →
        (pW * pX).natAbs < 2 ^ 48 ∧
        (pW * pX).natAbs < i64WindowLimit ∧
        (-9223372036854775808 ≤ pW * pX ∧ pW * pX ≤ 9223372036854775807) ∧
        (bv64OfSigned pW * bv64OfSigned pX).toInt = pW * pX)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Part 3a: `subfmt 7` variable-width `clz32` residual bijection
    refine ⟨funnel_canonical_formats_valid.1, funnel_canonical_formats_valid.2.1,
            funnel_canonical_formats_valid.2.2, ?_, ?_, ?_⟩
    · intro fmt hFmt q8 hLo hHi
      rcases hFmt with ⟨_, hp7, hw32, _⟩
      by_cases h0 : q8 = 0
      · subst h0
        have hW : int8FunnelResidualBitWidth 0 fmt.pBits fmt.wRaw = fmt.wRaw := rfl
        have hwPos : 1 ≤ fmt.wRaw := by omega
        exact ⟨hW ▸ hwPos, hW ▸ hw32, fun _ => hW, fun h => False.elim (h rfl)⟩
      · have hqAbsPos : 1 ≤ q8.natAbs := by omega
        have hqAbsLt : q8.natAbs ≤ 127 := by omega
        rcases q8_abs_degree q8.natAbs hqAbsPos hqAbsLt with ⟨m, hmLe6, hmLo, hmHi⟩
        have hClz : clz32 (BitVec.ofNat 32 q8.natAbs) = 31 - m :=
          clz32_of_two_pow_range m q8.natAbs hmLo hmHi (by omega)
        have hmRec : 31 - clz32 (BitVec.ofNat 32 q8.natAbs) = m := by rw [hClz]; omega
        have hMin : min (31 - clz32 (BitVec.ofNat 32 q8.natAbs)) 6 = m := by rw [hmRec]; omega
        have hW : int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw = fmt.pBits - m := by
          unfold int8FunnelResidualBitWidth
          have hqF : (q8 == 0) = false := beq_false_of_ne h0
          simp only [hqF, Bool.false_eq_true, ↓reduceIte, hMin]
        dsimp only
        rw [hW]
        refine ⟨by omega, by omega, fun h => False.elim (h0 h),
                fun _ => ⟨by rw [hmRec]; exact hmLe6, by rw [hmRec], by omega, by omega⟩⟩
    · intro fmt hFmt eTop raw hRawLt
      rcases hFmt with ⟨hwEq, hp7, hw32, hMaxExp⟩
      have hRawBits : raw < 2 ^ (1 + fmt.eBits + fmt.pBits) := by rw [← hwEq]; exact hRawLt
      have hBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw hRawBits
      have hsLt : extractSign fmt.eBits fmt.pBits raw < 2 := hBij.1
      have heLt : extractExp fmt.eBits fmt.pBits raw < 2 ^ fmt.eBits := hBij.2.1
      have hmLt : extractMan fmt.pBits raw < 2 ^ fmt.pBits := hBij.2.2.1
      have hPackBack := hBij.2.2.2
      by_cases hIn : isInSubfmt7Window fmt eTop raw = true
      · have hIn' := hIn
        unfold isInSubfmt7Window at hIn'
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hIn'
        rcases hIn' with ⟨⟨⟨⟨⟨he1, he254⟩, hRawNe0⟩, ⟨hexp1, hexpMax⟩⟩, hBiasLo⟩, hBiasHi⟩
        let m := extractExp fmt.eBits fmt.pBits raw + 141 - (eTop + fmt.bias)
        have hmLe6 : m ≤ 6 := by simp only [m]; omega
        have hloB : fmt.pBits - m + m = fmt.pBits := by omega
        have hmSplit := (packTwoFields_bijection m (fmt.pBits - m)).2 (extractMan fmt.pBits raw) (by
          rw [Nat.add_comm, hloB]; exact hmLt)
        have hManHiEq : extractMan fmt.pBits raw >>> (fmt.pBits - m) =
            (extractMan fmt.pBits raw >>> (fmt.pBits - m)) &&& (2 ^ m - 1) := by
          have : extractMan fmt.pBits raw < 2 ^ m * 2 ^ (fmt.pBits - m) := by
            rw [← Nat.pow_add, Nat.add_comm m _, hloB]; exact hmLt
          rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt]
          rw [Nat.mul_comm] at this
          exact Nat.div_lt_of_lt_mul this
        have hManHiLt : extractMan fmt.pBits raw >>> (fmt.pBits - m) < 2 ^ m := by
          rw [hManHiEq]; exact hmSplit.1
        have hAqRange : 2 ^ m ≤ (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m)) ∧
            (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m)) < 2 ^ (m + 1) := by
          have hPackAq := (packTwoFields_bijection 1 m).1 1 (extractMan fmt.pBits raw >>> (fmt.pBits - m))
            (by decide) hManHiLt
          have hStep := hPackAq.1
          rw [Nat.one_mul] at hStep
          rw [hStep]
          exact ⟨by omega, by rw [Nat.pow_succ]; omega⟩
        let aq := (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m))
        have hAqLe127 : aq ≤ 127 := by
          have hPow : 2 ^ (m + 1) ≤ 2 ^ 7 := Nat.pow_le_pow_right (by omega) (by omega)
          have h128 : (2 ^ 7 : Nat) = 128 := by decide
          omega
        have hClz : clz32 (BitVec.ofNat 32 aq) = 31 - m :=
          clz32_of_two_pow_range m aq hAqRange.1 hAqRange.2 (by omega)
        have hClzRec : 31 - clz32 (BitVec.ofNat 32 aq) = m := by rw [hClz]; omega
        let q8 : Int := if extractSign fmt.eBits fmt.pBits raw ≠ 0 then -(aq : Int) else (aq : Int)
        have hq8Abs : q8.natAbs = aq := by
          unfold q8; split <;> simp
        have hq8Ne0 : q8 ≠ 0 := by
          have hAqGe1 : 1 ≤ aq := Nat.le_trans Nat.one_le_two_pow hAqRange.1
          unfold q8; split <;> omega
        have hwEq : int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw = fmt.pBits - m := by
          have hqF : (q8 == 0) = false := beq_false_of_ne hq8Ne0
          have hMinM : min m 6 = m := by omega
          unfold int8FunnelResidualBitWidth
          simp only [hqF, Bool.false_eq_true, ↓reduceIte, hq8Abs, hClzRec, hMinM]
        have hValLt : extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1) < 2 ^ (fmt.pBits - m) := by
          rw [Nat.and_two_pow_sub_one_eq_mod]
          exact Nat.mod_lt _ (Nat.two_pow_pos _)
        have hAqAnd : aq &&& (2 ^ m - 1) = extractMan fmt.pBits raw >>> (fmt.pBits - m) := by
          have hPackAq := (packTwoFields_bijection 1 m).1 1 (extractMan fmt.pBits raw >>> (fmt.pBits - m))
            (by decide) hManHiLt
          exact hPackAq.2.2.2
        have hManRec : ((aq &&& (2 ^ m - 1)) <<< (fmt.pBits - m)) |||
            (extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1)) = extractMan fmt.pBits raw := by
          rw [hAqAnd, hManHiEq]
          exact hmSplit.2.2
        have hSignRec : (if q8 < 0 then 1 else 0) = extractSign fmt.eBits fmt.pBits raw := by
          have hAqGe1 : 1 ≤ aq := Nat.le_trans Nat.one_le_two_pow hAqRange.1
          unfold q8
          by_cases hS : extractSign fmt.eBits fmt.pBits raw = 0
          · have hNotNeg : ¬ ((aq : Int) < 0) := by omega
            simp only [hS, ne_eq, not_true_eq_false, ↓reduceIte, hNotNeg]
          · have hS1 : extractSign fmt.eBits fmt.pBits raw = 1 := by omega
            have hAqNe0 : aq ≠ 0 := by omega
            rw [hS1]
            simp [hAqNe0]
        have hEnc : int8FunnelEncodeElem fmt eTop raw = (q8, extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1)) := by
          unfold int8FunnelEncodeElem
          simp only [hIn, ↓reduceIte]
          rfl
        rw [hEnc]
        dsimp only
        rw [hwEq]
        refine ⟨by omega, by omega, hValLt, fun _ => hq8Ne0,
                fun hFalse => (by rw [hIn] at hFalse; cases hFalse), ?_⟩
        unfold int8FunnelDecodeElem
        simp only [beq_iff_eq, hq8Ne0, hq8Abs, ↓reduceIte, hClzRec, hSignRec, hManRec]
        have hAq0False : (aq == 0) = false := by
          have hAqGe1 : 1 ≤ aq := Nat.le_trans Nat.one_le_two_pow hAqRange.1
          simp; omega
        have hAq127False : (aq > 127) = false := by simp; omega
        have hAqOrF : (aq == 0 || aq > 127) = false := by simp [hAq0False, hAq127False]
        have hGe142 : ¬ (eTop + fmt.bias + m < 142) := by simp only [m]; omega
        have hExpEq : eTop + fmt.bias + m - 141 = extractExp fmt.eBits fmt.pBits raw := by
          simp only [m]; omega
        have hExpCondFalse : (decide (extractExp fmt.eBits fmt.pBits raw < 1) ||
            decide (extractExp fmt.eBits fmt.pBits raw > fmt.maxNormalExp)) = false := by
          simp; omega
        simp only [hAqOrF, hGe142, Bool.false_eq_true, ↓reduceIte, hExpEq, hExpCondFalse, hPackBack]
      · have hEnc : int8FunnelEncodeElem fmt eTop raw = (0, raw) := by
          unfold int8FunnelEncodeElem
          simp [hIn]
        rw [hEnc]
        dsimp only
        have hW0 : int8FunnelResidualBitWidth 0 fmt.pBits fmt.wRaw = fmt.wRaw := rfl
        rw [hW0]
        refine ⟨by decide, by decide, hRawLt, fun hT => False.elim (hIn hT),
                fun _ => ⟨rfl, rfl⟩, ?_⟩
        simp [int8FunnelDecodeElem]
    · intro fmt hFmt eTop q8 valBits hePos heMax hqNe0 hqLo hqHi hValLt raw hDec
      rcases hFmt with ⟨hwEq, hp7, hw32, hMaxExp⟩
      have hqAbsPos : 1 ≤ q8.natAbs := by omega
      have hqAbsLe : q8.natAbs ≤ 127 := by omega
      rcases q8_abs_degree q8.natAbs hqAbsPos hqAbsLe with ⟨m, hmLe6, hmLo, hmHi⟩
      have hClz : clz32 (BitVec.ofNat 32 q8.natAbs) = 31 - m :=
        clz32_of_two_pow_range m q8.natAbs hmLo hmHi (by omega)
      have hClzRec : 31 - clz32 (BitVec.ofNat 32 q8.natAbs) = m := by rw [hClz]; omega
      have hwEq' : int8FunnelResidualBitWidth q8 fmt.pBits fmt.wRaw = fmt.pBits - m := by
        unfold int8FunnelResidualBitWidth
        simp [hqNe0, hClzRec, (by omega : min m 6 = m)]
      rw [hwEq'] at hValLt
      unfold int8FunnelDecodeElem at hDec
      have hAq0F : (q8.natAbs == 0) = false := by simp; omega
      have hAq127F : (q8.natAbs > 127) = false := by simp; omega
      have hAqOrF : (q8.natAbs == 0 || q8.natAbs > 127) = false := by simp [hAq0F, hAq127F]
      simp only [beq_iff_eq, hqNe0, hClzRec, hAqOrF, Bool.false_eq_true, ↓reduceIte] at hDec
      by_cases hLt142 : eTop + fmt.bias + m < 142
      · simp only [hLt142, ↓reduceIte] at hDec; cases hDec
      · simp only [hLt142, ↓reduceIte] at hDec
        by_cases hOutExp : eTop + fmt.bias + m - 141 < 1 ∨
            eTop + fmt.bias + m - 141 > fmt.maxNormalExp
        · have hOutB : ((decide (eTop + fmt.bias + m - 141 < 1)) ||
              (decide (eTop + fmt.bias + m - 141 > fmt.maxNormalExp))) = true := by
            rcases hOutExp with h | h <;> simp [h]
          simp only [hOutB, ↓reduceIte] at hDec; cases hDec
        · have hInExp : 1 ≤ eTop + fmt.bias + m - 141 ∧
              eTop + fmt.bias + m - 141 ≤ fmt.maxNormalExp := by omega
          have hOutF : ((decide (eTop + fmt.bias + m - 141 < 1)) ||
              (decide (eTop + fmt.bias + m - 141 > fmt.maxNormalExp))) = false := by
            simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
          simp only [hOutF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hDec
          let sign := if q8 < 0 then 1 else 0
          let expIeee := eTop + fmt.bias + m - 141
          let hiBits := q8.natAbs &&& (2 ^ m - 1)
          let loB := fmt.pBits - m
          let mant := (hiBits <<< loB) ||| valBits
          have hHiLt : hiBits < 2 ^ m := by
            simp only [hiBits]
            rw [Nat.and_two_pow_sub_one_eq_mod]
            exact Nat.mod_lt _ (Nat.two_pow_pos _)
          have hManPack := (packTwoFields_bijection m loB).1 hiBits valBits hHiLt hValLt
          have hManLt : mant < 2 ^ fmt.pBits := by
            have := hManPack.2.1
            rw [show m + loB = fmt.pBits from by simp only [loB]; omega] at this
            exact this
          have hsLt : sign < 2 := by simp only [sign]; split <;> omega
          have hExpLt : expIeee < 2 ^ fmt.eBits := by
            have : fmt.maxNormalExp < 2 ^ fmt.eBits := by rw [hMaxExp]; have := Nat.two_pow_pos fmt.eBits; omega
            omega
          have hRawBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 sign expIeee mant
            hsLt hExpLt hManLt
          have hRawLtW : raw < 2 ^ fmt.wRaw := by rw [← hDec, hwEq]; exact hRawBij.1
          have hNe0 : raw ≠ 0 := by
            intro hZ; subst hZ
            have hE := hRawBij.2.2.1
            rw [hDec, (extract_zero_fields fmt.eBits fmt.pBits).2.1] at hE
            omega
          have hWin : isInSubfmt7Window fmt eTop raw = true := by
            unfold isInSubfmt7Window
            rw [← hDec, hRawBij.2.2.1]
            simp only [Bool.and_eq_true, decide_eq_true_eq]
            refine ⟨⟨⟨⟨⟨hePos, heMax⟩, by rw [hDec]; exact hNe0⟩, ⟨hInExp.1, hInExp.2⟩⟩, ?_⟩, ?_⟩ <;> omega
          have hEnc : int8FunnelEncodeElem fmt eTop raw = (q8, valBits) := by
            unfold int8FunnelEncodeElem
            simp only [hWin, ↓reduceIte]
            rw [← hDec, hRawBij.2.1, hRawBij.2.2.1, hRawBij.2.2.2]
            have hmEq : expIeee + 141 - (eTop + fmt.bias) = m := by simp only [expIeee]; omega
            rw [hmEq]
            have hHiBack : mant >>> loB = hiBits := by
              have hEqMul : mant = hiBits * 2 ^ loB + valBits := hManPack.1
              rw [hEqMul, Nat.shiftRight_eq_div_pow, Nat.mul_comm hiBits _,
                  Nat.mul_add_div (Nat.two_pow_pos loB), Nat.div_eq_of_lt hValLt, Nat.add_zero]
            have hValBack : mant &&& (2 ^ loB - 1) = valBits := hManPack.2.2.2
            have hAqRec : (1 <<< m) ||| hiBits = q8.natAbs := by
              have hMulAq : q8.natAbs = 2 ^ m + hiBits := by
                have hMod : q8.natAbs % 2 ^ m = hiBits := by
                  simp only [hiBits, Nat.and_two_pow_sub_one_eq_mod]
                have hEq := Nat.div_add_mod q8.natAbs (2 ^ m)
                rw [hMod] at hEq
                cases hQ : q8.natAbs / 2 ^ m with
                | zero =>
                  rw [hQ, Nat.mul_zero, Nat.zero_add] at hEq
                  omega
                | succ q' =>
                  cases q' with
                  | zero =>
                    rw [hQ, show 0 + 1 = 1 from rfl, Nat.mul_one] at hEq
                    exact hEq.symm
                  | succ q'' =>
                    have hGe2 : 2 * 2 ^ m ≤ 2 ^ m * (q'' + 2) := by
                      rw [Nat.mul_comm 2 (2 ^ m)]
                      exact Nat.mul_le_mul_left (2 ^ m) (by omega)
                    have hPow2 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
                    rw [hQ, show q'' + 1 + 1 = q'' + 2 from rfl] at hEq
                    omega
              rw [shiftLeft_or_eq_mul_add 1 hiBits m hHiLt, Nat.one_mul, ← hMulAq]
            rw [hHiBack, hValBack, hAqRec]
            refine Prod.ext ?_ rfl
            simp only [sign]
            by_cases hNeg : q8 < 0 <;> simp [hNeg] <;> omega
          exact ⟨hRawLtW, hWin, hEnc⟩
  · -- Part 3b: `Plane-B` `u8 blk_len_m1` bounds & `7 B/blk64` metadata savings
    refine ⟨?_, ?_, ?_⟩
    · intro bw hBw
      have hSum := foldl_bounds 64 bw hBw
      change 64 ≤ sum64Widths bw ∧ sum64Widths bw ≤ 2048 at hSum
      have hSumLo : 64 ≤ sum64Widths bw := hSum.1
      have hSumHi : sum64Widths bw ≤ 2048 := hSum.2
      dsimp only [funnelPlaneBBlockLenMinusOne, funnelPlaneBBlockBytes]
      omega
    · intro mRows totalB64
      unfold funnelPlaneBLegacyMetaBytes funnelPlaneBU8MetaBytesUnpadded funnelPlaneBU8MetaBytesPadded4
      constructor
      · intro hLt
        exact ⟨by omega, by omega⟩
      · intro hLt
        have hPadLe : ((totalB64 + 3) / 4) * 4 ≤ totalB64 + 3 := by omega
        omega
    · intro mRows blksPerRow hmPos hBlks
      unfold funnelPlaneBU8MetaBytesPadded4 funnelPlaneBLegacyMetaBytes
      have hPadLe : ((mRows * blksPerRow + 3) / 4) * 4 ≤ mRows * blksPerRow + 3 := by omega
      have hMul : 16 * mRows ≤ mRows * blksPerRow := by
        rw [Nat.mul_comm 16 mRows]
        exact Nat.mul_le_mul_left mRows hBlks
      omega
  · -- Part 3c: Physical-tail `Plane-B` `[b_off .. total_len)` slice preservation
    constructor
    · intro buf bOff planes hPart
      rcases hPart with ⟨hbLe, _, hSpans⟩
      refine ⟨by simp [List.length_take, Nat.min_eq_left hbLe],
              by simp [List.length_drop], ?_, ?_⟩
      · intro p hpMem hNotB k hkLt
        have hSpan := (hSpans p hpMem).2.1 hNotB
        have hkB : p.offset + k < bOff := by omega
        simp only [List.getElem?_take, hkB, ↓reduceIte]
      · intro p hpMem hIsB k hkLt
        have hSpan := (hSpans p hpMem).2.2 hIsB
        have hGe : p.offset + k ≥ bOff := by omega
        refine ⟨hGe, ?_⟩
        rw [List.getElem?_drop]
        congr 1
        omega
    · intro buf bOff planes p hPart hpMem hpPos hGe
      cases hB : p.isPlaneB
      · have hLe := (hPart.2.2 p hpMem).2.1 hB
        omega
      · rfl
  · -- Part 3d: `Pass-3` exact `(i64)p_w * (i64)p_x` product bounds
    constructor
    · intro b2Signed b1 b0 hb2Lo hb2Hi hb1 hb0
      unfold bfp24SignedValue
      have hPow23 : ((2 ^ 23 : Nat) : Int) = 8388608 := by decide
      omega
    · intro pW pX hwLt hxLt
      have hProdAbs : (pW * pX).natAbs < 2 ^ 48 := by
        rw [Int.natAbs_mul]
        have hMul : pW.natAbs * pX.natAbs < 2 ^ 24 * 2 ^ 24 :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (Nat.le_of_lt hxLt))
            (Nat.mul_lt_mul_of_pos_right hwLt (Nat.two_pow_pos 24))
        rw [← Nat.pow_add] at hMul
        exact hMul
      have hWin : (pW * pX).natAbs < i64WindowLimit := by
        have h48_62 : (2 ^ 48 : Nat) < i64WindowLimit := by decide
        omega
      have hSignedBnd : -9223372036854775808 ≤ pW * pX ∧ pW * pX ≤ 9223372036854775807 := by
        have hLim : (2 ^ 48 : Nat) = 281474976710656 := by decide
        omega
      refine ⟨hProdAbs, hWin, hSignedBnd, ?_⟩
      rw [bv64OfSigned_mul_eq]
      exact bv64OfSigned_toInt_exact (pW * pX) hSignedBnd.1 hSignedBnd.2

/-! ## 5. Multi-Dtype Generalized `Plane-A` (`INT4` / `INT8`) & `FP64` Variable-Width `Plane-B` (`Phase V.58`) -/

/-- IEEE-754 `FP64` (`binary64`) format descriptor for `ExactFunnel` two-plane decomposition:
    `1` sign bit, `11` exponent bits (`bias = 1023`, `maxNormalExp = 2046`), `52` mantissa bits (`wRaw = 64`). -/
def funnelFP64 : FunnelFloatFormat :=
  { eBits := 11, pBits := 52, bias := 1023, wRaw := 64, maxNormalExp := 2046 }

/-- Generalized `ExactFunnel` floating-point format validity predicate (`7 <= pBits`, `wRaw <= 64`)
    covering `BF16`, `FP16`, `FP32`, and `FP64`. -/
def FunnelFloatFormat.ValidGen (fmt : FunnelFloatFormat) : Prop :=
  fmt.wRaw = 1 + fmt.eBits + fmt.pBits ∧
  7 ≤ fmt.pBits ∧ fmt.wRaw ≤ 64 ∧
  fmt.maxNormalExp = 2 ^ fmt.eBits - 2

/-- All four canonical floating-point formats (`BF16`, `FP16`, `FP32`, `FP64`) satisfy `ValidGen`. -/
theorem funnel_gen_canonical_formats_valid :
    funnelBF16.ValidGen ∧ funnelFP16.ValidGen ∧ funnelFP32.ValidGen ∧ funnelFP64.ValidGen := by
  simp [FunnelFloatFormat.ValidGen, funnelBF16, funnelFP16, funnelFP32, funnelFP64]

/-- Unclamped top-exponent integer under unified `8`-bit exponent bias `141`:
    `e_top_raw = (mx_exp - bias) + (141 - maxM)` (`+139` for `4`-bit `maxM = 2`, `+135` for `8`-bit `maxM = 6`). -/
def funnelUnifiedETopRaw (bias maxM mxExp : Nat) : Int :=
  ((mxExp : Int) - (bias : Int)) + (141 - (maxM : Int))

/-- Clamped `u8` top-exponent byte `e_top in [1, 254]` matching `((mx_exp - bias) + (141 - maxM)).clamp(1, 254)`. -/
def funnelUnifiedETopClamp (bias maxM mxExp : Nat) : Nat :=
  let raw := funnelUnifiedETopRaw bias maxM mxExp
  if raw < 1 then 1
  else if 254 < raw then 254
  else raw.toNat

/-- Generalized variable residual mantissa bit-width parameterized by `maxM`:
    returns `wRaw` when `qA == 0`, and `lo_b = pBits - min(31 - clz32(|qA|), maxM)` when `qA != 0`.
    For all active `1 <= |qA| <= 2^(maxM + 1) - 1` (`maxM <= 6`), `31 - clz32(|qA|) <= maxM`,
    so `lo_b = pBits - (31 - clz32(|qA|)) >= 1`. -/
def funnelGenResidualBitWidth (maxM : Nat) (qA : Int) (pBits wRaw : Nat) : Nat :=
  if qA == 0 then
    wRaw
  else
    let aq := qA.natAbs
    let m := min (31 - clz32 (BitVec.ofNat 32 aq)) maxM
    pBits - m

/-- Generalized `(maxM + 1)`-octave normal float window predicate around unified `eTop` (`exp_bias = 141`):
    covers `4`-bit `INT4` `Plane-A` (`maxM = 2`, `1 <= |qA| <= 7`) and `8`-bit `INT8` `Plane-A`
    (`maxM = 6`, `1 <= |qA| <= 127`). -/
def isInFunnelGenWindow (fmt : FunnelFloatFormat) (maxM eTop raw : Nat) : Bool :=
  let exp := extractExp fmt.eBits fmt.pBits raw
  (1 ≤ eTop && eTop ≤ 254) && (raw ≠ 0) &&
  (1 ≤ exp && exp ≤ fmt.maxNormalExp) &&
  (eTop + fmt.bias ≤ exp + 141) && (exp + 141 ≤ eTop + fmt.bias + maxM)

/-- Generalized `Plane-A` + `Plane-B` element encoder parameterized by `maxM`:
    splits normal floats inside the `(maxM + 1)`-octave window into signed `qA`
    (`1 <= |qA| <= 2^(maxM + 1) - 1`) and `lo_b`-bit mantissa residual `valBits`, while routing
    `+0.0` and out-of-window bit patterns verbatim to `(0, raw)`. -/
def funnelGenEncodeElem (fmt : FunnelFloatFormat) (maxM eTop raw : Nat) : Int × Nat :=
  if isInFunnelGenWindow fmt maxM eTop raw then
    let sign := extractSign fmt.eBits fmt.pBits raw
    let exp := extractExp fmt.eBits fmt.pBits raw
    let mant := extractMan fmt.pBits raw
    let m := exp + 141 - (eTop + fmt.bias)
    let loB := fmt.pBits - m
    let aq := (1 <<< m) ||| (mant >>> loB)
    let qA : Int := if sign ≠ 0 then -(aq : Int) else (aq : Int)
    let valBits := mant &&& (2 ^ loB - 1)
    (qA, valBits)
  else
    (0, raw)

/-- Generalized `Plane-A` + `Plane-B` exact IEEE-754 raw-bit reconstructor parameterized by `maxM`:
    returns `valBits` verbatim when `qA == 0`, and otherwise recovers octave offset
    `m = 31 - clz32(|qA|) in {0..maxM}`, IEEE exponent `(eTop + bias + m) - 141`, and full `pBits` mantissa. -/
def funnelGenDecodeElem (fmt : FunnelFloatFormat) (maxM eTop : Nat) (qA : Int) (valBits : Nat) : Option Nat :=
  if qA == 0 then
    some valBits
  else
    let aq := qA.natAbs
    if aq == 0 || aq > 2 ^ (maxM + 1) - 1 then
      none
    else
      let sign : Nat := if qA < 0 then 1 else 0
      let m := 31 - clz32 (BitVec.ofNat 32 aq)
      let loB := fmt.pBits - m
      if eTop + fmt.bias + m < 142 then
        none
      else
        let expIeee := (eTop + fmt.bias + m) - 141
        if expIeee < 1 || expIeee > fmt.maxNormalExp then
          none
        else
          let mant := ((aq &&& (2 ^ m - 1)) <<< loB) ||| valBits
          some (packFloatBits fmt.eBits fmt.pBits sign expIeee mant)

private theorem qa_abs_degree (maxM aq : Nat) (ha1 : 1 ≤ aq) (haLt : aq < 2 ^ (maxM + 1)) :
    ∃ m : Nat, m ≤ maxM ∧ 2 ^ m ≤ aq ∧ aq < 2 ^ (m + 1) := by
  induction maxM with
  | zero => exact ⟨0, Nat.le_refl 0, ha1, haLt⟩
  | succ k ih =>
    by_cases hBig : 2 ^ (k + 1) ≤ aq
    · exact ⟨k + 1, Nat.le_refl _, hBig, haLt⟩
    · rcases ih (by omega) with ⟨m, hm, hLo, hHi⟩
      exact ⟨m, by omega, hLo, hHi⟩

private theorem foldl_range_bounds (n lo hi : Nat) (bw : Fin n → Nat)
    (hBnd : ∀ j : Fin n, lo ≤ bw j ∧ bw j ≤ hi) :
    lo * n ≤ Fin.foldl n (fun acc i => acc + bw i) 0 ∧
    Fin.foldl n (fun acc i => acc + bw i) 0 ≤ hi * n := by
  induction n with
  | zero => simp [Fin.foldl]
  | succ n ih =>
    rw [Fin.foldl_succ_last]
    have hInit := ih (fun j => bw j.castSucc) (fun j => hBnd j.castSucc)
    have hLast := hBnd (Fin.last n)
    have hLoMul : lo * (n + 1) = lo * n + lo := by rw [Nat.mul_add, Nat.mul_one]
    have hHiMul : hi * (n + 1) = hi * n + hi := by rw [Nat.mul_add, Nat.mul_one]
    omega

/-- Bijective `u8` block byte-length code for `FP64` `64`-element residual blocks:
    since `368 <= funnelPlaneBBlockBytes bw <= 512` on `FP64` (`46 <= bw_j <= 64`), subtracting `257`
    maps `funnelPlaneBBlockBytes bw` bijectively into `111..255` (`< 256`). -/
def funnelPlaneBFp64BiasedByte (bw : Fin 64 → Nat) : Nat :=
  funnelPlaneBBlockBytes bw - 257

/-- Dynamic `126`-bit unsigned magnitude window bound `2^126` for `StickySuperAccI128` (`hi < 2^62`),
    providing `102` guard bits above `FP32` and `73` guard bits above `FP64` with zero `256`-bit arithmetic. -/
def u128WindowLimit : Nat :=
  2 ^ 126

/-- Exact unsigned `64 x 64 -> 128`-bit limb multiplication (`mul_u64_u64_to_u128`) using four
    `32 x 32 -> 64`-bit products in `BitVec 64` with zero `128`-bit compiler runtime helpers. -/
def mulU64U64ToU128 (a b : BitVec 64) : BitVec 64 × BitVec 64 :=
  let mask32 : BitVec 64 := 0xFFFFFFFF#64
  let a0 := a &&& mask32
  let a1 := a >>> 32
  let b0 := b &&& mask32
  let b1 := b >>> 32
  let p00 := a0 * b0
  let p01 := a0 * b1
  let p10 := a1 * b0
  let p11 := a1 * b1
  let midLo := (p00 >>> 32) + (p01 &&& mask32) + (p10 &&& mask32)
  let lo64 := (p00 &&& mask32) ||| (midLo <<< 32)
  let hi64 := p11 + (p01 >>> 32) + (p10 >>> 32) + (midLo >>> 32)
  (hi64, lo64)

/-- Unsigned `128`-bit sign-magnitude step combining `(negA, magA)` and `(negB, magB)` with zero
    intermediate float rounding before `StickySuperAccI128` renormalization. -/
def signMagCombineU128 (negA : Bool) (magA : Nat) (negB : Bool) (magB : Nat) : Bool × Nat :=
  if negA == negB then
    (negA, magA + magB)
  else if magB ≤ magA then
    (negA, magA - magB)
  else
    (negB, magB - magA)

private theorem limbMul2x2_exact (P A B : Nat) (hPGe4 : 4 ≤ P)
    (hA : A < P * P) (hB : B < P * P) :
    let a0 := A % P;
    let a1 := A / P;
    let b0 := B % P;
    let b1 := B / P;
    let p00 := a0 * b0;
    let p01 := a0 * b1;
    let p10 := a1 * b0;
    let p11 := a1 * b1;
    let mNat := p00 / P + p01 % P + p10 % P;
    let lNat := (mNat % P) * P + p00 % P;
    let hNat := p11 + p01 / P + p10 / P + mNat / P;
    p00 < P * P ∧ p01 < P * P ∧ p10 < P * P ∧ p11 < P * P ∧
    p00 / P + p01 % P < P * P ∧
    mNat < P * P ∧
    (mNat * P) % (P * P) = (mNat % P) * P ∧
    p11 + p01 / P < P * P ∧
    p11 + p01 / P + p10 / P < P * P ∧
    hNat < P * P ∧
    hNat * (P * P) + lNat = A * B := by
  dsimp only []
  have hPosP : 0 < P := by omega
  have hPosP2 : 0 < P * P := Nat.mul_pos hPosP hPosP
  have ha0 : A % P < P := Nat.mod_lt A hPosP
  have hb0 : B % P < P := Nat.mod_lt B hPosP
  have ha1 : A / P < P := Nat.div_lt_of_lt_mul hA
  have hb1 : B / P < P := Nat.div_lt_of_lt_mul hB
  have hProdLt : ∀ x y M : Nat, 0 < M → x < M → y < M → x * y < M * M := by
    intro x y M hPosM hx hy
    have h1 : (x + 1) * y ≤ M * y := Nat.mul_le_mul_right y (by omega)
    rw [Nat.add_mul, Nat.one_mul] at h1
    have h2 : M * y < M * M := Nat.mul_lt_mul_of_pos_left hy hPosM
    omega
  let a0 := A % P
  let a1 := A / P
  let b0 := B % P
  let b1 := B / P
  let p00 := a0 * b0
  let p01 := a0 * b1
  let p10 := a1 * b0
  let p11 := a1 * b1
  have hp00 : p00 < P * P := hProdLt a0 b0 P hPosP ha0 hb0
  have hp01 : p01 < P * P := hProdLt a0 b1 P hPosP ha0 hb1
  have hp10 : p10 < P * P := hProdLt a1 b0 P hPosP ha1 hb0
  have hp11 : p11 < P * P := hProdLt a1 b1 P hPosP ha1 hb1
  have hp00Div : p00 / P < P := Nat.div_lt_of_lt_mul hp00
  have hp01Mod : p01 % P < P := Nat.mod_lt p01 hPosP
  have hp10Mod : p10 % P < P := Nat.mod_lt p10 hPosP
  have h4P : 4 * P ≤ P * P := Nat.mul_le_mul_right P hPGe4
  let mNat := p00 / P + p01 % P + p10 % P
  have hmPartLt : p00 / P + p01 % P < P * P := by omega
  have hmLt : mNat < P * P := by dsimp only [mNat]; omega
  have hmShiftMod : (mNat * P) % (P * P) = (mNat % P) * P := by
    have hmDm : (mNat / P) * P + mNat % P = mNat := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod mNat P
    have hmMul : mNat * P = (mNat % P) * P + (mNat / P) * (P * P) := by
      conv => lhs; rw [← hmDm]
      rw [Nat.add_mul, Nat.mul_assoc, Nat.add_comm]
    have hmModMulLt : (mNat % P) * P < P * P :=
      Nat.mul_lt_mul_of_pos_right (Nat.mod_lt mNat hPosP) hPosP
    rw [hmMul, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hmModMulLt]
  let lNat := (mNat % P) * P + p00 % P
  let hNat := p11 + p01 / P + p10 / P + mNat / P
  have hDm : ∀ x : Nat, (x / P) * P + x % P = x := fun x => by
    rw [Nat.mul_comm]; exact Nat.div_add_mod x P
  have hScaleDm : ∀ x : Nat, (x / P) * (P * P) + (x % P) * P = x * P := fun x => by
    rw [← Nat.mul_assoc (x / P) P P, ← Nat.add_mul, hDm x]
  have hFoil : (a1 * P + a0) * (b1 * P + b0) =
      p11 * (P * P) + (p01 + p10) * P + p00 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]
    have t1 : (a1 * P) * (b1 * P) = p11 * (P * P) := by
      dsimp only [p11]
      rw [Nat.mul_assoc a1 P (b1 * P), Nat.mul_left_comm P b1 P, ← Nat.mul_assoc]
    have t2 : (a1 * P) * b0 = p10 * P := by
      dsimp only [p10]
      rw [Nat.mul_assoc, Nat.mul_comm P b0, ← Nat.mul_assoc]
    have t3 : a0 * (b1 * P) = p01 * P := by
      dsimp only [p01]
      rw [Nat.mul_assoc]
    have t4 : a0 * b0 = p00 := rfl
    rw [t1, t2, t3, t4, Nat.add_mul p01 p10 P]
    omega
  have hFullId : hNat * (P * P) + lNat = A * B := by
    have hAId : a1 * P + a0 = A := hDm A
    have hBId : b1 * P + b0 = B := hDm B
    have hMScale := hScaleDm mNat
    have h01Scale := hScaleDm p01
    have h10Scale := hScaleDm p10
    have h00Dm := hDm p00
    have hMExpand : mNat * P = (p00 / P) * P + (p01 % P) * P + (p10 % P) * P := by
      dsimp only [mNat]
      rw [Nat.add_mul, Nat.add_mul]
    have hHExpand : hNat * (P * P) =
        p11 * (P * P) + (p01 / P) * (P * P) + (p10 / P) * (P * P) + (mNat / P) * (P * P) := by
      dsimp only [hNat]
      rw [Nat.add_mul, Nat.add_mul, Nat.add_mul]
    rw [← hAId, ← hBId, hFoil, Nat.add_mul p01 p10 P, hHExpand]
    dsimp only [lNat]
    omega
  have hABLt : A * B < (P * P) * (P * P) := hProdLt A B (P * P) hPosP2 hA hB
  have hNatMulLt : hNat * (P * P) < (P * P) * (P * P) :=
    Nat.lt_of_le_of_lt (Nat.le_add_right _ lNat) (by rw [hFullId]; exact hABLt)
  have hhNatLt : hNat < P * P := Nat.lt_of_mul_lt_mul_right hNatMulLt
  have hh1Lt : p11 + p01 / P < P * P :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_add_right _ _) (Nat.le_add_right _ _)) hhNatLt
  have hh2Lt : p11 + p01 / P + p10 / P < P * P :=
    Nat.lt_of_le_of_lt (Nat.le_add_right _ _) hhNatLt
  exact ⟨hp00, hp01, hp10, hp11, hmPartLt, hmLt, hmShiftMod, hh1Lt, hh2Lt, hhNatLt, hFullId⟩

private theorem or_mul_pow32_eq_add (u v : Nat) (hu : u < 2 ^ 32) :
    u ||| (v * 2 ^ 32) = v * 2 ^ 32 + u := by
  have hOrComm : ∀ x y : Nat, (x ||| y) = (y ||| x) := fun x y =>
    Nat.eq_of_testBit_eq fun i => by rw [Nat.testBit_or, Nat.testBit_or, Bool.or_comm]
  rw [hOrComm u (v * 2 ^ 32)]
  conv => lhs; rw [← Nat.shiftLeft_eq v 32]
  exact shiftLeft_or_eq_mul_add v u 32 hu

/-- Exactness of hardware `64 x 64 -> 128`-bit unsigned limb multiplication across all `BitVec 64`
    operands: `u128Val hi64.toNat lo64.toNat = a.toNat * b.toNat` with zero `BitVec 64` limb wrap. -/
theorem mulU64U64ToU128_exact (a b : BitVec 64) :
    let (hi64, lo64) := mulU64U64ToU128 a b;
    u128Val hi64.toNat lo64.toNat = a.toNat * b.toNat := by
  dsimp only [mulU64U64ToU128, u128Val]
  let P : Nat := 2 ^ 32
  have hPGe4 : 4 ≤ P := by decide
  have hPosP : 0 < P := by decide
  have hP2 : P * P = 2 ^ 64 := by decide
  have hMask32 : (0xFFFFFFFF#64).toNat = 2 ^ 32 - 1 := by decide
  have hCore := limbMul2x2_exact P a.toNat b.toNat hPGe4
    (by rw [hP2]; exact a.isLt) (by rw [hP2]; exact b.isLt)
  dsimp only [] at hCore
  rcases hCore with ⟨hp00, hp01, hp10, hp11, hmPartLt, hmLt, hmShiftMod, hh1Lt, hh2Lt, hhNatLt, hFullId⟩
  rw [hP2] at hp00 hp01 hp10 hp11 hmPartLt hmLt hmShiftMod hh1Lt hh2Lt hhNatLt hFullId
  have ha0Eq : (a &&& 0xFFFFFFFF#64).toNat = a.toNat % P := by
    rw [BitVec.toNat_and, hMask32, Nat.and_two_pow_sub_one_eq_mod]
  have hb0Eq : (b &&& 0xFFFFFFFF#64).toNat = b.toNat % P := by
    rw [BitVec.toNat_and, hMask32, Nat.and_two_pow_sub_one_eq_mod]
  have ha1Eq : (a >>> 32).toNat = a.toNat / P := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hb1Eq : (b >>> 32).toNat = b.toNat / P := by
    rw [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]
  have hp00Eq : ((a &&& 0xFFFFFFFF#64) * (b &&& 0xFFFFFFFF#64)).toNat = (a.toNat % P) * (b.toNat % P) := by
    rw [BitVec.toNat_mul, ha0Eq, hb0Eq, Nat.mod_eq_of_lt hp00]
  have hp01Eq : ((a &&& 0xFFFFFFFF#64) * (b >>> 32)).toNat = (a.toNat % P) * (b.toNat / P) := by
    rw [BitVec.toNat_mul, ha0Eq, hb1Eq, Nat.mod_eq_of_lt hp01]
  have hp10Eq : ((a >>> 32) * (b &&& 0xFFFFFFFF#64)).toNat = (a.toNat / P) * (b.toNat % P) := by
    rw [BitVec.toNat_mul, ha1Eq, hb0Eq, Nat.mod_eq_of_lt hp10]
  have hp11Eq : ((a >>> 32) * (b >>> 32)).toNat = (a.toNat / P) * (b.toNat / P) := by
    rw [BitVec.toNat_mul, ha1Eq, hb1Eq, Nat.mod_eq_of_lt hp11]
  let mNat := ((a.toNat % P) * (b.toNat % P)) / P +
    ((a.toNat % P) * (b.toNat / P)) % P +
    ((a.toNat / P) * (b.toNat % P)) % P
  let midBv := (((a &&& 0xFFFFFFFF#64) * (b &&& 0xFFFFFFFF#64)) >>> 32) +
    (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) &&& 0xFFFFFFFF#64) +
    (((a >>> 32) * (b &&& 0xFFFFFFFF#64)) &&& 0xFFFFFFFF#64)
  have hMidEq : midBv.toNat = mNat := by
    dsimp only [midBv, mNat]
    have h1Eq : ((((a &&& 0xFFFFFFFF#64) * (b &&& 0xFFFFFFFF#64)) >>> 32) +
        (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) &&& 0xFFFFFFFF#64)).toNat =
        ((a.toNat % P) * (b.toNat % P)) / P + ((a.toNat % P) * (b.toNat / P)) % P := by
      rw [BitVec.toNat_add, BitVec.toNat_ushiftRight, hp00Eq, Nat.shiftRight_eq_div_pow,
          BitVec.toNat_and, hp01Eq, hMask32, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt hmPartLt
    rw [BitVec.toNat_add, h1Eq, BitVec.toNat_and, hp10Eq, hMask32,
        Nat.and_two_pow_sub_one_eq_mod]
    exact Nat.mod_eq_of_lt hmLt
  have hLoEq : ((((a &&& 0xFFFFFFFF#64) * (b &&& 0xFFFFFFFF#64)) &&& 0xFFFFFFFF#64) |||
      (midBv <<< 32)).toNat = (mNat % P) * P + ((a.toNat % P) * (b.toNat % P)) % P := by
    rw [BitVec.toNat_or, BitVec.toNat_and, hp00Eq, hMask32, Nat.and_two_pow_sub_one_eq_mod,
        BitVec.toNat_shiftLeft, hMidEq, Nat.shiftLeft_eq]
    change (((a.toNat % P) * (b.toNat % P)) % P) ||| ((mNat * P) % 2 ^ 64) =
      (mNat % P) * P + ((a.toNat % P) * (b.toNat % P)) % P
    rw [hmShiftMod]
    exact or_mul_pow32_eq_add (((a.toNat % P) * (b.toNat % P)) % P) (mNat % P)
      (Nat.mod_lt _ hPosP)
  have hHiEq : (((a >>> 32) * (b >>> 32)) +
      (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) >>> 32) +
      (((a >>> 32) * (b &&& 0xFFFFFFFF#64)) >>> 32) +
      (midBv >>> 32)).toNat =
      (a.toNat / P) * (b.toNat / P) +
        ((a.toNat % P) * (b.toNat / P)) / P +
        ((a.toNat / P) * (b.toNat % P)) / P +
        mNat / P := by
    have hS1 : (((a >>> 32) * (b >>> 32)) +
        (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) >>> 32)).toNat =
        (a.toNat / P) * (b.toNat / P) + ((a.toNat % P) * (b.toNat / P)) / P := by
      rw [BitVec.toNat_add, hp11Eq, BitVec.toNat_ushiftRight, hp01Eq, Nat.shiftRight_eq_div_pow]
      exact Nat.mod_eq_of_lt hh1Lt
    have hS2 : (((a >>> 32) * (b >>> 32)) +
        (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) >>> 32) +
        (((a >>> 32) * (b &&& 0xFFFFFFFF#64)) >>> 32)).toNat =
        (a.toNat / P) * (b.toNat / P) + ((a.toNat % P) * (b.toNat / P)) / P +
          ((a.toNat / P) * (b.toNat % P)) / P := by
      rw [BitVec.toNat_add, hS1, BitVec.toNat_ushiftRight, hp10Eq, Nat.shiftRight_eq_div_pow]
      exact Nat.mod_eq_of_lt hh2Lt
    rw [BitVec.toNat_add, hS2, BitVec.toNat_ushiftRight, hMidEq, Nat.shiftRight_eq_div_pow]
    exact Nat.mod_eq_of_lt hhNatLt
  change (((a >>> 32) * (b >>> 32)) +
      (((a &&& 0xFFFFFFFF#64) * (b >>> 32)) >>> 32) +
      (((a >>> 32) * (b &&& 0xFFFFFFFF#64)) >>> 32) +
      (midBv >>> 32)).toNat * 2 ^ 64 +
    ((((a &&& 0xFFFFFFFF#64) * (b &&& 0xFFFFFFFF#64)) &&& 0xFFFFFFFF#64) |||
      (midBv <<< 32)).toNat = a.toNat * b.toNat
  rw [hHiEq, hLoEq]
  exact hFullId

/-- **Exported Theorem 4 (`funnel_multidtype_plane_a_and_fp64_plane_b_exact`, `Phase V.58`):**
    1. **Extended Four-Dtype Coverage (`{BF16, FP16, FP32, FP64}`):** `funnelBF16`, `funnelFP16`,
       `funnelFP32`, and `funnelFP64` (`eBits = 11, pBits = 52, bias = 1023, wRaw = 64, maxNormalExp = 2046`)
       all satisfy `FunnelFloatFormat.ValidGen` (`7 <= pBits`, `wRaw <= 64`).
    2. **Generalized `Plane-A` + Variable-Width `Plane-B` Full-Domain Bijection (`maxM in {2, 6}`):**
       Under unified `8`-bit exponent bias `141` (`e_top = (mx_exp - bias) + (141 - maxM)` clamped to `[1, 254]`,
       giving `+139` and `1 <= |q_a| <= 7` for `4`-bit `INT4` `subfmt {1, 2, 3}` at `maxM = 2`, and `+135`
       and `1 <= |q_a| <= 127` for `8`-bit `INT8` `subfmt {4, 5, 6, 7}` at `maxM = 6`):
       - Clamped `e_top` always lies in `[1, 254]`, and whenever `1 <= e_top_raw <= 254`, every normal
         float within `maxM` octaves of `mx_exp` (`mx_exp <= exp + maxM`, `exp <= mx_exp`) lands inside
         the active `Plane-A` window (`q_a != 0`) with `scale_a = 2^(e_top - 141) = 2^((mx_exp - bias) - maxM)`;
       - Every active `1 <= |q_a| <= 2^(maxM + 1) - 1` has `m = 31 - clz32(|q_a|) <= maxM` and
         residual bit-width `lo_b = pBits - (31 - clz32(|q_a|)) >= 1`, while `q_a = 0` uses `bw = wRaw`;
       - `funnelGenEncodeElem` and `funnelGenDecodeElem` form a `100%` collision-free full-domain bijection
         across all `2^wRaw` raw bit patterns (including `q_a = 0` sparse lane drops).
    3. **`FP64` Bijective `u8` Biased Block Length (`funnelPlaneBFp64BiasedByte`):**
       On `funnelFP64` (`wRaw = 64, pBits = 52`) for all `maxM <= 6`, every element residual width satisfies
       `46 <= bw_j <= 64`, every `64`-weight block satisfies `2944 <= sum64Widths bw <= 4096` and
       `368 <= funnelPlaneBBlockBytes bw <= 512`, and `funnelPlaneBFp64BiasedByte bw = funnelPlaneBBlockBytes bw - 257` satisfies
       `111 <= byte < 256` and `(BitVec.ofNat 8 byte).toNat + 257 = funnelPlaneBBlockBytes bw` bijectively in `u8`.
    4. **`FP64` `Pass-3` `StickySuperAccI128` Product & Sign-Magnitude Merge Exactness (`Core Rule 14`):**
       For all `|p_w| < 2^53` and `|p_x| < 2^53`, `|p_w * p_x| < 2^106 < 2^126 = u128WindowLimit`,
       unsigned `64 x 64 -> 128` limb multiplication (`mulU64U64ToU128`) produces exact `(hi64, lo64)`
       with `hi64.toNat < 2^42 < 2^62` and exact signed product reconstruction, and `signMagCombineU128`
       merges signed `126`-bit magnitudes in `< 3 * 2^126 < 2^128` with `0` intermediate float rounding. -/
theorem funnel_multidtype_plane_a_and_fp64_plane_b_exact :
    -- (1) Four-dtype `ValidGen` coverage (`BF16`, `FP16`, `FP32`, `FP64`)
    (funnelBF16.ValidGen ∧ funnelFP16.ValidGen ∧ funnelFP32.ValidGen ∧ funnelFP64.ValidGen ∧
     funnelFP64.eBits = 11 ∧ funnelFP64.pBits = 52 ∧ funnelFP64.bias = 1023 ∧
     funnelFP64.wRaw = 64 ∧ funnelFP64.maxNormalExp = 2046) ∧
    -- (2) Generalized `maxM in {2, 6}` unified `EXP8_16` (`exp_bias = 141`) `Plane-A` + `Plane-B` bijection
    (((141 - 2 = 139 ∧ 2 ^ (2 + 1) - 1 = 7) ∧
      (141 - 6 = 135 ∧ 2 ^ (6 + 1) - 1 = 127)) ∧
     (∀ (fmt : FunnelFloatFormat) (maxM mxExp : Nat),
        fmt.ValidGen → (maxM = 2 ∨ maxM = 6) →
        let eTop := funnelUnifiedETopClamp fmt.bias maxM mxExp;
        1 ≤ eTop ∧ eTop ≤ 254 ∧
        (1 ≤ funnelUnifiedETopRaw fmt.bias maxM mxExp →
          funnelUnifiedETopRaw fmt.bias maxM mxExp ≤ 254 →
          (eTop : Int) = ((mxExp : Int) - (fmt.bias : Int)) + (141 - (maxM : Int)) ∧
          (eTop : Int) - 141 = ((mxExp : Int) - (fmt.bias : Int)) - (maxM : Int) ∧
          eTop + fmt.bias + maxM = mxExp + 141 ∧
          (∀ raw : Nat, raw ≠ 0 →
            let exp := extractExp fmt.eBits fmt.pBits raw;
            1 ≤ exp → exp ≤ fmt.maxNormalExp →
            mxExp ≤ exp + maxM → exp ≤ mxExp →
            isInFunnelGenWindow fmt maxM eTop raw = true))) ∧
     (∀ (fmt : FunnelFloatFormat) (maxM : Nat),
        fmt.ValidGen → (maxM = 2 ∨ maxM = 6) →
        let qBound : Int := (2 ^ (maxM + 1) - 1 : Nat);
        ∀ qA : Int, -qBound ≤ qA → qA ≤ qBound →
          let w := funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw;
          1 ≤ w ∧ w ≤ fmt.wRaw ∧ w ≤ 64 ∧
          (qA = 0 → w = fmt.wRaw) ∧
          (qA ≠ 0 →
            let m := 31 - clz32 (BitVec.ofNat 32 qA.natAbs);
            m ≤ maxM ∧ w = fmt.pBits - m ∧ fmt.pBits - maxM ≤ w ∧ 1 ≤ w ∧ w ≤ fmt.pBits)) ∧
     (∀ (fmt : FunnelFloatFormat) (maxM eTop raw : Nat),
        fmt.ValidGen → (maxM = 2 ∨ maxM = 6) → raw < 2 ^ fmt.wRaw →
        let (qA, valBits) := funnelGenEncodeElem fmt maxM eTop raw;
        let w := funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw;
        let qBound : Int := (2 ^ (maxM + 1) - 1 : Nat);
        -qBound ≤ qA ∧ qA ≤ qBound ∧
        valBits < 2 ^ w ∧
        (isInFunnelGenWindow fmt maxM eTop raw = true →
          qA ≠ 0 ∧ 1 ≤ qA.natAbs ∧ qA.natAbs ≤ 2 ^ (maxM + 1) - 1) ∧
        (isInFunnelGenWindow fmt maxM eTop raw = false → qA = 0 ∧ valBits = raw) ∧
        funnelGenDecodeElem fmt maxM eTop qA valBits = some raw ∧
        funnelGenDecodeElem fmt maxM eTop 0 raw = some raw) ∧
     (∀ (fmt : FunnelFloatFormat) (maxM eTop : Nat) (qA : Int) (valBits : Nat),
        fmt.ValidGen → (maxM = 2 ∨ maxM = 6) →
        1 ≤ eTop → eTop ≤ 254 →
        qA ≠ 0 → 1 ≤ qA.natAbs → qA.natAbs ≤ 2 ^ (maxM + 1) - 1 →
        valBits < 2 ^ (funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw) →
        (∀ raw : Nat, funnelGenDecodeElem fmt maxM eTop qA valBits = some raw →
          raw < 2 ^ fmt.wRaw ∧
          isInFunnelGenWindow fmt maxM eTop raw = true ∧
          funnelGenEncodeElem fmt maxM eTop raw = (qA, valBits)))) ∧
    -- (3) `funnelFP64` residual bit-widths (`46..64`), `sum64Widths` (`2944..4096`), `funnelPlaneBBlockBytes` (`368..512`), & `u8` `-257` bijection
    ((∀ (maxM : Nat) (qA : Int), maxM ≤ 6 →
        -(2 ^ (maxM + 1) - 1 : Int) ≤ qA → qA ≤ (2 ^ (maxM + 1) - 1 : Int) →
        let bw := funnelGenResidualBitWidth maxM qA funnelFP64.pBits funnelFP64.wRaw;
        46 ≤ bw ∧ bw ≤ 64) ∧
     (∀ bw : Fin 64 → Nat, (∀ j : Fin 64, 46 ≤ bw j ∧ bw j ≤ 64) →
        2944 ≤ sum64Widths bw ∧ sum64Widths bw ≤ 4096 ∧
        368 ≤ funnelPlaneBBlockBytes bw ∧ funnelPlaneBBlockBytes bw ≤ 512 ∧
        111 ≤ funnelPlaneBFp64BiasedByte bw ∧ funnelPlaneBFp64BiasedByte bw < 256 ∧
        funnelPlaneBFp64BiasedByte bw + 257 = funnelPlaneBBlockBytes bw ∧
        (BitVec.ofNat 8 (funnelPlaneBFp64BiasedByte bw)).toNat = funnelPlaneBFp64BiasedByte bw ∧
        (BitVec.ofNat 8 (funnelPlaneBFp64BiasedByte bw)).toNat + 257 = funnelPlaneBBlockBytes bw)) ∧
    -- (4) `FP64` `Pass-3` `StickySuperAccI128` `< 2^106 < 2^126` product bound & `64x64->128` + sign-magnitude merge
    ((∀ pW pX : Int, pW.natAbs < 2 ^ 53 → pX.natAbs < 2 ^ 53 →
        let (hi64, lo64) := mulU64U64ToU128 (BitVec.ofNat 64 pW.natAbs) (BitVec.ofNat 64 pX.natAbs);
        let prodNeg : Bool := (decide (pW < 0) != decide (pX < 0));
        (pW * pX).natAbs < 2 ^ 106 ∧
        (pW * pX).natAbs < u128WindowLimit ∧
        u128Val hi64.toNat lo64.toNat = (pW * pX).natAbs ∧
        u128Val hi64.toNat lo64.toNat < 2 ^ 106 ∧
        u128Val hi64.toNat lo64.toNat < u128WindowLimit ∧
        hi64.toNat < 2 ^ 42 ∧
        hi64.toNat < 2 ^ 62 ∧
        (if prodNeg then -(u128Val hi64.toNat lo64.toNat : Int)
         else (u128Val hi64.toNat lo64.toNat : Int)) = pW * pX) ∧
     (∀ (negAcc negProd : Bool) (magAcc magProd s : Nat) (K : Int),
        magAcc < 2 ^ 127 → magProd < u128WindowLimit → 0 < K →
        let (negOut, magOut) := signMagCombineU128 negAcc magAcc negProd magProd;
        let signedOut : Int := if negOut then -(magOut : Int) else (magOut : Int);
        let signedExact : Int :=
          (if negAcc then -(magAcc : Int) else (magAcc : Int)) +
          (if negProd then -(magProd : Int) else (magProd : Int));
        magOut < 3 * 2 ^ 126 ∧
        magOut < 2 ^ 128 ∧
        signedOut = signedExact ∧
        rneGridIndex (2 * K) (stickyShr s signedOut) =
          rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) signedExact)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · -- Part 1: Four-dtype `ValidGen`
    exact ⟨funnel_gen_canonical_formats_valid.1,
           funnel_gen_canonical_formats_valid.2.1,
           funnel_gen_canonical_formats_valid.2.2.1,
           funnel_gen_canonical_formats_valid.2.2.2,
           rfl, rfl, rfl, rfl, rfl⟩
  · -- Part 2: Generalized `Plane-A` + `Plane-B` (`maxM in {2, 6}`)
    refine ⟨by decide, ?_, ?_, ?_, ?_⟩
    · intro fmt maxM mxExp _ _
      dsimp only []
      have hClampBnd : 1 ≤ funnelUnifiedETopClamp fmt.bias maxM mxExp ∧
          funnelUnifiedETopClamp fmt.bias maxM mxExp ≤ 254 := by
        unfold funnelUnifiedETopClamp
        dsimp only []
        split
        · omega
        · split <;> omega
      refine ⟨hClampBnd.1, hClampBnd.2, ?_⟩
      intro hRawLo hRawHi
      have hETopEq : (funnelUnifiedETopClamp fmt.bias maxM mxExp : Int) =
          funnelUnifiedETopRaw fmt.bias maxM mxExp := by
        unfold funnelUnifiedETopClamp
        dsimp only []
        have hNotLt1 : ¬ (funnelUnifiedETopRaw fmt.bias maxM mxExp < 1) := by omega
        have hNotGt254 : ¬ (254 < funnelUnifiedETopRaw fmt.bias maxM mxExp) := by omega
        simp only [hNotLt1, hNotGt254, ↓reduceIte]
        omega
      unfold funnelUnifiedETopRaw at hETopEq
      refine ⟨hETopEq, by omega, by omega, ?_⟩
      intro raw hRawNe0 hexp1 hexpMax hBandLo hBandHi
      unfold isInFunnelGenWindow
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      refine ⟨⟨⟨⟨⟨hClampBnd.1, hClampBnd.2⟩, hRawNe0⟩, ⟨hexp1, hexpMax⟩⟩, ?_⟩, ?_⟩ <;> omega
    · intro fmt maxM hFmt hMaxM
      rcases hFmt with ⟨_, hp7, hw64, _⟩
      have hMaxMLe6 : maxM ≤ 6 := by rcases hMaxM with rfl | rfl <;> omega
      have hPowBound : 2 ^ (maxM + 1) ≤ 128 := by rcases hMaxM with rfl | rfl <;> decide
      dsimp only []
      intro qA hqLo hqHi
      by_cases h0 : qA = 0
      · subst h0
        have hW : funnelGenResidualBitWidth maxM 0 fmt.pBits fmt.wRaw = fmt.wRaw := rfl
        rw [hW]
        exact ⟨by omega, Nat.le_refl _, hw64, fun _ => rfl, fun h => False.elim (h rfl)⟩
      · have hqAbsPos : 1 ≤ qA.natAbs := by omega
        have hqAbsLt : qA.natAbs < 2 ^ (maxM + 1) := by omega
        rcases qa_abs_degree maxM qA.natAbs hqAbsPos hqAbsLt with ⟨m, hmLe, hmLo, hmHi⟩
        have hClz : clz32 (BitVec.ofNat 32 qA.natAbs) = 31 - m :=
          clz32_of_two_pow_range m qA.natAbs hmLo hmHi (by omega)
        have hmRec : 31 - clz32 (BitVec.ofNat 32 qA.natAbs) = m := by rw [hClz]; omega
        have hMin : min (31 - clz32 (BitVec.ofNat 32 qA.natAbs)) maxM = m := by rw [hmRec]; omega
        have hW : funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw = fmt.pBits - m := by
          unfold funnelGenResidualBitWidth
          have hqF : (qA == 0) = false := beq_false_of_ne h0
          simp only [hqF, Bool.false_eq_true, ↓reduceIte, hMin]
        rw [hW]
        have hpLeW : fmt.pBits ≤ fmt.wRaw := by omega
        refine ⟨by omega, by omega, by omega, fun h => False.elim (h0 h),
                fun _ => ⟨by rw [hmRec]; exact hmLe, by rw [hmRec], by omega, by omega, by omega⟩⟩
    · intro fmt maxM eTop raw hFmt hMaxM hRawLt
      rcases hFmt with ⟨hwEq, hp7, _, hMaxExp⟩
      have hMaxMLe6 : maxM ≤ 6 := by rcases hMaxM with rfl | rfl <;> omega
      have hRawBits : raw < 2 ^ (1 + fmt.eBits + fmt.pBits) := by rw [← hwEq]; exact hRawLt
      have hBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw hRawBits
      have hsLt : extractSign fmt.eBits fmt.pBits raw < 2 := hBij.1
      have hmLt : extractMan fmt.pBits raw < 2 ^ fmt.pBits := hBij.2.2.1
      have hPackBack := hBij.2.2.2
      by_cases hIn : isInFunnelGenWindow fmt maxM eTop raw = true
      · have hIn' := hIn
        unfold isInFunnelGenWindow at hIn'
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hIn'
        rcases hIn' with ⟨⟨⟨⟨⟨he1, he254⟩, hRawNe0⟩, ⟨hexp1, hexpMax⟩⟩, hBiasLo⟩, hBiasHi⟩
        let m := extractExp fmt.eBits fmt.pBits raw + 141 - (eTop + fmt.bias)
        have hmLeMax : m ≤ maxM := by simp only [m]; omega
        have hloB : fmt.pBits - m + m = fmt.pBits := by omega
        have hmSplit := (packTwoFields_bijection m (fmt.pBits - m)).2 (extractMan fmt.pBits raw) (by
          rw [Nat.add_comm, hloB]; exact hmLt)
        have hManHiEq : extractMan fmt.pBits raw >>> (fmt.pBits - m) =
            (extractMan fmt.pBits raw >>> (fmt.pBits - m)) &&& (2 ^ m - 1) := by
          have : extractMan fmt.pBits raw < 2 ^ m * 2 ^ (fmt.pBits - m) := by
            rw [← Nat.pow_add, Nat.add_comm m _, hloB]; exact hmLt
          rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.mod_eq_of_lt]
          rw [Nat.mul_comm] at this
          exact Nat.div_lt_of_lt_mul this
        have hManHiLt : extractMan fmt.pBits raw >>> (fmt.pBits - m) < 2 ^ m := by
          rw [hManHiEq]; exact hmSplit.1
        have hAqRange : 2 ^ m ≤ (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m)) ∧
            (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m)) < 2 ^ (m + 1) := by
          have hPackAq := (packTwoFields_bijection 1 m).1 1 (extractMan fmt.pBits raw >>> (fmt.pBits - m))
            (by decide) hManHiLt
          have hStep := hPackAq.1
          rw [Nat.one_mul] at hStep
          rw [hStep]
          exact ⟨by omega, by rw [Nat.pow_succ]; omega⟩
        let aq := (1 <<< m) ||| (extractMan fmt.pBits raw >>> (fmt.pBits - m))
        have hAqLeBound : aq ≤ 2 ^ (maxM + 1) - 1 := by
          have hPow : 2 ^ (m + 1) ≤ 2 ^ (maxM + 1) := Nat.pow_le_pow_right (by omega) (by omega)
          omega
        have hAqGe1 : 1 ≤ aq := Nat.le_trans Nat.one_le_two_pow hAqRange.1
        have hClz : clz32 (BitVec.ofNat 32 aq) = 31 - m :=
          clz32_of_two_pow_range m aq hAqRange.1 hAqRange.2 (by omega)
        have hClzRec : 31 - clz32 (BitVec.ofNat 32 aq) = m := by rw [hClz]; omega
        let qA : Int := if extractSign fmt.eBits fmt.pBits raw ≠ 0 then -(aq : Int) else (aq : Int)
        have hqAAbs : qA.natAbs = aq := by unfold qA; split <;> simp
        have hqANe0 : qA ≠ 0 := by unfold qA; split <;> omega
        have hwWidthEq : funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw = fmt.pBits - m := by
          have hqF : (qA == 0) = false := beq_false_of_ne hqANe0
          have hMinM : min m maxM = m := by omega
          unfold funnelGenResidualBitWidth
          simp only [hqF, Bool.false_eq_true, ↓reduceIte, hqAAbs, hClzRec, hMinM]
        have hValLt : extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1) < 2 ^ (fmt.pBits - m) := by
          rw [Nat.and_two_pow_sub_one_eq_mod]
          exact Nat.mod_lt _ (Nat.two_pow_pos _)
        have hAqAnd : aq &&& (2 ^ m - 1) = extractMan fmt.pBits raw >>> (fmt.pBits - m) := by
          have hPackAq := (packTwoFields_bijection 1 m).1 1 (extractMan fmt.pBits raw >>> (fmt.pBits - m))
            (by decide) hManHiLt
          exact hPackAq.2.2.2
        have hManRec : ((aq &&& (2 ^ m - 1)) <<< (fmt.pBits - m)) |||
            (extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1)) = extractMan fmt.pBits raw := by
          rw [hAqAnd, hManHiEq]
          exact hmSplit.2.2
        have hSignRec : (if qA < 0 then 1 else 0) = extractSign fmt.eBits fmt.pBits raw := by
          unfold qA
          by_cases hS : extractSign fmt.eBits fmt.pBits raw = 0
          · have hNotNeg : ¬ ((aq : Int) < 0) := by omega
            simp only [hS, ne_eq, not_true_eq_false, ↓reduceIte, hNotNeg]
          · have hS1 : extractSign fmt.eBits fmt.pBits raw = 1 := by omega
            have hAqNe0 : aq ≠ 0 := by omega
            rw [hS1]
            simp [hAqNe0]
        have hEnc : funnelGenEncodeElem fmt maxM eTop raw =
            (qA, extractMan fmt.pBits raw &&& (2 ^ (fmt.pBits - m) - 1)) := by
          unfold funnelGenEncodeElem
          simp only [hIn, ↓reduceIte]
          rfl
        rw [hEnc]
        dsimp only []
        rw [hwWidthEq]
        have hqALo : -((2 ^ (maxM + 1) - 1 : Nat) : Int) ≤ qA := by unfold qA; split <;> omega
        have hqAHi : qA ≤ ((2 ^ (maxM + 1) - 1 : Nat) : Int) := by unfold qA; split <;> omega
        refine ⟨hqALo, hqAHi, hValLt,
                fun _ => ⟨hqANe0, by rw [hqAAbs]; exact hAqGe1, by rw [hqAAbs]; exact hAqLeBound⟩,
                fun hFalse => (by rw [hIn] at hFalse; cases hFalse), ?_, by simp [funnelGenDecodeElem]⟩
        unfold funnelGenDecodeElem
        simp only [beq_iff_eq, hqANe0, hqAAbs, ↓reduceIte, hClzRec, hSignRec, hManRec]
        have hAq0False : (aq == 0) = false := by simp; omega
        have hAqHiFalse : (decide (aq > 2 ^ (maxM + 1) - 1)) = false := by simp; omega
        have hAqOrF : (aq == 0 || decide (aq > 2 ^ (maxM + 1) - 1)) = false := by
          simp [hAq0False, hAqHiFalse]
        have hGe142 : ¬ (eTop + fmt.bias + m < 142) := by simp only [m]; omega
        have hExpEq : eTop + fmt.bias + m - 141 = extractExp fmt.eBits fmt.pBits raw := by
          simp only [m]; omega
        have hExpCondFalse : (decide (extractExp fmt.eBits fmt.pBits raw < 1) ||
            decide (extractExp fmt.eBits fmt.pBits raw > fmt.maxNormalExp)) = false := by
          simp; omega
        simp only [hAqOrF, hGe142, Bool.false_eq_true, ↓reduceIte, hExpEq, hExpCondFalse, hPackBack]
      · have hEnc : funnelGenEncodeElem fmt maxM eTop raw = (0, raw) := by
          unfold funnelGenEncodeElem
          simp [hIn]
        rw [hEnc]
        dsimp only []
        have hW0 : funnelGenResidualBitWidth maxM 0 fmt.pBits fmt.wRaw = fmt.wRaw := rfl
        rw [hW0]
        refine ⟨by omega, by omega, hRawLt, fun hT => False.elim (hIn hT),
                fun _ => ⟨rfl, rfl⟩, by simp [funnelGenDecodeElem], by simp [funnelGenDecodeElem]⟩
    · intro fmt maxM eTop qA valBits hFmt hMaxM hePos heMax hqNe0 hqAbsPos hqAbsLe hValLt raw hDec
      rcases hFmt with ⟨hwEq, hp7, _, hMaxExp⟩
      have hMaxMLe6 : maxM ≤ 6 := by rcases hMaxM with rfl | rfl <;> omega
      have hPowPos : 1 ≤ 2 ^ (maxM + 1) := Nat.one_le_two_pow
      rcases qa_abs_degree maxM qA.natAbs hqAbsPos (by omega) with ⟨m, hmLeMax, hmLo, hmHi⟩
      have hClz : clz32 (BitVec.ofNat 32 qA.natAbs) = 31 - m :=
        clz32_of_two_pow_range m qA.natAbs hmLo hmHi (by omega)
      have hClzRec : 31 - clz32 (BitVec.ofNat 32 qA.natAbs) = m := by rw [hClz]; omega
      have hwEq' : funnelGenResidualBitWidth maxM qA fmt.pBits fmt.wRaw = fmt.pBits - m := by
        unfold funnelGenResidualBitWidth
        simp [hqNe0, hClzRec, (by omega : min m maxM = m)]
      rw [hwEq'] at hValLt
      unfold funnelGenDecodeElem at hDec
      have hAq0F : (qA.natAbs == 0) = false := by simp; omega
      have hAqHiF : (decide (qA.natAbs > 2 ^ (maxM + 1) - 1)) = false := by simp; omega
      have hAqOrF : (qA.natAbs == 0 || decide (qA.natAbs > 2 ^ (maxM + 1) - 1)) = false := by
        simp [hAq0F, hAqHiF]
      simp only [beq_iff_eq, hqNe0, hClzRec, hAqOrF, Bool.false_eq_true, ↓reduceIte] at hDec
      by_cases hLt142 : eTop + fmt.bias + m < 142
      · simp only [hLt142, ↓reduceIte] at hDec; cases hDec
      · simp only [hLt142, ↓reduceIte] at hDec
        by_cases hOutExp : eTop + fmt.bias + m - 141 < 1 ∨
            eTop + fmt.bias + m - 141 > fmt.maxNormalExp
        · have hOutB : ((decide (eTop + fmt.bias + m - 141 < 1)) ||
              (decide (eTop + fmt.bias + m - 141 > fmt.maxNormalExp))) = true := by
            rcases hOutExp with h | h <;> simp [h]
          simp only [hOutB, ↓reduceIte] at hDec; cases hDec
        · have hInExp : 1 ≤ eTop + fmt.bias + m - 141 ∧
              eTop + fmt.bias + m - 141 ≤ fmt.maxNormalExp := by omega
          have hOutF : ((decide (eTop + fmt.bias + m - 141 < 1)) ||
              (decide (eTop + fmt.bias + m - 141 > fmt.maxNormalExp))) = false := by
            simp only [Bool.or_eq_false_iff, decide_eq_false_iff_not]; omega
          simp only [hOutF, Bool.false_eq_true, ↓reduceIte, Option.some.injEq] at hDec
          let sign := if qA < 0 then 1 else 0
          let expIeee := eTop + fmt.bias + m - 141
          let hiBits := qA.natAbs &&& (2 ^ m - 1)
          let loB := fmt.pBits - m
          let mant := (hiBits <<< loB) ||| valBits
          have hHiLt : hiBits < 2 ^ m := by
            simp only [hiBits]
            rw [Nat.and_two_pow_sub_one_eq_mod]
            exact Nat.mod_lt _ (Nat.two_pow_pos _)
          have hManPack := (packTwoFields_bijection m loB).1 hiBits valBits hHiLt hValLt
          have hManLt : mant < 2 ^ fmt.pBits := by
            have := hManPack.2.1
            rw [show m + loB = fmt.pBits from by simp only [loB]; omega] at this
            exact this
          have hsLt : sign < 2 := by simp only [sign]; split <;> omega
          have hExpLt : expIeee < 2 ^ fmt.eBits := by
            have : fmt.maxNormalExp < 2 ^ fmt.eBits := by
              rw [hMaxExp]; have := Nat.two_pow_pos fmt.eBits; omega
            omega
          have hRawBij := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).2 sign expIeee mant
            hsLt hExpLt hManLt
          have hRawLtW : raw < 2 ^ fmt.wRaw := by rw [← hDec, hwEq]; exact hRawBij.1
          have hNe0 : raw ≠ 0 := by
            intro hZ; subst hZ
            have hE := hRawBij.2.2.1
            rw [hDec, (extract_zero_fields fmt.eBits fmt.pBits).2.1] at hE
            omega
          have hWin : isInFunnelGenWindow fmt maxM eTop raw = true := by
            unfold isInFunnelGenWindow
            rw [← hDec, hRawBij.2.2.1]
            simp only [Bool.and_eq_true, decide_eq_true_eq]
            refine ⟨⟨⟨⟨⟨hePos, heMax⟩, by rw [hDec]; exact hNe0⟩, ⟨hInExp.1, hInExp.2⟩⟩, ?_⟩, ?_⟩ <;> omega
          have hEnc : funnelGenEncodeElem fmt maxM eTop raw = (qA, valBits) := by
            unfold funnelGenEncodeElem
            simp only [hWin, ↓reduceIte]
            rw [← hDec, hRawBij.2.1, hRawBij.2.2.1, hRawBij.2.2.2]
            have hmEq : expIeee + 141 - (eTop + fmt.bias) = m := by simp only [expIeee]; omega
            rw [hmEq]
            have hHiBack : mant >>> loB = hiBits := by
              have hEqMul : mant = hiBits * 2 ^ loB + valBits := hManPack.1
              rw [hEqMul, Nat.shiftRight_eq_div_pow, Nat.mul_comm hiBits _,
                  Nat.mul_add_div (Nat.two_pow_pos loB), Nat.div_eq_of_lt hValLt, Nat.add_zero]
            have hValBack : mant &&& (2 ^ loB - 1) = valBits := hManPack.2.2.2
            have hAqRec : (1 <<< m) ||| hiBits = qA.natAbs := by
              have hMulAq : qA.natAbs = 2 ^ m + hiBits := by
                have hMod : qA.natAbs % 2 ^ m = hiBits := by
                  simp only [hiBits, Nat.and_two_pow_sub_one_eq_mod]
                have hEq := Nat.div_add_mod qA.natAbs (2 ^ m)
                rw [hMod] at hEq
                cases hQ : qA.natAbs / 2 ^ m with
                | zero =>
                  rw [hQ, Nat.mul_zero, Nat.zero_add] at hEq
                  omega
                | succ q' =>
                  cases q' with
                  | zero =>
                    rw [hQ, show 0 + 1 = 1 from rfl, Nat.mul_one] at hEq
                    exact hEq.symm
                  | succ q'' =>
                    have hGe2 : 2 * 2 ^ m ≤ 2 ^ m * (q'' + 2) := by
                      rw [Nat.mul_comm 2 (2 ^ m)]
                      exact Nat.mul_le_mul_left (2 ^ m) (by omega)
                    have hPow2 : 2 ^ (m + 1) = 2 * 2 ^ m := by rw [Nat.pow_succ, Nat.mul_comm]
                    rw [hQ, show q'' + 1 + 1 = q'' + 2 from rfl] at hEq
                    omega
              rw [shiftLeft_or_eq_mul_add 1 hiBits m hHiLt, Nat.one_mul, ← hMulAq]
            rw [hHiBack, hValBack, hAqRec]
            refine Prod.ext ?_ rfl
            simp only [sign]
            by_cases hNeg : qA < 0 <;> simp [hNeg] <;> omega
          exact ⟨hRawLtW, hWin, hEnc⟩
  · -- Part 3: `funnelFP64` residual bit-widths & `funnelPlaneBFp64BiasedByte` `u8` bijection
    constructor
    · intro maxM qA hMaxM _ _
      dsimp only [funnelFP64]
      unfold funnelGenResidualBitWidth
      by_cases h0 : qA = 0
      · simp [h0]
      · have hqF : (qA == 0) = false := beq_false_of_ne h0
        simp only [hqF, Bool.false_eq_true, ↓reduceIte]
        have hMinLe : min (31 - clz32 (BitVec.ofNat 32 qA.natAbs)) maxM ≤ maxM := Nat.min_le_right _ _
        omega
    · intro bw hBw
      have hSum := foldl_range_bounds 64 46 64 bw hBw
      change 46 * 64 ≤ sum64Widths bw ∧ sum64Widths bw ≤ 64 * 64 at hSum
      have hSumLo : 2944 ≤ sum64Widths bw := by omega
      have hSumHi : sum64Widths bw ≤ 4096 := by omega
      dsimp only [funnelPlaneBFp64BiasedByte, funnelPlaneBBlockBytes]
      have hByteLt256 : (sum64Widths bw + 7) / 8 - 257 < 256 := by omega
      have hBvToNat : (BitVec.ofNat 8 ((sum64Widths bw + 7) / 8 - 257)).toNat =
          (sum64Widths bw + 7) / 8 - 257 := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hByteLt256]
      exact ⟨hSumLo, hSumHi, by omega, by omega, by omega, hByteLt256, by omega,
             hBvToNat, by rw [hBvToNat]; omega⟩
  · -- Part 4: `FP64` `Pass-3` `StickySuperAccI128` `< 2^106 < 2^126` & `64x64->128` + sign-magnitude merge
    constructor
    · intro pW pX hwLt hxLt
      dsimp only []
      have hProdAbs : (pW * pX).natAbs < 2 ^ 106 := by
        rw [Int.natAbs_mul]
        have hMul : pW.natAbs * pX.natAbs < 2 ^ 53 * 2 ^ 53 :=
          Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (Nat.le_of_lt hxLt))
            (Nat.mul_lt_mul_of_pos_right hwLt (Nat.two_pow_pos 53))
        rw [← Nat.pow_add] at hMul
        exact hMul
      have h106LtWin : (2 ^ 106 : Nat) < u128WindowLimit := by decide
      have hWin : (pW * pX).natAbs < u128WindowLimit := Nat.lt_trans hProdAbs h106LtWin
      have hwLt64 : pW.natAbs < 2 ^ 64 := Nat.lt_trans hwLt (by decide)
      have hxLt64 : pX.natAbs < 2 ^ 64 := Nat.lt_trans hxLt (by decide)
      let pair := mulU64U64ToU128 (BitVec.ofNat 64 pW.natAbs) (BitVec.ofNat 64 pX.natAbs)
      have hMulExact := mulU64U64ToU128_exact (BitVec.ofNat 64 pW.natAbs) (BitVec.ofNat 64 pX.natAbs)
      dsimp only [] at hMulExact
      rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt hwLt64, Nat.mod_eq_of_lt hxLt64, ← Int.natAbs_mul] at hMulExact
      have hValLt106 : u128Val pair.1.toNat pair.2.toNat < 2 ^ 106 := by
        change u128Val _ _ < 2 ^ 106; rw [hMulExact]; exact hProdAbs
      have hValLtWin : u128Val pair.1.toNat pair.2.toNat < u128WindowLimit :=
        Nat.lt_trans hValLt106 h106LtWin
      have hHiLt42 : pair.1.toNat < 2 ^ 42 := by
        have hLe : pair.1.toNat * 2 ^ 64 ≤ u128Val pair.1.toNat pair.2.toNat :=
          Nat.le_add_right _ _
        have hPow106 : (2 ^ 106 : Nat) = 2 ^ 42 * 2 ^ 64 := by decide
        have hMulLt : pair.1.toNat * 2 ^ 64 < 2 ^ 42 * 2 ^ 64 := by
          rw [← hPow106]; exact Nat.lt_of_le_of_lt hLe hValLt106
        exact Nat.lt_of_mul_lt_mul_right hMulLt
      have hHiLt62 : pair.1.toNat < 2 ^ 62 := Nat.lt_trans hHiLt42 (by decide)
      have hSignRec :
          (if (decide (pW < 0) != decide (pX < 0)) then -(u128Val pair.1.toNat pair.2.toNat : Int)
           else (u128Val pair.1.toNat pair.2.toNat : Int)) = pW * pX := by
        change (if (decide (pW < 0) != decide (pX < 0)) then -(_ : Int) else (_ : Int)) = pW * pX
        rw [hMulExact, Int.natAbs_mul, Int.natCast_mul]
        by_cases hwNeg : pW < 0 <;> by_cases hxNeg : pX < 0
        · have hwEq : (pW.natAbs : Int) = -pW := by omega
          have hxEq : (pX.natAbs : Int) = -pX := by omega
          simp only [hwNeg, hxNeg, decide_true, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
                     hwEq, hxEq, Int.neg_mul_neg]
        · have hwEq : (pW.natAbs : Int) = -pW := by omega
          have hxEq : (pX.natAbs : Int) = pX := by omega
          simp only [hwNeg, hxNeg, decide_true, decide_false,
                     show (true != false) = true by decide, ↓reduceIte,
                     hwEq, hxEq, Int.neg_mul, Int.neg_neg]
        · have hwEq : (pW.natAbs : Int) = pW := by omega
          have hxEq : (pX.natAbs : Int) = -pX := by omega
          simp only [hwNeg, hxNeg, decide_false, decide_true,
                     show (false != true) = true by decide, ↓reduceIte,
                     hwEq, hxEq, Int.mul_neg, Int.neg_neg]
        · have hwEq : (pW.natAbs : Int) = pW := by omega
          have hxEq : (pX.natAbs : Int) = pX := by omega
          simp only [hwNeg, hxNeg, decide_false, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte,
                     hwEq, hxEq]
      exact ⟨hProdAbs, hWin, hMulExact, hValLt106, hValLtWin, hHiLt42, hHiLt62, hSignRec⟩
    · intro negAcc negProd magAcc magProd s K hAccLt hProdLt hKPos
      dsimp only [u128WindowLimit] at hProdLt
      have hPow127 : (2 ^ 127 : Nat) = 2 * 2 ^ 126 := by rw [Nat.pow_succ, Nat.mul_comm]
      have hPow128 : (2 ^ 128 : Nat) = 4 * 2 ^ 126 := by
        rw [show (128 : Nat) = 127 + 1 by rfl, Nat.pow_succ, hPow127,
            Nat.mul_comm (2 * 2 ^ 126) 2, ← Nat.mul_assoc]
      have hSignEq :
          (if (signMagCombineU128 negAcc magAcc negProd magProd).1 then
             -((signMagCombineU128 negAcc magAcc negProd magProd).2 : Int)
           else ((signMagCombineU128 negAcc magAcc negProd magProd).2 : Int)) =
          (if negAcc then -(magAcc : Int) else (magAcc : Int)) +
            (if negProd then -(magProd : Int) else (magProd : Int)) := by
        unfold signMagCombineU128
        cases negAcc <;> cases negProd
        · simp only [beq_self_eq_true, ↓reduceIte, Bool.false_eq_true, Int.natCast_add]
        · simp only [show (false == true) = false by decide, Bool.false_eq_true, ↓reduceIte]
          by_cases hLe : magProd ≤ magAcc <;> simp [hLe] <;> omega
        · simp only [show (true == false) = false by decide, Bool.false_eq_true, ↓reduceIte]
          by_cases hLe : magProd ≤ magAcc <;> simp [hLe] <;> omega
        · simp only [beq_self_eq_true, ↓reduceIte, Int.natCast_add]; omega
      have hRneEq :
          rneGridIndex (2 * K)
            (stickyShr s
              (if (signMagCombineU128 negAcc magAcc negProd magProd).1 then
                 -((signMagCombineU128 negAcc magAcc negProd magProd).2 : Int)
               else ((signMagCombineU128 negAcc magAcc negProd magProd).2 : Int))) =
          rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int))
            ((if negAcc then -(magAcc : Int) else (magAcc : Int)) +
              (if negProd then -(magProd : Int) else (magProd : Int))) := by
        rw [hSignEq]
        exact (rneGridIndex_stickyShr_exact K hKPos s _).symm
      have hMagBounds :
          (signMagCombineU128 negAcc magAcc negProd magProd).2 < 3 * 2 ^ 126 ∧
          (signMagCombineU128 negAcc magAcc negProd magProd).2 < 2 ^ 128 := by
        rw [hPow127] at hAccLt
        rw [hPow128]
        generalize (2 ^ 126 : Nat) = W126 at hAccLt hProdLt ⊢
        have hMagBnd : (signMagCombineU128 negAcc magAcc negProd magProd).2 < 3 * W126 := by
          unfold signMagCombineU128
          cases negAcc <;> cases negProd <;> simp only [beq_self_eq_true,
            show (false == true) = false by decide, show (true == false) = false by decide,
            Bool.false_eq_true, ↓reduceIte]
          · omega
          · split <;> omega
          · split <;> omega
          · omega
        exact ⟨hMagBnd, by omega⟩
      exact ⟨hMagBounds.1, hMagBounds.2, hSignEq, hRneEq⟩

end LosslessSparseInt4.Rdna4SubformatsAndFunnel
