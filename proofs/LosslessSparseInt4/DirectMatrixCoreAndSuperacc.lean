/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.DirectMatrixCoreAndSuperacc
  ==============================================
  Pure `Init`-only Lean `4.35.0` formalization of the BitLock direct `32`-bit
  integer Matrix-Core weight encodings (`subfmt 20` and `subfmt 21`), dtype-matched
  sticky least-significant-bit (`LSB`) integer accumulators, and AMD Zen 4
  `AVX-512 VNNI` (`_mm512_dpbusd_epi32`) unsigned bias-hoisting arithmetic:

    1. **`direct8Oct_eight_octave_mixed_radix_and_fine_zero_exact` (`subfmt 20`):**
       Exact mixed-radix `INT8 + UINT4 + 2-of-4 UINT4` (`256 * q_hi8 + 16 * u_mid4 + u_lo4`)
       bijection on `[-32,768, 32,767]`, base-`256` and base-`16` Horner identities,
       simultaneous zero (`0 <-> (0, 0, 0)`) and fine-zero (`u_lo4 = 0 <-> Q % 16 = 0`)
       alignment, lossless `BF16` `8`-octave (`[-32,640, 32,640]`) and `FP16` `5`-octave
       (`[-32,752, 32,752]`) `clz32` invertibility & injectivity (with automatic `u_lo4 = 0`
       across the top `4` `BF16` octaves), exact `0x00ED9C84` `2`-of-`4` sparse fine-slice
       quad inner-product identity, and `1,936 < 2,048` byte-budget certificate.

    2. **`bf16_sign_mant8_byte_sm_nib_sh_bijection_exact` (`subfmt 21`):**
       Exact `1,552`-byte (`< 2,048` B native `BF16`) sign+mantissa byte `sm_byte = (sign << 7) | mant`
       and `4`-bit exponent-shift nibble `sh_nib` bijection across `e_max == 0` all-zero rows,
       `+0.0` / `-0.0` signed zeros, IEEE-754 subnormals (`exp == 0, mant != 0` via
       `sh_nib = e_eff + 1` when `1 <= e_eff <= 14`), and `15`-octave `BF16` normals
       (`1 <= sh_nib <= 15`), proving both bit-exact IEEE-754 reconstruction and zero-loss
       dyadic integer inner-product scaling.

    3. **`sticky_i64_dtype_matched_rne_exact` (`62`-Bit Sticky `i64` + `(sig24, exp2)` RNE):**
       Hardware bitwise equivalence of `(u >>> s) | ((u & (2^s - 1)) != 0)`, closed-form
       characterization `stickyShr s y = 2 * (y / 2^(s+1)) + [y % 2^(s+1) != 0]`, iterated
       exponent-alignment shift composition `stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y`,
       strict `62`-bit dynamic window invariance (`|prod| < 2^(62+s) -> |stickyShr s prod| < 2^62`),
       exact single-step `(sig24, exp2)` Round-to-Nearest-Even (`RNE`) preservation without
       double rounding across `BF16`, `FP16`, `NVFP4 + BF16`, and `GPTQ`/`AWQ + BF16/FP16`
       (plus explicit refutation of naive intermediate `FP32 -> BF16` double rounding).

    4. **`sticky_lsb_superacc_rne_exact` (`Split-K` & `128`-Bit `2 x u64` Superaccumulator):**
       Exact `Split-K` chunk-partition associativity, multi-chunk sticky shift-and-add invariant
       `c * 2^(d - s) + stickyShr s lo = stickyShr s (c * 2^d + lo)` (`s + 1 <= d`) preserving
       exact `RNE` tie resolution across arbitrarily many chunks and sign cancellations,
       exact signed sub-window tail merging around `+epsilon` / `-epsilon` midpoint ties,
       and `2 x u64` (`128`-bit, zero `256`-bit math) hardware shift-and-sticky compaction
       with `102` guard bits for `FP32` (`BFP24`).

    5. **`vnni_unsigned_bias_hoist_12_8_128_exact` (`AVX-512 VNNI` `+12`/`+8`/`+128` Bias Hoisting):**
       Exact algebraic identity `\sum_k (w_k + B) * x_k - B * (\sum_k x_k) = \sum_k w_k * x_k`
       for unsigned×signed `_mm512_dpbusd_epi32` (`VPDPBUSD`) inner products across `+12`
       (`NVFP4` / `E2M1` signed `[-12..+12]` shifted to `[0..24]` via `16`-byte register LUT),
       `+8` (`INT4` signed `[-8..+7]` shifted to `[0..15]` via bitwise `nib ^ 0x08`), and
       `+128` (`INT8` signed `[-128..+127]` shifted to `[0..255]` via bitwise `byte ^ 0x80`,
       plus dual `UINT8 -> INT8` `-128` shift for `UINT8 × UINT8` cross-limbs), `16`-lane
       `512`-bit `ZMM` reduction + multi-block hoisted `x_sum`, `eo128` `128`-bit lane-packing
       bijection invariance, multi-limb `BFP16`/`BFP24` Horner reconstruction, and strict
       `BitVec 32` (`i32`) and `BitVec 64` (`i64`) two's-complement non-overflow certificates.

  Used by:
    - `LosslessSparseInt4` root library and `LosslessSparseInt4.AxiomAudit`
    - Certifies `engine/src/codec/swizzled_matrix_tiles.rs` (`subfmt 20`, `subfmt 21`),
      `gpu_amd/include/{sticky_int128_accumulator, splitk_epilogue_common}.hpp`, and
      `engine/src/backends/cpu/{avx512_kernels, swizzled_tile_cpu}.rs`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.Sparse2of4AndCoalescing
import LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel

namespace LosslessSparseInt4

/-! ## 0. Shared Euclidean Division & Hardware Bitwise-OR Primitives -/

/-- Characterizes Euclidean integer quotient and remainder uniquely from `y = d * q + r`
    with `0 < d` and `0 <= r < d`. -/
theorem int_ediv_emod_of_eq (y d q r : Int) (hd : 0 < d)
    (hEq : y = d * q + r) (hr0 : 0 ≤ r) (hrLt : r < d) :
    y / d = q ∧ y % d = r := by
  have hdNe : d ≠ 0 := by omega
  have hRewrite : y = r + q * d := by
    rw [Int.mul_comm q d]
    omega
  constructor
  · rw [hRewrite, Int.add_mul_ediv_right r q hdNe, Int.ediv_eq_zero_of_lt hr0 hrLt, Int.zero_add]
  · rw [hRewrite, Int.add_mul_emod_self_right, Int.emod_eq_of_lt hr0 hrLt]

/-- Setting bit `0` via `q ||| 1` on `Nat` increments even numbers by `1` and leaves odd numbers
    unchanged, matching hardware sticky-LSB compaction `lo |= 1`. -/
theorem nat_or_one_eq (q : Nat) :
    (q ||| 1) = (if q % 2 == 0 then q + 1 else q) := by
  have hShift : ((q / 2) <<< 1) ||| 1 = (q / 2) * 2 + 1 :=
    shiftLeft_or_eq_mul_add (q / 2) 1 1 (by decide)
  by_cases hEven : q % 2 = 0
  · have hb : (q % 2 == 0) = true := beq_iff_eq.mpr hEven
    rw [hb]
    simp only [↓reduceIte]
    have hq : q = (q / 2) <<< 1 := by
      rw [Nat.shiftLeft_eq]
      omega
    calc
      q ||| 1 = ((q / 2) <<< 1) ||| 1 := by conv => lhs; rw [hq]
      _ = (q / 2) * 2 + 1 := hShift
      _ = q + 1 := by omega
  · have hb : (q % 2 == 0) = false := beq_false_of_ne hEven
    rw [hb]
    simp only [Bool.false_eq_true, ↓reduceIte]
    have hq : q = ((q / 2) <<< 1) ||| 1 := by
      rw [hShift]
      omega
    calc
      q ||| 1 = (((q / 2) <<< 1) ||| 1) ||| 1 := by conv => lhs; rw [hq]
      _ = ((q / 2) <<< 1) ||| 1 := by
        apply Nat.eq_of_testBit_eq
        intro i
        simp [Nat.testBit_or]
      _ = q := hq.symm

/-! ## 1. Direct-Load `8`-Octave Mixed-Radix Bijection & Fine-Zero (`subfmt 20`) -/

/-- Decompose a `16`-bit signed integer `q16 in [-32768, 32767]` into `subfmt 20` limbs:
    signed `INT8` high slice `qHi8 = q16 >> 8`, dense unsigned `UINT4` middle slice
    `uMid4 = (q16 >> 4) & 0xF`, and sparse unsigned `UINT4` fine slice `uLo4 = q16 & 0xF`. -/
def direct8OctSplit (q16 : Int) : Int × Nat × Nat :=
  let qHi8 : Int := q16 / 256
  let rem8 : Nat := (q16 % 256).toNat
  let uMid4 : Nat := rem8 / 16
  let uLo4 : Nat := rem8 % 16
  (qHi8, uMid4, uLo4)

/-- Direct mixed-radix reconstruction `256 * qHi8 + 16 * uMid4 + uLo4`. -/
def direct8OctReconstruct (qHi8 : Int) (uMid4 uLo4 : Nat) : Int :=
  256 * qHi8 + 16 * (uMid4 : Int) + (uLo4 : Int)

/-- Base-`256` Horner reconstruction `256 * qHi8 + (16 * uMid4 + uLo4)`. -/
def direct8OctHorner256 (qHi8 : Int) (uMid4 uLo4 : Nat) : Int :=
  256 * qHi8 + ((16 * uMid4 + uLo4 : Nat) : Int)

/-- Two-stage base-`16` Horner reconstruction `16 * (16 * qHi8 + uMid4) + uLo4`. -/
def direct8OctHorner16 (qHi8 : Int) (uMid4 uLo4 : Nat) : Int :=
  16 * (16 * qHi8 + (uMid4 : Int)) + (uLo4 : Int)

/-- Encode a raw `BF16` (`eBits=8, pBits=7, maxOct=7`) or `FP16` (`eBits=5, pBits=10, maxOct=4`)
    weight into its signed `16`-bit dyadic integer `Q_16` relative to row `eMax`.
    Both `+0.0` and `-0.0` map to `0`. -/
def direct8OctEncodeOctave (eBits pBits maxOct eMax raw : Nat) : Int :=
  let magMask := 2 ^ (eBits + pBits) - 1
  if (raw &&& magMask) == 0 then 0
  else
    let sign := extractSign eBits pBits raw
    let exp := extractExp eBits pBits raw
    let mant := extractMan pBits raw
    let shift := maxOct - (eMax - exp)
    let sig : Nat := (2 ^ pBits + mant) * (2 ^ shift)
    if sign == 1 then -(sig : Int) else (sig : Int)

/-- Recover exact raw IEEE float bits from `(eMax, q16)` via `32`-bit `clz32` with zero
    per-element exponent bits stored (`0 -> +0.0`). -/
def direct8OctDecodeOctaveClz (eBits pBits maxOct eMax : Nat) (q16 : Int) : Nat :=
  if q16 == 0 || eMax == 0 then 0
  else
    let sign : Nat := if q16 < 0 then 1 else 0
    let absQ : Nat := q16.natAbs
    let shift : Nat := (31 - clz32 (BitVec.ofNat 32 absQ)) - pBits
    let exp : Nat := eMax - (maxOct - shift)
    let mant : Nat := (absQ >>> shift) - (2 ^ pBits)
    packFloatBits eBits pBits sign exp mant

/-- Branchless `subfmt 20` canonical `2`-of-`4` fine-slice quad packer (`swizzled_matrix_tiles.rs`):
    given `4` unsigned `UINT4` nibbles `(u0, u1, u2, u3)` with at most `2` nonzeros, selects one
    canonical `0x00ED9C84` index `k : Fin 6` and packed pair `(a0, a1)` (pairing `0`- or `1`-nonzero
    quads cleanly into `(0, 1)` or `(2, 3)`). -/
def direct8OctPackSparseQuadLo4 (u0 u1 u2 u3 : Nat) : Fin 6 × Nat × Nat :=
  if u2 == 0 && u3 == 0 then (⟨0, by omega⟩, u0, u1)
  else if u1 == 0 && u3 == 0 then (⟨1, by omega⟩, u0, u2)
  else if u1 == 0 && u2 == 0 then (⟨2, by omega⟩, u0, u3)
  else if u0 == 0 && u3 == 0 then (⟨3, by omega⟩, u1, u2)
  else if u0 == 0 && u2 == 0 then (⟨4, by omega⟩, u1, u3)
  else (⟨5, by omega⟩, u2, u3)

/-- Total serialized byte footprint of a `[16 x 64]` `subfmt 20` Wave32 tile:
    `1,024` B (`q_hi8`) + `512` B (`u_mid4`) + `256` B (`u_lo4`) + `128` B (`vidx` selectors)
    + `16` B (`e_top` row exponents) = `1,936` B (`< 2,048` B native `BF16`/`FP16`). -/
def direct8OctTileBytes : Nat :=
  4 * 256 + 2 * 256 + 256 + 128 + 16

/-- Mixed-radix `INT8 + UINT4 + UINT4` bijection, shift/mask equivalence, and zero/fine-zero
    characterization over the entire `16`-bit two's-complement range `[-32768, 32767]`. -/
theorem direct8Oct_mixed_radix_bijection :
    (∀ q16 : Int, -32768 ≤ q16 → q16 ≤ 32767 →
      let (qHi8, uMid4, uLo4) := direct8OctSplit q16;
      -128 ≤ qHi8 ∧ qHi8 ≤ 127 ∧
      uMid4 < 16 ∧ uLo4 < 16 ∧
      uMid4 = ((q16 / 16) % 16).toNat ∧
      uLo4 = (q16 % 16).toNat ∧
      direct8OctReconstruct qHi8 uMid4 uLo4 = q16 ∧
      direct8OctHorner256 qHi8 uMid4 uLo4 = q16 ∧
      direct8OctHorner16 qHi8 uMid4 uLo4 = q16) ∧
    (∀ (qHi8 : Int) (uMid4 uLo4 : Nat),
      -128 ≤ qHi8 → qHi8 ≤ 127 → uMid4 < 16 → uLo4 < 16 →
      let q16 := direct8OctReconstruct qHi8 uMid4 uLo4;
      -32768 ≤ q16 ∧ q16 ≤ 32767 ∧
      direct8OctSplit q16 = (qHi8, uMid4, uLo4) ∧
      (q16 = 0 ↔ (qHi8 = 0 ∧ uMid4 = 0 ∧ uLo4 = 0)) ∧
      (uLo4 = 0 ↔ q16 % 16 = 0)) := by
  refine ⟨?_, ?_⟩
  · intro q16 hLo hHi
    unfold direct8OctSplit direct8OctReconstruct direct8OctHorner256 direct8OctHorner16
    dsimp only []
    have hDivMod256 : 256 * (q16 / 256) + q16 % 256 = q16 := by
      rw [Int.mul_comm]
      exact Int.ediv_mul_add_emod q16 256
    have hMod0 : 0 ≤ q16 % 256 := Int.emod_nonneg q16 (by omega)
    have hModLt : q16 % 256 < 256 := Int.emod_lt_of_pos q16 (by omega)
    let rem8 := (q16 % 256).toNat
    have hRemCast : (rem8 : Int) = q16 % 256 := Int.toNat_of_nonneg hMod0
    have hRemLt : rem8 < 256 := by dsimp [rem8]; omega
    have hRemSplit : 16 * (rem8 / 16) + rem8 % 16 = rem8 := Nat.div_add_mod rem8 16
    have hMidLt : rem8 / 16 < 16 := by omega
    have hLoLt : rem8 % 16 < 16 := Nat.mod_lt rem8 (by omega)
    have hQ16Decomp : q16 = 16 * (16 * (q16 / 256) + ((rem8 / 16 : Nat) : Int)) +
        ((rem8 % 16 : Nat) : Int) := by
      omega
    have hDivMod16 := int_ediv_emod_of_eq q16 16
      (16 * (q16 / 256) + ((rem8 / 16 : Nat) : Int)) ((rem8 % 16 : Nat) : Int)
      (by omega) hQ16Decomp (by omega) (by omega)
    have hDiv16Mod16 := int_ediv_emod_of_eq (q16 / 16) 16
      (q16 / 256) ((rem8 / 16 : Nat) : Int)
      (by omega) hDivMod16.1 (by omega) (by omega)
    refine ⟨by omega, by omega, hMidLt, hLoLt, ?_, ?_, by omega, by omega, by omega⟩
    · rw [hDiv16Mod16.2]
      rfl
    · rw [hDivMod16.2]
      rfl
  · intro qHi8 uMid4 uLo4 hHiLo hHiHi hMidLt hLoLt
    unfold direct8OctReconstruct direct8OctSplit
    dsimp only []
    let q16 : Int := 256 * qHi8 + 16 * (uMid4 : Int) + (uLo4 : Int)
    let rem8 : Nat := 16 * uMid4 + uLo4
    have hRemLt : rem8 < 256 := by dsimp [rem8]; omega
    have hEq256 : q16 = 256 * qHi8 + (rem8 : Int) := by dsimp [q16, rem8]; omega
    have hdm256 := int_ediv_emod_of_eq q16 256 qHi8 (rem8 : Int)
      (by omega) hEq256 (by omega) (by omega)
    have hEq16 : q16 = 16 * (16 * qHi8 + (uMid4 : Int)) + (uLo4 : Int) := by
      dsimp [q16]; omega
    have hdm16 := int_ediv_emod_of_eq q16 16 (16 * qHi8 + (uMid4 : Int)) (uLo4 : Int)
      (by omega) hEq16 (by omega) (by omega)
    have hToNatRem : (q16 % 256).toNat = rem8 := by
      rw [hdm256.2]
      rfl
    refine ⟨by omega, by omega, ?_, ?_, ?_⟩
    · rw [hdm256.1, hToNatRem]
      have hDiv : rem8 / 16 = uMid4 := by dsimp [rem8]; omega
      have hMod : rem8 % 16 = uLo4 := by dsimp [rem8]; omega
      rw [hDiv, hMod]
    · constructor
      · intro hZero
        have : qHi8 = 0 := by omega
        have : uMid4 = 0 := by omega
        have : uLo4 = 0 := by omega
        exact ⟨‹qHi8 = 0›, ‹uMid4 = 0›, ‹uLo4 = 0›⟩
      · rintro ⟨rfl, rfl, rfl⟩
        simp
    · rw [hdm16.2]
      omega

/-- Generalized `clz32` octave encoding/decoding round-trip, dyadic scale identity, and
    top-`4`-octave automatic fine-zero theorem for `subfmt 20` (`pBits + maxOct = 14`,
    covering `BF16` `8`-octave `pBits=7, maxOct=7` and `FP16` `5`-octave `pBits=10, maxOct=4`). -/
theorem direct8Oct_octave_clz_roundtrip_and_scale
    (eBits pBits maxOct eMax raw : Nat)
    (hLayout : pBits + maxOct = 14 ∧ 4 ≤ maxOct ∧ 2 ≤ eBits)
    (hRaw : raw < 2 ^ (1 + eBits + pBits)) :
    (raw = 0 →
      direct8OctEncodeOctave eBits pBits maxOct eMax raw = 0 ∧
      direct8OctDecodeOctaveClz eBits pBits maxOct eMax 0 = 0) ∧
    (raw = (1 <<< (eBits + pBits)) →
      direct8OctEncodeOctave eBits pBits maxOct eMax raw = 0) ∧
    (1 ≤ extractExp eBits pBits raw →
      extractExp eBits pBits raw ≤ eMax →
      eMax < 2 ^ eBits →
      eMax - extractExp eBits pBits raw ≤ maxOct →
      let q16 := direct8OctEncodeOctave eBits pBits maxOct eMax raw
      let sign := extractSign eBits pBits raw
      let exp := extractExp eBits pBits raw
      let mant := extractMan pBits raw
      q16 ≠ 0 ∧
      q16.natAbs ≤ (2 ^ (pBits + 1) - 1) * (2 ^ maxOct) ∧
      -32752 ≤ q16 ∧ q16 ≤ 32752 ∧
      direct8OctDecodeOctaveClz eBits pBits maxOct eMax q16 = raw ∧
      q16 * ((2 ^ eMax : Nat) : Int) =
        signedSignificand sign pBits mant * ((2 ^ (exp + maxOct) : Nat) : Int) ∧
      (eMax - exp ≤ maxOct - 4 → (direct8OctSplit q16).2.2 = 0)) := by
  rcases hLayout with ⟨hSum14, hMaxGe4, _⟩
  refine ⟨?_, ?_, ?_⟩
  · intro h0
    subst h0
    simp [direct8OctEncodeOctave, direct8OctDecodeOctaveClz]
  · intro hNegZero
    subst hNegZero
    unfold direct8OctEncodeOctave
    dsimp only []
    have hMaskEq : ((1 <<< (eBits + pBits)) &&& (2 ^ (eBits + pBits) - 1)) = 0 := by
      rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftLeft_eq, Nat.one_mul, Nat.mod_self]
    simp [hMaskEq]
  · intro hePos heLe heMaxLt hSpan
    dsimp only []
    have hFields := (packFloatBits_extract_bijection eBits pBits).1 raw hRaw
    rcases hFields with ⟨hsLt, _, hmLt, hRawRec⟩
    let sign := extractSign eBits pBits raw
    let exp := extractExp eBits pBits raw
    let mant := extractMan pBits raw
    let shift := maxOct - (eMax - exp)
    let sig : Nat := (2 ^ pBits + mant) * (2 ^ shift)
    have hMagNonZero : (raw &&& (2 ^ (eBits + pBits) - 1)) ≠ 0 := by
      intro hMag0
      rw [Nat.and_two_pow_sub_one_eq_mod] at hMag0
      have hRawEq := (packFloatBits_eq_shift_or eBits pBits sign exp mant (by omega) hmLt).2
      rw [hRawRec] at hRawEq
      have hPowSplit : 2 ^ (eBits + pBits) = (2 ^ eBits) * (2 ^ pBits) := Nat.pow_add 2 eBits pBits
      have hModEq : raw % 2 ^ (eBits + pBits) = exp * 2 ^ pBits + mant := by
        have hLtEP : exp * 2 ^ pBits + mant < 2 ^ (eBits + pBits) := by
          rw [hPowSplit]
          have he1 : exp + 1 ≤ 2 ^ eBits := by omega
          have hm := Nat.mul_le_mul_right (2 ^ pBits) he1
          rw [Nat.add_mul, Nat.one_mul] at hm
          omega
        have hFull : raw = sign * 2 ^ (eBits + pBits) + (exp * 2 ^ pBits + mant) := by
          rw [hRawEq, hPowSplit, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]
        rw [hFull, Nat.mul_comm sign (2 ^ (eBits + pBits)), Nat.mul_add_mod_self_left,
            Nat.mod_eq_of_lt hLtEP]
      rw [hModEq] at hMag0
      have hpPos : 0 < 2 ^ pBits := Nat.two_pow_pos pBits
      have : 0 < exp * 2 ^ pBits := Nat.mul_pos (by omega) hpPos
      omega
    have hbMag : ((raw &&& (2 ^ (eBits + pBits) - 1)) == 0) = false := beq_false_of_ne hMagNonZero
    have hShiftLe : shift ≤ maxOct := by dsimp [shift]; omega
    have hSigPos : 0 < 2 ^ pBits + mant := by
      have := Nat.two_pow_pos pBits
      omega
    have hShiftPos : 0 < 2 ^ shift := Nat.two_pow_pos shift
    have hAbsPos : 0 < sig := Nat.mul_pos hSigPos hShiftPos
    have hAbsLo : 2 ^ (pBits + shift) ≤ sig := by
      dsimp [sig]
      rw [Nat.pow_add]
      exact Nat.mul_le_mul_right (2 ^ shift) (by omega)
    have hAbsHi : sig < 2 ^ (pBits + shift + 1) := by
      dsimp [sig]
      have h1 : 2 ^ pBits + mant < 2 ^ (pBits + 1) := by rw [Nat.pow_succ]; omega
      have hm := Nat.mul_lt_mul_of_pos_right h1 hShiftPos
      have hExp : pBits + 1 + shift = pBits + shift + 1 := by omega
      rw [← Nat.pow_add, hExp] at hm
      exact hm
    have hAbsMax : sig ≤ (2 ^ (pBits + 1) - 1) * (2 ^ maxOct) := by
      dsimp [sig]
      have h1 : 2 ^ pBits + mant ≤ 2 ^ (pBits + 1) - 1 := by rw [Nat.pow_succ]; omega
      have h2 : 2 ^ shift ≤ 2 ^ maxOct := Nat.pow_le_pow_right (by omega) hShiftLe
      exact Nat.mul_le_mul h1 h2
    have hMax32752 : (2 ^ (pBits + 1) - 1) * (2 ^ maxOct) ≤ 32752 := by
      have hProdPow : 2 ^ (pBits + 1) * 2 ^ maxOct = 32768 := by
        rw [← Nat.pow_add]
        have h15 : pBits + 1 + maxOct = 15 := by omega
        calc
          2 ^ (pBits + 1 + maxOct) = 2 ^ 15 := congrArg (2 ^ ·) h15
          _ = 32768 := by decide
      have hPowGe16 : 16 ≤ 2 ^ maxOct := by
        have : 2 ^ 4 ≤ 2 ^ maxOct := Nat.pow_le_pow_right (by omega) hMaxGe4
        omega
      have hSubMul : (2 ^ (pBits + 1) - 1) * (2 ^ maxOct) =
          2 ^ (pBits + 1) * 2 ^ maxOct - 2 ^ maxOct := by
        rw [Nat.sub_mul, Nat.one_mul]
      omega
    have hSigLe32752 : sig ≤ 32752 := Nat.le_trans hAbsMax hMax32752
    have hAbsLt32 : sig < 2 ^ 32 := by omega
    have hBvToNat : (BitVec.ofNat 32 sig).toNat = sig := by
      simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hAbsLt32]
    have hBitLen : bitLen sig = pBits + shift + 1 :=
      bitLen_eq_of_two_pow_range (pBits + shift) sig hAbsLo hAbsHi
    have hClz : clz32 (BitVec.ofNat 32 sig) = 31 - (pBits + shift) := by
      unfold clz32
      rw [hBvToNat, hBitLen]
      omega
    have hShiftRec : (31 - clz32 (BitVec.ofNat 32 sig)) - pBits = shift := by
      rw [hClz]
      omega
    have hExpRec : eMax - (maxOct - shift) = exp := by dsimp [shift]; omega
    have hMantRec : (sig >>> shift) - 2 ^ pBits = mant := by
      rw [Nat.shiftRight_eq_div_pow]
      dsimp [sig]
      rw [Nat.mul_div_cancel (2 ^ pBits + mant) hShiftPos]
      omega
    have hPowId : 2 ^ shift * 2 ^ eMax = 2 ^ (exp + maxOct) := by
      rw [← Nat.pow_add]
      congr 1
      dsimp [shift]
      omega
    have hbEMax0 : (eMax == 0) = false := beq_false_of_ne (by omega)
    have hTop4Div16 : eMax - exp ≤ maxOct - 4 → sig % 16 = 0 := by
      intro hTop4
      have hGe4 : 4 ≤ shift := by dsimp [shift]; omega
      have hSplitShift : shift = (shift - 4) + 4 := by omega
      dsimp [sig]
      rw [hSplitShift, Nat.pow_add]
      have h16 : (2 ^ 4 : Nat) = 16 := rfl
      rw [h16, ← Nat.mul_assoc]
      exact Nat.mul_mod_left _ 16
    by_cases hs1 : sign = 1
    · have hEnc : direct8OctEncodeOctave eBits pBits maxOct eMax raw = -(sig : Int) := by
        unfold direct8OctEncodeOctave
        simp only [hbMag, Bool.false_eq_true, ↓reduceIte]
        change (if sign == 1 then -(sig : Int) else (sig : Int)) = -(sig : Int)
        rw [hs1]
        rfl
      rw [hEnc]
      have hQNe0 : (-(sig : Int)) ≠ 0 := by omega
      have hbQ0 : ((-(sig : Int)) == 0) = false := beq_false_of_ne hQNe0
      have hNeg : (-(sig : Int)) < 0 := by omega
      have hNatAbs : (-(sig : Int)).natAbs = sig := Int.natAbs_neg (sig : Int)
      refine ⟨hQNe0, by rw [hNatAbs]; exact hAbsMax, by omega, by omega, ?_, ?_, ?_⟩
      · unfold direct8OctDecodeOctaveClz
        simp only [hbQ0, hbEMax0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hNeg, hNatAbs, hShiftRec, hExpRec, hMantRec]
        rw [← hs1]
        exact hRawRec
      · change -(sig : Int) * ((2 ^ eMax : Nat) : Int) =
          signedSignificand sign pBits mant * ((2 ^ (exp + maxOct) : Nat) : Int)
        unfold signedSignificand
        rw [hs1]
        simp only [beq_self_eq_true, ↓reduceIte]
        have hMulNat : sig * 2 ^ eMax = (2 ^ pBits + mant) * 2 ^ (exp + maxOct) := by
          dsimp [sig]
          rw [Nat.mul_assoc, hPowId]
        rw [Int.neg_mul, Int.neg_mul]
        apply congrArg Neg.neg
        rw [← Int.natCast_mul, ← Int.natCast_mul, hMulNat]
      · intro hTop4
        have hSplit := (direct8Oct_mixed_radix_bijection).1 (-(sig : Int)) (by omega) (by omega)
        dsimp only [] at hSplit
        rw [hSplit.2.2.2.2.2.1]
        have hMod0 := hTop4Div16 hTop4
        have hSig16 : (sig : Int) = 16 * ((sig / 16 : Nat) : Int) := by omega
        have hNeg16 : (-(sig : Int)) % 16 = 0 := by
          rw [hSig16]
          have : -(16 * ((sig / 16 : Nat) : Int)) = 0 + (-(sig / 16 : Int)) * 16 := by omega
          rw [this, Int.add_mul_emod_self_right]
          rfl
        rw [hNeg16]
        rfl
    · have hs0 : sign = 0 := by omega
      have hbSign1 : (sign == 1) = false := by rw [hs0]; rfl
      have hEnc : direct8OctEncodeOctave eBits pBits maxOct eMax raw = (sig : Int) := by
        unfold direct8OctEncodeOctave
        simp only [hbMag, Bool.false_eq_true, ↓reduceIte]
        change (if sign == 1 then -(sig : Int) else (sig : Int)) = (sig : Int)
        simp [hbSign1]
      rw [hEnc]
      have hQNe0 : (sig : Int) ≠ 0 := by omega
      have hbQ0 : ((sig : Int) == 0) = false := beq_false_of_ne hQNe0
      have hNotNeg : ¬ ((sig : Int) < 0) := by omega
      have hNatAbs : (sig : Int).natAbs = sig := rfl
      refine ⟨hQNe0, by rw [hNatAbs]; exact hAbsMax, by omega, by omega, ?_, ?_, ?_⟩
      · unfold direct8OctDecodeOctaveClz
        simp only [hbQ0, hbEMax0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hNotNeg, hNatAbs, hShiftRec, hExpRec, hMantRec]
        rw [← hs0]
        exact hRawRec
      · change (sig : Int) * ((2 ^ eMax : Nat) : Int) =
          signedSignificand sign pBits mant * ((2 ^ (exp + maxOct) : Nat) : Int)
        unfold signedSignificand
        rw [hs0]
        have hb0 : ((0 : Nat) == 1) = false := rfl
        simp only [hb0, Bool.false_eq_true, ↓reduceIte]
        have hMulNat : sig * 2 ^ eMax = (2 ^ pBits + mant) * 2 ^ (exp + maxOct) := by
          dsimp [sig]
          rw [Nat.mul_assoc, hPowId]
        have hCast : ((sig * 2 ^ eMax : Nat) : Int) =
            (((2 ^ pBits + mant) * 2 ^ (exp + maxOct) : Nat) : Int) :=
          congrArg (fun n : Nat => (n : Int)) hMulNat
        rw [Int.natCast_mul, Int.natCast_mul] at hCast
        exact hCast
      · intro hTop4
        have hSplit := (direct8Oct_mixed_radix_bijection).1 (sig : Int) (by omega) (by omega)
        dsimp only [] at hSplit
        rw [hSplit.2.2.2.2.2.1]
        have hMod0 := hTop4Div16 hTop4
        have hCastMod : (sig : Int) % 16 = ((sig % 16 : Nat) : Int) := rfl
        rw [hCastMod, hMod0]
        rfl

/-- Standalone correctness of `direct8OctPackSparseQuadLo4` on any `4`-lane `UINT4` quad with
    `<= 2` nonzero lanes: emits a valid canonical `0x00ED9C84` selector, `UINT4` operands `< 16`,
    and exact `hwSparseQuadDot = denseQuadDot`. -/
theorem direct8OctPackSparseQuadLo4_spec (l0 l1 l2 l3 : Nat) (x : QuadVec)
    (hl0 : l0 < 16) (hl1 : l1 < 16) (hl2 : l2 < 16) (hl3 : l3 < 16)
    (hNnz : quadNnz ((l0 : Int), (l1 : Int), (l2 : Int), (l3 : Int)) ≤ 2) :
    let p := direct8OctPackSparseQuadLo4 l0 l1 l2 l3
    isCanonical2of4Sel (lut00ED9C84 p.1) = true ∧
    p.2.1 < 16 ∧ p.2.2 < 16 ∧
    hwSparseQuadDot (p.2.1 : Int) (p.2.2 : Int) (lut00ED9C84 p.1) x =
      denseQuadDot ((l0 : Int), (l1 : Int), (l2 : Int), (l3 : Int)) x := by
  dsimp only []
  rcases x with ⟨x0, x1, x2, x3⟩
  have h0 : ∀ h, selIdx0 (lut00ED9C84 ⟨0, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨0, h⟩) = 1 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨0, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨0, by decide⟩) = 0 ∧
      selIdx1 (lut00ED9C84 ⟨0, by decide⟩) = 1 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨0, by decide⟩) = true)
  have h1 : ∀ h, selIdx0 (lut00ED9C84 ⟨1, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨1, h⟩) = 2 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨1, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨1, by decide⟩) = 0 ∧
      selIdx1 (lut00ED9C84 ⟨1, by decide⟩) = 2 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨1, by decide⟩) = true)
  have h2 : ∀ h, selIdx0 (lut00ED9C84 ⟨2, h⟩) = 0 ∧ selIdx1 (lut00ED9C84 ⟨2, h⟩) = 3 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨2, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨2, by decide⟩) = 0 ∧
      selIdx1 (lut00ED9C84 ⟨2, by decide⟩) = 3 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨2, by decide⟩) = true)
  have h3 : ∀ h, selIdx0 (lut00ED9C84 ⟨3, h⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨3, h⟩) = 2 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨3, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨3, by decide⟩) = 1 ∧
      selIdx1 (lut00ED9C84 ⟨3, by decide⟩) = 2 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨3, by decide⟩) = true)
  have h4 : ∀ h, selIdx0 (lut00ED9C84 ⟨4, h⟩) = 1 ∧ selIdx1 (lut00ED9C84 ⟨4, h⟩) = 3 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨4, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨4, by decide⟩) = 1 ∧
      selIdx1 (lut00ED9C84 ⟨4, by decide⟩) = 3 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨4, by decide⟩) = true)
  have h5 : ∀ h, selIdx0 (lut00ED9C84 ⟨5, h⟩) = 2 ∧ selIdx1 (lut00ED9C84 ⟨5, h⟩) = 3 ∧
      isCanonical2of4Sel (lut00ED9C84 ⟨5, h⟩) = true :=
    fun _ => (by decide : selIdx0 (lut00ED9C84 ⟨5, by decide⟩) = 2 ∧
      selIdx1 (lut00ED9C84 ⟨5, by decide⟩) = 3 ∧ isCanonical2of4Sel (lut00ED9C84 ⟨5, by decide⟩) = true)
  unfold quadNnz at hNnz
  dsimp only [] at hNnz
  unfold direct8OctPackSparseQuadLo4
  by_cases z0 : l0 = 0 <;> by_cases z1 : l1 = 0 <;> by_cases z2 : l2 = 0 <;> by_cases z3 : l3 = 0
  · subst z0 z1 z2 z3
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h0 _).1, (h0 _).2.1]; exact ⟨(h0 _).2.2, by omega, by omega, by simp [quadLane]⟩
  · subst z0 z1 z2
    have b3 : (l3 == 0) = false := beq_false_of_ne z3
    simp only [beq_self_eq_true, b3, Bool.and_self, Bool.and_false, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h2 _).1, (h2 _).2.1]; exact ⟨(h2 _).2.2, by omega, hl3, by simp [quadLane]⟩
  · subst z0 z1 z3
    have b2 : (l2 == 0) = false := beq_false_of_ne z2
    simp only [beq_self_eq_true, b2, Bool.and_self, Bool.and_true, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h1 _).1, (h1 _).2.1]; exact ⟨(h1 _).2.2, by omega, hl2, by simp [quadLane]⟩
  · subst z0 z1
    have b2 : (l2 == 0) = false := beq_false_of_ne z2
    have b3 : (l3 == 0) = false := beq_false_of_ne z3
    simp only [beq_self_eq_true, b2, b3, Bool.and_false, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h5 _).1, (h5 _).2.1]; exact ⟨(h5 _).2.2, hl2, hl3, by simp [quadLane]⟩
  · subst z0 z2 z3
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h0 _).1, (h0 _).2.1]; exact ⟨(h0 _).2.2, by omega, hl1, by simp [quadLane]⟩
  · subst z0 z2
    have b1 : (l1 == 0) = false := beq_false_of_ne z1
    have b3 : (l3 == 0) = false := beq_false_of_ne z3
    simp only [beq_self_eq_true, b1, b3, Bool.and_true, Bool.and_false, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h4 _).1, (h4 _).2.1]; exact ⟨(h4 _).2.2, hl1, hl3, by simp [quadLane]⟩
  · subst z0 z3
    have b1 : (l1 == 0) = false := beq_false_of_ne z1
    have b2 : (l2 == 0) = false := beq_false_of_ne z2
    simp only [beq_self_eq_true, b1, b2, Bool.and_true, Bool.and_false, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h3 _).1, (h3 _).2.1]; exact ⟨(h3 _).2.2, hl1, hl2, by simp [quadLane]⟩
  · subst z0
    have bi1 : ((l1 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi2 : ((l2 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi3 : ((l3 : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [bi1, bi2, bi3, Bool.false_eq_true, ↓reduceIte] at hNnz
    omega
  · subst z1 z2 z3
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h0 _).1, (h0 _).2.1]; exact ⟨(h0 _).2.2, hl0, by omega, by simp [quadLane]⟩
  · subst z1 z2
    have b3 : (l3 == 0) = false := beq_false_of_ne z3
    simp only [beq_self_eq_true, b3, Bool.and_self, Bool.and_false, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h2 _).1, (h2 _).2.1]; exact ⟨(h2 _).2.2, hl0, hl3, by simp [quadLane]⟩
  · subst z1 z3
    have b2 : (l2 == 0) = false := beq_false_of_ne z2
    simp only [beq_self_eq_true, b2, Bool.and_true, Bool.false_eq_true,
               ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h1 _).1, (h1 _).2.1]; exact ⟨(h1 _).2.2, hl0, hl2, by simp [quadLane]⟩
  · subst z1
    have bi0 : ((l0 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi2 : ((l2 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi3 : ((l3 : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [bi0, bi2, bi3, Bool.false_eq_true, ↓reduceIte] at hNnz
    omega
  · subst z2 z3
    simp only [beq_self_eq_true, Bool.and_self, ↓reduceIte, hwSparseQuadDot, denseQuadDot]
    rw [(h0 _).1, (h0 _).2.1]; exact ⟨(h0 _).2.2, hl0, hl1, by simp [quadLane]⟩
  · subst z2
    have bi0 : ((l0 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi1 : ((l1 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi3 : ((l3 : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [bi0, bi1, bi3, Bool.false_eq_true, ↓reduceIte] at hNnz
    omega
  · subst z3
    have bi0 : ((l0 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi1 : ((l1 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi2 : ((l2 : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [bi0, bi1, bi2, Bool.false_eq_true, ↓reduceIte] at hNnz
    omega
  · have bi0 : ((l0 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi1 : ((l1 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi2 : ((l2 : Int) == 0) = false := beq_false_of_ne (by omega)
    have bi3 : ((l3 : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [bi0, bi1, bi2, bi3, Bool.false_eq_true, ↓reduceIte] at hNnz
    omega

/-- **Primary Theorem 1 (`direct8Oct_eight_octave_mixed_radix_and_fine_zero_exact`):**
    Complete formal verification of `subfmt 20` (`TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4`):
    1. Exact mixed-radix bijection `[-32768, 32767] <-> [-128, 127] × [0, 15] × [0, 15]` with
       base-`256` and base-`16` Horner reconstruction, simultaneous zero alignment
       (`q16 = 0 <-> (0, 0, 0)`), and fine-zero divisibility (`uLo4 = 0 <-> q16 % 16 = 0`),
    2. Lossless `BF16` `8`-octave (`|Q_16| <= 32,640`) and `FP16` `5`-octave (`|Q_16| <= 32,752`)
       encoding, bit-exact `clz32` invertibility & injectivity over coded normals + `+0.0`,
       dyadic scale identity, and automatic `BF16` top-`4`-octave fine-zero (`Δe <= 3 -> uLo4 = 0`),
    3. Exact `2`-of-`4` sparse fine-slice (`0x00ED9C84`) quad inner-product identity combining
       `256 * dot(qHi8, x) + 16 * dot(uMid4, x) + hwSparseQuadDot(a0, a1, sel, x) = dot(q16, x)`
       whenever `quadNnz uLo <= 2`, plus `direct8OctTileBytes = 1936 < 2048`. -/
theorem direct8Oct_eight_octave_mixed_radix_and_fine_zero_exact :
    -- (1) Full `16`-bit mixed-radix bijection, Horner reconstruction & zero / fine-zero alignment
    ((∀ q16 : Int, -32768 ≤ q16 → q16 ≤ 32767 →
        let (qHi8, uMid4, uLo4) := direct8OctSplit q16;
        -128 ≤ qHi8 ∧ qHi8 ≤ 127 ∧ uMid4 < 16 ∧ uLo4 < 16 ∧
        direct8OctReconstruct qHi8 uMid4 uLo4 = q16 ∧
        direct8OctHorner256 qHi8 uMid4 uLo4 = q16 ∧
        direct8OctHorner16 qHi8 uMid4 uLo4 = q16) ∧
     (∀ (qHi8 : Int) (uMid4 uLo4 : Nat),
        -128 ≤ qHi8 → qHi8 ≤ 127 → uMid4 < 16 → uLo4 < 16 →
        let q16 := direct8OctReconstruct qHi8 uMid4 uLo4;
        -32768 ≤ q16 ∧ q16 ≤ 32767 ∧
        direct8OctSplit q16 = (qHi8, uMid4, uLo4) ∧
        (q16 = 0 ↔ (qHi8 = 0 ∧ uMid4 = 0 ∧ uLo4 = 0)) ∧
        (uLo4 = 0 ↔ q16 % 16 = 0))) ∧
    -- (2) `BF16` `8`-octave lossless round-trip, injectivity & top-`4`-octave fine-zero (`0` -> `0`)
    (direct8OctEncodeOctave 8 7 7 0 0 = 0 ∧
     (∀ eMax raw : Nat, raw < 65536 → 1 ≤ extractExp 8 7 raw →
        extractExp 8 7 raw ≤ eMax → eMax < 256 → eMax - extractExp 8 7 raw ≤ 7 →
        let q16 := direct8OctEncodeOctave 8 7 7 eMax raw;
        q16 ≠ 0 ∧ -32640 ≤ q16 ∧ q16 ≤ 32640 ∧
        direct8OctDecodeOctaveClz 8 7 7 eMax q16 = raw ∧
        (eMax - extractExp 8 7 raw ≤ 3 → (direct8OctSplit q16).2.2 = 0)) ∧
     (∀ eMax raw1 raw2 : Nat,
        raw1 < 65536 → raw2 < 65536 → eMax < 256 →
        (raw1 = 0 ∨ (1 ≤ extractExp 8 7 raw1 ∧ extractExp 8 7 raw1 ≤ eMax ∧ eMax - extractExp 8 7 raw1 ≤ 7)) →
        (raw2 = 0 ∨ (1 ≤ extractExp 8 7 raw2 ∧ extractExp 8 7 raw2 ≤ eMax ∧ eMax - extractExp 8 7 raw2 ≤ 7)) →
        direct8OctEncodeOctave 8 7 7 eMax raw1 = direct8OctEncodeOctave 8 7 7 eMax raw2 →
        raw1 = raw2)) ∧
    -- (3) `FP16` `5`-octave lossless round-trip (`|Q_16| <= 32,752`)
    (∀ eMax raw : Nat, raw < 65536 → 1 ≤ extractExp 5 10 raw →
      extractExp 5 10 raw ≤ eMax → eMax < 32 → eMax - extractExp 5 10 raw ≤ 4 →
      let q16 := direct8OctEncodeOctave 5 10 4 eMax raw;
      q16 ≠ 0 ∧ -32752 ≤ q16 ∧ q16 ≤ 32752 ∧
      direct8OctDecodeOctaveClz 5 10 4 eMax q16 = raw) ∧
    -- (4) Exact `2`-of-`4` sparse `u_lo4` (`0x00ED9C84`) quad inner-product & `1,936 < 2,048` byte budget
    ((∀ (q0 q1 q2 q3 : Int) (x : QuadVec),
        -32768 ≤ q0 ∧ q0 ≤ 32767 →
        -32768 ≤ q1 ∧ q1 ≤ 32767 →
        -32768 ≤ q2 ∧ q2 ≤ 32767 →
        -32768 ≤ q3 ∧ q3 ≤ 32767 →
        let (h0, m0, l0) := direct8OctSplit q0
        let (h1, m1, l1) := direct8OctSplit q1
        let (h2, m2, l2) := direct8OctSplit q2
        let (h3, m3, l3) := direct8OctSplit q3
        quadNnz ((l0 : Int), (l1 : Int), (l2 : Int), (l3 : Int)) ≤ 2 →
        let (k, a0, a1) := direct8OctPackSparseQuadLo4 l0 l1 l2 l3
        isCanonical2of4Sel (lut00ED9C84 k) = true ∧
        a0 < 16 ∧ a1 < 16 ∧
        256 * denseQuadDot (h0, h1, h2, h3) x +
          16 * denseQuadDot ((m0 : Int), (m1 : Int), (m2 : Int), (m3 : Int)) x +
          hwSparseQuadDot (a0 : Int) (a1 : Int) (lut00ED9C84 k) x =
          denseQuadDot (q0, q1, q2, q3) x) ∧
     (direct8OctTileBytes = 1936 ∧ 1936 < 2048)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · constructor
    · intro q16 hLo hHi
      have hb := direct8Oct_mixed_radix_bijection.1 q16 hLo hHi
      exact ⟨hb.1, hb.2.1, hb.2.2.1, hb.2.2.2.1,
             hb.2.2.2.2.2.2.1, hb.2.2.2.2.2.2.2.1, hb.2.2.2.2.2.2.2.2⟩
    · exact direct8Oct_mixed_radix_bijection.2
  · refine ⟨rfl, ?_, ?_⟩
    · intro eMax raw hRaw hePos heLe heMaxLt hSpan
      have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
      have hRaw' : raw < 2 ^ (1 + 8 + 7) := by rw [h65536]; exact hRaw
      have hc := (direct8Oct_octave_clz_roundtrip_and_scale 8 7 7 eMax raw ⟨rfl, by omega, by omega⟩ hRaw').2.2
        hePos heLe (by simpa using heMaxLt) hSpan
      dsimp only [] at hc
      have hBound32640 : (2 ^ (7 + 1) - 1) * (2 ^ 7) = 32640 := by decide
      have habsLe : (direct8OctEncodeOctave 8 7 7 eMax raw).natAbs ≤ 32640 := by
        have h1 := hc.2.1
        rw [hBound32640] at h1
        exact h1
      exact ⟨hc.1, by omega, by omega, hc.2.2.2.2.1, hc.2.2.2.2.2.2⟩
    · intro eMax raw1 raw2 hRaw1 hRaw2 heMaxLt hDom1 hDom2 hEqEnc
      have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
      rcases hDom1 with rfl | ⟨he1Pos, he1Le, hSpan1⟩
      · rcases hDom2 with rfl | ⟨he2Pos, he2Le, hSpan2⟩
        · rfl
        · exfalso
          have hc2 := (direct8Oct_octave_clz_roundtrip_and_scale 8 7 7 eMax raw2 ⟨rfl, by omega, by omega⟩
            (by rw [h65536]; exact hRaw2)).2.2 he2Pos he2Le (by simpa using heMaxLt) hSpan2
          have h0 : direct8OctEncodeOctave 8 7 7 eMax 0 = 0 := rfl
          rw [h0] at hEqEnc
          exact hc2.1 hEqEnc.symm
      · rcases hDom2 with rfl | ⟨he2Pos, he2Le, hSpan2⟩
        · exfalso
          have hc1 := (direct8Oct_octave_clz_roundtrip_and_scale 8 7 7 eMax raw1 ⟨rfl, by omega, by omega⟩
            (by rw [h65536]; exact hRaw1)).2.2 he1Pos he1Le (by simpa using heMaxLt) hSpan1
          have h0 : direct8OctEncodeOctave 8 7 7 eMax 0 = 0 := rfl
          rw [h0] at hEqEnc
          exact hc1.1 hEqEnc
        · have hc1 := (direct8Oct_octave_clz_roundtrip_and_scale 8 7 7 eMax raw1 ⟨rfl, by omega, by omega⟩
            (by rw [h65536]; exact hRaw1)).2.2 he1Pos he1Le (by simpa using heMaxLt) hSpan1
          have hc2 := (direct8Oct_octave_clz_roundtrip_and_scale 8 7 7 eMax raw2 ⟨rfl, by omega, by omega⟩
            (by rw [h65536]; exact hRaw2)).2.2 he2Pos he2Le (by simpa using heMaxLt) hSpan2
          dsimp only [] at hc1 hc2
          rw [← hc1.2.2.2.2.1, hEqEnc, hc2.2.2.2.2.1]
  · intro eMax raw hRaw hePos heLe heMaxLt hSpan
    have h65536 : 2 ^ (1 + 5 + 10) = 65536 := by decide
    have hc := (direct8Oct_octave_clz_roundtrip_and_scale 5 10 4 eMax raw ⟨rfl, by omega, by omega⟩
      (by rw [h65536]; exact hRaw)).2.2 hePos heLe (by simpa using heMaxLt) hSpan
    dsimp only [] at hc
    exact ⟨hc.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2.1⟩
  · refine ⟨?_, by decide⟩
    intro q0 q1 q2 q3 x hq0 hq1 hq2 hq3
    rcases x with ⟨x0, x1, x2, x3⟩
    have hb0 := direct8Oct_mixed_radix_bijection.1 q0 hq0.1 hq0.2
    have hb1 := direct8Oct_mixed_radix_bijection.1 q1 hq1.1 hq1.2
    have hb2 := direct8Oct_mixed_radix_bijection.1 q2 hq2.1 hq2.2
    have hb3 := direct8Oct_mixed_radix_bijection.1 q3 hq3.1 hq3.2
    dsimp only [] at hb0 hb1 hb2 hb3 ⊢
    let h0 := (direct8OctSplit q0).1
    let m0 := (direct8OctSplit q0).2.1
    let l0 := (direct8OctSplit q0).2.2
    let h1 := (direct8OctSplit q1).1
    let m1 := (direct8OctSplit q1).2.1
    let l1 := (direct8OctSplit q1).2.2
    let h2 := (direct8OctSplit q2).1
    let m2 := (direct8OctSplit q2).2.1
    let l2 := (direct8OctSplit q2).2.2
    let h3 := (direct8OctSplit q3).1
    let m3 := (direct8OctSplit q3).2.1
    let l3 := (direct8OctSplit q3).2.2
    intro hNnz
    have hSpec := direct8OctPackSparseQuadLo4_spec l0 l1 l2 l3 (x0, x1, x2, x3)
      hb0.2.2.2.1 hb1.2.2.2.1 hb2.2.2.2.1 hb3.2.2.2.1 hNnz
    dsimp only [] at hSpec
    let p := direct8OctPackSparseQuadLo4 l0 l1 l2 l3
    change isCanonical2of4Sel (lut00ED9C84 p.1) = true ∧
      p.2.1 < 16 ∧ p.2.2 < 16 ∧
      256 * denseQuadDot (h0, h1, h2, h3) (x0, x1, x2, x3) +
        16 * denseQuadDot ((m0 : Int), (m1 : Int), (m2 : Int), (m3 : Int)) (x0, x1, x2, x3) +
        hwSparseQuadDot (p.2.1 : Int) (p.2.2 : Int) (lut00ED9C84 p.1) (x0, x1, x2, x3) =
        denseQuadDot (q0, q1, q2, q3) (x0, x1, x2, x3)
    refine ⟨hSpec.1, hSpec.2.1, hSpec.2.2.1, ?_⟩
    rw [hSpec.2.2.2]
    unfold denseQuadDot
    dsimp only []
    have hRec0 : 256 * h0 + 16 * (m0 : Int) + (l0 : Int) = q0 := hb0.2.2.2.2.2.2.1
    have hRec1 : 256 * h1 + 16 * (m1 : Int) + (l1 : Int) = q1 := hb1.2.2.2.2.2.2.1
    have hRec2 : 256 * h2 + 16 * (m2 : Int) + (l2 : Int) = q2 := hb2.2.2.2.2.2.2.1
    have hRec3 : 256 * h3 + 16 * (m3 : Int) + (l3 : Int) = q3 := hb3.2.2.2.2.2.2.1
    rw [← hRec0, ← hRec1, ← hRec2, ← hRec3]
    simp only [Int.add_mul, Int.mul_add, Int.mul_assoc]
    omega

/-! ## 2. Byte-Aligned Sign-Magnitude + Exponent-Shift Nibble Bijection (`subfmt 21`) -/

/-- Pack `1`-bit `sign` and `7`-bit `BF16` `mant` into `sm_byte = (sign << 7) | mant` (`0..255`). -/
def bf16SignMant8PackSm (sign mant : Nat) : Nat :=
  (sign <<< 7) ||| mant

/-- Unpack `1`-bit `sign` (`(sm_byte >> 7) & 1`) from `sm_byte`. -/
def bf16SignMant8UnpackSign (smByte : Nat) : Nat :=
  (smByte >>> 7) &&& 1

/-- Unpack `7`-bit `mant` (`sm_byte & 0x7F`) from `sm_byte`. -/
def bf16SignMant8UnpackMant (smByte : Nat) : Nat :=
  smByte &&& 0x7F

/-- Encode a raw `16`-bit `BF16` lane into `(smByte, shNib)` (`(s_m, s_h)`) relative to row `eTop`:
    * `eTop == 0` or `(exp == 0 && mant == 0)` (`+0.0` / `-0.0`): `(sign << 7, 0)`,
    * IEEE subnormal (`exp == 0, mant != 0`, valid when `1 <= eTop <= 14`): `((sign << 7) | mant, eTop + 1)`,
    * `15`-octave normal (`1 <= exp <= eTop`, `eTop - exp <= 14`): `((sign << 7) | mant, eTop - exp + 1)`. -/
def bf16SignMant8EncodeLane (eTop raw : Nat) : Nat × Nat :=
  let sign := extractSign 8 7 raw
  let exp := extractExp 8 7 raw
  let mant := extractMan 7 raw
  if eTop == 0 || (exp == 0 && mant == 0) then
    (bf16SignMant8PackSm sign 0, 0)
  else if exp == 0 then
    (bf16SignMant8PackSm sign mant, eTop + 1)
  else
    (bf16SignMant8PackSm sign mant, eTop - exp + 1)

/-- Reconstruct exact raw `16`-bit `BF16` bits from `(eTop, smByte, shNib)`:
    guards `eTop == 0 || shNib == 0` cleanly without underflow, and recovers BOTH `15`-octave
    normals (`1 <= shNib <= eTop`) and IEEE subnormals (`shNib = eTop + 1`, `exp = 0`) via
    the single branchless shift subtraction `exp = (eTop + 1) - shNib`. -/
def bf16SignMant8DecodeRaw (eTop smByte shNib : Nat) : Nat :=
  let sign := bf16SignMant8UnpackSign smByte
  let mant := bf16SignMant8UnpackMant smByte
  if eTop == 0 || shNib == 0 then
    packFloatBits 8 7 sign 0 0
  else
    let exp := (eTop + 1) - shNib
    packFloatBits 8 7 sign exp mant

/-- Reconstruct the exact `subfmt 21` signed dyadic integer significand `Z` at row scale
    `2^(eTop - 148)` (`0` when `eTop == 0` or `shNib == 0`, `(128 + mant) << (15 - shNib)` for
    normals `shNib <= eTop`, and `mant << (16 - shNib)` for IEEE subnormals `shNib = eTop + 1`). -/
def bf16SignMant8DecodeDyadicInt (eTop smByte shNib : Nat) : Int :=
  if eTop == 0 || shNib == 0 then 0
  else
    let sign := bf16SignMant8UnpackSign smByte
    let mant := bf16SignMant8UnpackMant smByte
    let mag : Nat :=
      if shNib ≤ eTop then (128 + mant) * (2 ^ (15 - shNib))
      else mant * (2 ^ (16 - shNib))
    if sign == 1 then -(mag : Int) else (mag : Int)

/-- Exact rational value of any finite `BF16` bit pattern `raw` scaled by `2^134` (`134 = 127 + 7`),
    so subnormals `(sign, 0, mant)` equal `(-1)^sign * 2 * mant` (`mant * 2^-133 * 2^134`) and
    normals `(sign, exp, mant)` equal `(-1)^sign * (128 + mant) * 2^exp` (`0` for `+0.0` and `-0.0`). -/
def bf16ScaledExactInt (raw : Nat) : Int :=
  let sign := extractSign 8 7 raw
  let exp := extractExp 8 7 raw
  let mant := extractMan 7 raw
  let mag : Nat := if exp == 0 then 2 * mant else (128 + mant) * (2 ^ exp)
  if sign == 1 then -(mag : Int) else (mag : Int)

/-- Total serialized byte footprint of a `[16 x 64]` `subfmt 21` Wave32 tile:
    `1,024` B (`sm_byte`) + `512` B (`sh_nib`) + `16` B (`e_top` row exponents) = `1,552` B. -/
def bf16SignMant8TileBytes : Nat :=
  1024 + 512 + 16

/-- Exact `8`-bit `sm_byte` bijection `{0, 1} × {0..127} <-> {0..255}`. -/
theorem bf16_sign_mant8_sm_byte_bijection :
    (∀ sign mant : Nat, sign < 2 → mant < 128 →
      let sm := bf16SignMant8PackSm sign mant
      sm < 256 ∧ bf16SignMant8UnpackSign sm = sign ∧ bf16SignMant8UnpackMant sm = mant) ∧
    (∀ sm : Nat, sm < 256 →
      bf16SignMant8UnpackSign sm < 2 ∧ bf16SignMant8UnpackMant sm < 128 ∧
      bf16SignMant8PackSm (bf16SignMant8UnpackSign sm) (bf16SignMant8UnpackMant sm) = sm) := by
  refine ⟨?_, ?_⟩
  · intro sign mant hs hm
    unfold bf16SignMant8PackSm bf16SignMant8UnpackSign bf16SignMant8UnpackMant
    dsimp only []
    have hArith : (sign <<< 7) ||| mant = sign * 128 + mant :=
      shiftLeft_or_eq_mul_add sign mant 7 hm
    rw [hArith]
    have hTwo1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    have h127 : (0x7F : Nat) = 2 ^ 7 - 1 := rfl
    refine ⟨by omega, ?_, ?_⟩
    · rw [Nat.shiftRight_eq_div_pow, hTwo1, Nat.and_two_pow_sub_one_eq_mod]
      omega
    · rw [h127, Nat.and_two_pow_sub_one_eq_mod]
      omega
  · intro sm hSm
    unfold bf16SignMant8PackSm bf16SignMant8UnpackSign bf16SignMant8UnpackMant
    have hTwo1 : (1 : Nat) = 2 ^ 1 - 1 := rfl
    have h127 : (0x7F : Nat) = 2 ^ 7 - 1 := rfl
    rw [Nat.shiftRight_eq_div_pow, hTwo1, Nat.and_two_pow_sub_one_eq_mod,
        h127, Nat.and_two_pow_sub_one_eq_mod]
    have hsLt : (sm / 128) % 2 < 2 := Nat.mod_lt _ (by omega)
    have hmLt : sm % 128 < 128 := Nat.mod_lt _ (by omega)
    refine ⟨hsLt, hmLt, ?_⟩
    rw [shiftLeft_or_eq_mul_add _ _ 7 hmLt]
    omega

/-- **Primary Theorem 2 (`bf16_sign_mant8_byte_sm_nib_sh_bijection_exact`):**
    Complete formal verification of `subfmt 21` (`TILE_SUBFMT_T5_MEMSAVER_SM8_SH4`, `1,552` B/tile):
    1. Exact `sm_byte` bijection `{0, 1} × {0..127} <-> {0..255}` and `1,552 < 2,048` byte budget,
    2. Explicit `e_max == 0` guard: for any `+0.0` (`0x0000`) or `-0.0` (`0x8000`) in an `eTop = 0`
       row, `bf16SignMant8EncodeLane` emits `shNib = 0`, `bf16SignMant8DecodeRaw` recovers `raw` bit-for-bit
       without exponent underflow, and `bf16SignMant8DecodeDyadicInt` evaluates to `0`,
    3. Full bit-exact round-trip (`bf16SignMant8DecodeRaw = raw`) AND zero-value-loss dyadic scale
       identity (`bf16SignMant8DecodeDyadicInt * 2^eTop = bf16ScaledExactInt raw * 2^14`) across ALL
       four lane classes when `1 <= eTop <= 254`:
       - `+0.0` (`0x0000`) and `-0.0` (`0x8000`),
       - IEEE-754 subnormals (`exp = 0, 1 <= mant <= 127`) whenever `eTop <= 14` (`shNib = eTop + 1 <= 15`),
       - All `15`-octave `BF16` normals (`1 <= exp <= eTop`, `eTop - exp <= 14`, `1 <= shNib <= 15`),
    4. Injectivity of `bf16SignMant8EncodeLane eTop` over the entire supported domain. -/
theorem bf16_sign_mant8_byte_sm_nib_sh_bijection_exact :
    -- (1) `sm_byte` bijection & `1,552 < 2,048` byte budget
    (((∀ sign mant : Nat, sign < 2 → mant < 128 →
         let sm := bf16SignMant8PackSm sign mant
         sm < 256 ∧ bf16SignMant8UnpackSign sm = sign ∧ bf16SignMant8UnpackMant sm = mant) ∧
      (∀ sm : Nat, sm < 256 →
         bf16SignMant8PackSm (bf16SignMant8UnpackSign sm) (bf16SignMant8UnpackMant sm) = sm)) ∧
     (bf16SignMant8TileBytes = 1552 ∧ 1552 < 2048)) ∧
    -- (2) Explicit `e_max == 0` guard on `+0.0` (`0x0000`) and `-0.0` (`0x8000`)
    (∀ raw : Nat, (raw = 0x0000 ∨ raw = 0x8000) →
      let (sm, sh) := bf16SignMant8EncodeLane 0 raw
      sm < 256 ∧ sh = 0 ∧
      bf16SignMant8DecodeRaw 0 sm sh = raw ∧
      bf16SignMant8DecodeDyadicInt 0 sm sh = 0 ∧
      bf16ScaledExactInt raw = 0) ∧
    -- (3) Bit-exact round-trip & zero-loss dyadic scaling across `+0.0`, `-0.0`, subnormals & `15`-octave normals
    (∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 254 → raw < 65536 →
      ((extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
       (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw ∧ eTop ≤ 14) ∨
       (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop ∧ eTop - extractExp 8 7 raw ≤ 14)) →
      let (sm, sh) := bf16SignMant8EncodeLane eTop raw;
      sm < 256 ∧ sh < 16 ∧
      bf16SignMant8DecodeRaw eTop sm sh = raw ∧
      bf16SignMant8DecodeDyadicInt eTop sm sh * ((2 ^ eTop : Nat) : Int) =
        bf16ScaledExactInt raw * ((2 ^ 14 : Nat) : Int)) ∧
    -- (4) Injectivity on the full supported `subfmt 21` lane domain
    (∀ eTop raw1 raw2 : Nat, 1 ≤ eTop → eTop ≤ 254 → raw1 < 65536 → raw2 < 65536 →
      ((extractExp 8 7 raw1 = 0 ∧ extractMan 7 raw1 = 0) ∨
       (extractExp 8 7 raw1 = 0 ∧ 1 ≤ extractMan 7 raw1 ∧ eTop ≤ 14) ∨
       (1 ≤ extractExp 8 7 raw1 ∧ extractExp 8 7 raw1 ≤ eTop ∧ eTop - extractExp 8 7 raw1 ≤ 14)) →
      ((extractExp 8 7 raw2 = 0 ∧ extractMan 7 raw2 = 0) ∨
       (extractExp 8 7 raw2 = 0 ∧ 1 ≤ extractMan 7 raw2 ∧ eTop ≤ 14) ∨
       (1 ≤ extractExp 8 7 raw2 ∧ extractExp 8 7 raw2 ≤ eTop ∧ eTop - extractExp 8 7 raw2 ≤ 14)) →
      bf16SignMant8EncodeLane eTop raw1 = bf16SignMant8EncodeLane eTop raw2 →
      raw1 = raw2) := by
  have hMain : ∀ eTop raw : Nat, 1 ≤ eTop → eTop ≤ 254 → raw < 65536 →
      ((extractExp 8 7 raw = 0 ∧ extractMan 7 raw = 0) ∨
       (extractExp 8 7 raw = 0 ∧ 1 ≤ extractMan 7 raw ∧ eTop ≤ 14) ∨
       (1 ≤ extractExp 8 7 raw ∧ extractExp 8 7 raw ≤ eTop ∧ eTop - extractExp 8 7 raw ≤ 14)) →
      let (sm, sh) := bf16SignMant8EncodeLane eTop raw;
      sm < 256 ∧ sh < 16 ∧
      bf16SignMant8DecodeRaw eTop sm sh = raw ∧
      bf16SignMant8DecodeDyadicInt eTop sm sh * ((2 ^ eTop : Nat) : Int) =
        bf16ScaledExactInt raw * ((2 ^ 14 : Nat) : Int) := by
    intro eTop raw hePos heMax hRaw hCases
    have h65536 : 2 ^ (1 + 8 + 7) = 65536 := by decide
    have hFields := (packFloatBits_extract_bijection 8 7).1 raw (by rw [h65536]; exact hRaw)
    rcases hFields with ⟨hsLt, _, hmLt, hRawRec⟩
    unfold bf16SignMant8EncodeLane bf16ScaledExactInt
    dsimp only []
    generalize extractSign 8 7 raw = sign at hsLt hRawRec ⊢
    generalize extractExp 8 7 raw = exp at hRawRec hCases ⊢
    generalize extractMan 7 raw = mant at hmLt hRawRec hCases ⊢
    have hbETop0 : (eTop == 0) = false := beq_false_of_ne (by omega)
    rcases hCases with ⟨rfl, rfl⟩ | ⟨rfl, hMantPos, heTop14⟩ | ⟨hExpPos, hExpLe, hSpan14⟩
    · -- `+0.0` and `-0.0`
      have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign 0 hsLt (by omega)
      simp only [beq_self_eq_true, Bool.and_self, Bool.or_true, Nat.mul_zero, ↓reduceIte]
      refine ⟨hSmBij.1, by omega, ?_, ?_⟩
      · unfold bf16SignMant8DecodeRaw
        simp only [hbETop0, beq_self_eq_true, Bool.or_true, ↓reduceIte, hSmBij.2.1]
        exact hRawRec
      · unfold bf16SignMant8DecodeDyadicInt
        simp only [beq_self_eq_true, Bool.or_true, ↓reduceIte]
        by_cases hs1 : sign = 1
        · subst hs1; simp
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp [hbS]
    · -- IEEE subnormal (`exp = 0, 1 <= mant <= 127, 1 <= eTop <= 14`)
      have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign mant hsLt hmLt
      have hbMant0 : (mant == 0) = false := beq_false_of_ne (by omega)
      simp only [hbETop0, beq_self_eq_true, hbMant0, Bool.and_false, Bool.or_self,
                 Bool.false_eq_true, ↓reduceIte]
      have hbSh0 : (eTop + 1 == 0) = false := beq_false_of_ne (by omega)
      have hNotLe : ¬ (eTop + 1 ≤ eTop) := by omega
      have hPowSub : 2 ^ (16 - (eTop + 1)) * 2 ^ eTop = 2 * 2 ^ 14 := by
        rw [← Nat.pow_add]
        have h15 : 16 - (eTop + 1) + eTop = 15 := by omega
        calc
          2 ^ (16 - (eTop + 1) + eTop) = 2 ^ 15 := congrArg (2 ^ ·) h15
          _ = 2 * 2 ^ 14 := by decide
      refine ⟨hSmBij.1, by omega, ?_, ?_⟩
      · unfold bf16SignMant8DecodeRaw
        simp only [hbETop0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hSmBij.2.1, hSmBij.2.2, Nat.sub_self]
        exact hRawRec
      · unfold bf16SignMant8DecodeDyadicInt
        simp only [hbETop0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hSmBij.2.1, hSmBij.2.2, hNotLe]
        have hNatMul : (mant * 2 ^ (16 - (eTop + 1))) * 2 ^ eTop = (2 * mant) * 2 ^ 14 := by
          rw [Nat.mul_assoc, hPowSub, ← Nat.mul_assoc, Nat.mul_comm mant 2]
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.neg_mul]
          apply congrArg Neg.neg
          rw [← Int.natCast_mul, ← Int.natCast_mul, hNatMul]
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          rw [← Int.natCast_mul, ← Int.natCast_mul, hNatMul]
    · -- `15`-octave normal (`1 <= exp <= eTop`, `eTop - exp <= 14`)
      have hSmBij := bf16_sign_mant8_sm_byte_bijection.1 sign mant hsLt hmLt
      have hbExp0 : (exp == 0) = false := beq_false_of_ne (by omega)
      simp only [hbETop0, hbExp0, Bool.false_and, Bool.or_self, Bool.false_eq_true, ↓reduceIte]
      have hbSh0 : (eTop - exp + 1 == 0) = false := beq_false_of_ne (by omega)
      have hShLe : eTop - exp + 1 ≤ eTop := by omega
      have hExpRec : (eTop + 1) - (eTop - exp + 1) = exp := by omega
      have hPowNorm : 2 ^ (15 - (eTop - exp + 1)) * 2 ^ eTop = 2 ^ exp * 2 ^ 14 := by
        rw [← Nat.pow_add, ← Nat.pow_add]
        congr 1
        omega
      refine ⟨hSmBij.1, by omega, ?_, ?_⟩
      · unfold bf16SignMant8DecodeRaw
        simp only [hbETop0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hSmBij.2.1, hSmBij.2.2, hExpRec]
        exact hRawRec
      · unfold bf16SignMant8DecodeDyadicInt
        simp only [hbETop0, hbSh0, Bool.or_self, Bool.false_eq_true, ↓reduceIte,
                   hSmBij.2.1, hSmBij.2.2, hShLe]
        have hNatMul : ((128 + mant) * 2 ^ (15 - (eTop - exp + 1))) * 2 ^ eTop =
            ((128 + mant) * 2 ^ exp) * 2 ^ 14 := by
          rw [Nat.mul_assoc, hPowNorm, Nat.mul_assoc]
        by_cases hs1 : sign = 1
        · simp only [hs1, beq_self_eq_true, ↓reduceIte, Int.neg_mul]
          apply congrArg Neg.neg
          rw [← Int.natCast_mul, ← Int.natCast_mul, hNatMul]
        · have hbS : (sign == 1) = false := beq_false_of_ne hs1
          simp only [hbS, Bool.false_eq_true, ↓reduceIte]
          rw [← Int.natCast_mul, ← Int.natCast_mul, hNatMul]
  refine ⟨⟨⟨bf16_sign_mant8_sm_byte_bijection.1, fun sm hSm => (bf16_sign_mant8_sm_byte_bijection.2 sm hSm).2.2⟩,
          by decide⟩, ?_, hMain, ?_⟩
  · intro raw hZeroCases
    rcases hZeroCases with rfl | rfl <;> decide
  · intro eTop raw1 raw2 hePos heMax hRaw1 hRaw2 hDom1 hDom2 hEq
    have hm1 := hMain eTop raw1 hePos heMax hRaw1 hDom1
    have hm2 := hMain eTop raw2 hePos heMax hRaw2 hDom2
    dsimp only [] at hm1 hm2
    have hDec1 : bf16SignMant8DecodeRaw eTop (bf16SignMant8EncodeLane eTop raw1).1 (bf16SignMant8EncodeLane eTop raw1).2 = raw1 :=
      hm1.2.2.1
    have hDec2 : bf16SignMant8DecodeRaw eTop (bf16SignMant8EncodeLane eTop raw2).1 (bf16SignMant8EncodeLane eTop raw2).2 = raw2 :=
      hm2.2.2.1
    rw [← hDec1, hEq, hDec2]

/-! ## 3. Dtype-Matched `62`-Bit Sticky `i64` Window & `(sig24, exp2)` RNE (`sticky_i64_dtype_matched_rne_exact`) -/

/-- Dynamic `62`-bit signed accumulator window bound `2^62`, leaving bit `62` for carry
    renormalization headroom and bit `63` for two's-complement sign inside `i64`. -/
def i64WindowLimit : Nat :=
  2 ^ 62

/-- Signed two's-complement sticky right-shift `(y >> s) | ((y & ((1 << s) - 1)) != 0 ? 1 : 0)`. -/
def stickyShr (s : Nat) (y : Int) : Int :=
  let step : Int := ((2 ^ s : Nat) : Int)
  let q : Int := y / step
  let dropped : Int := y % step
  if dropped == 0 then q
  else if q % 2 == 0 then q + 1 else q

/-- Unsigned hardware bitwise sticky right-shift `(u >>> s) ||| (if (u &&& (2^s - 1)) == 0 then 0 else 1)`. -/
def stickyShrNat (s u : Nat) : Nat :=
  (u >>> s) ||| (if (u &&& (2 ^ s - 1)) == 0 then 0 else 1)

/-- Closed-form characterization of `stickyShr s y` modulo `2^(s + 1)` across ALL signed integers
    `y : Int` (positive, zero, and negative) and ALL shifts `s : Nat` (including `s = 0`). -/
theorem stickyShr_eq_div_two_pow_succ (s : Nat) (y : Int) :
    stickyShr s y =
      2 * (y / ((2 ^ (s + 1) : Nat) : Int)) +
        (if y % ((2 ^ (s + 1) : Nat) : Int) == 0 then 0 else 1) := by
  unfold stickyShr
  dsimp only []
  let P : Int := ((2 ^ s : Nat) : Int)
  have hPPos : 0 < P := by
    dsimp [P]
    exact Int.ofNat_lt.mpr (Nat.two_pow_pos s)
  have hPowSucc : ((2 ^ (s + 1) : Nat) : Int) = 2 * P := by
    rw [Nat.pow_succ, Int.natCast_mul, Int.mul_comm]
    rfl
  rw [hPowSucc]
  change (if y % P == 0 then y / P else if (y / P) % 2 == 0 then y / P + 1 else y / P) =
    2 * (y / (2 * P)) + (if y % (2 * P) == 0 then 0 else 1)
  let m := y / (2 * P)
  let u := y % (2 * P)
  have hdm2P : (2 * P) * m + u = y := by
    rw [Int.mul_comm]
    exact Int.ediv_mul_add_emod y (2 * P)
  have hu0 : 0 ≤ u := Int.emod_nonneg y (by omega)
  have huLt : u < 2 * P := Int.emod_lt_of_pos y (by omega)
  by_cases huLtP : u < P
  · have hyEq : y = P * (2 * m) + u := by
      have : (2 * P) * m = P * (2 * m) := by
        rw [Int.mul_comm 2 P, Int.mul_assoc]
      omega
    have hdmP := int_ediv_emod_of_eq y P (2 * m) u hPPos hyEq hu0 huLtP
    rw [hdmP.1, hdmP.2]
    have hEven : (2 * m) % 2 = 0 := Int.mul_emod_right 2 m
    have hbEven : ((2 * m) % 2 == 0) = true := beq_iff_eq.mpr hEven
    by_cases huZero : u = 0
    · have hbU1 : (u == 0) = true := beq_iff_eq.mpr huZero
      have hbU2 : (y % (2 * P) == 0) = true := beq_iff_eq.mpr huZero
      simp only [hbU1, hbU2, ↓reduceIte, Int.add_zero]
      rfl
    · have hbU1 : (u == 0) = false := beq_false_of_ne huZero
      have hbU2 : (y % (2 * P) == 0) = false := beq_false_of_ne huZero
      simp only [hbU1, hbU2, hbEven, Bool.false_eq_true, ↓reduceIte]
      rfl
  · have hyEq : y = P * (2 * m + 1) + (u - P) := by
      have h1 : P * (2 * m + 1) = (2 * P) * m + P := by
        rw [Int.mul_add, Int.mul_one, ← Int.mul_assoc, Int.mul_comm P 2]
      omega
    have hdmP := int_ediv_emod_of_eq y P (2 * m + 1) (u - P) hPPos hyEq (by omega) (by omega)
    rw [hdmP.1, hdmP.2]
    have hOdd : (2 * m + 1) % 2 = 1 := by
      have := int_ediv_emod_of_eq (2 * m + 1) 2 m 1 (by omega) rfl (by omega) (by omega)
      exact this.2
    have hbOdd : ((2 * m + 1) % 2 == 0) = false := beq_false_of_ne (by omega)
    have huNe0 : u ≠ 0 := by omega
    have hbU2 : (y % (2 * P) == 0) = false := beq_false_of_ne huNe0
    by_cases hup0 : u - P = 0
    · have hb1 : (u - P == 0) = true := beq_iff_eq.mpr hup0
      simp only [hb1, hbU2, Bool.false_eq_true, ↓reduceIte]
      rfl
    · have hb1 : (u - P == 0) = false := beq_false_of_ne hup0
      simp only [hb1, hbOdd, hbU2, Bool.false_eq_true, ↓reduceIte]
      rfl

/-- Hardware bitwise equivalence `(u >>> s) | ((u & (2^s - 1)) != 0)` equals `stickyShr s u`. -/
theorem stickyShrNat_eq_stickyShr (s u : Nat) :
    (stickyShrNat s u : Int) = stickyShr s (u : Int) := by
  unfold stickyShrNat stickyShr
  dsimp only []
  rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod]
  let qNat : Nat := u / 2 ^ s
  let rNat : Nat := u % 2 ^ s
  have hDivCast : (u : Int) / ((2 ^ s : Nat) : Int) = (qNat : Int) := rfl
  have hModCast : (u : Int) % ((2 ^ s : Nat) : Int) = (rNat : Int) := rfl
  change (((qNat ||| (if rNat == 0 then 0 else 1)) : Nat) : Int) =
    (if ((u : Int) % ((2 ^ s : Nat) : Int)) == 0 then (u : Int) / ((2 ^ s : Nat) : Int)
     else if ((u : Int) / ((2 ^ s : Nat) : Int)) % 2 == 0 then
       (u : Int) / ((2 ^ s : Nat) : Int) + 1
     else (u : Int) / ((2 ^ s : Nat) : Int))
  rw [hDivCast, hModCast]
  by_cases hr0 : rNat = 0
  · have hbNat : (rNat == 0) = true := beq_iff_eq.mpr hr0
    have hbInt : ((rNat : Int) == 0) = true := beq_iff_eq.mpr (by omega)
    simp only [hbNat, hbInt, ↓reduceIte]
    have hOr0 : (qNat ||| 0) = qNat := by
      apply Nat.eq_of_testBit_eq
      intro i
      simp
    rw [hOr0]
  · have hbNat : (rNat == 0) = false := beq_false_of_ne hr0
    have hbInt : ((rNat : Int) == 0) = false := beq_false_of_ne (by omega)
    simp only [hbNat, hbInt, Bool.false_eq_true, ↓reduceIte]
    rw [nat_or_one_eq]
    by_cases hEv : qNat % 2 = 0
    · have hbEv1 : (qNat % 2 == 0) = true := beq_iff_eq.mpr hEv
      have hbEv2 : ((qNat : Int) % 2 == 0) = true := beq_iff_eq.mpr (by omega)
      simp only [hbEv1, hbEv2, ↓reduceIte]
      omega
    · have hbEv1 : (qNat % 2 == 0) = false := beq_false_of_ne hEv
      have hbEv2 : ((qNat : Int) % 2 == 0) = false := beq_false_of_ne (by omega)
      simp only [hbEv1, hbEv2, Bool.false_eq_true, ↓reduceIte]

/-- Iterated sticky right-shifts compose without any intermediate bit loss or double-compaction drift:
    `stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y` for ALL `s1, s2 : Nat` and `y : Int`. -/
theorem stickyShr_comp (s1 s2 : Nat) (y : Int) :
    stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y := by
  rcases Nat.eq_zero_or_pos s2 with rfl | hs2Pos
  · simp [stickyShr]
  · rw [stickyShr_eq_div_two_pow_succ s2 (stickyShr s1 y),
        stickyShr_eq_div_two_pow_succ s1 y,
        stickyShr_eq_div_two_pow_succ (s1 + s2) y]
    let P1 : Int := ((2 ^ (s1 + 1) : Nat) : Int)
    let Q2 : Int := ((2 ^ s2 : Nat) : Int)
    have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s1 + 1))
    have hQ2Pos : 0 < Q2 := Int.ofNat_lt.mpr (Nat.two_pow_pos s2)
    have hPow2 : ((2 ^ (s2 + 1) : Nat) : Int) = 2 * Q2 := by
      have hNat : 2 ^ (s2 + 1) = 2 * 2 ^ s2 := by rw [Nat.pow_succ, Nat.mul_comm]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast
      exact hCast
    have hPow12 : ((2 ^ (s1 + s2 + 1) : Nat) : Int) = P1 * Q2 := by
      have hNat : 2 ^ (s1 + s2 + 1) = 2 ^ (s1 + 1) * 2 ^ s2 := by
        have hAdd : s1 + s2 + 1 = (s1 + 1) + s2 := by omega
        rw [hAdd, Nat.pow_add]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast
      exact hCast
    rw [hPow2, hPow12]
    let A := y / P1
    let r1 := y % P1
    let c : Int := if r1 == 0 then 0 else 1
    change 2 * ((2 * A + c) / (2 * Q2)) + (if (2 * A + c) % (2 * Q2) == 0 then 0 else 1) =
      2 * (y / (P1 * Q2)) + (if y % (P1 * Q2) == 0 then 0 else 1)
    have hr1_0 : 0 ≤ r1 := Int.emod_nonneg y (by omega)
    have hr1_lt : r1 < P1 := Int.emod_lt_of_pos y hP1Pos
    have hdm1 : P1 * A + r1 = y := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
    let q := A / Q2
    let a := A % Q2
    have ha0 : 0 ≤ a := Int.emod_nonneg A (by omega)
    have haLt : a < Q2 := Int.emod_lt_of_pos A hQ2Pos
    have hdmA : Q2 * q + a = A := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod A Q2
    have hcBound : 0 ≤ c ∧ c ≤ 1 := by
      dsimp [c]; split <;> omega
    have h2AcEq : 2 * A + c = (2 * Q2) * q + (2 * a + c) := by
      calc
        2 * A + c = 2 * (Q2 * q + a) + c := by rw [hdmA]
        _ = (2 * Q2) * q + (2 * a + c) := by rw [Int.mul_add, ← Int.mul_assoc, Int.add_assoc]
    have hdmLeft := int_ediv_emod_of_eq (2 * A + c) (2 * Q2) q (2 * a + c)
      (by omega) h2AcEq (by omega) (by omega)
    have hyEq : y = (P1 * Q2) * q + (P1 * a + r1) := by
      calc
        y = P1 * A + r1 := hdm1.symm
        _ = P1 * (Q2 * q + a) + r1 := by rw [← hdmA]
        _ = (P1 * Q2) * q + (P1 * a + r1) := by rw [Int.mul_add, ← Int.mul_assoc, Int.add_assoc]
    have hPar0 : 0 ≤ P1 * a + r1 :=
      Int.add_nonneg (Int.mul_nonneg (by omega) ha0) hr1_0
    have hParLt : P1 * a + r1 < P1 * Q2 := by
      have hm := Int.mul_le_mul_of_nonneg_left (by omega : a + 1 ≤ Q2) (by omega : 0 ≤ P1)
      rw [Int.mul_add, Int.mul_one] at hm
      omega
    have hdmRight := int_ediv_emod_of_eq y (P1 * Q2) q (P1 * a + r1)
      (Int.mul_pos hP1Pos hQ2Pos) hyEq hPar0 hParLt
    rw [hdmLeft.1, hdmLeft.2, hdmRight.1, hdmRight.2]
    by_cases haZero : a = 0
    · rw [haZero]
      simp only [Int.mul_zero, Int.zero_add]
      by_cases hrZero : r1 = 0
      · have hb1 : (r1 == 0) = true := beq_iff_eq.mpr hrZero
        simp only [c, hb1, ↓reduceIte]
        rfl
      · have hb1 : (r1 == 0) = false := beq_false_of_ne hrZero
        simp only [c, hb1, Bool.false_eq_true, ↓reduceIte]
        rfl
    · have haPos : 1 ≤ a := by omega
      have hLeftNe : 2 * a + c ≠ 0 := by omega
      have hRightNe : P1 * a + r1 ≠ 0 := by
        have hm := Int.mul_le_mul_of_nonneg_left haPos (by omega : 0 ≤ P1)
        omega
      simp only [beq_false_of_ne hLeftNe, beq_false_of_ne hRightNe, Bool.false_eq_true, ↓reduceIte]

/-- **Universal Sticky-LSB RNE Preservation Theorem (`rneGridIndex_stickyShr_exact`):**
    For EVERY even positive half-ULP `2 * K` (`0 < K`), EVERY shift `s : Nat`, and EVERY `y : Int`,
    rounding `stickyShr s y` at half-ULP `2 * K` produces the EXACT same IEEE-754 RNE grid index
    as rounding the uncompacted integer `y` at half-ULP `(2 * K) * 2^s` — including on exact ties! -/
theorem rneGridIndex_stickyShr_exact (K : Int) (hKPos : 0 < K) (s : Nat) (y : Int) :
    rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) y =
      rneGridIndex (2 * K) (stickyShr s y) := by
  rw [stickyShr_eq_div_two_pow_succ s y]
  unfold rneGridIndex
  dsimp only []
  let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
  have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
  have hP1Split : P1 = 2 * ((2 ^ s : Nat) : Int) := by
    have hNat : 2 ^ (s + 1) = 2 * 2 ^ s := by rw [Nat.pow_succ, Nat.mul_comm]
    have hCast := congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast
    exact hCast
  have hStepLeft : 2 * ((2 * K) * ((2 ^ s : Nat) : Int)) = (2 * K) * P1 := by
    calc
      2 * ((2 * K) * ((2 ^ s : Nat) : Int))
        = (2 * K) * (2 * ((2 ^ s : Nat) : Int)) := by
          rw [← Int.mul_assoc 2 (2 * K), Int.mul_comm 2 (2 * K), Int.mul_assoc]
      _ = (2 * K) * P1 := by rw [← hP1Split]
  have hHalfLeft : (2 * K) * ((2 ^ s : Nat) : Int) = K * P1 := by
    calc
      (2 * K) * ((2 ^ s : Nat) : Int)
        = K * (2 * ((2 ^ s : Nat) : Int)) := by rw [Int.mul_comm 2 K, Int.mul_assoc]
      _ = K * P1 := by rw [← hP1Split]
  let A := y / P1
  let b := y % P1
  let c : Int := if b == 0 then 0 else 1
  have hb0 : 0 ≤ b := Int.emod_nonneg y (by omega)
  have hbLt : b < P1 := Int.emod_lt_of_pos y hP1Pos
  have hdmY : P1 * A + b = y := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod y P1
  let q := A / (2 * K)
  let a := A % (2 * K)
  have ha0 : 0 ≤ a := Int.emod_nonneg A (by omega)
  have haLt : a < 2 * K := Int.emod_lt_of_pos A (by omega)
  have hdmA : (2 * K) * q + a = A := by
    rw [Int.mul_comm]; exact Int.ediv_mul_add_emod A (2 * K)
  have hcBound : 0 ≤ c ∧ c ≤ 1 := by dsimp [c]; split <;> omega
  have hyFull : y = ((2 * K) * P1) * q + (P1 * a + b) := by
    calc
      y = P1 * A + b := hdmY.symm
      _ = P1 * ((2 * K) * q + a) + b := by rw [← hdmA]
      _ = ((2 * K) * P1) * q + (P1 * a + b) := by
        rw [Int.mul_add, ← Int.mul_assoc, Int.mul_comm P1 (2 * K), Int.add_assoc]
  have hRemLeft0 : 0 ≤ P1 * a + b :=
    Int.add_nonneg (Int.mul_nonneg (by omega) ha0) hb0
  have hRemLeftLt : P1 * a + b < (2 * K) * P1 := by
    have hm := Int.mul_le_mul_of_nonneg_left (by omega : a + 1 ≤ 2 * K) (by omega : 0 ≤ P1)
    rw [Int.mul_add, Int.mul_one, Int.mul_comm P1 (2 * K)] at hm
    omega
  have hdmLeft := int_ediv_emod_of_eq y ((2 * K) * P1) q (P1 * a + b)
    (Int.mul_pos (by omega) hP1Pos) hyFull hRemLeft0 hRemLeftLt
  have hRightFull : 2 * A + c = (2 * (2 * K)) * q + (2 * a + c) := by
    calc
      2 * A + c = 2 * ((2 * K) * q + a) + c := by rw [hdmA]
      _ = (2 * (2 * K)) * q + (2 * a + c) := by rw [Int.mul_add, ← Int.mul_assoc, Int.add_assoc]
  have hdmRight := int_ediv_emod_of_eq (2 * A + c) (2 * (2 * K)) q (2 * a + c)
    (by omega) hRightFull (by omega) (by omega)
  change (if y % (2 * ((2 * K) * ((2 ^ s : Nat) : Int))) < (2 * K) * ((2 ^ s : Nat) : Int) then
            y / (2 * ((2 * K) * ((2 ^ s : Nat) : Int)))
          else if (2 * K) * ((2 ^ s : Nat) : Int) < y % (2 * ((2 * K) * ((2 ^ s : Nat) : Int))) then
            y / (2 * ((2 * K) * ((2 ^ s : Nat) : Int))) + 1
          else if (y / (2 * ((2 * K) * ((2 ^ s : Nat) : Int)))) % 2 == 0 then
            y / (2 * ((2 * K) * ((2 ^ s : Nat) : Int)))
          else y / (2 * ((2 * K) * ((2 ^ s : Nat) : Int))) + 1) =
        (if (2 * A + c) % (2 * (2 * K)) < 2 * K then (2 * A + c) / (2 * (2 * K))
         else if 2 * K < (2 * A + c) % (2 * (2 * K)) then (2 * A + c) / (2 * (2 * K)) + 1
         else if ((2 * A + c) / (2 * (2 * K))) % 2 == 0 then (2 * A + c) / (2 * (2 * K))
         else (2 * A + c) / (2 * (2 * K)) + 1)
  rw [hStepLeft, hHalfLeft, hdmLeft.1, hdmLeft.2, hdmRight.1, hdmRight.2]
  by_cases haLtK : a < K
  · have hL : P1 * a + b < K * P1 := by
      have hm := Int.mul_le_mul_of_nonneg_left (by omega : a + 1 ≤ K) (by omega : 0 ≤ P1)
      rw [Int.mul_add, Int.mul_one, Int.mul_comm P1 K] at hm
      omega
    have hR : 2 * a + c < 2 * K := by omega
    simp [hL, hR]
  · by_cases haGtK : K < a
    · have hL : K * P1 < P1 * a + b := by
        have hm := Int.mul_le_mul_of_nonneg_left (by omega : K + 1 ≤ a) (by omega : 0 ≤ P1)
        rw [Int.mul_add, Int.mul_one, Int.mul_comm P1 K] at hm
        omega
      have hNL : ¬ (P1 * a + b < K * P1) := by omega
      have hR : 2 * K < 2 * a + c := by omega
      have hNR : ¬ (2 * a + c < 2 * K) := by omega
      simp [hNL, hL, hNR, hR]
    · have haEqK : a = K := by omega
      rw [haEqK, Int.mul_comm P1 K]
      by_cases hbZero : b = 0
      · have hbb : (b == 0) = true := beq_iff_eq.mpr hbZero
        have hc0 : c = 0 := by simp [c, hbb]
        rw [hbZero, hc0, Int.add_zero, Int.add_zero]
        simp only [Int.lt_irrefl, ↓reduceIte]
      · have hbb : (b == 0) = false := beq_false_of_ne hbZero
        have hc1 : c = 1 := by simp [c, hbb]
        rw [hc1]
        have hNL : ¬ (K * P1 + b < K * P1) := by omega
        have hGL : K * P1 < K * P1 + b := by omega
        have hNR : ¬ (2 * K + 1 < 2 * K) := by omega
        have hGR : 2 * K < 2 * K + 1 := by omega
        simp [hNL, hGL, hNR, hGR]

/-- Strict dynamic window bound: for ANY `W >= 1` and `s : Nat`, if `|prod| < 2^(W + s)`,
    then `|stickyShr s prod| < 2^W` (sticky LSB `| 1` NEVER overflows `2^W - 1` into `2^W`!). -/
theorem stickyShr_window_bound (W s : Nat) (hW : 1 ≤ W) (prod : Int)
    (hBound : prod.natAbs < 2 ^ (W + s)) :
    (stickyShr s prod).natAbs < 2 ^ W := by
  rcases Nat.eq_zero_or_pos s with rfl | hsPos
  · simpa [stickyShr] using hBound
  · rw [stickyShr_eq_div_two_pow_succ s prod]
    let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
    let M : Int := ((2 ^ (W - 1) : Nat) : Int)
    have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
    have hMPos : 0 < M := Int.ofNat_lt.mpr (Nat.two_pow_pos (W - 1))
    have hLimProd : ((2 ^ (W + s) : Nat) : Int) = M * P1 := by
      have hNat : 2 ^ (W + s) = 2 ^ (W - 1) * 2 ^ (s + 1) := by
        have hAdd : W + s = (W - 1) + (s + 1) := by omega
        rw [hAdd, Nat.pow_add]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast
      exact hCast
    have hLimWin : ((2 ^ W : Nat) : Int) = 2 * M := by
      have hNat : 2 ^ W = 2 * 2 ^ (W - 1) := by
        have hw : W = (W - 1) + 1 := by omega
        calc
          2 ^ W = 2 ^ ((W - 1) + 1) := congrArg (2 ^ ·) hw
          _ = 2 * 2 ^ (W - 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      have hCast := congrArg (fun n : Nat => (n : Int)) hNat
      rw [Int.natCast_mul] at hCast
      exact hCast
    have hProdLo : -(M * P1) < prod := by
      have h1 : (prod.natAbs : Int) < ((2 ^ (W + s) : Nat) : Int) := Int.ofNat_lt.mpr hBound
      rw [hLimProd] at h1
      omega
    have hProdHi : prod < M * P1 := by
      have h1 : (prod.natAbs : Int) < ((2 ^ (W + s) : Nat) : Int) := Int.ofNat_lt.mpr hBound
      rw [hLimProd] at h1
      omega
    let q := prod / P1
    let r := prod % P1
    have hr0 : 0 ≤ r := Int.emod_nonneg prod (by omega)
    have hrLt : r < P1 := Int.emod_lt_of_pos prod hP1Pos
    have hdm : P1 * q + r = prod := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod prod P1
    have hqHi : q ≤ M - 1 := by
      by_cases hLe : q ≤ M - 1
      · exact hLe
      · exfalso
        have hm := Int.mul_le_mul_of_nonneg_left (by omega : M ≤ q) (by omega : 0 ≤ P1)
        rw [Int.mul_comm P1 M] at hm
        omega
    have hqLo : -M ≤ q := by
      by_cases hGe : -M ≤ q
      · exact hGe
      · exfalso
        have hm := Int.mul_le_mul_of_nonneg_left (by omega : q ≤ -M - 1) (by omega : 0 ≤ P1)
        have hNegId : P1 * (-M - 1) = -(M * P1) - P1 := by
          have hSub : -M - 1 = -(M + 1) := by omega
          rw [hSub, Int.mul_neg, Int.mul_add, Int.mul_one, Int.mul_comm P1 M]
          omega
        rw [hNegId] at hm
        omega
    have hNotExactNeg : ¬ (q = -M ∧ r = 0) := by
      rintro ⟨hqEq, hrEq⟩
      rw [hqEq, hrEq, Int.mul_neg, Int.mul_comm P1 M, Int.add_zero] at hdm
      omega
    let val := 2 * q + (if r == 0 then (0 : Int) else 1)
    have hValLo : -(2 * M) < val := by
      dsimp [val]
      by_cases hrZero : r = 0
      · have hb : (r == 0) = true := beq_iff_eq.mpr hrZero
        simp only [hb, ↓reduceIte, Int.add_zero]
        have hqStrict : -M < q := by
          by_cases hEq : q = -M
          · exact False.elim (hNotExactNeg ⟨hEq, hrZero⟩)
          · omega
        omega
      · have hb : (r == 0) = false := beq_false_of_ne hrZero
        simp only [hb, Bool.false_eq_true, ↓reduceIte]
        omega
    have hValHi : val < 2 * M := by
      dsimp [val]
      split <;> omega
    apply Int.ofNat_lt.mp
    rw [hLimWin]
    change (val.natAbs : Int) < 2 * M
    omega

/-- **Primary Theorem 3 (`sticky_i64_dtype_matched_rne_exact`):**
    Complete formal verification of the dtype-matched `62`-bit dynamic sticky `i64` window
    and integer `(sig24, exp2)` Round-to-Nearest-Even (`RNE`) epilogue (`BF16`, `FP16`,
    `NVFP4 + BF16`, `GPTQ`/`AWQ + BF16/FP16`):
    1. Hardware bitwise identity `(u >>> s) | ((u & (2^s - 1)) != 0) = stickyShr s u` and
       iterated exponent-alignment shift invariance `stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y`,
    2. Strict `62`-bit `i64` dynamic window non-overflow (`|prod| < 2^(62 + s) -> |stickyShr s prod| < 2^62`),
    3. **Exact `(sig24, exp2)` Post-Scale RNE Without Double Rounding:** For ANY `acc` in the
       `62`-bit window (`|acc| < 2^62`), ANY `24`-bit post-scale `sig24 < 2^24`, and ANY even
       target half-ULP `2 * K > 0` (`BF16` `54` guard bits, `FP16` `51` guard bits, `FP32` `38` guard bits),
       compacting `acc * sig24` into `acc62 = stickyShr 24 (acc * sig24)` stays strictly inside
       `(-2^62, 2^62)` AND produces the EXACT same `RNE` output as single-step infinite-precision
       `rneGridIndex ((2 * K) * 2^24) (acc * sig24)`,
    4. **Refutation of Naive Intermediate `FP32 -> BF16` Double Rounding:** At concrete witness
       `z = 16,973,823` (`2^24 + 2^17 + 2^16 - 1`), rounding first to `FP32` (`rneGridIndex 1`)
       and then to `BF16` (`rneGridIndex 65536`) yields `130`, whereas single-step exact `BF16` RNE
       (`rneGridIndex 65536 z`) AND sticky-compacted `BF16` RNE (`rneGridIndex 2 (stickyShr 15 z)`)
       both yield `129` (`130 != 129`),
    5. **Dtype-Matched `BFP16` Dot-Product Exactness Bound:** Over `K <= 65,536` columns of `24`-bit
       weights (`|w| < 2^23`) and `16`-bit `BFP16` activations (`|x| < 2^15`), `65536 * (2^23 - 1) * (2^15 - 1) < i64WindowLimit`. -/
theorem sticky_i64_dtype_matched_rne_exact :
    -- (1) Bitwise hardware equivalence & iterated exponent-alignment shift composition
    ((∀ s u : Nat, (stickyShrNat s u : Int) = stickyShr s (u : Int)) ∧
     (∀ s1 s2 : Nat, ∀ y : Int, stickyShr s2 (stickyShr s1 y) = stickyShr (s1 + s2) y)) ∧
    -- (2) Strict `62`-bit dynamic window non-overflow
    (∀ s : Nat, ∀ prod : Int, prod.natAbs < 2 ^ (62 + s) →
      (stickyShr s prod).natAbs < i64WindowLimit) ∧
    -- (3) `(sig24, exp2)` post-scale compaction + single-step RNE exactness (`0` double rounding)
    (∀ (acc : Int) (sig24 : Nat) (K : Int),
      acc.natAbs < i64WindowLimit →
      sig24 < 2 ^ 24 →
      0 < K →
      let prod : Int := acc * (sig24 : Int);
      let acc62 : Int := stickyShr 24 prod;
      acc62.natAbs < i64WindowLimit ∧
      rneGridIndex (2 * K) acc62 =
        rneGridIndex ((2 * K) * ((2 ^ 24 : Nat) : Int)) prod) ∧
    -- (4) Concrete double-rounding witness (`FP32 -> BF16` = `130` vs. exact & sticky `BF16` = `129`)
    (let zWitness : Int := 16973823;
     let fp32Rounded : Int := 2 * rneGridIndex 1 zWitness;
     rneGridIndex 65536 fp32Rounded = 130 ∧
     rneGridIndex 65536 zWitness = 129 ∧
     rneGridIndex 2 (stickyShr 15 zWitness) = 129 ∧
     rneGridIndex 65536 fp32Rounded ≠ rneGridIndex 65536 zWitness) ∧
    -- (5) Dtype-matched `BFP16` (`K <= 65536`) single-window non-overflow & guard-bit counts
    (65536 * (2 ^ 23 - 1) * (2 ^ 15 - 1) < i64WindowLimit ∧
     62 - 8 = 54 ∧ 62 - 11 = 51 ∧ 62 - 24 = 38) := by
  refine ⟨⟨stickyShrNat_eq_stickyShr, stickyShr_comp⟩, ?_, ?_, by decide, by decide⟩
  · intro s prod hBound
    unfold i64WindowLimit
    exact stickyShr_window_bound 62 s (by omega) prod hBound
  · intro acc sig24 K hAcc hSig hKPos
    dsimp only []
    unfold i64WindowLimit at hAcc ⊢
    have hProdLt : (acc * (sig24 : Int)).natAbs < 2 ^ (62 + 24) := by
      rw [Int.natAbs_mul, Int.natAbs_natCast, Nat.pow_add]
      exact Nat.mul_lt_mul_of_lt_of_lt hAcc hSig
    exact ⟨stickyShr_window_bound 62 24 (by omega) (acc * (sig24 : Int)) hProdLt,
           (rneGridIndex_stickyShr_exact K hKPos 24 (acc * (sig24 : Int))).symm⟩

/-! ## 4. Generalized Multi-Chunk / `Split-K` & `128`-Bit (`2 x u64`) Sticky Superaccumulator -/

/-- Infinite-precision integer sum of dyadic chunks `(c_k, e_k)` representing `\sum c_k * 2^e_k`. -/
def exactChunkSum : List (Int × Nat) → Int
  | [] => 0
  | (c, e) :: rest => c * ((2 ^ e : Nat) : Int) + exactChunkSum rest

/-- Sum of `Split-K` partial chunk lists. -/
def exactSplitKSum : List (List (Int × Nat)) → Int
  | [] => 0
  | part :: rest => exactChunkSum part + exactSplitKSum rest

/-- Exact infinite-precision sum of a multi-step superaccumulator schedule `(c_k, e_k, sNext_k)`. -/
def exactScheduleSum : List (Int × Nat × Nat) → Int :=
  fun steps => steps.foldl (fun acc (c, e, _) => c * ((2 ^ e : Nat) : Int) + acc) 0

/-- Single multi-chunk sticky superaccumulator step: shifts incoming chunk `(c, e)` relative to
    current `exp`, adds to `acc`, and compacts by `sNext` bits via `stickyShr sNext`. -/
def superaccStep (st : Int × Nat) (step : Int × Nat × Nat) : Int × Nat :=
  let (acc, exp) := st
  let (c, e, sNext) := step
  (stickyShr sNext (c * ((2 ^ (e - exp) : Nat) : Int) + acc), exp + sNext)

/-- Schedule validity predicate: each incoming chunk exponent `e` is at least `exp`, and once any
    bits have been compacted into the sticky bit (`exp > 0`), `e >= exp + 1` (strictly above the
    sticky bit position). -/
def ValidSuperaccSchedule : Nat → List (Int × Nat × Nat) → Prop
  | _, [] => True
  | exp, (_, e, sNext) :: rest =>
    exp ≤ e ∧ (exp = 0 ∨ exp + 1 ≤ e) ∧ ValidSuperaccSchedule (exp + sNext) rest

/-- Signed sub-window tail merge when `(acc, exp)` is exact and a sub-LSB chunk `|cSmall| < 2^d`
    (`d = exp - eSmall >= 1`) arrives: preserves exact sign of sub-LSB perturbation around midpoints! -/
def mergeSubwindowTail (acc cSmall : Int) : Int :=
  if cSmall == 0 then 2 * acc
  else if 0 < cSmall then 2 * acc + 1
  else 2 * acc - 1

/-- Unsigned `128`-bit integer value represented by a `2 x u64` register pair `(hi64, lo64)`. -/
def u128Val (hi64 lo64 : Nat) : Nat :=
  hi64 * (2 ^ 64) + lo64

/-- Pure `64`-bit (`2 x u64`, zero `256`-bit math) hardware shift-and-sticky-LSB compaction for
    `1 <= s <= 63`: shifts `(hi64, lo64)` right by `s` bits and sets `lo |= (dropped != 0)`. -/
def u128StickyShrPair (s hi64 lo64 : Nat) : Nat × Nat :=
  let maskS := 2 ^ s - 1
  let dropped := lo64 &&& maskS
  let carryFromHi := (hi64 &&& maskS) <<< (64 - s)
  let loShifted := (lo64 >>> s) ||| carryFromHi
  let loSticky := loShifted ||| (if dropped == 0 then 0 else 1)
  let hiShifted := hi64 >>> s
  (hiShifted, loSticky)

/-- `exactChunkSum` distributes additively across chunk concatenation (`Split-K` associativity). -/
theorem exactChunkSum_append (xs ys : List (Int × Nat)) :
    exactChunkSum (xs ++ ys) = exactChunkSum xs + exactChunkSum ys := by
  induction xs with
  | nil => simp [exactChunkSum]
  | cons hd tl ih =>
    rcases hd with ⟨c, e⟩
    simp only [List.cons_append, exactChunkSum, ih]
    omega

/-- Flattening any `Split-K` partition `parts : List (List (Int × Nat))` preserves exact sum. -/
theorem exactSplitKSum_eq_flatten (parts : List (List (Int × Nat))) :
    exactSplitKSum parts = exactChunkSum parts.flatten := by
  induction parts with
  | nil => rfl
  | cons p ps ih =>
    simp only [exactSplitKSum, List.flatten_cons, exactChunkSum_append, ih]

/-- **Core Multi-Chunk Sticky Addition-and-Shift Identity (`stickyShr_add_aligned_exact`):**
    Adding ANY integer `c` (positive, zero, or negative!) shifted above the sticky bit (`s + 1 <= d`)
    commutes with `stickyShr s`:
    `c * 2^(d - s) + stickyShr s lo = stickyShr s (c * 2^d + lo)`. -/
theorem stickyShr_add_aligned_exact (c lo : Int) (s d : Nat) (hd : s + 1 ≤ d) :
    c * ((2 ^ (d - s) : Nat) : Int) + stickyShr s lo =
      stickyShr s (c * ((2 ^ d : Nat) : Int) + lo) := by
  rw [stickyShr_eq_div_two_pow_succ s lo,
      stickyShr_eq_div_two_pow_succ s (c * ((2 ^ d : Nat) : Int) + lo)]
  let P1 : Int := ((2 ^ (s + 1) : Nat) : Int)
  have hP1Pos : 0 < P1 := Int.ofNat_lt.mpr (Nat.two_pow_pos (s + 1))
  have hP1Ne : P1 ≠ 0 := by omega
  have hPowD : ((2 ^ d : Nat) : Int) = ((2 ^ (d - (s + 1)) : Nat) : Int) * P1 := by
    have hNat : 2 ^ d = 2 ^ (d - (s + 1)) * 2 ^ (s + 1) := by
      rw [← Nat.pow_add]
      congr 1
      omega
    have hCast := congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast
    exact hCast
  have hPowDS : ((2 ^ (d - s) : Nat) : Int) = 2 * ((2 ^ (d - (s + 1)) : Nat) : Int) := by
    have hNat : 2 ^ (d - s) = 2 * 2 ^ (d - (s + 1)) := by
      have hEq : d - s = (d - (s + 1)) + 1 := by omega
      calc
        2 ^ (d - s) = 2 ^ ((d - (s + 1)) + 1) := congrArg (2 ^ ·) hEq
        _ = 2 * 2 ^ (d - (s + 1)) := by rw [Nat.pow_succ, Nat.mul_comm]
    have hCast := congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast
    exact hCast
  have hShiftTerm : c * ((2 ^ d : Nat) : Int) + lo =
      lo + (c * ((2 ^ (d - (s + 1)) : Nat) : Int)) * P1 := by
    rw [hPowD, ← Int.mul_assoc, Int.add_comm]
  change c * ((2 ^ (d - s) : Nat) : Int) +
      (2 * (lo / P1) + (if lo % P1 == 0 then 0 else 1)) =
    2 * ((c * ((2 ^ d : Nat) : Int) + lo) / P1) +
      (if (c * ((2 ^ d : Nat) : Int) + lo) % P1 == 0 then 0 else 1)
  rw [hShiftTerm,
      Int.add_mul_ediv_right lo _ hP1Ne,
      Int.add_mul_emod_self_right,
      hPowDS]
  have hTwoAssoc : c * (2 * ((2 ^ (d - (s + 1)) : Nat) : Int)) =
      2 * (c * ((2 ^ (d - (s + 1)) : Nat) : Int)) := by
    rw [← Int.mul_assoc, Int.mul_comm c 2, Int.mul_assoc]
  rw [hTwoAssoc]
  omega

/-- Inductive multi-chunk superaccumulator invariant: from any state `(acc, exp)` with
    `acc = stickyShr exp yPrev`, folding any `ValidSuperaccSchedule exp steps` produces
    `accFinal = stickyShr expFinal (finalExactSum)`. -/
theorem superacc_foldl_invariant (steps : List (Int × Nat × Nat)) :
    ∀ (yPrev acc : Int) (exp : Nat),
      acc = stickyShr exp yPrev →
      ValidSuperaccSchedule exp steps →
      let (accFinal, expFinal) := steps.foldl superaccStep (acc, exp)
      let yFinal := steps.foldl (fun s (c, e, _) => c * ((2 ^ e : Nat) : Int) + s) yPrev
      accFinal = stickyShr expFinal yFinal := by
  induction steps with
  | nil =>
    intro yPrev acc exp hInv _
    exact hInv
  | cons hd tl ih =>
    rcases hd with ⟨c, e, sNext⟩
    intro yPrev acc exp hInv hValid
    rcases hValid with ⟨hGe, hOrd, hRest⟩
    dsimp only [List.foldl, superaccStep]
    have hStepInv : stickyShr sNext (c * ((2 ^ (e - exp) : Nat) : Int) + acc) =
        stickyShr (exp + sNext) (c * ((2 ^ e : Nat) : Int) + yPrev) := by
      rcases hOrd with rfl | hGt
      · simp only [Nat.sub_zero, Nat.zero_add] at *
        have hAccEq : acc = yPrev := by simpa [stickyShr] using hInv
        rw [hAccEq]
      · rw [hInv, stickyShr_add_aligned_exact c yPrev exp e hGt, stickyShr_comp exp sNext]
    exact ih (c * ((2 ^ e : Nat) : Int) + yPrev)
      (stickyShr sNext (c * ((2 ^ (e - exp) : Nat) : Int) + acc))
      (exp + sNext) hStepInv hRest

/-- Exact sub-window signed tail merge equivalence: `mergeSubwindowTail acc cSmall` equals
    `stickyShr (d - 1) (acc * 2^d + cSmall)` whenever `1 <= d` and `|cSmall| < 2^d`. -/
theorem mergeSubwindowTail_eq_stickyShr (acc cSmall : Int) (d : Nat)
    (hd : 1 ≤ d) (hSmall : cSmall.natAbs < 2 ^ d) :
    mergeSubwindowTail acc cSmall =
      stickyShr (d - 1) (acc * ((2 ^ d : Nat) : Int) + cSmall) := by
  rw [stickyShr_eq_div_two_pow_succ (d - 1)]
  have hSubAdd : d - 1 + 1 = d := by omega
  rw [hSubAdd]
  unfold mergeSubwindowTail
  let D : Int := ((2 ^ d : Nat) : Int)
  have hDPos : 0 < D := Int.ofNat_lt.mpr (Nat.two_pow_pos d)
  have hAbsInt : (cSmall.natAbs : Int) < D := Int.ofNat_lt.mpr hSmall
  by_cases hc0 : cSmall = 0
  · subst hc0
    have hdm := int_ediv_emod_of_eq (acc * D + 0) D acc 0 hDPos (by rw [Int.mul_comm]) (by omega) hDPos
    change (if ((0 : Int) == 0) then 2 * acc else _) =
      2 * ((acc * D + 0) / D) + (if (acc * D + 0) % D == 0 then 0 else 1)
    rw [hdm.1, hdm.2]
    simp
  · have hb0 : (cSmall == 0) = false := beq_false_of_ne hc0
    by_cases hcPos : 0 < cSmall
    · have hdm := int_ediv_emod_of_eq (acc * D + cSmall) D acc cSmall hDPos
        (by rw [Int.mul_comm]) (by omega) (by omega)
      change (if cSmall == 0 then 2 * acc else if 0 < cSmall then 2 * acc + 1 else 2 * acc - 1) =
        2 * ((acc * D + cSmall) / D) + (if (acc * D + cSmall) % D == 0 then 0 else 1)
      rw [hdm.1, hdm.2]
      simp [hb0, hcPos]
    · have hcNeg : cSmall < 0 := by omega
      have hEqBorrow : acc * D + cSmall = D * (acc - 1) + (D + cSmall) := by
        rw [Int.mul_sub, Int.mul_one, Int.mul_comm D acc]
        omega
      have hdm := int_ediv_emod_of_eq (acc * D + cSmall) D (acc - 1) (D + cSmall) hDPos
        hEqBorrow (by omega) (by omega)
      have hRemNe : D + cSmall ≠ 0 := by omega
      have hbRem : (D + cSmall == 0) = false := beq_false_of_ne hRemNe
      change (if cSmall == 0 then 2 * acc else if 0 < cSmall then 2 * acc + 1 else 2 * acc - 1) =
        2 * ((acc * D + cSmall) / D) + (if (acc * D + cSmall) % D == 0 then 0 else 1)
      rw [hdm.1, hdm.2]
      simp only [hb0, Bool.false_eq_true, ↓reduceIte, hcPos, hbRem]
      omega

/-- Hardware `2 x u64` (`128`-bit) right-shift + sticky-LSB compaction equals `stickyShr s` on
    `u128Val hi64 lo64` across all `1 <= s <= 63` and `hi64, lo64 < 2^64`, with both output words
    guaranteed `< 2^64` (zero `256`-bit arithmetic). -/
theorem u128StickyShrPair_exact (s hi64 lo64 : Nat)
    (hsLo : 1 ≤ s) (hsHi : s ≤ 63)
    (hHi : hi64 < 2 ^ 64) (hLo : lo64 < 2 ^ 64) :
    let (newHi, newLo) := u128StickyShrPair s hi64 lo64;
    newHi < 2 ^ 64 ∧ newLo < 2 ^ 64 ∧
    (u128Val newHi newLo : Int) = stickyShr s (u128Val hi64 lo64 : Int) := by
  dsimp only []
  have hRingDecomp : ∀ (S B qh rh ql rl : Nat),
      ((qh * (S * B) + (rh * B + ql)) * S) + rl =
        (S * qh + rh) * (S * B) + (S * ql + rl) := by
    intro S B qh rh ql rl
    have t1 : (qh * (S * B)) * S = (S * qh) * (S * B) := by
      rw [Nat.mul_assoc qh (S * B) S, Nat.mul_comm (S * B) S,
          ← Nat.mul_assoc qh S (S * B), Nat.mul_comm qh S]
    have t2 : (rh * B) * S = rh * (S * B) := by
      rw [Nat.mul_assoc rh B S, Nat.mul_comm B S]
    have t3 : ql * S = S * ql := Nat.mul_comm ql S
    rw [Nat.add_mul, Nat.add_mul, t1, t2, t3, Nat.add_mul (S * qh) rh (S * B),
        ← Nat.add_assoc ((S * qh) * (S * B)) (rh * (S * B)) (S * ql),
        Nat.add_assoc ((S * qh) * (S * B) + rh * (S * B)) (S * ql) rl]
  have hPowSplit : 2 ^ 64 = (2 ^ s) * (2 ^ (64 - s)) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  have hsPos : 0 < 2 ^ s := Nat.two_pow_pos s
  have hLoDivLt : lo64 / 2 ^ s < 2 ^ (64 - s) := by
    rw [hPowSplit] at hLo
    exact Nat.div_lt_of_lt_mul hLo
  have hHiDivLt : hi64 / 2 ^ s < 2 ^ 64 := Nat.lt_of_le_of_lt (Nat.div_le_self hi64 _) hHi
  have hHiMaskEq : (hi64 &&& (2 ^ s - 1)) = hi64 % 2 ^ s := Nat.and_two_pow_sub_one_eq_mod hi64 s
  have hLoMaskEq : (lo64 &&& (2 ^ s - 1)) = lo64 % 2 ^ s := Nat.and_two_pow_sub_one_eq_mod lo64 s
  have hOrComm : ∀ a b : Nat, (a ||| b) = (b ||| a) := by
    intro a b
    apply Nat.eq_of_testBit_eq
    intro i
    simp [Nat.testBit_or, Bool.or_comm]
  let loShifted : Nat := (lo64 >>> s) ||| ((hi64 &&& (2 ^ s - 1)) <<< (64 - s))
  have hLoShiftedEq : loShifted = (hi64 % 2 ^ s) * 2 ^ (64 - s) + lo64 / 2 ^ s := by
    dsimp [loShifted]
    rw [hOrComm, Nat.shiftRight_eq_div_pow, hHiMaskEq]
    exact shiftLeft_or_eq_mul_add (hi64 % 2 ^ s) (lo64 / 2 ^ s) (64 - s) hLoDivLt
  have hHiModLt : hi64 % 2 ^ s < 2 ^ s := Nat.mod_lt hi64 hsPos
  have hLoShiftedLt : loShifted < 2 ^ 64 := by
    rw [hLoShiftedEq, hPowSplit]
    have hm := Nat.mul_le_mul_right (2 ^ (64 - s)) (by omega : hi64 % 2 ^ s + 1 ≤ 2 ^ s)
    rw [Nat.add_mul, Nat.one_mul] at hm
    exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left hLoDivLt _) hm
  have hFullDiv : (hi64 * 2 ^ 64 + lo64) / 2 ^ s = (hi64 / 2 ^ s) * 2 ^ 64 + loShifted := by
    rw [hLoShiftedEq]
    have hDecomp : hi64 * 2 ^ 64 + lo64 =
        ((hi64 / 2 ^ s) * 2 ^ 64 + ((hi64 % 2 ^ s) * 2 ^ (64 - s) + lo64 / 2 ^ s)) * 2 ^ s +
          lo64 % 2 ^ s := by
      have hInst := hRingDecomp (2 ^ s) (2 ^ (64 - s))
        (hi64 / 2 ^ s) (hi64 % 2 ^ s) (lo64 / 2 ^ s) (lo64 % 2 ^ s)
      rw [← hPowSplit, Nat.div_add_mod hi64 (2 ^ s), Nat.div_add_mod lo64 (2 ^ s)] at hInst
      exact hInst.symm
    have hLoModLt : lo64 % 2 ^ s < 2 ^ s := Nat.mod_lt lo64 hsPos
    rw [hDecomp, Nat.mul_comm _ (2 ^ s), Nat.mul_add_div hsPos,
        Nat.div_eq_of_lt hLoModLt, Nat.add_zero]
  have hFullMod : (hi64 * 2 ^ 64 + lo64) % 2 ^ s = lo64 % 2 ^ s := by
    have hMul2s : hi64 * 2 ^ 64 = (hi64 * 2 ^ (64 - s)) * 2 ^ s := by
      rw [hPowSplit, Nat.mul_comm (2 ^ s), ← Nat.mul_assoc]
    rw [hMul2s, Nat.add_comm, Nat.add_mul_mod_self_right]
  have hNewHi : hi64 >>> s = hi64 / 2 ^ s := Nat.shiftRight_eq_div_pow hi64 s
  rw [← stickyShrNat_eq_stickyShr s (u128Val hi64 lo64)]
  unfold u128StickyShrPair u128Val stickyShrNat
  dsimp only []
  change (hi64 >>> s) < 2 ^ 64 ∧
    (loShifted ||| (if (lo64 &&& (2 ^ s - 1)) == 0 then 0 else 1)) < 2 ^ 64 ∧
    (((hi64 >>> s) * 2 ^ 64 +
        (loShifted ||| (if (lo64 &&& (2 ^ s - 1)) == 0 then 0 else 1)) : Nat) : Int) =
      (((((hi64 * 2 ^ 64 + lo64) >>> s) |||
          (if ((hi64 * 2 ^ 64 + lo64) &&& (2 ^ s - 1)) == 0 then 0 else 1)) : Nat) : Int)
  rw [hNewHi, Nat.shiftRight_eq_div_pow (hi64 * 2 ^ 64 + lo64) s,
      Nat.and_two_pow_sub_one_eq_mod (hi64 * 2 ^ 64 + lo64) s,
      hLoMaskEq, hFullDiv, hFullMod]
  by_cases hDrop0 : lo64 % 2 ^ s = 0
  · have hb : (lo64 % 2 ^ s == 0) = true := beq_iff_eq.mpr hDrop0
    simp only [hb, ↓reduceIte]
    have hOr0a : (loShifted ||| 0) = loShifted := by
      apply Nat.eq_of_testBit_eq; intro i; simp
    have hOr0b : (((hi64 / 2 ^ s) * 2 ^ 64 + loShifted) ||| 0) =
        (hi64 / 2 ^ s) * 2 ^ 64 + loShifted := by
      apply Nat.eq_of_testBit_eq; intro i; simp
    rw [hOr0a, hOr0b]
    exact ⟨hHiDivLt, hLoShiftedLt, rfl⟩
  · have hb : (lo64 % 2 ^ s == 0) = false := beq_false_of_ne hDrop0
    simp only [hb, Bool.false_eq_true, ↓reduceIte]
    rw [nat_or_one_eq loShifted, nat_or_one_eq ((hi64 / 2 ^ s) * 2 ^ 64 + loShifted)]
    have hParityEq : ((hi64 / 2 ^ s) * 2 ^ 64 + loShifted) % 2 = loShifted % 2 := by
      have hEven64 : (hi64 / 2 ^ s) * 2 ^ 64 = ((hi64 / 2 ^ s) * 2 ^ 63) * 2 := by
        have : (2 ^ 64 : Nat) = 2 ^ 63 * 2 := rfl
        rw [this, Nat.mul_assoc]
      rw [hEven64, Nat.add_comm, Nat.add_mul_mod_self_right]
    rw [hParityEq]
    by_cases hEv : loShifted % 2 = 0
    · have hbEv : (loShifted % 2 == 0) = true := beq_iff_eq.mpr hEv
      simp only [hbEv, ↓reduceIte]
      have hLt1 : loShifted + 1 < 2 ^ 64 := by
        by_cases hEqTop : loShifted + 1 = 2 ^ 64
        · exfalso
          have hModTop : (loShifted + 1) % 2 = (2 ^ 64) % 2 := congrArg (· % 2) hEqTop
          have h264Ev : (2 ^ 64) % 2 = 0 := by decide
          rw [h264Ev] at hModTop
          omega
        · exact Nat.lt_of_le_of_ne (Nat.succ_le_of_lt hLoShiftedLt) hEqTop
      exact ⟨hHiDivLt, hLt1, by rw [Nat.add_assoc]⟩
    · have hbEv : (loShifted % 2 == 0) = false := beq_false_of_ne hEv
      simp only [hbEv, Bool.false_eq_true, ↓reduceIte]
      exact ⟨hHiDivLt, hLoShiftedLt, trivial⟩

/-- **Primary Theorem 4 (`sticky_lsb_superacc_rne_exact`):**
    Complete formal verification of the multi-chunk / `Split-K` sticky-LSB superaccumulator
    and `128`-bit (`2 x u64`, zero `256`-bit math) `FP32` accumulation pipeline:
    1. **`Split-K` Partition Invariance:** Flattening ANY `Split-K` partition `parts` preserves
       both the exact integer sum (`exactSplitKSum parts = exactChunkSum parts.flatten`) and
       the final sticky-compacted `rneGridIndex (2 * K)` output (`Split-K = 1` bit-identical
       to `Split-K = 4, 8, 16, 256, ...`),
    2. **Multi-Chunk Sticky Addition-and-Shift Invariant & Exact Tie Resolution:** Across ANY
       number of chunks in a `ValidSuperaccSchedule 0 steps` (even with arbitrary positive/negative
       cancellation!), `(accFinal, expFinal) = steps.foldl superaccStep (0, 0)` equals
       `stickyShr expFinal (exactScheduleSum steps)` AND resolves every `RNE` grid & midpoint tie
       identically to infinite-precision arithmetic:
       `rneGridIndex (2 * K) accFinal = rneGridIndex ((2 * K) * 2^expFinal) (exactScheduleSum steps)`,
    3. **Signed Sub-Window Tail Merge Exactness:** `mergeSubwindowTail acc cSmall` equals
       `stickyShr (d - 1) (acc * 2^d + cSmall)` and resolves both `+epsilon` and `-epsilon`
       sub-LSB perturbations around exact midpoint ties identically to infinite-precision `RNE`,
    4. **Hardware `2 x u64` (`128`-Bit) Compaction & `FP32` `102`-Guard-Bit Non-Overflow:**
       `u128StickyShrPair` stays strictly in `64`-bit words (`< 2^64`) and matches `stickyShr s`
       identically for all `1 <= s <= 63`, while `FP32` (`subfmt 15/17` `<= 32b` × `BFP24` `24b`)
       `64`-lane tile products (`<= 2^60`) and `102`-bit sum × `24`-bit `sig24` post-scales fit
       strictly inside `126` bits (`< 2^126`, `102` guard bits above `FP32`, `0` `256`-bit integers). -/
theorem sticky_lsb_superacc_rne_exact :
    -- (1) `Split-K` chunk-partition associativity & `RNE` bit-identity
    (∀ (parts : List (List (Int × Nat))) (s : Nat) (K : Int), 0 < K →
      exactSplitKSum parts = exactChunkSum parts.flatten ∧
      rneGridIndex (2 * K) (stickyShr s (exactSplitKSum parts)) =
        rneGridIndex ((2 * K) * ((2 ^ s : Nat) : Int)) (exactChunkSum parts.flatten)) ∧
    -- (2) Generalized multi-chunk sticky superaccumulator fold & exact `RNE` tie preservation
    (∀ (steps : List (Int × Nat × Nat)) (K : Int),
      ValidSuperaccSchedule 0 steps →
      0 < K →
      let (accFinal, expFinal) := steps.foldl superaccStep (0, 0)
      accFinal = stickyShr expFinal (exactScheduleSum steps) ∧
      rneGridIndex (2 * K) accFinal =
        rneGridIndex ((2 * K) * ((2 ^ expFinal : Nat) : Int)) (exactScheduleSum steps)) ∧
    -- (3) Sub-window signed tail merge (`+epsilon` and `-epsilon` around midpoint ties)
    (∀ (acc cSmall : Int) (d : Nat) (K : Int),
      1 ≤ d → cSmall.natAbs < 2 ^ d → 0 < K →
      mergeSubwindowTail acc cSmall =
        stickyShr (d - 1) (acc * ((2 ^ d : Nat) : Int) + cSmall) ∧
      rneGridIndex (2 * K) (mergeSubwindowTail acc cSmall) =
        rneGridIndex ((2 * K) * ((2 ^ (d - 1) : Nat) : Int))
          (acc * ((2 ^ d : Nat) : Int) + cSmall)) ∧
    -- (4) `2 x u64` (`128`-bit) hardware compaction & `FP32` `102`-guard-bit / `0` `256`-bit certificate
    ((∀ s hi64 lo64 : Nat, 1 ≤ s → s ≤ 63 → hi64 < 2 ^ 64 → lo64 < 2 ^ 64 →
        let (newHi, newLo) := u128StickyShrPair s hi64 lo64
        newHi < 2 ^ 64 ∧ newLo < 2 ^ 64 ∧
        (u128Val newHi newLo : Int) = stickyShr s (u128Val hi64 lo64 : Int)) ∧
     (64 * (2 ^ 31) * (2 ^ 23) = 2 ^ 60 ∧
      2 ^ 60 < 2 ^ 62 ∧
      (2 ^ 102 - 1) * (2 ^ 24 - 1) < 2 ^ 126 ∧
      126 - 24 = 102)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro parts s K hKPos
    have hFlat := exactSplitKSum_eq_flatten parts
    refine ⟨hFlat, ?_⟩
    rw [hFlat]
    exact (rneGridIndex_stickyShr_exact K hKPos s (exactChunkSum parts.flatten)).symm
  · intro steps K hValid hKPos
    have hInv := superacc_foldl_invariant steps 0 0 0 (by simp [stickyShr]) hValid
    dsimp only [] at hInv ⊢
    change (steps.foldl superaccStep (0, 0)).1 =
        stickyShr (steps.foldl superaccStep (0, 0)).2 (exactScheduleSum steps) ∧
      rneGridIndex (2 * K) (steps.foldl superaccStep (0, 0)).1 =
        rneGridIndex ((2 * K) * ((2 ^ (steps.foldl superaccStep (0, 0)).2 : Nat) : Int))
          (exactScheduleSum steps)
    refine ⟨hInv, ?_⟩
    rw [hInv]
    exact (rneGridIndex_stickyShr_exact K hKPos _ (exactScheduleSum steps)).symm
  · intro acc cSmall d K hd hSmall hKPos
    have hMerge := mergeSubwindowTail_eq_stickyShr acc cSmall d hd hSmall
    refine ⟨hMerge, ?_⟩
    rw [hMerge]
    exact (rneGridIndex_stickyShr_exact K hKPos (d - 1) (acc * ((2 ^ d : Nat) : Int) + cSmall)).symm
  · exact ⟨u128StickyShrPair_exact, by decide⟩

/-! ## 5. Zen 4 `AVX-512 VNNI` (`_mm512_dpbusd_epi32`) `+12`/`+8`/`+128` Unsigned Bias Hoisting -/

/-- Extract the low `4`-bit nibble (`bits [3:0]`, even element) of a packed byte. -/
def unpackLoNib (byte : Nat) : Nat :=
  byte &&& 0x0F

/-- Extract the high `4`-bit nibble (`bits [7:4]`, odd element) of a packed byte. -/
def unpackHiNib (byte : Nat) : Nat :=
  (byte >>> 4) &&& 0x0F

/-- Pack an even low `4`-bit nibble `lo` and odd high `4`-bit nibble `hi` into one byte. -/
def packNibPair (lo hi : Nat) : Nat :=
  (hi <<< 4) ||| lo

/-- Hardware `4 × 32`-bit little-endian `128`-bit lane LUT `[0x0F0E0D0C, 0x18141210, 0x090A0B0C, 0x00040608]`
    mapping each `4`-bit `NVFP4` (`E2M1`) nibble `c : Fin 16` (`2 * E2M1(c) in [-12, +12]`) to
    `2 * E2M1(c) + 12 in [0, 24]` via `_mm512_shuffle_epi8` / `VPERMT2B` before `_mm512_dpbusd_epi32`. -/
def vnniE2M1Plus12Word (wIdx : Fin 4) : Nat :=
  match wIdx.val with
  | 0 => 0x0F0E0D0C
  | 1 => 0x18141210
  | 2 => 0x090A0B0C
  | _ => 0x00040608

/-- Lookup unsigned biased byte `2 * E2M1(c) + 12 in [0, 24]` for `c : Fin 16`. -/
def vnniE2M1Plus12Lut (c : Fin 16) : Nat :=
  let w := vnniE2M1Plus12Word ⟨c.val / 4, by omega⟩
  (w >>> (8 * (c.val % 4))) &&& 0xFF

/-- Signed two's-complement value in `[-8, +7]` of a `4`-bit `INT4` nibble `nib in [0, 15]`. -/
def signExtendInt4 (nib : Nat) : Int :=
  if nib < 8 then (nib : Int) else (nib : Int) - 16

/-- Hardware `_mm512_xor_si512(nibs, 0x08)` bitwise unsigned bias shift mapping signed `INT4`
    `[-8, +7]` to `[0, 15]` (`signExtendInt4 nib + 8`). -/
def vnniInt4Xor8 (nib : Nat) : Nat :=
  nib ^^^ 8

/-- Signed two's-complement value in `[-128, +127]` of an `8`-bit `INT8` byte `b in [0, 255]`. -/
def signExtendInt8 (b : Nat) : Int :=
  if b < 128 then (b : Int) else (b : Int) - 256

/-- Hardware `_mm512_xor_si512(bytes, 0x80)` bitwise bias shift toggling bit `7`:
    maps signed `INT8` `[-128, +127]` to unsigned `[0, 255]` (`+128`), and symmetrically maps
    unsigned `UINT8` `[0, 255]` to signed `INT8` `[-128, +127]` (`-128`). -/
def vnniInt8Xor128 (b : Nat) : Nat :=
  b ^^^ 128

/-- Finite prefix sum `\sum_{k < n} x(k)` over `Nat -> Int` accompanying `vecDot`. -/
def vecSum (x : Nat → Int) : Nat → Int
  | 0 => 0
  | n + 1 => vecSum x n + x n

/-- Single `32`-bit lane of x86-64 `VPDPBUSD` (`_mm512_dpbusd_epi32`): multiplies `4` unsigned
    `u8` bytes (`src1`) by `4` signed `i8` bytes (`src2`) and adds to `acc`. -/
def vpdpbusdLane4 (acc : Int) (u : Fin 4 → Nat) (x : Fin 4 → Int) : Int :=
  acc + ((u ⟨0, by omega⟩ : Int) * x ⟨0, by omega⟩ +
         (u ⟨1, by omega⟩ : Int) * x ⟨1, by omega⟩ +
         (u ⟨2, by omega⟩ : Int) * x ⟨2, by omega⟩ +
         (u ⟨3, by omega⟩ : Int) * x ⟨3, by omega⟩)

/-- Full `16`-lane (`512`-bit `ZMM`) `_mm512_dpbusd_epi32` evaluation over `64` byte pairs:
    `ZMM` `i32` lane `l : Fin 16` accumulates byte pairs `4 * l .. 4 * l + 3`. -/
def vpdpbusdZmm64 (acc : Fin 16 → Int) (u : Fin 64 → Nat) (x : Fin 64 → Int) (l : Fin 16) : Int :=
  vpdpbusdLane4 (acc l)
    (fun j => u ⟨4 * l.val + j.val, by omega⟩)
    (fun j => x ⟨4 * l.val + j.val, by omega⟩)

/-- `eo128` `128`-bit (`16`-byte) even/odd nibble lane permutation on a `64`-element `4`-bit block:
    within each `32`-element (`16`-byte) half `b in {0, 1}`, `eo128` lane positions `0..15` read
    even columns `32*b + 2*j` (`unpackLoNib`) and positions `16..31` read odd columns `32*b + 2*j + 1`
    (`unpackHiNib`) with zero cross-`128`-bit-lane byte shuffles. -/
def eo128Perm64 (p : Fin 64) : Fin 64 :=
  let half := p.val / 32
  let rem32 := p.val % 32
  let odd := rem32 / 16
  let j := rem32 % 16
  ⟨32 * half + 2 * j + odd, by omega⟩

/-- Inverse `eo128` `128`-bit lane permutation mapping canonical column `k : Fin 64` to its
    `eo128` register position `p : Fin 64`. -/
def eo128Inv64 (k : Fin 64) : Fin 64 :=
  let half := k.val / 32
  let rem32 := k.val % 32
  let j := rem32 / 2
  let odd := rem32 % 2
  ⟨32 * half + 16 * odd + j, by omega⟩

/-- Split a signed `16`-bit `BFP16` activation `q16 in [-32768, 32767]` into its signed high byte
    `xHi8 = q16 / 256 in [-128, 127]` and unsigned low byte `xLo8 = (q16 % 256).toNat < 256`. -/
def bfp16Split (q16 : Int) : Int × Nat :=
  (q16 / 256, (q16 % 256).toNat)

/-- Split a signed `24`-bit `BFP24` activation `q24 in [-8388608, 8388607]` into its signed top
    byte `xB2 in [-128, 127]` and two unsigned lower bytes `xB1, xB0 < 256`. -/
def bfp24Split (q24 : Int) : Int × Nat × Nat :=
  let xB2 : Int := q24 / 65536
  let rem16 : Nat := (q24 % 65536).toNat
  (xB2, rem16 / 256, rem16 % 256)

/-- Encode a signed integer `z` into `64`-bit two's-complement (`BitVec 64` / `i64`). -/
def bv64OfSigned (z : Int) : BitVec 64 :=
  BitVec.ofNat 64 ((z % 18446744073709551616).toNat)

/-- Sequential `32`-bit machine-register (`BitVec 32` / `i32`) accumulation over `Fin n`. -/
def finSumBv32 : (n : Nat) → (Fin n → BitVec 32) → BitVec 32
  | 0, _ => 0#32
  | n + 1, f => finSumBv32 n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- Sequential `64`-bit machine-register (`BitVec 64` / `i64`) accumulation over `Fin n`. -/
def finSumBv64 : (n : Nat) → (Fin n → BitVec 64) → BitVec 64
  | 0, _ => 0#64
  | n + 1, f => finSumBv64 n (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) + f ⟨n, Nat.lt_succ_self n⟩

/-- Exact packed `4`-bit nibble pair bijection `{0..15} × {0..15} <-> {0..255}`. -/
theorem byte_nibble_pack_unpack_bijection :
    (∀ byte : Nat, byte < 256 →
      unpackLoNib byte < 16 ∧ unpackHiNib byte < 16 ∧
      packNibPair (unpackLoNib byte) (unpackHiNib byte) = byte ∧
      unpackHiNib byte * 16 + unpackLoNib byte = byte) ∧
    (∀ lo hi : Nat, lo < 16 → hi < 16 →
      let b := packNibPair lo hi
      b < 256 ∧ unpackLoNib b = lo ∧ unpackHiNib b = hi) := by
  have hMask4 : (0x0F : Nat) = 2 ^ 4 - 1 := rfl
  refine ⟨?_, ?_⟩
  · intro byte hByte
    unfold unpackLoNib unpackHiNib packNibPair
    rw [hMask4, Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
        Nat.and_two_pow_sub_one_eq_mod]
    have hLoLt : byte % 16 < 16 := Nat.mod_lt byte (by omega)
    have hHiEq : (byte / 16) % 16 = byte / 16 := Nat.mod_eq_of_lt (by omega)
    rw [hHiEq]
    refine ⟨hLoLt, by omega, ?_, by omega⟩
    rw [shiftLeft_or_eq_mul_add (byte / 16) (byte % 16) 4 hLoLt]
    omega
  · intro lo hi hLo hHi
    unfold packNibPair unpackLoNib unpackHiNib
    dsimp only []
    have hArith : (hi <<< 4) ||| lo = hi * 16 + lo := shiftLeft_or_eq_mul_add hi lo 4 hLo
    rw [hArith, hMask4, Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod,
        Nat.and_two_pow_sub_one_eq_mod]
    exact ⟨by omega, by omega, by omega⟩

/-- Exact `+12` `NVFP4` (`E2M1`) `16`-byte register LUT verification across all `16` nibbles:
    maps `2 * E2M1(c) in [-12, +12]` to `2 * E2M1(c) + 12 in [0, 24]`, with both `+0.0` (`0`)
    and `-0.0` (`8`) mapping identically to `12`. -/
theorem vnni_nvfp4_plus12_lut_bijection :
    ∀ c : Fin 16,
      vnniE2M1Plus12Lut c ≤ 24 ∧
      (vnniE2M1Plus12Lut c : Int) = e2m1TwiceVal c + 12 ∧
      ((c.val = 0 ∨ c.val = 8) → vnniE2M1Plus12Lut c = 12) := by
  decide

/-- Exact `+8` `INT4` bitwise `nib ^^^ 8` bijection between two's-complement `[-8, +7]` and
    unsigned `[0, 15]`. -/
theorem vnni_int4_xor8_bijection :
    (∀ nib : Nat, nib < 16 →
      -8 ≤ signExtendInt4 nib ∧ signExtendInt4 nib ≤ 7 ∧
      vnniInt4Xor8 nib < 16 ∧
      (vnniInt4Xor8 nib : Int) = signExtendInt4 nib + 8 ∧
      vnniInt4Xor8 (vnniInt4Xor8 nib) = nib) ∧
    (∀ w : Int, -8 ≤ w → w ≤ 7 →
      let nib : Nat := ((w + 16) % 16).toNat
      nib < 16 ∧ signExtendInt4 nib = w ∧ (vnniInt4Xor8 nib : Int) = w + 8) := by
  have hFin : ∀ c : Fin 16,
      -8 ≤ signExtendInt4 c.val ∧ signExtendInt4 c.val ≤ 7 ∧
      vnniInt4Xor8 c.val < 16 ∧
      (vnniInt4Xor8 c.val : Int) = signExtendInt4 c.val + 8 ∧
      vnniInt4Xor8 (vnniInt4Xor8 c.val) = c.val := by
    decide
  refine ⟨fun nib hLt => hFin ⟨nib, hLt⟩, ?_⟩
  intro w hLo hHi
  dsimp only []
  let nib : Nat := ((w + 16) % 16).toNat
  have hMod0 : 0 ≤ (w + 16) % 16 := Int.emod_nonneg (w + 16) (by decide)
  have hModLt : (w + 16) % 16 < 16 := Int.emod_lt_of_pos (w + 16) (by decide)
  have hNibLt : nib < 16 := by dsimp [nib]; omega
  have hF := hFin ⟨nib, hNibLt⟩
  dsimp only [] at hF
  have hSignEq : signExtendInt4 nib = w := by
    unfold signExtendInt4
    by_cases hLt8 : nib < 8
    · simp only [hLt8, ↓reduceIte]
      dsimp [nib] at hLt8 ⊢
      omega
    · simp only [hLt8, ↓reduceIte]
      dsimp [nib] at hLt8 ⊢
      omega
  refine ⟨hNibLt, hSignEq, ?_⟩
  rw [hF.2.2.2.1, hSignEq]

/-- Exact `+128` / `-128` `INT8` bitwise `byte ^^^ 128` (`0x80`) bijection across all `256` bytes:
    maps signed `INT8` `[-128, +127]` to unsigned `[0, 255]` via `+128`, maps unsigned `UINT8`
    `[0, 255]` to signed `[-128, +127]` via `-128`, and agrees bit-for-bit with `BitVec 8`. -/
theorem vnni_int8_xor128_bijection :
    (∀ b : Nat, b < 256 →
      -128 ≤ signExtendInt8 b ∧ signExtendInt8 b ≤ 127 ∧
      (BitVec.ofNat 8 b).toInt = signExtendInt8 b ∧
      vnniInt8Xor128 b < 256 ∧
      (BitVec.ofNat 8 b ^^^ 0x80#8).toNat = vnniInt8Xor128 b ∧
      (vnniInt8Xor128 b : Int) = signExtendInt8 b + 128 ∧
      signExtendInt8 (vnniInt8Xor128 b) = (b : Int) - 128 ∧
      vnniInt8Xor128 (vnniInt8Xor128 b) = b) ∧
    (∀ w : Int, -128 ≤ w → w ≤ 127 →
      let b : Nat := ((w + 256) % 256).toNat
      b < 256 ∧ signExtendInt8 b = w ∧ (vnniInt8Xor128 b : Int) = w + 128) := by
  have hNibs : ∀ hi lo : Fin 16,
      let b := hi.val * 16 + lo.val
      (-128 ≤ signExtendInt8 b ∧ signExtendInt8 b ≤ 127 ∧
       (BitVec.ofNat 8 b).toInt = signExtendInt8 b ∧
       vnniInt8Xor128 b < 256 ∧
       (BitVec.ofNat 8 b ^^^ 0x80#8).toNat = vnniInt8Xor128 b ∧
       (vnniInt8Xor128 b : Int) = signExtendInt8 b + 128 ∧
       signExtendInt8 (vnniInt8Xor128 b) = (b : Int) - 128 ∧
       vnniInt8Xor128 (vnniInt8Xor128 b) = b) := by
    decide
  have hAllB : ∀ b : Nat, b < 256 →
      -128 ≤ signExtendInt8 b ∧ signExtendInt8 b ≤ 127 ∧
      (BitVec.ofNat 8 b).toInt = signExtendInt8 b ∧
      vnniInt8Xor128 b < 256 ∧
      (BitVec.ofNat 8 b ^^^ 0x80#8).toNat = vnniInt8Xor128 b ∧
      (vnniInt8Xor128 b : Int) = signExtendInt8 b + 128 ∧
      signExtendInt8 (vnniInt8Xor128 b) = (b : Int) - 128 ∧
      vnniInt8Xor128 (vnniInt8Xor128 b) = b := by
    intro b hb
    have hDecomp : (b / 16) * 16 + b % 16 = b := by omega
    have hInst := hNibs ⟨b / 16, by omega⟩ ⟨b % 16, by omega⟩
    dsimp only [] at hInst
    rw [hDecomp] at hInst
    exact hInst
  refine ⟨hAllB, ?_⟩
  intro w hLo hHi
  dsimp only []
  let b : Nat := ((w + 256) % 256).toNat
  have hMod0 : 0 ≤ (w + 256) % 256 := Int.emod_nonneg (w + 256) (by decide)
  have hModLt : (w + 256) % 256 < 256 := Int.emod_lt_of_pos (w + 256) (by decide)
  have hbLt : b < 256 := by dsimp [b]; omega
  have hB := hAllB b hbLt
  have hSignEq : signExtendInt8 b = w := by
    unfold signExtendInt8
    by_cases hLt128 : b < 128
    · simp only [hLt128, ↓reduceIte]
      dsimp [b] at hLt128 ⊢
      omega
    · simp only [hLt128, ↓reduceIte]
      dsimp [b] at hLt128 ⊢
      omega
  refine ⟨hbLt, hSignEq, ?_⟩
  rw [hB.2.2.2.2.2.1, hSignEq]

/-- Universal algebraic identity for `AVX-512 VNNI` unsigned bias hoisting over `Fin n`:
    `\sum_{k < n} (w_k + B) * x_k - B * (\sum_{k < n} x_k) = \sum_{k < n} w_k * x_k`. -/
theorem vnni_bias_hoist_finSum_exact (n : Nat) (w x : Fin n → Int) (B : Int) :
    dotN n (fun k => w k + B) x - B * finSum n x = dotN n w x := by
  unfold dotN
  have hExpand : (fun k : Fin n => (w k + B) * x k) =
      (fun k : Fin n => w k * x k + B * x k) := by
    funext k
    exact Int.add_mul (w k) B (x k)
  rw [hExpand, finSum_add, finSum_mul_left]
  omega

/-- Prefix-sum (`vecDot` / `vecSum`) algebraic bias-hoisting identity over arbitrary length `n`. -/
theorem vnni_bias_hoist_vecDot_exact (w x : Nat → Int) (B : Int) (n : Nat) :
    vecDot (fun k => w k + B) x n - B * vecSum x n = vecDot w x n := by
  induction n with
  | zero => simp [vecDot, vecSum]
  | succ m ih =>
    simp only [vecDot, vecSum, Int.add_mul, Int.mul_add]
    omega

/-- Grouping `4 * m` integer summands into `m` contiguous `4`-lane `VPDPBUSD` quads preserves
    the exact sum `finSum (4 * m) f`. -/
theorem finSum_quad_group (m : Nat) (f : Fin (4 * m) → Int) :
    finSum m (fun l =>
      f ⟨4 * l.val, by omega⟩ + f ⟨4 * l.val + 1, by omega⟩ +
      f ⟨4 * l.val + 2, by omega⟩ + f ⟨4 * l.val + 3, by omega⟩) =
    finSum (4 * m) f := by
  induction m with
  | zero => rfl
  | succ n ih =>
    have hEq : 4 * (n + 1) = (((4 * n + 1) + 1) + 1) + 1 := by omega
    rw [finSum_cast_eq hEq f]
    simp only [finSum]
    rw [← ih (fun k => f ⟨k.val, by omega⟩)]
    have hCongr : finSum n (fun l =>
        f ⟨4 * l.val, by omega⟩ + f ⟨4 * l.val + 1, by omega⟩ +
        f ⟨4 * l.val + 2, by omega⟩ + f ⟨4 * l.val + 3, by omega⟩) =
      finSum n (fun l =>
        (fun k : Fin (4 * n) => f ⟨k.val, by omega⟩) ⟨4 * l.val, by omega⟩ +
        (fun k : Fin (4 * n) => f ⟨k.val, by omega⟩) ⟨4 * l.val + 1, by omega⟩ +
        (fun k : Fin (4 * n) => f ⟨k.val, by omega⟩) ⟨4 * l.val + 2, by omega⟩ +
        (fun k : Fin (4 * n) => f ⟨k.val, by omega⟩) ⟨4 * l.val + 3, by omega⟩) :=
      finSum_congr (fun _ => rfl)
    rw [hCongr]
    omega

/-- Horizontal reduction across all `16` `32`-bit `ZMM` lanes of `_mm512_dpbusd_epi32` equals
    `finSum 16 acc + dot64 (fun k => (u k : Int)) x`. -/
theorem vpdpbusdZmm64_sum_eq_dot64 (acc : Fin 16 → Int) (u : Fin 64 → Nat) (x : Fin 64 → Int) :
    finSum 16 (vpdpbusdZmm64 acc u x) =
      finSum 16 acc + dot64 (fun k => (u k : Int)) x := by
  unfold vpdpbusdZmm64 vpdpbusdLane4 dot64 dotN
  rw [finSum_add]
  have hQuad := finSum_quad_group 16 (fun k => (u k : Int) * x k)
  change finSum 16 acc + finSum 16 (fun l : Fin 16 =>
      (u ⟨4 * l.val + 0, by omega⟩ : Int) * x ⟨4 * l.val + 0, by omega⟩ +
      (u ⟨4 * l.val + 1, by omega⟩ : Int) * x ⟨4 * l.val + 1, by omega⟩ +
      (u ⟨4 * l.val + 2, by omega⟩ : Int) * x ⟨4 * l.val + 2, by omega⟩ +
      (u ⟨4 * l.val + 3, by omega⟩ : Int) * x ⟨4 * l.val + 3, by omega⟩) =
    finSum 16 acc + finSum 64 (fun k => (u k : Int) * x k)
  have hZero : finSum 16 (fun l : Fin 16 =>
      (u ⟨4 * l.val + 0, by omega⟩ : Int) * x ⟨4 * l.val + 0, by omega⟩ +
      (u ⟨4 * l.val + 1, by omega⟩ : Int) * x ⟨4 * l.val + 1, by omega⟩ +
      (u ⟨4 * l.val + 2, by omega⟩ : Int) * x ⟨4 * l.val + 2, by omega⟩ +
      (u ⟨4 * l.val + 3, by omega⟩ : Int) * x ⟨4 * l.val + 3, by omega⟩) =
    finSum 16 (fun l : Fin 16 =>
      (u ⟨4 * l.val, by omega⟩ : Int) * x ⟨4 * l.val, by omega⟩ +
      (u ⟨4 * l.val + 1, by omega⟩ : Int) * x ⟨4 * l.val + 1, by omega⟩ +
      (u ⟨4 * l.val + 2, by omega⟩ : Int) * x ⟨4 * l.val + 2, by omega⟩ +
      (u ⟨4 * l.val + 3, by omega⟩ : Int) * x ⟨4 * l.val + 3, by omega⟩) := by
    apply finSum_congr
    intro l
    have h0 : (⟨4 * l.val + 0, by omega⟩ : Fin 64) = ⟨4 * l.val, by omega⟩ := Fin.ext rfl
    rw [h0]
  rw [hZero, hQuad]

/-- Loop-hoisting `B * x_sum` across `G` `64`-column blocks sharing a row/group scale produces
    the exact same sum as applying bias correction per block. -/
theorem vnni_multi_block_xsum_hoist_exact (G : Nat)
    (w x : Fin G → Fin 64 → Int) (B : Int) :
    finSum G (fun g => dot64 (fun k => w g k + B) (x g)) -
      B * finSum G (fun g => finSum 64 (x g)) =
    finSum G (fun g => dot64 (w g) (x g)) := by
  rw [← finSum_mul_left, ← finSum_sub]
  apply finSum_congr
  intro g
  exact vnni_bias_hoist_finSum_exact 64 (w g) (x g) B

/-- Single-coordinate update difference identity for `finSum`. -/
theorem finSum_update_diff (n : Nat) (f : Fin n → Int) (j : Fin n) (v : Int) :
    finSum n (fun k => if k = j then v else f k) + f j = finSum n f + v := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ m ih =>
    simp only [finSum]
    by_cases hjm : j.val = m
    · have hjEq : j = ⟨m, Nat.lt_succ_self m⟩ := Fin.ext hjm
      subst hjEq
      have hPrefix : finSum m (fun i : Fin m =>
          if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = ⟨m, Nat.lt_succ_self m⟩
          then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
          finSum m (fun i : Fin m => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
        apply finSum_congr
        intro i
        have hNe : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) ≠ ⟨m, Nat.lt_succ_self m⟩ := by
          intro hEq
          have hiEqM : i.val = m := congrArg Fin.val hEq
          omega
        simp only [hNe, ↓reduceIte]
      rw [hPrefix]
      simp only [↓reduceIte]
      omega
    · have hjLt : j.val < m := by omega
      let j' : Fin m := ⟨j.val, hjLt⟩
      have hLastNe : (⟨m, Nat.lt_succ_self m⟩ : Fin (m + 1)) ≠ j := by
        intro hEq
        have hmEqJ : m = j.val := congrArg Fin.val hEq
        omega
      have hPrefix : finSum m (fun i : Fin m =>
          if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = j
          then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
          finSum m (fun i : Fin m =>
            if i = j' then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
        apply finSum_congr
        intro i
        by_cases hij : i.val = j.val
        · have h1 : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = j := Fin.ext hij
          have h2 : i = j' := Fin.ext hij
          have hL : (if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = j
              then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) = v := by
            simp only [h1, ↓reduceIte]
          have hR : (if i = j' then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) = v := by
            simp only [h2, ↓reduceIte]
          rw [hL, hR]
        · have h1 : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) ≠ j :=
            fun h => hij (congrArg Fin.val h)
          have h2 : i ≠ j' := fun h => hij (congrArg Fin.val h)
          have hL : (if (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = j
              then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
              f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
            simp only [h1, ↓reduceIte]
          have hR : (if i = j' then v else f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) =
              f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
            simp only [h2, ↓reduceIte]
          rw [hL, hR]
      let g : Fin m → Int := fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
      have hgj : g j' = f j := congrArg f (Fin.ext rfl)
      have hIH := ih g j'
      rw [hPrefix]
      simp only [hLastNe, ↓reduceIte]
      dsimp [g] at hIH hgj
      omega

/-- Universal permutation invariance of `finSum` under any bijection `(pi, piInv)` on `Fin n`. -/
theorem finSum_perm_bijection (n : Nat) :
    ∀ (f : Fin n → Int) (pi piInv : Fin n → Fin n),
      (∀ k, piInv (pi k) = k) →
      (∀ k, pi (piInv k) = k) →
      finSum n (fun k => f (pi k)) = finSum n f := by
  induction n with
  | zero =>
    intro _ _ _ _ _
    rfl
  | succ m ih =>
    intro f pi piInv hLeft hRight
    let last : Fin (m + 1) := ⟨m, Nat.lt_succ_self m⟩
    let p : Fin (m + 1) := piInv last
    have hPiP : pi p = last := hRight last
    let g : Fin m → Int := fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩
    by_cases hpm : p.val = m
    · have hpLast : p = last := Fin.ext hpm
      have hPiLast : pi last = last := by
        calc pi last
          _ = pi p := congrArg pi hpLast.symm
          _ = last := hPiP
      have hValLt : ∀ i : Fin m, (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val < m := by
        intro i
        have hNe : (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val ≠ m := by
          intro hEq
          have hFinEq : pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = last := Fin.ext hEq
          have hInEq : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = p := by
            calc (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1))
              _ = piInv (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := (hLeft _).symm
              _ = piInv last := congrArg piInv hFinEq
              _ = p := rfl
          have hiEqP : i.val = p.val := congrArg (@Fin.val (m + 1)) hInEq
          omega
        have := (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).isLt
        omega
      have hInvLt : ∀ y : Fin m, (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val < m := by
        intro y
        have hNe : (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val ≠ m := by
          intro hEq
          have hFinEq : piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ = last := Fin.ext hEq
          have hOutEq : (⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ : Fin (m + 1)) = last := by
            calc (⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ : Fin (m + 1))
              _ = pi (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩) := (hRight _).symm
              _ = pi last := congrArg pi hFinEq
              _ = last := hPiLast
          have hyEqM : y.val = m := congrArg (@Fin.val (m + 1)) hOutEq
          omega
        have := (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).isLt
        omega
      let pi' : Fin m → Fin m := fun i => ⟨(pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val, hValLt i⟩
      let piInv' : Fin m → Fin m := fun y => ⟨(piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val, hInvLt y⟩
      have hL' : ∀ i : Fin m, piInv' (pi' i) = i := by
        intro i
        apply Fin.ext
        dsimp [pi', piInv']
        exact congrArg (@Fin.val (m + 1)) (hLeft ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      have hR' : ∀ y : Fin m, pi' (piInv' y) = y := by
        intro y
        apply Fin.ext
        dsimp [pi', piInv']
        exact congrArg (@Fin.val (m + 1)) (hRight ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩)
      simp only [finSum]
      change finSum m (fun i => f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) + f (pi last) =
        finSum m g + f last
      rw [hPiLast]
      have hG : finSum m (fun i => f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) =
          finSum m (fun i => g (pi' i)) := by
        apply finSum_congr
        intro i
        exact congrArg f (Fin.ext rfl)
      rw [hG, ih g pi' piInv' hL' hR']
    · have hpLt : p.val < m := by
        have := p.isLt
        omega
      let p' : Fin m := ⟨p.val, hpLt⟩
      have hPiLastLt : (pi last).val < m := by
        have hNe : (pi last).val ≠ m := by
          intro hEq
          have hFinEq : pi last = last := Fin.ext hEq
          have hLastEqP : last = p := by
            calc last
              _ = piInv (pi last) := (hLeft last).symm
              _ = piInv last := congrArg piInv hFinEq
              _ = p := rfl
          have hmEqP : m = p.val := congrArg (@Fin.val (m + 1)) hLastEqP
          exact hpm hmEqP.symm
        have := (pi last).isLt
        omega
      have hValNonP : ∀ (i : Fin m), i ≠ p' →
          (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val < m := by
        intro i hip
        have hNe : (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val ≠ m := by
          intro hEq
          have hFinEq : pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ = last := Fin.ext hEq
          have hInEq : (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1)) = p := by
            calc (⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ : Fin (m + 1))
              _ = piInv (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := (hLeft _).symm
              _ = piInv last := congrArg piInv hFinEq
              _ = p := rfl
          have hiEqP : i.val = p.val := congrArg (@Fin.val (m + 1)) hInEq
          exact hip (Fin.ext hiEqP)
        have := (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).isLt
        omega
      have hInvNonL : ∀ (y : Fin m), piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ ≠ last →
          (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val < m := by
        intro y hyl
        have hNe : (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val ≠ m :=
          fun hEq => hyl (Fin.ext hEq)
        have := (piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).isLt
        omega
      let pi' : Fin m → Fin m := fun i =>
        if hip : i = p' then ⟨(pi last).val, hPiLastLt⟩
        else ⟨(pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val, hValNonP i hip⟩
      let piInv' : Fin m → Fin m := fun y =>
        if hyl : piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ = last then p'
        else ⟨(piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val, hInvNonL y hyl⟩
      have hL' : ∀ i : Fin m, piInv' (pi' i) = i := by
        intro i
        by_cases hip : i = p'
        · have hpi : pi' i = ⟨(pi last).val, hPiLastLt⟩ := by
            dsimp [pi']; simp only [hip, ↓reduceDIte]
          rw [hpi, hip]
          have hEta : (⟨(pi last).val, Nat.lt_succ_of_lt hPiLastLt⟩ : Fin (m + 1)) = pi last :=
            Fin.ext rfl
          have hCond : piInv ⟨(pi last).val, Nat.lt_succ_of_lt hPiLastLt⟩ = last := by
            rw [hEta, hLeft last]
          dsimp [piInv']
          simp only [hCond, ↓reduceDIte]
        · have hpi : pi' i = ⟨(pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val, hValNonP i hip⟩ := by
            dsimp [pi']; simp only [hip, ↓reduceDIte]
          rw [hpi]
          let y' : Fin m := ⟨(pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val, hValNonP i hip⟩
          have hEta : (⟨y'.val, Nat.lt_succ_of_lt y'.isLt⟩ : Fin (m + 1)) =
              pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := Fin.ext rfl
          have hFinI : piInv ⟨y'.val, Nat.lt_succ_of_lt y'.isLt⟩ =
              ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ := by
            rw [hEta, hLeft]
          have hNotLast : piInv ⟨y'.val, Nat.lt_succ_of_lt y'.isLt⟩ ≠ last := by
            rw [hFinI]
            intro hEq
            have hiEqM : i.val = m := congrArg (@Fin.val (m + 1)) hEq
            omega
          have hInvVal : piInv' y' =
              ⟨(piInv ⟨y'.val, Nat.lt_succ_of_lt y'.isLt⟩).val, hInvNonL y' hNotLast⟩ := by
            dsimp [piInv']; simp only [hNotLast, ↓reduceDIte]
          change piInv' y' = i
          rw [hInvVal]
          exact Fin.ext (congrArg (@Fin.val (m + 1)) hFinI)
      have hR' : ∀ y : Fin m, pi' (piInv' y) = y := by
        intro y
        by_cases hyl : piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ = last
        · have hinv : piInv' y = p' := by
            dsimp [piInv']; simp only [hyl, ↓reduceDIte]
          rw [hinv]
          have hpiP : pi' p' = ⟨(pi last).val, hPiLastLt⟩ := by
            dsimp [pi']; simp only [↓reduceDIte]
          rw [hpiP]
          have hPiLastEqY : pi last = ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ := by
            rw [← hyl, hRight]
          exact Fin.ext (congrArg (@Fin.val (m + 1)) hPiLastEqY)
        · have hinv : piInv' y =
              ⟨(piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val, hInvNonL y hyl⟩ := by
            dsimp [piInv']; simp only [hyl, ↓reduceDIte]
          rw [hinv]
          let z : Fin m := ⟨(piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩).val, hInvNonL y hyl⟩
          have hzNe : z ≠ p' := by
            intro hEq
            have hzVal : z.val = p.val := congrArg (@Fin.val m) hEq
            have hxEqP : piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ = p := Fin.ext hzVal
            have hyLast : (⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ : Fin (m + 1)) = last := by
              rw [← hRight ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩, hxEqP, hPiP]
            have hyEqM : y.val = m := congrArg (@Fin.val (m + 1)) hyLast
            omega
          have hpiZ : pi' z = ⟨(pi ⟨z.val, Nat.lt_succ_of_lt z.isLt⟩).val, hValNonP z hzNe⟩ := by
            dsimp [pi']; simp only [hzNe, ↓reduceDIte]
          change pi' z = y
          rw [hpiZ]
          have hZEta : (⟨z.val, Nat.lt_succ_of_lt z.isLt⟩ : Fin (m + 1)) =
              piInv ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ := Fin.ext rfl
          have hFinY : pi ⟨z.val, Nat.lt_succ_of_lt z.isLt⟩ =
              ⟨y.val, Nat.lt_succ_of_lt y.isLt⟩ := by
            rw [hZEta, hRight]
          exact Fin.ext (congrArg (@Fin.val (m + 1)) hFinY)
      have hGUpdate : finSum m (fun i => g (pi' i)) =
          finSum m (fun i => if i = p' then f (pi last) else f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) := by
        apply finSum_congr
        intro i
        by_cases hip : i = p'
        · have hpi : pi' i = ⟨(pi last).val, hPiLastLt⟩ := by
            dsimp [pi']; simp only [hip, ↓reduceDIte]
          have hIte : (if i = p' then f (pi last) else f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) =
              f (pi last) := by
            simp only [hip, ↓reduceIte]
          change g (pi' i) = (if i = p' then f (pi last) else f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
          rw [hpi, hIte]
        · have hpi : pi' i = ⟨(pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩).val, hValNonP i hip⟩ := by
            dsimp [pi']; simp only [hip, ↓reduceDIte]
          have hIte : (if i = p' then f (pi last) else f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) =
              f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩) := by
            simp only [hip, ↓reduceIte]
          change g (pi' i) = (if i = p' then f (pi last) else f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
          rw [hpi, hIte]
      have hUpd := finSum_update_diff m
        (fun i => f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) p' (f (pi last))
      have hpEval : f (pi ⟨p'.val, Nat.lt_succ_of_lt p'.isLt⟩) = f last := by
        have hpEta : (⟨p'.val, Nat.lt_succ_of_lt p'.isLt⟩ : Fin (m + 1)) = p := Fin.ext rfl
        rw [hpEta, hPiP]
      rw [hpEval, ← hGUpdate, ih g pi' piInv' hL' hR'] at hUpd
      simp only [finSum]
      change finSum m (fun i => f (pi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)) + f (pi last) =
        finSum m g + f last
      omega

/-- Exact `eo128` `128`-bit even/odd nibble lane bijection & packed-byte extraction correspondence,
    plus general bijection invariance of bias-hoisted `VPDPBUSD` inner products. -/
theorem vnni_eo128_lane_perm_exact :
    (∀ p : Fin 64, eo128Inv64 (eo128Perm64 p) = p) ∧
    (∀ k : Fin 64, eo128Perm64 (eo128Inv64 k) = k) ∧
    (∀ (bytes : Fin 32 → Nat) (p : Fin 64),
      bytes ⟨(eo128Perm64 p).val / 2, by omega⟩ < 256 →
      let k := eo128Perm64 p
      let b := bytes ⟨k.val / 2, by omega⟩
      (if (p.val / 16) % 2 == 0 then unpackLoNib b else unpackHiNib b) =
        (if k.val % 2 == 0 then unpackLoNib b else unpackHiNib b)) ∧
    (∀ (n : Nat) (w x : Fin n → Int) (B : Int) (pi piInv : Fin n → Fin n),
      (∀ k, piInv (pi k) = k) →
      (∀ k, pi (piInv k) = k) →
      dotN n (fun k => w (pi k) + B) (fun k => x (pi k)) - B * finSum n (fun k => x (pi k)) =
        dotN n w x) := by
  have hParity : ∀ p : Fin 64, ((p.val / 16) % 2 == 0) = ((eo128Perm64 p).val % 2 == 0) := by
    decide
  refine ⟨by decide, by decide, ?_, ?_⟩
  · intro bytes p _
    dsimp only []
    rw [hParity p]
  · intro n w x B pi piInv hL hR
    rw [vnni_bias_hoist_finSum_exact n (fun k => w (pi k)) (fun k => x (pi k)) B]
    unfold dotN
    exact finSum_perm_bijection n (fun k => w k * x k) pi piInv hL hR

/-- Dual `UINT8 × UINT8` `VPDPBUSD` identity: flipping bit `7` of an unsigned weight byte
    `wU in [0, 255]` (`wU ^ 0x80` interpreted as signed `wU - 128 in [-128, +127]`) and adding
    `+128 * sum(xU)` evaluates the exact unsigned×unsigned inner product using only `x_sum`. -/
theorem vnni_u8_u8_xor128_hoist_exact (n : Nat) (wU xU : Fin n → Nat)
    (hw : ∀ k : Fin n, wU k < 256) :
    dotN n (fun k => (xU k : Int)) (fun k => signExtendInt8 (vnniInt8Xor128 (wU k))) +
      128 * finSum n (fun k => (xU k : Int)) =
    dotN n (fun k => (wU k : Int)) (fun k => (xU k : Int)) := by
  unfold dotN
  have hElem : (fun k : Fin n => (xU k : Int) * signExtendInt8 (vnniInt8Xor128 (wU k))) =
      (fun k : Fin n => (wU k : Int) * (xU k : Int) - 128 * (xU k : Int)) := by
    funext k
    have hBij := (vnni_int8_xor128_bijection.1 (wU k) (hw k)).2.2.2.2.2.2.1
    rw [hBij, Int.mul_sub, Int.mul_comm (xU k : Int) (wU k : Int), Int.mul_comm (xU k : Int) 128]
  rw [hElem, finSum_sub, finSum_mul_left]
  dsimp only []
  omega

/-- Exact `BFP16` (`2`-limb) and `BFP24` (`3`-limb) byte-limb decomposition and pure-`VPDPBUSD`
    multi-limb Horner inner-product reconstruction. -/
theorem vnni_multilimb_horner_bfp16_bfp24_exact :
    -- (1) `BFP16` `[-32768, 32767]` and `BFP24` `[-8388608, 8388607]` byte-limb splits
    ((∀ q16 : Int, -32768 ≤ q16 → q16 ≤ 32767 →
        let (xHi8, xLo8) := bfp16Split q16;
        -128 ≤ xHi8 ∧ xHi8 ≤ 127 ∧ xLo8 < 256 ∧ 256 * xHi8 + (xLo8 : Int) = q16) ∧
     (∀ q24 : Int, -8388608 ≤ q24 → q24 ≤ 8388607 →
        let (xB2, xB1, xB0) := bfp24Split q24;
        -128 ≤ xB2 ∧ xB2 ≤ 127 ∧ xB1 < 256 ∧ xB0 < 256 ∧
        65536 * xB2 + 256 * (xB1 : Int) + (xB0 : Int) = q24)) ∧
    -- (2) Biased signed weight (`NVFP4` `+12`, `INT4` `+8`, `INT8` `+128`) × `BFP16` & `BFP24`
    ((∀ (n : Nat) (w xHi8 : Fin n → Int) (xLo8 : Fin n → Nat) (B : Int),
        256 * (dotN n (fun k => w k + B) xHi8 - B * finSum n xHi8) +
          dotN n (fun k => (xLo8 k : Int)) w =
        dotN n w (fun k => 256 * xHi8 k + (xLo8 k : Int))) ∧
     (∀ (n : Nat) (w xB2 : Fin n → Int) (xB1 xB0 : Fin n → Nat) (B : Int),
        65536 * (dotN n (fun k => w k + B) xB2 - B * finSum n xB2) +
          256 * dotN n (fun k => (xB1 k : Int)) w +
          dotN n (fun k => (xB0 k : Int)) w =
        dotN n w (fun k => 65536 * xB2 k + 256 * (xB1 k : Int) + (xB0 k : Int)))) ∧
    -- (3) Two-byte `subfmt 12` (`256 * wHi8 + wLo8`) × `BFP16` (`256 * xHi8 + xLo8`) via `4` `VPDPBUSD` calls
    (∀ (n : Nat) (wHi8 xHi8 : Fin n → Int) (wLo8 xLo8 : Fin n → Nat),
      (∀ k : Fin n, wLo8 k < 256) →
      65536 * (dotN n (fun k => wHi8 k + 128) xHi8 - 128 * finSum n xHi8) +
        256 * (dotN n (fun k => (xLo8 k : Int)) wHi8 + dotN n (fun k => (wLo8 k : Int)) xHi8) +
        (dotN n (fun k => (xLo8 k : Int)) (fun k => signExtendInt8 (vnniInt8Xor128 (wLo8 k))) +
          128 * finSum n (fun k => (xLo8 k : Int))) =
      dotN n (fun k => 256 * wHi8 k + (wLo8 k : Int))
             (fun k => 256 * xHi8 k + (xLo8 k : Int))) ∧
    -- (4) Direct `8`-octave `subfmt 20` (`256 * qHi8 + 16 * uMid4 + uLo4`) × `BFP16`
    (∀ (n : Nat) (qHi8 xHi8 : Fin n → Int) (uMid4 uLo4 xLo8 : Fin n → Nat),
      65536 * (dotN n (fun k => qHi8 k + 128) xHi8 - 128 * finSum n xHi8) +
        4096 * dotN n (fun k => (uMid4 k : Int)) xHi8 +
        256 * (dotN n (fun k => (xLo8 k : Int)) qHi8 + dotN n (fun k => (uLo4 k : Int)) xHi8) +
        16 * dotN n (fun k => (xLo8 k : Int)) (fun k => (uMid4 k : Int)) +
        dotN n (fun k => (xLo8 k : Int)) (fun k => (uLo4 k : Int)) =
      dotN n (fun k => 256 * qHi8 k + 16 * (uMid4 k : Int) + (uLo4 k : Int))
             (fun k => 256 * xHi8 k + (xLo8 k : Int))) := by
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩
  · intro q16 hLo hHi
    unfold bfp16Split
    dsimp only []
    have hdm : 256 * (q16 / 256) + q16 % 256 = q16 := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod q16 256
    have hMod0 : 0 ≤ q16 % 256 := Int.emod_nonneg q16 (by omega)
    have hModLt : q16 % 256 < 256 := Int.emod_lt_of_pos q16 (by omega)
    exact ⟨by omega, by omega, by omega, by omega⟩
  · intro q24 hLo hHi
    unfold bfp24Split
    dsimp only []
    have hdm : 65536 * (q24 / 65536) + q24 % 65536 = q24 := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod q24 65536
    have hMod0 : 0 ≤ q24 % 65536 := Int.emod_nonneg q24 (by omega)
    have hModLt : q24 % 65536 < 65536 := Int.emod_lt_of_pos q24 (by omega)
    let rem16 := (q24 % 65536).toNat
    have hRemSplit : 256 * (rem16 / 256) + rem16 % 256 = rem16 := Nat.div_add_mod rem16 256
    have hB0Lt : rem16 % 256 < 256 := Nat.mod_lt rem16 (by omega)
    exact ⟨by omega, by omega, by omega, hB0Lt, by omega⟩
  · intro n w xHi8 xLo8 B
    rw [vnni_bias_hoist_finSum_exact n w xHi8 B]
    unfold dotN
    rw [← finSum_mul_left, ← finSum_add]
    apply finSum_congr
    intro k
    dsimp only []
    have t1 : w k * (256 * xHi8 k) = 256 * (w k * xHi8 k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) 256, Int.mul_assoc]
    have t2 : w k * (xLo8 k : Int) = (xLo8 k : Int) * w k := Int.mul_comm _ _
    rw [Int.mul_add, t1, t2]
  · intro n w xB2 xB1 xB0 B
    rw [vnni_bias_hoist_finSum_exact n w xB2 B]
    unfold dotN
    rw [← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro k
    dsimp only []
    have t1 : w k * (65536 * xB2 k) = 65536 * (w k * xB2 k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) 65536, Int.mul_assoc]
    have t2 : w k * (256 * (xB1 k : Int)) = 256 * ((xB1 k : Int) * w k) := by
      rw [← Int.mul_assoc, Int.mul_comm (w k) 256, Int.mul_assoc, Int.mul_comm (w k)]
    have t3 : w k * (xB0 k : Int) = (xB0 k : Int) * w k := Int.mul_comm _ _
    rw [Int.mul_add, Int.mul_add, t1, t2, t3]
  · intro n wHi8 xHi8 wLo8 xLo8 hwLo
    rw [vnni_bias_hoist_finSum_exact n wHi8 xHi8 128,
        vnni_u8_u8_xor128_hoist_exact n wLo8 xLo8 hwLo]
    unfold dotN
    rw [← finSum_add, ← finSum_mul_left, ← finSum_mul_left, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro k
    dsimp only []
    have hExpand :
        65536 * (wHi8 k * xHi8 k) +
          256 * ((xLo8 k : Int) * wHi8 k + (wLo8 k : Int) * xHi8 k) +
          (wLo8 k : Int) * (xLo8 k : Int) =
        (256 * wHi8 k + (wLo8 k : Int)) * (256 * xHi8 k + (xLo8 k : Int)) := by
      have t1 : (256 * wHi8 k) * (256 * xHi8 k) = 65536 * (wHi8 k * xHi8 k) := by
        calc
          (256 * wHi8 k) * (256 * xHi8 k) = 256 * (wHi8 k * (256 * xHi8 k)) := Int.mul_assoc _ _ _
          _ = 256 * (256 * (wHi8 k * xHi8 k)) := by
            rw [← Int.mul_assoc (wHi8 k) 256, Int.mul_comm (wHi8 k) 256, Int.mul_assoc]
          _ = 65536 * (wHi8 k * xHi8 k) := by rw [← Int.mul_assoc]; rfl
      have t2 : (256 * wHi8 k) * (xLo8 k : Int) = 256 * ((xLo8 k : Int) * wHi8 k) := by
        rw [Int.mul_assoc, Int.mul_comm (wHi8 k)]
      have t3 : (wLo8 k : Int) * (256 * xHi8 k) = 256 * ((wLo8 k : Int) * xHi8 k) := by
        rw [← Int.mul_assoc, Int.mul_comm (wLo8 k : Int) 256, Int.mul_assoc]
      rw [Int.add_mul (256 * wHi8 k) (wLo8 k : Int),
          Int.mul_add (256 * wHi8 k), Int.mul_add (wLo8 k : Int),
          t1, t2, t3, Int.mul_add 256]
      omega
    exact hExpand
  · intro n qHi8 xHi8 uMid4 uLo4 xLo8
    rw [vnni_bias_hoist_finSum_exact n qHi8 xHi8 128]
    unfold dotN
    rw [← finSum_add, ← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left, ← finSum_mul_left,
        ← finSum_add, ← finSum_add, ← finSum_add, ← finSum_add]
    apply finSum_congr
    intro k
    dsimp only []
    have tHH : (256 * qHi8 k) * (256 * xHi8 k) = 65536 * (qHi8 k * xHi8 k) := by
      calc
        (256 * qHi8 k) * (256 * xHi8 k) = 256 * (qHi8 k * (256 * xHi8 k)) := Int.mul_assoc _ _ _
        _ = 256 * (256 * (qHi8 k * xHi8 k)) := by
          rw [← Int.mul_assoc (qHi8 k) 256, Int.mul_comm (qHi8 k) 256, Int.mul_assoc]
        _ = 65536 * (qHi8 k * xHi8 k) := by rw [← Int.mul_assoc]; rfl
    have tMH : (16 * (uMid4 k : Int)) * (256 * xHi8 k) = 4096 * ((uMid4 k : Int) * xHi8 k) := by
      calc
        (16 * (uMid4 k : Int)) * (256 * xHi8 k) = 16 * ((uMid4 k : Int) * (256 * xHi8 k)) := Int.mul_assoc _ _ _
        _ = 16 * (256 * ((uMid4 k : Int) * xHi8 k)) := by
          rw [← Int.mul_assoc (uMid4 k : Int) 256, Int.mul_comm (uMid4 k : Int) 256, Int.mul_assoc]
        _ = 4096 * ((uMid4 k : Int) * xHi8 k) := by rw [← Int.mul_assoc]; rfl
    have tLH : (uLo4 k : Int) * (256 * xHi8 k) = 256 * ((uLo4 k : Int) * xHi8 k) := by
      rw [← Int.mul_assoc, Int.mul_comm (uLo4 k : Int) 256, Int.mul_assoc]
    have tHL : (256 * qHi8 k) * (xLo8 k : Int) = 256 * ((xLo8 k : Int) * qHi8 k) := by
      rw [Int.mul_assoc, Int.mul_comm (qHi8 k)]
    have tML : (16 * (uMid4 k : Int)) * (xLo8 k : Int) = 16 * ((xLo8 k : Int) * (uMid4 k : Int)) := by
      rw [Int.mul_assoc, Int.mul_comm (uMid4 k : Int)]
    have tLL : (uLo4 k : Int) * (xLo8 k : Int) = (xLo8 k : Int) * (uLo4 k : Int) :=
      Int.mul_comm _ _
    rw [Int.add_mul (256 * qHi8 k + 16 * (uMid4 k : Int)) (uLo4 k : Int),
        Int.add_mul (256 * qHi8 k) (16 * (uMid4 k : Int)),
        Int.mul_add (256 * qHi8 k), Int.mul_add (16 * (uMid4 k : Int)), Int.mul_add (uLo4 k : Int),
        tHH, tMH, tLH, tHL, tML, tLL, Int.mul_add 256]
    omega

/-- Pointwise interval bounds `[lo, hi]` integrate cleanly across `finSum n f`. -/
theorem finSum_bounds (n : Nat) (f : Fin n → Int) (lo hi : Int)
    (hLo : ∀ k : Fin n, lo ≤ f k) (hHi : ∀ k : Fin n, f k ≤ hi) :
    (n : Int) * lo ≤ finSum n f ∧ finSum n f ≤ (n : Int) * hi := by
  induction n with
  | zero => simp [finSum]
  | succ m ih =>
    simp only [finSum]
    have hSub := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hLo ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hHi ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
    have hmLo := hLo ⟨m, Nat.lt_succ_self m⟩
    have hmHi := hHi ⟨m, Nat.lt_succ_self m⟩
    have hCastLo : ((m + 1 : Nat) : Int) * lo = (m : Int) * lo + lo := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    have hCastHi : ((m + 1 : Nat) : Int) * hi = (m : Int) * hi + hi := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    rw [hCastLo, hCastHi]
    omega

/-- Exact `32`-bit two's-complement (`BitVec 32`) encoding round-trip on `[-2^31, 2^31 - 1]`. -/
theorem bv32OfSigned_toInt_exact (z : Int)
    (hLo : -2147483648 ≤ z) (hHi : z ≤ 2147483647) :
    (bv32OfSigned z).toInt = z := by
  unfold bv32OfSigned
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofNat]
  have hPowNat : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hPowInt : ((2 ^ 32 : Nat) : Int) = 4294967296 := by decide
  rw [hPowNat, hPowInt]
  have hMod0 : 0 ≤ z % 4294967296 := Int.emod_nonneg z (by omega)
  have hModLt : z % 4294967296 < 4294967296 := Int.emod_lt_of_pos z (by omega)
  have hNatLt : (z % 4294967296).toNat < 4294967296 := by omega
  rw [Nat.mod_eq_of_lt hNatLt]
  by_cases hz0 : 0 ≤ z
  · have hModPos : z % 4294967296 = z := Int.emod_eq_of_lt hz0 (by omega)
    rw [hModPos]
    have hCond : 2 * z.toNat < 4294967296 := by omega
    simp only [hCond, ↓reduceIte]
    omega
  · have hEqNeg : z = (z + 4294967296) + (-1) * 4294967296 := by omega
    have hModNeg : z % 4294967296 = z + 4294967296 := by
      conv => lhs; rw [hEqNeg]
      rw [Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) (by omega)]
    rw [hModNeg]
    have hCond : ¬ (2 * (z + 4294967296).toNat < 4294967296) := by omega
    simp only [hCond, ↓reduceIte]
    omega

/-- Exact `64`-bit two's-complement (`BitVec 64`) encoding round-trip on `[-2^63, 2^63 - 1]`. -/
theorem bv64OfSigned_toInt_exact (z : Int)
    (hLo : -9223372036854775808 ≤ z) (hHi : z ≤ 9223372036854775807) :
    (bv64OfSigned z).toInt = z := by
  unfold bv64OfSigned
  rw [BitVec.toInt_eq_toNat_cond, BitVec.toNat_ofNat]
  have hPowNat : (2 ^ 64 : Nat) = 18446744073709551616 := by decide
  have hPowInt : ((2 ^ 64 : Nat) : Int) = 18446744073709551616 := by decide
  rw [hPowNat, hPowInt]
  have hMod0 : 0 ≤ z % 18446744073709551616 := Int.emod_nonneg z (by omega)
  have hModLt : z % 18446744073709551616 < 18446744073709551616 := Int.emod_lt_of_pos z (by omega)
  have hNatLt : (z % 18446744073709551616).toNat < 18446744073709551616 := by omega
  rw [Nat.mod_eq_of_lt hNatLt]
  by_cases hz0 : 0 ≤ z
  · have hModPos : z % 18446744073709551616 = z := Int.emod_eq_of_lt hz0 (by omega)
    rw [hModPos]
    have hCond : 2 * z.toNat < 18446744073709551616 := by omega
    simp only [hCond, ↓reduceIte]
    omega
  · have hEqNeg : z = (z + 18446744073709551616) + (-1) * 18446744073709551616 := by omega
    have hModNeg : z % 18446744073709551616 = z + 18446744073709551616 := by
      conv => lhs; rw [hEqNeg]
      rw [Int.add_mul_emod_self_right, Int.emod_eq_of_lt (by omega) (by omega)]
    rw [hModNeg]
    have hCond : ¬ (2 * (z + 18446744073709551616).toNat < 18446744073709551616) := by omega
    simp only [hCond, ↓reduceIte]
    omega

/-- Necessary and sufficient `BitVec 32` (`i32`) addition and subtraction non-overflow theorem:
    `a + b` and `a - b` have zero two's-complement wraparound whenever their true mathematical
    result lies in `[-2^31, 2^31 - 1]` (even when `|a| + |b| >= 2^31` due to bias cancellation!). -/
theorem bv32_add_sub_of_result_bounds (a b : BitVec 32) :
    (-2147483648 ≤ a.toInt + b.toInt → a.toInt + b.toInt ≤ 2147483647 →
      (a + b).toInt = a.toInt + b.toInt) ∧
    (-2147483648 ≤ a.toInt - b.toInt → a.toInt - b.toInt ≤ 2147483647 →
      (a - b).toInt = a.toInt - b.toInt) := by
  have haLt : a.toNat < 4294967296 := a.isLt
  have hbLt : b.toNat < 4294967296 := b.isLt
  have hAddNat : (a + b).toNat = (a.toNat + b.toNat) % 4294967296 := BitVec.toNat_add a b
  have hSubNat : (a - b).toNat = (4294967296 - b.toNat + a.toNat) % 4294967296 := BitVec.toNat_sub a b
  have hPowNat : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hPowInt : ((2 ^ 32 : Nat) : Int) = 4294967296 := by decide
  rw [BitVec.toInt_eq_toNat_cond (a + b), BitVec.toInt_eq_toNat_cond (a - b),
      BitVec.toInt_eq_toNat_cond a, BitVec.toInt_eq_toNat_cond b, hAddNat, hSubNat]
  simp only [hPowNat, hPowInt]
  constructor <;> (intro h1 h2; split <;> (try split) <;> (try split) <;> omega)

/-- Necessary and sufficient `BitVec 64` (`i64`) addition and subtraction non-overflow theorem. -/
theorem bv64_add_sub_of_result_bounds (a b : BitVec 64) :
    (-9223372036854775808 ≤ a.toInt + b.toInt → a.toInt + b.toInt ≤ 9223372036854775807 →
      (a + b).toInt = a.toInt + b.toInt) ∧
    (-9223372036854775808 ≤ a.toInt - b.toInt → a.toInt - b.toInt ≤ 9223372036854775807 →
      (a - b).toInt = a.toInt - b.toInt) := by
  have haLt : a.toNat < 18446744073709551616 := a.isLt
  have hbLt : b.toNat < 18446744073709551616 := b.isLt
  have hAddNat : (a + b).toNat = (a.toNat + b.toNat) % 18446744073709551616 := BitVec.toNat_add a b
  have hSubNat : (a - b).toNat = (18446744073709551616 - b.toNat + a.toNat) % 18446744073709551616 :=
    BitVec.toNat_sub a b
  have hPowNat : (2 ^ 64 : Nat) = 18446744073709551616 := by decide
  have hPowInt : ((2 ^ 64 : Nat) : Int) = 18446744073709551616 := by decide
  rw [BitVec.toInt_eq_toNat_cond (a + b), BitVec.toInt_eq_toNat_cond (a - b),
      BitVec.toInt_eq_toNat_cond a, BitVec.toInt_eq_toNat_cond b, hAddNat, hSubNat]
  simp only [hPowNat, hPowInt]
  constructor <;> (intro h1 h2; split <;> (try split) <;> (try split) <;> omega)

/-- Hardware `32`-bit (`BitVec 32`) unsigned-bias × signed-`x_sum` multiplication non-overflow:
    `((BitVec.ofNat 32 B) * xSumBv).toInt = (B : Int) * xSumBv.toInt` whenever `(B : Int) * xSumBv.toInt`
    lies in `[-2^31, 2^31 - 1]`. -/
theorem bv32_mul_bias_toInt_exact (B : Nat) (xSumBv : BitVec 32)
    (hBLt : B < 4294967296)
    (hLo : -2147483648 ≤ (B : Int) * xSumBv.toInt)
    (hHi : (B : Int) * xSumBv.toInt ≤ 2147483647) :
    ((BitVec.ofNat 32 B) * xSumBv).toInt = (B : Int) * xSumBv.toInt := by
  have hxLt : xSumBv.toNat < 4294967296 := xSumBv.isLt
  have hPowNat : (2 ^ 32 : Nat) = 4294967296 := by decide
  have hPowInt : ((2 ^ 32 : Nat) : Int) = 4294967296 := by decide
  have hMulNat : ((BitVec.ofNat 32 B) * xSumBv).toNat = (B * xSumBv.toNat) % 4294967296 := by
    rw [BitVec.toNat_mul, BitVec.toNat_ofNat, hPowNat, Nat.mod_eq_of_lt hBLt]
  rcases Nat.eq_zero_or_pos B with rfl | hBPos
  · simp [BitVec.toInt_eq_toNat_cond]
  · rw [BitVec.toInt_eq_toNat_cond xSumBv] at hLo hHi ⊢
    rw [BitVec.toInt_eq_toNat_cond ((BitVec.ofNat 32 B) * xSumBv), hMulNat]
    simp only [hPowNat, hPowInt] at hLo hHi ⊢
    by_cases hxNonNeg : 2 * xSumBv.toNat < 4294967296
    · simp only [hxNonNeg, ↓reduceIte] at hLo hHi ⊢
      have hProdCast : ((B * xSumBv.toNat : Nat) : Int) = (B : Int) * (xSumBv.toNat : Int) :=
        Int.natCast_mul B xSumBv.toNat
      have hProdLt : B * xSumBv.toNat ≤ 2147483647 := by omega
      rw [Nat.mod_eq_of_lt (by omega)]
      have hCond : 2 * (B * xSumBv.toNat) < 4294967296 := by omega
      simp only [hCond, ↓reduceIte, hProdCast]
    · simp only [hxNonNeg, ↓reduceIte] at hLo hHi ⊢
      let m : Nat := 4294967296 - xSumBv.toNat
      have hmPos : 1 ≤ m := by dsimp [m]; omega
      have hSubEq : (xSumBv.toNat : Int) - 4294967296 = -(m : Int) := by dsimp [m]; omega
      rw [hSubEq, Int.mul_neg, ← Int.natCast_mul] at hLo hHi ⊢
      have hBmPos : 1 ≤ B * m := Nat.mul_pos hBPos hmPos
      have hBmLe : B * m ≤ 2147483648 := by omega
      have hXEq : xSumBv.toNat = 4294967296 - m := by dsimp [m]; omega
      have hMulSub : B * (4294967296 - m) = B * 4294967296 - B * m :=
        Nat.mul_sub B 4294967296 m
      have hSplit : B * 4294967296 - B * m = (4294967296 - B * m) + (B - 1) * 4294967296 := by
        generalize B * m = bm at hBmLe ⊢
        omega
      rw [hXEq, hMulSub, hSplit, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
      have hCondNeg : ¬ (2 * (4294967296 - B * m) < 4294967296) := by
        generalize B * m = bm at hBmPos hBmLe ⊢
        omega
      simp only [hCondNeg, ↓reduceIte]
      generalize B * m = bm at hBmLe ⊢
      omega

/-- Step-by-step `BitVec 32` (`i32`) accumulation non-overflow across `n` summands. -/
theorem finSumBv32_toInt_exact (n : Nat) (f : Fin n → BitVec 32) (lo hi : Int)
    (hLo0 : lo ≤ 0) (hHi0 : 0 ≤ hi)
    (hElem : ∀ k : Fin n, lo ≤ (f k).toInt ∧ (f k).toInt ≤ hi)
    (hSumLo : -2147483648 ≤ (n : Int) * lo)
    (hSumHi : (n : Int) * hi ≤ 2147483647) :
    (finSumBv32 n f).toInt = finSum n (fun k => (f k).toInt) ∧
    (n : Int) * lo ≤ (finSumBv32 n f).toInt ∧
    (finSumBv32 n f).toInt ≤ (n : Int) * hi := by
  induction n with
  | zero =>
    simp [finSumBv32, finSum, BitVec.toInt_eq_toNat_cond]
  | succ m ih =>
    have hCastLo : ((m + 1 : Nat) : Int) * lo = (m : Int) * lo + lo := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    have hCastHi : ((m + 1 : Nat) : Int) * hi = (m : Int) * hi + hi := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    rw [hCastLo] at hSumLo
    rw [hCastHi] at hSumHi
    have hSub := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hElem ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (by omega) (by omega)
    have hLast := hElem ⟨m, Nat.lt_succ_self m⟩
    simp only [finSumBv32, finSum]
    have hAddExact := (bv32_add_sub_of_result_bounds
      (finSumBv32 m (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
      (f ⟨m, Nat.lt_succ_self m⟩)).1 (by omega) (by omega)
    refine ⟨by rw [hAddExact, hSub.1], ?_, ?_⟩
    · rw [hAddExact, hCastLo]; omega
    · rw [hAddExact, hCastHi]; omega

/-- Step-by-step `BitVec 64` (`i64`) accumulation non-overflow across `n` summands. -/
theorem finSumBv64_toInt_exact (n : Nat) (f : Fin n → BitVec 64) (lo hi : Int)
    (hLo0 : lo ≤ 0) (hHi0 : 0 ≤ hi)
    (hElem : ∀ k : Fin n, lo ≤ (f k).toInt ∧ (f k).toInt ≤ hi)
    (hSumLo : -9223372036854775808 ≤ (n : Int) * lo)
    (hSumHi : (n : Int) * hi ≤ 9223372036854775807) :
    (finSumBv64 n f).toInt = finSum n (fun k => (f k).toInt) ∧
    (n : Int) * lo ≤ (finSumBv64 n f).toInt ∧
    (finSumBv64 n f).toInt ≤ (n : Int) * hi := by
  induction n with
  | zero =>
    simp [finSumBv64, finSum, BitVec.toInt_eq_toNat_cond]
  | succ m ih =>
    have hCastLo : ((m + 1 : Nat) : Int) * lo = (m : Int) * lo + lo := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    have hCastHi : ((m + 1 : Nat) : Int) * hi = (m : Int) * hi + hi := by
      rw [Int.natCast_add, Int.add_mul, Int.natCast_one, Int.one_mul]
    rw [hCastLo] at hSumLo
    rw [hCastHi] at hSumHi
    have hSub := ih (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (fun i => hElem ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩)
      (by omega) (by omega)
    have hLast := hElem ⟨m, Nat.lt_succ_self m⟩
    simp only [finSumBv64, finSum]
    have hAddExact := (bv64_add_sub_of_result_bounds
      (finSumBv64 m (fun i => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩))
      (f ⟨m, Nat.lt_succ_self m⟩)).1 (by omega) (by omega)
    refine ⟨by rw [hAddExact, hSub.1], ?_, ?_⟩
    · rw [hAddExact, hCastLo]; omega
    · rw [hAddExact, hCastHi]; omega

/-- Complete `BitVec 32` (`i32`) non-overflow & exact inner-product equivalence for bias-hoisted
    `VPDPBUSD` + `B * x_sum` subtraction up to `n <= 65,536` columns across ALL three bias tiers
    (`B = 12` `NVFP4`, `B = 8` `INT4`, `B = 128` `INT8`, and any `B <= 128`). -/
theorem vnni_i32_accumulator_nonOverflow_exact
    (n B : Nat) (hn : n ≤ 65536) (hB : B ≤ 128)
    (w : Fin n → Int) (x : Fin n → BitVec 8)
    (hwRange : ∀ k : Fin n, -128 ≤ w k ∧ w k ≤ 127)
    (huRange : ∀ k : Fin n, 0 ≤ w k + (B : Int) ∧ w k + (B : Int) ≤ 255) :
    let uBv : Fin n → BitVec 8 := fun k => BitVec.ofNat 8 (w k + (B : Int)).toNat
    let rawBv : BitVec 32 := finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))
    let xSumBv : BitVec 32 := finSumBv32 n (fun k => bv32OfSigned (x k).toInt)
    let corrBv : BitVec 32 := rawBv - (BitVec.ofNat 32 B) * xSumBv
    rawBv.toInt = dotN n (fun k => w k + (B : Int)) (fun k => (x k).toInt) ∧
    xSumBv.toInt = finSum n (fun k => (x k).toInt) ∧
    ((BitVec.ofNat 32 B) * xSumBv).toInt = (B : Int) * finSum n (fun k => (x k).toInt) ∧
    corrBv.toInt = dotN n w (fun k => (x k).toInt) := by
  dsimp only []
  let uBv : Fin n → BitVec 8 := fun k => BitVec.ofNat 8 (w k + (B : Int)).toNat
  have hxBounds : ∀ k : Fin n, -128 ≤ (x k).toInt ∧ (x k).toInt ≤ 127 := by
    intro k
    have hkLt : (x k).toNat < 256 := (x k).isLt
    have hPowNat : (2 ^ 8 : Nat) = 256 := by decide
    have hPowInt : ((2 ^ 8 : Nat) : Int) = 256 := by decide
    rw [BitVec.toInt_eq_toNat_cond, hPowNat, hPowInt]
    split <;> omega
  have huEq : ∀ k : Fin n, ((uBv k).toNat : Int) = w k + (B : Int) := by
    intro k
    have hk := huRange k
    dsimp [uBv]
    rw [BitVec.toNat_ofNat]
    have hLt256 : (w k + (B : Int)).toNat < 2 ^ 8 := by
      have : (2 ^ 8 : Nat) = 256 := by decide
      rw [this]; omega
    rw [Nat.mod_eq_of_lt hLt256]
    omega
  have hRawElem : ∀ k : Fin n,
      -32640 ≤ (((uBv k).toNat : Int) * (x k).toInt) ∧
      (((uBv k).toNat : Int) * (x k).toInt) ≤ 32385 := by
    intro k
    have hu := huRange k
    have hx := hxBounds k
    rw [huEq k]
    have huAbs : (w k + (B : Int)).natAbs ≤ 255 := by omega
    by_cases hx0 : 0 ≤ (x k).toInt
    · have hNonNeg : 0 ≤ (w k + (B : Int)) * (x k).toInt := Int.mul_nonneg hu.1 hx0
      have hxAbs : (x k).toInt.natAbs ≤ 127 := by omega
      have hProdAbs : ((w k + (B : Int)) * (x k).toInt).natAbs ≤ 255 * 127 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul huAbs hxAbs
      omega
    · have hNonPos : (w k + (B : Int)) * (x k).toInt ≤ 0 :=
        Int.mul_nonpos_of_nonneg_of_nonpos hu.1 (by omega)
      have hxAbs : (x k).toInt.natAbs ≤ 128 := by omega
      have hProdAbs : ((w k + (B : Int)) * (x k).toInt).natAbs ≤ 255 * 128 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul huAbs hxAbs
      omega
  have hRawBvElem : ∀ k : Fin n,
      (bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt)).toInt =
        (w k + (B : Int)) * (x k).toInt := by
    intro k
    have hE := hRawElem k
    rw [bv32OfSigned_toInt_exact _ (by omega) (by omega), huEq k]
  have hXSumBvElem : ∀ k : Fin n,
      (bv32OfSigned (x k).toInt).toInt = (x k).toInt := by
    intro k
    have hx := hxBounds k
    exact bv32OfSigned_toInt_exact _ (by omega) (by omega)
  have hRawAcc := finSumBv32_toInt_exact n
    (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))
    (-32640) 32385 (by omega) (by omega)
    (fun k => by rw [hRawBvElem k]; have hRE := hRawElem k; rw [huEq k] at hRE; exact hRE)
    (by omega) (by omega)
  have hXSumAcc := finSumBv32_toInt_exact n
    (fun k => bv32OfSigned (x k).toInt)
    (-128) 127 (by omega) (by omega)
    (fun k => by rw [hXSumBvElem k]; exact hxBounds k)
    (by omega) (by omega)
  have hRawEq : (finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))).toInt =
      dotN n (fun k => w k + (B : Int)) (fun k => (x k).toInt) := by
    rw [hRawAcc.1]
    unfold dotN
    exact finSum_congr hRawBvElem
  have hXSumEq : (finSumBv32 n (fun k => bv32OfSigned (x k).toInt)).toInt =
      finSum n (fun k => (x k).toInt) := by
    rw [hXSumAcc.1]
    exact finSum_congr hXSumBvElem
  let xSumInt := finSum n (fun k => (x k).toInt)
  have hXSumRange : -8388608 ≤ xSumInt ∧ xSumInt ≤ 8323072 := by
    dsimp [xSumInt]
    rw [← hXSumEq]
    exact ⟨by have := hXSumAcc.2.1; omega, by have := hXSumAcc.2.2; omega⟩
  have hBiasProdRange : -1073741824 ≤ (B : Int) * xSumInt ∧ (B : Int) * xSumInt ≤ 1065353216 := by
    have hBAbs : ((B : Int)).natAbs ≤ 128 := by omega
    have hXAbs : xSumInt.natAbs ≤ 8388608 := by omega
    by_cases hx0 : 0 ≤ xSumInt
    · have hNonNeg : 0 ≤ (B : Int) * xSumInt := Int.mul_nonneg (by omega) hx0
      have hXPosAbs : xSumInt.natAbs ≤ 8323072 := by omega
      have hPAbs : ((B : Int) * xSumInt).natAbs ≤ 128 * 8323072 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul hBAbs hXPosAbs
      omega
    · have hNonPos : (B : Int) * xSumInt ≤ 0 :=
        Int.mul_nonpos_of_nonneg_of_nonpos (by omega) (by omega)
      have hPAbs : ((B : Int) * xSumInt).natAbs ≤ 128 * 8388608 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul hBAbs hXAbs
      omega
  have hMulExact : ((BitVec.ofNat 32 B) * finSumBv32 n (fun k => bv32OfSigned (x k).toInt)).toInt =
      (B : Int) * xSumInt := by
    have hMul := bv32_mul_bias_toInt_exact B
      (finSumBv32 n (fun k => bv32OfSigned (x k).toInt))
      (by omega)
      (by rw [hXSumEq]; have h1 := hBiasProdRange.1; dsimp [xSumInt] at h1; omega)
      (by rw [hXSumEq]; have h2 := hBiasProdRange.2; dsimp [xSumInt] at h2; omega)
    rw [hXSumEq] at hMul
    exact hMul
  have hDotBounds : -1073741824 ≤ dotN n w (fun k => (x k).toInt) ∧
      dotN n w (fun k => (x k).toInt) ≤ 1073741824 := by
    unfold dotN
    dsimp only []
    have hElemW : ∀ k : Fin n, -16384 ≤ w k * (x k).toInt ∧ w k * (x k).toInt ≤ 16384 := by
      intro k
      have hw := hwRange k
      have hx := hxBounds k
      have hwA : (w k).natAbs ≤ 128 := by omega
      have hxA : (x k).toInt.natAbs ≤ 128 := by omega
      have hpA : (w k * (x k).toInt).natAbs ≤ 128 * 128 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul hwA hxA
      omega
    have hBnd := finSum_bounds n (fun k => w k * (x k).toInt) (-16384) 16384
      (fun k => (hElemW k).1) (fun k => (hElemW k).2)
    exact ⟨by have := hBnd.1; omega, by have := hBnd.2; omega⟩
  have hAlg := vnni_bias_hoist_finSum_exact n w (fun k => (x k).toInt) (B : Int)
  have hSubExact := (bv32_add_sub_of_result_bounds
    (finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt)))
    ((BitVec.ofNat 32 B) * finSumBv32 n (fun k => bv32OfSigned (x k).toInt))).2
    (by rw [hRawEq, hMulExact]; dsimp [xSumInt]; rw [hAlg]; have := hDotBounds.1; omega)
    (by rw [hRawEq, hMulExact]; dsimp [xSumInt]; rw [hAlg]; have := hDotBounds.2; omega)
  refine ⟨hRawEq, hXSumEq, hMulExact, ?_⟩
  rw [hSubExact, hRawEq, hMulExact]
  exact hAlg

/-- **Primary Theorem 5 (`vnni_unsigned_bias_hoist_12_8_128_exact`):**
    Complete `Init`-only Lean `4.35.0` formal verification of AMD Zen 4 `AVX-512 VNNI`
    (`_mm512_dpbusd_epi32` / `VPDPBUSD`) `+12`/`+8`/`+128` unsigned bias hoisting and `x_sum`
    correction (`Phase 3E.1` & `Phase 3F-B`):
    1. **Universal Algebraic Bias-Hoisting, `16`-Lane `ZMM` Reduction, Loop-Hoisted `x_sum` & `eo128`:**
       `\sum_{k < n} (w_k + B) * x_k - B * (\sum_{k < n} x_k) = \sum_{k < n} w_k * x_k` across
       both `Fin n` (`dotN`/`finSum`) and prefix sums (`vecDot`/`vecSum`), `16`-lane `512`-bit `ZMM`
       `_mm512_dpbusd_epi32` block-`64` reduction + multi-block (`K = 64 * G`) hoisted `x_sum`,
       and `eo128` `128`-bit even/odd nibble lane permutation invariance,
    2. **Exact Hardware Bitwise & Register-LUT Unsigned Bijections (`+12`, `+8`, `+128`):**
       - **`+12` (`NVFP4` / `E2M1`):** `vnniE2M1Plus12Lut` maps `2 * E2M1(c) in [-12..+12]` to
         `[0..24]` (`+0.0` and `-0.0` both `-> 12`) with exact `dotN(lut, x) - 12 * finSum(x) = dotN(2*E2M1, x)`,
       - **`+8` (`INT4`):** bitwise `nib ^^^ 8` maps signed `[-8..+7]` bijectively to `[0..15]`
         with exact `dotN(nib ^ 8, x) - 8 * finSum(x) = dotN(signExtendInt4 nib, x)`,
       - **`+128` (`INT8`):** bitwise `byte ^^^ 128` (`0x80`) maps signed `[-128..+127]` bijectively
         to `[0..255]` (`+128`) and unsigned `[0..255]` to `[-128..+127]` (`-128`) with exact
         `dotN(byte ^ 128, x) - 128 * finSum(x) = dotN(signExtendInt8 byte, x)`,
    3. **Multi-Limb (`subfmt 1..21` × `BFP16` / `BFP24`) Pure-`VPDPBUSD` Horner Exactness:**
       Exact `BFP16` (`2`-limb) and `BFP24` (`3`-limb) byte splits, dual `UINT8 × UINT8`
       `w_u ^ 0x80` + `128 * sum(x_u)` identity, and exact `i64` Horner reconstruction across
       biased signed weights, `subfmt 12` (`256 * wHi8 + wLo8`), and `subfmt 20` (`256 * qHi8 + 16 * uMid4 + uLo4`),
    4. **Hardware `BitVec 32` (`i32`) Accumulator + `x_sum` Non-Overflow (`K <= 65,536`):**
       Across ALL `n <= 65,536` columns and ALL `3` bias tiers (`B = 12` `NVFP4`, `B = 8` `INT4`,
       `B = 128` `INT8`), sequential `32`-bit `i32` accumulation of `VPDPBUSD` unsigned×signed
       products, `i32` `x_sum`, `B * x_sum`, and two's-complement subtraction `rawBv - B * xSumBv`
       never overflow `i32` and equal `dotN n w x` bit-for-bit,
    5. **Hardware `BitVec 64` (`i64`) Horner & `62`-Bit Sticky-`RNE` Window Non-Overflow:**
       Across `n <= 65,536` columns of `<= 24`-bit weights × `16`-bit `BFP16` activations (`|dot| <= 2^54 < 2^62`)
       and `64`-column tiles of `32`-bit `FP32` weights × `24`-bit `BFP24` activations (`|dot| <= 2^60 < 2^62`),
       `BitVec 64` (`i64`) accumulation is overflow-free, fits strictly inside `i64WindowLimit = 2^62`,
       and preserves single-step `rneGridIndex` under `(sig24, exp2)` sticky compaction. -/
theorem vnni_unsigned_bias_hoist_12_8_128_exact :
    -- (1) Universal algebraic bias-hoist, `16`-lane `ZMM` `VPDPBUSD`, multi-block `x_sum` & `eo128`
    ((∀ (n : Nat) (w x : Fin n → Int) (B : Int),
        dotN n (fun k => w k + B) x - B * finSum n x = dotN n w x) ∧
     (∀ (w x : Nat → Int) (B : Int) (n : Nat),
        vecDot (fun k => w k + B) x n - B * vecSum x n = vecDot w x n) ∧
     (∀ (G : Nat) (w x : Fin G → Fin 64 → Int) (u : Fin G → Fin 64 → Nat) (B : Int),
        (∀ g k, (u g k : Int) = w g k + B) →
        finSum G (fun g => finSum 16 (vpdpbusdZmm64 (fun _ => 0) (u g) (x g))) -
          B * finSum G (fun g => finSum 64 (x g)) =
        finSum G (fun g => dot64 (w g) (x g))) ∧
     ((∀ p : Fin 64, eo128Inv64 (eo128Perm64 p) = p) ∧
      (∀ k : Fin 64, eo128Perm64 (eo128Inv64 k) = k) ∧
      (∀ (w x : Fin 64 → Int) (B : Int),
        dot64 (fun p => w (eo128Perm64 p) + B) (fun p => x (eo128Perm64 p)) -
          B * finSum 64 (fun p => x (eo128Perm64 p)) =
        dot64 w x))) ∧
    -- (2) Exact `+12` (`NVFP4`), `+8` (`INT4`), and `+128` (`INT8`) hardware unsigned shifts
    (((∀ byte : Nat, byte < 256 →
         unpackLoNib byte < 16 ∧ unpackHiNib byte < 16 ∧
         unpackHiNib byte * 16 + unpackLoNib byte = byte) ∧
      (∀ c : Fin 16,
         vnniE2M1Plus12Lut c ≤ 24 ∧
         (vnniE2M1Plus12Lut c : Int) = e2m1TwiceVal c + 12 ∧
         ((c.val = 0 ∨ c.val = 8) → vnniE2M1Plus12Lut c = 12)) ∧
      (∀ (n : Nat) (cVec : Fin n → Fin 16) (x : Fin n → Int),
         dotN n (fun k => (vnniE2M1Plus12Lut (cVec k) : Int)) x - 12 * finSum n x =
           dotN n (fun k => e2m1TwiceVal (cVec k)) x)) ∧
     ((∀ nib : Nat, nib < 16 →
         -8 ≤ signExtendInt4 nib ∧ signExtendInt4 nib ≤ 7 ∧
         vnniInt4Xor8 nib < 16 ∧
         (vnniInt4Xor8 nib : Int) = signExtendInt4 nib + 8 ∧
         vnniInt4Xor8 (vnniInt4Xor8 nib) = nib) ∧
      (∀ (n : Nat) (nibVec : Fin n → Nat) (x : Fin n → Int),
         (∀ k : Fin n, nibVec k < 16) →
         dotN n (fun k => (vnniInt4Xor8 (nibVec k) : Int)) x - 8 * finSum n x =
           dotN n (fun k => signExtendInt4 (nibVec k)) x)) ∧
     ((∀ b : Nat, b < 256 →
         -128 ≤ signExtendInt8 b ∧ signExtendInt8 b ≤ 127 ∧
         vnniInt8Xor128 b < 256 ∧
         (vnniInt8Xor128 b : Int) = signExtendInt8 b + 128 ∧
         signExtendInt8 (vnniInt8Xor128 b) = (b : Int) - 128 ∧
         vnniInt8Xor128 (vnniInt8Xor128 b) = b) ∧
      (∀ (n : Nat) (bVec : Fin n → Nat) (x : Fin n → Int),
         (∀ k : Fin n, bVec k < 256) →
         dotN n (fun k => (vnniInt8Xor128 (bVec k) : Int)) x - 128 * finSum n x =
           dotN n (fun k => signExtendInt8 (bVec k)) x))) ∧
    -- (3) Multi-limb `BFP16`/`BFP24`, `UINT8 × UINT8`, `subfmt 12` & `subfmt 20` Horner exactness
    ((∀ (n : Nat) (wU xU : Fin n → Nat), (∀ k : Fin n, wU k < 256) →
        dotN n (fun k => (xU k : Int)) (fun k => signExtendInt8 (vnniInt8Xor128 (wU k))) +
          128 * finSum n (fun k => (xU k : Int)) =
        dotN n (fun k => (wU k : Int)) (fun k => (xU k : Int))) ∧
     (∀ (n : Nat) (w xHi8 : Fin n → Int) (xLo8 : Fin n → Nat) (B : Int),
        256 * (dotN n (fun k => w k + B) xHi8 - B * finSum n xHi8) +
          dotN n (fun k => (xLo8 k : Int)) w =
        dotN n w (fun k => 256 * xHi8 k + (xLo8 k : Int))) ∧
     (∀ (n : Nat) (wHi8 xHi8 : Fin n → Int) (wLo8 xLo8 : Fin n → Nat),
        (∀ k : Fin n, wLo8 k < 256) →
        65536 * (dotN n (fun k => wHi8 k + 128) xHi8 - 128 * finSum n xHi8) +
          256 * (dotN n (fun k => (xLo8 k : Int)) wHi8 + dotN n (fun k => (wLo8 k : Int)) xHi8) +
          (dotN n (fun k => (xLo8 k : Int)) (fun k => signExtendInt8 (vnniInt8Xor128 (wLo8 k))) +
            128 * finSum n (fun k => (xLo8 k : Int))) =
        dotN n (fun k => 256 * wHi8 k + (wLo8 k : Int))
               (fun k => 256 * xHi8 k + (xLo8 k : Int))) ∧
     (∀ (n : Nat) (qHi8 xHi8 : Fin n → Int) (uMid4 uLo4 xLo8 : Fin n → Nat),
        65536 * (dotN n (fun k => qHi8 k + 128) xHi8 - 128 * finSum n xHi8) +
          4096 * dotN n (fun k => (uMid4 k : Int)) xHi8 +
          256 * (dotN n (fun k => (xLo8 k : Int)) qHi8 + dotN n (fun k => (uLo4 k : Int)) xHi8) +
          16 * dotN n (fun k => (xLo8 k : Int)) (fun k => (uMid4 k : Int)) +
          dotN n (fun k => (xLo8 k : Int)) (fun k => (uLo4 k : Int)) =
        dotN n (fun k => 256 * qHi8 k + 16 * (uMid4 k : Int) + (uLo4 k : Int))
               (fun k => 256 * xHi8 k + (xLo8 k : Int)))) ∧
    -- (4) `BitVec 32` (`i32`) register non-overflow across `+12` (`NVFP4`), `+8` (`INT4`), `+128` (`INT8`) for `n <= 65,536`
    ((∀ (n : Nat) (cVec : Fin n → Fin 16) (x : Fin n → BitVec 8), n ≤ 65536 →
        let uBv : Fin n → BitVec 8 := fun k => BitVec.ofNat 8 (vnniE2M1Plus12Lut (cVec k))
        let rawBv := finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))
        let xSumBv := finSumBv32 n (fun k => bv32OfSigned (x k).toInt)
        (rawBv - (BitVec.ofNat 32 12) * xSumBv).toInt =
          dotN n (fun k => e2m1TwiceVal (cVec k)) (fun k => (x k).toInt)) ∧
     (∀ (n : Nat) (nibVec : Fin n → Nat) (x : Fin n → BitVec 8),
        n ≤ 65536 → (∀ k : Fin n, nibVec k < 16) →
        let uBv : Fin n → BitVec 8 := fun k => BitVec.ofNat 8 (vnniInt4Xor8 (nibVec k))
        let rawBv := finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))
        let xSumBv := finSumBv32 n (fun k => bv32OfSigned (x k).toInt)
        (rawBv - (BitVec.ofNat 32 8) * xSumBv).toInt =
          dotN n (fun k => signExtendInt4 (nibVec k)) (fun k => (x k).toInt)) ∧
     (∀ (n : Nat) (bVec : Fin n → Nat) (x : Fin n → BitVec 8),
        n ≤ 65536 → (∀ k : Fin n, bVec k < 256) →
        let uBv : Fin n → BitVec 8 := fun k => BitVec.ofNat 8 (vnniInt8Xor128 (bVec k))
        let rawBv := finSumBv32 n (fun k => bv32OfSigned (((uBv k).toNat : Int) * (x k).toInt))
        let xSumBv := finSumBv32 n (fun k => bv32OfSigned (x k).toInt)
        (rawBv - (BitVec.ofNat 32 128) * xSumBv).toInt =
          dotN n (fun k => signExtendInt8 (bVec k)) (fun k => (x k).toInt))) ∧
    -- (5) `BitVec 64` (`i64`) Horner non-overflow & `62`-bit sticky-`RNE` window exactness
    ((∀ (n : Nat) (qW qX : Fin n → Int) (sig24 : Nat) (K : Int),
        n ≤ 65536 →
        (∀ k : Fin n, -8388608 ≤ qW k ∧ qW k ≤ 8388608) →
        (∀ k : Fin n, -32768 ≤ qX k ∧ qX k ≤ 32768) →
        sig24 < 2 ^ 24 →
        0 < K →
        let accBv64 := finSumBv64 n (fun k => bv64OfSigned (qW k * qX k))
        accBv64.toInt = dotN n qW qX ∧
        (dotN n qW qX).natAbs < i64WindowLimit ∧
        (stickyShr 24 (dotN n qW qX * (sig24 : Int))).natAbs < i64WindowLimit ∧
        rneGridIndex (2 * K) (stickyShr 24 (dotN n qW qX * (sig24 : Int))) =
          rneGridIndex ((2 * K) * ((2 ^ 24 : Nat) : Int)) (dotN n qW qX * (sig24 : Int))) ∧
     (∀ (qW qX : Fin 64 → Int),
        (∀ k : Fin 64, -2147483648 ≤ qW k ∧ qW k ≤ 2147483648) →
        (∀ k : Fin 64, -8388608 ≤ qX k ∧ qX k ≤ 8388608) →
        (finSumBv64 64 (fun k => bv64OfSigned (qW k * qX k))).toInt = dot64 qW qX ∧
        (dot64 qW qX).natAbs < i64WindowLimit)) := by
  refine ⟨⟨vnni_bias_hoist_finSum_exact, vnni_bias_hoist_vecDot_exact, ?_, ?_⟩,
          ⟨?_, ?_, ?_⟩,
          ⟨vnni_u8_u8_xor128_hoist_exact,
           vnni_multilimb_horner_bfp16_bfp24_exact.2.1.1,
           vnni_multilimb_horner_bfp16_bfp24_exact.2.2.1,
           vnni_multilimb_horner_bfp16_bfp24_exact.2.2.2⟩,
          ⟨?_, ?_, ?_⟩,
          ⟨?_, ?_⟩⟩
  · -- (1.c) `16`-lane `ZMM` `VPDPBUSD` + multi-block hoisted `x_sum`
    intro G w x u B huEq
    have hZmm : finSum G (fun g => finSum 16 (vpdpbusdZmm64 (fun _ => 0) (u g) (x g))) =
        finSum G (fun g => dot64 (fun k => w g k + B) (x g)) := by
      apply finSum_congr
      intro g
      rw [vpdpbusdZmm64_sum_eq_dot64, finSum_zero, Int.zero_add]
      unfold dot64 dotN
      apply finSum_congr
      intro k
      dsimp only []
      rw [huEq g k]
    rw [hZmm]
    exact vnni_multi_block_xsum_hoist_exact G w x B
  · -- (1.d) `eo128` bijection & bias-hoisted inner-product invariance
    exact ⟨vnni_eo128_lane_perm_exact.1,
           vnni_eo128_lane_perm_exact.2.1,
           fun w x B => vnni_eo128_lane_perm_exact.2.2.2 64 w x B eo128Perm64 eo128Inv64
             vnni_eo128_lane_perm_exact.1 vnni_eo128_lane_perm_exact.2.1⟩
  · -- (2.a) `+12` `NVFP4` LUT
    refine ⟨fun b hb => ⟨(byte_nibble_pack_unpack_bijection.1 b hb).1,
                         (byte_nibble_pack_unpack_bijection.1 b hb).2.1,
                         (byte_nibble_pack_unpack_bijection.1 b hb).2.2.2⟩,
            vnni_nvfp4_plus12_lut_bijection, ?_⟩
    intro n cVec x
    have hSub : (fun k : Fin n => (vnniE2M1Plus12Lut (cVec k) : Int)) =
        (fun k : Fin n => e2m1TwiceVal (cVec k) + 12) := by
      funext k
      exact (vnni_nvfp4_plus12_lut_bijection (cVec k)).2.1
    rw [hSub]
    exact vnni_bias_hoist_finSum_exact n (fun k => e2m1TwiceVal (cVec k)) x 12
  · -- (2.b) `+8` `INT4` `nib ^ 8`
    refine ⟨vnni_int4_xor8_bijection.1, ?_⟩
    intro n nibVec x hLt
    have hSub : (fun k : Fin n => (vnniInt4Xor8 (nibVec k) : Int)) =
        (fun k : Fin n => signExtendInt4 (nibVec k) + 8) := by
      funext k
      exact (vnni_int4_xor8_bijection.1 (nibVec k) (hLt k)).2.2.2.1
    rw [hSub]
    exact vnni_bias_hoist_finSum_exact n (fun k => signExtendInt4 (nibVec k)) x 8
  · -- (2.c) `+128` `INT8` `byte ^ 128`
    refine ⟨fun b hb =>
      let h := vnni_int8_xor128_bijection.1 b hb
      ⟨h.1, h.2.1, h.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2⟩, ?_⟩
    intro n bVec x hLt
    have hSub : (fun k : Fin n => (vnniInt8Xor128 (bVec k) : Int)) =
        (fun k : Fin n => signExtendInt8 (bVec k) + 128) := by
      funext k
      exact (vnni_int8_xor128_bijection.1 (bVec k) (hLt k)).2.2.2.2.2.1
    rw [hSub]
    exact vnni_bias_hoist_finSum_exact n (fun k => signExtendInt8 (bVec k)) x 128
  · -- (4.a) `BitVec 32` non-overflow for `+12` `NVFP4`
    intro n cVec x hn
    dsimp only []
    have hwR : ∀ k : Fin n, -128 ≤ e2m1TwiceVal (cVec k) ∧ e2m1TwiceVal (cVec k) ≤ 127 := by
      intro k
      have h := vnni_nvfp4_plus12_lut_bijection (cVec k)
      omega
    have huR : ∀ k : Fin n,
        0 ≤ e2m1TwiceVal (cVec k) + ((12 : Nat) : Int) ∧
        e2m1TwiceVal (cVec k) + ((12 : Nat) : Int) ≤ 255 := by
      intro k
      have h := vnni_nvfp4_plus12_lut_bijection (cVec k)
      omega
    have hTermEq : (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (vnniE2M1Plus12Lut (cVec k))).toNat : Int) * (x k).toInt)) =
      (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (e2m1TwiceVal (cVec k) + ((12 : Nat) : Int)).toNat).toNat : Int) * (x k).toInt)) := by
      funext k
      have h := (vnni_nvfp4_plus12_lut_bijection (cVec k)).2.1
      have hNat : vnniE2M1Plus12Lut (cVec k) = (e2m1TwiceVal (cVec k) + ((12 : Nat) : Int)).toNat := by omega
      rw [hNat]
    rw [hTermEq]
    exact (vnni_i32_accumulator_nonOverflow_exact n 12 hn (by omega)
      (fun k => e2m1TwiceVal (cVec k)) x hwR huR).2.2.2
  · -- (4.b) `BitVec 32` non-overflow for `+8` `INT4`
    intro n nibVec x hn hNibLt
    dsimp only []
    have hwR : ∀ k : Fin n, -128 ≤ signExtendInt4 (nibVec k) ∧ signExtendInt4 (nibVec k) ≤ 127 := by
      intro k
      have h := vnni_int4_xor8_bijection.1 (nibVec k) (hNibLt k)
      omega
    have huR : ∀ k : Fin n,
        0 ≤ signExtendInt4 (nibVec k) + ((8 : Nat) : Int) ∧
        signExtendInt4 (nibVec k) + ((8 : Nat) : Int) ≤ 255 := by
      intro k
      have h := vnni_int4_xor8_bijection.1 (nibVec k) (hNibLt k)
      omega
    have hTermEq : (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (vnniInt4Xor8 (nibVec k))).toNat : Int) * (x k).toInt)) =
      (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (signExtendInt4 (nibVec k) + ((8 : Nat) : Int)).toNat).toNat : Int) * (x k).toInt)) := by
      funext k
      have h := (vnni_int4_xor8_bijection.1 (nibVec k) (hNibLt k)).2.2.2.1
      have hNat : vnniInt4Xor8 (nibVec k) = (signExtendInt4 (nibVec k) + ((8 : Nat) : Int)).toNat := by omega
      rw [hNat]
    rw [hTermEq]
    exact (vnni_i32_accumulator_nonOverflow_exact n 8 hn (by omega)
      (fun k => signExtendInt4 (nibVec k)) x hwR huR).2.2.2
  · -- (4.c) `BitVec 32` non-overflow for `+128` `INT8`
    intro n bVec x hn hbLt
    dsimp only []
    have hwR : ∀ k : Fin n, -128 ≤ signExtendInt8 (bVec k) ∧ signExtendInt8 (bVec k) ≤ 127 := by
      intro k
      have h := vnni_int8_xor128_bijection.1 (bVec k) (hbLt k)
      exact ⟨h.1, h.2.1⟩
    have huR : ∀ k : Fin n,
        0 ≤ signExtendInt8 (bVec k) + ((128 : Nat) : Int) ∧
        signExtendInt8 (bVec k) + ((128 : Nat) : Int) ≤ 255 := by
      intro k
      have h := vnni_int8_xor128_bijection.1 (bVec k) (hbLt k)
      omega
    have hTermEq : (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (vnniInt8Xor128 (bVec k))).toNat : Int) * (x k).toInt)) =
      (fun k : Fin n =>
        bv32OfSigned (((BitVec.ofNat 8 (signExtendInt8 (bVec k) + ((128 : Nat) : Int)).toNat).toNat : Int) * (x k).toInt)) := by
      funext k
      have h := (vnni_int8_xor128_bijection.1 (bVec k) (hbLt k)).2.2.2.2.2.1
      have hNat : vnniInt8Xor128 (bVec k) = (signExtendInt8 (bVec k) + ((128 : Nat) : Int)).toNat := by omega
      rw [hNat]
    rw [hTermEq]
    exact (vnni_i32_accumulator_nonOverflow_exact n 128 hn (by omega)
      (fun k => signExtendInt8 (bVec k)) x hwR huR).2.2.2
  · -- (5.a) `BitVec 64` (`i64`) Horner & `62`-bit sticky-`RNE` exactness (`n <= 65,536`, `24b × 16b`)
    intro n qW qX sig24 K hn hwB hxB hSig hKPos
    dsimp only []
    have hElem64 : ∀ k : Fin n,
        -274877906944 ≤ qW k * qX k ∧ qW k * qX k ≤ 274877906944 := by
      intro k
      have hwA : (qW k).natAbs ≤ 8388608 := by have := hwB k; omega
      have hxA : (qX k).natAbs ≤ 32768 := by have := hxB k; omega
      have hpA : (qW k * qX k).natAbs ≤ 8388608 * 32768 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul hwA hxA
      omega
    have hBvElem : ∀ k : Fin n, (bv64OfSigned (qW k * qX k)).toInt = qW k * qX k := by
      intro k
      have hE := hElem64 k
      exact bv64OfSigned_toInt_exact _ (by omega) (by omega)
    have hAcc64 := finSumBv64_toInt_exact n
      (fun k => bv64OfSigned (qW k * qX k))
      (-274877906944) 274877906944 (by omega) (by omega)
      (fun k => by rw [hBvElem k]; exact hElem64 k)
      (by omega) (by omega)
    have hDotEq : (finSumBv64 n (fun k => bv64OfSigned (qW k * qX k))).toInt = dotN n qW qX := by
      rw [hAcc64.1]
      unfold dotN
      exact finSum_congr hBvElem
    have hWinLim : i64WindowLimit = 4611686018427387904 := by decide
    have hDotWin : (dotN n qW qX).natAbs < i64WindowLimit := by
      rw [← hDotEq, hWinLim]
      have h1 := hAcc64.2.1
      have h2 := hAcc64.2.2
      omega
    have hSticky := sticky_i64_dtype_matched_rne_exact.2.2.1 (dotN n qW qX) sig24 K hDotWin hSig hKPos
    exact ⟨hDotEq, hDotWin, hSticky.1, hSticky.2⟩
  · -- (5.b) `BitVec 64` (`i64`) `FP32` `32b × BFP24 24b` `64`-column tile non-overflow (`<= 2^60 < 2^62`)
    intro qW qX hwB hxB
    have hElem64 : ∀ k : Fin 64,
        -18014398509481984 ≤ qW k * qX k ∧ qW k * qX k ≤ 18014398509481984 := by
      intro k
      have hwA : (qW k).natAbs ≤ 2147483648 := by have := hwB k; omega
      have hxA : (qX k).natAbs ≤ 8388608 := by have := hxB k; omega
      have hpA : (qW k * qX k).natAbs ≤ 2147483648 * 8388608 := by
        rw [Int.natAbs_mul]; exact Nat.mul_le_mul hwA hxA
      omega
    have hBvElem : ∀ k : Fin 64, (bv64OfSigned (qW k * qX k)).toInt = qW k * qX k := by
      intro k
      have hE := hElem64 k
      exact bv64OfSigned_toInt_exact _ (by omega) (by omega)
    have hAcc64 := finSumBv64_toInt_exact 64
      (fun k => bv64OfSigned (qW k * qX k))
      (-18014398509481984) 18014398509481984 (by omega) (by omega)
      (fun k => by rw [hBvElem k]; exact hElem64 k)
      (by omega) (by omega)
    have hDotEq : (finSumBv64 64 (fun k => bv64OfSigned (qW k * qX k))).toInt = dot64 qW qX := by
      rw [hAcc64.1]
      unfold dot64 dotN
      exact finSum_congr hBvElem
    have hWinLim : i64WindowLimit = 4611686018427387904 := by decide
    refine ⟨hDotEq, ?_⟩
    rw [← hDotEq, hWinLim]
    have h1 := hAcc64.2.1
    have h2 := hAcc64.2.2
    omega

end LosslessSparseInt4
