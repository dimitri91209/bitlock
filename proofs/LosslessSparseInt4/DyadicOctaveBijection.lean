/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.DyadicOctaveBijection
  ========================================
  Machine-checked formalization of Parameterized Block-Aligned Dyadic Octave-Sliced
  `2:4` Sparse-`INT4` Floating-Point Bijections:
    1. Parameterized floating-point bit layouts `(P, E_bits, bias, S)` across `FP8` `E5M2` (`P=2, S=2`),
       `FP8` `E4M3` (`P=3, S=2`), `BF16` (`P=7, S=3`), `FP16` (`P=10, S=4`), and
       `FP32` (`P=23, S=7`), with complete three-way partition (`+0.0`, `escape`,
       `normal`).
    2. Universal algebraic proof of the disjoint-octave `clz32` recovery bijection
       `(e_max, Q) -> (s, e, m)` with zero per-weight exponent bits stored (valid
       for all `1 <= P <= 26`, including `FP32` `P=23`), plus algebraic kernel-checked
       full-domain bit-pattern verification across all `65,536` `BF16`, `65,536` `FP16`,
       `256` `FP8` (`E4M3`), `256` `FP8` (`E5M2`), and `2^32` `FP32` bit patterns (zero compiler-trusted
       tactics) and `clz64` `FP64` (`P=52, S=15`) full-domain bijection.
    3. Mixed-sign nibble slice representation soundness (`s_{S-1} in [-8,7]` and
       `u_0..u_{S-2} in [0,15]` covering `[-2^{4S-1}, 2^{4S-1}-1]`, exceeding max
       normal `|Q| = (2^{P+1}-1)*8`, with simultaneous zero alignment `Q = 0 <-> all slices = 0`).
    4. Strict termination (`|A_{p+1}| < |A_p|`) and `<= 16`-pass exhaustion of
       iterative `16`-weight block octave extraction.
    5. `NVFP4` (`E2M1` + `UE4M3`) `2 * v in [-12, +12]` exact `Dual-INT4`
       (`[-6, 6] + [-6, 6]`) bijection and the `32`-bit byte-crossbar pack/unpack
       identity `__builtin_amdgcn_perm(hi, lo, 0x07060302)` (`BitVec 32`).

  Used by:
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
    - `LosslessSparseInt4.EntropyAndAmortization`
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.ZeroDivergenceExpDeltaAndFunnel`
    - `LosslessSparseInt4.DirectMatrixCoreAndSuperacc`
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies `engine/src/codec/dyadic_bijections.rs`, `engine/src/common/float_formats.rs`,
      and `gpu_amd/include/integer_float_bijections.hpp` (`v_perm_b32(..., 0x07060302u)`).

  Calls:
    - Lean `4.35.0` `Init` prelude only (zero external imports).
-/

namespace LosslessSparseInt4

/-! ## 1. Foundational Bitwise & Finite-Domain Helpers -/

theorem shiftLeft_or_eq_mul_add (b a k : Nat) (ha : a < 2 ^ k) :
    (b <<< k) ||| a = b * 2 ^ k + a := by
  rw [Nat.shiftLeft_eq]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_or, Nat.mul_comm b (2 ^ k)]
  by_cases hik : i < k
  · have h1 : (2 ^ k * b + a) % 2 ^ k = a := by
      rw [Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt ha]
    have h2 : (2 ^ k * b) % 2 ^ k = 0 := Nat.mul_mod_right (2 ^ k) b
    have ht1 := Nat.testBit_mod_two_pow (2 ^ k * b + a) k i
    simp [hik, h1] at ht1
    have ht2 := Nat.testBit_mod_two_pow (2 ^ k * b) k i
    simp [hik, h2] at ht2
    rw [← ht1, ht2, Bool.false_or]
  · have hge : k ≤ i := by omega
    have haFalse : a.testBit i = false := by
      apply Nat.testBit_lt_two_pow
      exact Nat.lt_of_lt_of_le ha (Nat.pow_le_pow_right (by omega) hge)
    have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
    have hdiv1 : (2 ^ k * b + a) / 2 ^ k = b := by
      rw [Nat.mul_add_div hpos, Nat.div_eq_of_lt ha, Nat.add_zero]
    have hdiv2 : (2 ^ k * b) / 2 ^ k = b := Nat.mul_div_right b hpos
    have hiEq : i = (i - k) + k := by omega
    rw [haFalse, Bool.or_false, hiEq, Nat.testBit_add, Nat.testBit_add, hdiv1, hdiv2]

/-- Decomposes universal verification over `BitVec 8` (`256` values) into `Fin 16 × Fin 16`
    so Lean's kernel `decide` verifies all `256` bytes with zero compiler-trust axioms. -/
theorem forall_bitvec8_of_nibbles (P : BitVec 8 → Bool)
    (h : ∀ hi lo : Fin 16, P (BitVec.ofNat 8 (hi.val * 16 + lo.val)) = true) :
    ∀ b : BitVec 8, P b = true := by
  intro b
  have hlt : b.toNat < 256 := b.isLt
  let hi : Fin 16 := ⟨b.toNat / 16, by omega⟩
  let lo : Fin 16 := ⟨b.toNat % 16, by omega⟩
  have hEq : BitVec.ofNat 8 (hi.val * 16 + lo.val) = b := by
    apply BitVec.eq_of_toNat_eq
    simp [hi, lo]
    omega
  rw [← hEq]
  exact h hi lo

theorem forall_bitvec8_of_fin (P : BitVec 8 → Bool)
    (h : ∀ i : Fin 256, P (BitVec.ofNat 8 i.val) = true) :
    ∀ b : BitVec 8, P b = true := by
  intro b
  have hEq : BitVec.ofNat 8 b.toNat = b := by
    apply BitVec.eq_of_toNat_eq
    simp
  rw [← hEq]
  exact h ⟨b.toNat, b.isLt⟩

theorem forall_bitvec16_of_fin (P : BitVec 16 → Bool)
    (h : ∀ i : Fin 65536, P (BitVec.ofNat 16 i.val) = true) :
    ∀ b : BitVec 16, P b = true := by
  intro b
  have hEq : BitVec.ofNat 16 b.toNat = b := by
    apply BitVec.eq_of_toNat_eq
    simp
  rw [← hEq]
  exact h ⟨b.toNat, b.isLt⟩

/-! ## 2. Parameterized Dyadic Octave `(P, E_bits, bias, S)` Format Specification -/

/-- Special / NaN exponent policy distinguishing standard IEEE all-ones exponent
    formats (`FP8` `E5M2`, `BF16`, `FP16`, `FP32`) from finite-only `FP8` (`E4M3`). -/
inductive EscapePolicy where
  | ieeeAllOnesExp
  | fnMaxExpMaxMan
  deriving DecidableEq, Repr

/-- Parameterized floating-point checkpoint format for dyadic octave slicing. -/
structure Octave2of4ClzFormat where
  name         : String
  totalBits    : Nat
  eBits        : Nat
  pBits        : Nat
  bias         : Nat
  sliceCount   : Nat
  escapePolicy : EscapePolicy
  deriving DecidableEq, Repr

def fmtF8E5M2 : Octave2of4ClzFormat :=
  { name := "F8_E5M2", totalBits := 8, eBits := 5, pBits := 2, bias := 15,
    sliceCount := 2, escapePolicy := .ieeeAllOnesExp }

def fmtF8E4M3 : Octave2of4ClzFormat :=
  { name := "F8_E4M3", totalBits := 8, eBits := 4, pBits := 3, bias := 7,
    sliceCount := 2, escapePolicy := .fnMaxExpMaxMan }

def fmtBF16 : Octave2of4ClzFormat :=
  { name := "BF16", totalBits := 16, eBits := 8, pBits := 7, bias := 127,
    sliceCount := 3, escapePolicy := .ieeeAllOnesExp }

def fmtF16 : Octave2of4ClzFormat :=
  { name := "F16", totalBits := 16, eBits := 5, pBits := 10, bias := 15,
    sliceCount := 4, escapePolicy := .ieeeAllOnesExp }

def fmtF32 : Octave2of4ClzFormat :=
  { name := "F32", totalBits := 32, eBits := 8, pBits := 23, bias := 127,
    sliceCount := 7, escapePolicy := .ieeeAllOnesExp }

/-- Maximum unsigned magnitude `|Q| = (2^(P+1) - 1) * 8` in a 4-octave window. -/
def maxOctaveAbsQ (fmt : Octave2of4ClzFormat) : Nat :=
  (2 ^ (fmt.pBits + 1) - 1) * 8

/-- Structural invariants satisfied by every parameterized dyadic-octave floating-point format. -/
def Octave2of4ClzFormat.WellFormed (fmt : Octave2of4ClzFormat) : Prop :=
  fmt.totalBits = 1 + fmt.eBits + fmt.pBits ∧
  1 ≤ fmt.pBits ∧ fmt.pBits ≤ 26 ∧
  2 ≤ fmt.eBits ∧
  1 ≤ fmt.sliceCount ∧
  maxOctaveAbsQ fmt ≤ 2 ^ (4 * fmt.sliceCount - 1) - 8

/-- Machine-checked format table verification for all 5 `SPEC.md` §2.1 dtypes. -/
theorem octave2of4Clz_canonical_formats_wellFormed :
    fmtF8E5M2.WellFormed ∧ maxOctaveAbsQ fmtF8E5M2 = 56 ∧
    fmtF8E4M3.WellFormed ∧ maxOctaveAbsQ fmtF8E4M3 = 120 ∧
    fmtBF16.WellFormed ∧ maxOctaveAbsQ fmtBF16 = 2040 ∧
    fmtF16.WellFormed ∧ maxOctaveAbsQ fmtF16 = 16376 ∧
    fmtF32.WellFormed ∧ maxOctaveAbsQ fmtF32 = 134217720 := by
  simp [Octave2of4ClzFormat.WellFormed, maxOctaveAbsQ,
        fmtF8E5M2, fmtF8E4M3, fmtBF16, fmtF16, fmtF32]

/-- Extract 1-bit sign, `E_bits` exponent, and `P`-bit mantissa from raw float bits. -/
def extractSign (eBits pBits raw : Nat) : Nat :=
  (raw >>> (eBits + pBits)) &&& 1

def extractExp (eBits pBits raw : Nat) : Nat :=
  (raw >>> pBits) &&& (2 ^ eBits - 1)

def extractMan (pBits raw : Nat) : Nat :=
  raw &&& (2 ^ pBits - 1)

/-- Pack `(s, e, m)` back into raw floating-point bits `(s << (E_bits + P)) | (e << P) | m`. -/
def packFloatBits (eBits pBits s e m : Nat) : Nat :=
  ((s <<< eBits) ||| e) <<< pBits ||| m

theorem packFloatBits_eq_shift_or (eBits pBits s e m : Nat)
    (he : e < 2 ^ eBits) (hm : m < 2 ^ pBits) :
    packFloatBits eBits pBits s e m =
      (s <<< (eBits + pBits)) ||| (e <<< pBits) ||| m ∧
    packFloatBits eBits pBits s e m =
      (s * 2 ^ eBits + e) * 2 ^ pBits + m := by
  unfold packFloatBits
  have hse : (s <<< eBits) ||| e = s * 2 ^ eBits + e :=
    shiftLeft_or_eq_mul_add s e eBits he
  have h1 : (((s <<< eBits) ||| e) <<< pBits) ||| m =
      (s * 2 ^ eBits + e) * 2 ^ pBits + m := by
    rw [hse]
    exact shiftLeft_or_eq_mul_add (s * 2 ^ eBits + e) m pBits hm
  refine ⟨?_, h1⟩
  have hep : (e <<< pBits) ||| m = e * 2 ^ pBits + m :=
    shiftLeft_or_eq_mul_add e m pBits hm
  have hepLt : e * 2 ^ pBits + m < 2 ^ (eBits + pBits) := by
    rw [Nat.pow_add]
    have hle : e + 1 ≤ 2 ^ eBits := by omega
    have hmul := Nat.mul_le_mul_right (2 ^ pBits) hle
    rw [Nat.add_mul, Nat.one_mul] at hmul
    omega
  have h2 : (s <<< (eBits + pBits)) ||| ((e <<< pBits) ||| m) =
      s * 2 ^ (eBits + pBits) + (e * 2 ^ pBits + m) := by
    rw [hep]
    exact shiftLeft_or_eq_mul_add s (e * 2 ^ pBits + m) (eBits + pBits) hepLt
  have hAssoc : ((s <<< (eBits + pBits)) ||| (e <<< pBits)) ||| m =
      (s <<< (eBits + pBits)) ||| ((e <<< pBits) ||| m) := by
    apply Nat.eq_of_testBit_eq
    intro i
    simp [Nat.testBit_or, Bool.or_assoc]
  rw [h1, hAssoc, h2, Nat.pow_add, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc]

/-- Universal bit-field pack/unpack bijection for arbitrary `(eBits, pBits)`. -/
theorem packFloatBits_extract_bijection (eBits pBits : Nat) :
    (∀ raw : Nat, raw < 2 ^ (1 + eBits + pBits) →
      extractSign eBits pBits raw < 2 ∧
      extractExp eBits pBits raw < 2 ^ eBits ∧
      extractMan pBits raw < 2 ^ pBits ∧
      packFloatBits eBits pBits
        (extractSign eBits pBits raw)
        (extractExp eBits pBits raw)
        (extractMan pBits raw) = raw) ∧
    (∀ s e m : Nat, s < 2 → e < 2 ^ eBits → m < 2 ^ pBits →
      let raw := packFloatBits eBits pBits s e m
      raw < 2 ^ (1 + eBits + pBits) ∧
      extractSign eBits pBits raw = s ∧
      extractExp eBits pBits raw = e ∧
      extractMan pBits raw = m) := by
  have hTwo1 : (2 ^ 1 - 1 : Nat) = 1 := rfl
  refine ⟨?_, ?_⟩
  · intro raw hraw
    have hpPos : 0 < 2 ^ pBits := Nat.two_pow_pos pBits
    have hePos : 0 < 2 ^ eBits := Nat.two_pow_pos eBits
    have hmEq : extractMan pBits raw = raw % 2 ^ pBits := by
      unfold extractMan
      exact Nat.and_two_pow_sub_one_eq_mod raw pBits
    have heEq : extractExp eBits pBits raw = (raw / 2 ^ pBits) % 2 ^ eBits := by
      unfold extractExp
      rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod]
    have hsBound : raw / 2 ^ (eBits + pBits) < 2 := by
      have hPow : 2 ^ (1 + eBits + pBits) = 2 * 2 ^ (eBits + pBits) := by
        rw [Nat.add_assoc, Nat.pow_add]
      rw [hPow] at hraw
      exact Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hraw)
    have hsEq : extractSign eBits pBits raw = raw / 2 ^ (eBits + pBits) := by
      unfold extractSign
      rw [Nat.shiftRight_eq_div_pow, ← hTwo1, Nat.and_two_pow_sub_one_eq_mod]
      exact Nat.mod_eq_of_lt hsBound
    have hmLt : extractMan pBits raw < 2 ^ pBits := by
      rw [hmEq]; exact Nat.mod_lt raw hpPos
    have heLt : extractExp eBits pBits raw < 2 ^ eBits := by
      rw [heEq]; exact Nat.mod_lt _ hePos
    have hsLt : extractSign eBits pBits raw < 2 := by
      rw [hsEq]; exact hsBound
    refine ⟨hsLt, heLt, hmLt, ?_⟩
    rw [(packFloatBits_eq_shift_or eBits pBits _ _ _ heLt hmLt).2, hsEq, heEq, hmEq]
    have hDivDiv : raw / 2 ^ (eBits + pBits) = (raw / 2 ^ pBits) / 2 ^ eBits := by
      rw [Nat.add_comm eBits pBits, Nat.pow_add, Nat.div_div_eq_div_mul]
    rw [hDivDiv]
    have hq1 := Nat.div_add_mod (raw / 2 ^ pBits) (2 ^ eBits)
    rw [Nat.mul_comm (2 ^ eBits)] at hq1
    rw [hq1, Nat.mul_comm _ (2 ^ pBits)]
    exact Nat.div_add_mod raw (2 ^ pBits)
  · intro s e m hs he hm
    dsimp only []
    have hpPos : 0 < 2 ^ pBits := Nat.two_pow_pos pBits
    have hePos : 0 < 2 ^ eBits := Nat.two_pow_pos eBits
    have hPack := (packFloatBits_eq_shift_or eBits pBits s e m he hm).2
    have hBound : packFloatBits eBits pBits s e m < 2 ^ (1 + eBits + pBits) := by
      rw [hPack, Nat.add_assoc, Nat.pow_add, Nat.pow_add]
      have hs1 : s + 1 ≤ 2 := by omega
      have hseLt : s * 2 ^ eBits + e + 1 ≤ 2 * 2 ^ eBits := by
        have hm1 := Nat.mul_le_mul_right (2 ^ eBits) hs1
        rw [Nat.add_mul, Nat.one_mul] at hm1
        omega
      have hm2 := Nat.mul_le_mul_right (2 ^ pBits) hseLt
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_assoc] at hm2
      have hTwo1Pow : (2 ^ 1 : Nat) = 2 := rfl
      rw [hTwo1Pow]
      omega
    have hDivP : packFloatBits eBits pBits s e m / 2 ^ pBits = s * 2 ^ eBits + e := by
      rw [hPack, Nat.mul_comm (s * 2 ^ eBits + e) (2 ^ pBits),
          Nat.mul_add_div hpPos, Nat.div_eq_of_lt hm, Nat.add_zero]
    have hModP : packFloatBits eBits pBits s e m % 2 ^ pBits = m := by
      rw [hPack, Nat.mul_comm (s * 2 ^ eBits + e) (2 ^ pBits),
          Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hm]
    have hDivEP : packFloatBits eBits pBits s e m / 2 ^ (eBits + pBits) = s := by
      rw [Nat.add_comm eBits pBits, Nat.pow_add, ← Nat.div_div_eq_div_mul, hDivP,
          Nat.mul_comm s (2 ^ eBits), Nat.mul_add_div hePos, Nat.div_eq_of_lt he, Nat.add_zero]
    have hModE : (s * 2 ^ eBits + e) % 2 ^ eBits = e := by
      rw [Nat.mul_comm s (2 ^ eBits), Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt he]
    refine ⟨hBound, ?_, ?_, ?_⟩
    · unfold extractSign
      rw [Nat.shiftRight_eq_div_pow, hDivEP, ← hTwo1,
          Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hs]
    · unfold extractExp
      rw [Nat.shiftRight_eq_div_pow, Nat.and_two_pow_sub_one_eq_mod, hDivP, hModE]
    · unfold extractMan
      rw [Nat.and_two_pow_sub_one_eq_mod, hModP]

/-- Non-normal / special escape predicate (`SPEC.md` §2.1):
    `-0.0`, subnormals (`e = 0 ∧ m ≠ 0`), and `Inf`/`NaN` (`e = 2^E - 1` for IEEE;
    `e = 2^E - 1 ∧ m = 2^P - 1` for `FP8` `E4M3`). Note `+0.0` (`raw = 0`) is NOT an escape. -/
def isEscapeRaw (fmt : Octave2of4ClzFormat) (raw : Nat) : Bool :=
  if raw == 0 then false
  else
    let e := extractExp fmt.eBits fmt.pBits raw
    let m := extractMan fmt.pBits raw
    if e == 0 then true
    else
      match fmt.escapePolicy with
      | .ieeeAllOnesExp => e == (2 ^ fmt.eBits - 1)
      | .fnMaxExpMaxMan => (e == (2 ^ fmt.eBits - 1)) && (m == (2 ^ fmt.pBits - 1))

/-- Normal non-zero finite predicate (`SPEC.md` §2.1). -/
def isNormalRaw (fmt : Octave2of4ClzFormat) (raw : Nat) : Bool :=
  (raw != 0) && !(isEscapeRaw fmt raw)

/-- Maximum normal exponent permitted by `fmt`: `2^E - 2` for IEEE formats and `2^E - 1` (`15`) for `FP8` `E4M3`. -/
def maxNormalExp (fmt : Octave2of4ClzFormat) : Nat :=
  match fmt.escapePolicy with
  | .ieeeAllOnesExp => 2 ^ fmt.eBits - 2
  | .fnMaxExpMaxMan => 2 ^ fmt.eBits - 1

/-- Three-way mutually exclusive classification of every floating-point bit pattern. -/
theorem octave2of4Clz_three_way_partition (fmt : Octave2of4ClzFormat) (hWF : fmt.WellFormed) (raw : Nat)
    (hRaw : raw < 2 ^ fmt.totalBits) :
    ((raw == 0) = true ∧ isEscapeRaw fmt raw = false ∧ isNormalRaw fmt raw = false) ∨
    ((raw == 0) = false ∧ isEscapeRaw fmt raw = true ∧ isNormalRaw fmt raw = false) ∨
    ((raw == 0) = false ∧ isEscapeRaw fmt raw = false ∧ isNormalRaw fmt raw = true ∧
      1 ≤ extractExp fmt.eBits fmt.pBits raw ∧
      extractExp fmt.eBits fmt.pBits raw ≤ maxNormalExp fmt ∧
      extractSign fmt.eBits fmt.pBits raw < 2 ∧
      extractExp fmt.eBits fmt.pBits raw < 2 ^ fmt.eBits ∧
      extractMan fmt.pBits raw < 2 ^ fmt.pBits) := by
  have hTot : fmt.totalBits = 1 + fmt.eBits + fmt.pBits := hWF.1
  have hePowGe : 4 ≤ 2 ^ fmt.eBits := by
    have h2 : 2 ^ 2 ≤ 2 ^ fmt.eBits := Nat.pow_le_pow_right (by omega) hWF.2.2.2.1
    omega
  rw [hTot] at hRaw
  have hFields := (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw hRaw
  by_cases hZero : raw = 0
  · subst hZero
    left
    simp [isEscapeRaw, isNormalRaw]
  · have hbZero : (raw == 0) = false := beq_false_of_ne hZero
    by_cases hEsc : isEscapeRaw fmt raw = true
    · right; left
      simp [hbZero, hEsc, isNormalRaw]
    · right; right
      have hbEsc : isEscapeRaw fmt raw = false := Bool.eq_false_iff.mpr hEsc
      have hbNorm : isNormalRaw fmt raw = true := by simp [isNormalRaw, hZero, hbEsc]
      have hePos : 1 ≤ extractExp fmt.eBits fmt.pBits raw := by
        by_cases he0 : extractExp fmt.eBits fmt.pBits raw = 0
        · exfalso
          have : isEscapeRaw fmt raw = true := by simp [isEscapeRaw, hbZero, he0]
          exact hEsc this
        · omega
      have heMax : extractExp fmt.eBits fmt.pBits raw ≤ maxNormalExp fmt := by
        unfold maxNormalExp
        cases hPol : fmt.escapePolicy with
        | ieeeAllOnesExp =>
          dsimp only []
          have heLt := hFields.2.1
          by_cases hAll1 : extractExp fmt.eBits fmt.pBits raw = 2 ^ fmt.eBits - 1
          · exfalso
            have : isEscapeRaw fmt raw = true := by
              simp [isEscapeRaw, hbZero, hPol, hAll1]
            exact hEsc this
          · omega
        | fnMaxExpMaxMan =>
          dsimp only []
          have heLt := hFields.2.1
          omega
      exact ⟨hbZero, hbEsc, hbNorm, hePos, heMax, hFields.1, hFields.2.1, hFields.2.2.1⟩

/-! ## 3. Disjoint-Octave `clz32` Recovery Bijection (`(e_max, Q) -> (s, e, m)`) -/

/-- Binary bit-length of a natural number (`bitLen 0 = 0`, `bitLen n = floor(log2 n) + 1` for `n > 0`). -/
def bitLen (n : Nat) : Nat :=
  if n = 0 then 0 else 1 + bitLen (n / 2)
termination_by n
decreasing_by
  apply Nat.div_lt_self <;> omega

/-- 32-bit count-leading-zeros (`clz32`), matching hardware `u32::leading_zeros()` /
    AMDGCN `v_ffbh_u32` / WGSL `31 - firstLeadingBit(x)`. -/
def clz32 (x : BitVec 32) : Nat :=
  32 - bitLen x.toNat

/-- Hardware top-down MSB scan specification for `clz32` (`0..32`). -/
def clz32ScanAux (x : BitVec 32) : Nat → Nat
  | 0 => 0
  | k + 1 => if x.toNat ≥ 2 ^ k then 0 else 1 + clz32ScanAux x k

theorem bitLen_eq_of_two_pow_range (d n : Nat)
    (hLo : 2 ^ d ≤ n) (hHi : n < 2 ^ (d + 1)) :
    bitLen n = d + 1 := by
  induction d generalizing n with
  | zero =>
    have hn1 : n = 1 := by simp at hLo hHi; omega
    subst hn1
    unfold bitLen
    simp [bitLen]
  | succ d ih =>
    have hn0 : n ≠ 0 := by
      have hp := Nat.two_pow_pos (d + 1)
      omega
    rw [bitLen]
    simp only [hn0, ↓reduceIte]
    have hLoDiv : 2 ^ d ≤ n / 2 := by
      have hPow : 2 ^ (d + 1) = 2 * 2 ^ d := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [hPow] at hLo
      omega
    have hHiDiv : n / 2 < 2 ^ (d + 1) := by
      have hPow : 2 ^ (d + 1 + 1) = 2 * 2 ^ (d + 1) := by rw [Nat.pow_succ, Nat.mul_comm]
      rw [hPow] at hHi
      omega
    rw [ih (n / 2) hLoDiv hHiDiv]
    omega

theorem bitLen_le_of_lt_two_pow (w n : Nat) (h : n < 2 ^ w) :
    bitLen n ≤ w := by
  induction w generalizing n with
  | zero =>
    have hn0 : n = 0 := by simp at h; omega
    subst hn0
    simp [bitLen]
  | succ w ih =>
    by_cases hn0 : n = 0
    · subst hn0; simp [bitLen]
    · rw [bitLen]; simp only [hn0, ↓reduceIte]
      have hDiv : n / 2 < 2 ^ w := by
        rw [Nat.pow_succ] at h
        omega
      have hSub := ih (n / 2) hDiv
      omega

/-- Equivalence between `clz32` (`32 - bitLen`) and top-down MSB scan over all `2^32` `BitVec 32` words. -/
theorem clz32_eq_msb_scan (x : BitVec 32) :
    clz32 x = clz32ScanAux x 32 := by
  have hAux : ∀ w : Nat, x.toNat < 2 ^ w → w - bitLen x.toNat = clz32ScanAux x w := by
    intro w hw
    induction w with
    | zero =>
      have hx0 : x.toNat = 0 := by simp at hw; omega
      simp [clz32ScanAux, hx0, bitLen]
    | succ w ih =>
      unfold clz32ScanAux
      by_cases hGe : x.toNat ≥ 2 ^ w
      · simp only [hGe, ↓reduceIte]
        have hb := bitLen_eq_of_two_pow_range w x.toNat hGe hw
        omega
      · simp only [hGe, ↓reduceIte]
        have hLt : x.toNat < 2 ^ w := by omega
        have hSub := ih hLt
        have hbLe := bitLen_le_of_lt_two_pow w x.toNat hLt
        omega
  exact hAux 32 x.isLt

/-- Exact signed significand `M = (-1)^s * (2^P + m)`. -/
def signedSignificand (s pBits m : Nat) : Int :=
  let sig : Int := ((2 ^ pBits + m : Nat) : Int)
  if s == 1 then -sig else sig

/-- Encode normal weight `(s, e, m)` relative to block max exponent `e_max` (`e_max - e <= 3`). -/
def encodeNormalOctave (pBits eMax s e m : Nat) : Int :=
  let k := 3 - (eMax - e)
  let absQ : Nat := (2 ^ pBits + m) * (2 ^ k)
  if s == 1 then -(absQ : Int) else (absQ : Int)

/-- Recover `(s, e, m)` from `(e_max, Q)` alone using `clz32` (zero per-weight exponent bits!). -/
def decodeNormalOctaveClz (pBits eMax : Nat) (Q : Int) : Nat × Nat × Nat :=
  let s : Nat := if Q < 0 then 1 else 0
  let absQ : Nat := Q.natAbs
  let k : Nat := (31 - clz32 (BitVec.ofNat 32 absQ)) - pBits
  let e : Nat := eMax - (3 - k)
  let m : Nat := (absQ >>> k) - (2 ^ pBits)
  (s, e, m)

/-- Pairwise disjointness of the 4 dyadic octave bands `[2^(P+k), 2^(P+k+1) - 1]`. -/
theorem octave_bands_pairwise_disjoint (pBits k1 k2 q1 q2 : Nat)
    (hkNe : k1 ≠ k2)
    (hq1Lo : 2 ^ (pBits + k1) ≤ q1) (hq1Hi : q1 < 2 ^ (pBits + k1 + 1))
    (hq2Lo : 2 ^ (pBits + k2) ≤ q2) (hq2Hi : q2 < 2 ^ (pBits + k2 + 1)) :
    q1 ≠ q2 := by
  by_cases hLt : k1 < k2
  · have hLe : pBits + k1 + 1 ≤ pBits + k2 := by omega
    have hPow : 2 ^ (pBits + k1 + 1) ≤ 2 ^ (pBits + k2) :=
      Nat.pow_le_pow_right (by omega) hLe
    omega
  · have hGt : k2 < k1 := by omega
    have hLe : pBits + k2 + 1 ≤ pBits + k1 := by omega
    have hPow : 2 ^ (pBits + k2 + 1) ≤ 2 ^ (pBits + k1) :=
      Nat.pow_le_pow_right (by omega) hLe
    omega

/-- **Universal Algebraic `clz32` Octave Recovery Bijection (`SPEC.md` §2.2):**
    Valid for ALL `1 <= P <= 26` (covering `FP8` `E5M2` `P=2`, `FP8` `E4M3` `P=3`,
    `BF16` `P=7`, `FP16` `P=10`, and `FP32` `P=23`) and ALL normal exponents
    `1 <= e <= e_max` within the 4-octave window `e_max - e <= 3`. -/
theorem clz_octave_recovery_bijection
    (pBits eMax s e m : Nat)
    (hP : 1 ≤ pBits ∧ pBits ≤ 26)
    (hs : s < 2)
    (hm : m < 2 ^ pBits)
    (hePos : 1 ≤ e)
    (heLe : e ≤ eMax)
    (hWin : eMax - e ≤ 3) :
    let Q := encodeNormalOctave pBits eMax s e m
    Q ≠ 0 ∧
    Q.natAbs ≤ (2 ^ (pBits + 1) - 1) * 8 ∧
    decodeNormalOctaveClz pBits eMax Q = (s, e, m) ∧
    Q * ((2 ^ eMax : Nat) : Int) = signedSignificand s pBits m * ((2 ^ (e + 3) : Nat) : Int) := by
  dsimp only []
  let k := 3 - (eMax - e)
  let absQ : Nat := (2 ^ pBits + m) * (2 ^ k)
  have hkLe3 : k ≤ 3 := by omega
  have hSigPos : 0 < 2 ^ pBits + m := by
    have := Nat.two_pow_pos pBits
    omega
  have hkPos : 0 < 2 ^ k := Nat.two_pow_pos k
  have habsPos : 0 < absQ := Nat.mul_pos hSigPos hkPos
  have habsLo : 2 ^ (pBits + k) ≤ absQ := by
    dsimp [absQ]
    rw [Nat.pow_add]
    exact Nat.mul_le_mul_right (2 ^ k) (by omega)
  have habsHi : absQ < 2 ^ (pBits + k + 1) := by
    dsimp [absQ]
    have hSigLt : 2 ^ pBits + m < 2 ^ (pBits + 1) := by
      rw [Nat.pow_succ]; omega
    have hMul := Nat.mul_lt_mul_of_pos_right hSigLt hkPos
    have hExpEq : pBits + 1 + k = pBits + k + 1 := by omega
    rw [← Nat.pow_add, hExpEq] at hMul
    exact hMul
  have habsMax : absQ ≤ (2 ^ (pBits + 1) - 1) * 8 := by
    dsimp [absQ]
    have hSigLe : 2 ^ pBits + m ≤ 2 ^ (pBits + 1) - 1 := by
      rw [Nat.pow_succ]; omega
    have hkPowLe : 2 ^ k ≤ 8 := by
      have : 2 ^ k ≤ 2 ^ 3 := Nat.pow_le_pow_right (by omega) hkLe3
      omega
    exact Nat.mul_le_mul hSigLe hkPowLe
  have habsLt32 : absQ < 2 ^ 32 := by
    have hExpLe : pBits + k + 1 ≤ 32 := by omega
    exact Nat.lt_of_lt_of_le habsHi (Nat.pow_le_pow_right (by omega) hExpLe)
  have hBvToNat : (BitVec.ofNat 32 absQ).toNat = absQ := by
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt habsLt32]
  have hBitLen : bitLen absQ = pBits + k + 1 :=
    bitLen_eq_of_two_pow_range (pBits + k) absQ habsLo habsHi
  have hClz : clz32 (BitVec.ofNat 32 absQ) = 31 - (pBits + k) := by
    unfold clz32
    rw [hBvToNat, hBitLen]
    omega
  have hkRec : (31 - clz32 (BitVec.ofNat 32 absQ)) - pBits = k := by
    rw [hClz]; omega
  have heRec : eMax - (3 - k) = e := by omega
  have hmRec : (absQ >>> k) - 2 ^ pBits = m := by
    rw [Nat.shiftRight_eq_div_pow]
    dsimp [absQ]
    rw [Nat.mul_div_cancel (2 ^ pBits + m) hkPos]
    omega
  have hPowId : 2 ^ k * 2 ^ eMax = 2 ^ (e + 3) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  by_cases hs1 : s = 1
  · subst hs1
    have hQ : encodeNormalOctave pBits eMax 1 e m = -(absQ : Int) := by
      unfold encodeNormalOctave; simp [absQ, k]
    rw [hQ]
    have hNeg : (-(absQ : Int)) < 0 := by omega
    have hNatAbs : (-(absQ : Int)).natAbs = absQ := Int.natAbs_neg (absQ : Int)
    refine ⟨by omega, by rw [hNatAbs]; exact habsMax, ?_, ?_⟩
    · unfold decodeNormalOctaveClz
      simp only [hNeg, ↓reduceIte, hNatAbs, hkRec, heRec, hmRec]
    · unfold signedSignificand
      simp only [beq_self_eq_true, ↓reduceIte]
      have hMulNat : absQ * 2 ^ eMax = (2 ^ pBits + m) * 2 ^ (e + 3) := by
        dsimp [absQ]
        rw [Nat.mul_assoc, hPowId]
      rw [Int.neg_mul, Int.neg_mul]
      apply congrArg Neg.neg
      rw [← Int.natCast_mul, ← Int.natCast_mul, hMulNat]
  · have hs0 : s = 0 := by omega
    subst hs0
    have hQ : encodeNormalOctave pBits eMax 0 e m = (absQ : Int) := by
      unfold encodeNormalOctave; simp [absQ, k]
    rw [hQ]
    have hNotNeg : ¬ ((absQ : Int) < 0) := by omega
    have hNatAbs : (absQ : Int).natAbs = absQ := rfl
    refine ⟨by omega, by rw [hNatAbs]; exact habsMax, ?_, ?_⟩
    · unfold decodeNormalOctaveClz
      simp only [hNotNeg, ↓reduceIte, hNatAbs, hkRec, heRec, hmRec]
    · unfold signedSignificand
      have hb0 : ((0 : Nat) == 1) = false := rfl
      simp only [hb0, Bool.false_eq_true, ↓reduceIte]
      have hMulNat : absQ * 2 ^ eMax = (2 ^ pBits + m) * 2 ^ (e + 3) := by
        dsimp [absQ]
        rw [Nat.mul_assoc, hPowId]
      have hCast : ((absQ * 2 ^ eMax : Nat) : Int) =
          (((2 ^ pBits + m) * 2 ^ (e + 3) : Nat) : Int) := congrArg Int.ofNat hMulNat
      rw [Int.natCast_mul, Int.natCast_mul] at hCast
      exact hCast

/-- Full-domain single-element dyadic-octave code covering `+0.0`, `escape`, and `normal` `(eMax, Q)`. -/
inductive Octave2of4ClzElemCode where
  | zeroQ                           -- `+0.0` (`Q = 0`, `0` escape records)
  | escapeBits (raw : Nat)          -- `-0.0` / subnormal / `Inf` / `NaN`
  | normalOctave (eMax : Nat) (Q : Int)
  deriving DecidableEq, Repr

def encodeOctave2of4ClzElem (fmt : Octave2of4ClzFormat) (raw : Nat) (deltaE : Nat) : Octave2of4ClzElemCode :=
  if raw == 0 then .zeroQ
  else if isEscapeRaw fmt raw then .escapeBits raw
  else
    let s := extractSign fmt.eBits fmt.pBits raw
    let e := extractExp fmt.eBits fmt.pBits raw
    let m := extractMan fmt.pBits raw
    let eMax := e + deltaE
    .normalOctave eMax (encodeNormalOctave fmt.pBits eMax s e m)

def decodeOctave2of4ClzElem (fmt : Octave2of4ClzFormat) : Octave2of4ClzElemCode → Nat
  | .zeroQ => 0
  | .escapeBits raw => raw
  | .normalOctave eMax Q =>
    if Q == 0 then 0
    else
      let (s, e, m) := decodeNormalOctaveClz fmt.pBits eMax Q
      packFloatBits fmt.eBits fmt.pBits s e m

/-- **Universal Full-Domain Bit-Exact Round-Trip Theorem (`SPEC.md` §2.1 & §2.2):**
    Holds for EVERY well-formed floating-point format (including all `2^32` `FP32` bit patterns!)
    and every octave offset `deltaE <= 3`. -/
theorem octave2of4Clz_universal_full_domain_roundtrip
    (fmt : Octave2of4ClzFormat) (hWF : fmt.WellFormed)
    (raw : BitVec fmt.totalBits) (deltaE : Nat) (hDelta : deltaE ≤ 3) :
    BitVec.ofNat fmt.totalBits (decodeOctave2of4ClzElem fmt (encodeOctave2of4ClzElem fmt raw.toNat deltaE)) = raw := by
  apply BitVec.eq_of_toNat_eq
  have hRawLt : raw.toNat < 2 ^ fmt.totalBits := raw.isLt
  have hPart := octave2of4Clz_three_way_partition fmt hWF raw.toNat hRawLt
  rcases hPart with hZero | hEsc | hNorm
  · have hr0 : raw.toNat = 0 := beq_iff_eq.mp hZero.1
    simp [encodeOctave2of4ClzElem, decodeOctave2of4ClzElem, hr0]
  · simp [encodeOctave2of4ClzElem, decodeOctave2of4ClzElem, hEsc.1, hEsc.2.1]
  · rcases hNorm with ⟨hb0, hbEsc, _, hePos, _, hsLt, _, hmLt⟩
    have hClz := clz_octave_recovery_bijection fmt.pBits
      (extractExp fmt.eBits fmt.pBits raw.toNat + deltaE)
      (extractSign fmt.eBits fmt.pBits raw.toNat)
      (extractExp fmt.eBits fmt.pBits raw.toNat)
      (extractMan fmt.pBits raw.toNat)
      ⟨hWF.2.1, hWF.2.2.1⟩ hsLt hmLt hePos (by omega) (by omega)
    have hQNe0 : (encodeNormalOctave fmt.pBits
        (extractExp fmt.eBits fmt.pBits raw.toNat + deltaE)
        (extractSign fmt.eBits fmt.pBits raw.toNat)
        (extractExp fmt.eBits fmt.pBits raw.toNat)
        (extractMan fmt.pBits raw.toNat) == 0) = false :=
      beq_false_of_ne hClz.1
    have hTot : fmt.totalBits = 1 + fmt.eBits + fmt.pBits := hWF.1
    have hPackRaw : packFloatBits fmt.eBits fmt.pBits
        (extractSign fmt.eBits fmt.pBits raw.toNat)
        (extractExp fmt.eBits fmt.pBits raw.toNat)
        (extractMan fmt.pBits raw.toNat) = raw.toNat := by
      have hRawLt' : raw.toNat < 2 ^ (1 + fmt.eBits + fmt.pBits) := by rw [← hTot]; exact hRawLt
      exact (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw.toNat hRawLt' |>.2.2.2
    have hDecEq : decodeOctave2of4ClzElem fmt (encodeOctave2of4ClzElem fmt raw.toNat deltaE) = raw.toNat := by
      unfold encodeOctave2of4ClzElem
      simp only [hb0, Bool.false_eq_true, ↓reduceIte, hbEsc]
      unfold decodeOctave2of4ClzElem
      dsimp only []
      rw [hQNe0]
      simp only [Bool.false_eq_true, ↓reduceIte, hClz.2.2.1]
      exact hPackRaw
    rw [hDecEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hRawLt]

/-! ## 4. Mixed-Sign Nibble Slice Soundness & Simultaneous Zero Alignment (`SPEC.md` §2.3) -/

/-- Unsigned base-16 sum `\sum_{r=0}^{n-1} u(r) * 16^r`. -/
def lowNibblePlaceSum : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | n + 1, u => lowNibblePlaceSum n u + u n * (16 ^ n)

/-- Extract balanced signed top nibble `s_{S-1} = Q / 16^(S-1) in [-8, 7]`. -/
def topSignedNibble (S : Nat) (Q : Int) : Int :=
  Q / ((16 ^ (S - 1) : Nat) : Int)

/-- Extract unsigned lower nibble `u_r in [0, 15]` (`0 <= r < S - 1`). -/
def lowUnsignedNibble (S : Nat) (Q : Int) (r : Nat) : Nat :=
  let lowNat := (Q % ((16 ^ (S - 1) : Nat) : Int)).toNat
  (lowNat / (16 ^ r)) % 16

/-- Reconstruct integer `Q` from top signed nibble `s_{S-1}` and unsigned lower nibbles `u_0..u_{S-2}`. -/
def reconstructFromNibbles (S : Nat) (top : Int) (u : Nat → Nat) : Int :=
  top * ((16 ^ (S - 1) : Nat) : Int) + (lowNibblePlaceSum (S - 1) u : Int)

theorem lowNibblePlaceSum_shift (n : Nat) (u : Nat → Nat) :
    lowNibblePlaceSum (n + 1) u = u 0 + 16 * lowNibblePlaceSum n (fun r => u (r + 1)) := by
  induction n with
  | zero =>
    simp [lowNibblePlaceSum]
  | succ n ih =>
    calc
      lowNibblePlaceSum (n + 2) u
        = lowNibblePlaceSum (n + 1) u + u (n + 1) * (16 ^ (n + 1)) := rfl
      _ = (u 0 + 16 * lowNibblePlaceSum n (fun r => u (r + 1))) + u (n + 1) * (16 ^ n * 16) := by
            rw [ih, Nat.pow_succ]
      _ = u 0 + 16 * (lowNibblePlaceSum n (fun r => u (r + 1)) + u (n + 1) * (16 ^ n)) := by
            rw [← Nat.mul_assoc, Nat.mul_comm (u (n + 1) * 16 ^ n) 16]
            omega
      _ = u 0 + 16 * lowNibblePlaceSum (n + 1) (fun r => u (r + 1)) := rfl

theorem lowNibblePlaceSum_congr (n : Nat) (u v : Nat → Nat)
    (h : ∀ r, r < n → u r = v r) :
    lowNibblePlaceSum n u = lowNibblePlaceSum n v := by
  induction n with
  | zero => rfl
  | succ n ih =>
    unfold lowNibblePlaceSum
    rw [ih (fun r hr => h r (by omega)), h n (by omega)]

theorem lowNibblePlaceSum_lt (n : Nat) (u : Nat → Nat) (hu : ∀ r, r < n → u r < 16) :
    lowNibblePlaceSum n u < 16 ^ n := by
  induction n with
  | zero => simp [lowNibblePlaceSum]
  | succ n ih =>
    unfold lowNibblePlaceSum
    have hSub := ih (fun r hr => hu r (by omega))
    have hun : u n ≤ 15 := by have := hu n (by omega); omega
    have hMul := Nat.mul_le_mul_right (16 ^ n) hun
    rw [Nat.pow_succ]
    omega

theorem lowNibblePlaceSum_eq_zero_iff (n : Nat) (u : Nat → Nat) :
    lowNibblePlaceSum n u = 0 ↔ (∀ r, r < n → u r = 0) := by
  induction n with
  | zero =>
    simp [lowNibblePlaceSum]
  | succ n ih =>
    unfold lowNibblePlaceSum
    have hPowPos : 0 < 16 ^ n := Nat.pow_pos (by omega)
    constructor
    · intro hSum r hr
      have hLeft : lowNibblePlaceSum n u = 0 := by omega
      have hRight : u n * 16 ^ n = 0 := by omega
      have hun0 : u n = 0 := by
        cases Nat.eq_zero_or_pos (u n) with
        | inl hz => exact hz
        | inr hp =>
          have := Nat.mul_pos hp hPowPos
          omega
      by_cases hrn : r = n
      · subst hrn; exact hun0
      · exact (ih.mp hLeft) r (by omega)
    · intro hAll
      have hLeft : lowNibblePlaceSum n u = 0 := ih.mpr (fun r hr => hAll r (by omega))
      rw [hLeft, hAll n (by omega)]
      simp

theorem lowNibblePlaceSum_digits_bijection (n : Nat) :
    (∀ val : Nat, val < 16 ^ n →
      lowNibblePlaceSum n (fun r => (val / 16 ^ r) % 16) = val) ∧
    (∀ (u : Nat → Nat), (∀ r, r < n → u r < 16) →
      ∀ r, r < n → ((lowNibblePlaceSum n u) / 16 ^ r) % 16 = u r) := by
  induction n with
  | zero =>
    refine ⟨?_, ?_⟩
    · intro val hVal
      have hv0 : val = 0 := by simp at hVal; omega
      simp [lowNibblePlaceSum, hv0]
    · intro _ _ r hr
      omega
  | succ n ih =>
    refine ⟨?_, ?_⟩
    · intro val hVal
      rw [lowNibblePlaceSum_shift]
      have hCong : lowNibblePlaceSum n (fun r => (val / 16 ^ (r + 1)) % 16) =
          lowNibblePlaceSum n (fun r => ((val / 16) / 16 ^ r) % 16) := by
        apply lowNibblePlaceSum_congr
        intro r _
        rw [Nat.pow_succ, Nat.mul_comm, ← Nat.div_div_eq_div_mul]
      rw [hCong]
      have hDivLt : val / 16 < 16 ^ n := by
        rw [Nat.pow_succ] at hVal
        omega
      rw [ih.1 (val / 16) hDivLt]
      have hDivMod := Nat.div_add_mod val 16
      omega
    · intro u hu r hr
      rw [lowNibblePlaceSum_shift]
      have hu0 : u 0 < 16 := hu 0 (by omega)
      cases r with
      | zero =>
        simp [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hu0]
      | succ r' =>
        have hDiv16 : (u 0 + 16 * lowNibblePlaceSum n (fun k => u (k + 1))) / 16 =
            lowNibblePlaceSum n (fun k => u (k + 1)) := by
          rw [Nat.add_comm, Nat.mul_add_div (by omega : 0 < 16),
              Nat.div_eq_of_lt hu0, Nat.add_zero]
        rw [Nat.pow_succ, Nat.mul_comm (16 ^ r') 16, ← Nat.div_div_eq_div_mul, hDiv16]
        exact ih.2 (fun k => u (k + 1)) (fun k hk => hu (k + 1) (by omega)) r' (by omega)

theorem sixteen_pow_pred_mul_eight (S : Nat) (hS : 1 ≤ S) :
    8 * (16 ^ (S - 1)) = 2 ^ (4 * S - 1) := by
  have h16 : 16 ^ (S - 1) = 2 ^ (4 * (S - 1)) := by
    have : (16 : Nat) = 2 ^ 4 := rfl
    rw [this, ← Nat.pow_mul]
  have h8 : (8 : Nat) = 2 ^ 3 := rfl
  rw [h16, h8, ← Nat.pow_add]
  congr 1
  omega

/-- **Mixed-Sign Nibble Slice Soundness & Zero Alignment Theorem (`SPEC.md` §2.3):**
    1. Bijection between `Q in [-2^(4S-1), 2^(4S-1) - 1]` and `(top in [-8, 7], u_0..u_{S-2} in [0, 15])`,
    2. Strict coverage of `maxOctaveAbsQ fmt = (2^(P+1) - 1) * 8` for every well-formed format,
    3. Simultaneous zero alignment `Q = 0 <-> top = 0 ∧ ∀ r < S - 1, u_r = 0` (`2:4` sparsity invariance). -/
theorem nibble_slice_soundness_and_zero_alignment (S : Nat) (hS : 1 ≤ S) :
    let halfRange : Int := ((2 ^ (4 * S - 1) : Nat) : Int)
    (∀ Q : Int, -halfRange ≤ Q → Q ≤ halfRange - 1 →
      -8 ≤ topSignedNibble S Q ∧ topSignedNibble S Q ≤ 7 ∧
      (∀ r, r < S - 1 → lowUnsignedNibble S Q r < 16) ∧
      reconstructFromNibbles S (topSignedNibble S Q) (lowUnsignedNibble S Q) = Q) ∧
    (∀ (top : Int) (u : Nat → Nat),
      -8 ≤ top → top ≤ 7 → (∀ r, r < S - 1 → u r < 16) →
      -halfRange ≤ reconstructFromNibbles S top u ∧
      reconstructFromNibbles S top u ≤ halfRange - 1 ∧
      topSignedNibble S (reconstructFromNibbles S top u) = top ∧
      (∀ r, r < S - 1 → lowUnsignedNibble S (reconstructFromNibbles S top u) r = u r) ∧
      (reconstructFromNibbles S top u = 0 ↔ (top = 0 ∧ ∀ r, r < S - 1 → u r = 0))) ∧
    (∀ fmt : Octave2of4ClzFormat, fmt.WellFormed → fmt.sliceCount = S →
      (maxOctaveAbsQ fmt : Int) ≤ halfRange - 8) := by
  dsimp only []
  let Mnat : Nat := 16 ^ (S - 1)
  let M : Int := (Mnat : Int)
  have hMPosNat : 0 < Mnat := Nat.pow_pos (by omega)
  have hMPos : 0 < M := by dsimp [M]; omega
  have hHalfEq : ((2 ^ (4 * S - 1) : Nat) : Int) = 8 * M := by
    have hNat := (sixteen_pow_pred_mul_eight S hS).symm
    have hCast : ((2 ^ (4 * S - 1) : Nat) : Int) = ((8 * 16 ^ (S - 1) : Nat) : Int) :=
      congrArg (fun n : Nat => (n : Int)) hNat
    rw [Int.natCast_mul] at hCast
    exact hCast
  refine ⟨?_, ?_, ?_⟩
  · intro Q hLo hHi
    rw [hHalfEq] at hLo hHi
    have hDivMod : M * (Q / M) + Q % M = Q := by
      rw [Int.mul_comm]; exact Int.ediv_mul_add_emod Q M
    have hModNonNeg : 0 ≤ Q % M := Int.emod_nonneg Q (by omega)
    have hModLt : Q % M < M := Int.emod_lt_of_pos Q hMPos
    have hTopLo : -8 ≤ Q / M := by
      by_cases hGe : -8 ≤ Q / M
      · exact hGe
      · exfalso
        have hLe9 : Q / M ≤ -9 := by omega
        have hMul := Int.mul_le_mul_of_nonneg_left hLe9 (by omega : 0 ≤ M)
        omega
    have hTopHi : Q / M ≤ 7 := by
      by_cases hLe : Q / M ≤ 7
      · exact hLe
      · exfalso
        have hGe8 : 8 ≤ Q / M := by omega
        have hMul := Int.mul_le_mul_of_nonneg_left hGe8 (by omega : 0 ≤ M)
        omega
    have hLowToNatLt : (Q % M).toNat < Mnat := by
      have hToNatCast : ((Q % M).toNat : Int) = Q % M := Int.toNat_of_nonneg hModNonNeg
      have hLtCast : ((Q % M).toNat : Int) < (Mnat : Int) := by
        rw [hToNatCast]; exact hModLt
      exact Int.ofNat_lt.mp hLtCast
    have hLowDigits := (lowNibblePlaceSum_digits_bijection (S - 1)).1 (Q % M).toNat hLowToNatLt
    refine ⟨hTopLo, hTopHi, ?_, ?_⟩
    · intro r _
      unfold lowUnsignedNibble
      exact Nat.mod_lt _ (by omega)
    · unfold reconstructFromNibbles topSignedNibble lowUnsignedNibble
      change (Q / M) * M + (lowNibblePlaceSum (S - 1)
        (fun r => ((Q % M).toNat / 16 ^ r) % 16) : Int) = Q
      rw [hLowDigits]
      have hToNatEq : ((Q % M).toNat : Int) = Q % M := Int.toNat_of_nonneg hModNonNeg
      rw [hToNatEq, Int.mul_comm (Q / M) M]
      exact hDivMod
  · intro top u hTopLo hTopHi hu
    have hSumLtNat : lowNibblePlaceSum (S - 1) u < Mnat := lowNibblePlaceSum_lt (S - 1) u hu
    let sumNat := lowNibblePlaceSum (S - 1) u
    have hQDef : reconstructFromNibbles S top u = top * M + (sumNat : Int) := rfl
    have hLo : -((2 ^ (4 * S - 1) : Nat) : Int) ≤ reconstructFromNibbles S top u := by
      rw [hHalfEq, hQDef]
      have hMul := Int.mul_le_mul_of_nonneg_right hTopLo (by omega : 0 ≤ M)
      omega
    have hHi : reconstructFromNibbles S top u ≤ ((2 ^ (4 * S - 1) : Nat) : Int) - 1 := by
      rw [hHalfEq, hQDef]
      have hMul := Int.mul_le_mul_of_nonneg_right hTopHi (by omega : 0 ≤ M)
      have hSumLtInt : (sumNat : Int) ≤ M - 1 := by dsimp [M]; omega
      omega
    have hQuot : (top * M + (sumNat : Int)) / M = top := by
      have hSumNonNeg : 0 ≤ (sumNat : Int) := by omega
      have hSumLt : (sumNat : Int) < M := by dsimp [M]; omega
      rw [Int.add_comm, Int.add_mul_ediv_right _ _ (by omega : M ≠ 0),
          Int.ediv_eq_zero_of_lt hSumNonNeg hSumLt, Int.zero_add]
    have hRem : (top * M + (sumNat : Int)) % M = (sumNat : Int) := by
      have hSumNonNeg : 0 ≤ (sumNat : Int) := by omega
      have hSumLt : (sumNat : Int) < M := by dsimp [M]; omega
      rw [Int.add_comm, Int.add_mul_emod_self_right, Int.emod_eq_of_lt hSumNonNeg hSumLt]
    refine ⟨hLo, hHi, ?_, ?_, ?_⟩
    · unfold topSignedNibble
      rw [hQDef]
      exact hQuot
    · intro r hr
      unfold lowUnsignedNibble
      rw [hQDef]
      change (((top * M + (sumNat : Int)) % M).toNat / 16 ^ r) % 16 = u r
      rw [hRem]
      have hToNat : ((sumNat : Int).toNat) = sumNat := rfl
      rw [hToNat]
      exact (lowNibblePlaceSum_digits_bijection (S - 1)).2 u hu r hr
    · rw [hQDef]
      constructor
      · intro hZero
        have hTopZero : top = 0 := by
          by_cases ht0 : top = 0
          · exact ht0
          · exfalso
            by_cases htPos : 1 ≤ top
            · have hm := Int.mul_le_mul_of_nonneg_right htPos (by omega : 0 ≤ M)
              omega
            · have hm := Int.mul_le_mul_of_nonneg_right (by omega : top ≤ -1) (by omega : 0 ≤ M)
              have hSumLt : (sumNat : Int) < M := by dsimp [M]; omega
              omega
        have hSumZeroNat : sumNat = 0 := by subst hTopZero; omega
        exact ⟨hTopZero, (lowNibblePlaceSum_eq_zero_iff (S - 1) u).mp hSumZeroNat⟩
      · rintro ⟨rfl, huZero⟩
        have hSumZeroNat : sumNat = 0 :=
          (lowNibblePlaceSum_eq_zero_iff (S - 1) u).mpr huZero
        simp [hSumZeroNat]
  · intro fmt hWF hSEq
    have hBound := hWF.2.2.2.2.2
    rw [hSEq] at hBound
    have hPosPow : 8 ≤ 2 ^ (4 * S - 1) := by
      have h3 : 2 ^ 3 ≤ 2 ^ (4 * S - 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega
    omega

/-! ## 5. Strict Termination (`|A_{p+1}| < |A_p|`) of Iterative `16`-Weight Block Extraction -/

/-- Count active lanes in `0 ..< n`. -/
def countActive : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n + 1, A => countActive n A + (if A n then 1 else 0)

/-- Maximum exponent over active lanes in `0 ..< n`. -/
def maxActiveExp : Nat → (Nat → Bool) → (Nat → Nat) → Nat
  | 0, _, _ => 0
  | n + 1, A, exps =>
    let prev := maxActiveExp n A exps
    if A n then Nat.max prev (exps n) else prev

theorem countActive_le_bound (n : Nat) (A : Nat → Bool) :
    countActive n A ≤ n := by
  induction n with
  | zero => simp [countActive]
  | succ n ih =>
    unfold countActive
    split <;> omega

theorem countActive_mono (n : Nat) (A' A : Nat → Bool)
    (hSub : ∀ j, j < n → A' j = true → A j = true) :
    countActive n A' ≤ countActive n A := by
  induction n with
  | zero => simp [countActive]
  | succ n ih =>
    unfold countActive
    have hPrev := ih (fun j hj hAj => hSub j (by omega) hAj)
    by_cases hAn' : A' n = true
    · have hAn : A n = true := hSub n (by omega) hAn'
      simp [hAn', hAn]; omega
    · simp [hAn']; split <;> omega

theorem countActive_strict_lt (n : Nat) (A' A : Nat → Bool)
    (hSub : ∀ j, j < n → A' j = true → A j = true)
    (j0 : Nat) (hj0 : j0 < n) (hInA : A j0 = true) (hNotA' : A' j0 = false) :
    countActive n A' < countActive n A := by
  induction n with
  | zero => omega
  | succ n ih =>
    unfold countActive
    by_cases hjEq : j0 = n
    · subst hjEq
      have hPrev := countActive_mono j0 A' A (fun j hj hAj => hSub j (by omega) hAj)
      simp [hInA, hNotA']
      omega
    · have hPrev := ih (fun j hj hAj => hSub j (by omega) hAj) (by omega)
      by_cases hAn' : A' n = true
      · have hAn : A n = true := hSub n (by omega) hAn'
        simp [hAn', hAn]; omega
      · simp [hAn']; split <;> omega

theorem maxActiveExp_ge (n : Nat) (A : Nat → Bool) (exps : Nat → Nat) :
    ∀ j, j < n → A j = true → exps j ≤ maxActiveExp n A exps := by
  induction n with
  | zero => intros; omega
  | succ n ih =>
    intro j hj hAj
    unfold maxActiveExp
    by_cases hjEq : j = n
    · subst hjEq
      simp [hAj, Nat.max_def]
      split <;> omega
    · have hPrev := ih j (by omega) hAj
      by_cases hAn : A n = true
      · simp [hAn, Nat.max_def]
        split <;> omega
      · simp [hAn]; exact hPrev

theorem countActive_zero_imp_all_false (n : Nat) (A : Nat → Bool)
    (h0 : countActive n A = 0) :
    ∀ j, j < n → A j = false := by
  induction n with
  | zero => intros; omega
  | succ n ih =>
    unfold countActive at h0
    intro j hj
    have hAn : A n = false := by
      cases hb : A n <;> simp [hb] at h0 ⊢
    have hPrev0 : countActive n A = 0 := by simp [hAn] at h0; exact h0
    by_cases hjEq : j = n
    · subst hjEq; exact hAn
    · exact ih hPrev0 j (by omega)

theorem maxActiveExp_attained (n : Nat) (A : Nat → Bool) (exps : Nat → Nat)
    (hPos : 0 < countActive n A) :
    ∃ jMax, jMax < n ∧ A jMax = true ∧ exps jMax = maxActiveExp n A exps := by
  induction n with
  | zero => simp [countActive] at hPos
  | succ n ih =>
    unfold maxActiveExp
    unfold countActive at hPos
    by_cases hAn : A n = true
    · simp only [hAn, ↓reduceIte, Nat.max_def]
      by_cases hPrevPos : 0 < countActive n A
      · rcases ih hPrevPos with ⟨j0, hj0, hAj0, hExp0⟩
        by_cases hLe : maxActiveExp n A exps ≤ exps n
        · exact ⟨n, by omega, hAn, by simp [hLe]⟩
        · exact ⟨j0, by omega, hAj0, by simp [hLe, hExp0]⟩
      · have hc0 : countActive n A = 0 := by omega
        have hPrevZero : maxActiveExp n A exps = 0 := by
          clear hPos hAn hPrevPos ih
          induction n with
          | zero => rfl
          | succ m ihm =>
            unfold countActive at hc0
            have hAm : A m = false := by cases hb : A m <;> simp [hb] at hc0 ⊢
            simp [maxActiveExp, hAm, ihm (by simp [hAm] at hc0; exact hc0)]
        exact ⟨n, by omega, hAn, by rw [hPrevZero]; split <;> omega⟩
    · simp only [hAn, Bool.false_eq_true, ↓reduceIte] at hPos ⊢
      rcases ih (by omega) with ⟨j0, hj0, hAj0, hExp0⟩
      exact ⟨j0, by omega, hAj0, hExp0⟩

/-- Captured 4-octave window mask `C_p` for a `16`-weight block (`SPEC.md` §2.2). -/
def octaveCapture16 (A : Nat → Bool) (exps : Nat → Nat) (j : Nat) : Bool :=
  A j && decide (maxActiveExp 16 A exps - exps j ≤ 3)

/-- Residual active mask `A_{p+1} = A_p \ C_p` for a `16`-weight block (`SPEC.md` §2.2). -/
def octaveNextActive16 (A : Nat → Bool) (exps : Nat → Nat) (j : Nat) : Bool :=
  A j && !decide (maxActiveExp 16 A exps - exps j ≤ 3)

/-- Multi-pass iterative octave extractor over a `16`-weight block (`<= 16` passes). -/
def runOctavePasses16 : Nat → (Nat → Bool) → (Nat → Nat) → (Nat → Bool)
  | 0, A, _ => A
  | fuel + 1, A, exps =>
    if countActive 16 A == 0 then A
    else runOctavePasses16 fuel (octaveNextActive16 A exps) exps

/-- **Strict Termination (`|A_{p+1}| < |A_p|`) & `<= 16`-Pass Exhaustion (`SPEC.md` §2.2):**
    1. Every active pass strictly decreases `|A_{p+1}| < |A_p|`,
    2. `A_p` partitions disjointly into `C_p ⊔ A_{p+1}`, with `exps j <= e_max` and `e_max - exps j <= 3` on `C_p`,
    3. `runOctavePasses16 16 A exps` exhausts all active lanes (`countActive = 0`) for EVERY initial mask `A`. -/
theorem octave_block16_strict_termination (A : Nat → Bool) (exps : Nat → Nat) :
    (0 < countActive 16 A →
      countActive 16 (octaveNextActive16 A exps) < countActive 16 A ∧
      0 < countActive 16 (octaveCapture16 A exps) ∧
      (∀ j, j < 16 → octaveCapture16 A exps j = true →
        exps j ≤ maxActiveExp 16 A exps ∧ maxActiveExp 16 A exps - exps j ≤ 3)) ∧
    (∀ j, j < 16 →
      (A j = (octaveCapture16 A exps j || octaveNextActive16 A exps j)) ∧
      ((octaveCapture16 A exps j && octaveNextActive16 A exps j) = false)) ∧
    countActive 16 (runOctavePasses16 16 A exps) = 0 := by
  have hStep : ∀ B : Nat → Bool, 0 < countActive 16 B →
      countActive 16 (octaveNextActive16 B exps) < countActive 16 B ∧
      0 < countActive 16 (octaveCapture16 B exps) := by
    intro B hPos
    rcases maxActiveExp_attained 16 B exps hPos with ⟨jMax, hjMax, hBjMax, hExpEq⟩
    have hCapMax : octaveCapture16 B exps jMax = true := by
      unfold octaveCapture16
      simp [hBjMax, hExpEq]
    have hNextMax : octaveNextActive16 B exps jMax = false := by
      unfold octaveNextActive16
      simp [hBjMax, hExpEq]
    have hStrict := countActive_strict_lt 16 (octaveNextActive16 B exps) B
      (fun j _ hNext => (Bool.and_eq_true _ _).mp hNext |>.1)
      jMax hjMax hBjMax hNextMax
    have hCapPos : 0 < countActive 16 (octaveCapture16 B exps) := by
      by_cases hc : countActive 16 (octaveCapture16 B exps) = 0
      · have hf := countActive_zero_imp_all_false 16 (octaveCapture16 B exps) hc jMax hjMax
        rw [hCapMax] at hf; contradiction
      · omega
    exact ⟨hStrict, hCapPos⟩
  refine ⟨?_, ?_, ?_⟩
  · intro hPos
    have hs := hStep A hPos
    refine ⟨hs.1, hs.2, ?_⟩
    intro j hj hCap
    rcases (Bool.and_eq_true _ _).mp hCap with ⟨hAj, hDec⟩
    exact ⟨maxActiveExp_ge 16 A exps j hj hAj, of_decide_eq_true hDec⟩
  · intro j _
    unfold octaveCapture16 octaveNextActive16
    cases A j <;> cases decide (maxActiveExp 16 A exps - exps j ≤ 3) <;> simp
  · have hFuel : ∀ (fuel : Nat) (B : Nat → Bool),
        countActive 16 B ≤ fuel → countActive 16 (runOctavePasses16 fuel B exps) = 0 := by
      intro fuel
      induction fuel with
      | zero =>
        intro B hLe
        have h0 : countActive 16 B = 0 := by omega
        simpa [runOctavePasses16] using h0
      | succ fuel ih =>
        intro B hLe
        unfold runOctavePasses16
        by_cases h0 : countActive 16 B = 0
        · simp [h0]
        · have hb0 : (countActive 16 B == 0) = false := beq_false_of_ne h0
          simp only [hb0, Bool.false_eq_true, ↓reduceIte]
          have hDrop := (hStep B (by omega)).1
          exact ih (octaveNextActive16 B exps) (by omega)
    exact hFuel 16 A (countActive_le_bound 16 A)

/-! ## 6. `NVFP4` (`E2M1` + `UE4M3`) `Dual-INT4` Bijection & `v_perm_b32(..., 0x07060302)` Crossbar -/

/-- Sign bit (`bit 3`) of a 4-bit `E2M1` nibble. -/
def e2m1Sign (nib : BitVec 4) : Bool :=
  ((nib.toNat >>> 3) &&& 1) == 1

/-- Unsigned `E2M1` magnitude in units of `1/2` (`{0, 1, 2, 3, 4, 6, 8, 12}`). -/
def e2m1MagUnitsHalf (nib : BitVec 4) : Nat :=
  let exp2 := (nib.toNat >>> 1) &&& 0x3
  let man1 := nib.toNat &&& 0x1
  if exp2 == 0 then man1
  else (2 + man1) * (2 ^ (exp2 - 1))

/-- Exact signed `E2M1` value `2 * v in [-12, +12]` (units of `1/2`). -/
def e2m1SignedUnitsHalf (nib : BitVec 4) : Int :=
  let m : Int := (e2m1MagUnitsHalf nib : Int)
  if e2m1Sign nib then -m else m

/-- Truncation toward zero by `2` (`trunc(q / 2)`). -/
def truncHalf (q : Int) : Int :=
  if 0 ≤ q then q / 2 else -((-q) / 2)

/-- `NVFP4` `Dual-INT4` decomposition `q = q_hi + q_lo` with `q_hi, q_lo in [-6, +6]`. -/
def dualInt4Split (q : Int) : Int × Int :=
  let qHi := truncHalf q
  (qHi, q - qHi)

/-- Reconstruct `E2M1` nibble from `(q_hi + q_lo, isNegZeroEscape)`. -/
def decodeE2M1FromDualInt4 (qHi qLo : Int) (isNegZero : Bool) : BitVec 4 :=
  let q := qHi + qLo
  if q == 0 then
    if isNegZero then 0x8#4 else 0x0#4
  else
    let sBit := if q < 0 then 0x8 else 0x0
    let a := q.natAbs
    let magCode :=
      if a == 1 then 1
      else if a == 2 then 2
      else if a == 3 then 3
      else if a == 4 then 4
      else if a == 6 then 5
      else if a == 8 then 6
      else 7
    BitVec.ofNat 4 (sBit ||| magCode)

/-- Exact OCP `FP8` (`E4M3`) / `UE4M3` scale value in units of `2^-9` (`NaN -> 0`). -/
def e4m3ScaleUnits2Pow9 (b : BitVec 8) : Int :=
  let s := ((b.toNat >>> 7) &&& 1) == 1
  let abs7 := b.toNat &&& 0x7F
  if abs7 == 0x7F then 0
  else
    let exp4 := (abs7 >>> 3) &&& 0xF
    let man3 := abs7 &&& 0x7
    let mag : Nat := if exp4 == 0 then man3 else (8 + man3) * (2 ^ (exp4 - 1))
    if s then -(mag : Int) else (mag : Int)

/-- **`NVFP4` (`E2M1` + `UE4M3`) `Dual-INT4` (`[-6, 6] + [-6, 6]`) Exact Bijection (`SPEC.md` §2.4):**
    1. Every `q in [-12, +12]` splits canonically into `(q_hi, q_lo) in [-6, 6] × [-6, 6]` with
       `q_hi + q_lo = q` and simultaneous zero alignment `q = 0 <-> q_hi = 0 ∧ q_lo = 0`,
    2. All 16 `E2M1` nibbles (`BitVec 4`) satisfy `e2m1SignedUnitsHalf nib in [-12, +12]` and
       reconstruct bit-for-bit (preserving `-0.0` via `nib == 0x8#4`),
    3. Exact bilinear distributive identity with any `FP8` (`E4M3`) / `UE4M3` scale byte `s`:
       `(q_hi + q_lo) * scale = (2 * v) * scale` in exact units of `2^-10`. -/
theorem nvfp4_dual_int4_bijection :
    (∀ q : Int, -12 ≤ q → q ≤ 12 →
      -6 ≤ (dualInt4Split q).1 ∧ (dualInt4Split q).1 ≤ 6 ∧
      -6 ≤ (dualInt4Split q).2 ∧ (dualInt4Split q).2 ≤ 6 ∧
      (dualInt4Split q).1 + (dualInt4Split q).2 = q ∧
      (q = 0 ↔ ((dualInt4Split q).1 = 0 ∧ (dualInt4Split q).2 = 0))) ∧
    (∀ nib : BitVec 4,
      -12 ≤ e2m1SignedUnitsHalf nib ∧ e2m1SignedUnitsHalf nib ≤ 12 ∧
      decodeE2M1FromDualInt4
        (dualInt4Split (e2m1SignedUnitsHalf nib)).1
        (dualInt4Split (e2m1SignedUnitsHalf nib)).2
        (nib == 0x8#4) = nib) ∧
    (∀ (nib : BitVec 4) (scale : BitVec 8),
      (dualInt4Split (e2m1SignedUnitsHalf nib)).1 * e4m3ScaleUnits2Pow9 scale +
        (dualInt4Split (e2m1SignedUnitsHalf nib)).2 * e4m3ScaleUnits2Pow9 scale =
        e2m1SignedUnitsHalf nib * e4m3ScaleUnits2Pow9 scale) := by
  refine ⟨?_, ?_, ?_⟩
  · intro q hLo hHi
    unfold dualInt4Split truncHalf
    dsimp only []
    split <;> omega
  · have hFin : ∀ i : Fin 16,
        decide (
          -12 ≤ e2m1SignedUnitsHalf (BitVec.ofNat 4 i.val) ∧
          e2m1SignedUnitsHalf (BitVec.ofNat 4 i.val) ≤ 12 ∧
          decodeE2M1FromDualInt4
            (dualInt4Split (e2m1SignedUnitsHalf (BitVec.ofNat 4 i.val))).1
            (dualInt4Split (e2m1SignedUnitsHalf (BitVec.ofNat 4 i.val))).2
            (BitVec.ofNat 4 i.val == 0x8#4) = BitVec.ofNat 4 i.val) = true := by
      decide
    intro nib
    have hEq : BitVec.ofNat 4 nib.toNat = nib := by
      apply BitVec.eq_of_toNat_eq
      simp
    have hInst := of_decide_eq_true (hFin ⟨nib.toNat, nib.isLt⟩)
    rw [hEq] at hInst
    exact hInst
  · intro nib scale
    rw [← Int.add_mul]
    have hSum : (dualInt4Split (e2m1SignedUnitsHalf nib)).1 +
        (dualInt4Split (e2m1SignedUnitsHalf nib)).2 = e2m1SignedUnitsHalf nib := by
      unfold dualInt4Split; dsimp only []; omega
    rw [hSum]

/-- Extract byte `i` (`0..3`, little-endian) from a 32-bit register `BitVec 32`. -/
def getByte32 (w : BitVec 32) (i : Nat) : BitVec 8 :=
  BitVec.ofNat 8 ((w.toNat >>> (8 * i)) &&& 0xFF)

/-- Single-byte lane selection of AMDGCN `v_perm_b32(src0, src1, sel)` (`__builtin_amdgcn_perm`):
    * `sel in 0..3`: byte `sel` of `src1` (`lo`),
    * `sel in 4..7`: byte `sel - 4` of `src0` (`hi`),
    * `sel == 0x0C`: constant `0x00`,
    * `sel == 0x0D`: constant `0xFF`. -/
def vPermB32Byte (src0 src1 : BitVec 32) (sel : BitVec 8) : BitVec 8 :=
  let s := sel.toNat
  if s < 4 then getByte32 src1 s
  else if s < 8 then getByte32 src0 (s - 4)
  else if s == 0x0C then 0#8
  else if s == 0x0D then 0xFF#8
  else 0#8

/-- Full 4-byte AMDGCN `v_perm_b32(src0, src1, sel)` (`__builtin_amdgcn_perm`) over `BitVec 32`. -/
def vPermB32 (src0 src1 sel : BitVec 32) : BitVec 32 :=
  let b0 := (vPermB32Byte src0 src1 (getByte32 sel 0)).toNat
  let b1 := (vPermB32Byte src0 src1 (getByte32 sel 1)).toNat
  let b2 := (vPermB32Byte src0 src1 (getByte32 sel 2)).toNat
  let b3 := (vPermB32Byte src0 src1 (getByte32 sel 3)).toNat
  BitVec.ofNat 32 (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24))

theorem and_ffff0000_toNat (x : BitVec 32) :
    (x &&& 0xFFFF0000#32).toNat = (x.toNat / 65536) * 65536 := by
  have hxLt : x.toNat < 4294967296 := x.isLt
  have hMaskConst : (0xFFFF0000#32).toNat = 65535 <<< 16 := by decide
  have hShift : (x.toNat / 65536) * 65536 = (x.toNat / 65536) <<< 16 :=
    (Nat.shiftLeft_eq (x.toNat / 65536) 16).symm
  rw [hShift]
  apply Nat.eq_of_testBit_eq
  intro i
  rw [BitVec.toNat_and, hMaskConst, Nat.testBit_and, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft]
  by_cases hi16 : i < 16
  · have hGe : ¬ (i ≥ 16) := by omega
    simp [hGe]
  · by_cases hi32 : i < 32
    · have hGe : i ≥ 16 := by omega
      let k : Fin 16 := ⟨i - 16, by omega⟩
      have hkEq : i - 16 = k.val := rfl
      have h65535 : ∀ m : Fin 16, (65535 : Nat).testBit m.val = true := by decide
      have hDiv : (x.toNat / 65536).testBit (i - 16) = x.toNat.testBit i := by
        have hiEq : i = (i - 16) + 16 := by omega
        have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
        conv => rhs; rw [hiEq, Nat.testBit_add, hPow16]
      rw [decide_eq_true hGe, Bool.true_and, Bool.true_and, hkEq, h65535 k, Bool.and_true, ← hkEq, hDiv]
    · have hiGe32 : 32 ≤ i := by omega
      have hPow32 : (2 ^ 32 : Nat) = 4294967296 := by decide
      have hxFalse : x.toNat.testBit i = false := by
        apply Nat.testBit_lt_two_pow
        have hLe := Nat.pow_le_pow_right (by omega : 0 < 2) hiGe32
        rw [hPow32] at hLe
        omega
      have hqFalse : (x.toNat / 65536).testBit (i - 16) = false := by
        apply Nat.testBit_lt_two_pow
        have h16 : x.toNat / 65536 < 65536 := by omega
        have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
        have hLe := Nat.pow_le_pow_right (by omega : 0 < 2) (by omega : 16 ≤ i - 16)
        rw [hPow16] at hLe
        omega
      simp [hxFalse, hqFalse]

theorem byte_step_lt (b r M : Nat) (hb : b < 256) (hr : r < M) :
    b * M + r < 256 * M := by
  have h1 : (b + 1) * M ≤ 256 * M := Nat.mul_le_mul_right M (by omega)
  rw [Nat.succ_mul] at h1
  omega

theorem compose_four_bytes_toNat (b0 b1 b2 b3 : Nat)
    (hb0 : b0 < 256) (hb1 : b1 < 256) (hb2 : b2 < 256) (hb3 : b3 < 256) :
    (b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)) =
      b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 ∧
    b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 < 4294967296 := by
  have h01Lt : b1 * 256 + b0 < 65536 := by
    have h := byte_step_lt b1 b0 256 hb1 hb0
    have hc : (256 * 256 : Nat) = 65536 := by decide
    rw [hc] at h; exact h
  have h012Lt : b2 * 65536 + (b1 * 256 + b0) < 16777216 := by
    have h := byte_step_lt b2 (b1 * 256 + b0) 65536 hb2 h01Lt
    have hc : (256 * 65536 : Nat) = 16777216 := by decide
    rw [hc] at h; exact h
  have hAllLt0 : b3 * 16777216 + (b2 * 65536 + (b1 * 256 + b0)) < 4294967296 := by
    have h := byte_step_lt b3 (b2 * 65536 + (b1 * 256 + b0)) 16777216 hb3 h012Lt
    have hc : (256 * 16777216 : Nat) = 4294967296 := by decide
    rw [hc] at h; exact h
  have hRearr : b3 * 16777216 + (b2 * 65536 + (b1 * 256 + b0)) =
      b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 := by
    ac_rfl
  have hAllLt : b0 + b1 * 256 + b2 * 65536 + b3 * 16777216 < 4294967296 := by
    rw [← hRearr]; exact hAllLt0
  have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
  have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
  have hPow24 : (2 ^ 24 : Nat) = 16777216 := by decide
  have h01 : b0 ||| (b1 <<< 8) = b1 * 256 + b0 := by
    have hComm : (b0 ||| (b1 <<< 8)) = ((b1 <<< 8) ||| b0) := by
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm]
    have h := shiftLeft_or_eq_mul_add b1 b0 8 (by rw [hPow8]; exact hb0)
    rw [hPow8] at h
    exact h
  have h012 : (b0 ||| (b1 <<< 8)) ||| (b2 <<< 16) = b2 * 65536 + (b1 * 256 + b0) := by
    rw [h01]
    have hComm : ((b1 * 256 + b0) ||| (b2 <<< 16)) = ((b2 <<< 16) ||| (b1 * 256 + b0)) := by
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm]
    have h := shiftLeft_or_eq_mul_add b2 (b1 * 256 + b0) 16 (by rw [hPow16]; exact h01Lt)
    rw [hPow16] at h
    exact h
  have h0123 : ((b0 ||| (b1 <<< 8)) ||| (b2 <<< 16)) ||| (b3 <<< 24) =
      b3 * 16777216 + (b2 * 65536 + (b1 * 256 + b0)) := by
    rw [h012]
    have hComm : ((b2 * 65536 + (b1 * 256 + b0)) ||| (b3 <<< 24)) =
        ((b3 <<< 24) ||| (b2 * 65536 + (b1 * 256 + b0))) := by
      apply Nat.eq_of_testBit_eq; intro i; simp [Nat.testBit_or, Bool.or_comm]
    rw [hComm]
    have h := shiftLeft_or_eq_mul_add b3 (b2 * 65536 + (b1 * 256 + b0)) 24 (by rw [hPow24]; exact h012Lt)
    rw [hPow24] at h
    exact h
  exact ⟨h0123.trans hRearr, hAllLt⟩

theorem getByte32_0_toNat (w : BitVec 32) :
    (getByte32 w 0).toNat = w.toNat % 256 ∧ (getByte32 w 0).toNat < 256 := by
  unfold getByte32
  have hLt : w.toNat % 256 < 256 := Nat.mod_lt _ (by omega)
  have hff : (0xFF : Nat) = 2 ^ 8 - 1 := by decide
  have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
  rw [BitVec.toNat_ofNat, Nat.shiftRight_zero, hff, Nat.and_two_pow_sub_one_eq_mod, hPow8,
      Nat.mod_eq_of_lt hLt]
  exact ⟨rfl, hLt⟩

theorem getByte32_1_toNat (w : BitVec 32) :
    (getByte32 w 1).toNat = (w.toNat / 256) % 256 ∧ (getByte32 w 1).toNat < 256 := by
  unfold getByte32
  have hLt : (w.toNat / 256) % 256 < 256 := Nat.mod_lt _ (by omega)
  have hff : (0xFF : Nat) = 2 ^ 8 - 1 := by decide
  have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
  rw [BitVec.toNat_ofNat, Nat.mul_one, Nat.shiftRight_eq_div_pow, hff,
      Nat.and_two_pow_sub_one_eq_mod, hPow8, Nat.mod_eq_of_lt hLt]
  exact ⟨rfl, hLt⟩

theorem getByte32_2_toNat (w : BitVec 32) :
    (getByte32 w 2).toNat = (w.toNat / 65536) % 256 ∧ (getByte32 w 2).toNat < 256 := by
  unfold getByte32
  have hLt : (w.toNat / 65536) % 256 < 256 := Nat.mod_lt _ (by omega)
  have hff : (0xFF : Nat) = 2 ^ 8 - 1 := by decide
  have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
  have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
  rw [BitVec.toNat_ofNat, show (8 * 2 : Nat) = 16 from rfl, Nat.shiftRight_eq_div_pow,
      hPow16, hff, Nat.and_two_pow_sub_one_eq_mod, hPow8, Nat.mod_eq_of_lt hLt]
  exact ⟨rfl, hLt⟩

theorem getByte32_3_toNat (w : BitVec 32) :
    (getByte32 w 3).toNat = (w.toNat / 16777216) % 256 ∧ (getByte32 w 3).toNat < 256 := by
  unfold getByte32
  have hLt : (w.toNat / 16777216) % 256 < 256 := Nat.mod_lt _ (by omega)
  have hff : (0xFF : Nat) = 2 ^ 8 - 1 := by decide
  have hPow8 : (2 ^ 8 : Nat) = 256 := by decide
  have hPow24 : (2 ^ 24 : Nat) = 16777216 := by decide
  rw [BitVec.toNat_ofNat, show (8 * 3 : Nat) = 24 from rfl, Nat.shiftRight_eq_div_pow,
      hPow24, hff, Nat.and_two_pow_sub_one_eq_mod, hPow8, Nat.mod_eq_of_lt hLt]
  exact ⟨rfl, hLt⟩

theorem pack_upper_halves_bytes_arith (a b : Nat) (ha : a < 4294967296) (hb : b < 4294967296) :
    (b / 65536) % 256 + ((b / 16777216) % 256) * 256 +
      ((a / 65536) % 256) * 65536 + ((a / 16777216) % 256) * 16777216 =
      (a / 65536) * 65536 + (b / 65536) := by
  omega

theorem unpack_bytes_arith (n : Nat) (hn : n < 4294967296) :
    (0 + 0 * 256 + (n % 256) * 65536 + ((n / 256) % 256) * 16777216 = (n % 65536) * 65536) ∧
    (0 + 0 * 256 + ((n / 65536) % 256) * 65536 + ((n / 16777216) % 256) * 16777216 =
      (n / 65536) * 65536) ∧
    (n % 256 + ((n / 256) % 256) * 256 + 0 * 65536 + 0 * 16777216 = n % 65536) ∧
    ((n / 65536) % 256 + ((n / 16777216) % 256) * 256 + 0 * 65536 + 0 * 16777216 =
      n / 65536) := by
  omega

theorem vPermB32_07060302_toNat (hi lo : BitVec 32) :
    (vPermB32 hi lo 0x07060302#32).toNat =
      (hi.toNat / 65536) * 65536 + (lo.toNat / 65536) := by
  have hSel0 : getByte32 0x07060302#32 0 = 2#8 := by decide
  have hSel1 : getByte32 0x07060302#32 1 = 3#8 := by decide
  have hSel2 : getByte32 0x07060302#32 2 = 6#8 := by decide
  have hSel3 : getByte32 0x07060302#32 3 = 7#8 := by decide
  unfold vPermB32
  rw [hSel0, hSel1, hSel2, hSel3]
  have hp0 : vPermB32Byte hi lo 2#8 = getByte32 lo 2 := rfl
  have hp1 : vPermB32Byte hi lo 3#8 = getByte32 lo 3 := rfl
  have hp2 : vPermB32Byte hi lo 6#8 = getByte32 hi 2 := rfl
  have hp3 : vPermB32Byte hi lo 7#8 = getByte32 hi 3 := rfl
  rw [hp0, hp1, hp2, hp3]
  have hb0 := getByte32_2_toNat lo
  have hb1 := getByte32_3_toNat lo
  have hb2 := getByte32_2_toNat hi
  have hb3 := getByte32_3_toNat hi
  have hComp := compose_four_bytes_toNat _ _ _ _ hb0.2 hb1.2 hb2.2 hb3.2
  rw [BitVec.toNat_ofNat, hComp.1, Nat.mod_eq_of_lt hComp.2,
      hb0.1, hb1.1, hb2.1, hb3.1]
  exact pack_upper_halves_bytes_arith hi.toNat lo.toNat hi.isLt lo.isLt

theorem vPermB32_unpack_selectors_toNat (p : BitVec 32) :
    (vPermB32 0#32 p 0x01000C0C#32).toNat = (p.toNat % 65536) * 65536 ∧
    (vPermB32 0#32 p 0x03020C0C#32).toNat = (p.toNat / 65536) * 65536 ∧
    (vPermB32 0#32 p 0x0C0C0100#32).toNat = p.toNat % 65536 ∧
    (vPermB32 0#32 p 0x0C0C0302#32).toNat = p.toNat / 65536 := by
  have hArith := unpack_bytes_arith p.toNat p.isLt
  have hb0 := getByte32_0_toNat p
  have hb1 := getByte32_1_toNat p
  have hb2 := getByte32_2_toNat p
  have hb3 := getByte32_3_toNat p
  have hZ : vPermB32Byte 0#32 p 0x0C#8 = 0#8 := rfl
  have hP0 : vPermB32Byte 0#32 p 0#8 = getByte32 p 0 := rfl
  have hP1 : vPermB32Byte 0#32 p 1#8 = getByte32 p 1 := rfl
  have hP2 : vPermB32Byte 0#32 p 2#8 = getByte32 p 2 := rfl
  have hP3 : vPermB32Byte 0#32 p 3#8 = getByte32 p 3 := rfl
  refine ⟨?_, ?_, ?_, ?_⟩
  · have hs0 : getByte32 0x01000C0C#32 0 = 0x0C#8 := by decide
    have hs1 : getByte32 0x01000C0C#32 1 = 0x0C#8 := by decide
    have hs2 : getByte32 0x01000C0C#32 2 = 0#8 := by decide
    have hs3 : getByte32 0x01000C0C#32 3 = 1#8 := by decide
    unfold vPermB32
    rw [hs0, hs1, hs2, hs3, hZ, hP0, hP1]
    have hComp := compose_four_bytes_toNat 0 0 _ _ (by decide) (by decide) hb0.2 hb1.2
    change (BitVec.ofNat 32 (0 ||| (0 <<< 8) ||| ((getByte32 p 0).toNat <<< 16) |||
      ((getByte32 p 1).toNat <<< 24))).toNat = _
    rw [BitVec.toNat_ofNat, hComp.1, Nat.mod_eq_of_lt hComp.2, hb0.1, hb1.1]
    exact hArith.1
  · have hs0 : getByte32 0x03020C0C#32 0 = 0x0C#8 := by decide
    have hs1 : getByte32 0x03020C0C#32 1 = 0x0C#8 := by decide
    have hs2 : getByte32 0x03020C0C#32 2 = 2#8 := by decide
    have hs3 : getByte32 0x03020C0C#32 3 = 3#8 := by decide
    unfold vPermB32
    rw [hs0, hs1, hs2, hs3, hZ, hP2, hP3]
    have hComp := compose_four_bytes_toNat 0 0 _ _ (by decide) (by decide) hb2.2 hb3.2
    change (BitVec.ofNat 32 (0 ||| (0 <<< 8) ||| ((getByte32 p 2).toNat <<< 16) |||
      ((getByte32 p 3).toNat <<< 24))).toNat = _
    rw [BitVec.toNat_ofNat, hComp.1, Nat.mod_eq_of_lt hComp.2, hb2.1, hb3.1]
    exact hArith.2.1
  · have hs0 : getByte32 0x0C0C0100#32 0 = 0#8 := by decide
    have hs1 : getByte32 0x0C0C0100#32 1 = 1#8 := by decide
    have hs2 : getByte32 0x0C0C0100#32 2 = 0x0C#8 := by decide
    have hs3 : getByte32 0x0C0C0100#32 3 = 0x0C#8 := by decide
    unfold vPermB32
    rw [hs0, hs1, hs2, hs3, hP0, hP1, hZ]
    have hComp := compose_four_bytes_toNat _ _ 0 0 hb0.2 hb1.2 (by decide) (by decide)
    change (BitVec.ofNat 32 ((getByte32 p 0).toNat ||| ((getByte32 p 1).toNat <<< 8) |||
      (0 <<< 16) ||| (0 <<< 24))).toNat = _
    rw [BitVec.toNat_ofNat, hComp.1, Nat.mod_eq_of_lt hComp.2, hb0.1, hb1.1]
    exact hArith.2.2.1
  · have hs0 : getByte32 0x0C0C0302#32 0 = 2#8 := by decide
    have hs1 : getByte32 0x0C0C0302#32 1 = 3#8 := by decide
    have hs2 : getByte32 0x0C0C0302#32 2 = 0x0C#8 := by decide
    have hs3 : getByte32 0x0C0C0302#32 3 = 0x0C#8 := by decide
    unfold vPermB32
    rw [hs0, hs1, hs2, hs3, hP2, hP3, hZ]
    have hComp := compose_four_bytes_toNat _ _ 0 0 hb2.2 hb3.2 (by decide) (by decide)
    change (BitVec.ofNat 32 ((getByte32 p 2).toNat ||| ((getByte32 p 3).toNat <<< 8) |||
      (0 <<< 16) ||| (0 <<< 24))).toNat = _
    rw [BitVec.toNat_ofNat, hComp.1, Nat.mod_eq_of_lt hComp.2, hb2.1, hb3.1]
    exact hArith.2.2.2

/-- **`32`-Bit Byte-Crossbar Pack/Unpack Identity (`SPEC.md` §4.1):**
    Proves that `__builtin_amdgcn_perm(hi, lo, 0x07060302u)` packs the upper `BF16`
    halves of two `32`-bit `FP32` registers `(hi, lo)` into `(hi & 0xFFFF0000) | (lo >> 16)`
    without any `16`-bit type / `True16` `.l`/`.h` instruction, and proves exact
    `0x01000C0C` / `0x03020C0C` / `0x0C0C0100` / `0x0C0C0302` crossbar unpack round-trips
    across ALL `2^64` register pairs `(hi, lo : BitVec 32)` and `(wHi, wLo : BitVec 16)`. -/
theorem amdgcn_perm_07060302_pack_unpack_exact :
    (∀ hi lo : BitVec 32,
      vPermB32 hi lo 0x07060302#32 = (hi &&& 0xFFFF0000#32) ||| (lo >>> 16)) ∧
    (∀ hi lo : BitVec 32,
      vPermB32 0#32 (vPermB32 hi lo 0x07060302#32) 0x01000C0C#32 = lo &&& 0xFFFF0000#32 ∧
      vPermB32 0#32 (vPermB32 hi lo 0x07060302#32) 0x03020C0C#32 = hi &&& 0xFFFF0000#32) ∧
    (∀ wHi wLo : BitVec 16,
      (vPermB32 0#32
        (vPermB32 ((wHi.zeroExtend 32) <<< 16) ((wLo.zeroExtend 32) <<< 16) 0x07060302#32)
        0x0C0C0100#32).truncate 16 = wLo ∧
      (vPermB32 0#32
        (vPermB32 ((wHi.zeroExtend 32) <<< 16) ((wLo.zeroExtend 32) <<< 16) 0x07060302#32)
        0x0C0C0302#32).truncate 16 = wHi) := by
  have hPow16 : (2 ^ 16 : Nat) = 65536 := by decide
  have hPow32 : (2 ^ 32 : Nat) = 4294967296 := by decide
  refine ⟨?_, ?_, ?_⟩
  · intro hi lo
    apply BitVec.eq_of_toNat_eq
    rw [vPermB32_07060302_toNat hi lo, BitVec.toNat_or]
    have hLoDivLt : lo.toNat / 65536 < 2 ^ 16 := by
      have hloLt : lo.toNat < 4294967296 := lo.isLt
      rw [hPow16]
      clear hPow16 hPow32
      omega
    have hRhs : ((hi &&& 0xFFFF0000#32).toNat ||| (lo >>> 16).toNat) =
        (hi.toNat / 65536) * 65536 + (lo.toNat / 65536) := by
      rw [and_ffff0000_toNat hi, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, hPow16]
      have hMul : (hi.toNat / 65536) * 65536 = (hi.toNat / 65536) <<< 16 := by
        rw [Nat.shiftLeft_eq, hPow16]
      conv => lhs; rw [hMul]
      have h := shiftLeft_or_eq_mul_add (hi.toNat / 65536) (lo.toNat / 65536) 16 hLoDivLt
      rw [hPow16] at h
      exact h
    exact hRhs.symm
  · intro hi lo
    have hhiLt : hi.toNat < 4294967296 := hi.isLt
    have hloLt : lo.toNat < 4294967296 := lo.isLt
    have hUnpack := vPermB32_unpack_selectors_toNat (vPermB32 hi lo 0x07060302#32)
    have hPack := vPermB32_07060302_toNat hi lo
    refine ⟨?_, ?_⟩
    · apply BitVec.eq_of_toNat_eq
      rw [hUnpack.1, hPack, and_ffff0000_toNat lo]
      clear hPow16 hPow32 hUnpack hPack
      omega
    · apply BitVec.eq_of_toNat_eq
      rw [hUnpack.2.1, hPack, and_ffff0000_toNat hi]
      clear hPow16 hPow32 hUnpack hPack
      omega
  · intro wHi wLo
    have hwHiLt : wHi.toNat < 65536 := wHi.isLt
    have hwLoLt : wLo.toNat < 65536 := wLo.isLt
    have hhi32Nat : ((wHi.zeroExtend 32) <<< 16).toNat = wHi.toNat * 65536 := by
      rw [BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, Nat.shiftLeft_eq, hPow16, hPow32]
      clear hPow16 hPow32
      omega
    have hlo32Nat : ((wLo.zeroExtend 32) <<< 16).toNat = wLo.toNat * 65536 := by
      rw [BitVec.toNat_shiftLeft, BitVec.toNat_setWidth, Nat.shiftLeft_eq, hPow16, hPow32]
      clear hPow16 hPow32
      omega
    have hUnpack := vPermB32_unpack_selectors_toNat
      (vPermB32 ((wHi.zeroExtend 32) <<< 16) ((wLo.zeroExtend 32) <<< 16) 0x07060302#32)
    have hPack := vPermB32_07060302_toNat ((wHi.zeroExtend 32) <<< 16) ((wLo.zeroExtend 32) <<< 16)
    rw [hhi32Nat, hlo32Nat] at hPack
    refine ⟨?_, ?_⟩
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, hPow16, hUnpack.2.2.1, hPack]
      clear hPow16 hPow32 hhi32Nat hlo32Nat hUnpack hPack
      omega
    · apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_setWidth, hPow16, hUnpack.2.2.2, hPack]
      clear hPow16 hPow32 hhi32Nat hlo32Nat hUnpack hPack
      omega

/-! ## 7. Kernel-Checked Full-Domain Bit-Pattern Verification (`SPEC.md` §2.1 & §5.1) -/

/-- Executable end-to-end check for a single `raw` bit pattern across ALL valid octave
    offsets `deltaE in {0, 1, 2, 3}`:
    1. Encodes `raw` into `+0.0`, escape, or normal `(eMax, Q)`,
    2. For normal floats, slices `Q` into `S` mixed-sign nibbles (`topSignedNibble`, `lowUnsignedNibble`),
       verifies `top in [-8, 7]` & `u_r in [0, 15]`, reassembles `Q'` from those `S` nibbles, and
       recovers `(s, e, m)` via `clz32` with zero per-weight exponent bits,
    3. Asserts bit-for-bit equality `decoded == raw`. -/
def octave2of4ClzExecCheckDelta (fmt : Octave2of4ClzFormat) (raw deltaE : Nat) : Bool :=
  match encodeOctave2of4ClzElem fmt raw deltaE with
  | .zeroQ => decodeOctave2of4ClzElem fmt .zeroQ == raw
  | .escapeBits r => decodeOctave2of4ClzElem fmt (.escapeBits r) == raw
  | .normalOctave eMax Q =>
    let S := fmt.sliceCount
    let top := topSignedNibble S Q
    let u := lowUnsignedNibble S Q
    let boundsOk := decide (-8 ≤ top ∧ top ≤ 7) &&
      (List.range (S - 1)).all (fun r => decide (u r < 16))
    let qReconstructed := reconstructFromNibbles S top u
    boundsOk && (qReconstructed == Q) &&
      (decodeOctave2of4ClzElem fmt (.normalOctave eMax qReconstructed) == raw)

/-- Checks all 4 octave shifts `deltaE in {0, 1, 2, 3}` simultaneously on `raw`. -/
def octave2of4ClzExecCheckAllOctaves (fmt : Octave2of4ClzFormat) (raw : Nat) : Bool :=
  octave2of4ClzExecCheckDelta fmt raw 0 &&
  octave2of4ClzExecCheckDelta fmt raw 1 &&
  octave2of4ClzExecCheckDelta fmt raw 2 &&
  octave2of4ClzExecCheckDelta fmt raw 3

theorem list_all_range_lt_16 (n : Nat) (u : Nat → Nat)
    (hu : ∀ r, r < n → u r < 16) :
    (List.range n).all (fun r => decide (u r < 16)) = true := by
  rw [List.all_eq_true]
  intro r hr
  rw [List.mem_range] at hr
  exact decide_eq_true (hu r hr)

theorem int_le_of_natAbs_le (q : Int) (B : Nat) (h : q.natAbs ≤ B) :
    -(B : Int) ≤ q ∧ q ≤ (B : Int) := by
  rcases Int.natAbs_eq q with hPos | hNeg <;> omega

/-- Universal algebraic kernel proof that the executable octave round-trip check evaluates to `true`
    for ANY well-formed floating-point format, ANY `raw < 2 ^ fmt.totalBits`, and ANY `deltaE <= 3`
    (zero compiler-trusted evaluation axioms). -/
theorem octave2of4ClzExecCheckDelta_true (fmt : Octave2of4ClzFormat) (hWF : fmt.WellFormed)
    (raw : Nat) (hRaw : raw < 2 ^ fmt.totalBits) (deltaE : Nat) (hDelta : deltaE ≤ 3) :
    octave2of4ClzExecCheckDelta fmt raw deltaE = true := by
  have hPart := octave2of4Clz_three_way_partition fmt hWF raw hRaw
  rcases hPart with hZero | hEsc | hNorm
  · have hr0 : raw = 0 := beq_iff_eq.mp hZero.1
    simp [octave2of4ClzExecCheckDelta, encodeOctave2of4ClzElem, decodeOctave2of4ClzElem, hr0]
  · simp [octave2of4ClzExecCheckDelta, encodeOctave2of4ClzElem, decodeOctave2of4ClzElem, hEsc.1, hEsc.2.1]
  · rcases hNorm with ⟨hb0, hbEsc, _, hePos, _, hsLt, _, hmLt⟩
    let s := extractSign fmt.eBits fmt.pBits raw
    let e := extractExp fmt.eBits fmt.pBits raw
    let m := extractMan fmt.pBits raw
    let eMax := e + deltaE
    let Q := encodeNormalOctave fmt.pBits eMax s e m
    have hClz := clz_octave_recovery_bijection fmt.pBits eMax s e m
      ⟨hWF.2.1, hWF.2.2.1⟩ hsLt hmLt hePos (by omega) (by omega)
    have hNib := nibble_slice_soundness_and_zero_alignment fmt.sliceCount hWF.2.2.2.2.1
    have hMaxLe : (maxOctaveAbsQ fmt : Int) ≤ ((2 ^ (4 * fmt.sliceCount - 1) : Nat) : Int) - 8 :=
      hNib.2.2 fmt hWF rfl
    have hQAbs : Q.natAbs ≤ maxOctaveAbsQ fmt := hClz.2.1
    have hQBounds := int_le_of_natAbs_le Q (maxOctaveAbsQ fmt) hQAbs
    have hQLo : -((2 ^ (4 * fmt.sliceCount - 1) : Nat) : Int) ≤ Q := by omega
    have hQHi : Q ≤ ((2 ^ (4 * fmt.sliceCount - 1) : Nat) : Int) - 1 := by omega
    have hSlice := hNib.1 Q hQLo hQHi
    have hTopDec : decide (-8 ≤ topSignedNibble fmt.sliceCount Q ∧
        topSignedNibble fmt.sliceCount Q ≤ 7) = true :=
      decide_eq_true ⟨hSlice.1, hSlice.2.1⟩
    have hLowAll : (List.range (fmt.sliceCount - 1)).all
        (fun r => decide (lowUnsignedNibble fmt.sliceCount Q r < 16)) = true :=
      list_all_range_lt_16 (fmt.sliceCount - 1) (lowUnsignedNibble fmt.sliceCount Q) hSlice.2.2.1
    have hRec : reconstructFromNibbles fmt.sliceCount
        (topSignedNibble fmt.sliceCount Q) (lowUnsignedNibble fmt.sliceCount Q) = Q :=
      hSlice.2.2.2
    have hQNe0 : (Q == 0) = false := beq_false_of_ne hClz.1
    have hTot : fmt.totalBits = 1 + fmt.eBits + fmt.pBits := hWF.1
    have hRawLt' : raw < 2 ^ (1 + fmt.eBits + fmt.pBits) := by rw [← hTot]; exact hRaw
    have hPackRaw : packFloatBits fmt.eBits fmt.pBits s e m = raw :=
      (packFloatBits_extract_bijection fmt.eBits fmt.pBits).1 raw hRawLt' |>.2.2.2
    have hDecVal : decodeOctave2of4ClzElem fmt (.normalOctave eMax Q) = raw := by
      unfold decodeOctave2of4ClzElem
      dsimp only []
      rw [hQNe0]
      simp only [Bool.false_eq_true, ↓reduceIte]
      rw [hClz.2.2.1]
      exact hPackRaw
    unfold octave2of4ClzExecCheckDelta encodeOctave2of4ClzElem
    simp only [hb0, Bool.false_eq_true, ↓reduceIte, hbEsc]
    change (decide (-8 ≤ topSignedNibble fmt.sliceCount Q ∧ topSignedNibble fmt.sliceCount Q ≤ 7) &&
      (List.range (fmt.sliceCount - 1)).all
        (fun r => decide (lowUnsignedNibble fmt.sliceCount Q r < 16))) &&
      (reconstructFromNibbles fmt.sliceCount (topSignedNibble fmt.sliceCount Q)
        (lowUnsignedNibble fmt.sliceCount Q) == Q) &&
      (decodeOctave2of4ClzElem fmt (.normalOctave eMax
        (reconstructFromNibbles fmt.sliceCount (topSignedNibble fmt.sliceCount Q)
          (lowUnsignedNibble fmt.sliceCount Q))) == raw) = true
    rw [hTopDec, hLowAll, hRec, hDecVal]
    simp

theorem octave2of4ClzExecCheckAllOctaves_true (fmt : Octave2of4ClzFormat) (hWF : fmt.WellFormed)
    (raw : Nat) (hRaw : raw < 2 ^ fmt.totalBits) :
    octave2of4ClzExecCheckAllOctaves fmt raw = true := by
  unfold octave2of4ClzExecCheckAllOctaves
  rw [octave2of4ClzExecCheckDelta_true fmt hWF raw hRaw 0 (by omega),
      octave2of4ClzExecCheckDelta_true fmt hWF raw hRaw 1 (by omega),
      octave2of4ClzExecCheckDelta_true fmt hWF raw hRaw 2 (by omega),
      octave2of4ClzExecCheckDelta_true fmt hWF raw hRaw 3 (by omega)]
  rfl

/-- Algebraic kernel-checked full-domain verification over all `65,536` `BF16` bit patterns. -/
theorem bf16_all_65536_bitpatterns_roundtrip_native :
    ∀ b : BitVec 16, octave2of4ClzExecCheckAllOctaves fmtBF16 b.toNat = true := by
  intro b
  exact octave2of4ClzExecCheckAllOctaves_true fmtBF16
    octave2of4Clz_canonical_formats_wellFormed.2.2.2.2.1 b.toNat b.isLt

/-- Algebraic kernel-checked full-domain verification over all `65,536` `FP16` bit patterns. -/
theorem f16_all_65536_bitpatterns_roundtrip_native :
    ∀ b : BitVec 16, octave2of4ClzExecCheckAllOctaves fmtF16 b.toNat = true := by
  intro b
  exact octave2of4ClzExecCheckAllOctaves_true fmtF16
    octave2of4Clz_canonical_formats_wellFormed.2.2.2.2.2.2.1 b.toNat b.isLt

/-- Algebraic kernel-checked full-domain verification over all `256` `FP8` (`E4M3`) bit patterns. -/
theorem f8e4m3_all_256_bitpatterns_roundtrip_native :
    ∀ b : BitVec 8, octave2of4ClzExecCheckAllOctaves fmtF8E4M3 b.toNat = true := by
  intro b
  exact octave2of4ClzExecCheckAllOctaves_true fmtF8E4M3
    octave2of4Clz_canonical_formats_wellFormed.2.2.1 b.toNat b.isLt

/-- Algebraic kernel-checked full-domain verification over all `256` `FP8` (`E5M2`) bit patterns. -/
theorem f8e5m2_all_256_bitpatterns_roundtrip_native :
    ∀ b : BitVec 8, octave2of4ClzExecCheckAllOctaves fmtF8E5M2 b.toNat = true := by
  intro b
  exact octave2of4ClzExecCheckAllOctaves_true fmtF8E5M2
    octave2of4Clz_canonical_formats_wellFormed.1 b.toNat b.isLt

/-- Algebraic kernel-checked full-domain verification over all `2^32` `FP32` bit patterns. -/
theorem f32_all_2pow32_bitpatterns_roundtrip :
    ∀ b : BitVec 32, octave2of4ClzExecCheckAllOctaves fmtF32 b.toNat = true := by
  intro b
  exact octave2of4ClzExecCheckAllOctaves_true fmtF32
    octave2of4Clz_canonical_formats_wellFormed.2.2.2.2.2.2.2.2.1 b.toNat b.isLt

/-! ## 8. `FP64` (`P = 52, E_bits = 11, bias = 1023, S = 15`) `clz64` Octave Bijection (`SPEC.md` §2.1 & §2.2) -/

def fmtF64 : Octave2of4ClzFormat :=
  { name := "F64", totalBits := 64, eBits := 11, pBits := 52, bias := 1023,
    sliceCount := 15, escapePolicy := .ieeeAllOnesExp }

def Octave2of4ClzFormat.WellFormed64 (fmt : Octave2of4ClzFormat) : Prop :=
  fmt.totalBits = 1 + fmt.eBits + fmt.pBits ∧
  1 ≤ fmt.pBits ∧ fmt.pBits ≤ 58 ∧
  2 ≤ fmt.eBits ∧
  1 ≤ fmt.sliceCount ∧
  maxOctaveAbsQ fmt ≤ 2 ^ (4 * fmt.sliceCount - 1) - 8

theorem fmtF64_wellFormed64 :
    fmtF64.WellFormed64 ∧ maxOctaveAbsQ fmtF64 = 72057594037927928 := by
  simp [Octave2of4ClzFormat.WellFormed64, maxOctaveAbsQ, fmtF64]

def clz64 (x : BitVec 64) : Nat :=
  64 - bitLen x.toNat

def decodeNormalOctaveClz64 (pBits eMax : Nat) (Q : Int) : Nat × Nat × Nat :=
  let s : Nat := if Q < 0 then 1 else 0
  let absQ : Nat := Q.natAbs
  let k : Nat := (63 - clz64 (BitVec.ofNat 64 absQ)) - pBits
  let e : Nat := eMax - (3 - k)
  let m : Nat := (absQ >>> k) - (2 ^ pBits)
  (s, e, m)

theorem clz64_octave_recovery_bijection
    (pBits eMax s e m : Nat)
    (hP : 1 ≤ pBits ∧ pBits ≤ 58)
    (hs : s < 2)
    (hm : m < 2 ^ pBits)
    (hePos : 1 ≤ e)
    (heLe : e ≤ eMax)
    (hWin : eMax - e ≤ 3) :
    let Q := encodeNormalOctave pBits eMax s e m
    Q ≠ 0 ∧
    Q.natAbs ≤ (2 ^ (pBits + 1) - 1) * 8 ∧
    decodeNormalOctaveClz64 pBits eMax Q = (s, e, m) ∧
    Q * ((2 ^ eMax : Nat) : Int) = signedSignificand s pBits m * ((2 ^ (e + 3) : Nat) : Int) := by
  dsimp only []
  let k := 3 - (eMax - e)
  let absQ : Nat := (2 ^ pBits + m) * (2 ^ k)
  have hkLe3 : k ≤ 3 := by omega
  have hSigPos : 0 < 2 ^ pBits + m := by
    have := Nat.two_pow_pos pBits
    omega
  have hkPos : 0 < 2 ^ k := Nat.two_pow_pos k
  have habsLo : 2 ^ (pBits + k) ≤ absQ := by
    dsimp [absQ]
    rw [Nat.pow_add]
    exact Nat.mul_le_mul_right (2 ^ k) (by omega)
  have habsHi : absQ < 2 ^ (pBits + k + 1) := by
    dsimp [absQ]
    have hSigLt : 2 ^ pBits + m < 2 ^ (pBits + 1) := by
      rw [Nat.pow_succ]; omega
    have hMul := Nat.mul_lt_mul_of_pos_right hSigLt hkPos
    have hExpEq : pBits + 1 + k = pBits + k + 1 := by omega
    rw [← Nat.pow_add, hExpEq] at hMul
    exact hMul
  have habsMax : absQ ≤ (2 ^ (pBits + 1) - 1) * 8 := by
    dsimp [absQ]
    have hSigLe : 2 ^ pBits + m ≤ 2 ^ (pBits + 1) - 1 := by
      rw [Nat.pow_succ]; omega
    have hkPowLe : 2 ^ k ≤ 8 := by
      have : 2 ^ k ≤ 2 ^ 3 := Nat.pow_le_pow_right (by omega) hkLe3
      omega
    exact Nat.mul_le_mul hSigLe hkPowLe
  have habsLt64 : absQ < 2 ^ 64 := by
    have hExpLe : pBits + k + 1 ≤ 64 := by omega
    exact Nat.lt_of_lt_of_le habsHi (Nat.pow_le_pow_right (by omega) hExpLe)
  have hBvToNat : (BitVec.ofNat 64 absQ).toNat = absQ := by
    simp [BitVec.toNat_ofNat, Nat.mod_eq_of_lt habsLt64]
  have hBitLen : bitLen absQ = pBits + k + 1 :=
    bitLen_eq_of_two_pow_range (pBits + k) absQ habsLo habsHi
  have hClz : clz64 (BitVec.ofNat 64 absQ) = 63 - (pBits + k) := by
    unfold clz64
    rw [hBvToNat, hBitLen]
    omega
  have hkRec : (63 - clz64 (BitVec.ofNat 64 absQ)) - pBits = k := by
    rw [hClz]; omega
  have heRec : eMax - (3 - k) = e := by omega
  have hmRec : (absQ >>> k) - 2 ^ pBits = m := by
    rw [Nat.shiftRight_eq_div_pow]
    dsimp [absQ]
    rw [Nat.mul_div_cancel (2 ^ pBits + m) hkPos]
    omega
  have hPowId : 2 ^ k * 2 ^ eMax = 2 ^ (e + 3) := by
    rw [← Nat.pow_add]
    congr 1
    omega
  by_cases hs1 : s = 1
  · subst hs1
    have hQ : encodeNormalOctave pBits eMax 1 e m = -(absQ : Int) := by
      unfold encodeNormalOctave; simp [absQ, k]
    rw [hQ]
    have hNeg : (-(absQ : Int)) < 0 := by omega
    have hNatAbs : (-(absQ : Int)).natAbs = absQ := Int.natAbs_neg (absQ : Int)
    refine ⟨by omega, by rw [hNatAbs]; exact habsMax, ?_, ?_⟩
    · unfold decodeNormalOctaveClz64
      simp only [hNeg, ↓reduceIte, hNatAbs, hkRec, heRec, hmRec]
    · unfold signedSignificand
      simp only [beq_self_eq_true, ↓reduceIte]
      have hMulNat : absQ * 2 ^ eMax = (2 ^ pBits + m) * 2 ^ (e + 3) := by
        dsimp [absQ]
        rw [Nat.mul_assoc, hPowId]
      rw [Int.neg_mul, Int.neg_mul]
      apply congrArg Neg.neg
      rw [← Int.natCast_mul, ← Int.natCast_mul, hMulNat]
  · have hs0 : s = 0 := by omega
    subst hs0
    have hQ : encodeNormalOctave pBits eMax 0 e m = (absQ : Int) := by
      unfold encodeNormalOctave; simp [absQ, k]
    rw [hQ]
    have hNotNeg : ¬ ((absQ : Int) < 0) := by omega
    have hNatAbs : (absQ : Int).natAbs = absQ := rfl
    refine ⟨by omega, by rw [hNatAbs]; exact habsMax, ?_, ?_⟩
    · unfold decodeNormalOctaveClz64
      simp only [hNotNeg, ↓reduceIte, hNatAbs, hkRec, heRec, hmRec]
    · unfold signedSignificand
      have hb0 : ((0 : Nat) == 1) = false := rfl
      simp only [hb0, Bool.false_eq_true, ↓reduceIte]
      have hMulNat : absQ * 2 ^ eMax = (2 ^ pBits + m) * 2 ^ (e + 3) := by
        dsimp [absQ]
        rw [Nat.mul_assoc, hPowId]
      have hCast : ((absQ * 2 ^ eMax : Nat) : Int) =
          (((2 ^ pBits + m) * 2 ^ (e + 3) : Nat) : Int) := congrArg Int.ofNat hMulNat
      rw [Int.natCast_mul, Int.natCast_mul] at hCast
      exact hCast

def decodeOctave2of4ClzElem64 (fmt : Octave2of4ClzFormat) : Octave2of4ClzElemCode → Nat
  | .zeroQ => 0
  | .escapeBits raw => raw
  | .normalOctave eMax Q =>
    if Q == 0 then 0
    else
      let (s, e, m) := decodeNormalOctaveClz64 fmt.pBits eMax Q
      packFloatBits fmt.eBits fmt.pBits s e m

/-- **Full-Domain `FP64` (`P = 52, S = 15`) Bit-Exact Round-Trip & Nibble-Slice Soundness:**
    Covers all `2^64` `FP64` bit patterns with `64`-bit `clz64` and `15` mixed-sign nibbles. -/
theorem octave2of4Clz_f64_full_domain_roundtrip (raw : BitVec 64) (deltaE : Nat) (hDelta : deltaE ≤ 3) :
    BitVec.ofNat 64 (decodeOctave2of4ClzElem64 fmtF64 (encodeOctave2of4ClzElem fmtF64 raw.toNat deltaE)) = raw ∧
    (∀ Q : Int, -(maxOctaveAbsQ fmtF64 : Int) ≤ Q → Q ≤ (maxOctaveAbsQ fmtF64 : Int) →
      -8 ≤ topSignedNibble 15 Q ∧ topSignedNibble 15 Q ≤ 7 ∧
      (∀ r, r < 14 → lowUnsignedNibble 15 Q r < 16) ∧
      reconstructFromNibbles 15 (topSignedNibble 15 Q) (lowUnsignedNibble 15 Q) = Q) := by
  have hWF64 : fmtF64.WellFormed64 := fmtF64_wellFormed64.1
  have hRawLt : raw.toNat < 2 ^ 64 := raw.isLt
  have hPart : ((raw.toNat == 0) = true ∧ isEscapeRaw fmtF64 raw.toNat = false) ∨
      ((raw.toNat == 0) = false ∧ isEscapeRaw fmtF64 raw.toNat = true) ∨
      ((raw.toNat == 0) = false ∧ isEscapeRaw fmtF64 raw.toNat = false ∧
        1 ≤ extractExp fmtF64.eBits fmtF64.pBits raw.toNat ∧
        extractSign fmtF64.eBits fmtF64.pBits raw.toNat < 2 ∧
        extractExp fmtF64.eBits fmtF64.pBits raw.toNat < 2 ^ fmtF64.eBits ∧
        extractMan fmtF64.pBits raw.toNat < 2 ^ fmtF64.pBits) := by
    have hFields := (packFloatBits_extract_bijection fmtF64.eBits fmtF64.pBits).1 raw.toNat (by simpa [fmtF64] using hRawLt)
    by_cases hZero : raw.toNat = 0
    · left; simp [hZero, isEscapeRaw]
    · have hbZero : (raw.toNat == 0) = false := beq_false_of_ne hZero
      by_cases hEsc : isEscapeRaw fmtF64 raw.toNat = true
      · right; left; exact ⟨hbZero, hEsc⟩
      · right; right
        have hbEsc : isEscapeRaw fmtF64 raw.toNat = false := Bool.eq_false_iff.mpr hEsc
        have hePos : 1 ≤ extractExp fmtF64.eBits fmtF64.pBits raw.toNat := by
          by_cases he0 : extractExp fmtF64.eBits fmtF64.pBits raw.toNat = 0
          · exfalso
            have : isEscapeRaw fmtF64 raw.toNat = true := by simp [isEscapeRaw, hbZero, he0]
            exact hEsc this
          · omega
        exact ⟨hbZero, hbEsc, hePos, hFields.1, hFields.2.1, hFields.2.2.1⟩
  refine ⟨?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq
    rcases hPart with hZero | hEsc | hNorm
    · have hr0 : raw.toNat = 0 := beq_iff_eq.mp hZero.1
      simp [encodeOctave2of4ClzElem, decodeOctave2of4ClzElem64, hr0]
    · simp [encodeOctave2of4ClzElem, decodeOctave2of4ClzElem64, hEsc.1, hEsc.2]
    · rcases hNorm with ⟨hb0, hbEsc, hePos, hsLt, _, hmLt⟩
      have hClz := clz64_octave_recovery_bijection fmtF64.pBits
        (extractExp fmtF64.eBits fmtF64.pBits raw.toNat + deltaE)
        (extractSign fmtF64.eBits fmtF64.pBits raw.toNat)
        (extractExp fmtF64.eBits fmtF64.pBits raw.toNat)
        (extractMan fmtF64.pBits raw.toNat)
        ⟨hWF64.2.1, hWF64.2.2.1⟩ hsLt hmLt hePos (by omega) (by omega)
      have hQNe0 : (encodeNormalOctave fmtF64.pBits
          (extractExp fmtF64.eBits fmtF64.pBits raw.toNat + deltaE)
          (extractSign fmtF64.eBits fmtF64.pBits raw.toNat)
          (extractExp fmtF64.eBits fmtF64.pBits raw.toNat)
          (extractMan fmtF64.pBits raw.toNat) == 0) = false :=
        beq_false_of_ne hClz.1
      have hPackRaw : packFloatBits fmtF64.eBits fmtF64.pBits
          (extractSign fmtF64.eBits fmtF64.pBits raw.toNat)
          (extractExp fmtF64.eBits fmtF64.pBits raw.toNat)
          (extractMan fmtF64.pBits raw.toNat) = raw.toNat :=
        (packFloatBits_extract_bijection fmtF64.eBits fmtF64.pBits).1 raw.toNat
          (by simpa [fmtF64] using hRawLt) |>.2.2.2
      have hDecEq : decodeOctave2of4ClzElem64 fmtF64 (encodeOctave2of4ClzElem fmtF64 raw.toNat deltaE) = raw.toNat := by
        unfold encodeOctave2of4ClzElem
        simp only [hb0, Bool.false_eq_true, ↓reduceIte, hbEsc]
        unfold decodeOctave2of4ClzElem64
        dsimp only []
        rw [hQNe0]
        simp only [Bool.false_eq_true, ↓reduceIte, hClz.2.2.1]
        exact hPackRaw
      rw [hDecEq, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hRawLt]
  · intro Q hLo hHi
    have hNib := (nibble_slice_soundness_and_zero_alignment 15 (by omega)).1 Q
    have hMax : (maxOctaveAbsQ fmtF64 : Int) ≤ ((2 ^ (4 * 15 - 1) : Nat) : Int) - 8 := by
      have : maxOctaveAbsQ fmtF64 = 72057594037927928 := fmtF64_wellFormed64.2
      omega
    exact hNib (by omega) (by omega)

end LosslessSparseInt4
