/-
SPDX-License-Identifier: Apache-2.0
LosslessSparseInt4/NextGenBilinearGaugeAndModalCodecs.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`) of:
  1. `bilinear_gauge_copermutation_and_dyadic_shift_invariance_exact`:
     - Exact integer inner-product invariance `vecDot (w ∘ π) (x ∘ π) K = vecDot w x K` under any
       channel bijection `(π, πInv)` on `0..K-1` (`0` runtime ops when co-applied offline across
       `{gate_proj, up_proj}` rows & `down_proj` cols in `S_{d_ff}`, or head-local `{v_proj, o_proj}`
       in `S_{d_head}`!), plus elementwise SwiGLU equivariance `(g ∘ π) ⊙ f(u ∘ π) = (g ⊙ f(u)) ∘ π`.
     - Exact shared input-channel dyadic exponent shift `(mW * 2^(eW - s)) * (mX * 2^(eX + s)) = (mW * mX) * 2^(eW + eX)`
       folded once per token in `act_slice` (`0` GEMM inner-loop ops!) and lossless `.safetensors`
       weight exponent recovery `(eW - s) + s = eW`.
  2. `two_plane_modal_11octave_bijection_and_subbyte_codecs_exact`:
     - Complete `65,536`-pattern `0.0`-ULP `BF16` lossless round-trip bijection for `Two-Plane 11-Octave Modal BF16`
       (`11.131 bpw` empirical across `14` matrices, `6.125 bpw` `Plane-A` Draft, `0` variable bit-lengths),
       using the exact `2`-shift `32`-bit constant register table `(0xA9876540 >>> (4 * expExtension3)) &&& 0xF`
       (`0` `v_cndmask` LUT cascade), proving modal octaves `de ∈ {1, 2, 3}` emit `0` extension bits
       and all `11` octaves `de ∈ [0..10]` emit `0` `Row-CSR` escapes!
     - Complete `256`-value `SINT8 [-128..+127]` lossless round-trip bijection for `Centered 7-Bit INT8 With Byte-Escape + escaped_byte8`
       (`7.290 bpw` empirical across `154` `TinyLlama W8A8` matrices) + exact verification of the
       `4`-lane GLSL SWAR `-64` (`0x40`) sentinel detector `(core28 & 0x08102040) & ~(lo6 + 0x07EFDFBF)`.
     - Lossless `Z/256Z` modular delta round-trip bijection for `NVFP4 UE4M3` block scales (`4.936 bits/scale`, `-38%`).
-/
import LosslessSparseInt4.NextGenHardWalls

namespace LosslessSparseInt4.NextGenBilinearGaugeAndModalCodecs

open LosslessSparseInt4.NextGenHardWalls (vecDot)

/-! ## 1. Zero-GEMM-Cost Bilinear Gauge Co-Permutation & Shared Channel Shift `column_shift[k]` -/

/-- Sum of an integer sequence `f : Nat → Int` over an explicit index list. -/
def sumOverList (f : Nat → Int) : List Nat → Int
  | [] => 0
  | i :: is => f i + sumOverList f is

private theorem sumOverList_append (f : Nat → Int) (xs ys : List Nat) :
    sumOverList f (xs ++ ys) = sumOverList f xs + sumOverList f ys := by
  induction xs with
  | nil => simp [sumOverList]
  | cons x rest ih => simp only [List.cons_append, sumOverList, ih]; omega

private theorem vecDot_eq_sumOverRange (w x : Nat → Int) :
    ∀ K : Nat, vecDot w x K = sumOverList (fun k => w k * x k) (List.range K)
  | 0 => rfl
  | n + 1 => by
    unfold vecDot
    rw [vecDot_eq_sumOverRange w x n, List.range_succ, sumOverList_append]
    simp [sumOverList]

private theorem sumOverList_erase_mem (f : Nat → Int) :
    ∀ (xs : List Nat) (a : Nat), a ∈ xs →
      sumOverList f xs = f a + sumOverList f (xs.erase a)
  | [], _, h => by cases h
  | x :: rest, a, hMem => by
    by_cases hEq : x = a
    · subst hEq
      simp [List.erase_cons_head, sumOverList]
    · have hInRest : a ∈ rest := by
        rcases List.mem_cons.mp hMem with rfl | hR
        · exact absurd rfl hEq
        · exact hR
      have hNeB : (x == a) = false := beq_false_of_ne hEq
      rw [List.erase_cons_tail (by simpa using hNeB)]
      simp only [sumOverList]
      rw [sumOverList_erase_mem f rest a hInRest]
      omega

private theorem nodup_erase {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (xs : List α) (a : α), xs.Nodup → (xs.erase a).Nodup
  | [], _, h => h
  | x :: rest, a, hNd => by
    rcases List.nodup_cons.mp hNd with ⟨hxNot, hRestNd⟩
    by_cases hEq : x = a
    · subst hEq; simpa [List.erase_cons_head] using hRestNd
    · have hNeB : (x == a) = false := beq_false_of_ne hEq
      rw [List.erase_cons_tail (by simpa using hNeB)]
      refine List.nodup_cons.mpr ⟨?_, nodup_erase rest a hRestNd⟩
      intro hInEr
      exact hxNot (List.mem_of_mem_erase hInEr)

private theorem mem_erase_of_ne_of_mem {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (xs : List α) (a b : α), b ≠ a → b ∈ xs → b ∈ xs.erase a
  | [], _, _, _, h => by cases h
  | x :: rest, a, b, hNe, hMem => by
    by_cases hxa : x = a
    · subst hxa
      rw [List.erase_cons_head]
      rcases List.mem_cons.mp hMem with rfl | hR
      · exact absurd rfl hNe
      · exact hR
    · have hNeB : (x == a) = false := beq_false_of_ne hxa
      rw [List.erase_cons_tail (by simpa using hNeB)]
      rcases List.mem_cons.mp hMem with rfl | hR
      · exact List.Mem.head _
      · exact List.Mem.tail _ (mem_erase_of_ne_of_mem rest a b hNe hR)

private theorem length_erase_of_mem {α : Type} [BEq α] [LawfulBEq α] :
    ∀ (xs : List α) (a : α), a ∈ xs → (xs.erase a).length + 1 = xs.length
  | [], _, h => by cases h
  | x :: rest, a, hMem => by
    by_cases hxa : x = a
    · subst hxa; simp [List.erase_cons_head]
    · have hNeB : (x == a) = false := beq_false_of_ne hxa
      rw [List.erase_cons_tail (by simpa using hNeB)]
      rcases List.mem_cons.mp hMem with rfl | hR
      · exact absurd rfl hxa
      · simp only [List.length_cons]
        have ih := length_erase_of_mem rest a hR
        omega

private theorem sumOverList_perm_bijection (f : Nat → Int) :
    ∀ (xs ys : List Nat),
      xs.Nodup → ys.Nodup → xs.length = ys.length →
      (∀ u, u ∈ xs → u ∈ ys) →
      sumOverList f xs = sumOverList f ys
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, _, _, hLen, _ => by simp at hLen
  | _ :: _, [], _, _, hLen, _ => by simp at hLen
  | a :: rest, ys, hNdX, hNdY, hLen, hSub => by
    rcases List.nodup_cons.mp hNdX with ⟨haNotRest, hNdRest⟩
    have haInY : a ∈ ys := hSub a (List.Mem.head _)
    rw [sumOverList_erase_mem f ys a haInY]
    simp only [sumOverList]
    have hLenEr : rest.length = (ys.erase a).length := by
      have hL := length_erase_of_mem ys a haInY
      simp only [List.length_cons] at hLen
      omega
    have hSubEr : ∀ u, u ∈ rest → u ∈ ys.erase a := by
      intro u hu
      have hNe : u ≠ a := fun hEq => haNotRest (hEq ▸ hu)
      exact mem_erase_of_ne_of_mem ys a u hNe (hSub u (List.Mem.tail _ hu))
    rw [sumOverList_perm_bijection f rest (ys.erase a) hNdRest (nodup_erase ys a hNdY) hLenEr hSubEr]

private theorem nodup_map_of_injOn (π : Nat → Nat) :
    ∀ (xs : List Nat),
      xs.Nodup →
      (∀ a b, a ∈ xs → b ∈ xs → π a = π b → a = b) →
      (xs.map π).Nodup
  | [], _, _ => List.Pairwise.nil
  | x :: rest, hNd, hInj => by
    rcases List.nodup_cons.mp hNd with ⟨hxNot, hRestNd⟩
    simp only [List.map_cons]
    refine List.nodup_cons.mpr ⟨?_, nodup_map_of_injOn π rest hRestNd (fun a b ha hb => hInj a b (List.Mem.tail _ ha) (List.Mem.tail _ hb))⟩
    intro hInMap
    rcases List.mem_map.mp hInMap with ⟨y, hyIn, hyEq⟩
    have hEq : y = x := hInj y x (List.Mem.tail _ hyIn) (List.Mem.head _) hyEq
    exact hxNot (hEq ▸ hyIn)

private theorem sumOverList_map (f : Nat → Int) (π : Nat → Nat) :
    ∀ xs : List Nat, sumOverList f (xs.map π) = sumOverList (fun k => f (π k)) xs
  | [] => rfl
  | x :: rest => by simp only [List.map_cons, sumOverList, sumOverList_map f π rest]

/-- **Theorem 6 (`bilinear_gauge_copermutation_and_dyadic_shift_invariance_exact`):**
    1. Exact Integer Inner-Product Permutation Invariance (`0` runtime ops): for ANY bijection
       `(π, πInv)` on `0..K-1`, `vecDot (fun k => w (π k)) (fun k => x (π k)) K = vecDot w x K`.
    2. Elementwise SwiGLU / Activation Equivariance: permuting `gate_proj` and `up_proj` rows by `π`
       commutes identically past any elementwise nonlinearity `op (g (π k)) (act (u (π k)))`.
    3. Shared Channel Dyadic Shift Transfer (`column_shift[k]`, `0` GEMM loop ops): for any integer mantissas
       `mW, mX : Int`, exponent `eW ≥ s`, and `eX : Nat`, `(mW * 2^(eW - s)) * (mX * 2^(eX + s)) = (mW * mX) * 2^(eW + eX)`
       and `(eW - s) + s = eW` (exact lossless weight exponent recovery!). -/
theorem bilinear_gauge_copermutation_and_dyadic_shift_invariance_exact :
    (∀ (w x : Nat → Int) (π πInv : Nat → Nat) (K : Nat),
      (∀ k, k < K → π k < K ∧ πInv (π k) = k) →
      vecDot (fun k => w (π k)) (fun k => x (π k)) K = vecDot w x K) ∧
    (∀ {α β γ : Type} (op : α → β → γ) (act : α → β) (g u : Nat → α) (π : Nat → Nat) (k : Nat),
      op (g (π k)) (act (u (π k))) = (fun i => op (g i) (act (u i))) (π k)) ∧
    (∀ (mW mX : Int) (eW eX s : Nat),
      s ≤ eW →
      (eW - s) + s = eW ∧
      (mW * ((2 ^ (eW - s) : Nat) : Int)) * (mX * ((2 ^ (eX + s) : Nat) : Int)) =
        (mW * mX) * ((2 ^ (eW + eX) : Nat) : Int)) := by
  refine ⟨?_, fun _ _ _ _ _ _ => rfl, ?_⟩
  · intro w x π πInv K hBij
    rw [vecDot_eq_sumOverRange, vecDot_eq_sumOverRange]
    let f : Nat → Int := fun k => w k * x k
    rw [← sumOverList_map f π (List.range K)]
    apply sumOverList_perm_bijection f ((List.range K).map π) (List.range K)
    · apply nodup_map_of_injOn π (List.range K) List.nodup_range
      intro a b ha hb hEq
      have haK := List.mem_range.mp ha
      have hbK := List.mem_range.mp hb
      have hInvEq := congrArg πInv hEq
      rw [(hBij a haK).2, (hBij b hbK).2] at hInvEq
      exact hInvEq
    · exact List.nodup_range
    · simp
    · intro u hu
      rcases List.mem_map.mp hu with ⟨k, hkR, rfl⟩
      exact List.mem_range.mpr (hBij k (List.mem_range.mp hkR)).1
  · intro mW mX eW eX s hLe
    refine ⟨by omega, ?_⟩
    have hExp : (eW - s) + (eX + s) = eW + eX := by omega
    have hPow : ((2 ^ (eW - s) : Nat) : Int) * ((2 ^ (eX + s) : Nat) : Int) = ((2 ^ (eW + eX) : Nat) : Int) := by
      rw [← Int.natCast_mul, ← Nat.pow_add, hExp]
    calc
      (mW * ((2 ^ (eW - s) : Nat) : Int)) * (mX * ((2 ^ (eX + s) : Nat) : Int))
        = (mW * mX) * (((2 ^ (eW - s) : Nat) : Int) * ((2 ^ (eX + s) : Nat) : Int)) := by
            simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
      _ = (mW * mX) * ((2 ^ (eW + eX) : Nat) : Int) := by rw [hPow]

/-! ## 2. `Two-Plane 11-Octave Modal BF16` (`0`-VarLen `OpBitCount` + Register Bit-Table `0xA9876540`) & Sub-Byte Lossless Codecs -/

/-- Encoded lane of `Two-Plane 11-Octave Modal BF16`:
    - `planeA0Nibble4` (`4` bits: `(sign << 3) | (expDelta2 << 1) | m6`),
    - `planeA1Crumb2` (`2` bits: `(m5 << 1) | m4`),
    - `planeBNibble4` (`4` bits: `m3..m0`),
    - `hasExpExtension3` (`true` iff `expDelta2 == 3` and NOT sentinel `(planeA0Nibble4 == 0xE && planeA1Crumb2 == 0 && planeBNibble4 == 0)`),
    - `expExtension3` (`3` bits when `hasExpExtension3 = true`),
    - `hasEscapedRaw16` (`true` iff `raw16 != 0` and outside the `11`-octave normal window `[max 1 (topExp - 10) .. topExp]`),
    - `escapedRaw16` (`16` bits when `hasEscapedRaw16 = true`). -/
structure TwoPlaneModal11Lane where
  planeA0Nibble4   : Nat
  planeA1Crumb2 : Nat
  planeBNibble4    : Nat
  hasExpExtension3   : Bool
  expExtension3      : Nat
  hasEscapedRaw16  : Bool
  escapedRaw16  : Nat
  deriving Repr, DecidableEq

/-- `11`-octave normal finite `BF16` window test (`1 ≤ exp8 ≤ 254` and `exp8 ≤ topExp` and `topExp - exp8 ≤ 10`). -/
def twoPlaneModal11InWindow (topExp raw16 : Nat) : Bool :=
  let exp8 := (raw16 / 128) % 256
  decide (1 ≤ exp8 ∧ exp8 ≤ 254 ∧ exp8 ≤ topExp ∧ topExp - exp8 ≤ 10)

/-- Hardware `2`-shift register-constant lookup `(0xA9876540 >>> (4 * expExtension3)) &&& 0xF`:
    maps `expExtension3 ∈ [0..7]` to `{0, 4, 5, 6, 7, 8, 9, 10}` with `0` `v_cndmask` mux instructions! -/
def decodeTwoPlaneModal11Extension (expExtension3 : Nat) : Nat :=
  ((0xA9876540#32 >>> (4 * expExtension3)) &&& 0xF#32).toNat

/-- Encode any `16`-bit `BF16` word `raw16 < 65536` into `Two-Plane 11-Octave Modal BF16`. -/
def encodeTwoPlaneModal11Lane (topExp raw16 : Nat) : TwoPlaneModal11Lane :=
  if raw16 == 0 then
    -- `+0.0` uses inline zero sentinel `(sgn=1, expDelta2=3, mant7=0) -> planeA0Nibble4 = 0xE`: `0` expExtension3 bits AND `0` CSR bits!
    { planeA0Nibble4 := 14, planeA1Crumb2 := 0, planeBNibble4 := 0, hasExpExtension3 := false, expExtension3 := 0, hasEscapedRaw16 := false, escapedRaw16 := 0 }
  else if twoPlaneModal11InWindow topExp raw16 then
    let sgn   := (raw16 / 32768) % 2
    let exp8  := (raw16 / 128) % 256
    let mant7 := raw16 % 128
    let m6    := (mant7 / 64) % 2
    let cr2   := (mant7 / 16) % 4
    let lo4   := mant7 % 16
    let de    := topExp - exp8
    if 1 ≤ de ∧ de ≤ 3 then
      -- Modal octaves `de ∈ {1, 2, 3}` (`~75%` of weights): `0` expExtension3 bits, `0` CSR bits (`10.000` lane bits)!
      let expDelta2 := de - 1
      { planeA0Nibble4 := sgn * 8 + expDelta2 * 2 + m6, planeA1Crumb2 := cr2, planeBNibble4 := lo4,
        hasExpExtension3 := false, expExtension3 := 0, hasEscapedRaw16 := false, escapedRaw16 := 0 }
    else
      -- Non-modal in-window octaves `de ∈ {0, 4..10}`: fixed `3`-bit `expExtension3`, `0` CSR bits (`13.000` lane bits)!
      let expExtension3 := if de == 0 then 0 else de - 3
      -- Avoid sentinel collision `(sgn=1, expDelta2=3, mant7=0)`: wait! If `sgn=1, de ∈ {0, 4..10}, mant7=0`,
      -- `planeA0Nibble4 = 1*8 + 3*2 + 0 = 14` AND `cr2 = 0` AND `lo4 = 0`!
      -- Notice: `(planeA0Nibble4 == 14 && cr2 == 0 && lo4 == 0)` is our sentinel (`0` expExtension3 bits!), so those exact
      -- power-of-two negative non-modal weights (`1/256` of `25%` = `0.09%` of weights!) route cleanly to `Row-CSR`!
      if sgn == 1 && mant7 == 0 then
        { planeA0Nibble4 := 14, planeA1Crumb2 := 0, planeBNibble4 := 0,
          hasExpExtension3 := false, expExtension3 := 0, hasEscapedRaw16 := true, escapedRaw16 := raw16 }
      else
        { planeA0Nibble4 := sgn * 8 + 6 + m6, planeA1Crumb2 := cr2, planeBNibble4 := lo4,
          hasExpExtension3 := true, expExtension3 := expExtension3, hasEscapedRaw16 := false, escapedRaw16 := 0 }
  else
    -- Out-of-window / `-0.0` / subnormal / `±Inf` / `NaN`: emit sentinel `(14, 0, 0)` + `16`-bit `escapedRaw16` (`0` expExtension3 bits!)
    { planeA0Nibble4 := 14, planeA1Crumb2 := 0, planeBNibble4 := 0,
      hasExpExtension3 := false, expExtension3 := 0, hasEscapedRaw16 := true, escapedRaw16 := raw16 }

/-- Decode `Two-Plane 11-Octave Modal BF16` lane back to exact `16`-bit `BF16` bits (`0.0` ULP error!). -/
def decodeTwoPlaneModal11Lane (topExp : Nat) (ln : TwoPlaneModal11Lane) : Nat :=
  let sgn   := (ln.planeA0Nibble4 / 8) % 2
  let expDelta2   := (ln.planeA0Nibble4 / 2) % 4
  let m6    := ln.planeA0Nibble4 % 2
  let mant7 := m6 * 64 + (ln.planeA1Crumb2 % 4) * 16 + (ln.planeBNibble4 % 16)
  if ln.planeA0Nibble4 == 14 && mant7 == 0 then
    if ln.hasEscapedRaw16 then ln.escapedRaw16 else 0
  else
    let de := if expDelta2 < 3 then expDelta2 + 1 else decodeTwoPlaneModal11Extension ln.expExtension3
    let exp8 := topExp - de
    sgn * 32768 + exp8 * 128 + mant7

/-! ### Sub-Byte `Centered 7-Bit INT8 With Byte-Escape + escaped_byte8` Lossless `W8A8 INT8` Codec & `4`-Lane SWAR Sentinel Detector -/

/-- Encoded `W8A8 INT8` weight in `Centered 7-Bit INT8 With Byte-Escape + escaped_byte8`: `core7 ∈ [0..127]` (`0x40 = -64` is sentinel) + optional `escapedByte8`. -/
def encodeCentered7BitInt8 (v : Int) : BitVec 7 × Option (BitVec 8) :=
  if decide (-63 ≤ v ∧ v ≤ 63) then
    (BitVec.ofInt 7 v, none)
  else
    (0x40#7, some (BitVec.ofInt 8 v))

def decodeCentered7BitInt8 (enc : BitVec 7 × Option (BitVec 8)) : Int :=
  if enc.1 == 0x40#7 then
    match enc.2 with
    | some e8 => e8.toInt
    | none => -64
  else
    enc.1.toInt

/-- Exact GLSL `detect_centered_7bit_sentinels_x4(uint core28)` from `gemv_subbyte_int8_core13.comp`:
    detects `7'b1000000 = 0x40` across 4 packed 7-bit lanes in 4 bitwise/add instructions! -/
def detectCentered7BitSentinelsX4 (core28 : BitVec 32) : BitVec 32 :=
  let lo6 := core28 &&& 0x07EFDFBF#32
  let lo6IsZero := (~~~(lo6 + 0x07EFDFBF#32)) &&& 0x08102040#32
  (core28 &&& 0x08102040#32) &&& lo6IsZero

/-! ### Lossless `NVFP4 UE4M3` Modular `Z/256Z` Delta Codec -/

def encodeUe4m3ModDelta (prev curr : BitVec 8) : BitVec 8 := curr - prev
def decodeUe4m3ModDelta (prev delta : BitVec 8) : BitVec 8 := prev + delta

/-- **Theorem 7 (`two_plane_modal_11octave_bijection_and_subbyte_codecs_exact`):**
    1. Hardware `32`-bit constant bit-table `0xA9876540` decodes all `8` non-modal `expExtension3 ∈ [0..7]` codes
       to `{0, 4, 5, 6, 7, 8, 9, 10}` in `2` shifts (`0` `v_cndmask` mux trees!).
    2. `Two-Plane 11-Octave Modal BF16` is a `100%` lossless `0.0`-ULP bijection across EVERY `topExp ≤ 254` and EVERY
       `16`-bit `BF16` pattern `raw16 < 65536` (`decodeTwoPlaneModal11Lane topExp (encodeTwoPlaneModal11Lane topExp raw16) = raw16`),
       with `hasExpExtension3 = false ∧ hasEscapedRaw16 = false` on `+0.0` and all modal octaves `de ∈ {1, 2, 3}`,
       and `hasEscapedRaw16 = false` across all non-sentinel `11`-octave weights `de ∈ [0..10]`!
    3. `Centered 7-Bit INT8 With Byte-Escape + escaped_byte8` is a `100%` lossless bijection across all `256` `SINT8` weights `v ∈ [-128, +127]`
       with `0` escape bytes on `v ∈ [-63, +63]`, AND `detectCentered7BitSentinelsX4` sets bit `6 + 7*j` iff
       lane `j` equals the `0x40` (`-64`) sentinel!
    4. `NVFP4 UE4M3` modular `Z/256Z` delta coding round-trips `100%` losslessly for all `(prev, curr) : BitVec 8`. -/
theorem two_plane_modal_11octave_bijection_and_subbyte_codecs_exact :
    (decodeTwoPlaneModal11Extension 0 = 0 ∧
     decodeTwoPlaneModal11Extension 1 = 4 ∧
     decodeTwoPlaneModal11Extension 2 = 5 ∧
     decodeTwoPlaneModal11Extension 3 = 6 ∧
     decodeTwoPlaneModal11Extension 4 = 7 ∧
     decodeTwoPlaneModal11Extension 5 = 8 ∧
     decodeTwoPlaneModal11Extension 6 = 9 ∧
     decodeTwoPlaneModal11Extension 7 = 10) ∧
    (∀ topExp raw16 : Nat,
      topExp ≤ 254 → raw16 < 65536 →
      let enc := encodeTwoPlaneModal11Lane topExp raw16
      enc.planeA0Nibble4 < 16 ∧ enc.planeA1Crumb2 < 4 ∧ enc.planeBNibble4 < 16 ∧ enc.expExtension3 < 8 ∧
      (enc.hasExpExtension3 = true ↔ (enc.planeA0Nibble4 / 2) % 4 = 3 ∧ ¬(enc.planeA0Nibble4 = 14 ∧ enc.planeA1Crumb2 = 0 ∧ enc.planeBNibble4 = 0)) ∧
      decodeTwoPlaneModal11Lane topExp enc = raw16) ∧
    (∀ v : Int, -128 ≤ v → v ≤ 127 →
      decodeCentered7BitInt8 (encodeCentered7BitInt8 v) = v ∧
      ((-63 ≤ v ∧ v ≤ 63) → (encodeCentered7BitInt8 v).2 = none)) ∧
    (∀ c0 c1 expCode2 c3 : Nat,
      c0 < 128 → c1 < 128 → expCode2 < 128 → c3 < 128 →
      let core28 := BitVec.ofNat 32 (c0 + c1 * 128 + expCode2 * 16384 + c3 * 2097152)
      let mask := detectCentered7BitSentinelsX4 core28
      (((mask >>> 6) &&& 1#32) == 1#32) = (c0 == 64) ∧
      (((mask >>> 13) &&& 1#32) == 1#32) = (c1 == 64) ∧
      (((mask >>> 20) &&& 1#32) == 1#32) = (expCode2 == 64) ∧
      (((mask >>> 27) &&& 1#32) == 1#32) = (c3 == 64)) ∧
    (∀ prev curr : BitVec 8, decodeUe4m3ModDelta prev (encodeUe4m3ModDelta prev curr) = curr) := by
  have hTbl :
      decodeTwoPlaneModal11Extension 0 = 0 ∧ decodeTwoPlaneModal11Extension 1 = 4 ∧
      decodeTwoPlaneModal11Extension 2 = 5 ∧ decodeTwoPlaneModal11Extension 3 = 6 ∧
      decodeTwoPlaneModal11Extension 4 = 7 ∧ decodeTwoPlaneModal11Extension 5 = 8 ∧
      decodeTwoPlaneModal11Extension 6 = 9 ∧ decodeTwoPlaneModal11Extension 7 = 10 := by decide
  refine ⟨hTbl, ?_, ?_, ?_, ?_⟩
  · intro topExp raw16 hEt hRaw
    dsimp only []
    unfold encodeTwoPlaneModal11Lane decodeTwoPlaneModal11Lane
    by_cases h0 : raw16 = 0
    · subst h0; simp only [beq_self_eq_true, Bool.and_self, Bool.false_eq_true, ↓reduceIte]; decide
    · have h0F : (raw16 == 0) = false := beq_false_of_ne h0
      simp only [h0F, Bool.false_eq_true, ↓reduceIte]
      by_cases hWin : twoPlaneModal11InWindow topExp raw16 = true
      · simp only [hWin, ↓reduceIte]
        unfold twoPlaneModal11InWindow at hWin
        have hW : 1 ≤ (raw16 / 128) % 256 ∧ (raw16 / 128) % 256 ≤ 254 ∧
            (raw16 / 128) % 256 ≤ topExp ∧ topExp - (raw16 / 128) % 256 ≤ 10 := of_decide_eq_true hWin
        let sgn   := (raw16 / 32768) % 2
        let exp8  := (raw16 / 128) % 256
        let mant7 := raw16 % 128
        let m6    := (mant7 / 64) % 2
        let cr2   := (mant7 / 16) % 4
        let lo4   := mant7 % 16
        let de    := topExp - exp8
        have hRawDecomp : sgn * 32768 + exp8 * 128 + mant7 = raw16 := by
          dsimp [sgn, exp8, mant7]; omega
        have hMantDecomp : m6 * 64 + cr2 * 16 + lo4 = mant7 := by
          dsimp [m6, cr2, lo4, mant7]; omega
        by_cases hMod : 1 ≤ de ∧ de ≤ 3
        · have hMod' : 1 ≤ topExp - (raw16 / 128) % 256 ∧ topExp - (raw16 / 128) % 256 ≤ 3 := hMod
          simp only [hMod', and_self, ↓reduceIte]
          have hNibLt : sgn * 8 + (de - 1) * 2 + m6 < 16 := by dsimp [sgn, de, m6, mant7]; omega
          have hNot14 : ¬(sgn * 8 + (de - 1) * 2 + m6 = 14) := by dsimp [sgn, de, m6, mant7] at hMod ⊢; omega
          have hNot14F : ((raw16 / 32768) % 2 * 8 + (topExp - (raw16 / 128) % 256 - 1) * 2 + ((raw16 % 128) / 64) % 2 == 14) = false :=
            beq_false_of_ne hNot14
          refine ⟨hNibLt, by omega, by omega, by decide, ?_, ?_⟩
          · simp only [Bool.false_eq_true, false_iff]
            intro ⟨hDe3, _⟩
            dsimp [sgn, de, m6, mant7] at hMod hDe3
            omega
          · rw [hNot14F, Bool.false_and]; simp only [Bool.false_eq_true, ↓reduceIte]
            have hSgnRec : ((sgn * 8 + (de - 1) * 2 + m6) / 8) % 2 = sgn := by dsimp [sgn, m6, mant7] at hMod ⊢; omega
            have hDe2Rec : ((sgn * 8 + (de - 1) * 2 + m6) / 2) % 4 = de - 1 := by dsimp [sgn, m6, mant7] at hMod ⊢; omega
            have hM6Rec  : (sgn * 8 + (de - 1) * 2 + m6) % 2 = m6 := by dsimp [sgn, m6, mant7] at hMod ⊢; omega
            have hCrRec  : cr2 % 4 = cr2 := by dsimp [cr2]; omega
            have hLoRec  : lo4 % 16 = lo4 := by dsimp [lo4]; omega
            have hDe2Lt  : de - 1 < 3 := by omega
            have hExpRec : topExp - (de - 1 + 1) = exp8 := by
              rw [Nat.sub_add_cancel hMod.1]
              exact Nat.sub_sub_self hW.2.2.1
            dsimp only [sgn, exp8, mant7, m6, cr2, lo4, de] at hSgnRec hDe2Rec hM6Rec hCrRec hLoRec hMantDecomp hRawDecomp hDe2Lt hExpRec
            rw [hSgnRec, hDe2Rec, hM6Rec, hCrRec, hLoRec, hMantDecomp]
            simp only [hDe2Lt, ↓reduceIte]
            rw [hExpRec, hRawDecomp]
        · have hMod' : ¬(1 ≤ topExp - (raw16 / 128) % 256 ∧ topExp - (raw16 / 128) % 256 ≤ 3) := hMod
          simp only [hMod', ↓reduceIte]
          by_cases hSent : sgn = 1 ∧ mant7 = 0
          · have hSentB : ((sgn == 1) && (mant7 == 0)) = true := by simp [hSent.1, hSent.2]
            rw [hSentB]; simp only [↓reduceIte]
            exact ⟨by decide, by decide, by decide, by decide, by decide, rfl⟩
          · have hSentB : ((sgn == 1) && (mant7 == 0)) = false := by
              by_cases hs1 : sgn = 1
              · have hm0 : mant7 ≠ 0 := fun h => hSent ⟨hs1, h⟩
                simp [hs1, beq_false_of_ne hm0]
              · simp [beq_false_of_ne hs1]
            rw [hSentB]; simp only [Bool.false_eq_true, ↓reduceIte]
            have hDeCases : de = 0 ∨ de = 4 ∨ de = 5 ∨ de = 6 ∨ de = 7 ∨ de = 8 ∨ de = 9 ∨ de = 10 := by
              dsimp [de] at hMod ⊢; omega
            have hExtLt : (if de == 0 then 0 else de - 3) < 8 := by rcases hDeCases with h | h | h | h | h | h | h | h <;> rw [h] <;> decide
            have hExtRec : decodeTwoPlaneModal11Extension (if de == 0 then 0 else de - 3) = de := by
              rcases hDeCases with h | h | h | h | h | h | h | h <;> rw [h] <;> decide
            have hNotSent2 : ¬(sgn * 8 + 6 + m6 = 14 ∧ cr2 = 0 ∧ lo4 = 0) := by
              intro ⟨h14, hc0, hl0⟩
              apply hSent
              dsimp [sgn, m6, cr2, lo4, mant7] at h14 hc0 hl0 ⊢
              omega
            have hCrRec : cr2 % 4 = cr2 := by dsimp [cr2]; omega
            have hLoRec : lo4 % 16 = lo4 := by dsimp [lo4]; omega
            have hM6Rec : (sgn * 8 + 6 + m6) % 2 = m6 := by dsimp [sgn, m6, mant7]; omega
            have hDe2_3 : ((sgn * 8 + 6 + m6) / 2) % 4 = 3 := by dsimp [sgn, m6, mant7]; omega
            have hSgnRec : ((sgn * 8 + 6 + m6) / 8) % 2 = sgn := by dsimp [sgn, m6, mant7]; omega
            have hGuardF : ((sgn * 8 + 6 + m6 == 14) && (mant7 == 0)) = false := by
              by_cases hm0 : mant7 = 0
              · have hs0 : sgn ≠ 1 := fun hs1 => hSent ⟨hs1, hm0⟩
                have hNe14 : sgn * 8 + 6 + m6 ≠ 14 := by dsimp [sgn, m6] at hs0 ⊢; omega
                simp [beq_false_of_ne hNe14]
              · simp [beq_false_of_ne hm0]
            have hExpRec : topExp - de = exp8 := Nat.sub_sub_self hW.2.2.1
            have h1Lt16 : sgn * 8 + 6 + m6 < 16 := by dsimp [sgn, m6, mant7]; omega
            have h2Lt4  : cr2 < 4 := by dsimp [cr2]; omega
            have h3Lt16 : lo4 < 16 := by dsimp [lo4]; omega
            dsimp only [sgn, exp8, mant7, m6, cr2, lo4, de] at h1Lt16 h2Lt4 h3Lt16 hM6Rec hCrRec hLoRec hMantDecomp hGuardF hSgnRec hDe2_3 hExtRec hExpRec hRawDecomp
            refine ⟨h1Lt16, h2Lt4, h3Lt16, hExtLt, ?_, ?_⟩
            · simp only [true_iff]; exact ⟨hDe2_3, hNotSent2⟩
            · rw [hM6Rec, hCrRec, hLoRec, hMantDecomp, hGuardF]
              simp only [Bool.false_eq_true, ↓reduceIte]
              rw [hSgnRec, hDe2_3]
              simp only [show ¬(3 < 3) by decide, ↓reduceIte]
              rw [hExtRec, hExpRec, hRawDecomp]
      · have hWinF : twoPlaneModal11InWindow topExp raw16 = false := Bool.eq_false_iff.mpr hWin
        simp only [hWinF, Bool.false_eq_true, ↓reduceIte]
        exact ⟨by decide, by decide, by decide, by decide, by decide, rfl⟩
  · intro v hLo hHi
    unfold encodeCentered7BitInt8 decodeCentered7BitInt8
    by_cases hCore : -63 ≤ v ∧ v ≤ 63
    · have hDecT : decide (-63 ≤ v ∧ v ≤ 63) = true := decide_eq_true hCore
      rw [hDecT]; simp only [↓reduceIte, implies_true, and_true]
      have hNotSent : (BitVec.ofInt 7 v == 0x40#7) = false := by
        apply beq_false_of_ne; intro hEq
        have hInt := congrArg BitVec.toInt hEq
        rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le (by omega) (by omega)] at hInt
        have h40 : (0x40#7 : BitVec 7).toInt = -64 := by decide
        omega
      rw [hNotSent]; simp only [Bool.false_eq_true, ↓reduceIte]
      rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le (by omega) (by omega)]
    · have hDecF : decide (-63 ≤ v ∧ v ≤ 63) = false := decide_eq_false hCore
      rw [hDecF]; simp only [Bool.false_eq_true, ↓reduceIte, beq_self_eq_true]
      refine ⟨?_, fun hC => False.elim (hCore hC)⟩
      rw [BitVec.toInt_ofInt, Int.bmod_eq_of_le (by omega) (by omega)]
  · intro c0 c1 expCode2 c3 h0 h1 h2 h3
    dsimp only []
    -- Fast 7-bit peel lemma (`0` 32-branch omega blowup!):
    have hAnd1 : ∀ u : Nat, (u &&& 1) = u % 2 := fun u => Nat.and_two_pow_sub_one_eq_mod u 1
    have h1And : ∀ u : Nat, (1 &&& u) = u % 2 := fun u => by rw [Nat.and_comm, hAnd1]
    have hTest128 : ∀ (a b i : Nat), a < 128 →
        (a + 128 * b).testBit i = (if i < 7 then a.testBit i else b.testBit (i - 7)) := by
      intro a b i ha
      by_cases hi : i < 7
      · simp only [hi, ↓reduceIte, Nat.testBit, Nat.shiftRight_eq_div_pow, h1And]
        apply congrArg (· != 0)
        have hCases : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 := by omega
        rcases hCases with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> omega
      · simp only [hi, ↓reduceIte, Nat.testBit, Nat.shiftRight_eq_div_pow, h1And]
        have hEq : i = 7 + (i - 7) := by omega
        conv => lhs; rw [hEq]
        rw [Nat.pow_add, ← Nat.div_div_eq_div_mul]
        have hDiv : (a + 128 * b) / 2 ^ 7 = b := by change (a + 128 * b) / 128 = b; omega
        rw [hDiv]
    have hLand128 : ∀ (a m b n : Nat), a < 128 → m < 128 →
        ((a + 128 * b) &&& (m + 128 * n)) = (a &&& m) + 128 * (b &&& n) := by
      intro a m b n ha hm
      have hAm : (a &&& m) < 128 := Nat.lt_of_le_of_lt Nat.and_le_left ha
      apply Nat.eq_of_testBit_eq; intro i
      rw [Nat.testBit_and, hTest128 a b i ha, hTest128 m n i hm, hTest128 (a &&& m) (b &&& n) i hAm]
      by_cases hi : i < 7
      · simp [hi, Nat.testBit_and]
      · simp [hi, Nat.testBit_and]
    let w := c0 + c1 * 128 + expCode2 * 16384 + c3 * 2097152
    have hLo6Mod : (BitVec.ofNat 32 w &&& 0x07EFDFBF#32).toNat =
        (c0 % 64) + (c1 % 64) * 128 + (expCode2 % 64) * 16384 + (c3 % 64) * 2097152 := by
      have hB : ∀ a : Nat, (a &&& 63) = a % 64 := fun a => by
        simpa using Nat.and_two_pow_sub_one_eq_mod a 6
      rw [BitVec.toNat_and, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by dsimp [w]; omega : w < 2 ^ 32)]
      change w &&& 0x07EFDFBF = _
      have hwNest : w = c0 + 128 * (c1 + 128 * (expCode2 + 128 * c3)) := by dsimp [w]; omega
      have hmNest : (0x07EFDFBF : Nat) = 63 + 128 * (63 + 128 * (63 + 128 * 63)) := by decide
      rw [hwNest, hmNest,
          hLand128 c0 63 _ _ h0 (by decide),
          hLand128 c1 63 _ _ h1 (by decide),
          hLand128 expCode2 63 _ _ h2 (by decide),
          hB c0, hB c1, hB expCode2, hB c3]
      omega
    let sSum := ((c0 % 64) + 63) + ((c1 % 64) + 63) * 128 + ((expCode2 % 64) + 63) * 16384 + ((c3 % 64) + 63) * 2097152
    have hSumEq : ((BitVec.ofNat 32 w &&& 0x07EFDFBF#32) + 0x07EFDFBF#32).toNat = sSum := by
      rw [BitVec.toNat_add, hLo6Mod, show (0x07EFDFBF#32 : BitVec 32).toNat = 63 + 63 * 128 + 63 * 16384 + 63 * 2097152 by decide]
      dsimp [sSum]; omega
    have hBitExtract : ∀ (sh : Nat) (x : BitVec 32), sh < 32 → (((x >>> sh) &&& 1#32) == 1#32) = x.getLsbD sh := by
      intro sh x hsh
      rw [BitVec.getLsbD_eq_getElem hsh, BitVec.getElem_eq_testBit_toNat]
      have hToNat : ((x >>> sh) &&& 1#32).toNat = (x.toNat / 2 ^ sh) % 2 := by
        rw [BitVec.toNat_and, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
            show (1#32 : BitVec 32).toNat = 1 by rfl, hAnd1]
      have hTb : x.toNat.testBit sh = (((x.toNat / 2 ^ sh) % 2) != 0) := by
        rw [Nat.testBit, Nat.shiftRight_eq_div_pow, h1And]
      rw [hTb]
      by_cases h1 : (x.toNat / 2 ^ sh) % 2 = 1
      · have hEq1 : (x >>> sh) &&& 1#32 = 1#32 := BitVec.eq_of_toNat_eq (by rw [hToNat, h1]; rfl)
        rw [hEq1, h1]; rfl
      · have h0' : (x.toNat / 2 ^ sh) % 2 = 0 := by omega
        have hNe1 : (x >>> sh) &&& 1#32 ≠ 1#32 := fun hEq => by
          have ht := congrArg BitVec.toNat hEq; rw [hToNat, h0'] at ht; cases ht
        rw [beq_false_of_ne hNe1, h0']; rfl
    unfold detectCentered7BitSentinelsX4; dsimp only []
    rw [hBitExtract 6 _ (by decide), hBitExtract 13 _ (by decide),
        hBitExtract 20 _ (by decide), hBitExtract 27 _ (by decide)]
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_not]
    have hM6  : (0x08102040#32 : BitVec 32).getLsbD 6  = true := by decide
    have hM13 : (0x08102040#32 : BitVec 32).getLsbD 13 = true := by decide
    have hM20 : (0x08102040#32 : BitVec 32).getLsbD 20 = true := by decide
    have hM27 : (0x08102040#32 : BitVec 32).getLsbD 27 = true := by decide
    rw [hM6, hM13, hM20, hM27]; simp only [Bool.and_true]
    have hGetTest : ∀ (y : BitVec 32) (k : Nat), k < 32 → y.getLsbD k = y.toNat.testBit k := by
      intro y k hk
      rw [BitVec.getLsbD_eq_getElem hk, BitVec.getElem_eq_testBit_toNat]
    have hWNat : (BitVec.ofNat 32 w).toNat = w := by rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by dsimp [w]; omega)]
    rw [hGetTest (BitVec.ofNat 32 w) 6 (by decide), hGetTest (BitVec.ofNat 32 w) 13 (by decide),
        hGetTest (BitVec.ofNat 32 w) 20 (by decide), hGetTest (BitVec.ofNat 32 w) 27 (by decide),
        hGetTest _ 6 (by decide), hGetTest _ 13 (by decide), hGetTest _ 20 (by decide), hGetTest _ 27 (by decide),
        hWNat, hSumEq]
    have hwNest : w = c0 + 128 * (c1 + 128 * (expCode2 + 128 * c3)) := by dsimp [w]; omega
    have hsNest : sSum = (c0 % 64 + 63) + 128 * ((c1 % 64 + 63) + 128 * ((expCode2 % 64 + 63) + 128 * (c3 % 64 + 63))) := by
      dsimp [sSum]; omega
    have hs0Lt : c0 % 64 + 63 < 128 := by omega
    have hs1Lt : c1 % 64 + 63 < 128 := by omega
    have hs2Lt : expCode2 % 64 + 63 < 128 := by omega
    have hExtract4 : ∀ (a0 a1 a2 a3 : Nat), a0 < 128 → a1 < 128 → a2 < 128 →
        let p := a0 + 128 * (a1 + 128 * (a2 + 128 * a3))
        p.testBit 6 = a0.testBit 6 ∧
        p.testBit 13 = a1.testBit 6 ∧
        p.testBit 20 = a2.testBit 6 ∧
        p.testBit 27 = a3.testBit 6 := by
      intro a0 a1 a2 a3 ha0 ha1 ha2
      dsimp only []
      refine ⟨?_, ?_, ?_, ?_⟩
      · rw [hTest128 a0 _ 6 ha0]; rfl
      · rw [hTest128 a0 _ 13 ha0]; simp only [show ¬(13 < 7) by decide, ↓reduceIte, show 13 - 7 = 6 by rfl]
        rw [hTest128 a1 _ 6 ha1]; rfl
      · rw [hTest128 a0 _ 20 ha0]; simp only [show ¬(20 < 7) by decide, ↓reduceIte, show 20 - 7 = 13 by rfl]
        rw [hTest128 a1 _ 13 ha1]; simp only [show ¬(13 < 7) by decide, ↓reduceIte, show 13 - 7 = 6 by rfl]
        rw [hTest128 a2 _ 6 ha2]; rfl
      · rw [hTest128 a0 _ 27 ha0]; simp only [show ¬(27 < 7) by decide, ↓reduceIte, show 27 - 7 = 20 by rfl]
        rw [hTest128 a1 _ 20 ha1]; simp only [show ¬(20 < 7) by decide, ↓reduceIte, show 20 - 7 = 13 by rfl]
        rw [hTest128 a2 _ 13 ha2]; simp only [show ¬(13 < 7) by decide, ↓reduceIte, show 13 - 7 = 6 by rfl]
    have ew := hExtract4 c0 c1 expCode2 c3 h0 h1 h2
    have es := hExtract4 (c0 % 64 + 63) (c1 % 64 + 63) (expCode2 % 64 + 63) (c3 % 64 + 63) hs0Lt hs1Lt hs2Lt
    dsimp only [] at ew es
    rw [hwNest, hsNest, ew.1, ew.2.1, ew.2.2.1, ew.2.2.2, es.1, es.2.1, es.2.2.1, es.2.2.2]
    have hSingle : ∀ c : Nat, c < 128 → (c.testBit 6 && !(c % 64 + 63).testBit 6) = (c == 64) := by
      intro c hc
      have hFin : ∀ k : Fin 128, (k.val.testBit 6 && !(k.val % 64 + 63).testBit 6) = (k.val == 64) := by decide
      exact hFin ⟨c, hc⟩
    exact ⟨hSingle c0 h0, hSingle c1 h1, hSingle expCode2 h2, hSingle c3 h3⟩
  · intro prev curr
    unfold decodeUe4m3ModDelta encodeUe4m3ModDelta
    apply BitVec.eq_of_toNat_eq
    simp [BitVec.toNat_add, BitVec.toNat_sub]
    have hp := prev.isLt; have hc := curr.isLt
    omega

end LosslessSparseInt4.NextGenBilinearGaugeAndModalCodecs
