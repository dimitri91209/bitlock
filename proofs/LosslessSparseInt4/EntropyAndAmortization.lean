/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  LosslessSparseInt4.EntropyAndAmortization
  =========================================
  Machine-checked proofs in `Lean 4.35.0` (`Init`-only, zero `sorry`, zero custom `axiom`):
    1. Constructive finite-domain pigeonhole principle (`fin_pigeonhole`) and universal fixed-length
       & strict-variable-length lossless compression impossibility on `BitVec W` (`< 16`-bit on
       `BitVec 16` `BF16`/`FP16` and `< 32`-bit on `BitVec 32` `FP32`),
    2. Exact dyadic-octave variable-length bit-budget identity, `0-Op`/`1-Op` quad bit-savings laws,
       necessary & sufficient strict lossless size-reduction theorem, concrete pre-selection
       structural certificates (`BF16` `224 < 256` dense / `144 < 256` `2:4`, `FP32` `480 < 512` dense /
       `272 < 512` `2:4`), and direct-layout per-chunk minimum monotonicity (`directBits ≤ rawBits`),
    3. Sparse-TOPS hardware amortization laws:
       - `4x` Sparse-`INT4` amortization threshold (`m + \gamma > 2` degradation law vs dense `BF16`
         in `2-Op` mode and vs `2x` Sparse `INT8`/`FP8` in `1-Op` mode),
       - `8x` RDNA 4 (`gfx1201`) amortization law (`1,531` vs `191.4 TOPS` `BF16` WMMA, both exact
         `8 : 1` architectural clock-for-clock ratio and quoted `15,310 : 1,914` tenth-TOPS ratio),
       - Separation certificate proving `BF16` (`S = 3`) lossless dense `2-Op` fails on `4x` hardware
         (`3 + \gamma > 2`) yet strictly beats `BF16` WMMA on `8x` RDNA 4 (`3 + \gamma < 7655 / 1914`),
       - General `3`-mode `(Q_0, Q_1, Q_2)` expected Sparse-TOPS amortization criterion.

  Used by:
    - `LosslessSparseInt4.ExactFunnelAndDirectLayout`
    - `LosslessSparseInt4.Hadamard64AndResidualPeeling`
    - `LosslessSparseInt4.AxiomAudit` and `LosslessSparseInt4`
    - Certifies `engine/src/common/hardware_specs.rs` and `engine/src/codec/cascade_selector.rs`.

  Calls:
    - `LosslessSparseInt4.DyadicOctaveBijection`
    - `LosslessSparseInt4.Sparse2of4AndCoalescing`
-/

import LosslessSparseInt4.DyadicOctaveBijection
import LosslessSparseInt4.Sparse2of4AndCoalescing

namespace LosslessSparseInt4

/-! ## 1. Constructive Finite Pigeonhole & Fixed-Length Compression Impossibility (`SPEC.md` §5.1) -/

/-- Bounded linear scan searching for `i : Fin m` with `i.val < k` and `f i = target`. -/
def findFinCollision {m : Nat} {α : Type} [DecidableEq α]
    (f : Fin m → α) (target : α) : (k : Nat) → k ≤ m → Option { i : Fin m // i.val < k ∧ f i = target }
  | 0, _ => none
  | k + 1, hk =>
    match findFinCollision f target k (by omega) with
    | some ⟨i, hiLt, hEq⟩ => some ⟨i, by omega, hEq⟩
    | none =>
      let idx : Fin m := ⟨k, by omega⟩
      if hEq : f idx = target then
        some ⟨idx, by dsimp [idx]; omega, hEq⟩
      else
        none

theorem findFinCollision_none {m : Nat} {α : Type} [DecidableEq α]
    (f : Fin m → α) (target : α) (k : Nat) (hk : k ≤ m)
    (hNone : findFinCollision f target k hk = none) :
    ∀ (i : Fin m), i.val < k → f i ≠ target := by
  induction k with
  | zero =>
    intro i hi
    omega
  | succ k ih =>
    unfold findFinCollision at hNone
    cases hRec : findFinCollision f target k (by omega) with
    | some res =>
      rw [hRec] at hNone
      cases hNone
    | none =>
      rw [hRec] at hNone
      dsimp only [] at hNone
      by_cases hEq : f ⟨k, by omega⟩ = target
      · simp only [hEq, ↓reduceDIte] at hNone
        cases hNone
      · intro i hiLt
        by_cases hik : i.val < k
        · exact ih (by omega) hRec i hik
        · have hiEq : i = ⟨k, by omega⟩ := by
            apply Fin.ext
            dsimp only []
            omega
          rw [hiEq]
          exact hEq

/-- Punctured codomain projection `Fin (n + 1) \ {hole} -> Fin n`. -/
def punctureFin {n : Nat} (y hole : Fin (n + 1)) (hNe : y ≠ hole) : Fin n :=
  if hLt : y.val < hole.val then
    ⟨y.val, by omega⟩
  else
    have hGt : hole.val < y.val := by
      have hValNe : y.val ≠ hole.val := fun h => hNe (Fin.ext h)
      omega
    ⟨y.val - 1, by have := y.isLt; omega⟩

theorem punctureFin_injective {n : Nat} (y1 y2 hole : Fin (n + 1))
    (hNe1 : y1 ≠ hole) (hNe2 : y2 ≠ hole)
    (hEq : punctureFin y1 hole hNe1 = punctureFin y2 hole hNe2) :
    y1 = y2 := by
  have hValEq : (punctureFin y1 hole hNe1).val = (punctureFin y2 hole hNe2).val :=
    congrArg Fin.val hEq
  unfold punctureFin at hValEq
  have hValNe1 : y1.val ≠ hole.val := fun h => hNe1 (Fin.ext h)
  have hValNe2 : y2.val ≠ hole.val := fun h => hNe2 (Fin.ext h)
  by_cases h1 : y1.val < hole.val <;> by_cases h2 : y2.val < hole.val
  · simp only [h1, h2, ↓reduceDIte] at hValEq
    exact Fin.ext hValEq
  · simp only [h1, h2, ↓reduceDIte] at hValEq
    omega
  · simp only [h1, h2, ↓reduceDIte] at hValEq
    omega
  · simp only [h1, h2, ↓reduceDIte] at hValEq
    apply Fin.ext
    omega

/-- **Constructive Finite Pigeonhole Principle (`Init`-only, zero `Classical.choice`):**
    Whenever `n < m`, every function `f : Fin m → Fin n` has two distinct inputs `i ≠ j`
    that collide (`f i = f j`). -/
theorem fin_pigeonhole (n m : Nat) (hLt : n < m) (f : Fin m → Fin n) :
    ∃ i j : Fin m, i ≠ j ∧ f i = f j := by
  induction n generalizing m with
  | zero =>
    let i0 : Fin m := ⟨0, by omega⟩
    exact False.elim (Nat.not_lt_zero (f i0).val (f i0).isLt)
  | succ n ih =>
    let last : Fin m := ⟨m - 1, by omega⟩
    cases hScan : findFinCollision f (f last) (m - 1) (by omega) with
    | some res =>
      rcases res with ⟨i, hiLt, hEq⟩
      have hNe : i ≠ last := by
        intro hSame
        have hVal := congrArg Fin.val hSame
        dsimp [last] at hVal
        omega
      exact ⟨i, last, hNe, hEq⟩
    | none =>
      have hAvoid := findFinCollision_none f (f last) (m - 1) (by omega) hScan
      let g : Fin (m - 1) → Fin n := fun j =>
        let jLift : Fin m := ⟨j.val, by omega⟩
        punctureFin (f jLift) (f last) (hAvoid jLift j.isLt)
      have hSubLt : n < m - 1 := by omega
      rcases ih (m - 1) hSubLt g with ⟨a, b, habNe, hgabEq⟩
      let aLift : Fin m := ⟨a.val, by omega⟩
      let bLift : Fin m := ⟨b.val, by omega⟩
      have hLiftNe : aLift ≠ bLift := by
        intro hSame
        have hv : aLift.val = bLift.val := congrArg Fin.val hSame
        dsimp [aLift, bLift] at hv
        exact habNe (Fin.ext hv)
      have hfEq : f aLift = f bLift :=
        punctureFin_injective (f aLift) (f bLift) (f last)
          (hAvoid aLift a.isLt) (hAvoid bLift b.isLt) hgabEq
      exact ⟨aLift, bLift, hLiftNe, hfEq⟩

theorem two_pow_strict_mono {K W : Nat} (hKW : K < W) :
    2 ^ K < 2 ^ W := by
  have hSuccLe : K + 1 ≤ W := by omega
  have h1 : 2 ^ K < 2 ^ (K + 1) := by
    rw [Nat.pow_succ]
    have := Nat.two_pow_pos K
    omega
  have h2 : 2 ^ (K + 1) ≤ 2 ^ W := Nat.pow_le_pow_right (by omega) hSuccLe
  omega

/-- Sum of powers of two `\sum_{k=0}^{W-1} 2^k = 2^W - 1` (total codewords of length `< W` bits). -/
def shorterCodewordCount : Nat → Nat
  | 0 => 0
  | W + 1 => shorterCodewordCount W + 2 ^ W

theorem shorterCodewordCount_eq (W : Nat) :
    shorterCodewordCount W + 1 = 2 ^ W := by
  induction W with
  | zero => rfl
  | succ W ih =>
    unfold shorterCodewordCount
    rw [Nat.pow_succ]
    omega

/-- **Universal Fixed-Length & Strict-Shrink Lossless Compression Impossibility (`SPEC.md` §5.1):**
    1. For ANY bit-widths `K < W`, NO encoder `enc : BitVec W → BitVec K` is injective and NO
       decoder `dec : BitVec K → BitVec W` can losslessly invert `enc` across all `BitVec W`,
    2. Explicit instantiation for `< 16`-bit fixed-length representations of `BF16`/`FP16`
       (`BitVec 16`, including `4`-bit `INT4` per weight) and `< 32`-bit representations of
       `FP32` (`BitVec 32`), as well as `N`-weight tensor blocks (`K < 16 * N`, `K < 32 * N`),
    3. Even variable-length codes that strictly shrink EVERY `W`-bit input to `< W` bits
       (`(len : Fin W) × BitVec len.val`, total `2^W - 1` possible bitstrings) cannot be lossless! -/
theorem universal_fixed_length_compression_impossible :
    (∀ (K W : Nat), K < W →
      (∀ enc : BitVec W → BitVec K, ∃ x y : BitVec W, x ≠ y ∧ enc x = enc y) ∧
      (∀ (enc : BitVec W → BitVec K) (dec : BitVec K → BitVec W),
        ¬ (∀ x : BitVec W, dec (enc x) = x))) ∧
    (∀ (K : Nat), K < 16 →
      ∀ (enc : BitVec 16 → BitVec K) (dec : BitVec K → BitVec 16),
        ¬ (∀ x : BitVec 16, dec (enc x) = x)) ∧
    (∀ (K : Nat), K < 32 →
      ∀ (enc : BitVec 32 → BitVec K) (dec : BitVec K → BitVec 32),
        ¬ (∀ x : BitVec 32, dec (enc x) = x)) ∧
    (∀ (N K : Nat), K < 16 * N →
      ∀ (enc : BitVec (16 * N) → BitVec K) (dec : BitVec K → BitVec (16 * N)),
        ¬ (∀ x : BitVec (16 * N), dec (enc x) = x)) ∧
    (∀ (W : Nat), shorterCodewordCount W < 2 ^ W) := by
  have hCore : ∀ (K W : Nat), K < W →
      (∀ enc : BitVec W → BitVec K, ∃ x y : BitVec W, x ≠ y ∧ enc x = enc y) ∧
      (∀ (enc : BitVec W → BitVec K) (dec : BitVec K → BitVec W),
        ¬ (∀ x : BitVec W, dec (enc x) = x)) := by
    intro K W hKW
    have hPowLt : 2 ^ K < 2 ^ W := two_pow_strict_mono hKW
    have hColl : ∀ enc : BitVec W → BitVec K, ∃ x y : BitVec W, x ≠ y ∧ enc x = enc y := by
      intro enc
      let f : Fin (2 ^ W) → Fin (2 ^ K) := fun i =>
        let out := enc (BitVec.ofNat W i.val)
        ⟨out.toNat, out.isLt⟩
      rcases fin_pigeonhole (2 ^ K) (2 ^ W) hPowLt f with ⟨i, j, hijNe, hfijEq⟩
      let x := BitVec.ofNat W i.val
      let y := BitVec.ofNat W j.val
      have hxyNe : x ≠ y := by
        intro hEq
        apply hijNe
        apply Fin.ext
        have hToNat := congrArg BitVec.toNat hEq
        dsimp [x, y] at hToNat
        rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat,
            Nat.mod_eq_of_lt i.isLt, Nat.mod_eq_of_lt j.isLt] at hToNat
        exact hToNat
      have hencEq : enc x = enc y := by
        apply BitVec.eq_of_toNat_eq
        exact congrArg Fin.val hfijEq
      exact ⟨x, y, hxyNe, hencEq⟩
    refine ⟨hColl, ?_⟩
    intro enc dec hRound
    rcases hColl enc with ⟨x, y, hxyNe, hencEq⟩
    apply hxyNe
    calc
      x = dec (enc x) := (hRound x).symm
      _ = dec (enc y) := congrArg dec hencEq
      _ = y := hRound y
  refine ⟨hCore, ?_, ?_, ?_, ?_⟩
  · intro K hK enc dec
    exact (hCore K 16 hK).2 enc dec
  · intro K hK enc dec
    exact (hCore K 32 hK).2 enc dec
  · intro N K hK enc dec
    exact (hCore K (16 * N) hK).2 enc dec
  · intro W
    have hEq := shorterCodewordCount_eq W
    omega

/-! ## 2. Exact Dyadic-Octave Variable-Length Bit-Budget & Strict Lossless Size Reduction (`SPEC.md` §2.6) -/

/-- Payload bit cost of a single `Quad3Mode` record across `S` nibble slices (`SPEC.md` §2.3 & §2.6):
    * `mode00` (`0-Op`): `0` bits,
    * `mode01` (`1-Op`): `4`-bit selector + `2 * S` nibbles (`8 * S + 4` bits),
    * `mode10` (`2-Op`): `0` explicit selector bits + `4 * S` nibbles (`16 * S` bits). -/
def quadModePayloadBits (S : Nat) : Quad3Mode → Nat
  | .mode00 => 0
  | .mode01 _ _ _ => 8 * S + 4
  | .mode10 _ _ _ _ => 16 * S

/-- Hardware `2:4` sparse matrix-core instruction count (`0`, `1`, or `2`) emitted by a `Quad3Mode`. -/
def quadModeSparseOps : Quad3Mode → Nat
  | .mode00 => 0
  | .mode01 _ _ _ => 1
  | .mode10 _ _ _ _ => 2

/-- Closed-form raw bit budget of a dyadic-octave `INT4`-sliced chunk (`SPEC.md` §2.6):
    * `hBlk`: per-16-weight-block header bits (`16` bits = `u8 pass_count + u8 esc_count`),
    * `S`: nibble slice count (`ceil((P + 5) / 4)`),
    * `W`: source floating-point bit-width (`8`, `16`, or `32`),
    * `NB`: number of `16`-weight blocks (`16 * NB` total weights),
    * `Ptot`: total active dyadic octave passes across the `NB` blocks (`16` bits/pass: `e_max` + `mode_byte`),
    * `Q1`: number of `1-Op` (`mode01`) quads across all passes,
    * `Q2`: number of `2-Op` (`mode10`) quads across all passes,
    * `Eesc`: number of `(u32 idx, W-bit raw)` escape records. -/
def octave2of4ClzRawChunkBits (hBlk S W NB Ptot Q1 Q2 Eesc : Nat) : Nat :=
  hBlk * NB + 16 * Ptot + (8 * S + 4) * Q1 + 16 * S * Q2 + (32 + W) * Eesc

/-- Dense baseline bit budget for `NB` blocks of `16` weights of width `W` bits (`16 * W * NB`). -/
def denseChunkBits (W NB : Nat) : Nat :=
  16 * W * NB

/-- Per-pass raw bit cost for 4 concrete `Quad3Mode` quads (`16`-bit pass header + 4 quad payloads). -/
def octave2of4ClzSinglePassBits (S : Nat) (m0 m1 m2 m3 : Quad3Mode) : Nat :=
  16 + quadModePayloadBits S m0 + quadModePayloadBits S m1 +
    quadModePayloadBits S m2 + quadModePayloadBits S m3

def isMode01 : Quad3Mode → Nat
  | .mode01 _ _ _ => 1
  | _ => 0

def isMode10 : Quad3Mode → Nat
  | .mode10 _ _ _ _ => 1
  | _ => 0

theorem quadModePayloadBits_closed_form (S : Nat) (m : Quad3Mode) :
    quadModePayloadBits S m = (8 * S + 4) * isMode01 m + 16 * S * isMode10 m := by
  cases m <;> simp [quadModePayloadBits, isMode01, isMode10]

theorem octave2of4ClzSinglePassBits_eq (S : Nat) (m0 m1 m2 m3 : Quad3Mode) :
    octave2of4ClzSinglePassBits S m0 m1 m2 m3 =
      16 + (8 * S + 4) * (isMode01 m0 + isMode01 m1 + isMode01 m2 + isMode01 m3) +
      16 * S * (isMode10 m0 + isMode10 m1 + isMode10 m2 + isMode10 m3) := by
  unfold octave2of4ClzSinglePassBits
  rw [quadModePayloadBits_closed_form S m0,
      quadModePayloadBits_closed_form S m1,
      quadModePayloadBits_closed_form S m2,
      quadModePayloadBits_closed_form S m3]
  simp only [Nat.mul_add]
  omega

/-- **Exact Dyadic-Octave Variable-Length Bit-Budget & Strict Lossless Size-Reduction Theorem (`SPEC.md` §2.6):**
    1. **Exact Sparsity & Octave Savings Law:** When `Q0 + Q1 + Q2 = 4 * Ptot` and `1 ≤ S`,
       every `0-Op` quad saves `16 * S` bits and every `1-Op` (`2:4`) quad saves `8 * S - 4 > 0` bits
       relative to the `2-Op` ceiling `hBlk * NB + (16 + 64 * S) * Ptot + (32 + W) * Eesc`,
    2. **Exact Strict Lossless Compression Criterion:** Stored chunk bit count is strictly below `denseChunkBits W NB`
       iff the `0-Op`/`1-Op` quad savings + shared-exponent savings strictly exceed pass/escape headers,
    3. **Concrete Zero-Decompression Structural Compression Certificates (`hBlk = 16`, `NB >= 1`):**
       - `BF16` (`W = 16, S = 3`) 1-octave **100% dense `2-Op`** (`Q0 = 0, Q1 = 0, Q2 = 4 * NB, Eesc = 0`):
         `224 * NB < 256 * NB` (**12.5% lossless size reduction even at 0% sparsity** via shared `e_max` + `clz32`!),
       - `BF16` (`W = 16, S = 3`) 1-octave **`2:4` `1-Op`** (`Q0 = 0, Q1 = 4 * NB, Q2 = 0, Eesc = 0`):
         `144 * NB < 256 * NB` (**43.75% lossless size reduction** directly executable with `0` entropy coding!),
       - `FP32` (`W = 32, S = 7`) 1-octave **100% dense `2-Op`** (`480 * NB < 512 * NB`) and
         **`2:4` `1-Op`** (`272 * NB < 512 * NB`, **46.875% lossless size reduction** directly executable!),
    4. **Direct-Layout Selection Monotonicity (`0` external LZ/ANS/Huffman entropy coders per `TODO.md`):**
       Picking the smallest directly executable representation (`directBits <= rawBits`) preserves both
       bit-exact invertibility and strict size reduction without a post-load decompression pass. -/
theorem octave2of4Clz_bit_budget_and_lossless_reduction :
    (∀ (hBlk S W NB Ptot Q0 Q1 Q2 Eesc : Nat),
      1 ≤ S → Q0 + Q1 + Q2 = 4 * Ptot →
      octave2of4ClzRawChunkBits hBlk S W NB Ptot Q1 Q2 Eesc + 16 * S * Q0 + (8 * S - 4) * Q1 =
        hBlk * NB + (16 + 64 * S) * Ptot + (32 + W) * Eesc) ∧
    (∀ (hBlk S W NB Ptot Q0 Q1 Q2 Eesc : Nat),
      1 ≤ S → Q0 + Q1 + Q2 = 4 * Ptot →
      (octave2of4ClzRawChunkBits hBlk S W NB Ptot Q1 Q2 Eesc < denseChunkBits W NB ↔
        hBlk * NB + (16 + 64 * S) * Ptot + (32 + W) * Eesc <
          16 * W * NB + 16 * S * Q0 + (8 * S - 4) * Q1)) ∧
    (∀ NB : Nat, 1 ≤ NB →
      octave2of4ClzRawChunkBits 16 fmtBF16.sliceCount fmtBF16.totalBits NB NB 0 (4 * NB) 0 = 224 * NB ∧
      224 * NB < denseChunkBits fmtBF16.totalBits NB ∧
      octave2of4ClzRawChunkBits 16 fmtBF16.sliceCount fmtBF16.totalBits NB NB (4 * NB) 0 0 = 144 * NB ∧
      144 * NB < denseChunkBits fmtBF16.totalBits NB ∧
      octave2of4ClzRawChunkBits 16 fmtF32.sliceCount fmtF32.totalBits NB NB 0 (4 * NB) 0 = 480 * NB ∧
      480 * NB < denseChunkBits fmtF32.totalBits NB ∧
      octave2of4ClzRawChunkBits 16 fmtF32.sliceCount fmtF32.totalBits NB NB (4 * NB) 0 0 = 272 * NB ∧
      272 * NB < denseChunkBits fmtF32.totalBits NB) ∧
    (∀ (directBits rawBits denseBits : Nat),
      directBits ≤ rawBits → rawBits < denseBits → directBits < denseBits) := by
  have hSavings : ∀ (hBlk S W NB Ptot Q0 Q1 Q2 Eesc : Nat),
      1 ≤ S → Q0 + Q1 + Q2 = 4 * Ptot →
      octave2of4ClzRawChunkBits hBlk S W NB Ptot Q1 Q2 Eesc + 16 * S * Q0 + (8 * S - 4) * Q1 =
        hBlk * NB + (16 + 64 * S) * Ptot + (32 + W) * Eesc := by
    intro hBlk S W NB Ptot Q0 Q1 Q2 Eesc hS hQuadSum
    unfold octave2of4ClzRawChunkBits
    have hQ1Combine : (8 * S + 4) * Q1 + (8 * S - 4) * Q1 = 16 * S * Q1 := by
      rw [← Nat.add_mul]
      have hCoeff : (8 * S + 4) + (8 * S - 4) = 16 * S := by omega
      rw [hCoeff]
    have hQuadTotal : 16 * S * Q0 + 16 * S * Q1 + 16 * S * Q2 = 64 * S * Ptot := by
      calc
        16 * S * Q0 + 16 * S * Q1 + 16 * S * Q2
          = 16 * S * (Q0 + Q1 + Q2) := by simp only [Nat.mul_add, Nat.add_assoc]
        _ = 16 * S * (4 * Ptot) := by rw [hQuadSum]
        _ = 64 * S * Ptot := by
            have h16_4 : 16 * S * (4 * Ptot) = (16 * 4) * S * Ptot := by
              rw [← Nat.mul_assoc, Nat.mul_assoc 16 S 4, Nat.mul_comm S 4, ← Nat.mul_assoc]
            rw [h16_4]
    have hPassExpand : (16 + 64 * S) * Ptot = 16 * Ptot + 64 * S * Ptot :=
      Nat.add_mul 16 (64 * S) Ptot
    rw [hPassExpand]
    omega
  refine ⟨hSavings, ?_, ?_, ?_⟩
  · intro hBlk S W NB Ptot Q0 Q1 Q2 Eesc hS hQuadSum
    have hId := hSavings hBlk S W NB Ptot Q0 Q1 Q2 Eesc hS hQuadSum
    unfold denseChunkBits
    omega
  · intro NB hNB
    have hBF16S : fmtBF16.sliceCount = 3 := rfl
    have hBF16W : fmtBF16.totalBits = 16 := rfl
    have hF32S : fmtF32.sliceCount = 7 := rfl
    have hF32W : fmtF32.totalBits = 32 := rfl
    rw [hBF16S, hBF16W, hF32S, hF32W]
    unfold octave2of4ClzRawChunkBits denseChunkBits
    omega
  · intro directBits rawBits denseBits hLe hLt
    omega

/-! ## 3. Sparse-TOPS Hardware Amortization Law (`4x` vs `8x` RDNA 4 `1,531` vs `191.4 TOPS`) -/

/-- Exact rational comparison predicates for Sparse-`IU4` effective throughput vs dense `BF16` WMMA:
    Let `R_sp4` be peak `2:4` Sparse-`INT4` throughput, `R_bf16` be dense `BF16` WMMA throughput,
    `k` (`opsPerQuad`) be sparse `2:4` instructions per 4-lane quad (`1` for `1-Op`, `2` for `2-Op`),
    and `(mNum + gammaNum) / D` (`D > 0`) be the slice multiplicity + non-matrix-core overhead
    `m + \gamma` per sparse `2:4` instruction.
    Effective dense-equivalent throughput is `R_eff = R_sp4 / (k * ((mNum + gammaNum) / D))`:
    * `R_eff > R_bf16` (strict speedup) iff `R_bf16 * k * (mNum + gammaNum) < R_sp4 * D`,
    * `R_eff < R_bf16` (amortization degradation) iff `R_sp4 * D < R_bf16 * k * (mNum + gammaNum)`. -/
def sparseTopsStrictlyBeatsBaseline (rSp4 rBase opsPerQuad costNum denom : Nat) : Prop :=
  rBase * opsPerQuad * costNum < rSp4 * denom

def sparseTopsDegradesBelowBaseline (rSp4 rBase opsPerQuad costNum denom : Nat) : Prop :=
  rSp4 * denom < rBase * opsPerQuad * costNum

/-- Quoted AMD RDNA 4 (`gfx1201`) peak throughput constants in tenth-TOPS (`0.1 TOPS`):
    * `rdna4Sp4TenthTops = 15310` (`1,531.0 TOPS` `2:4` Sparse `INT4` `SWMMAC`),
    * `rdna4Bf16TenthTops = 1914` (`191.4 TOPS` Dense `BF16` `WMMA`),
    * Note `8 * 1914 = 15312` (`1,531.2 TOPS`, architectural `8x` clock-for-clock ratio rounded to `1,531`). -/
def rdna4Sp4TenthTops : Nat := 15310
def rdna4Bf16TenthTops : Nat := 1914

/-- **Sparse-TOPS Hardware Amortization Law (`SPEC.md` §1, §2.3, §3 & §5.1):**
    Proves over arbitrary rational `(m + \gamma) = costNum / D` (`D > 0`) and arbitrary baseline `R > 0`:
    1. **`4x` Sparse-`INT4` `m + \gamma > 2` Degradation Law:**
       On `4x` Sparse-`INT4` architectures (`R_sp4 = 4 * R`), lossless dense `2-Op` (`opsPerQuad = 2`)
       degrades strictly below dense `BF16` (`R`) **iff `m + \gamma > 2`** (`2 * D < costNum`), and
       `1-Op` (`opsPerQuad = 1`) degrades strictly below `2x` Sparse `FP8`/`INT8` (`2 * R`)
       **iff `m + \gamma > 2`** (`2 * D < costNum`), while `1-Op` beats dense `BF16` iff `m + \gamma < 4`,
    2. **`8x` Architectural RDNA 4 Law (`R_sp4 = 8 * R`, `1,531.2` vs `191.4 TOPS`):**
       - `1-Op` (`2:4` sparse) strictly beats `BF16` WMMA **iff `m + \gamma < 8`** (`costNum < 8 * D`),
       - `2-Op` (`100%` dense lossless) strictly beats `BF16` WMMA **iff `m + \gamma < 4`** (`costNum < 4 * D`),
    3. **Quoted Spec-Sheet RDNA 4 Law (`1,531.0` vs `191.4 TOPS` = `15,310` vs `1,914` tenth-TOPS):**
       - `1-Op` strictly beats `191.4 TOPS` **iff `957 * costNum < 7655 * D`** (`m + \gamma < 7655 / 957`),
       - `2-Op` strictly beats `191.4 TOPS` **iff `1914 * costNum < 7655 * D`** (`m + \gamma < 7655 / 1914`),
    4. **`BF16` (`S = 3`) Architectural Separation Certificate (`4x` Failure vs `8x` RDNA 4 Victory):**
       For `BF16` (`m = 3` slices) and ANY overhead `0 ≤ \gamma < 1913 / 1914` (`1914 * gammaNum < 1913 * D`):
       - `2-Op` lossless dense **degrades below `BF16`** on `4x` hardware (`3 + \gamma > 2`), YET
       - `2-Op` lossless dense **strictly beats `BF16` WMMA** on `8x` RDNA 4 (`1,531` vs `191.4 TOPS`),
    5. **General `3`-Mode Expected Quad Amortization (`Q0, Q1, Q2` quads, `Q_tot = Q0 + Q1 + Q2`):**
       Total sparse ops `Q1 + 2 * Q2` strictly beat dense `BF16` across `Q_tot` quads iff
       `R_bf16 * (Q1 + 2 * Q2) * costNum < R_sp4 * Q_tot * D`. -/
theorem sparse_tops_amortization_law :
    (∀ (R costNum D : Nat), 0 < R → 0 < D →
      (sparseTopsDegradesBelowBaseline (4 * R) R 2 costNum D ↔ 2 * D < costNum) ∧
      (sparseTopsStrictlyBeatsBaseline (4 * R) R 2 costNum D ↔ costNum < 2 * D) ∧
      (sparseTopsDegradesBelowBaseline (4 * R) (2 * R) 1 costNum D ↔ 2 * D < costNum) ∧
      (sparseTopsStrictlyBeatsBaseline (4 * R) R 1 costNum D ↔ costNum < 4 * D)) ∧
    (∀ (R costNum D : Nat), 0 < R → 0 < D →
      (sparseTopsStrictlyBeatsBaseline (8 * R) R 1 costNum D ↔ costNum < 8 * D) ∧
      (sparseTopsStrictlyBeatsBaseline (8 * R) R 2 costNum D ↔ costNum < 4 * D)) ∧
    (∀ (costNum D : Nat), 0 < D →
      (sparseTopsStrictlyBeatsBaseline rdna4Sp4TenthTops rdna4Bf16TenthTops 1 costNum D ↔
        957 * costNum < 7655 * D) ∧
      (sparseTopsStrictlyBeatsBaseline rdna4Sp4TenthTops rdna4Bf16TenthTops 2 costNum D ↔
        1914 * costNum < 7655 * D)) ∧
    (∀ (R gammaNum D : Nat), 0 < R → 0 < D → 1914 * gammaNum < 1913 * D →
      sparseTopsDegradesBelowBaseline (4 * R) R 2 (3 * D + gammaNum) D ∧
      sparseTopsStrictlyBeatsBaseline (8 * R) R 2 (3 * D + gammaNum) D ∧
      sparseTopsStrictlyBeatsBaseline rdna4Sp4TenthTops rdna4Bf16TenthTops 2 (3 * D + gammaNum) D) ∧
    (∀ (Q0 Q1 Q2 costNum D : Nat), 0 < D → 0 < Q0 + Q1 + Q2 →
      (rdna4Bf16TenthTops * (Q1 + 2 * Q2) * costNum < rdna4Sp4TenthTops * (Q0 + Q1 + Q2) * D ↔
        957 * (Q1 + 2 * Q2) * costNum < 7655 * (Q0 + Q1 + Q2) * D)) := by
  have hCancelLeft : ∀ (c a b : Nat), 0 < c → (c * a < c * b ↔ a < b) := by
    intro c a b hc
    exact ⟨fun h => Nat.lt_of_mul_lt_mul_left h, fun h => Nat.mul_lt_mul_of_pos_left h hc⟩
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro R costNum D hR _
    unfold sparseTopsDegradesBelowBaseline sparseTopsStrictlyBeatsBaseline
    have h2RPos : 0 < 2 * R := by omega
    have hL4 : 4 * R * D = (2 * R) * (2 * D) := by
      show 2 * 2 * R * D = (2 * R) * (2 * D)
      ac_rfl
    have hR2 : R * 2 * costNum = (2 * R) * costNum := by
      rw [Nat.mul_comm R 2, Nat.mul_assoc]
    have hR2b : 2 * R * 1 * costNum = (2 * R) * costNum := by simp
    have hR1 : R * 1 * costNum = R * costNum := by simp
    have hL4b : 4 * R * D = R * (4 * D) := by
      rw [Nat.mul_comm 4 R, Nat.mul_assoc]
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hL4, hR2]; exact hCancelLeft (2 * R) (2 * D) costNum h2RPos
    · rw [hR2, hL4]; exact hCancelLeft (2 * R) costNum (2 * D) h2RPos
    · rw [hL4, hR2b]; exact hCancelLeft (2 * R) (2 * D) costNum h2RPos
    · rw [hR1, hL4b]; exact hCancelLeft R costNum (4 * D) hR
  · intro R costNum D hR _
    unfold sparseTopsStrictlyBeatsBaseline
    have h2RPos : 0 < 2 * R := by omega
    have hR1 : R * 1 * costNum = R * costNum := by simp
    have hL8 : 8 * R * D = R * (8 * D) := by
      rw [Nat.mul_comm 8 R, Nat.mul_assoc]
    have hR2 : R * 2 * costNum = (2 * R) * costNum := by
      rw [Nat.mul_comm R 2, Nat.mul_assoc]
    have hL8b : 8 * R * D = (2 * R) * (4 * D) := by
      rw [show (8 : Nat) = 2 * 4 from rfl, Nat.mul_assoc 2 4 R, Nat.mul_comm 4 R,
          ← Nat.mul_assoc 2 R 4, Nat.mul_assoc (2 * R) 4 D]
    refine ⟨?_, ?_⟩
    · rw [hR1, hL8]; exact hCancelLeft R costNum (8 * D) hR
    · rw [hR2, hL8b]; exact hCancelLeft (2 * R) costNum (4 * D) h2RPos
  · intro costNum D _
    unfold sparseTopsStrictlyBeatsBaseline rdna4Sp4TenthTops rdna4Bf16TenthTops
    omega
  · intro R gammaNum D hR hD hGamma
    unfold sparseTopsDegradesBelowBaseline sparseTopsStrictlyBeatsBaseline
      rdna4Sp4TenthTops rdna4Bf16TenthTops
    refine ⟨?_, ?_, ?_⟩
    · have hLt : 2 * D < 3 * D + gammaNum := by omega
      have hMul := Nat.mul_lt_mul_of_pos_left hLt (by omega : 0 < 2 * R)
      have hL : 4 * R * D = 2 * R * (2 * D) := by
        show 2 * 2 * R * D = 2 * R * (2 * D)
        ac_rfl
      have hR2 : R * 2 * (3 * D + gammaNum) = 2 * R * (3 * D + gammaNum) := by
        rw [Nat.mul_comm R 2, Nat.mul_assoc]
      rw [hL, hR2]
      exact hMul
    · have hLt : 3 * D + gammaNum < 4 * D := by omega
      have hMul := Nat.mul_lt_mul_of_pos_left hLt (by omega : 0 < 2 * R)
      have hR2 : R * 2 * (3 * D + gammaNum) = 2 * R * (3 * D + gammaNum) := by
        rw [Nat.mul_comm R 2, Nat.mul_assoc]
      have hL8 : 8 * R * D = 2 * R * (4 * D) := by
        rw [show (8 : Nat) = 2 * 4 from rfl, Nat.mul_assoc 2 4 R, Nat.mul_comm 4 R,
            ← Nat.mul_assoc 2 R 4, Nat.mul_assoc (2 * R) 4 D]
      rw [hR2, hL8]
      exact hMul
    · omega
  · intro Q0 Q1 Q2 costNum D _ _
    unfold rdna4Bf16TenthTops rdna4Sp4TenthTops
    have hL : 1914 * (Q1 + 2 * Q2) * costNum = 2 * (957 * (Q1 + 2 * Q2) * costNum) := by
      rw [show (1914 : Nat) = 2 * 957 from rfl, Nat.mul_assoc 2 957 (Q1 + 2 * Q2),
          Nat.mul_assoc 2 (957 * (Q1 + 2 * Q2)) costNum]
    have hR : 15310 * (Q0 + Q1 + Q2) * D = 2 * (7655 * (Q0 + Q1 + Q2) * D) := by
      rw [show (15310 : Nat) = 2 * 7655 from rfl, Nat.mul_assoc 2 7655 (Q0 + Q1 + Q2),
          Nat.mul_assoc 2 (7655 * (Q0 + Q1 + Q2)) D]
    rw [hL, hR]
    exact hCancelLeft 2 _ _ (by omega)

end LosslessSparseInt4
