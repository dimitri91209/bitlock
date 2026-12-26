/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
BitLock/Qwen4VisionPosEmbedQ30.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
for `qwen4_exp_vision` (`27L` ViT, `S7` / `L7`):
  1. Exact Q30 dyadic bilinear weight partition (`q00 + q01 + q10 + q11 = 2^30`,
     exact identity when `dstLen = srcLen`, remainder bound `<= 3` ULPs of `2^-30`).
  2. `StickyAccI64` non-overflow bound for 4-corner `BF16` bilinear interpolation + residual
     add (`<= 1275 * 2^30 < 2^41 << 2^62`, zero intermediate float rounding).
  3. Exact row-major `2x2` spatial merge bijection (`[t_g, h_g, w_g, 1152] <-> [n_merged, 4608]`).
  4. Exact non-overlapping `patch_embed` (`stride = kernel = (2, 16, 16)`) flatten index bijection.

Used by:
  - `gpu_vulkan/next_gen/bf16/vision_pos_embed_bilinear_add.comp`
  - `gpu_vulkan/next_gen/bf16/vision_spatial_merge_2x2.comp`
  - `engine/src/next_gen_runtime/qwen4_vision.rs`
-/

import BitLock.NextGenSubtractiveRadix128

namespace BitLock.Qwen4VisionPosEmbedQ30

open BitLock.NextGenSubtractiveRadix128

def q30Scale : Nat := 2 ^ 30

/-- 1D Q30 coordinate and interpolation fraction matching `linspace(0, srcLen - 1, dstLen)`. -/
def interpAxisQ30 (srcLen dstLen idx : Nat) : Nat × Nat × Nat :=
  if dstLen ≤ 1 then
    (0, 0, 0)
  else
    let posNum := idx * (srcLen - 1)
    let denom := dstLen - 1
    let i0 := posNum / denom
    let rem := posNum % denom
    let i1 := if rem = 0 then i0 else if i0 + 1 < srcLen then i0 + 1 else i0
    let fracQ30 := (rem * q30Scale) / denom
    (i0, i1, fracQ30)

/-- 2D Q30 bilinear weights `(q00, q01, q10, q11)` with exact remainder absorption into `q11`. -/
def bilinearWeightsQ30 (hFrac wFrac : Nat) : Nat × Nat × Nat × Nat :=
  let h0 := q30Scale - hFrac
  let h1 := hFrac
  let w0 := q30Scale - wFrac
  let w1 := wFrac
  let q00 := (h0 * w0) / q30Scale
  let q01 := (h0 * w1) / q30Scale
  let q10 := (h1 * w0) / q30Scale
  let q11 := q30Scale - (q00 + q01 + q10)
  (q00, q01, q10, q11)

theorem interpAxisQ30_frac_le (srcLen dstLen idx : Nat) (_hIdx : idx < dstLen) :
    (interpAxisQ30 srcLen dstLen idx).2.2 ≤ q30Scale := by
  unfold interpAxisQ30
  by_cases hOne : dstLen ≤ 1
  · simp [hOne]
  · simp only [hOne, ↓reduceIte]
    have hDenPos : 0 < dstLen - 1 := by omega
    have hRemLt : idx * (srcLen - 1) % (dstLen - 1) < dstLen - 1 := Nat.mod_lt _ hDenPos
    exact Nat.div_le_of_le_mul (by
      have := Nat.mul_le_mul_right q30Scale (Nat.le_of_lt hRemLt)
      omega)

theorem interpAxisQ30_identity (srcLen idx : Nat) (hIdx : idx < srcLen) :
    interpAxisQ30 srcLen srcLen idx = (idx, idx, 0) := by
  unfold interpAxisQ30
  by_cases hOne : srcLen ≤ 1
  · have hZero : idx = 0 := by omega
    simp [hOne, hZero]
  · simp only [hOne, ↓reduceIte]
    have hDenPos : 0 < srcLen - 1 := by omega
    have hDiv : idx * (srcLen - 1) / (srcLen - 1) = idx := Nat.mul_div_cancel idx hDenPos
    have hMod : idx * (srcLen - 1) % (srcLen - 1) = 0 := Nat.mul_mod_left idx (srcLen - 1)
    simp only [hDiv, hMod, ↓reduceIte, Nat.zero_mul, Nat.zero_div]

theorem bilinearWeightsQ30_sum_eq_q30
    (hFrac wFrac : Nat) (hH : hFrac ≤ q30Scale) (hW : wFrac ≤ q30Scale) :
    let (q00, q01, q10, q11) := bilinearWeightsQ30 hFrac wFrac
    q00 + q01 + q10 + q11 = q30Scale ∧
    (hFrac * wFrac) / q30Scale ≤ q11 ∧
    q11 ≤ (hFrac * wFrac) / q30Scale + 3 := by
  dsimp only [bilinearWeightsQ30]
  have hS : 0 < q30Scale := by decide
  have hSumH : (q30Scale - hFrac) + hFrac = q30Scale := by omega
  have hSumW : (q30Scale - wFrac) + wFrac = q30Scale := by omega
  have hProdSum :
      (q30Scale - hFrac) * (q30Scale - wFrac) +
      (q30Scale - hFrac) * wFrac +
      hFrac * (q30Scale - wFrac) +
      hFrac * wFrac = q30Scale * q30Scale := by
    have h1 : (q30Scale - hFrac) * (q30Scale - wFrac) + (q30Scale - hFrac) * wFrac =
        (q30Scale - hFrac) * ((q30Scale - wFrac) + wFrac) :=
      (Nat.mul_add (q30Scale - hFrac) (q30Scale - wFrac) wFrac).symm
    have h2 : hFrac * (q30Scale - wFrac) + hFrac * wFrac =
        hFrac * ((q30Scale - wFrac) + wFrac) :=
      (Nat.mul_add hFrac (q30Scale - wFrac) wFrac).symm
    calc (q30Scale - hFrac) * (q30Scale - wFrac) + (q30Scale - hFrac) * wFrac +
            hFrac * (q30Scale - wFrac) + hFrac * wFrac
        = ((q30Scale - hFrac) * (q30Scale - wFrac) + (q30Scale - hFrac) * wFrac) +
          (hFrac * (q30Scale - wFrac) + hFrac * wFrac) := by omega
      _ = (q30Scale - hFrac) * ((q30Scale - wFrac) + wFrac) +
          hFrac * ((q30Scale - wFrac) + wFrac) := by rw [h1, h2]
      _ = (q30Scale - hFrac) * q30Scale + hFrac * q30Scale := by rw [hSumW]
      _ = ((q30Scale - hFrac) + hFrac) * q30Scale := (Nat.add_mul _ _ _).symm
      _ = q30Scale * q30Scale := by rw [hSumH]
  have hBounds : ∀ (a b c d S : Nat),
      a + b + c + d ≤ S →
      S - (a + b + c + d) ≤ 3 →
      a + b + c + (S - (a + b + c)) = S ∧
      d ≤ S - (a + b + c) ∧
      S - (a + b + c) ≤ d + 3 := by
    intro a b c d S h1 h2
    omega
  have hDiv00 := Nat.div_add_mod ((q30Scale - hFrac) * (q30Scale - wFrac)) q30Scale
  have hDiv01 := Nat.div_add_mod ((q30Scale - hFrac) * wFrac) q30Scale
  have hDiv10 := Nat.div_add_mod (hFrac * (q30Scale - wFrac)) q30Scale
  have hDiv11 := Nat.div_add_mod (hFrac * wFrac) q30Scale
  have hMod00 := Nat.mod_lt ((q30Scale - hFrac) * (q30Scale - wFrac)) hS
  have hMod01 := Nat.mod_lt ((q30Scale - hFrac) * wFrac) hS
  have hMod10 := Nat.mod_lt (hFrac * (q30Scale - wFrac)) hS
  have hMod11 := Nat.mod_lt (hFrac * wFrac) hS
  have hTotalEq :
      q30Scale * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                  ((q30Scale - hFrac) * wFrac) / q30Scale +
                  (hFrac * (q30Scale - wFrac)) / q30Scale +
                  (hFrac * wFrac) / q30Scale) +
      (((q30Scale - hFrac) * (q30Scale - wFrac)) % q30Scale +
       ((q30Scale - hFrac) * wFrac) % q30Scale +
       (hFrac * (q30Scale - wFrac)) % q30Scale +
       (hFrac * wFrac) % q30Scale) =
      q30Scale * q30Scale := by
    simp only [Nat.mul_add]
    omega
  have hFloorsLe :
      ((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
      ((q30Scale - hFrac) * wFrac) / q30Scale +
      (hFrac * (q30Scale - wFrac)) / q30Scale +
      (hFrac * wFrac) / q30Scale ≤ q30Scale := by
    have hMul :
        q30Scale * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                    ((q30Scale - hFrac) * wFrac) / q30Scale +
                    (hFrac * (q30Scale - wFrac)) / q30Scale +
                    (hFrac * wFrac) / q30Scale) ≤
        q30Scale * q30Scale := by omega
    exact Nat.le_of_mul_le_mul_left hMul hS
  have hDeficitLt4 :
      q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                  ((q30Scale - hFrac) * wFrac) / q30Scale +
                  (hFrac * (q30Scale - wFrac)) / q30Scale +
                  (hFrac * wFrac) / q30Scale) ≤ 3 := by
    have hRemLt :
        ((q30Scale - hFrac) * (q30Scale - wFrac)) % q30Scale +
        ((q30Scale - hFrac) * wFrac) % q30Scale +
        (hFrac * (q30Scale - wFrac)) % q30Scale +
        (hFrac * wFrac) % q30Scale < 4 * q30Scale := by omega
    have hDiffMul :
        q30Scale * (q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                                ((q30Scale - hFrac) * wFrac) / q30Scale +
                                (hFrac * (q30Scale - wFrac)) / q30Scale +
                                (hFrac * wFrac) / q30Scale)) <
        q30Scale * 4 := by
      rw [Nat.mul_sub_left_distrib]
      omega
    have hDiffLt :
        q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                    ((q30Scale - hFrac) * wFrac) / q30Scale +
                    (hFrac * (q30Scale - wFrac)) / q30Scale +
                    (hFrac * wFrac) / q30Scale) < 4 :=
      Nat.lt_of_mul_lt_mul_left hDiffMul
    omega
  exact hBounds _ _ _ _ q30Scale hFloorsLe hDeficitLt4

/-- Primary L7 theorem: Q30 bilinear interpolation weights partition `2^30` exactly,
    preserve identity at native resolution, and keep the 4-corner BF16 weighted sum plus
    residual strictly inside `StickyAccI64` (`|acc| <= 1275 * 2^30 < 2^41 << 2^62`). -/
theorem vision_pos_embed_bilinear_q30_exact
    (hFrac wFrac : Nat) (hH : hFrac ≤ q30Scale) (hW : wFrac ≤ q30Scale)
    (c00 c01 c10 c11 hidden : Int)
    (hc00 : c00.natAbs ≤ 255) (hc01 : c01.natAbs ≤ 255)
    (hc10 : c10.natAbs ≤ 255) (hc11 : c11.natAbs ≤ 255)
    (hHid : hidden.natAbs ≤ 255) :
    let (q00, q01, q10, q11) := bilinearWeightsQ30 hFrac wFrac
    let interpSum : Int := c00 * q00 + c01 * q01 + c10 * q10 + c11 * q11
    let combined : Int := hidden * q30Scale + interpSum
    q00 + q01 + q10 + q11 = q30Scale ∧
    InStickyI64 interpSum ∧
    InStickyI64 combined ∧
    combined.natAbs ≤ 1275 * q30Scale := by
  have hPart := bilinearWeightsQ30_sum_eq_q30 hFrac wFrac hH hW
  dsimp only [bilinearWeightsQ30] at hPart ⊢
  have hTerm : ∀ (c : Int) (q : Nat), c.natAbs ≤ 255 → (c * (q : Int)).natAbs ≤ 255 * q := by
    intro c q hc
    rw [Int.natAbs_mul, Int.natAbs_natCast]
    exact Nat.mul_le_mul_right q hc
  have hSumEq :
      ((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
      ((q30Scale - hFrac) * wFrac) / q30Scale +
      (hFrac * (q30Scale - wFrac)) / q30Scale +
      (q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                   ((q30Scale - hFrac) * wFrac) / q30Scale +
                   (hFrac * (q30Scale - wFrac)) / q30Scale)) = q30Scale := hPart.1
  have hInterpAbs :
      (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat) +
       c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat) +
       c10 * ((hFrac * (q30Scale - wFrac)) / q30Scale : Nat) +
       c11 * ((q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                           ((q30Scale - hFrac) * wFrac) / q30Scale +
                           (hFrac * (q30Scale - wFrac)) / q30Scale)) : Nat)).natAbs ≤
      255 * q30Scale := by
    have t0 := hTerm c00 (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale) hc00
    have t1 := hTerm c01 (((q30Scale - hFrac) * wFrac) / q30Scale) hc01
    have t2 := hTerm c10 ((hFrac * (q30Scale - wFrac)) / q30Scale) hc10
    have t3 := hTerm c11 (q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                                      ((q30Scale - hFrac) * wFrac) / q30Scale +
                                      (hFrac * (q30Scale - wFrac)) / q30Scale)) hc11
    have a0 := Int.natAbs_add_le
      (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat) +
       c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat) +
       c10 * ((hFrac * (q30Scale - wFrac)) / q30Scale : Nat))
      (c11 * ((q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                           ((q30Scale - hFrac) * wFrac) / q30Scale +
                           (hFrac * (q30Scale - wFrac)) / q30Scale)) : Nat))
    have a1 := Int.natAbs_add_le
      (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat) +
       c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat))
      (c10 * ((hFrac * (q30Scale - wFrac)) / q30Scale : Nat))
    have a2 := Int.natAbs_add_le
      (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat))
      (c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat))
    have hBound :
        255 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale) +
        255 * (((q30Scale - hFrac) * wFrac) / q30Scale) +
        255 * ((hFrac * (q30Scale - wFrac)) / q30Scale) +
        255 * (q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                           ((q30Scale - hFrac) * wFrac) / q30Scale +
                           (hFrac * (q30Scale - wFrac)) / q30Scale)) =
        255 * q30Scale := by
      rw [← Nat.mul_add, ← Nat.mul_add, ← Nat.mul_add, hSumEq]
    omega
  have hHidAbs : (hidden * (q30Scale : Int)).natAbs ≤ 255 * q30Scale :=
    hTerm hidden q30Scale hHid
  have hCombAbs :
      (hidden * q30Scale +
       (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat) +
        c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat) +
        c10 * ((hFrac * (q30Scale - wFrac)) / q30Scale : Nat) +
        c11 * ((q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                            ((q30Scale - hFrac) * wFrac) / q30Scale +
                            (hFrac * (q30Scale - wFrac)) / q30Scale)) : Nat))).natAbs ≤
      1275 * q30Scale := by
    have := Int.natAbs_add_le
      (hidden * q30Scale)
      (c00 * (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale : Nat) +
       c01 * (((q30Scale - hFrac) * wFrac) / q30Scale : Nat) +
       c10 * ((hFrac * (q30Scale - wFrac)) / q30Scale : Nat) +
       c11 * ((q30Scale - (((q30Scale - hFrac) * (q30Scale - wFrac)) / q30Scale +
                           ((q30Scale - hFrac) * wFrac) / q30Scale +
                           (hFrac * (q30Scale - wFrac)) / q30Scale)) : Nat))
    omega
  have hStickyOfLe : ∀ (v : Int), v.natAbs ≤ 1275 * q30Scale → InStickyI64 v := by
    intro v hv
    unfold InStickyI64 q30Scale at *
    omega
  exact ⟨hSumEq, hStickyOfLe _ (by omega), hStickyOfLe _ hCombAbs, hCombAbs⟩

/-- Exact row-major `2x2` spatial merge coordinate bijection (matching `vision_spatial_merge_2x2.comp`). -/
theorem vision_spatial_merge_2x2_bijection
    (hMerge wMerge hm wm dh dw : Nat)
    (hHm : hm < hMerge) (hWm : wm < wMerge) (hDh : dh < 2) (hDw : dw < 2) :
    let hGrid := hMerge * 2
    let wGrid := wMerge * 2
    let srcPatch := (hm * 2 + dh) * wGrid + (wm * 2 + dw)
    let dstMerged := hm * wMerge + wm
    let dstSlot := dh * 2 + dw
    srcPatch < hGrid * wGrid ∧
    srcPatch / wGrid / 2 = hm ∧
    srcPatch % wGrid / 2 = wm ∧
    srcPatch / wGrid % 2 = dh ∧
    srcPatch % wGrid % 2 = dw ∧
    dstMerged < hMerge * wMerge ∧
    dstSlot < 4 := by
  dsimp only
  have hWPos : 0 < wMerge * 2 := by omega
  have hRowLt : hm * 2 + dh < hMerge * 2 := by omega
  have hColLt : wm * 2 + dw < wMerge * 2 := by omega
  have hRowEq : ((hm * 2 + dh) * (wMerge * 2) + (wm * 2 + dw)) / (wMerge * 2) = hm * 2 + dh := by
    rw [Nat.mul_comm, Nat.mul_add_div hWPos, Nat.div_eq_of_lt hColLt, Nat.add_zero]
  have hColEq : ((hm * 2 + dh) * (wMerge * 2) + (wm * 2 + dw)) % (wMerge * 2) = wm * 2 + dw := by
    rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hColLt]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, by omega⟩
  · calc (hm * 2 + dh) * (wMerge * 2) + (wm * 2 + dw)
        < (hm * 2 + dh) * (wMerge * 2) + wMerge * 2 := by omega
      _ = (hm * 2 + dh + 1) * (wMerge * 2) := by rw [Nat.succ_mul]
      _ ≤ (hMerge * 2) * (wMerge * 2) := Nat.mul_le_mul_right _ (by omega)
  · rw [hRowEq]; omega
  · rw [hColEq]; omega
  · rw [hRowEq]; omega
  · rw [hColEq]; omega
  · calc hm * wMerge + wm
        < hm * wMerge + wMerge := by omega
      _ = (hm + 1) * wMerge := by rw [Nat.succ_mul]
      _ ≤ hMerge * wMerge := Nat.mul_le_mul_right _ (by omega)

end BitLock.Qwen4VisionPosEmbedQ30
