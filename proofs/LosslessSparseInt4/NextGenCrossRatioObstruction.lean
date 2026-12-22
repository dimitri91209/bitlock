/-
SPDX-License-Identifier: Apache-2.0
LosslessSparseInt4/NextGenCrossRatioObstruction.lean

Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
of the Exact `2×2` Exponent Cross-Ratio Lower Bound under Bilinear Dyadic Gauge Scaling
and Row/Column Permutations, instantiated on real `Qwen3-8B` `BF16` layer witnesses:

  1. `exponent_cross_ratio_gauge_invariant_and_span_lower_bound`:
     For any exponent matrix `E : Nat → Nat → Int`, any row/column scalings
     `rowScale colScale : Nat → Int`, any row/column index maps `rPerm cPerm : Nat → Nat`,
     and any `2×2` submatrix `(r0, r1) × (c0, c1)`:
       - `crossRatio(E', r0, r1, c0, c1) = crossRatio(E, rPerm r0, rPerm r1, cPerm c0, cPerm c1)`
         (exact invariance under all two-sided dyadic scalings & permutations),
       - If every entry of that `2×2` block lies inside `[lo, hi]`, then
         `2 * (hi - lo) ≥ |crossRatio(E)|` (so `hi - lo ≥ ⌈|crossRatio| / 2⌉`).

  2. `qwen3_8b_single_window_obstruction_exact`:
     Concrete real-model witnesses extracted directly from `/mnt/models/Qwen--Qwen3-8B/`:
       - `model.layers.0.mlp.down_proj.weight` at `(216, 168)`: `((118, 120), (122, 107))`,
         `|crossRatio| = 17` → minimum achievable span `≥ 9` octaves (refutes both single
         `3`-octave `span ≤ 2` and single `6`-octave `span ≤ 5` windows under any gauge/perm).
       - `model.layers.1.mlp.down_proj.weight` at `(256, 96)`: `((112, 117), (123, 107))`,
         `|crossRatio| = 21` → minimum achievable span `≥ 11` octaves.
-/

namespace LosslessSparseInt4.NextGenCrossRatioObstruction

/-- Signed `2×2` exponent cross-ratio `(E r0 c0 + E r1 c1) - (E r0 c1 + E r1 c0)`. -/
def crossRatio (E : Nat → Nat → Int) (r0 r1 c0 c1 : Nat) : Int :=
  (E r0 c0 + E r1 c1) - (E r0 c1 + E r1 c0)

/-- Exponent matrix after applying arbitrary row/column permutations and two-sided dyadic scales. -/
def gaugePermute (E : Nat → Nat → Int) (rPerm cPerm : Nat → Nat)
    (rowScale colScale : Nat → Int) (r c : Nat) : Int :=
  E (rPerm r) (cPerm c) - rowScale r - colScale c

/-- **Theorem 1 (`exponent_cross_ratio_gauge_invariant_and_span_lower_bound`):**
    The `2×2` exponent cross-ratio is invariant under every two-sided dyadic scaling,
    and forces `2 * (hi - lo) ≥ |crossRatio|` for every enclosing window `[lo, hi]`. -/
theorem exponent_cross_ratio_gauge_invariant_and_span_lower_bound
    (E : Nat → Nat → Int) (rPerm cPerm : Nat → Nat)
    (rowScale colScale : Nat → Int) (r0 r1 c0 c1 : Nat) (lo hi : Int)
    (h00 : lo ≤ gaugePermute E rPerm cPerm rowScale colScale r0 c0 ∧
           gaugePermute E rPerm cPerm rowScale colScale r0 c0 ≤ hi)
    (h01 : lo ≤ gaugePermute E rPerm cPerm rowScale colScale r0 c1 ∧
           gaugePermute E rPerm cPerm rowScale colScale r0 c1 ≤ hi)
    (h10 : lo ≤ gaugePermute E rPerm cPerm rowScale colScale r1 c0 ∧
           gaugePermute E rPerm cPerm rowScale colScale r1 c0 ≤ hi)
    (h11 : lo ≤ gaugePermute E rPerm cPerm rowScale colScale r1 c1 ∧
           gaugePermute E rPerm cPerm rowScale colScale r1 c1 ≤ hi) :
    crossRatio (gaugePermute E rPerm cPerm rowScale colScale) r0 r1 c0 c1 =
      crossRatio E (rPerm r0) (rPerm r1) (cPerm c0) (cPerm c1) ∧
    (crossRatio E (rPerm r0) (rPerm r1) (cPerm c0) (cPerm c1)).natAbs ≤
      (2 * (hi - lo)).toNat ∧
    lo ≤ hi := by
  have hInv :
      crossRatio (gaugePermute E rPerm cPerm rowScale colScale) r0 r1 c0 c1 =
      crossRatio E (rPerm r0) (rPerm r1) (cPerm c0) (cPerm c1) := by
    unfold crossRatio gaugePermute
    omega
  refine ⟨hInv, ?_, by omega⟩
  rw [← hInv]
  unfold crossRatio
  omega

/-- Concrete `2×2` witness for `Qwen3-8B` `L0.mlp.down_proj` at `(216, 168)`. -/
def qwen3L0DownWitness : Nat → Nat → Int
  | 0, 0 => 118
  | 0, 1 => 120
  | 1, 0 => 122
  | 1, 1 => 107
  | _, _ => 0

/-- Concrete `2×2` witness for `Qwen3-8B` `L1.mlp.down_proj` at `(256, 96)`. -/
def qwen3L1DownWitness : Nat → Nat → Int
  | 0, 0 => 112
  | 0, 1 => 117
  | 1, 0 => 123
  | 1, 1 => 107
  | _, _ => 0

/-- **Theorem 2 (`qwen3_8b_single_window_obstruction_exact`):**
    Under ANY two-sided dyadic row/column scaling `(rowScale, colScale)`,
    the real `Qwen3-8B` `2×2` witness blocks force:
      - `L0.mlp.down_proj`: enclosing span `hi - lo ≥ 9` octaves (cannot fit in `3` or `6` octaves),
      - `L1.mlp.down_proj`: enclosing span `hi - lo ≥ 11` octaves (cannot fit in `3` or `6` octaves). -/
theorem qwen3_8b_single_window_obstruction_exact
    (rowScale colScale : Nat → Int) (lo hi : Int) :
    ((lo ≤ gaugePermute qwen3L0DownWitness id id rowScale colScale 0 0 ∧
      gaugePermute qwen3L0DownWitness id id rowScale colScale 0 0 ≤ hi ∧
      lo ≤ gaugePermute qwen3L0DownWitness id id rowScale colScale 0 1 ∧
      gaugePermute qwen3L0DownWitness id id rowScale colScale 0 1 ≤ hi ∧
      lo ≤ gaugePermute qwen3L0DownWitness id id rowScale colScale 1 0 ∧
      gaugePermute qwen3L0DownWitness id id rowScale colScale 1 0 ≤ hi ∧
      lo ≤ gaugePermute qwen3L0DownWitness id id rowScale colScale 1 1 ∧
      gaugePermute qwen3L0DownWitness id id rowScale colScale 1 1 ≤ hi) →
      9 ≤ hi - lo) ∧
    ((lo ≤ gaugePermute qwen3L1DownWitness id id rowScale colScale 0 0 ∧
      gaugePermute qwen3L1DownWitness id id rowScale colScale 0 0 ≤ hi ∧
      lo ≤ gaugePermute qwen3L1DownWitness id id rowScale colScale 0 1 ∧
      gaugePermute qwen3L1DownWitness id id rowScale colScale 0 1 ≤ hi ∧
      lo ≤ gaugePermute qwen3L1DownWitness id id rowScale colScale 1 0 ∧
      gaugePermute qwen3L1DownWitness id id rowScale colScale 1 0 ≤ hi ∧
      lo ≤ gaugePermute qwen3L1DownWitness id id rowScale colScale 1 1 ∧
      gaugePermute qwen3L1DownWitness id id rowScale colScale 1 1 ≤ hi) →
      11 ≤ hi - lo) := by
  constructor
  · intro ⟨h00l, h00h, h01l, h01h, h10l, h10h, h11l, h11h⟩
    have h := exponent_cross_ratio_gauge_invariant_and_span_lower_bound
      qwen3L0DownWitness id id rowScale colScale 0 1 0 1 lo hi
      ⟨h00l, h00h⟩ ⟨h01l, h01h⟩ ⟨h10l, h10h⟩ ⟨h11l, h11h⟩
    have hCR : (crossRatio qwen3L0DownWitness 0 1 0 1).natAbs = 17 := by decide
    have hBnd := h.2.1
    dsimp only [id] at hBnd
    rw [hCR] at hBnd
    omega
  · intro ⟨h00l, h00h, h01l, h01h, h10l, h10h, h11l, h11h⟩
    have h := exponent_cross_ratio_gauge_invariant_and_span_lower_bound
      qwen3L1DownWitness id id rowScale colScale 0 1 0 1 lo hi
      ⟨h00l, h00h⟩ ⟨h01l, h01h⟩ ⟨h10l, h10h⟩ ⟨h11l, h11h⟩
    have hCR : (crossRatio qwen3L1DownWitness 0 1 0 1).natAbs = 21 := by decide
    have hBnd := h.2.1
    dsimp only [id] at hBnd
    rw [hCR] at hBnd
    omega

end LosslessSparseInt4.NextGenCrossRatioObstruction
