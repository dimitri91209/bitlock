/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.UniversalStochasticSamplingSpec
  ===========================================
  Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
  backing Universal GPU-Resident Stochastic Inference (`docs/UNIVERSAL_STOCHASTIC_INFERENCE_SPEC.md`,
  `Core Rule 13`, `25` exported theorems):

    - ExactFunnel & FlashProve Top-`K` Pruning (`#1`–`#7`):
      `exact_funnel_topk_zero_divergence`, `exact_funnel_topk_zero_threshold_keeps_all`,
      `exact_funnel_topk_rep_penalty_preservation`, `exact_funnel_mixed_buffer_topk_exact`,
      `unseen_witness_downward_penalty_mixed_topk_exact`,
      `monotone_penalty_interval_topk_zero_divergence`, `fiber_perm_bijection_topk_invariance`.
    - Exact `FP32 -> Q30` RNE, Pre-`exp` `top_k`, Tie-Safe `top_p`, 16-Bit Limb Subgroup Sum &
      Tiled Parallel CDF (`#8`–`#17`):
      `fp32_mul_add_half_odd_int_corruption_counterexample`,
      `fp32ProbToQ30Rne_exp96_boundary_exact`, `rneShiftRight_nearest_even_spec`,
      `fp32ProbToQ30Rne_subnormal_cutoff_zero`, `fp32ProbToQ30Rne_bounds`,
      `post_exp_q30_topk_breaks_exact_funnel_counterexample`,
      `tie_safe_topk_topp_tie_count_exact`, `uvec2_16bit_limb_subgroup_sum_no_overflow_and_exact`,
      `cdf_shl30_gt_iff_u32_gt_shr30_exact`, `parallel_tiled_cdf_draw_exact`.
    - Speculative Rejection Sampling, `R60` Reciprocal Normalization & Tree Cascade (`#18`–`#23`):
      `speculative_rejection_sampling_distribution_exact`, `q30_argmax_remainder_exact`,
      `q30_recip_q60_one_step_exact`, `q30_accept_cross_mul_fits_u64`,
      `spec_tree_point_mass_cascade_exact`, `spec_tree_cascade_step_cancellation`.
    - Zero-Cross-Shift `64`-Bit Universal `SplitMix64` RNG Counter (`#24`–`#25`):
      `universal_rng_counter_words_fit_u32_and_u64`, `universal_rng_counter_injective`.

  Used by:
    - `gpu_vulkan/common/sample_logits_common.glsl` & `gpu_vulkan/backbone/sample_logits_*.comp`
    - `gpu_vulkan/common/stochastic_verify_common.glsl` &
      `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback{,_tree}.comp`
    - `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_{,bitnest1r_}pass2_topk_lb.comp`
    - `engine/src/common/sampling_config.rs`, `engine/src/common/prng.rs`
    - `engine/src/next_gen_runtime/stochastic_sampling.rs`

  Calls: Lean `Init` only (zero external imports).
-/

namespace BitLock.UniversalStochasticSamplingSpec

/-! ## Helper: List Sums and Duplicate-Free Cardinality (`Init`-only) -/

/-- Exact `Nat` sum of `f` over a list `xs`. -/
def sumNat {α : Type} (xs : List α) (f : α → Nat) : Nat :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumNat rest f

private theorem sumNat_congr {α : Type} (xs : List α) {f g : α → Nat}
    (h : ∀ x, x ∈ xs → f x = g x) : sumNat xs f = sumNat xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [sumNat]
    rw [h x (by simp), ih (fun y hy => h y (by simp [hy]))]

private theorem sumNat_add {α : Type} (xs : List α) (f g : α → Nat) :
    sumNat xs (fun x => f x + g x) = sumNat xs f + sumNat xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    simp only [sumNat, ih]
    omega

private theorem sumNat_append {α : Type} (xs ys : List α) (f : α → Nat) :
    sumNat (xs ++ ys) f = sumNat xs f + sumNat ys f := by
  induction xs with
  | nil => simp [sumNat]
  | cons x rest ih =>
    simp only [List.cons_append, sumNat, ih]
    omega

private theorem sumNat_mul_right {α : Type} (xs : List α) (f : α → Nat) (c : Nat) :
    sumNat xs (fun x => f x * c) = sumNat xs f * c := by
  induction xs with
  | nil => simp [sumNat]
  | cons x rest ih =>
    simp only [sumNat, ih, Nat.add_mul]

private theorem sumNat_le_const {α : Type} (xs : List α) (f : α → Nat) (bound : Nat)
    (h : ∀ x ∈ xs, f x ≤ bound) : sumNat xs f ≤ xs.length * bound := by
  induction xs with
  | nil => simp [sumNat]
  | cons x rest ih =>
    simp only [sumNat, List.length_cons, Nat.add_mul, Nat.one_mul]
    have hx := h x (by simp)
    have hr := ih (fun y hy => h y (by simp [hy]))
    omega

private theorem filter_length_add {α : Type} (xs : List α) (pred : α → Bool) :
    (xs.filter pred).length + (xs.filter (fun x => !pred x)).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases hp : pred x <;> simp [hp, List.length_cons] <;> omega

private theorem nodup_filter {α : Type} {xs : List α} (pred : α → Bool) (hn : xs.Nodup) :
    (xs.filter pred).Nodup := by
  induction xs with
  | nil => exact List.Pairwise.nil
  | cons x rest ih =>
    rw [List.nodup_cons] at hn
    cases hp : pred x <;> simp [hp]
    · exact ih hn.2
    · exact ⟨fun hmem => hn.1 hmem, ih hn.2⟩

private theorem nodup_map_of_injective {α β : Type} {f : α → β} {xs : List α}
    (hinj : ∀ a b, f a = f b → a = b) (hn : xs.Nodup) : (xs.map f).Nodup := by
  induction xs with
  | nil => exact List.Pairwise.nil
  | cons x rest ih =>
    rw [List.nodup_cons] at hn
    rw [List.map_cons, List.nodup_cons]
    refine ⟨?_, ih hn.2⟩
    intro hmem
    rcases List.mem_map.mp hmem with ⟨y, hy, hfy⟩
    exact hn.1 ((hinj y x hfy) ▸ hy)

private theorem erase_length_of_mem {α : Type} [BEq α] [LawfulBEq α] {xs : List α} {a : α}
    (ha : a ∈ xs) : xs.length = (xs.erase a).length + 1 := by
  induction xs with
  | nil => cases ha
  | cons x rest ih =>
    by_cases hxa : x = a
    · subst hxa
      simp [List.erase_cons_head]
    · have hmem : a ∈ rest := by
        cases List.mem_cons.mp ha with
        | inl h => exact absurd h.symm hxa
        | inr h => exact h
      have hne : (x == a) = false := beq_false_of_ne hxa
      simp [List.erase_cons_tail, hne, List.length_cons]
      exact ih hmem

private theorem nodup_subset_length {α : Type} [BEq α] [LawfulBEq α]
    {xs ys : List α} (hn : xs.Nodup) (hsub : ∀ x, x ∈ xs → x ∈ ys) :
    xs.length ≤ ys.length := by
  induction xs generalizing ys with
  | nil => exact Nat.zero_le _
  | cons x rest ih =>
    rw [List.nodup_cons] at hn
    have hx_in_ys : x ∈ ys := hsub x (by simp)
    have hrest_sub : ∀ z, z ∈ rest → z ∈ ys.erase x := by
      intro z hz
      have hz_ne : z ≠ x := fun h => hn.1 (h ▸ hz)
      have hz_ys : z ∈ ys := hsub z (by simp [hz])
      exact (List.mem_erase_of_ne hz_ne).mpr hz_ys
    have hle := ih hn.2 hrest_sub
    have hlen := erase_length_of_mem hx_in_ys
    simp only [List.length_cons]
    omega

/-! ## Part 1: ExactFunnel & FlashProve Top-`K` Pruning (`#1`–`#7`) -/

/-- A row `i` is in the exact `Nat`-valued top-`K` set iff strictly fewer than `K` distinct rows
    have strictly greater exact score. (Preserves all ties at the `K`-th boundary.) -/
def inTopK {α : Type} (score : α → Nat) (K : Nat) (i : α) : Prop :=
  ∀ witnesses : List α, witnesses.Nodup → (∀ j ∈ witnesses, score j > score i) →
    witnesses.length < K

/-- **Theorem 1 (`exact_funnel_topk_zero_divergence`):**
    Whenever lower/upper bounds bracket the exact score (`lb j ≤ z j ≤ ub j`) and a threshold
    `threshold` is met by at least `K` distinct rows (`witnesses.Nodup`, `length ≥ K`,
    `∀ j ∈ witnesses, threshold ≤ lb j`), **every** true top-`K` row `i` (including every
    boundary tie) satisfies `threshold ≤ ub i` and therefore survives `funnel_pass2_topk_lb`. -/
theorem exact_funnel_topk_zero_divergence {α : Type}
    (exactScore lb ub : α → Nat) (K threshold : Nat)
    (witnesses : List α)
    (hBracket : ∀ j, lb j ≤ exactScore j ∧ exactScore j ≤ ub j)
    (hNodup : witnesses.Nodup)
    (hLen : K ≤ witnesses.length)
    (hLb : ∀ j ∈ witnesses, threshold ≤ lb j) :
    ∀ i, inTopK exactScore K i → threshold ≤ ub i := by
  intro i hi
  by_cases hkeep : threshold ≤ ub i
  · exact hkeep
  · have hstrict : ∀ j ∈ witnesses, exactScore j > exactScore i := by
      intro j hj
      have h1 := hLb j hj
      have h2 := (hBracket j).1
      have h3 := (hBracket i).2
      omega
    have hlt := hi witnesses hNodup hstrict
    omega

/-- **Theorem 2 (`exact_funnel_topk_zero_threshold_keeps_all`):**
    Zero-threshold fast-exit (`threshold = 0`) never drops any row (`0` axioms). -/
theorem exact_funnel_topk_zero_threshold_keeps_all {α : Type} (ub : α → Nat) :
    ∀ i, 0 ≤ ub i :=
  fun _ => Nat.zero_le _

/-- Int-valued top-`K` predicate for raw/penalized logits. -/
def inTopKInt {α : Type} (score : α → Int) (K : Nat) (i : α) : Prop :=
  ∀ witnesses : List α, witnesses.Nodup → (∀ j ∈ witnesses, score j > score i) →
    witnesses.length < K

/-- **Theorem 3 (`exact_funnel_topk_rep_penalty_preservation`):**
    If `seen` holds at most `S` distinct penalized tokens and `penScore j = rawScore j` for every
    `j ∉ seen`, then every row in the penalized top-`K` set is either in `seen` or in the
    unpenalized top-`(K + S)` set. -/
theorem exact_funnel_topk_rep_penalty_preservation {α : Type} [BEq α] [LawfulBEq α]
    (rawScore penScore : α → Int) (seen : List α) (K S : Nat)
    (hSeenLen : seen.length ≤ S)
    (hUnchanged : ∀ j, j ∉ seen → penScore j = rawScore j) :
    ∀ i, inTopKInt penScore K i → i ∈ seen ∨ inTopKInt rawScore (K + S) i := by
  intro i hPenTopK
  by_cases hi : i ∈ seen
  · exact Or.inl hi
  · refine Or.inr ?_
    intro ws hNodup hGt
    let pred : α → Bool := fun x => decide (x ∈ seen)
    let wsSeen := ws.filter pred
    let wsUnseen := ws.filter (fun x => !pred x)
    have hSplit : wsSeen.length + wsUnseen.length = ws.length := filter_length_add ws pred
    have hSeenBound : wsSeen.length ≤ S := by
      have hSub : ∀ x, x ∈ wsSeen → x ∈ seen := fun x hx =>
        of_decide_eq_true (List.mem_filter.mp hx).2
      exact Nat.le_trans (nodup_subset_length (nodup_filter pred hNodup) hSub) hSeenLen
    have hUnseenGt : ∀ j ∈ wsUnseen, penScore j > penScore i := by
      intro j hj
      have hjPair := List.mem_filter.mp hj
      have hjNotSeen : j ∉ seen := by
        intro hmem
        have : pred j = true := decide_eq_true hmem
        have : (!pred j) = false := by simp [this]
        rw [this] at hjPair
        cases hjPair.2
      rw [hUnchanged j hjNotSeen, hUnchanged i hi]
      exact hGt j hjPair.1
    have hUnseenLt : wsUnseen.length < K :=
      hPenTopK wsUnseen (nodup_filter (fun x => !pred x) hNodup) hUnseenGt
    omega

/-- **Theorem 5 (`unseen_witness_downward_penalty_mixed_topk_exact`):**
    Excluding `seen_row_bitmap` rows from Phase 0 (`funnel_pass2_topk_lb` /
    `funnel_bitnest1r_pass2_topk_lb`) while running Phase 1 unchanged (`threshold ≤ ub j`)
    preserves `100%` of penalized top-`K` rows (seen OR unseen) in the in-place mixed buffer
    under downward-only penalties (`rep >= 1`, `freq >= 0`, `pres >= 0`, `bias == 0`) for any
    number of seen tokens (`0` `K + S > 64` cliff, `0` `surv_buf` indirection). -/
theorem unseen_witness_downward_penalty_mixed_topk_exact {α : Type}
    (exactScore draftScore lb ub : α → Int)
    (pen : α → Int → Int) (isSeen : α → Bool)
    (K : Nat) (threshold : Int) (witnesses : List α)
    (hBracket : ∀ j, lb j ≤ exactScore j ∧ exactScore j ≤ ub j)
    (hDraftUb : ∀ j, draftScore j ≤ ub j)
    (hPenUnseen : ∀ j x, isSeen j = false → pen j x = x)
    (hPenDownward : ∀ j x, pen j x ≤ x)
    (hNodup : witnesses.Nodup)
    (hLen : K ≤ witnesses.length)
    (hWitUnseen : ∀ w ∈ witnesses, isSeen w = false)
    (hWitLb : ∀ w ∈ witnesses, threshold ≤ lb w) :
    let mixedRaw := fun j => if threshold ≤ ub j then exactScore j else draftScore j
    let penExact := fun j => pen j (exactScore j)
    let penMixed := fun j => pen j (mixedRaw j)
    ∀ i, inTopKInt penMixed K i ↔ inTopKInt penExact K i := by
  intro mixedRaw penExact penMixed i
  have hWitExact : ∀ w ∈ witnesses, threshold ≤ penExact w := fun w hw => by
    simp only [penExact, hPenUnseen w (exactScore w) (hWitUnseen w hw)]
    exact Int.le_trans (hWitLb w hw) (hBracket w).1
  have hWitMixed : ∀ w ∈ witnesses, threshold ≤ penMixed w := fun w hw => by
    have hEx : threshold ≤ exactScore w := Int.le_trans (hWitLb w hw) (hBracket w).1
    have hUb : threshold ≤ ub w := Int.le_trans hEx (hBracket w).2
    simp only [penMixed, mixedRaw, hUb, ↓reduceIte, hPenUnseen w (exactScore w) (hWitUnseen w hw)]
    exact hEx
  have hPenExactLeUb : ∀ j, penExact j ≤ ub j := fun j =>
    Int.le_trans (hPenDownward j (exactScore j)) (hBracket j).2
  have hPenMixedLeUb : ∀ j, penMixed j ≤ ub j := fun j => by
    apply Int.le_trans (hPenDownward j (mixedRaw j))
    by_cases hj : threshold ≤ ub j <;> simp only [mixedRaw, hj, ↓reduceIte]
    · exact (hBracket j).2
    · exact hDraftUb j
  constructor
  · intro hMixedTopK
    have hiGe : threshold ≤ penMixed i := by
      by_cases h : threshold ≤ penMixed i
      · exact h
      · exfalso
        have := hMixedTopK witnesses hNodup (fun w hw => by have := hWitMixed w hw; omega)
        omega
    have hiSurv : threshold ≤ ub i := Int.le_trans hiGe (hPenMixedLeUb i)
    have hiEq : penMixed i = penExact i := by simp [penMixed, penExact, mixedRaw, hiSurv]
    intro ws hWsNodup hWsGt
    apply hMixedTopK ws hWsNodup
    intro j hj
    have hjExactGt := hWsGt j hj
    have hjSurv : threshold ≤ ub j := by have := hPenExactLeUb j; omega
    simp only [penMixed, mixedRaw, hjSurv, ↓reduceIte]
    change penExact j > penMixed i
    omega
  · intro hExactTopK
    have hiGe : threshold ≤ penExact i := by
      by_cases h : threshold ≤ penExact i
      · exact h
      · exfalso
        have := hExactTopK witnesses hNodup (fun w hw => by have := hWitExact w hw; omega)
        omega
    have hiSurv : threshold ≤ ub i := Int.le_trans hiGe (hPenExactLeUb i)
    have hiEq : penMixed i = penExact i := by simp [penMixed, penExact, mixedRaw, hiSurv]
    intro ws hWsNodup hWsGt
    apply hExactTopK ws hWsNodup
    intro j hj
    have hjMixedGt := hWsGt j hj
    have hjSurv : threshold ≤ ub j := by have := hPenMixedLeUb j; omega
    simp only [penMixed, mixedRaw, hjSurv, hiSurv, ↓reduceIte] at hjMixedGt
    exact hjMixedGt

/-- **Theorem 4 (`exact_funnel_mixed_buffer_topk_exact`):**
    Leaving Pass-1 `draftScore` un-cleared in `draft_logits_buf` for pruned rows (`ub j < threshold`)
    while Pass-3 writes `exactScore` in place for survivors (`threshold ≤ ub j`) never spoofs any
    pruned row into `top_k`: `inTopKInt mixed K i ↔ inTopKInt exactScore K i` (`0` buffer clear). -/
theorem exact_funnel_mixed_buffer_topk_exact {α : Type}
    (exactScore draftScore lb ub : α → Int) (K : Nat) (threshold : Int)
    (witnesses : List α)
    (hBracket : ∀ j, lb j ≤ exactScore j ∧ exactScore j ≤ ub j)
    (hDraftUb : ∀ j, draftScore j ≤ ub j)
    (hNodup : witnesses.Nodup)
    (hLen : K ≤ witnesses.length)
    (hLb : ∀ w ∈ witnesses, threshold ≤ lb w) :
    let mixed := fun j => if threshold ≤ ub j then exactScore j else draftScore j
    ∀ i, inTopKInt mixed K i ↔ inTopKInt exactScore K i :=
  unseen_witness_downward_penalty_mixed_topk_exact exactScore draftScore lb ub
    (fun _ x => x) (fun _ => false) K threshold witnesses
    hBracket hDraftUb (fun _ _ _ => rfl) (fun _ _ => Int.le_refl _)
    hNodup hLen (fun _ _ => rfl) hLb

/-- **Theorem 6 (`monotone_penalty_interval_topk_zero_divergence`):**
    Directed `[penFloor(lb), penCeil(ub)]` interval bracketing preserves top-`K` for arbitrary
    monotone logit transforms (`0 < rep < 1`, negative `freq`/`pres`, non-zero `logit_bias`). -/
theorem monotone_penalty_interval_topk_zero_divergence {α : Type}
    (exactScore lb ub : α → Int)
    (pen penFloor penCeil : α → Int → Int)
    (K : Nat) (threshold : Int) (witnesses : List α)
    (hBracket : ∀ j, lb j ≤ exactScore j ∧ exactScore j ≤ ub j)
    (hMono : ∀ j x y, x ≤ y → pen j x ≤ pen j y)
    (hFloorCeil : ∀ j, penFloor j (lb j) ≤ pen j (lb j) ∧ pen j (ub j) ≤ penCeil j (ub j))
    (hNodup : witnesses.Nodup)
    (hLen : K ≤ witnesses.length)
    (hLb : ∀ w ∈ witnesses, threshold ≤ penFloor w (lb w)) :
    ∀ i, inTopKInt (fun j => pen j (exactScore j)) K i → threshold ≤ penCeil i (ub i) := by
  intro i hi
  by_cases hkeep : threshold ≤ penCeil i (ub i)
  · exact hkeep
  · have hstrict : ∀ w ∈ witnesses, pen w (exactScore w) > pen i (exactScore i) := by
      intro w hw
      have h1 := hLb w hw
      have h2 := (hFloorCeil w).1
      have h3 := hMono w (lb w) (exactScore w) (hBracket w).1
      have h4 := hMono i (exactScore i) (ub i) (hBracket i).2
      have h5 := (hFloorCeil i).2
      omega
    have hlt := hi witnesses hNodup hstrict
    omega

/-- **Theorem 7 (`fiber_perm_bijection_topk_invariance`):**
    Bijective `lm_head_fiber_perm_u32` (`Row ↔ Token`) preserves `inTopKInt` identically
    (`0` `vocab * 4 B` D2H or scratch unpermute buffer). -/
theorem fiber_perm_bijection_topk_invariance {Row Token : Type}
    (perm : Row → Token) (invPerm : Token → Row)
    (hLeft : ∀ r, invPerm (perm r) = r)
    (hRight : ∀ t, perm (invPerm t) = t)
    (score : Token → Int) (K : Nat) (r : Row) :
    inTopKInt (fun row => score (perm row)) K r ↔ inTopKInt score K (perm r) := by
  have hPermInj : ∀ a b, perm a = perm b → a = b := fun a b h => by
    have := congrArg invPerm h
    simpa [hLeft] using this
  have hInvInj : ∀ a b, invPerm a = invPerm b → a = b := fun a b h => by
    have := congrArg perm h
    simpa [hRight] using this
  constructor
  · intro hRow ws hNodup hGt
    have hMapNodup := nodup_map_of_injective hInvInj hNodup
    have hMapGt : ∀ j ∈ ws.map invPerm, score (perm j) > score (perm r) := by
      intro j hj
      rcases List.mem_map.mp hj with ⟨t, ht, rfl⟩
      rw [hRight t]
      exact hGt t ht
    have hLt := hRow (ws.map invPerm) hMapNodup hMapGt
    simpa [List.length_map] using hLt
  · intro hTok ws hNodup hGt
    have hMapNodup := nodup_map_of_injective hPermInj hNodup
    have hMapGt : ∀ t ∈ ws.map perm, score t > score (perm r) := by
      intro t ht
      rcases List.mem_map.mp ht with ⟨row, hrow, rfl⟩
      exact hGt row hrow
    have hLt := hTok (ws.map perm) hMapNodup hMapGt
    simpa [List.length_map] using hLt

/-! ## Part 2: Exact `FP32 -> Q30` RNE, Pre-`exp` `top_k`, Tie-Safe `top_p`, 16-Bit Limb Sum & Tiled CDF (`#8`–`#17`) -/

/-- Exact Q30 total probability denominator `2^30`. -/
def Q30_ONE : Nat := 1073741824

/-- Pure-integer round-to-nearest-even right shift by `sh` bits (`0` float arithmetic). -/
def rneShiftRight (m sh : Nat) : Nat :=
  if sh = 0 then m
  else
    let q := m / (2 ^ sh)
    let rem := m % (2 ^ sh)
    let half := 2 ^ (sh - 1)
    if rem > half || (rem == half && q % 2 == 1) then q + 1 else q

/-- Exact IEEE-754 `FP32` `(signBit, exp8, mant23)` -> `Q30` (`[0, 2^30]`) RNE conversion
    matching `f32_prob_bits_to_q30_rne` in Rust and GLSL. -/
def fp32ProbToQ30Rne (signBit exp8 mant23 : Nat) : Nat :=
  if signBit ≠ 0 || (exp8 == 0 && mant23 == 0) then 0
  else if exp8 ≥ 127 then Q30_ONE
  else if exp8 ≤ 95 then 0
  else
    let sig24 := 8388608 + mant23
    if exp8 ≥ 120 then sig24 * (2 ^ (exp8 - 120))
    else rneShiftRight sig24 (120 - exp8)

/-- IEEE-754 `FP32` round-to-nearest-even of `n + 1/2` for an integer `n ∈ [2^23, 2^24)` where
    `FP32` ULP is `1`: even `n` stays `n`, odd `n` rounds up to `n + 1`. -/
def fp32AddHalfUlp1Rne (n : Nat) : Nat :=
  if n % 2 == 1 then n + 1 else n

/-- **Theorem 8 (`fp32_mul_add_half_odd_int_corruption_counterexample`):**
    Concrete witness (`exp8 = 120`, `mant23 = 1`: exact `prob * 2^30 = 8,388,609`) refuting
    `uint(prob * 1073741824.0 + 0.5)`, which corrupts `8,388,609` to `8,388,610` (`0` axioms). -/
theorem fp32_mul_add_half_odd_int_corruption_counterexample :
    fp32ProbToQ30Rne 0 120 1 = 8388609 ∧
    fp32AddHalfUlp1Rne 8388609 = 8388610 ∧
    fp32AddHalfUlp1Rne 8388609 ≠ fp32ProbToQ30Rne 0 120 1 := by
  refine ⟨rfl, rfl, ?_⟩
  intro h
  cases h

/-- **Theorem 9 (`fp32ProbToQ30Rne_exp96_boundary_exact`):**
    Certifies exact `exp8 = 96` (`shift = 24`) halfway boundary: `mant23 = 0 -> 0` (tie-to-even),
    `mant23 = 1 -> 1` (`0` axioms). -/
theorem fp32ProbToQ30Rne_exp96_boundary_exact :
    fp32ProbToQ30Rne 0 96 0 = 0 ∧ fp32ProbToQ30Rne 0 96 1 = 1 :=
  ⟨rfl, rfl⟩

/-- **Theorem 10 (`rneShiftRight_nearest_even_spec`):**
    Certifies `2 * |2^sh * q - m| ≤ 2^sh` and tie-to-even `2 * |2^sh * q - m| = 2^sh → q % 2 = 0`
    for all `m : Nat` and `sh ≥ 1`. -/
theorem rneShiftRight_nearest_even_spec (m sh : Nat) (hSh : sh ≥ 1) :
    let q := rneShiftRight m sh
    let d := 2 ^ sh
    let dist := Int.natAbs (((d * q : Nat) : Int) - (m : Int))
    2 * dist ≤ d ∧ (2 * dist = d → q % 2 = 0) := by
  have hd : 2 ^ sh = 2 * 2 ^ (sh - 1) := by
    cases sh with
    | zero => omega
    | succ k => simp [Nat.pow_succ, Nat.mul_comm]
  have hDiv := Nat.div_add_mod m (2 ^ sh)
  have hModLt : m % 2 ^ sh < 2 ^ sh := Nat.mod_lt m (Nat.two_pow_pos sh)
  dsimp only [rneShiftRight]
  rw [ite_eq_right (fun h => absurd h (by omega : sh ≠ 0))]
  by_cases hUp : (decide (m % 2 ^ sh > 2 ^ (sh - 1)) ||
      (m % 2 ^ sh == 2 ^ (sh - 1) && m / 2 ^ sh % 2 == 1)) = true
  · simp only [hUp, ↓reduceIte]
    have hCases : m % 2 ^ sh > 2 ^ (sh - 1) ∨ (m % 2 ^ sh = 2 ^ (sh - 1) ∧ m / 2 ^ sh % 2 = 1) := by
      simpa [Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] using hUp
    have hDist : 2 ^ sh * (m / 2 ^ sh + 1) = 2 ^ sh * (m / 2 ^ sh) + 2 ^ sh := by
      rw [Nat.mul_add, Nat.mul_one]
    have hAbs : Int.natAbs (((2 ^ sh * (m / 2 ^ sh + 1) : Nat) : Int) - (m : Int)) =
        2 ^ sh - m % 2 ^ sh := by
      have : ((2 ^ sh * (m / 2 ^ sh + 1) : Nat) : Int) - (m : Int) =
          ((2 ^ sh - m % 2 ^ sh : Nat) : Int) := by omega
      rw [this, Int.natAbs_natCast]
    rw [hAbs]
    rcases hCases with hGt | ⟨hEq, hOdd⟩
    · exact ⟨by omega, by omega⟩
    · exact ⟨by omega, fun _ => by omega⟩
  · have hFalse : (decide (m % 2 ^ sh > 2 ^ (sh - 1)) ||
        (m % 2 ^ sh == 2 ^ (sh - 1) && m / 2 ^ sh % 2 == 1)) = false := by
      cases h : (decide (m % 2 ^ sh > 2 ^ (sh - 1)) ||
          (m % 2 ^ sh == 2 ^ (sh - 1) && m / 2 ^ sh % 2 == 1))
      · rfl
      · exact absurd h hUp
    simp only [hFalse, Bool.false_eq_true, ↓reduceIte]
    have hNotGt : ¬ (m % 2 ^ sh > 2 ^ (sh - 1)) := fun hg => by
      have : (decide (m % 2 ^ sh > 2 ^ (sh - 1)) ||
          (m % 2 ^ sh == 2 ^ (sh - 1) && m / 2 ^ sh % 2 == 1)) = true := by simp [hg]
      rw [hFalse] at this; cases this
    have hNotTieOdd : ¬ (m % 2 ^ sh = 2 ^ (sh - 1) ∧ m / 2 ^ sh % 2 = 1) := fun ⟨he, ho⟩ => by
      have : (decide (m % 2 ^ sh > 2 ^ (sh - 1)) ||
          (m % 2 ^ sh == 2 ^ (sh - 1) && m / 2 ^ sh % 2 == 1)) = true := by simp [he, ho]
      rw [hFalse] at this; cases this
    have hAbs : Int.natAbs (((2 ^ sh * (m / 2 ^ sh) : Nat) : Int) - (m : Int)) = m % 2 ^ sh := by
      have : ((2 ^ sh * (m / 2 ^ sh) : Nat) : Int) - (m : Int) = -((m % 2 ^ sh : Nat) : Int) := by
        omega
      rw [this, Int.natAbs_neg, Int.natAbs_natCast]
    rw [hAbs]
    exact ⟨by omega, fun hTie => by omega⟩

/-- **Theorem 11 (`fp32ProbToQ30Rne_subnormal_cutoff_zero`):**
    Certifies `prob * 2^30 < 1/2` (represented as exact integer significand comparison
    `(8388608 + mant23) * 2^exp8 < 2^119` for normals and `mant23 < 2^118` for subnormals)
    and `fp32ProbToQ30Rne 0 exp8 mant23 = 0` for all `exp8 ≤ 95, mant23 < 2^23`. -/
theorem fp32ProbToQ30Rne_subnormal_cutoff_zero (exp8 mant23 : Nat)
    (hExp : exp8 ≤ 95) (hMant : mant23 < 8388608) :
    fp32ProbToQ30Rne 0 exp8 mant23 = 0 ∧
    (8388608 + mant23) * 2 ^ exp8 < 2 ^ 119 := by
  constructor
  · unfold fp32ProbToQ30Rne
    by_cases hZero : exp8 = 0 ∧ mant23 = 0
    · rcases hZero with ⟨rfl, rfl⟩; rfl
    · have hNot127 : ¬ (exp8 ≥ 127) := by omega
      simp [hNot127, hExp]
  · have hPow : 2 ^ exp8 ≤ 2 ^ 95 := Nat.pow_le_pow_right (by omega) hExp
    have hMul : (8388608 + mant23) * 2 ^ exp8 ≤ (8388608 + 8388607) * 2 ^ 95 :=
      Nat.mul_le_mul (by omega) hPow
    have hBound : (8388608 + 8388607) * 2 ^ 95 < 2 ^ 119 := by decide
    exact Nat.lt_of_le_of_lt hMul hBound

/-- **Theorem 12 (`fp32ProbToQ30Rne_bounds`):**
    Certifies `0 ≤ fp32ProbToQ30Rne ≤ 2^30` across all `(signBit, exp8, mant23)` with `mant23 < 2^23`. -/
theorem fp32ProbToQ30Rne_bounds (signBit exp8 mant23 : Nat) (hMant : mant23 < 8388608) :
    fp32ProbToQ30Rne signBit exp8 mant23 ≤ Q30_ONE := by
  unfold fp32ProbToQ30Rne
  split
  · exact Nat.zero_le _
  · split
    · exact Nat.le_refl _
    · split
      · exact Nat.zero_le _
      · rename_i _ hLt127 hGt95
        split
        · rename_i hGe120
          have hExpSub : exp8 - 120 ≤ 6 := by omega
          have hPow : 2 ^ (exp8 - 120) ≤ 2 ^ 6 := Nat.pow_le_pow_right (by omega) hExpSub
          have hMul : (8388608 + mant23) * 2 ^ (exp8 - 120) ≤ (8388608 + 8388607) * 2 ^ 6 :=
            Nat.mul_le_mul (by omega) hPow
          dsimp only [Q30_ONE]
          omega
        · rename_i hLt120
          have hSh : 120 - exp8 ≥ 1 := by omega
          dsimp only [rneShiftRight, Q30_ONE]
          rw [ite_eq_right (fun h => absurd h (by omega : 120 - exp8 ≠ 0))]
          have hDiv : (8388608 + mant23) / 2 ^ (120 - exp8) ≤ (8388608 + 8388607) / 2 := by
            have hGe2 : 2 ≤ 2 ^ (120 - exp8) := by
              have := Nat.pow_le_pow_right (by omega : 0 < 2) hSh
              simpa using this
            exact Nat.le_trans (Nat.div_le_div_left hGe2 (by omega)) (Nat.div_le_div_right (by omega))
          split <;> omega

/-- **Theorem 13 (`post_exp_q30_topk_breaks_exact_funnel_counterexample`):**
    Concrete witness (`0` axioms) proving ranking `top_k` after `exp -> w_q30` breaks `ExactFunnel`
    via tie-break inversion: `z[100] > z[5]` so pre-`exp` `ExactFunnel` keeps `{0, 100}` and prunes
    `5`, whereas post-`exp` `q[100] == q[5]` selects `{0, 5}` by ascending `token_id`. -/
theorem post_exp_q30_topk_breaks_exact_funnel_counterexample :
    let z0 := 1000
    let z5 := 900
    let z100 := 901
    let q0 := Q30_ONE
    let q5 := 500000000
    let q100 := 500000000
    let preExpWinner2 := if z100 > z5 then 100 else 5
    let postExpWinner2 := if q100 > q5 then 100 else if q5 > q100 then 5 else 5
    z0 > z100 ∧ z100 > z5 ∧ q0 > q100 ∧ q100 = q5 ∧ preExpWinner2 ≠ postExpWinner2 := by
  refine ⟨Nat.le_add_left 902 98, Nat.le_refl 901, Nat.le_add_left 500000001 573741823, rfl, ?_⟩
  intro h; cases h

/-- **Theorem 14 (`tie_safe_topk_topp_tie_count_exact`):**
    Certifies `minTiesForTopP = ceil((targetMass - strictMass) / cutoff)` is the unique minimal
    count of tied `w == cutoff` tokens reaching `targetMass` (`0` full-vocab sort). -/
theorem tie_safe_topk_topp_tie_count_exact (strictMass targetMass cutoff : Nat)
    (hStrictLt : strictMass < targetMass) (hCutPos : cutoff > 0) :
    let need := (targetMass - strictMass + cutoff - 1) / cutoff
    need ≥ 1 ∧
    strictMass + need * cutoff ≥ targetMass ∧
    ∀ t, t < need → strictMass + t * cutoff < targetMass := by
  intro need
  have hDiffPos : targetMass - strictMass ≥ 1 := by omega
  have hNumGe : targetMass - strictMass + cutoff - 1 ≥ cutoff := by omega
  have hNeedGe1 : need ≥ 1 := by
    have := Nat.div_le_div_right (c := cutoff) hNumGe
    rw [Nat.div_self hCutPos] at this
    exact this
  have hDivMod := Nat.div_add_mod (targetMass - strictMass + cutoff - 1) cutoff
  have hModLt := Nat.mod_lt (targetMass - strictMass + cutoff - 1) hCutPos
  have hReach : strictMass + need * cutoff ≥ targetMass := by
    have : cutoff * need = need * cutoff := Nat.mul_comm cutoff need
    dsimp only [need] at *
    omega
  refine ⟨hNeedGe1, hReach, ?_⟩
  intro t ht
  have htLe : t + 1 ≤ need := ht
  have hMulLe : (t + 1) * cutoff ≤ need * cutoff := Nat.mul_le_mul_right cutoff htLe
  have hCeilLe : need * cutoff ≤ targetMass - strictMass + cutoff - 1 := by
    have : cutoff * need = need * cutoff := Nat.mul_comm cutoff need
    dsimp only [need] at *
    omega
  have hStep : (t + 1) * cutoff = t * cutoff + cutoff := by
    rw [Nat.add_mul, Nat.one_mul]
  omega

/-- **Theorem 15 (`uvec2_16bit_limb_subgroup_sum_no_overflow_and_exact`):**
    Certifies 16-bit limb-split `subgroupAdd` (`SG ≤ 128`, including Adreno `Wave128`) never
    overflows `u32` (`≤ 8,388,480 < 2^32`, `0` `subgroupShuffle`) and reconstructs exact `u64`
    sums identically across all subgroup sizes. -/
theorem uvec2_16bit_limb_subgroup_sum_no_overflow_and_exact (xs : List Nat)
    (hSg : xs.length ≤ 128) (hU64 : ∀ x ∈ xs, x < 18446744073709551616) :
    let s0 := sumNat xs (fun x => x % 65536)
    let s1 := sumNat xs (fun x => (x / 65536) % 65536)
    let s2 := sumNat xs (fun x => (x / 4294967296) % 65536)
    let s3 := sumNat xs (fun x => x / 281474976710656)
    s0 ≤ 8388480 ∧ s1 ≤ 8388480 ∧ s2 ≤ 8388480 ∧ s3 ≤ 8388480 ∧
    s0 + s1 * 65536 + s2 * 4294967296 + s3 * 281474976710656 = sumNat xs id := by
  intro s0 s1 s2 s3
  have hLimb0 : s0 ≤ 8388480 := by
    have h1 := sumNat_le_const xs (fun x => x % 65536) 65535 (fun x _ => by omega)
    have h2 : xs.length * 65535 ≤ 128 * 65535 := Nat.mul_le_mul_right 65535 hSg
    omega
  have hLimb1 : s1 ≤ 8388480 := by
    have h1 := sumNat_le_const xs (fun x => (x / 65536) % 65536) 65535 (fun x _ => by omega)
    have h2 : xs.length * 65535 ≤ 128 * 65535 := Nat.mul_le_mul_right 65535 hSg
    omega
  have hLimb2 : s2 ≤ 8388480 := by
    have h1 := sumNat_le_const xs (fun x => (x / 4294967296) % 65536) 65535 (fun x _ => by omega)
    have h2 : xs.length * 65535 ≤ 128 * 65535 := Nat.mul_le_mul_right 65535 hSg
    omega
  have hLimb3 : s3 ≤ 8388480 := by
    have h1 := sumNat_le_const xs (fun x => x / 281474976710656) 65535 (fun x hx => by
      have := hU64 x hx; omega)
    have h2 : xs.length * 65535 ≤ 128 * 65535 := Nat.mul_le_mul_right 65535 hSg
    omega
  refine ⟨hLimb0, hLimb1, hLimb2, hLimb3, ?_⟩
  rw [← sumNat_mul_right xs _ 65536, ← sumNat_mul_right xs _ 4294967296,
      ← sumNat_mul_right xs _ 281474976710656]
  rw [← sumNat_add, ← sumNat_add, ← sumNat_add]
  apply sumNat_congr xs
  intro x hx
  have := hU64 x hx
  dsimp only [id]
  omega

/-- **Theorem 16 (`cdf_shl30_gt_iff_u32_gt_shr30_exact`):**
    Certifies `(cum * 2^30 > rhs) ↔ (cum > rhs / 2^30)` for all `cum, rhs : Nat`, reducing
    workgroup-parallel residual/bonus CDF comparisons to pure 32-bit `uint`. -/
theorem cdf_shl30_gt_iff_u32_gt_shr30_exact (cum rhs : Nat) :
    cum * Q30_ONE > rhs ↔ cum > rhs / Q30_ONE := by
  have hPos : Q30_ONE > 0 := by decide
  have hDivMod := Nat.div_add_mod rhs Q30_ONE
  have hModLt := Nat.mod_lt rhs hPos
  have hComm1 : Q30_ONE * (rhs / Q30_ONE) = (rhs / Q30_ONE) * Q30_ONE := Nat.mul_comm _ _
  constructor
  · intro hGt
    by_cases h : cum > rhs / Q30_ONE
    · exact h
    · exfalso
      have hMul : cum * Q30_ONE ≤ (rhs / Q30_ONE) * Q30_ONE :=
        Nat.mul_le_mul_right Q30_ONE (Nat.le_of_not_lt h)
      omega
  · intro hGt
    have hMul : (rhs / Q30_ONE + 1) * Q30_ONE ≤ cum * Q30_ONE :=
      Nat.mul_le_mul_right Q30_ONE hGt
    have hDist : (rhs / Q30_ONE + 1) * Q30_ONE = (rhs / Q30_ONE) * Q30_ONE + Q30_ONE := by
      rw [Nat.add_mul, Nat.one_mul]
    omega

/-- Single-lane serial ascending CDF scan returning the first index where `cum + w > thresh`. -/
def serialCdfScan (base cum thresh fallback : Nat) : List Nat → Nat
  | [] => fallback
  | w :: rest =>
    if w > 0 then
      if cum + w > thresh then base
      else serialCdfScan (base + 1) (cum + w) thresh base rest
    else
      serialCdfScan (base + 1) cum thresh fallback rest

/-- Workgroup-parallel contiguous-tile CDF scan skipping non-winning tiles via `tile_sum` and
    scanning only the unique winning tile serially in ascending `orig_token_id` order. -/
def tiledCdfScan (base cum thresh fallback : Nat) : List (List Nat) → Nat
  | [] => fallback
  | tile :: rest =>
    let tileSum := sumNat tile id
    if cum + tileSum > thresh then
      serialCdfScan base cum thresh fallback tile
    else
      tiledCdfScan (base + tile.length) (cum + tileSum) thresh fallback rest

private theorem serialCdfScan_indep_fallback (xs : List Nat) (base cum thresh fb1 fb2 : Nat)
    (hCumLe : cum ≤ thresh) (hCross : cum + sumNat xs id > thresh) :
    serialCdfScan base cum thresh fb1 xs = serialCdfScan base cum thresh fb2 xs := by
  induction xs generalizing base cum fb1 fb2 with
  | nil => simp [sumNat] at hCross; exfalso; omega
  | cons w rest ih =>
    simp only [sumNat, id] at hCross
    simp only [serialCdfScan]
    by_cases hw : w > 0
    · simp only [hw, ↓reduceIte]
    · simp only [hw, ↓reduceIte]
      have hw0 : w = 0 := by omega
      exact ih (base + 1) cum fb1 fb2 hCumLe (by omega)

private theorem serialCdfScan_append_of_cross_left (xs ys : List Nat) (base cum thresh fb : Nat)
    (hCumLe : cum ≤ thresh) (hCross : cum + sumNat xs id > thresh) :
    serialCdfScan base cum thresh fb (xs ++ ys) = serialCdfScan base cum thresh fb xs := by
  induction xs generalizing base cum fb with
  | nil => simp [sumNat] at hCross; exfalso; omega
  | cons w rest ih =>
    simp only [sumNat, id] at hCross
    simp only [List.cons_append, serialCdfScan]
    by_cases hw : w > 0
    · simp only [hw, ↓reduceIte]
      by_cases hHit : cum + w > thresh
      · simp [hHit]
      · simp only [hHit, ↓reduceIte]
        exact ih (base + 1) (cum + w) base (by omega) (by omega)
    · simp only [hw, ↓reduceIte]
      have hw0 : w = 0 := by omega
      exact ih (base + 1) cum fb hCumLe (by omega)

private theorem serialCdfScan_append_of_no_cross_left (xs ys : List Nat) (base cum thresh fb1 fb2 : Nat)
    (hNoCross : cum + sumNat xs id ≤ thresh) (hCrossRight : cum + sumNat xs id + sumNat ys id > thresh) :
    serialCdfScan base cum thresh fb1 (xs ++ ys) =
      serialCdfScan (base + xs.length) (cum + sumNat xs id) thresh fb2 ys := by
  induction xs generalizing base cum fb1 with
  | nil =>
    simp only [List.nil_append, List.length_nil, sumNat, Nat.add_zero] at *
    exact serialCdfScan_indep_fallback ys base cum thresh fb1 fb2 hNoCross hCrossRight
  | cons w rest ih =>
    simp only [sumNat, id] at hNoCross hCrossRight
    simp only [List.cons_append, List.length_cons, sumNat, id, serialCdfScan]
    by_cases hw : w > 0
    · have hNotHit : ¬ (cum + w > thresh) := by omega
      simp only [hw, hNotHit, ↓reduceIte]
      have := ih (base + 1) (cum + w) base (by omega) (by omega)
      simpa [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using this
    · have hw0 : w = 0 := by omega
      simp only [hw, ↓reduceIte]
      have := ih (base + 1) cum fb1 (by omega) (by omega)
      simpa [hw0, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm] using this

/-- **Theorem 17 (`parallel_tiled_cdf_draw_exact`):**
    Workgroup-parallel contiguous-tile CDF scan (`WG ∈ {64, 128, 256}`, `SG ∈ {8..128}`, arbitrary
    tile partition including ragged last tile) returns the **exact same token ID** as single-lane
    `0..V` serial scan whenever cumulative mass crosses `thresh` starting from `cum ≤ thresh`. -/
theorem parallel_tiled_cdf_draw_exact (tiles : List (List Nat)) (base cum thresh fallback : Nat)
    (hCumLe : cum ≤ thresh) (hCross : cum + sumNat tiles.flatten id > thresh) :
    tiledCdfScan base cum thresh fallback tiles =
      serialCdfScan base cum thresh fallback tiles.flatten := by
  induction tiles generalizing base cum with
  | nil =>
    simp [List.flatten, sumNat] at hCross
    exfalso
    omega
  | cons tile rest ih =>
    simp only [List.flatten_cons] at hCross ⊢
    rw [sumNat_append] at hCross
    simp only [tiledCdfScan]
    by_cases hHit : cum + sumNat tile id > thresh
    · simp only [hHit, ↓reduceIte]
      exact (serialCdfScan_append_of_cross_left tile rest.flatten base cum thresh fallback
        hCumLe hHit).symm
    · simp only [hHit, ↓reduceIte]
      have hNoCross : cum + sumNat tile id ≤ thresh := Nat.le_of_not_lt hHit
      have hRestCross : (cum + sumNat tile id) + sumNat rest.flatten id > thresh := by omega
      rw [ih (base + tile.length) (cum + sumNat tile id) hNoCross hRestCross]
      exact (serialCdfScan_append_of_no_cross_left tile rest.flatten base cum thresh
        fallback fallback hNoCross hRestCross).symm

/-! ## Part 3: Speculative Rejection Sampling, `R60` Reciprocal & Tree Cascade (`#18`–`#23`) -/

/-- **Theorem 18 (`speculative_rejection_sampling_distribution_exact`):**
    Pure-`Nat` cross-multiplied Leviathan/Chen marginal identity over any finite vocabulary
    list `vocab` with normalized integer masses `sumNat vocab p = Z` and `sumNat vocab q = Z`. -/
theorem speculative_rejection_sampling_distribution_exact {α : Type}
    (vocab : List α) (p q : α → Nat) (Z : Nat)
    (hpSum : sumNat vocab p = Z)
    (hqSum : sumNat vocab q = Z) :
    let m := fun v => min (q v) (p v)
    let zRej := sumNat vocab (fun v => q v - m v)
    let zRes := sumNat vocab (fun v => p v - m v)
    zRej = zRes ∧ ∀ v, m v * zRes + zRej * (p v - m v) = p v * zRes := by
  intro m zRej zRes
  have hMinRes : sumNat vocab m + zRes = Z := by
    have hEq := sumNat_add vocab m (fun v => p v - m v)
    have hPt : sumNat vocab (fun v => m v + (p v - m v)) = sumNat vocab p :=
      sumNat_congr vocab (fun v _ => by
        change min (q v) (p v) + (p v - min (q v) (p v)) = p v
        omega)
    omega
  have hMinRej : sumNat vocab m + zRej = Z := by
    have hEq := sumNat_add vocab m (fun v => q v - m v)
    have hPt : sumNat vocab (fun v => m v + (q v - m v)) = sumNat vocab q :=
      sumNat_congr vocab (fun v _ => by
        change min (q v) (p v) + (q v - min (q v) (p v)) = q v
        omega)
    omega
  have hZeq : zRej = zRes := by omega
  refine ⟨hZeq, ?_⟩
  intro v
  rw [hZeq]
  have hLe : m v ≤ p v := Nat.min_le_right (q v) (p v)
  rw [Nat.mul_comm zRes (p v - m v), ← Nat.add_mul, Nat.add_sub_of_le hLe]

/-- **Theorem 19 (`q30_argmax_remainder_exact`):**
    Absorbing the floor-scaling remainder `Q30_ONE - ∑ qFloor` into the `argmax` token
    guarantees `∑ qNorm == Q30_ONE` identically (`0` drift between `Σ p` and `Σ q`). -/
theorem q30_argmax_remainder_exact (sumFloor : Nat) (hLe : sumFloor ≤ Q30_ONE) :
    sumFloor + (Q30_ONE - sumFloor) = Q30_ONE := by
  omega

/-- **Theorem 20 (`q30_recip_q60_one_step_exact`):**
    Row-uniform reciprocal `R60 = floor(2^60 / total) ≤ 2^30` (`u32`) + 1-step `uvec2` check
    `(q0 + 1) * total < 2^64` computes exact `floor((w * 2^30) / total)` in `O(1)` (`8` ALU ops,
    `0` per-element division loops) for all `w ≤ 2^30` and `2^30 ≤ total ≤ 2^62`. -/
theorem q30_recip_q60_one_step_exact (w total : Nat)
    (hw : w ≤ Q30_ONE) (hTotalLo : Q30_ONE ≤ total) (hTotalHi : total ≤ 4611686018427387904) :
    let r60 := (Q30_ONE * Q30_ONE) / total
    let q0 := (w * r60) / Q30_ONE
    let pQ30 := if w * Q30_ONE ≥ (q0 + 1) * total then q0 + 1 else q0
    r60 ≤ Q30_ONE ∧
    (q0 + 1) * total < 18446744073709551616 ∧
    pQ30 = (w * Q30_ONE) / total := by
  intro r60 q0 pQ30
  have hQPos : Q30_ONE > 0 := by decide
  have hTotalPos : total > 0 := Nat.lt_of_lt_of_le hQPos hTotalLo
  have hR60Le : r60 ≤ Q30_ONE := by
    have h1 : (Q30_ONE * Q30_ONE) / total ≤ (Q30_ONE * Q30_ONE) / Q30_ONE :=
      Nat.div_le_div_left hTotalLo hQPos
    rw [Nat.mul_div_cancel Q30_ONE hQPos] at h1
    exact h1
  have hR60DivMod := Nat.div_add_mod (Q30_ONE * Q30_ONE) total
  have hR60ModLt := Nat.mod_lt (Q30_ONE * Q30_ONE) hTotalPos
  have hQ0DivMod := Nat.div_add_mod (w * r60) Q30_ONE
  have hQ0ModLt := Nat.mod_lt (w * r60) hQPos
  have hR60MulLe : r60 * total ≤ Q30_ONE * Q30_ONE := by
    have : total * r60 = r60 * total := Nat.mul_comm total r60
    dsimp only [r60] at *
    omega
  have hQ0MulLe : q0 * total ≤ w * Q30_ONE := by
    have h1 : q0 * Q30_ONE ≤ w * r60 := by
      have : Q30_ONE * q0 = q0 * Q30_ONE := Nat.mul_comm Q30_ONE q0
      dsimp only [q0] at *
      omega
    have h2 : (q0 * Q30_ONE) * total ≤ (w * r60) * total := Nat.mul_le_mul_right total h1
    have h3 : (w * r60) * total ≤ w * (Q30_ONE * Q30_ONE) := by
      rw [Nat.mul_assoc]
      exact Nat.mul_le_mul_left w hR60MulLe
    have h4 : (q0 * total) * Q30_ONE ≤ (w * Q30_ONE) * Q30_ONE := by
      have hL : (q0 * Q30_ONE) * total = (q0 * total) * Q30_ONE := by
        rw [Nat.mul_right_comm]
      have hR : w * (Q30_ONE * Q30_ONE) = (w * Q30_ONE) * Q30_ONE := by
        rw [Nat.mul_assoc]
      omega
    exact Nat.le_of_mul_le_mul_right h4 hQPos
  have hU64 : (q0 + 1) * total < 18446744073709551616 := by
    have hWQ : w * Q30_ONE ≤ Q30_ONE * Q30_ONE := Nat.mul_le_mul_right Q30_ONE hw
    have hDist : (q0 + 1) * total = q0 * total + total := by rw [Nat.add_mul, Nat.one_mul]
    have hQSq : Q30_ONE * Q30_ONE = 1152921504606846976 := rfl
    omega
  have hUpper : w * Q30_ONE < (q0 + 2) * total := by
    have hExp : w * (Q30_ONE * Q30_ONE) = w * (total * r60) + w * ((Q30_ONE * Q30_ONE) % total) := by
      rw [← Nat.mul_add, hR60DivMod]
    have hMid : w * (total * r60) = (w * r60) * total := by
      rw [Nat.mul_comm total r60, ← Nat.mul_assoc]
    have hExpand2 : (w * r60) * total = (Q30_ONE * q0) * total + ((w * r60) % Q30_ONE) * total := by
      rw [← Nat.add_mul, hQ0DivMod]
    have hRem1 : ((w * r60) % Q30_ONE) * total ≤ (Q30_ONE - 1) * total :=
      Nat.mul_le_mul_right total (Nat.le_sub_one_of_lt hQ0ModLt)
    have hRem2 : w * ((Q30_ONE * Q30_ONE) % total) ≤ Q30_ONE * (total - 1) :=
      Nat.mul_le_mul hw (Nat.le_sub_one_of_lt hR60ModLt)
    have hSumRem : (Q30_ONE - 1) * total + Q30_ONE * (total - 1) < 2 * Q30_ONE * total := by
      have hS1 : (Q30_ONE - 1) * total + total = Q30_ONE * total := by
        have := (Nat.add_mul (Q30_ONE - 1) 1 total).symm
        rw [Nat.one_mul, Nat.sub_add_cancel (by omega : 1 ≤ Q30_ONE)] at this
        exact this
      have hS2 : Q30_ONE * (total - 1) + Q30_ONE = Q30_ONE * total := by
        have := (Nat.mul_add Q30_ONE (total - 1) 1).symm
        rw [Nat.mul_one, Nat.sub_add_cancel (by omega : 1 ≤ total)] at this
        exact this
      have h2Q : 2 * Q30_ONE * total = Q30_ONE * total + Q30_ONE * total := by
        rw [Nat.two_mul, Nat.add_mul]
      omega
    have hLtScaled : (w * Q30_ONE) * Q30_ONE < ((q0 + 2) * total) * Q30_ONE := by
      have hL : (w * Q30_ONE) * Q30_ONE = w * (Q30_ONE * Q30_ONE) := by rw [Nat.mul_assoc]
      have hQ0T : (Q30_ONE * q0) * total = (q0 * total) * Q30_ONE := by
        rw [Nat.mul_comm Q30_ONE q0, Nat.mul_right_comm]
      have hR : ((q0 + 2) * total) * Q30_ONE = (q0 * total) * Q30_ONE + 2 * Q30_ONE * total := by
        rw [Nat.add_mul, Nat.add_mul, Nat.mul_right_comm 2 total Q30_ONE]
      omega
    exact Nat.lt_of_mul_lt_mul_right hLtScaled
  refine ⟨hR60Le, hU64, ?_⟩
  have hDivModW := Nat.div_add_mod (w * Q30_ONE) total
  have hModWLt := Nat.mod_lt (w * Q30_ONE) hTotalPos
  let qExact := (w * Q30_ONE) / total
  have hCommE : total * qExact = qExact * total := Nat.mul_comm total qExact
  change (if w * Q30_ONE ≥ (q0 + 1) * total then q0 + 1 else q0) = qExact
  by_cases hStep : w * Q30_ONE ≥ (q0 + 1) * total
  · simp only [hStep, ↓reduceIte]
    have hGe : q0 + 1 ≤ qExact := by
      by_cases h : q0 + 1 ≤ qExact
      · exact h
      · exfalso
        have hLe : qExact ≤ q0 := by omega
        have hMul : qExact * total ≤ q0 * total := Nat.mul_le_mul_right total hLe
        have hDist : (q0 + 1) * total = q0 * total + total := by rw [Nat.add_mul, Nat.one_mul]
        dsimp only [qExact] at *
        omega
    have hLe : qExact ≤ q0 + 1 := by
      by_cases h : qExact ≤ q0 + 1
      · exact h
      · exfalso
        have hGe2 : q0 + 2 ≤ qExact := by omega
        have hMul : (q0 + 2) * total ≤ qExact * total := Nat.mul_le_mul_right total hGe2
        dsimp only [qExact] at *
        omega
    omega
  · simp only [hStep, ↓reduceIte]
    have hGe : q0 ≤ qExact := by
      by_cases h : q0 ≤ qExact
      · exact h
      · exfalso
        have hLe : qExact + 1 ≤ q0 := by omega
        have hMul : (qExact + 1) * total ≤ q0 * total := Nat.mul_le_mul_right total hLe
        have hDist : (qExact + 1) * total = qExact * total + total := by rw [Nat.add_mul, Nat.one_mul]
        dsimp only [qExact] at *
        omega
    have hLe : qExact ≤ q0 := by
      by_cases h : qExact ≤ q0
      · exact h
      · exfalso
        have hGe1 : q0 + 1 ≤ qExact := by omega
        have hMul : (q0 + 1) * total ≤ qExact * total := Nat.mul_le_mul_right total hGe1
        dsimp only [qExact] at *
        omega
    omega

/-- **Theorem 21 (`q30_accept_cross_mul_fits_u64`):**
    Exact `uvec2` non-overflow bound for the cross-multiplied rejection test
    `u_accept * q_q30(d) < p_q30(d) * 2^30`: both sides fit strictly inside `u64` (`< 2^64`). -/
theorem q30_accept_cross_mul_fits_u64 (uAccept qVal pVal : Nat)
    (hu : uAccept < Q30_ONE) (hq : qVal ≤ Q30_ONE) (hp : pVal ≤ Q30_ONE) :
    uAccept * qVal < 18446744073709551616 ∧ pVal * Q30_ONE < 18446744073709551616 := by
  unfold Q30_ONE at *
  have h1 : uAccept * qVal ≤ 1073741824 * 1073741824 :=
    Nat.mul_le_mul (Nat.le_of_lt hu) hq
  have h2 : pVal * 1073741824 ≤ 1073741824 * 1073741824 :=
    Nat.mul_le_mul hp (Nat.le_refl _)
  omega

/-- Exact unnormalized probability numerator for sequential without-replacement acceptance
    over distinct candidate tree children `children`, starting from available set `avail`. -/
def treeCascadeNumerator {α : Type} [DecidableEq α]
    (p : α → Nat) (avail children : List α) (v : α) : Nat :=
  match children with
  | [] => if v ∈ avail then p v else 0
  | c :: rest =>
    if c ∈ avail then
      if v = c then p c else treeCascadeNumerator p (avail.erase c) rest v
    else
      treeCascadeNumerator p avail rest v

/-- **Theorem 22 (`spec_tree_point_mass_cascade_exact`):**
    Sequential without-replacement point-mass cascade over distinct tree siblings yields the
    exact target marginal (`0.0 TVD`, order-independent; subsumes `1`-child point-mass draft). -/
theorem spec_tree_point_mass_cascade_exact {α : Type} [DecidableEq α]
    (p : α → Nat) (avail children : List α) (v : α) :
    treeCascadeNumerator p avail children v = if v ∈ avail then p v else 0 := by
  induction children generalizing avail with
  | nil => rfl
  | cons c rest ih =>
    simp only [treeCascadeNumerator]
    by_cases hc : c ∈ avail
    · simp only [hc, ↓reduceIte]
      by_cases hvc : v = c
      · subst hvc
        simp [hc]
      · simp only [hvc, ↓reduceIte]
        rw [ih (avail.erase c)]
        have hiff : v ∈ avail.erase c ↔ v ∈ avail := List.mem_erase_of_ne hvc
        by_cases hv : v ∈ avail
        · simp [hv, hiff.mpr hv]
        · rw [ite_eq_right (fun h => absurd h hv), ite_eq_right (fun h => absurd (hiff.mp h) hv)]
    · simp only [hc, ↓reduceIte]
      exact ih avail

private theorem not_mem_erase_of_nodup {α : Type} [DecidableEq α] {xs : List α} {a : α}
    (hn : xs.Nodup) : a ∉ xs.erase a := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    rw [List.nodup_cons] at hn
    by_cases hxa : x = a
    · subst hxa
      simp [List.erase_cons_head, hn.1]
    · have hne : (x == a) = false := beq_false_of_ne hxa
      intro hmem
      rw [List.erase_cons_tail (by simpa using hne)] at hmem
      cases List.mem_cons.mp hmem with
      | inl h => exact hxa h.symm
      | inr h => exact ih hn.2 h

/-- **Theorem 23 (`spec_tree_cascade_step_cancellation`):**
    Exact step mass conservation (`R = p c + R_next`) and conditional cancellation for one
    without-replacement cascade step on duplicate-free `avail`. -/
theorem spec_tree_cascade_step_cancellation {α : Type} [DecidableEq α]
    (p : α → Nat) (avail : List α) (c v : α)
    (hNodup : avail.Nodup)
    (hc : c ∈ avail) :
    let rNext := sumNat (avail.erase c) p
    let rCur := sumNat avail p
    rCur = p c + rNext ∧
    (if v = c then p c else 0) * rNext + rNext * (if v ∈ avail.erase c then p v else 0) =
      (if v ∈ avail then p v else 0) * rNext := by
  intro rNext rCur
  have hMass : rCur = p c + rNext := by
    change sumNat avail p = p c + sumNat (avail.erase c) p
    induction avail with
    | nil => cases hc
    | cons x rest ih =>
      rw [List.nodup_cons] at hNodup
      by_cases hxc : x = c
      · subst hxc
        simp [List.erase_cons_head, sumNat]
      · have hmem : c ∈ rest := by
          cases List.mem_cons.mp hc with
          | inl h => exact absurd h.symm hxc
          | inr h => exact h
        have hne : (x == c) = false := beq_false_of_ne hxc
        rw [List.erase_cons_tail (by simpa using hne)]
        simp only [sumNat]
        have := ih hNodup.2 hmem
        omega
  refine ⟨hMass, ?_⟩
  by_cases hvc : v = c
  · subst hvc
    have hnot : v ∉ avail.erase v := not_mem_erase_of_nodup hNodup
    simp [hc, hnot]
  · have hiff : v ∈ avail.erase c ↔ v ∈ avail := List.mem_erase_of_ne hvc
    by_cases hv : v ∈ avail
    · simp [hvc, hv, hiff.mpr hv, Nat.mul_comm]
    · simp [hvc, hv]

/-! ## Part 4: Zero-Cross-Shift `64`-Bit Universal `SplitMix64` RNG Counter (`#24`–`#25`) -/

/-- Low `32`-bit counter word (`c_lo = origTokenId`, bits `0..31`: `4.29B` vocab, `0` shifts). -/
def encodeRngCounterLo (origTokenId : Nat) : Nat :=
  origTokenId

/-- High `32`-bit counter word (`c_hi = absPos | (branchIdx << 24) | (streamTag << 29)`):
    bits `0..23`: `absPos` (`16.7M` ctx), `24..28`: `branchIdx` (`32`), `29..31`: `streamTag` (`8`). -/
def encodeRngCounterHi (absPos branchIdx streamTag : Nat) : Nat :=
  absPos + branchIdx * 16777216 + streamTag * 536870912

/-- Full `64`-bit zero-cross-shift counter (`c_lo | (c_hi << 32)`). -/
def encodeUniversalRngCounter (origTokenId absPos branchIdx streamTag : Nat) : Nat :=
  encodeRngCounterLo origTokenId + encodeRngCounterHi absPos branchIdx streamTag * 4294967296

/-- **Theorem 24 (`universal_rng_counter_words_fit_u32_and_u64`):**
    Both `32`-bit words fit strictly in `u32` (`< 2^32`) and the combined counter fits in `u64`
    (`< 2^64`). -/
theorem universal_rng_counter_words_fit_u32_and_u64
    (origTokenId absPos branchIdx streamTag : Nat)
    (hTok : origTokenId < 4294967296) (hPos : absPos < 16777216)
    (hBr : branchIdx < 32) (hStr : streamTag < 8) :
    encodeRngCounterLo origTokenId < 4294967296 ∧
    encodeRngCounterHi absPos branchIdx streamTag < 4294967296 ∧
    encodeUniversalRngCounter origTokenId absPos branchIdx streamTag < 18446744073709551616 := by
  unfold encodeUniversalRngCounter
  unfold encodeRngCounterLo encodeRngCounterHi
  omega

/-- **Theorem 25 (`universal_rng_counter_injective`):**
    Full `64`-bit zero-cross-shift counter `(orig_token_id:32, abs_pos:24, branch_idx:5, stream_tag:3)`
    is strictly injective across `4.29B` vocab, `16.7M` context, `32` branches, and `8` streams. -/
theorem universal_rng_counter_injective
    (t1 a1 b1 s1 t2 a2 b2 s2 : Nat)
    (ht1 : t1 < 4294967296) (ha1 : a1 < 16777216) (hb1 : b1 < 32) (_hs1 : s1 < 8)
    (ht2 : t2 < 4294967296) (ha2 : a2 < 16777216) (hb2 : b2 < 32) (_hs2 : s2 < 8)
    (hEq : encodeUniversalRngCounter t1 a1 b1 s1 = encodeUniversalRngCounter t2 a2 b2 s2) :
    t1 = t2 ∧ a1 = a2 ∧ b1 = b2 ∧ s1 = s2 := by
  unfold encodeUniversalRngCounter at hEq
  unfold encodeRngCounterLo encodeRngCounterHi at hEq
  omega

/-! ## Part 5: Two-Stage Multi-WG Stochastic Sampler Zero-Tail Pruning (`#26`) -/

/-- Sum of `q30` probabilities over a `(tokenId, q30Mass)` survivor list. -/
def sumQ30Pairs (xs : List (Nat × Nat)) : Nat :=
  match xs with
  | [] => 0
  | (_, q) :: rest => q + sumQ30Pairs rest

/-- Sequential CDF draw over `(tokenId, q30Mass)` pairs returning the first token crossing `thresh`. -/
def cdfWinnerOfPairs : List (Nat × Nat) → Nat → Nat → Option Nat
  | [], _, _ => none
  | (tok, q) :: rest, cum, thresh =>
    let nextCum := cum + q
    if thresh < nextCum then some tok else cdfWinnerOfPairs rest nextCum thresh

/-- **Theorem 26 (`stochastic_two_stage_q30_zero_tail_pruning_exact`):**
    Dropping any token `(tok, 0)` whose `q30` weight is identically `0` (guaranteed whenever
    post-temperature `exp((val - max) * inv_temp) < 2^-31`, i.e., `exp_p < 96`) leaves total
    `q30` mass and CDF winner 100% bit-identical for every threshold `thresh >= cum`. -/
theorem stochastic_two_stage_q30_zero_tail_pruning_exact
    (xs : List (Nat × Nat)) :
    sumQ30Pairs (xs.filter (fun p => p.2 != 0)) = sumQ30Pairs xs ∧
    (∀ cum thresh : Nat, cum ≤ thresh →
      cdfWinnerOfPairs (xs.filter (fun p => p.2 != 0)) cum thresh = cdfWinnerOfPairs xs cum thresh) := by
  constructor
  · induction xs with
    | nil => rfl
    | cons hd tl ih =>
      rcases hd with ⟨tok, q⟩
      by_cases hq : q = 0
      · subst hq; simp [sumQ30Pairs, ih]
      · have hne : (q != 0) = true := by simp [hq]
        simp [List.filter, hne, sumQ30Pairs, ih]
  · intro cum thresh hle
    induction xs generalizing cum with
    | nil => rfl
    | cons hd tl ih =>
      rcases hd with ⟨tok, q⟩
      by_cases hq : q = 0
      · subst hq
        have hNotLt : ¬(thresh < cum) := by omega
        simp only [List.filter, bne_self_eq_false, cdfWinnerOfPairs, Nat.add_zero, hNotLt, ↓reduceIte]
        exact ih cum hle
      · have hne : (q != 0) = true := by simp [hq]
        simp only [List.filter, hne, cdfWinnerOfPairs]
        by_cases hlt : thresh < cum + q
        · simp [hlt]
        · simp only [hlt, ↓reduceIte]
          exact ih (cum + q) (by omega)

end BitLock.UniversalStochasticSamplingSpec
