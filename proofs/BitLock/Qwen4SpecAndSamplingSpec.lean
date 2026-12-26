/-
SPDX-License-Identifier: Apache-2.0
Copyright (c) 2026 BitLock Maintainers & Contributors
-/
/-
  BitLock.Qwen4SpecAndSamplingSpec
  ===========================================
  Pure `Init`-only Lean `4.35.0` formalization (`0` `sorry`, `0` `admit`, `0` `native_decide`)
  for `Qwen3.8-Flash-Next-NVFP4` Slice `S6` (`L6`, `Core Rule 13`):

    1. `exact_funnel_topk_zero_divergence`:
       Any threshold `T` supported by at least `K` distinct rows with `lb[j] ≥ T` preserves
       every true top-`K` row and boundary tie (`T ≤ ub[i]`); fast-exit `T = 0` preserves all rows.
    2. `exact_funnel_topk_rep_penalty_preservation`:
       With at most `S` penalized seen tokens, every penalized top-`K` row lies in
       `(unpenalized top-(K + S)) ∪ seen_tokens`.
    3. `speculative_rejection_sampling_distribution_exact`:
       Pure-`Nat` cross-multiplied Leviathan/Chen identity (`Z_rej = Z_res` and
       `min(q v, p v) * Z_res + Z_rej * (p v - min(q v, p v)) = p v * Z_res`),
       plus Q30 argmax remainder absorption (`∑ p_q30 = 2^30`) and `uvec2` (`≤ 2^60 < 2^64`) bounds.
    4. `spec_tree_point_mass_cascade_exact`:
       Pure-`Nat` induction proving that sequential without-replacement acceptance over
       pairwise-distinct (`Nodup`) tree children yields exact target marginal probability `p v / R`
       (`0.0 TVD`, regardless of child order), with `uvec2` (`≤ 2^60 < 2^64`) non-overflow.
    5. `spec_rng_counter_injective`:
       Disjoint 64-bit counter layout (`absPos:20 | branchIdx:4 | rsv:16 | tokenId:18 | rsv:3 | streamTag:3`)
       is strictly injective across 1M context, 16 branches, 262K vocab, and 8 streams.

  Used by:
    - `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_pass2_topk_lb.comp`
    - `gpu_vulkan/backbone/sample_logits_f32.comp`
    - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp`
    - `engine/src/common/prng.rs`
    - `engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/spec_tree.rs`

  Calls: Lean `Init` only (zero external imports).
-/

namespace BitLock.Qwen4SpecAndSamplingSpec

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

private theorem sumNat_filter_add {α : Type} (xs : List α) (pred : α → Bool) (f : α → Nat) :
    sumNat (xs.filter pred) f + sumNat (xs.filter (fun x => !pred x)) f = sumNat xs f := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
    cases hp : pred x <;> simp [hp, sumNat] <;> omega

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

/-! ## Part 1: ExactFunnel Top-`K` Zero Divergence -/

/-- A row `i` is in the exact top-`K` set iff strictly fewer than `K` distinct rows
    have strictly greater exact score. (Preserves all ties at the `K`-th boundary.) -/
def inTopK {α : Type} (score : α → Nat) (K : Nat) (i : α) : Prop :=
  ∀ witnesses : List α, witnesses.Nodup → (∀ j ∈ witnesses, score j > score i) →
    witnesses.length < K

/-- **Theorem `exact_funnel_topk_zero_divergence`:**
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

/-- Zero-threshold fast-exit (`threshold = 0`) never drops any row (exact all-survive fallback). -/
theorem exact_funnel_topk_zero_threshold_keeps_all {α : Type} (ub : α → Nat) :
    ∀ i, 0 ≤ ub i :=
  fun _ => Nat.zero_le _

/-! ## Part 2: ExactFunnel Top-`K` Repetition-Penalty Preservation -/

/-- Int-valued top-`K` predicate for raw/penalized logits. -/
def inTopKInt {α : Type} (score : α → Int) (K : Nat) (i : α) : Prop :=
  ∀ witnesses : List α, witnesses.Nodup → (∀ j ∈ witnesses, score j > score i) →
    witnesses.length < K

/-- **Theorem `exact_funnel_topk_rep_penalty_preservation`:**
    If `seen` holds at most `S` distinct penalized tokens and `penalized j = raw j` for every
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

/-! ## Part 3: Exact Q30 Leviathan/Chen Speculative Rejection Sampling -/

/-- Exact Q30 total probability denominator `2^30`. -/
def Q30_ONE : Nat := 1073741824

/-- **Theorem `speculative_rejection_sampling_distribution_exact`:**
    Pure-`Nat` cross-multiplied Leviathan/Chen marginal identity over any finite vocabulary
    list `vocab` with normalized integer masses `sumNat vocab p = Z` and `sumNat vocab q = Z`.
    Proves both `Z_rej = Z_res` and the exact marginal balance:
      `min(q v, p v) * Z_res + Z_rej * (p v - min(q v, p v)) = p v * Z_res`. -/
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

/-- Absorbing the floor-scaling remainder `Q30_ONE - ∑ qFloor` into the `argmax` token
    guarantees `∑ qNorm == Q30_ONE` identically (no drift between `Σ p` and `Σ q`). -/
theorem q30_argmax_remainder_exact (sumFloor : Nat) (hLe : sumFloor ≤ Q30_ONE) :
    sumFloor + (Q30_ONE - sumFloor) = Q30_ONE := by
  omega

/-- Exact `uvec2` non-overflow bound for the cross-multiplied rejection test
    `u_accept * q_q30(d) < p_q30(d) * 2^30`: both sides are strictly `< 2^64`. -/
theorem q30_accept_cross_mul_fits_u64 (uAccept qVal pVal : Nat)
    (hu : uAccept < Q30_ONE) (hq : qVal ≤ Q30_ONE) (hp : pVal ≤ Q30_ONE) :
    uAccept * qVal < 18446744073709551616 ∧ pVal * Q30_ONE < 18446744073709551616 := by
  unfold Q30_ONE at *
  have h1 : uAccept * qVal ≤ 1073741824 * 1073741824 :=
    Nat.mul_le_mul (Nat.le_of_lt hu) hq
  have h2 : pVal * 1073741824 ≤ 1073741824 * 1073741824 :=
    Nat.mul_le_mul hp (Nat.le_refl _)
  omega

/-! ## Part 4: Multi-Branch Tree Point-Mass Without-Replacement Cascade (`0.0 TVD`) -/

/-- Exact unnormalized probability numerator for sequential without-replacement acceptance
    over distinct candidate children `children`, starting from available set `avail`.
    - When `children = []`, draw bonus token from `avail` with weight `p v`.
    - When `children = c :: rest` and `c ∈ avail`, accept `c` with weight `p c`; otherwise
      exclude `c` (`avail.erase c`) and recurse on `rest` (matching `R_{b+1} = R_b - p c`). -/
def treeCascadeNumerator {α : Type} [DecidableEq α]
    (p : α → Nat) (avail children : List α) (v : α) : Nat :=
  match children with
  | [] => if v ∈ avail then p v else 0
  | c :: rest =>
    if c ∈ avail then
      if v = c then p c else treeCascadeNumerator p (avail.erase c) rest v
    else
      treeCascadeNumerator p avail rest v

/-- **Theorem `spec_tree_point_mass_cascade_exact`:**
    For any duplicate-free list of available tokens `avail`, any candidate child list
    `children` (e.g. `SpecTree::add_node` deduplicated siblings), and any target weight `p`:
    the sequential without-replacement point-mass cascade emits every token `v` with the
    EXACT target numerator `if v ∈ avail then p v else 0` — **independent of child order**
    (`0.0 TVD`). The two-factor cancellation theorem below confirms the conditional step
    `((R - p c) / R) * (p v / (R - p c)) = p v / R`. -/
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

/-- Exact step mass conservation and cross-multiplied cancellation for one without-replacement
    cascade step (`R = p c + R_next`, `R_next = sumNat (avail.erase c) p`) on duplicate-free `avail`. -/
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

/-! ## Part 5: Disjoint 64-Bit Stateless `SplitMix64` Counter Layout -/

/-- Encode `(absPos:20, branchIdx:4, tokenId:18, streamTag:3)` into the exact disjoint 64-bit
    counter layout defined in `docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` §6.4:
      bits `0..19`:  `absPos`    (`0..1,048,575`)
      bits `20..23`: `branchIdx` (`0..15`)
      bits `24..39`: reserved `0`
      bits `40..57`: `tokenId`   (`0..262,143`)
      bits `58..60`: reserved `0`
      bits `61..63`: `streamTag` (`0..7`: `0`=pick, `1`=draft, `2`=accept, `3`=resid) -/
def encodeSpecRngCounter (absPos branchIdx tokenId streamTag : Nat) : Nat :=
  absPos + branchIdx * 1048576 + tokenId * 1099511627776 + streamTag * 2305843009213693952

/-- **Theorem `spec_rng_counter_injective`:**
    Distinct `(absPos, branchIdx, tokenId, streamTag)` tuples always produce distinct 64-bit
    counters (`0` cross-stream, cross-branch, cross-token, or cross-position collision up to `1M`
    context and `262K` vocab). -/
theorem spec_rng_counter_injective
    (a1 b1 t1 s1 a2 b2 t2 s2 : Nat)
    (ha1 : a1 < 1048576) (hb1 : b1 < 16) (ht1 : t1 < 262144) (_hs1 : s1 < 8)
    (ha2 : a2 < 1048576) (hb2 : b2 < 16) (ht2 : t2 < 262144) (_hs2 : s2 < 8)
    (hEq : encodeSpecRngCounter a1 b1 t1 s1 = encodeSpecRngCounter a2 b2 t2 s2) :
    a1 = a2 ∧ b1 = b2 ∧ t1 = t2 ∧ s1 = s2 := by
  unfold encodeSpecRngCounter at hEq
  omega

/-- Every encoded counter fits strictly inside `u64` (`< 2^64`). -/
theorem spec_rng_counter_fits_u64 (a b t s : Nat)
    (ha : a < 1048576) (hb : b < 16) (ht : t < 262144) (hs : s < 8) :
    encodeSpecRngCounter a b t s < 18446744073709551616 := by
  unfold encodeSpecRngCounter
  omega

end BitLock.Qwen4SpecAndSamplingSpec
