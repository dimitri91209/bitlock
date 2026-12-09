---
name: swarm-protocol
description: >-
  Mandatory multi-agent swarm oversight, structured board pings, orchestrator-gated
  research, compact 5-item worker briefs, 5-tier model routing ladder, verifier
  tagging, and worker lifespan protocol (Core Rules 8, 9, 10, and 12). Every
  @coordinator, spawned /swarm worker, and subagent MUST read this skill on
  Turn 1 and immediately after every context compaction before taking action
  (skip only in standalone 0-subagent sessions).
---

# Swarm & Subagent Protocol (`Core Rules 8, 9, 10 & 12`)

### Core Rule 8 — Flat Non-Hierarchical Swarm Oversight & Structured Board Pings (Coordinator Saturation Guard)
- The main agent acts strictly as `@coordinator`.
- Every agent or subagent must immediately stop and post to `@coordinator` upon unrecoverable compaction degradation, repeated work/looping, any codebase/doc/math flaw, or resource contention.
- Keep board traffic strictly structured (`[INFO REQUEST]`, `[LEAN CHECK REQUEST]`, `[COMPUTE START]`, `[COMPUTE FREE]`, `[BLOCKER]`, `[RESOURCE CONTENTION]`, `[PHASE <ID> COMPLETE]`) and reserve `@coordinator` escalations for genuine ambiguity, flaws, or resource contention.
- Hiding information or bypassing rules triggers immediate permanent deletion (`kill`) with `0` context retained.

### Core Rule 9 — Orchestrator-Gated Research Protocol
- Any agent lacking required context or understanding stops and posts `@coordinator [INFO REQUEST] <question>`.
- Only `@coordinator` spawns a read-only local/web research subagent, vets its reply against mathematical accuracy and the Quarantine List, and posts approved non-quarantined findings back on the board.

### Core Rule 10 — `AGENTS.md`-Backed Compact 5-Item Briefs, Mandatory Verifier Tagging & Isolated Check Anti-Loop Stop
- Because `/AGENTS.md` and `/.agents/rules/core_swarm_and_math_rules.md` auto-load every turn (and `.agents/hooks/pre_tool_guard.py` enforces quarantine, write-locks, git safety, paused tests, anti-cheat tolerances, and `MemoryMax=` caps at `0` token cost), every `swarm(action="add")` brief is compact (`~2–4 KB`) containing strictly:
  1. Read `.agents/skills/swarm-protocol/SKILL.md` on Turn 1 + `<dir>/AGENTS.md` ONLY before editing inside `<dir>/` (never manually `read_file` `/AGENTS.md` or `core_swarm_and_math_rules.md`) + `proofs/ACCUMULATOR_WIDTH_REFERENCE.md` when touching kernels/runtime math.
  2. Exact disjoint write slice.
  3. Verbatim assigned stage + `Re-plan if:`.
  4. `COMPUTE_ACCESS` + board reservation commands.
  5. `Math-First & Branch Continuity Gate` (`< 60s` isolated single model/layer check first) + `[BLOCKER]` review checkpoint + mandatory `@vk-verifier` / `@watchdog-verifier @coordinator [SLICE COMPLETE]` tag:
     - **Up to `5` attempts per tranche on `gemini-4-carbon-high` subagents/workers**, `2` on lower tiers — if a `gemini-4-carbon-high` worker reaches `5` failed attempts, it pauses and posts `@coordinator [BLOCKER]`; `@coordinator` inspects its compaction count (`transcript.jsonl` `CHECKPOINT`s), upstream `Codec/Roofline -> Host Binder -> Kernel -> Epilogue` chain, progress, and `git diff`.
     - **Zero in-place `+5` extensions once a worker has `> 2` compactions AND shows issues (degradation, looping, or non-monotonic regressions)** or is stuck tuning around an upstream codec/roofline bottleneck: `@coordinator` must `kill` and replace with a fresh `0`-compaction worker seeded with the verified state and upstream fix, and no second speed-tuning tranche may start until `@coordinator` audits the upstream roofline/binder path.
     - If any worker fails to tag the verifier on completion, `@coordinator` tags it on the board citing that worker's initial prompt (`#<seq>`).

### Core Rule 11 — *[Defined in `.agents/rules/core_swarm_and_math_rules.md` — Applies to Both Solo & `/swarm` Compute]*

### Core Rule 12 — 5-Tier Complexity-Matched Model Routing Ladder, Verifier-on-Completion Tagging, Stall Monitor & Fresh Worker Lifespan Rule
- `@coordinator` selects each worker's model tier across **`gemini-4-hydrogen-medium`** -> **`gemini-4-hydrogen-high`** -> **`gemini-4-hydrogen-xhigh`** -> **`gemini-4-carbon-medium`** -> **`gemini-4-carbon-high`**:
  - `gemini-4-carbon-high` is the default for GPU kernels, large multi-file runtime/backbone work, full verification suites, and read-only verifiers, with up to **`5` attempts per tranche** before pausing with `@coordinator [BLOCKER]`.
  - On review, `@coordinator` inspects its compaction count (`CHECKPOINT`s), upstream codec/roofline path, `git diff`, and context health: if (`> 2` compactions AND showing degradation, looping, or non-monotonic regressions) OR repeating speed-tuning misses against an upstream bottleneck, immediately `kill` and spawn a fresh `0`-compaction `gemini-4-carbon-high` worker instead of granting an in-place `+5` extension or taking over implementation (`2` attempts on lower tiers before immediate `kill` and tier upgrade).
- Always instruct workers to tag the verifier (`[SLICE COMPLETE]`) when done so the verifier operates strictly read-only (`COMPUTE_ACCESS: NONE`, `0` redundant test re-runs) pulling `#<seq>` and verifying live files, `git diff`, report JSONs, hygiene, and reported test receipts before posting `[VERIFIER VERDICT: PASS | KILL+UPGRADE]`.
- `@monitor` (`swarm_monitor`) checks every `15` minutes (`*/15 * * * *`) for stalls only.
- Spawn fresh worker instances per micro-phase and `kill` finished workers immediately after landing.
