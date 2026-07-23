ww# Embedding-Tier Serving — Development Plan (Draft for Review)

Source: `doc/embedding_tier_proposal.pdf` ("Embedding-Tier Serving for Agentic Synthesis: A Late-Binding Admission Primitive"). This plan translates §8 (Experimental Design) of the proposal into concrete engineering steps, a repo choice, and a resourcing plan. Nothing here is executed yet — this is the artifact we review together before starting.

## 1. One-paragraph recap of what we're building

A new storage tier sits between token embedding and the transformer stack in vLLM. Each sub-agent in a multi-agent synthesis submits its tokens for embedding-only processing; the resulting per-token embedding tensor is parked (position-free, cheap, DRAM-spillable) rather than flowing into KV. A barrier controller gathers a group's parked tensors in declared order once the group is complete and load conditions are favorable, assembles one composed input tensor, and hands it to layer 0 as a single ordinary prefill — mathematically equivalent to what monolithic prefill would have produced. The claimed wins (Layers 1–5 in the paper) are mostly *structural* (true by construction, e.g. equivalence, decoupled sub-agent submission); the *empirical* work (§8) measures how much the structural properties are worth under realistic load — HBM relief, latency reduction, load-shedding behavior, and heterogeneous-hardware cost efficiency.

## 2. Target repo

**Use [`vllm-project/vllm`](https://github.com/vllm-project/vllm)** (Apache-2.0, main branch, currently ~v0.25.x, actively maintained — 18k+ commits, 2000+ contributors). This is the repo the proposal itself names throughout (§3.2 "Batch scheduler (existing... vLLM/SGLang's continuous-batching scheduler)", §8.2 "expos[ing] one new request type... hands them to vLLM as a single prefill request"). No other candidate fits: SGLang is mentioned only as an alternative, and the proposal's Stage 1/Stage 2 design vocabulary (scheduler signal extension, `LLMEngine`, continuous batching) is vLLM-specific.

Confirmed relevant integration points in the current vLLM v1 architecture:
- `vllm/v1/core/sched/scheduler.py` — the `Scheduler` class, `waiting`/`running` queues, `KVCacheManager`, and the exact "load and KV-cache eviction/thrashing signals" the proposal wants exposed (`kv_cache_manager.allocate_slots()` returning `None` on exhaustion, `PrefixCacheStats`, preemption path) — this is where the "small signal-exposing extension" (§3.2, §8.2) lands.
- `vllm/v1/engine/` — `LLMEngine` / `AsyncLLM` request submission path, the natural place to add the new `embed_and_park` request type (§8.2 Stage 1).
- Embedding + tokenizer boundary — where the `@stage(group_id, X, Y):` header parsing (§8.2 Stage 2) would be stripped pre-tokenization.

**Action:** fork `vllm-project/vllm` into our own org/account, pin a specific commit/tag as the base (do not track `main` live — vLLM moves fast and the scheduler internals above will drift). Recommend pinning to the latest tagged release at kickoff and re-basing deliberately, not continuously.

## 3. Phased plan

### Phase 0 — Workload characterization (§8.1) — **no GPU required**
Pure trace-statistics analysis. Can run entirely on a laptop/CPU instance.
- Pull Applied Compute's public traces (`agentic_coding_8k.jsonl`, `code_qa_8k.jsonl`, `office_work_8k.jsonl`) and TraceLab (arXiv 2606.30560, public repo).
- Build analysis scripts (Python, pandas) to compute: fan-in degree distribution, inter-sub-agent arrival/jitter distribution, sub-sequence/synthesis prompt size distribution, order-sensitivity classification (manual/sampled labeling), and synthesis-bound vs. other-LLM-bound work ratio.
- Deliverable: a standalone characterization report + the calibration parameters that size every later experiment (load-injection parameters for §8.3, context lengths for latency tests, barrier-timer calibration for Stage 1).
- Effort per proposal: 3–4 weeks. **This should run first and gate scope** — per §9 "Workload characterization risk," if real fan-in is small and jitter tight, Layer 2/5 payoff shrinks and later stages should be scoped down before we sink prototype effort into them.

### Phase 1 — Stage 1: cheap prototype (§8.2 Stage 1) — **needs GPU, small model**
- Implement `embed_and_park` as an independent layer above vLLM's scheduler (not forking scheduling logic itself).
- Barrier controller = configurable timer + quiet-period heuristic (explicit stand-in for the header-based barrier; proposal states this has one honest gap — can't distinguish "complete" from "crashed straggler," both fire on timeout).
- Small scheduler extension to expose load/KV-eviction/headroom signals (already confirmed present in `scheduler.py` — see §2).
- Scope: 500–1,000 LOC, 1–2 weeks per the proposal's own estimate. Use a small model (e.g. Qwen2.5-0.5B/1.5B or Llama-3.2-1B) so iteration is cheap and fast; correctness, not model quality, is what's being tested here.

### Phase 1b — Systems-side measurements (§8.3) — **needs GPU, this is the flagship phase**
Six measurements, in priority order (correctness gates first, benefit claims after):
1. **Orchestrator-independence under adversarial concurrency** — correctness gate. Synthetic driver that fuzzes sub-agent completion order/timing/retries; assert group assembly correctness under every interleaving.
2. **Equivalence under real implementation** — correctness gate. Pair every request through orchestrator-buffering vs. the tier; diff outputs; must be indistinguishable modulo tokenizer/float nondeterminism.
3. **Embedding cost absorbed pre-barrier** — measurement of what §8.1's fan-in/jitter data predicts.
4. **Load-shedding under saturation** — the paper's central systems claim. Requires injecting synthetic load spikes sized from §8.1 distributions and comparing orchestrator-buffering / speculative-KV-prefill / the tier under HBM pressure.
5. **Synthesis-time latency reduction** — sentinel-to-first-token latency vs. orchestrator-buffering baseline, swept over arrival jitter and context length.
6. **Heterogeneous deployment cost-efficiency** — tier on weak hardware (T4-class or CPU-only) + transformer stack on strong hardware (H100-class); throughput-per-dollar vs. homogeneous H100 deployment. **This is the one measurement that structurally requires two different GPU tiers simultaneously.**

Estimated effort per proposal: 5–6 weeks (this dominates the timeline).

### Phase 2 — Stage 2: full prototype (§8.2 Stage 2) — **optional/stretch**
Self-describing `@stage(group_id, X, Y):` header, fixed-position pre-tokenization parsing, drop-on-timeout for genuinely incomplete groups. 1,500–3,000 LOC, 4–6 weeks. Proposal's own recommendation: **start with the cheap path (Stage 1 only), extend to Stage 2 only after Phase 0 + Phase 1b are in hand** — total cheap-path project is 9–12 weeks; Stage 2 adds 4–6 weeks on top.

## 4. Testing/correctness strategy

Two measurements above (#1 and #2 in Phase 1b) are explicitly *correctness gates, not benefit claims* — the proposal is careful to separate "structural, true by construction" claims (§6.1) from "requires measurement" claims (§6.2/§8.3), and that separation is called out as "the single most important methodological commitment" (§11). Keep that split visible in however we track results: a structural-claims checklist (pass/fail, no numbers) and a benefit-claims report (numbers, with baselines).

## 5. Compute resourcing — answering "should I get a neocloud (e.g. Vast.ai)?"

**Yes, for the GPU-bound phases — but scope usage tightly, and don't rent GPU for everything.**

Breaking down what actually needs what:

| Phase | Needs GPU? | Notes |
|---|---|---|
| Phase 0 (workload characterization) | No | Laptop/CPU is fine |
| Phase 1 (Stage 1 prototype, correctness iteration) | Small GPU helpful, not mandatory | Small model (0.5B–1.5B) fits on a single consumer/cheap cloud GPU (T4/L4/RTX 4090-class), or even CPU for pure logic iteration |
| Phase 1b measurements #1–#3, #5 | Yes, moderate GPU | Needs a realistic-size model (7B class) and one GPU tier for latency/throughput to mean anything |
| Phase 1b measurement #4 (load-shedding) | Yes, moderate GPU under contention | Needs enough concurrent load to actually saturate HBM — realistically needs a real GPU, not CPU emulation |
| Phase 1b measurement #6 (heterogeneous cost-efficiency) | Yes, **two GPU tiers simultaneously** | This is the one that structurally requires renting both a weak tier (T4-class) and a strong tier (H100-class) |
| Phase 2 (stretch) | Same as Phase 1b | — |

Given you currently have **no assigned compute**, a neocloud is the right call, for a few reasons specific to this project:
- **The workload is bursty, not sustained.** You need GPU-hours concentrated around Phase 1b (roughly a 5–6 week window), not a standing allocation for the whole 9–12 week project. Pay-per-hour rental matches that shape; a fixed monthly reservation (traditional cloud reserved instance) would waste money during Phase 0 and most of Phase 1.
- **Measurement #6 needs heterogeneous tiers at once** — Vast.ai in particular is convenient here because its marketplace lets you rent T4/L4/A10 alongside A100/H100 instances side-by-side at spot-like pricing, which matches this experiment's exact shape without needing two separate provider accounts.
- **Correctness-gate work (Phase 1, measurements #1–#2) doesn't need top-tier GPUs.** Do that iteration on the cheapest GPU tier available (or a small always-on instance) and reserve H100-class spend for the measurements that actually need it (#4, #6, and #5 at longer context lengths).

Practical recommendations:
1. Do Phase 0 entirely local — zero cloud spend.
2. Rent a single cheap GPU instance (T4/L4-class, ~$0.20–0.50/hr on Vast.ai) for Phase 1 prototype development and the correctness-gate measurements. Keep it interruptible/spot; checkpoint code in git frequently (this matters more than usual since spot instances can be reclaimed).
3. Budget a short, concentrated H100-class rental window (days, not weeks) for the throughput/latency/load-shedding measurements once the prototype is correctness-validated — don't run exploratory development against expensive GPU time.
4. For measurement #6 specifically, rent the weak-tier and strong-tier instances together for a short paired session (this is a single controlled experiment, not ongoing work) — Vast.ai supports exactly this "two tiers at once" shape.
5. Alternatives worth a five-minute look before committing: RunPod and Lambda Labs offer similar per-hour GPU rental with somewhat more reliability/less price variance than Vast.ai's marketplace model, at a modest premium. If reproducibility of exact hardware matters for the paper's numbers, that premium may be worth it for the flagship measurements (#4, #6) even if Vast.ai is used for cheaper iteration.

**Rough budget shape** (not a firm quote — validate against current spot pricing before committing): a few tens of dollars for Phase 1 iteration (cheap GPU, spread over ~2 weeks part-time), likely $100–400 for the concentrated Phase 1b measurement runs depending on how many repeated trials the latency/load-shedding experiments need and how long the heterogeneous-tier session runs. This is small relative to the value of not being blocked on compute — start the account and do a cheap trial run early (Phase 1) rather than waiting until Phase 1b to learn the tooling.

## 6. Timeline (base / cheap path)

| Weeks | Phase | GPU need |
|---|---|---|
| 1–4 | Phase 0: workload characterization | None |
| 4–6 | Phase 1: Stage 1 prototype | Light |
| 6–11/12 | Phase 1b: systems measurements | Moderate → concentrated heavy window |
| (stretch) +4–6 | Phase 2: Stage 2 full prototype | Same as Phase 1b |

## 7. Open decisions to resolve before we start executing

1. **Repo hosting**: fork `vllm-project/vllm` under your GitHub account, or keep it as a local-only clone/patch set? (Affects whether we set up CI against a fork.)
2. **Pinned vLLM version**: pin to latest tagged release now, or to a specific commit chosen after a quick look at how stable `scheduler.py`'s signal-exposing surface is across recent releases?
3. **Model choice** for Phase 1 (correctness) and Phase 1b (measurements) — needs to be small enough to iterate cheaply but large/realistic enough that latency numbers are meaningful (proposal doesn't pin a specific model).
4. **Cloud provider**: Vast.ai vs. RunPod/Lambda — decide now, or start Vast.ai for cheap iteration and revisit for the flagship measurement runs?
5. **This working directory's git remote currently points at an unrelated repo** (`raosukruth/CMSE202-f25-turnin`) — worth fixing (new repo, or repoint origin) before we start committing project work here.

---
*Note: this document reflects §8, §9, and §11 of the source proposal directly; effort estimates and phase boundaries are the proposal author's own, not independently re-derived here.*
