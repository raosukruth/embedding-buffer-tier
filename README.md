# Embedding-Tier Serving for Agentic Synthesis

A late-binding admission primitive for multi-agent LLM serving: an embedding buffer tier that decouples per-sub-agent prefill from synthesis-time attention, built as a prototype extension to [vLLM](https://github.com/vllm-project/vllm).

## What this is

In multi-agent synthesis (fan-in workloads where an orchestrator waits on several sub-agents before composing a final prompt), today's serving systems either hold each sub-agent's output as live, perishable KV-cache state while waiting on stragglers, or force the orchestrator to collect everything as text before submitting a single prefill. Both are expensive in different ways.

This project proposes and prototypes an **embedding buffer tier**: a new storage layer between token embedding and the transformer stack. Each sub-agent's tokens are embedded independently and parked as cheap, position-free, DRAM-spillable tensors — never promoted to KV. A barrier controller gathers a group's parked tensors in declared order once the group is complete and load conditions are favorable, assembles one composed input, and runs it through the transformer as a single ordinary prefill, mathematically equivalent to what monolithic prefill would have produced.

The core claim is that this changes *what currency you pay to hold state during the wait for the slowest sub-agent* — from perishable, evictable KV to cheap, inert embeddings — and that this property is forced by a single architectural fact: the embedding stage is the unique point in a transformer's forward pass that is per-token-independent, order-free, and cheap to hold.

A second, independent contribution: today's orchestration frameworks (LangGraph, CrewAI, AutoGen) force sub-agents into lockstep because prompt assembly is a text-level operation only the orchestrator can perform. Moving assembly into the serving tier lets sub-agents submit independently, in any order, without the orchestrator collecting anything.

## Status

Pre-implementation. Currently in the planning/scoping phase — see [doc/development_plan.md](doc/development_plan.md) for the phased engineering plan (workload characterization → prototype → systems measurements → optional full prototype), repo/resourcing decisions, and open questions still being resolved before implementation starts.

## Repository layout

```
doc/
  embedding_tier_proposal.pdf   # original project framing & literature survey
  development_plan.md           # engineering plan derived from the proposal
```

The vLLM fork this project builds against, and the prototype/experiment code itself, will be added as the project moves into implementation (tracked in the development plan).

## Background reading

The proposal (`doc/embedding_tier_proposal.pdf`) includes a literature survey positioning this work against KV-tier composition schemes (TurboRAG, CacheBlend, APE), KV-tier sharing for multi-agent serving (TokenDance, ForkKV, PrefillShare), and embedding-stage caching work (Embedding Recycling, VLCache, RServe) — the closest prior art in mechanism and spirit, respectively.
