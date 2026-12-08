# Adventures In AI Coding 6
## Qwen4 MoE on a 24 GB card — packaging, context, and what to leave running

This lab asks: can the new **open Qwen4 MoE** fit a single **RTX 4090 (24 GB)** under WSL2, and which packaging is worth leaving on for day-to-day invent-code vs sticky-quote jobs?

Same two jobs as [#5](../AdventuresInAICoding5/README.md): **write new code**, and **quote a line buried in a long paste**. Numbers labeled `ran_here` were measured on this box.

**Hardware:** WSL2 Ubuntu · RTX 4090 **24 GB** (~23 GB usable after Windows/WSLg) · ~**27 GiB** system RAM  
**Engine:** [llama.cpp](https://github.com/ggml-org/llama.cpp) · bind `127.0.0.1:18090`  
**Plan / benches:** [`07_IMPLEMENTATION.md`](../07_IMPLEMENTATION.md) · `~/LLM/qwen4-lab/`

---

## Contents

- [What](#what)
- [Why](#why)
  - [Glossary](#glossary)
  - [Ways to squeeze a MoE onto 24 GB](#ways-to-squeeze-a-moe-onto-24gb)
- [How](#how)
  - [How the pieces fit together](#how-the-pieces-fit-together)
  - [Two use cases](#two-use-cases)
  - [Thinking](#thinking)
- [Measuring](#measuring)
  - [Quality suites (what they actually test)](#quality-suites-what-they-actually-test)
- [Results](#results)
- [Daily vs stretch](#daily-vs-stretch)
- [Lessons](#lessons)
- [What I'd use](#what-id-use)

---

## What

**Qwen4-35B-A3B** is Alibaba’s newer open coding MoE (Mixture-of-Experts):

- **35B** total parameters on disk  
- Only about **3B active** per token (a few specialists wake up; the rest sleep)  
- A big **n-gram / PLE** lookup table sits mostly on SSD via mmap (not eating your 27 GiB RAM)  
- Built-in **MTP** (multi-token prediction) draft head in the GGUF  

Dense Qwen4-27B is **not** public yet. This adventure is the MoE packaging question on one 24 GB card.

| Package | Plain English | Disk size |
|---------|---------------|----------:|
| **GSQ-RCO IQ3_XXS** (primary) | Aggressive 3-ish-bit body; smart bits on the sensitive layers | ~15.5 GB |
| **BF16 n-gram / PLE** | Huge sparse “already seen this phrase?” table (`--ple`) | ~41 GB mmap |
| **DFlash2 Q8_0** | Optional small helper that guesses a block of words | ~0.43 GB |
| **Unsloth UD-IQ4_XS** | Fatter 4-bit body (quality A/B only) | ~20.5 GB + ~11.5 GB |

---

## Why

In [#5](../AdventuresInAICoding5/README.md) I asked what a **dense** Qwen3.8-27B looks like on 24 GB (HyperQwen + DFlash2 @ ~96k, plus a llama.cpp MTP daily at ~180k).

This round asks the next packaging question: now that **Qwen4 MoE** is public, what **quant × speculative decode × where experts live** tradeoffs buy **≥96k** context — and how far past #5’s window — **without** making “stream experts from the SSD all day” the habit.

Preferences for this adventure:

- **GPU-resident experts** for daily use (specialists stay on the card)  
- **n-gram via `--ple` mmap** is allowed (sparse lookup, not expert thrash)  
- **Heavy CPU MoE / expert mmap** = stretch / ceiling demos only  
- Run **one** inference server at a time on this card  

<details>
<summary><strong>Key concepts</strong></summary>

Primer (how LLMs, attention, and KV work): [AI Theory](https://github.com/Vince-0/AI_Theory)

### Glossary

| Term | Meaning | On this run |
|------|---------|-------------|
| **VRAM** | Memory on the GPU. Fast stuff has to live here. | Card is **24 GB**; under WSL ~**1.2 GB** is already used. Usable ≈ **22.8–23 GB**. |
| **MoE** | Mixture-of-Experts: many specialist layers; only a few run per token. | Qwen4-35B-A3B ≈ 35B stored / **3B active**. |
| **GSQ-RCO** | A quant recipe that spends more bits on sensitive tensors and fewer on big routed experts. | Primary body: **IQ3_XXS** ≈ 15.5 GB. |
| **PLE / n-gram** | Extra lookup table the model can consult for common phrases. | BF16 file ~41 GB; **mmap** from disk (`--ple`), not pinned in RAM. |
| **KV cache** | Scratchpad of “tokens I’ve already read” this chat. | Longer chats / fatter pastes grow KV and steal VRAM from headroom. |
| **q4_0 KV** | Store that scratchpad at 4-bit instead of full precision. | How 262k (and beyond) still fit next to the weights. |
| **Prefill vs decode** | Prefill = first big read of the prompt. Decode = write the reply word-by-word. | Sticky jobs care about **TTFT / prefill**. Invent jobs care about **decode tok/s**. |
| **MTP** | Multi-Token Prediction: the model’s own draft head guesses the next few tokens; the main path accepts or rejects. | Daily speculative path: `--spec-type draft-mtp`. |
| **DFlash2** | A **separate** small helper model that guesses a **block** of tokens. | Optional arm here; MTP won invent on this box. |
| **moe-cache / n-cpu-moe** | Keep some experts in system RAM; pull hot ones onto the GPU. | Unlocks **1M** context; about **½** invent speed — stretch only. |
| **Warm / cold** | Warm = caches may already be filled. Cold = first time this fat prompt is seen. | Invent measured warm. Sticky measured cold. |

</details>

### Ways to squeeze a MoE onto 24 GB

| Approach | Idea | Tradeoff on this box |
|----------|------|----------------------|
| **Lean quant + GPU experts + q4_0 KV** | Shrink body; keep specialists on GPU; cheap KV | Best daily invent × sticky × context (**GSQ @ 262k**) |
| Fatter quant (UD-IQ4_XS) | Slightly higher-bit body | Tiny quiz gains; VRAM too tight to climb past ~96k |
| DFlash2 instead of MTP | Separate block drafter | Close on invent; **did not** beat MTP here |
| CPU MoE + moe-cache | Park experts in RAM; LRU on GPU | Boots **1M**; invent ~**0.5×**, sticky ~**6×** slower |

---

## How

```bash
cd ~/LLM/qwen4-lab
# Weights under ~/models/qwen4-35b-a3b/

# Daily: GSQ + BF16 PLE + built-in MTP @ 262k
CTX=262144 ./scripts/serve_a1_mtp_96k.sh
# → http://127.0.0.1:18090

# 96k compare arms
./scripts/serve_a0_96k.sh                          # no draft
./scripts/serve_a1_mtp_96k.sh                      # MTP n-max 2
DFLASH_NMAX=3 ./scripts/serve_a2_dflash2_96k.sh    # DFlash2

# Stretch 1M (CPU MoE + GPU expert cache) — not daily
./scripts/serve_a4_1m_stretch.sh
```

For quizzes and agents, turn **thinking off** (`enable_thinking=false` / `reasoning_effort=off`).

### How the pieces fit together

```mermaid
flowchart TB
  T[Token IDs]

  subgraph weights["On / near the GPU"]
    direction LR
    B["GSQ body<br/>~15.5 GB"]
    M["MTP draft head<br/>in the GGUF"]
    K["KV cache q4_0<br/>grows with context"]
  end

  P["PLE n-gram<br/>~41 GB mmap"]
  Y[Next token]

  T --> B --> Y
  B <--> K
  M -.->|guess / verify| B
  P -.->|optional lookup| B
```

How to read it:

| Piece | Role |
|-------|------|
| **GSQ body** | The MoE weights, aggressively compressed, still mostly on the GPU |
| **MTP head** | Built-in guesser; fewer full-model steps when guesses land |
| **KV q4_0** | Conversation memory; bigger `-c` = more VRAM for KV |
| **PLE mmap** | Huge phrase table on SSD; OK for daily; not the same as streaming experts |

- **Windows already took ~1.2 GB.** What’s left must hold weights + KV + a little prefill scratch.  
- **Guess, then check.** MTP proposes a short run of tokens; the main path accepts or rejects.  
- **Experts on GPU = snappy.** Parking them in RAM frees VRAM for huge context but PCIe/CPU pays you back in invent and sticky time.

### Two use cases

We do **not** score “the model in general.” We score two jobs a coding agent actually does.

| | **A invent** | **B sticky** |
|--|--------------|--------------|
| **Job** | Write new code | Reuse text already in the prompt |
| **Prompt** | Mergesort + docstring + `__main__` | Fat doc + “quote the secret phrase…” |
| **Speed that matters** | **Decode** tok/s (long reply) | **TTFT / prefill** (fat read; short reply) |

### Thinking

Some models “think out loud” before answering. That private scratchpad **shares the same reply budget** as the visible answer and tool calls.

If thinking is on and the budget is small, you can get a belly full of hidden reasoning and an empty answer — Hermes / OpenCode look stuck. For short quizzes and agent tool turns, turn thinking **off**.

---

## Measuring

| Name | Meaning |
|------|---------|
| **Warm invent decode** | Median of warm mergesort-style generations → snappiness writing code |
| **Cold sticky TTFT** | First-seen fat doc; marker must appear → can it still “see” the paste? |
| **C0** | Small owned Python quiz (continuity vs #5) |
| **VRAM** | `nvidia-smi` after boot |

Honesty: social / HF charts stay `author_claim` until reproduced. Don’t merge different hardware rows without labels.

### Quality suites (what they actually test)

| Suite | What it scores | Agent-harness relevance |
|-------|----------------|-------------------------|
| **IFBench** | Follow *exact* constraints (format, counts, weird rules) | **Highest** — schemas, tool formats, “do X not Y” |
| **GSM8K** | Grade-school math word problems | **Low** for daily harness; general-reasoning check |
| **EvalPlus HE+** | Write correct Python (base + harder tests) | **High** for coding agents |
| **Agent smoke L3-lite** | 3 tiny multi-turn edit / sticky / bugfix tasks | Closest *shape* to a harness, but **too thin** to pick a daily alone |

For **daily agent harness** picks: weight **IFBench → HE+ → agent smoke**; treat **GSM8K** as secondary; keep **practical context** as its own axis. Decode only needs to clear ~**>50 tok/s** — don’t pick on peak tok/s alone.

---

## Results

### Speculative arms @ 96k (GSQ IQ3_XXS, GPU experts, q4_0 KV)

| Arm | Spec | Warm invent | Cold sticky TTFT | Sticky | VRAM |
|-----|------|------------:|-----------------:|--------|-----:|
| A0 | none | **136.4** | **2.95 s** | PASS | 15.7 GB |
| **A1** | **MTP n=2** | **225.0** | **3.15 s** | PASS | 16.7 GB |
| A2 | DFlash2 n=3 | 219.3 | 3.14 s | PASS | 16.7 GB |
| A2b | DFlash2 n=4 | 211.9 | 3.57 s | PASS | 16.6 GB |

**Pick @ 96k:** **A1 MTP**. DFlash n=4 did **not** beat n=3 or MTP here.

### Context ladder on A1 MTP (GPU experts)

| `-c` | Warm invent | Sticky | VRAM | Note |
|------|------------:|--------|-----:|------|
| 96k | 225.0 | PASS | 16.7 GB | |
| 131k | 229.4 | PASS | 17.1 GB | |
| **262k** | **224.5** | PASS (+ deep sticky ~64k) | **19.1 GB** | **daily sweet spot** |
| 524k | 224.1 | PASS | 23.0 GB | tight headroom |
| 1M GPU-only | — | — | OOM | needs stretch offload |

Decode stays ~224–229 from 96k→524k on short invent.

### Expert offload / moe-cache (same MTP)

| Arm | Ctx | Placement | Warm invent | Sticky TTFT | VRAM |
|-----|-----|-----------|------------:|------------:|-----:|
| A3 | 262k | CPU MoE + moe-cache | **109.9** | **18.6 s** | 11.9 GB |
| A4 stretch | **1M** | same | **105.8** | **19.1 s** | 23.6 GB |

moe-cache frees VRAM and unlocks 1M, but invent ~**0.5×** and sticky ~**6×** slower than GPU experts. **Stretch only.**

### Quant A/B: Unsloth UD-IQ4_XS vs GSQ @ 96k

Same protocol: MTP n=2, thinking off, temp 0.

| Quant | Invent | Sticky | C0 | IFBench loose | GSM8K | HE+ base/plus | Agent smoke | VRAM | Daily? |
|-------|-------:|-------:|---:|--------------:|------:|--------------:|------------:|-----:|--------|
| **GSQ IQ3_XXS** | **225** | 3.15 s | 15/24 | **28.3%** | 95% | 94% / 92% | **3/3** | 16.7 GB | **Yes** (→262k) |
| Unsloth UD-IQ4_XS | 211 | **2.59 s** | 15/24 | 26.3% | **97%** | **96% / 94%** | **3/3** | 22.0 GB | No — tiny quiz gains, no ctx headroom |

Fatter Unsloth does **not** clear a decisive quality bar vs GSQ. Keep **GSQ** and spend the VRAM on **context**.

### Daily-driver quality ladder: Qwen4 GSQ vs Qwen3.8 llama MTP

Preferred dailies (not matched ctx): GSQ quality arm @ **96k** (invent daily **262k**); Qwen3.8 UD-Q4_K_M MTP @ **~180k** from the #5 llama path. Artifact: `quality_compare_gsq_vs_q38.json`.

| Suite | Qwen4 GSQ IQ3_XXS | Qwen3.8 UD-Q4_K_M @180k |
|-------|------------------:|------------------------:|
| IFBench strict / loose | 23.7% / 28.3% | **40.3%** / **43.0%** |
| GSM8K n=200 | **95.0%** | 88.5% |
| EvalPlus HE+ base / plus | 94% / 92% | **98%** / **96%** |
| Agent smoke L3-lite | 3/3 | 3/3 |
| Practical daily ctx | **262k** | 180k |

Different lineages (MoE 35B-A3B vs dense 27B) — compare as **daily columns**, not quant A/B.

**For agent harness work:** weight IFBench → HE+ → smoke. That points at **Qwen3.8 @ ~180k** as the default harness daily. **Qwen4 GSQ @ 262k** stays the **long-ctx / fast invent** lane (~224 tok/s). Run one server at a time.

### C0 python quiz

| Stack | Pass | Note |
|-------|-----:|------|
| **Qwen4 GSQ A1 MTP @ 262k** | **15/24** | `ran_here` |
| Unsloth UD-IQ4_XS MTP @ 96k | **15/24** | no C0 gain vs GSQ |
| HyperQwen Qwen3.8 @ ~96k (#5) | **14/24** | different model |

Wall tok/s on tiny C0 completions is polluted; prefer invent decode for speed claims.

### vs #5 HyperQwen (different model — compare carefully)

| | #5 HyperQwen dense | #6 Qwen4 MoE (this lab) |
|--|--------------------|-------------------------|
| Invent @ ~96k | **253** tok/s | **225** (MTP) |
| Sticky cold | **~6.8 s** | **~3 s** |
| Daily window | ~96k (llama path ~180k) | **262k** (524k works tight) |
| C0 | 14/24 | 15/24 |

---

## Daily vs stretch

| Role | Recipe | Why |
|------|--------|-----|
| **Qwen4 invent / long-ctx daily** | GSQ IQ3_XXS · `--ple` BF16 · **MTP n=2** · **`-c 262144`** · GPU experts · q4_0 KV | Best invent×sticky×context on this card without SSD expert thrash |
| **Agent harness daily** | Qwen3.8 UD-Q4_K_M MTP @ **~180k** (`:18080`) | Stronger IFBench + HE+; decode still >50 tok/s |
| Stretch ceiling | + `--n-cpu-moe 40 --moe-cache-mib 4400` · `-c 1M` | Boots 1M; pay invent/sticky tax |
| Not daily | A3 moe-cache at 262k | Same speed tax without needing 1M |

SSD policy: ngram mmap OK; expert streaming from disk is a demo, not a habit.

---

## Lessons

1. **GPU experts beat moe-cache for daily invent/sticky** on 24 GB when the body already fits (~224 vs ~110 invent).  
2. **Built-in MTP** beat DFlash2 n=3/4 here for invent; n=4 was not a free win.  
3. **Hybrid attention keeps invent flat** across 96k→524k on short generations.  
4. **MoE sticky prefill** on this sensor was markedly faster than dense #5 sticky (~3 s vs ~6.8 s) — different model, same jobs.  
5. **1M needs offload** on this WSL/4090; GPU-only OOMs after fat KV.  
6. **Fatter Unsloth ≠ better daily** — same thin C0, slower invent, no room to climb context.  
7. **IFBench / HE+ matter more than GSM8K** for picking an agent harness daily; Qwen3.8 wins that column, Qwen4 wins window + invent speed.  
8. **One server at a time** on this card — concurrent loads lie about VRAM and tok/s.

---

## What I'd use

On this exact WSL + 4090 + 27 GiB box:

> **Agent harness daily:** llama.cpp + **Qwen3.8-27B UD-Q4_K_M** + MTP @ **~180k** (`:18080`) — best IFBench / code-follow feel.  
> **Long-ctx / fast invent lane:** llama.cpp + **Qwen4 GSQ-RCO IQ3_XXS** + BF16 `--ple` + MTP @ **262k** (`:18090`) — biggest practical window and ~224 tok/s invent.  
> **Ceiling demo:** A4 stretch 1M with CPU MoE + moe-cache — label stretch; don’t leave it running.  
> **Dense continuity:** keep HyperQwen from [#5](../AdventuresInAICoding5/README.md) when you want that stack’s invent peak.

Still optional / parked: HyperQwen `qwen4/` engine column, FreeToken NVFP4, full Hermes/OpenCode packs, TB2.1 `local-10`.

---

## Links

| Resource | URL |
|----------|-----|
| Implementation plan | [`07_IMPLEMENTATION.md`](../07_IMPLEMENTATION.md) |
| Investigation brief | [`IDEAS/INVESTIGATION_Qwen4_24GB.md`](../IDEAS/INVESTIGATION_Qwen4_24GB.md) |
| GSQ-RCO GGUF | https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF |
| Unsloth GGUF | https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF |
| DFlash2 GGUF | https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF |
| Unsloth Qwen4 docs | https://unsloth.ai/docs/models/qwen4 |
| #5 HyperQwen | [`AdventuresInAICoding5/README.md`](../AdventuresInAICoding5/README.md) |
