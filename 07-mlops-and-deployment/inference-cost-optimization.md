# LLM Inference Cost & Latency Optimization

> **Topic:** Making LLM serving fast and cheap
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Tokens, GPUs, Money](#primer)
1. [Where the Cost Comes From](#where)
2. [The Latency Components](#latency)
3. [Optimization Lever Map](#levers)
4. [Quantization — INT8/INT4/FP8](#quant)
5. [KV Cache & PagedAttention](#kv)
6. [Continuous Batching](#batching)
7. [FlashAttention & Kernel-Level Wins](#flash)
8. [Speculative Decoding & Draft Models](#spec)
9. [Model Distillation & Smaller Models](#distill)
10. [Prompt-Level & Application-Level Tactics](#prompt)
11. [Caching Strategies](#cache)
12. [Practical Tuning Playbook](#playbook)
13. [External Resources & Further Reading](#resources)
14. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Tokens, GPUs, Money

LLM cost has two flavors:

```
   Hosted (OpenAI, Anthropic, Azure)     Self-hosted (vLLM on a GPU)
   ─────────────────────────────────     ──────────────────────────
   You pay per TOKEN                     You rent GPU by the HOUR
   (input + output tokens × price)       Cost per token = GPU $/hr ÷ throughput
```

Either way, **fewer tokens × higher throughput = lower cost**.

### Quick definitions
| Word | Plain meaning |
|---|---|
| **Token** | A chunk of text — ~4 chars in English. The unit you pay in. |
| **Input tokens** | Tokens in your prompt (system + user + retrieved context). |
| **Output tokens** | Tokens the model generates. Usually fewer but priced higher. |
| **Throughput** | Tokens per second the GPU produces. Higher = cheaper. |
| **TTFT** (Time-To-First-Token) | How long until the first token arrives. Dominates user-perceived latency. |
| **ITL** (Inter-Token Latency) | Time between subsequent tokens. Determines streaming smoothness. |
| **Batching** | Processing many requests together on the GPU. The biggest throughput lever. |
| **KV cache** | Cached intermediate computations during generation. |
| **Quantization** | Storing weights in fewer bits (4 or 8 instead of 16). Less memory, more throughput, tiny quality cost. |
| **Distillation** | Training a smaller "student" model to mimic a bigger "teacher." |

### The three levers, in plain English
```
   1. Use a SMALLER model         (or route easy queries to one)
   2. Make EACH CALL CHEAPER      (quantize, batch, cache, speculative decode)
   3. MAKE FEWER CALLS            (cache responses, shorter prompts)
```

If those are clear, the rest of the page is concrete techniques.

---

<a name="where"></a>
## 1. Where the Cost Comes From

LLM inference cost = **GPU time × hours** (self-hosted) or **price × tokens** (hosted). Both reduce to:

```
$ per request  ≈  (input_tokens + output_tokens) × $/token
$/token        ≈  GPU $/hour ÷ tokens/hour throughput
tokens/hour    ≈  batch_size × tokens/step × steps/hour
```

So the levers come down to: **shrink the model**, **squeeze more throughput**, **send fewer tokens**, **avoid the call entirely** (caching, routing).

**Analogy — the city bus:**
A taxi (one request, one model call) is expensive per passenger. A bus (continuous batching) carries 30 at once; the cost per passenger drops 30x. A smaller bus (distilled model) burns less fuel. Express routes (caching, routing) skip stops. The trick to cheap city transit is all of the above.

---

<a name="latency"></a>
## 2. The Latency Components

A senior answer separates them:

| Component | What it is | Bottleneck |
|---|---|---|
| **Time-to-first-token (TTFT)** | Time from request to first response token | Prompt prefill — compute-bound for long prompts |
| **Inter-token latency (ITL)** | Time between subsequent tokens | Memory-bandwidth-bound (KV cache reads) |
| **Total latency** | TTFT + (output_tokens × ITL) | Both |

Optimizations target different ones:
- TTFT → shorter prompts, FlashAttention, prefix caching.
- ITL → KV cache reuse, quantization, smaller models, speculative decoding.
- Total → fewer output tokens (prompt control), streaming UX.

**UX rule of thumb:** users tolerate 1–2 seconds TTFT if tokens stream smoothly. Slow ITL is more painful than slow TTFT.

---

<a name="levers"></a>
## 3. Optimization Lever Map

```
Reduce per-call cost:
  - Quantize model (FP8 / INT8 / INT4)
  - Continuous batching
  - PagedAttention (KV cache management)
  - FlashAttention / efficient kernels
  - Speculative decoding
  - Smaller/distilled model where quality allows
  - torch.compile / TensorRT-LLM

Reduce calls or tokens:
  - Prompt compression
  - Routing by query difficulty (cheap model unless escalated)
  - Cache exact / semantic / prefix
  - Structured outputs (no verbose explanations)
  - Trim system prompts and few-shots
  - Batch async workloads via Batch APIs

Reduce infra cost:
  - Right-size GPU SKU (L4/L40s for small, A100/H100 for big)
  - Spot/preemptible GPUs for batch
  - Multi-LoRA on one base model
  - Scale-to-zero for low-traffic
  - Reserved/Provisioned (Azure PTU, AWS Provisioned)
```

---

<a name="quant"></a>
## 4. Quantization

Storing/computing weights in fewer bits → less memory, more throughput, sometimes some quality loss.

| Precision | Memory | Quality impact | Use |
|---|---|---|---|
| **FP16 / BF16** | 2 B/param | None vs FP32 | Default training & inference. |
| **FP8 (E4M3 / E5M2)** | 1 B/param | Near zero, in tooling | H100+; TensorRT-LLM. Fastest for serving. |
| **INT8** | 1 B/param | <1% drop | Broadly supported (bitsandbytes, GPTQ). |
| **INT4 (NF4 / GPTQ / AWQ)** | 0.5 B/param | 1–3% drop typical | QLoRA inference, single-GPU 70B. |
| **INT2 / INT3** | Sub-bit | Larger drop, narrow use | Edge only. |

### Methods to name
- **Post-Training Quantization (PTQ)** — quantize after training. Fast.
- **GPTQ** — calibration-based PTQ, near INT3/INT4 quality with care.
- **AWQ (Activation-aware Weight Quantization)** — protects salient channels; popular for INT4 inference.
- **NF4 (4-bit NormalFloat)** — optimal 4-bit distribution for normally-distributed weights; backbone of QLoRA.
- **SmoothQuant** — shifts activation scale into weights to make INT8 easier.
- **Quantization-Aware Training (QAT)** — train with simulated quantization; highest quality, more effort.
- **FP8** — hardware-supported on Hopper (H100/H200); near-FP16 quality with twice the throughput.

### Effects on serving
| Lever | Memory | Throughput |
|---|---|---|
| FP16 → FP8 | -50% | +1.5–2x |
| FP16 → INT8 | -50% | +1.2–1.7x |
| FP16 → INT4 | -75% | +1.3–2x |

INT4 + AWQ is the workhorse for fitting big models on cheap GPUs.

---

<a name="kv"></a>
## 5. KV Cache & PagedAttention

Decoder-only models reuse computed Key/Value vectors for all prior tokens during generation — the **KV cache**. It's huge: for Llama-3-8B at 4k context, KV cache ≈ several GB per request.

### Naive KV management problems
- Pre-allocate worst-case per request → memory wasted.
- Many concurrent requests → memory fragmentation → OOM.

### PagedAttention (vLLM)
Inspired by OS virtual memory: split the KV cache into fixed **blocks** allocated on demand. Requests share the GPU; no per-request worst-case allocation; high utilization.

**Impact:** typically 2–4x throughput vs naive serving. The reason vLLM became the default.

### Prefix caching
If many requests share a long system prompt or few-shot, **prefix cache** the KV for that prefix and reuse it. Big TTFT win for repetitive prompts.

---

<a name="batching"></a>
## 6. Continuous Batching

Static batching (the old way): wait for N requests, run them together, return results. Bad for chat — slow requests delay short ones.

**Continuous batching** (a.k.a. in-flight batching): the scheduler can add a new request *mid-step*, evict completed ones, and dynamically grow/shrink the batch. Throughput goes up by 2–10x vs static batching while keeping per-request latency reasonable.

Supported by **vLLM**, **TGI**, **TensorRT-LLM**, **NVIDIA NIM**.

### Tuning knobs (vLLM)
- `max_num_seqs` — max concurrent requests in a batch.
- `max_num_batched_tokens` — total tokens crunched per step.
- `gpu_memory_utilization` — fraction of GPU used by KV cache (typically 0.85–0.95).

---

<a name="flash"></a>
## 7. FlashAttention & Kernel-Level Wins

### FlashAttention
Recomputes attention without materializing the full N×N matrix; tiles it to fit in SRAM. O(N²) memory → O(N). FlashAttention-2 and -3 improved throughput further.

Result: longer context, less memory, faster training and inference. Effectively mandatory for any modern transformer at scale.

### Other kernel wins
- **`torch.compile`** — TorchDynamo + Inductor; often 1.3–2x with one line.
- **TensorRT-LLM** — NVIDIA's compiler producing tightly optimized engines per GPU/shape; biggest perf, more build complexity.
- **CUDA Graphs** — eliminate kernel-launch overhead for static shapes.
- **xformers / FlashInfer** — fused attention kernels.

---

<a name="spec"></a>
## 8. Speculative Decoding & Draft Models

**Speculative decoding**: a small *draft* model proposes K next tokens; the large model verifies them in **one parallel forward pass**. If most drafts are accepted, you generate K tokens for the price of 1.

**Speedup:** 2–3x typical. Quality unchanged (only verified tokens emitted).

**Variants:**
- **Eagle / Medusa / Lookahead Decoding** — speculative without a separate draft model.
- **Self-speculation** — same model in shallow mode drafts for itself.
- Built into vLLM, TensorRT-LLM, llama.cpp.

**Catch:** higher GPU memory (you keep both models loaded for the classic draft+target pattern).

---

<a name="distill"></a>
## 9. Model Distillation & Smaller Models

A 70B model is overkill for 80% of tasks. Distill or pick smaller.

- **Knowledge distillation** — train a small "student" model to mimic the outputs (or logits) of a big "teacher." Common for embedding models (e.g., Distil-MiniLM) and increasingly for LLMs.
- **Pick a smaller base.** Llama-3-8B fine-tuned often matches GPT-4 on a narrow task at 1/10th the cost. See [small-language-models.md](small-language-models.md).
- **Task-specific fine-tune** — a small fine-tuned model beats a giant zero-shot model on the narrow task.

Routing pattern: **small model handles 90% of queries; escalate to a big model only when needed** (low confidence / specific intent / human asks for "deep" answer).

---

<a name="prompt"></a>
## 10. Prompt-Level & Application-Level Tactics

Often the cheapest 2x is **shortening the prompt**.

- **Trim system prompts**: every system-prompt token is paid for on every call.
- **Few-shot only when it pays.** Often you can fine-tune away the few-shots.
- **Structured outputs (JSON Schema, tool calls)** — model emits less prose; fewer output tokens.
- **Compression**: `LLMLingua` (Microsoft) compresses prompts by removing low-utility tokens; up to 20x with small quality loss for some tasks.
- **Truncate retrieved context** to top-N most relevant; rerank to keep only what helps.
- **Stop sequences** — let the model stop early.
- **Don't ask for explanations** unless you need them.

### Routing by difficulty
A "router" (a small classifier or a cheap LLM) decides:
- Trivial → answer directly with a small model.
- Medium → answer with a mid-tier model.
- Complex → escalate to a large model.

Typical cost cut: 60–80%.

---

<a name="cache"></a>
## 11. Caching Strategies

| Cache | Hit on | When it helps |
|---|---|---|
| **Exact response cache** | Identical prompt | FAQ-style traffic, deterministic prompts. Cheap (Redis). |
| **Semantic cache** | Cosine-similar query | Paraphrases of the same question. Embedding lookup + threshold. |
| **Prefix / KV cache** | Shared prompt prefix | Repeated system prompts, few-shots — within the same server. |
| **Document cache** | Same retrieval | Pre-compute embeddings; cache reranker outputs. |
| **Tool-result cache** | Same tool call args | Expensive API calls (search results, DB queries). |

**Watch out:**
- Semantic caches can return *wrong* answers if the threshold is too loose. Calibrate carefully; A/B before rolling out.
- Cache invalidation on knowledge-base updates — tag entries with index version.
- Privacy — never share cache across tenants.

**Hit rates of 20–40% are common** in production chatbots; that's a 20–40% cost cut for the work of a Redis cluster.

---

<a name="playbook"></a>
## 12. Practical Tuning Playbook

The order I'd attack a cost/latency problem:

1. **Measure first.** Profile TTFT, ITL, tokens-in/out, GPU util, KV cache utilization, queue depth.
2. **Trim the prompt.** Often a 30% win for one PR.
3. **Add a cache.** Exact + semantic.
4. **Right-size the model.** Try the next tier down; eval; ship if it passes.
5. **Quantize.** INT4-AWQ on the serving model usually saves 50% memory, +30% throughput; verify quality.
6. **Continuous batching + PagedAttention.** Switch to vLLM/TGI if not already.
7. **Add speculative decoding** if your model supports it and ITL is the pain.
8. **Right-size the GPU.** L4/L40s for 8B–13B, A10/A100 for 30B–70B, H100/H200 for 70B+. Spot instances for batch workloads.
9. **Route by difficulty** — small/big model split.
10. **Distill or fine-tune** a small model on your task.
11. **Reserved/Provisioned (PTU/Bedrock Provisioned/Vertex reservation)** for steady high-volume routes.
12. **Re-measure.** Don't celebrate before the dashboards prove it.

---

<a name="resources"></a>
## 13. External Resources & Further Reading

### Foundational papers (worth at least skimming)
- 📜 [FlashAttention — Dao et al., 2022](https://arxiv.org/abs/2205.14135)
- 📜 [FlashAttention-2 — Dao, 2023](https://arxiv.org/abs/2307.08691)
- 📜 [PagedAttention / vLLM — Kwon et al., 2023](https://arxiv.org/abs/2309.06180)
- 📜 [Speculative Decoding — Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)
- 📜 [Medusa — Cai et al., 2024](https://arxiv.org/abs/2401.10774)
- 📜 [GPTQ — Frantar et al., 2022](https://arxiv.org/abs/2210.17323)
- 📜 [AWQ — Lin et al., 2023](https://arxiv.org/abs/2306.00978)
- 📜 [SmoothQuant — Xiao et al., 2022](https://arxiv.org/abs/2211.10438)

### Serving frameworks
- 🤖 [vLLM](https://docs.vllm.ai/) — the OSS default
- 🤖 [TGI (Hugging Face)](https://huggingface.co/docs/text-generation-inference/)
- 🤖 [TensorRT-LLM (NVIDIA)](https://nvidia.github.io/TensorRT-LLM/)
- 🤖 [NIM (NVIDIA Inference Microservices)](https://docs.nvidia.com/nim/large-language-models/latest/introduction.html)
- 🤖 [Triton Inference Server](https://github.com/triton-inference-server/server)
- 🤖 [llama.cpp](https://github.com/ggerganov/llama.cpp) — local & quantized

### Quantization tooling
- 🛠️ [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) — 4/8-bit quantization
- 🛠️ [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ)
- 🛠️ [AutoAWQ](https://github.com/casper-hansen/AutoAWQ)
- 🛠️ [Optimum (HF)](https://huggingface.co/docs/optimum/index)

### Practical playbooks
- 📰 [vLLM blog — "How continuous batching enables 23x throughput"](https://www.anyscale.com/blog/continuous-batching-llm-inference)
- 📰 [Hugging Face — LLM Inference performance guide](https://huggingface.co/docs/transformers/llm_optims)
- 📰 [Lilian Weng — "Large Transformer Model Inference Optimization"](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/)
- 📰 [Eugene Yan — "Patterns for LLM systems"](https://eugeneyan.com/writing/llm-patterns/)

### Cost calculators
- 💰 [HuggingChat Pricing (HF)](https://huggingface.co/pricing)
- 💰 [OpenAI Pricing](https://openai.com/api/pricing/)
- 💰 [Anthropic Pricing](https://www.anthropic.com/pricing)
- 💰 [Azure OpenAI Pricing](https://azure.microsoft.com/pricing/details/cognitive-services/openai-service/)

### Related files in this repo
- [docker-kubernetes-for-ai.md](docker-kubernetes-for-ai.md) — where the optimized container runs
- [../05-multimodal-and-slms/small-language-models.md](../05-multimodal-and-slms/small-language-models.md) — picking smaller models is the biggest lever
- [../03-fine-tuning/parameter-efficient-tuning-methods.md](../03-fine-tuning/parameter-efficient-tuning-methods.md) — multi-LoRA serving for tenant fan-out
- [ab-testing-llm-evaluation.md](ab-testing-llm-evaluation.md) — eval before / after each optimization

---

<a name="qa"></a>
## 14. Interview Q&A

**Q: How would you cut LLM serving cost by half?**
A: Measure first. Then the usual suspects: trim prompt, add semantic cache, INT4-AWQ quantization, switch to vLLM with PagedAttention + continuous batching, route by query difficulty to smaller models for the easy 80%. Often you hit 50% with two or three of these.

**Q: Explain TTFT vs ITL and what affects each.**
A: TTFT = time-to-first-token, dominated by the prefill pass over the prompt — compute-bound, scales with prompt length and grows roughly linearly. ITL = inter-token latency during decode — memory-bandwidth-bound, dominated by KV cache reads. Shrinking prompt helps TTFT; quantization and smaller models help ITL.

**Q: What is PagedAttention?**
A: vLLM's KV cache management technique that allocates the cache in fixed-size blocks (like virtual memory pages), avoiding per-request worst-case allocation and fragmentation. Combined with continuous batching, it raises GPU utilization 2–4x.

**Q: Continuous vs static batching?**
A: Static batches a fixed set of requests through together — slow ones stall fast ones. Continuous batching dynamically adds new requests mid-step and evicts completed ones, keeping GPU saturated. Standard in vLLM/TGI/TensorRT-LLM; a foundational throughput win.

**Q: When would you quantize, and to what?**
A: Quantize when serving on cost-sensitive infra or fitting larger models on smaller GPUs. Default: FP16/BF16. Drop to FP8 on H100+ for speed with no quality loss; INT8 broadly works; INT4 (AWQ/GPTQ) for max compression with ~1–3% quality cost. Always re-eval after quantization.

**Q: What's speculative decoding and when does it help?**
A: A small draft model proposes K tokens; the large model verifies all K in parallel. If most are accepted, throughput goes up 2–3x per token without quality loss. Helps when ITL is the bottleneck and you can spare the GPU memory for the draft model.

**Q: How do you handle a long shared system prompt economically?**
A: Prefix caching — cache the KV state for the static prefix and reuse across requests. Big TTFT win. Also: shorten the prompt itself; replace few-shots with a fine-tune; consider LLMLingua compression.

**Q: When is a semantic cache risky?**
A: When the similarity threshold is too loose and returns answers to *different* questions. Mitigation: tight threshold, embedding model tuned for question similarity, A/B before rollout, store and surface confidence with each hit, ensure tenant isolation.

**Q: Hosted vs self-hosted — cost?**
A: At low volume hosted is cheaper (no GPU floor). At high steady volume self-hosted wins — a 7B model on a $2/hr GPU at 80% util processes millions of tokens for cents per million. Crossover point ≈ low millions of tokens/day for 7–13B; higher for 70B. Reserved/PTU for hybrids.

**Q: How do you pick GPU SKU?**
A: Match memory + throughput needs. L4/L40s — small models (7B INT4) at low cost. A10 — mid-volume serving. A100 — 30B–70B and training. H100/H200 — 70B+ with FP8, long context, top performance. Spot/preemptible for batch.

**Q: How do you debug "the model got slower this week"?**
A: Look at dashboards by component. TTFT up → prompt length grew, less prefix-cache hit, or batch sizes shifted. ITL up → memory pressure, KV cache fragmentation, queue depth pushing batches too big. Cost per call up but latency steady → output_tokens grew (prompt drift), or routing started sending more traffic to a bigger model.

**Q: The single most underrated optimization?**
A: **Routing.** Most production traffic doesn't need GPT-4 / Llama-70B. A small router and a small fine-tuned model can take 70–90% of traffic at 1/10th the cost without quality loss on those queries.

---

## Cheat-Sheet

```
Cost = (input + output tokens) × $/token
$/token shrinks with: quantization | batching | smaller model | better kernels

Order of attack:
  1. Measure (TTFT, ITL, tokens, GPU util)
  2. Trim prompt + add cache (free wins)
  3. Right-size the model
  4. Quantize (FP8 / INT8 / INT4-AWQ)
  5. vLLM-style serving (PagedAttention + continuous batching)
  6. Speculative decoding
  7. Route by query difficulty (small model for the 80%)
  8. Distill / fine-tune a smaller model
  9. Reserved compute (PTU) for steady volume

UX:  TTFT matters less than smooth ITL  → stream tokens
Watch: cold start, KV cache fragmentation, prompt drift, output verbosity creep
```

**Mental model:** *Cost is a system property — there's no single knob. You pay tokens, GPUs, and engineer-hours; cut the biggest one first, then iterate.*
