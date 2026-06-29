# Small & Tiny Language Models (SLMs / TLMs)

> **Topic:** SLMs, TLMs, on-device models, distillation
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)
> **Note:** JD lists "LLM / SLM / TLM" explicitly — be ready to talk all three.

---

## Table of Contents

0. [Beginner Primer — Big, Small, Tiny](#primer)
1. [What LLM / SLM / TLM Mean](#definitions)
2. [Why SLMs Matter in 2026](#why)
3. [The Notable Models](#models)
4. [When to Pick an SLM Over an LLM](#when)
5. [Distillation, Quantization, Pruning — How SLMs Get Small](#how-small)
6. [On-Device & Edge Deployment](#edge)
7. [Fine-Tuning an SLM](#finetune)
8. [Cost & Quality Trade-offs (Concrete)](#tradeoffs)
9. [Practical Use Cases](#use-cases)
10. [External Resources & Further Reading](#resources)
11. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Big, Small, Tiny

```
   The "size tiers" of language models
   ──────────────────────────────────────────────────────────
   LLM  (Large)   30B+ parameters       cloud GPUs only
                  e.g. GPT-4o, Llama-3-70B, Claude

   SLM  (Small)   1B – 30B              one GPU; sometimes a laptop
                  e.g. Llama-3-8B, Phi-4, Mistral-7B, Gemma-9B

   TLM  (Tiny)    < 1B                  phones, browsers, embedded
                  e.g. Phi-3-mini, Llama-3.2-1B, SmolLM2-360M

   "B" = billion parameters (model weights)
```

### What "parameters" actually means
Each parameter is one number inside the model. A 7B model has ~7 billion numbers. Each number occupies 1–2 bytes (depending on precision). So a 7B model in 16-bit (FP16) is ~14 GB on disk and in memory.

### Why this matters for *your* job
- **Cost.** Inference cost roughly tracks model size. A 7B can be 100× cheaper per token than a 70B.
- **Latency.** Smaller = faster response, especially on edge devices.
- **Privacy.** Smaller fits on a phone or in an air-gapped network → data never leaves.

### Words you'll see
| Word | Plain meaning |
|---|---|
| **Distillation** | Training a small "student" to mimic a big "teacher." How many SLMs are born. |
| **Quantization** | Storing weights in fewer bits (e.g., 4-bit). Shrinks memory ~4×, tiny quality cost. |
| **Pruning** | Removing weights that contribute little. Smaller, faster. |
| **On-device** | Model runs locally on a phone/laptop/IoT, not in the cloud. |
| **GGUF** | Standard file format for `llama.cpp` — used to run quantized models locally. |
| **llama.cpp** | A C++ runtime for running LLMs on a laptop CPU/GPU. The reason local LLMs are usable. |
| **Routing** | Sending easy queries to a cheap small model, escalating hard ones to a big model. |

New to LLMs at all? Skim [chapter-01-what-is-rag.md](../01-rag-fundamentals/chapter-01-what-is-rag.md) for the basics first.

---

<a name="definitions"></a>
## 1. What LLM / SLM / TLM Mean

There's no universal cutoff, but the working consensus in 2026:

| Tier | Parameter range | Examples | Where they run |
|---|---|---|---|
| **LLM** (Large) | >~30B (often ≥70B) | GPT-4o, Claude, Gemini, Llama-3-70B, Mixtral-8x22B | Cloud GPUs only. |
| **SLM** (Small) | ~1B–~30B | Phi-3/4, Llama-3-8B, Mistral-7B, Gemma-2-9B, Qwen-2.5-7B, SmolLM2-1.7B | Single GPU; small servers; some on laptops. |
| **TLM** (Tiny) | <~1B (sometimes called "nano") | Phi-3-mini, SmolLM2-360M, MobileLLaMA, Gemma-2B, Llama-3.2-1B | Phones, browsers, microcontrollers. |

**Analogy — the kitchen knives:**
- **LLM** = the chef's heavy 12-inch — versatile, expensive, two-handed.
- **SLM** = the 6-inch utility — handles 80% of jobs at a fraction of the weight.
- **TLM** = the paring knife — fits in a pocket; perfect for one thing; the *only* option in tight spaces.

Right tool, right job. A serious cook owns all three.

---

<a name="why"></a>
## 2. Why SLMs Matter in 2026

A few years ago "small" meant "stupid." Not anymore. SLMs have closed the gap dramatically because of:

- **Better data curation** (Phi/SmolLM trained on synthetic, filtered, textbook-quality data).
- **Better training techniques** (DPO, ORPO, longer training schedules).
- **Distillation from larger teachers** (a 7B can imitate a 70B's behavior on a task).
- **Hardware optimization** (FlashAttention, FP8, ARM/NPU inference stacks).

Result: on **most narrow business tasks**, a fine-tuned 7B can match GPT-4 zero-shot — at 1/100th the cost, on-device, with full data sovereignty.

Why JDs ask about SLM/TLM:
1. **Cost.** Inference is the dominant ongoing cost; SLMs make profitable products possible.
2. **Latency.** Smaller = faster, especially on edge.
3. **Privacy.** Data never leaves the device.
4. **Air-gapped / regulated environments.** On-prem deployment requires a model that fits.
5. **Carbon.** A smaller model uses orders of magnitude less energy.

---

<a name="models"></a>
## 3. The Notable Models (Be Able to Name These)

### SLMs (1B–30B)
| Family | Notable releases | Strengths |
|---|---|---|
| **Llama 3.x / 4** (Meta) | 3-8B, 3-1B/3B, 4-* | Strong general, broad ecosystem support. |
| **Mistral / Mixtral / Pixtral** | 7B, 8x7B (MoE), 12B, Pixtral-VL | Efficient, strong reasoning, multilingual. |
| **Phi-3 / Phi-4** (Microsoft) | 3.8B, 14B, mini-vision | Punches above its weight; "textbook" training data. |
| **Gemma-2 / 3** (Google) | 2B, 9B, 27B | Open, well-documented, strong base for fine-tune. |
| **Qwen-2.5 / 3** (Alibaba) | 1.5B, 7B, 14B, 32B | Excellent multilingual (incl. Indian languages), tool-use. |
| **SmolLM2** (HF) | 135M, 360M, 1.7B | TLM/SLM sweet-spot for on-device. |
| **Granite** (IBM) | 3B, 8B + code models | Enterprise / business focus. |
| **DeepSeek** | -V2/V3 lite variants | Strong reasoning lineage at small size. |
| **DBRX, Command-R** | 7B–35B | Enterprise RAG / tool-use focus. |

### TLMs (<1B)
- **Phi-3-mini (3.8B)** is sometimes counted SLM, sometimes TLM.
- **Llama-3.2-1B / 3B** — on-device Llama.
- **SmolLM2-360M / 135M** — true tiny.
- **Qwen-2.5-0.5B / 1.5B** — small but capable.
- **Gemma-3 270M / 2B** — Google's edge.
- **MobileLLaMA, TinyLlama** — research lineage.

### Domain-specific small models
- **Code:** CodeLlama-7B, StarCoder2, DeepSeek-Coder, Phi-Code.
- **Embeddings:** BGE-small/base, GTE-small, E5-small, MiniLM.
- **Classifiers:** DistilBERT, MiniLM, MobileBERT.

---

<a name="when"></a>
## 4. When to Pick an SLM Over an LLM

**Use SLM when:**
- The task is *narrow* and well-specified (extraction, classification, format conversion, summarization in a domain).
- You can fine-tune (LoRA/QLoRA) on 1k–20k task examples.
- Latency or cost matters (chatbots, batch processing at scale, real-time UX).
- Data sovereignty or air-gapped deployment required.
- You're routing — let the SLM handle the easy 80%, escalate the hard 20%.

**Stick with LLM when:**
- Open-ended reasoning, multi-step planning across diverse domains.
- Very long context (some SLMs catch up here, but big models are still better).
- You don't have labeled task data and can't curate it.
- The PoC stage — don't optimize before you've shipped the simple version.

**Use TLM (<1B) when:**
- On-device / embedded / browser.
- Strict latency (sub-50ms response targets).
- Battery-sensitive workloads.
- Very narrow tasks: keyword detection, classification, simple structured generation.

---

<a name="how-small"></a>
## 5. How SLMs Get Small — The Toolbox

Three orthogonal techniques.

### Distillation
Train a small **student** model to imitate the outputs (or logits, or hidden states) of a large **teacher**.
- **Response distillation** — student matches teacher's final outputs.
- **Logit distillation** — student matches teacher's probability distributions (richer signal).
- **Feature/attention distillation** — student matches intermediate representations.

Phi family is a poster child: trained on synthetic textbook data produced by GPT-4 — distillation by curriculum.

### Pruning
Remove weights (or whole heads/layers) that contribute little.
- **Magnitude pruning** — drop the smallest-weight connections.
- **Structured pruning** — remove whole heads/layers/channels (much easier to actually accelerate inference, since you reduce shapes).
- **SparseGPT, Wanda** — modern one-shot pruning algorithms.

Rarely the dominant tool today (distillation + quantization are simpler), but useful for the last 20% of compression.

### Quantization
Lower precision (INT8/INT4/FP8). See [inference-cost-optimization.md](inference-cost-optimization.md). Doesn't change parameter count but cuts memory and bandwidth.

**Real shipping recipes** combine all three: a distilled small model, pruned slightly, served INT4 with AWQ.

---

<a name="edge"></a>
## 6. On-Device & Edge Deployment

The right runtimes per target:

| Target | Runtime | Format |
|---|---|---|
| **Phone (iOS)** | Core ML / MLX / llama.cpp | .mlpackage / GGUF |
| **Phone (Android)** | TFLite + NNAPI / ExecuTorch / llama.cpp | TFLite / GGUF |
| **Browser** | WebLLM (WebGPU) / TF.js / Transformers.js | GGUF / ONNX |
| **Microcontroller** | TFLite Micro / Candle | TFLite / .safetensors |
| **PC / Mac** | llama.cpp, Ollama, LM Studio | GGUF |
| **Server (CPU)** | ONNX Runtime, llama.cpp | ONNX / GGUF |
| **Server (GPU, small)** | vLLM, TGI | safetensors |

**llama.cpp / GGUF** is the universal "run anywhere" path: C++ inference, CPU + GPU + Metal + Vulkan, quantized formats (Q4_K_M, Q5_K_M, Q8_0). Pair with **Ollama** for easy local serving.

**Apple-specific:** MLX is fast on Apple Silicon; Core ML for App Store apps.

**Browser:** Transformers.js (HF) + ONNX Runtime Web runs small encoders client-side; WebLLM runs small LLMs over WebGPU.

---

<a name="finetune"></a>
## 7. Fine-Tuning an SLM

SLMs are **the** sweet spot for fine-tuning — full LoRA/QLoRA fits on a single consumer or mid-range GPU.

Workflow:
1. Pick base — instruct variant unless you have heavy task-specific data.
2. Curate 1k–20k high-quality (prompt, response) examples.
3. QLoRA on a single A100/4090 (often fits on a 24 GB GPU even for 8B–13B).
4. Eval against base on task metrics + LLM-judge + Garak safety.
5. Quantize to INT4-AWQ for serving.
6. Serve with vLLM with multi-LoRA — multiple fine-tunes share one base.

Deep dive: [fine-tuning.md](fine-tuning.md), [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md).

---

<a name="tradeoffs"></a>
## 8. Cost & Quality Trade-offs (Concrete)

Rough 2026 numbers — orders of magnitude, not specs:

| Model size | $ per 1M tokens (self-hosted, INT4 on L40s) | tokens/sec/GPU | "Good enough" tasks |
|---|---|---|---|
| 70B | $0.30–$0.60 | 30–50 | Frontier reasoning, multi-domain agents |
| 30B | $0.15 | 60–100 | Strong general assistant, code |
| 8B (fine-tuned) | $0.02–$0.05 | 200–400 | Narrow extraction, format, classification, customer support |
| 1–3B | $0.005 | 600–1500 | Mobile/edge, narrow tasks, routers |
| <500M (TLM) | $0.001 | 2000+ | Classifiers, NER, intent detection, on-device |

A fine-tuned 8B at ~$0.03 / 1M tokens vs GPT-4 at ~$10 / 1M tokens is a **300x cost gap** — if quality is acceptable on your task. That's the entire SLM thesis.

---

<a name="use-cases"></a>
## 9. Practical Use Cases

| Use Case | Right tier | Why |
|---|---|---|
| **Real-time customer-support chat** | 8B fine-tuned | High volume, narrow domain, latency-sensitive — perfect for SLM. |
| **Routing classifier** ("FAQ / billing / tech / escalate") | <1B classifier or TLM | Sub-10ms latency, simple decision. |
| **PII redaction on device** (mobile app) | TLM + classifier | Privacy, latency, offline. |
| **Code completion in IDE** | 1B–7B code SLM | Sub-300ms is the SLA; even 8B can be too slow on a CPU. |
| **On-prem chatbot for a bank's air-gapped network** | 8B–30B SLM | Data sovereignty mandate; no cloud. |
| **Batch classification of 10M documents** | 1–3B fine-tuned | Latency irrelevant, cost dominates. |
| **Voice IVR** | Small ASR + 7B LLM + TTS | Streaming end-to-end; latency budget tight. |
| **Multi-agent system with one "thinker" + many "doers"** | 70B thinker + 7B doers | Routing — most calls don't need the big model. |
| **Embedding generation at scale** | Distilled embedding model (BGE-small, MiniLM) | Per-query cost matters; embedding quality is well-served by small encoders. |

**My go-to interview story:** *"We had a banking chatbot on GPT-4 at $35k/month. I fine-tuned Llama-3-8B with QLoRA on 14k expert-curated tickets + DPO with 3k preference pairs. Eval: matched GPT-4 on RAGAS faithfulness and answer relevancy on our golden set, beat it on format-compliance. Served INT4-AWQ on L40s with vLLM + KEDA scaling on queue depth. Cost: $1.1k/month. Latency p95 dropped from 1.8s to 0.9s. Kept GPT-4 as fallback for 5% of routed-as-hard cases."*

---

<a name="resources"></a>
## 10. External Resources & Further Reading

### Run a small model locally — start here
- 🏠 [Ollama](https://ollama.com/) — one command to run Llama/Phi/Mistral on your laptop
- 🏠 [LM Studio](https://lmstudio.ai/) — desktop app for local models with a chat UI
- 🏠 [llama.cpp](https://github.com/ggerganov/llama.cpp) — the C++ runtime behind the local-LLM revolution
- 🏠 [GGUF model format spec](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)

### Model families (Hub pages)
- 🤗 [Llama 3.2 1B/3B (Meta)](https://huggingface.co/collections/meta-llama/llama-32-66f448ffc8c32f949b04c8cf)
- 🤗 [Phi-4 (Microsoft)](https://huggingface.co/microsoft/phi-4)
- 🤗 [Mistral-7B / Mixtral / Pixtral](https://huggingface.co/mistralai)
- 🤗 [Gemma-2 (Google)](https://huggingface.co/google/gemma-2-9b)
- 🤗 [Qwen 2.5 (Alibaba)](https://huggingface.co/Qwen) — strong multilingual incl. Indian
- 🤗 [SmolLM2 (Hugging Face)](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)
- 🤗 [Granite (IBM)](https://huggingface.co/ibm-granite)

### Distillation & compression
- 📜 [DistilBERT — Sanh et al., 2019](https://arxiv.org/abs/1910.01108) (the original distillation paper)
- 📜 [Phi-3 Technical Report](https://arxiv.org/abs/2404.14219) (synthetic-data distillation)
- 📜 [GPTQ — Frantar et al., 2022](https://arxiv.org/abs/2210.17323) (post-training INT4 quantization)
- 📜 [AWQ — Lin et al., 2023](https://arxiv.org/abs/2306.00978)
- 📜 [SparseGPT — Frantar & Alistarh, 2023](https://arxiv.org/abs/2301.00774) (pruning)

### Edge runtimes
- [TFLite (Android)](https://www.tensorflow.org/lite)
- [Core ML (iOS)](https://developer.apple.com/documentation/coreml)
- [MLX (Apple Silicon)](https://github.com/ml-explore/mlx)
- [ExecuTorch (PyTorch on mobile)](https://pytorch.org/executorch/)
- [WebLLM (browser, WebGPU)](https://webllm.mlc.ai/)
- [Transformers.js (browser)](https://github.com/xenova/transformers.js)
- [Candle (Rust)](https://github.com/huggingface/candle) — for embedded

### Beginner reading
- 🎥 [Sebastian Raschka — "Build a small LLM from scratch"](https://github.com/rasbt/LLMs-from-scratch)
- 📰 [HF Blog — SmolLM family](https://huggingface.co/blog/smollm)
- 📰 [Phi-4 announcement post](https://techcommunity.microsoft.com/blog/aiplatformblog/introducing-phi-4-microsofts-newest-small-language-model/4357090)

### Related files in this repo
- [../03-fine-tuning/fine-tuning.md](../03-fine-tuning/fine-tuning.md) — fine-tuning is the sweet spot for SLMs
- [../03-fine-tuning/parameter-efficient-tuning-methods.md](../03-fine-tuning/parameter-efficient-tuning-methods.md) — QLoRA on a 24GB GPU
- [../07-mlops-and-deployment/inference-cost-optimization.md](../07-mlops-and-deployment/inference-cost-optimization.md) — routing patterns + quantization
- [multimodal-models.md](multimodal-models.md) — small VLMs (SmolVLM, Pixtral)

---

<a name="qa"></a>
## 11. Interview Q&A

**Q: What's the difference between LLM, SLM, and TLM?**
A: Working definition: LLM ≥ ~30B, SLM 1B–30B, TLM < 1B. The lines are fuzzy; what matters is the deployment target — LLMs need cloud GPUs, SLMs fit single GPUs or large CPUs, TLMs fit phones/browsers/microcontrollers.

**Q: Why have SLMs become competitive in 2026?**
A: Better data curation (textbook-quality / synthetic / distilled), better training (DPO, longer training), better quantization (INT4-AWQ, FP8), and hardware advances. A fine-tuned 8B can match a zero-shot 70B on narrow tasks at 1/100th the cost.

**Q: When would you pick an SLM over GPT-4?**
A: Narrow task, sufficient labeled data for fine-tune, latency or cost constraints, data sovereignty, or routing where the SLM handles the easy 80% and a bigger model handles the rest.

**Q: How do you compress a large model into a small one?**
A: Three tools, often combined: (1) distillation — train a small student to imitate a large teacher; (2) pruning — remove redundant weights / heads / layers; (3) quantization — lower precision (INT8/INT4/FP8). In practice for production: distill + quantize is the default.

**Q: What is knowledge distillation?**
A: Training a small student model on a teacher's outputs. Three flavors: response (match final answer), logit (match probability distributions — richer signal), feature (match internal representations). Phi family is a strong example.

**Q: Best SLMs in 2026 to name?**
A: Phi-4, Llama-3.x-8B, Mistral-7B, Mixtral-8x22B (MoE), Gemma-2-9B/27B, Qwen-2.5-7B/14B, SmolLM2 for the tiny tier. Granite for enterprise. Plus domain SLMs (CodeLlama, DeepSeek-Coder, BGE for embeddings).

**Q: On-device LLM — what runtime?**
A: Phone → Core ML / ExecuTorch / llama.cpp. Browser → WebLLM (WebGPU) / Transformers.js. Mac/Linux laptop → llama.cpp / Ollama / LM Studio. Microcontroller → TFLite Micro / Candle. Format choice: GGUF for llama.cpp ecosystem, Core ML for iOS, TFLite for Android NNAPI, ONNX as the cross-platform bridge.

**Q: Quantization quality vs throughput?**
A: Each step trades quality for memory/throughput: FP16 → FP8 (minimal loss, 2x throughput on H100), → INT8 (<1% loss typical), → INT4-AWQ/GPTQ (1–3% loss, common for SLM serving). Re-eval on your task after quantization; don't trust the benchmark gap to predict your task.

**Q: Routing pattern — give an example.**
A: A small router (3B fine-tuned classifier, or a heuristic) inspects every query. Trivial / FAQ → cached or small-LLM answer. Medium → SLM (fine-tuned 8B). Hard or uncertain → escalate to LLM (GPT-4 / Llama-70B). Typical result: 60–80% cost reduction with quality maintained.

**Q: A "real" success story with an SLM?**
A: [Tell your fine-tuned-8B story from §9.]

**Q: Trade-offs of going small?**
A: Lower world-knowledge breadth — SLMs can miss obscure facts that big models recall easily. They reason less well on multi-step problems. They can be more brittle to prompt drift. Mitigations: pair with RAG for facts, use chain-of-thought prompting carefully, fine-tune on the task, and keep an LLM fallback for hard cases.

---

## Cheat-Sheet

```
LLM (>30B)   - cloud GPUs, frontier reasoning
SLM (1–30B)  - single GPU; fine-tune sweet spot; the new default for products
TLM (<1B)    - phones / browsers / embedded; classifiers, routers, tiny chatbots

Why SLM:
  - Cost     (100–300x cheaper than GPT-4 on narrow tasks)
  - Latency  (faster TTFT, smaller KV cache)
  - Privacy  (on-prem / on-device)
  - Sovereignty (air-gapped, regulated)

How small models stay capable:
  - Distillation (small student imitates big teacher)
  - Quantization (INT4 / FP8)
  - Pruning (last 20%)
  - Better data (textbook / synthetic / DPO)

Edge runtimes:
  iOS  -> Core ML / MLX        Browser -> WebLLM / Transformers.js
  Android -> ExecuTorch/TFLite Laptop  -> llama.cpp / Ollama
  Micro -> TFLite Micro / Candle

Production pattern:  Router → SLM for 80%, escalate to LLM for hard 20%.
```

**Mental model:** *Stop assuming bigger is better. Pick the smallest model that meets your quality bar — that's the cheapest, fastest, most private product you can ship.*
