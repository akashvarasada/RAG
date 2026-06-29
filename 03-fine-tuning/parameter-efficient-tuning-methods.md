# Parameter-Efficient Tuning Methods (PEFT) — LoRA, QLoRA, Adapters, Prompt Tuning

> **Topic:** Efficient Fine-tuning
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Why Care About "Parameter-Efficient"?](#primer)
1. [Why PEFT Exists](#why)
2. [The PEFT Family — Map](#map)
3. [LoRA — The Workhorse](#lora)
4. [QLoRA — LoRA on a Diet](#qlora)
5. [Adapters](#adapters)
6. [Prompt Tuning & Prefix Tuning](#prompt-tuning)
7. [IA³ and Other Lightweights](#ia3)
8. [Choosing a Method](#choosing)
9. [Hugging Face PEFT — Practical Code](#code)
10. [Serving Multiple LoRA Adapters](#serving)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Why Care About "Parameter-Efficient"?

A modern LLM (Large Language Model) has **billions of weights** (numbers). "Full fine-tuning" updates *all of them* — that needs hundreds of GB of GPU memory and big bills.

**PEFT = Parameter-Efficient Fine-Tuning.** You freeze the big model and train only a *tiny* number of extra weights (often 0.1–1% of the total). Same quality on most tasks, fraction of the cost.

```
   Full fine-tuning             PEFT (e.g., LoRA)

   ┌────────────────────┐       ┌────────────────────┐
   │   Base model       │       │   Base model       │ (frozen — no change)
   │   (all 8B updated) │       │   (all 8B frozen)  │
   └────────────────────┘       └────────────────────┘
            +                              +
   ┌────────────────────┐       ┌──────────┐
   │  optimizer state   │       │ tiny     │ (~40M params,
   │  (huge!)           │       │ adapter  │  trained, ~0.5%)
   └────────────────────┘       └──────────┘

   Needs: A100 cluster           Needs: a single consumer GPU
```

### One-sentence definitions of the terms you'll meet
- **LoRA** (Low-Rank Adaptation) — adds two tiny matrices alongside the original weights; trains only those.
- **QLoRA** — LoRA where the *frozen* base is stored in 4-bit precision to save more memory.
- **Adapter** — a small extra layer inserted between transformer layers.
- **Prompt tuning** — learn a handful of magic "embedding vectors" that are fed into the model as a prefix.
- **Rank (`r`)** — the size of the LoRA matrices; small `r` (8–32) is enough.
- **Quantization** — storing weights in fewer bits (4-bit instead of 16-bit). See [../07-mlops-and-deployment/inference-cost-optimization.md](../07-mlops-and-deployment/inference-cost-optimization.md).

If those are clear, you can read the rest top-to-bottom.

---

<a name="why"></a>
## 1. Why PEFT Exists

Full fine-tuning of a 70B model updates ~70 *billion* parameters. That needs hundreds of GBs of GPU memory just for the optimizer state, plus a copy of the weights per training step. Most teams can't afford it.

**PEFT** (Parameter-Efficient Fine-Tuning) techniques **freeze the base model and train a small number of new or selected parameters** instead — typically 0.1%–1% of the total.

**Analogy — the sticky-note manual:**
Imagine the base model is a 1,000-page reference book. Instead of rewriting the whole book (full fine-tuning), you slip a few sticky-notes between pages saying "in this domain, read this instead." The book stays intact; the sticky-notes are tiny, cheap to print, and you can swap them out per customer.

### What you gain
- Train on **consumer GPUs** (24 GB, sometimes 8 GB).
- **Disk artifact is MBs**, not GBs — one base model, many adapters.
- Much less **catastrophic forgetting** — base weights are frozen.
- Cheap to **hot-swap adapters per tenant/task** at serve time.

### What you trade
- Slight quality gap vs full fine-tuning (usually <1–2% on benchmarks; often **zero** in practice).
- Method choice matters — picking poorly underperforms.

---

<a name="map"></a>
## 2. The PEFT Family — Map

| Family | What it adds/trains | Trainable % | Best at |
|---|---|---|---|
| **LoRA** | Low-rank matrices added in parallel to attention projections | ~0.1–1% | General-purpose; the default |
| **QLoRA** | LoRA on a 4-bit quantized base model | same as LoRA | Largest models on smallest GPUs |
| **Adapters (Houlsby/Pfeiffer)** | Small bottleneck MLP inserted between transformer layers | ~0.5–3% | Predates LoRA; modular, multi-task |
| **Prefix Tuning** | Trainable "virtual tokens" prepended to each attention layer's K/V | ~0.01–0.1% | Generation tasks, very low memory |
| **Prompt Tuning** | Trainable soft-prompt vectors at the input layer only | <0.01% | Very large models only; weak on small |
| **P-Tuning v2** | Like prefix tuning, applied to every layer; better small-model results | ~0.1% | Mid-size models, classification |
| **IA³** | Scales activations by learned vectors | ~0.01% | Extreme efficiency, sometimes near-LoRA quality |
| **BitFit** | Trains only bias terms of the base model | ~0.05% | Quick baseline; rarely best |

LoRA / QLoRA dominate the field today. Everything else is niche or historical.

---

<a name="lora"></a>
## 3. LoRA — The Workhorse

**LoRA (Low-Rank Adaptation, Hu et al. 2021)** is the technique you must know cold.

### The idea
For a frozen weight matrix `W` (shape `d × k`), instead of learning a full update `ΔW`, learn a **low-rank approximation**:

```
ΔW = B · A     where A is r × k,  B is d × r,  and r ≪ d, k
```

So updated forward pass is `(W + B·A) · x`.
You train only `A` and `B`. `r` (the rank) is typically **8, 16, 32, 64**.

**Visual — what happens inside one layer:**

```
   Before LoRA                       After LoRA

          x (input)                          x
           │                                 │
           ▼                          ┌──────┴──────┐
        ┌─────┐                       │             │
        │  W  │ (frozen weight,       ▼             ▼
        │ d×k │  e.g. 4096×4096)   ┌─────┐      ┌───────┐
        └─────┘                    │  W  │      │  A    │ (r × k,
           │                       │frozen│      │ small)│  trained
           ▼                       └──┬──┘      └───┬───┘
        output                       │             ▼
                                     │          ┌───────┐
                                     │          │  B    │ (d × r,
                                     │          │ small)│  trained
                                     │          └───┬───┘
                                     ▼              ▼
                                       (+ residual add)
                                            │
                                            ▼
                                          output
```

Trained parameters per layer: `(r × k) + (d × r)` — far smaller than `d × k` of W.

**Analogy — the cheap renovation:**
You don't repaint every wall in a 10,000 sq-ft office (W). You install a thin removable panel (`B·A`) over the walls that matter. Tiny, reversible, swappable per tenant.

### Where it's applied
By default, on the **attention projection matrices** (`q_proj`, `v_proj`, sometimes `k_proj`, `o_proj`). Modern recipes also target the **MLP projections** (`gate_proj`, `up_proj`, `down_proj`) for stronger results.

### Key hyperparameters
- **r (rank)** — capacity of the update. Higher r → more capacity, more memory. 8–32 is the sweet spot.
- **alpha** — scaling factor. Effective LR is roughly `alpha / r`. Common: `alpha = 2 * r`.
- **dropout** — 0.05–0.1.
- **target_modules** — which layers get LoRA. More modules → better quality, more parameters.

### Math intuition (quick)
The hypothesis: the **task-specific update** to a pre-trained model lives in a low-dimensional subspace. You don't need to express arbitrary updates — only the ones that matter for your task. So a rank-16 matrix is "expressive enough" for most adaptations.

### Quality vs cost
Empirically, LoRA matches full fine-tuning on most tasks at **~1% of trainable parameters**, ~3x less GPU memory, and adapters that are 10–100 MB on disk.

---

<a name="qlora"></a>
## 4. QLoRA — LoRA on a Diet

**QLoRA (Dettmers et al. 2023)** = **LoRA + 4-bit quantized base model + paged optimizers**.

### What it does
1. **Quantize** the base model weights to **4-bit NF4** (NormalFloat 4, an information-theoretically optimal 4-bit format for normally distributed weights).
2. Keep the LoRA adapters in **16-bit** (so gradients flow normally).
3. Use **double quantization** to compress the quantization constants themselves.
4. Use **paged optimizers** (CPU↔GPU paging) to handle memory spikes.

### Why it matters
You can fine-tune a **65B model on a single 48 GB GPU**, or a **7B model on a 12 GB consumer GPU**. Before QLoRA this was impossible.

### Quality
Within ~0.1–0.5% of full 16-bit LoRA on most benchmarks. Effectively free quality-wise; massive memory win.

**Analogy:** Storing the reference book in micro-print so it fits in your backpack, but writing your sticky-notes at full size so they're legible. The book is harder for *you* to re-read, but the model reads it electronically just fine.

---

<a name="adapters"></a>
## 5. Adapters (Houlsby / Pfeiffer)

Pre-dates LoRA. Insert a **bottleneck MLP** between transformer sub-layers:
```
x → Down-project (d → m) → non-linearity → Up-project (m → d) → residual add
```
Only the adapter weights train.

- **Houlsby adapter**: two adapters per layer (after attention, after FFN).
- **Pfeiffer adapter**: one per layer, after the FFN. Cheaper, similar quality.

**Pros:** Mature, well-studied, modular, easy to compose ("AdapterFusion" for multi-task).
**Cons:** Adds inference latency (extra layers in the forward path). LoRA can be **merged** into base weights at inference time → no latency overhead. Adapters cannot.

Today: adapters are mostly used in multi-task research; LoRA wins for production.

---

<a name="prompt-tuning"></a>
## 6. Prompt Tuning & Prefix Tuning

The model's weights are frozen entirely. You only learn a **continuous prompt** — a sequence of trainable vectors fed into the model.

### Prompt Tuning (Lester et al. 2021)
Prepend `n` trainable embedding vectors at the **input layer only**. That's it.
- Trainable params: `n × d` (tiny — `n=20`, `d=4096` → 80k params for a 7B model).
- Works **only on very large models** (>10B). On smaller models it underperforms.

### Prefix Tuning (Li & Liang 2021)
Like prompt tuning, but trainable vectors are injected into the **key/value of every attention layer**. More capacity, better quality on generation tasks. Still tiny.

### P-Tuning v2
Combines prefix tuning across all layers; best small-model results in this family. Useful for classification with mid-size encoders.

**When to use these:** when you have **dozens of tasks** to run on the same giant frozen model and need adapters in the kilobytes, not megabytes. Modern production rarely needs them — LoRA/QLoRA is more general.

---

<a name="ia3"></a>
## 7. IA³ — Even Lighter

**IA³ (Infused Adapter by Inhibiting and Amplifying inner activations)** learns three vectors per layer that **rescale** the activations of K, V, and the FFN's hidden state. ~0.01% trainable parameters, often surprisingly close to LoRA quality.

Niche but worth knowing the name — interviewers like seeing breadth.

---

<a name="choosing"></a>
## 8. Choosing a Method — A Decision Tree

```
Need to fine-tune ≥7B model?
├── GPU < 24 GB ─────────────► QLoRA
├── GPU 24–80 GB ────────────► LoRA (rank 16–32)
└── Multi-A100/H100 ─────────► LoRA (you can afford larger r and more target modules)

Many tasks, swap at runtime?     ► LoRA (merge or hot-swap adapters)
Tiny adapters, dozens of tasks?  ► Prompt/Prefix tuning
Multi-task with composition?     ► Adapters + AdapterFusion
Production latency critical?     ► LoRA, merged into base weights at inference time
```

**Default recommendation for 99% of teams in 2026:** **LoRA or QLoRA**, rank 16, alpha 32, target both attention and MLP projections.

---

<a name="code"></a>
## 9. Hugging Face PEFT — Practical Code

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

model_id = "meta-llama/Llama-3-8B-Instruct"

# 4-bit quantization config (QLoRA)
bnb = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="bfloat16",
    bnb_4bit_use_double_quant=True,
)

tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="auto")
model = prepare_model_for_kbit_training(model)

# LoRA config
lora = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj",
                    "gate_proj","up_proj","down_proj"],
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, lora)
model.print_trainable_parameters()
# trainable params: ~42M / ~8B (~0.5%)

# ... usual SFTTrainer training ...

# Save just the adapter (a few hundred MB or less)
model.save_pretrained("adapter-acme-support")
```

**Loading and merging for inference:**

```python
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")
model = PeftModel.from_pretrained(base, "adapter-acme-support")
# Option A: keep adapter separate (allows hot-swap)
# Option B: merge for zero inference overhead
model = model.merge_and_unload()
```

---

<a name="serving"></a>
## 10. Serving Multiple LoRA Adapters

Production gold: **one base model, many adapters**, swapped per request.

- **vLLM** supports multi-LoRA serving — pass `lora_request` per call.
- **TGI (Text Generation Inference)** and **NVIDIA NIM / TensorRT-LLM** also support hot-swap.
- **Cost**: marginal — adapters live in CPU RAM, paged into GPU on demand. Per-adapter memory: <1 GB.

**Killer use case:** SaaS where every customer wants a slightly tuned model. You ship one 70B base + 1,000 small adapters, route by `tenant_id`. Single GPU farm, thousand "personalized models."

**Analogy:** A coffee shop with one giant espresso machine (base) and a tray of syrups (adapters). The barista picks the syrup per customer; the machine never changes.

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Official
- 📖 [Hugging Face PEFT docs](https://huggingface.co/docs/peft/index) — the library reference
- 📖 [bitsandbytes (4-bit/8-bit quantization)](https://github.com/bitsandbytes-foundation/bitsandbytes)
- 📖 [TRL — `SFTTrainer` with PEFT](https://huggingface.co/docs/trl/sft_trainer)
- 🎓 [HF "PEFT methods explained"](https://huggingface.co/blog/peft) — friendly overview

### Foundational papers
- 📜 [LoRA — Hu et al., 2021](https://arxiv.org/abs/2106.09685)
- 📜 [QLoRA — Dettmers et al., 2023](https://arxiv.org/abs/2305.14314)
- 📜 [Adapters — Houlsby et al., 2019](https://arxiv.org/abs/1902.00751)
- 📜 [Prefix Tuning — Li & Liang, 2021](https://arxiv.org/abs/2101.00190)
- 📜 [Prompt Tuning — Lester et al., 2021](https://arxiv.org/abs/2104.08691)
- 📜 [IA³ — Liu et al., 2022](https://arxiv.org/abs/2205.05638)
- 📜 [AWQ — Lin et al., 2023](https://arxiv.org/abs/2306.00978) — quantization for serving

### Tools used in practice
- [Unsloth](https://github.com/unslothai/unsloth) — fastest QLoRA on a single GPU; great Colab notebooks
- [Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl) — YAML-driven LoRA/QLoRA training
- [vLLM multi-LoRA serving](https://docs.vllm.ai/en/latest/features/lora.html) — one base, many adapters

### Beginner-friendly walkthroughs
- 🎥 [Sebastian Raschka — LoRA in PyTorch from scratch](https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms)
- 📝 [HF blog — Fine-tune Llama with QLoRA in Colab](https://huggingface.co/blog/llama2#fine-tuning-with-peft)
- 📝 [Maxime Labonne — LoRA notebook](https://github.com/mlabonne/llm-course/blob/main/Fine_tune_Llama_2_in_Google_Colab.ipynb)

### Related files in this repo
- [fine-tuning.md](fine-tuning.md) — the general workflow PEFT plugs into
- [../04-frameworks/huggingface-ecosystem.md](../04-frameworks/huggingface-ecosystem.md) — broader HF tooling
- [../07-mlops-and-deployment/inference-cost-optimization.md](../07-mlops-and-deployment/inference-cost-optimization.md) — quantization for serving

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: Explain LoRA in 60 seconds.**
A: LoRA freezes the base model and adds a low-rank update `ΔW = B·A` in parallel to selected weight matrices (usually attention projections). It trains only A and B, which together hold maybe 0.1–1% of the parameters. Rationale: task-specific updates are empirically low-rank, so you don't need full-rank training. Adapters can be merged into base weights at inference time, so no latency overhead.

**Q: LoRA vs QLoRA?**
A: QLoRA = LoRA + 4-bit NF4 quantization of the frozen base + double quantization + paged optimizers. Same LoRA math, vastly less memory. Quality is essentially the same; you can fine-tune 65B on a single 48 GB GPU.

**Q: What does rank `r` control?**
A: Capacity of the update. Higher r → more expressive adapter, more memory, slower training. Diminishing returns past 32 for most tasks; 8–16 is often enough.

**Q: How do alpha and r relate?**
A: Effective scaling of the LoRA update is roughly `alpha / r`. Common convention: `alpha = 2*r`, so changing `r` doesn't require retuning the learning rate.

**Q: Which modules should LoRA target?**
A: Minimum: `q_proj`, `v_proj`. Better quality: also `k_proj`, `o_proj`, and the MLP projections (`gate_proj`, `up_proj`, `down_proj`). More modules → more parameters but better quality; almost always worth it.

**Q: Quality gap vs full fine-tuning?**
A: Usually within 0–2% on standard benchmarks; many tasks show no measurable gap. The gap matters less than the dataset and hyperparameter choices.

**Q: Why does LoRA reduce catastrophic forgetting?**
A: Base weights are frozen, so generic capabilities can't drift. Only the small adapter shifts; you can also discard it and recover the original model exactly.

**Q: Adapters vs LoRA — when would you prefer adapters?**
A: When you need explicit multi-task composition (AdapterFusion) or when you're working in an older codebase that already standardized on them. Otherwise LoRA wins because it can be **merged** into base weights — zero inference latency.

**Q: Why does prompt tuning work poorly on small models?**
A: With limited weights, the model can't extract enough signal from a few hundred trainable embedding vectors. Prompt tuning relies on the base model already encoding the abilities — the soft prompt just *steers* them. Bigger model, bigger steer.

**Q: How do you serve 100 different fine-tuned variants in production?**
A: One base model loaded once. Each fine-tune is a small LoRA adapter (tens of MB). Serve with vLLM/TGI multi-LoRA; route by tenant ID; adapters paged from CPU RAM as needed. Avoids 100x memory and 100x cold-start cost.

**Q: Common LoRA failure modes?**
A: (1) Rank too low for a hard task → underfit. (2) LR too high (1e-3+) → adapter blows up. (3) Targeting too few modules → quality cap. (4) Adapter trained at long context, served at short (or vice versa) — drop in quality. (5) Forgetting to apply the chat template at inference.

---

## Cheat-Sheet

```
LoRA   = frozen base + low-rank ΔW = B·A   (rank 8–32)
QLoRA  = LoRA on a 4-bit NF4 base          (huge memory win)
Adapter = bottleneck MLP between layers    (inference latency)
Prefix = trainable virtual tokens in KV    (very few params)
Prompt = trainable input embeddings only   (only works on huge models)
IA³    = learned rescaling vectors         (extreme efficiency)

Default in 2026:  QLoRA, r=16, alpha=32, target attn+MLP, lr 2e-4
Serving win:      one base + many adapters, hot-swap via vLLM/TGI
```

**Mental model:** *PEFT is teaching the model new tricks by slipping it a cheat-sheet, not by sending it back to school.*
