# PyTorch — Use Cases for a GenAI Engineer

> **Topic:** PyTorch / Lightning / TorchServe
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Is This For Me?](#primer)
1. [Why PyTorch Won GenAI](#why)
2. [Mental Model — Tensors, Autograd, nn.Module](#mental-model)
3. [Use Case 1 — Fine-Tuning an LLM (LoRA / QLoRA)](#uc1)
4. [Use Case 2 — Building a Custom Embedding Model](#uc2)
5. [Use Case 3 — Multi-GPU / Distributed Training](#uc3)
6. [Use Case 4 — Inference Optimization](#uc4)
7. [Use Case 5 — Serving (TorchServe / vLLM / TGI)](#uc5)
8. [Use Case 6 — Multimodal & Custom Architectures](#uc6)
9. [Use Case 7 — Quick Research Prototyping](#uc7)
10. [The Ecosystem Around PyTorch](#ecosystem)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Is This For Me?

If you can hold this picture in your head, the rest will land:

```
   What is PyTorch?
   ─────────────────────────────────────────────────────────
   A Python library for working with TENSORS (multi-dimensional
   arrays of numbers) that:
     1) runs on the GPU for speed
     2) computes GRADIENTS automatically (autograd)
     3) lets you define NN layers as Python classes (nn.Module)

   It's the language almost every modern AI paper is written in.
```

### Words you'll see, in plain English
| Word | Plain meaning |
|---|---|
| **Tensor** | A NumPy array that can live on a GPU. Holds data and model weights. |
| **GPU / CUDA** | Graphics card / NVIDIA's GPU programming layer. Matrix ops 50–100× faster than CPU. |
| **Autograd** | PyTorch's "gradient calculator" — derivatives computed automatically. |
| **`nn.Module`** | The Python class you subclass to define a layer or model. |
| **`forward()`** | The method that says "given input, produce output." |
| **`.backward()`** | "Compute gradients now" — called during training. |
| **Optimizer (`optim`)** | Uses gradients to update weights (SGD, Adam, AdamW). |
| **Lightning / Accelerate** | Libraries that hide training-loop boilerplate. |
| **Hugging Face** | A separate ecosystem on top of PyTorch — where pretrained models come from. |

### If you're brand new
Skim [PyTorch's "60-Minute Blitz"](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) first. After that, everything below reads smoothly.

---

<a name="why"></a>
## 1. Why PyTorch Won GenAI

PyTorch is the **default framework for modern LLM work** — Hugging Face, vLLM, bitsandbytes, FlashAttention, PEFT, TRL, Axolotl, Unsloth, Diffusers, all of nanoGPT, Llama family code, and most research papers ship in PyTorch first.

Why it won:
- **Eager execution** from day one — write Python, debug Python; no graph-compile detour.
- **Dynamic graphs** — model can branch differently per batch (key for variable-length sequences, beam search, MoE).
- **Pythonic API** — `nn.Module`, `forward()`, just `.to(device)`.
- **CUDA ecosystem** rallied around it — most performance work targets PyTorch.
- **`torch.compile`** (since 2.x) closes the historical perf gap with TF/XLA.

**Analogy — the open-source operating system:**
PyTorch is to GenAI what Linux is to servers. Once a critical mass of contributors picked it, every accessory, driver, and tutorial converged. The network effect is the moat.

---

<a name="mental-model"></a>
## 2. Mental Model — Tensors, Autograd, nn.Module

Three primitives are 90% of PyTorch:

1. **`torch.Tensor`** — n-dim array with GPU support and autograd.
2. **Autograd** — every op records a computation graph; `.backward()` computes gradients automatically.
3. **`nn.Module`** — base class for layers/models; you inherit, declare submodules, define `forward()`.

```python
import torch, torch.nn as nn

class Toy(nn.Module):
    def __init__(self, vocab, dim):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab)

    def forward(self, x):
        return self.head(self.emb(x).mean(dim=1))

m = Toy(50000, 256).cuda()
x = torch.randint(0, 50000, (8, 32), device="cuda")
loss = nn.functional.cross_entropy(m(x), torch.randint(0,50000,(8,), device="cuda"))
loss.backward()
```

Mastering those three opens every PyTorch repo on the planet.

---

<a name="uc1"></a>
## 3. Use Case 1 — Fine-Tuning an LLM (LoRA / QLoRA)

The bread-and-butter GenAI engineer task. PyTorch + Hugging Face + PEFT + TRL.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset

bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.bfloat16)

tok   = AutoTokenizer.from_pretrained("meta-llama/Llama-3-8B-Instruct")
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3-8B-Instruct",
    quantization_config=bnb, device_map="auto")

lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                  target_modules=["q_proj","k_proj","v_proj","o_proj"])
model = get_peft_model(model, lora)

ds = load_dataset("json", data_files="train.jsonl")["train"]
SFTTrainer(model=model, tokenizer=tok, train_dataset=ds,
           dataset_text_field="text", max_seq_length=2048).train()
```

Full deep-dive in [fine-tuning.md](fine-tuning.md) and [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md).

---

<a name="uc2"></a>
## 4. Use Case 2 — Building a Custom Embedding Model

Off-the-shelf embeddings underperform on domain-specific retrieval (legal, medical). You fine-tune your own with PyTorch + **Sentence-Transformers** (which wraps PyTorch).

```python
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

model = SentenceTransformer("BAAI/bge-base-en-v1.5")

train_examples = [InputExample(texts=[q, doc], label=1.0) for q, doc in pairs]
loader = DataLoader(train_examples, batch_size=32, shuffle=True)
loss = losses.MultipleNegativesRankingLoss(model)

model.fit(train_objectives=[(loader, loss)], epochs=1, warmup_steps=100)
model.save("bge-acme-finance")
```

Now your RAG retriever speaks your domain. Often **the highest-leverage move** in a RAG project — a 5–10 point recall gain typical.

---

<a name="uc3"></a>
## 5. Use Case 3 — Multi-GPU / Distributed Training

When LoRA on one GPU isn't enough.

### Vocabulary you must own
- **DDP (DistributedDataParallel)** — each GPU has a full model copy; gradients are all-reduced. Standard for models that fit on one GPU.
- **FSDP (Fully Sharded Data Parallel)** — shards the model itself across GPUs; can train models larger than a single GPU's memory.
- **DeepSpeed / ZeRO** — Microsoft's library doing similar sharding (ZeRO-1/2/3) plus offloading to CPU/NVMe.
- **Tensor parallelism** — splits a single matrix multiplication across GPUs (Megatron-LM style). Needed for very large models.
- **Pipeline parallelism** — splits layers across GPUs and pipelines micro-batches.

### Practical entry point — Hugging Face Accelerate
```python
from accelerate import Accelerator

accel = Accelerator(mixed_precision="bf16")
model, opt, loader = accel.prepare(model, opt, loader)

for batch in loader:
    out = model(**batch)
    accel.backward(out.loss)
    opt.step()
    opt.zero_grad()
```

Launch with `accelerate launch --num_processes 4 train.py`. Accelerate transparently wraps DDP/FSDP/DeepSpeed.

For the largest jobs, you'd drop to **DeepSpeed config files** or **PyTorch FSDP** directly.

---

<a name="uc4"></a>
## 6. Use Case 4 — Inference Optimization

Production isn't just `.eval()` and call. Levers you should name:

| Lever | What it buys |
|---|---|
| `torch.compile(model)` | 1.3–2x speedup with one line on supported ops. |
| `bf16` / `fp16` | ~2x memory & throughput on Ampere+ GPUs. |
| `int8` / `int4` via bitsandbytes / GPTQ / AWQ | 2–4x memory; some quality cost; ideal for serving on smaller GPUs. |
| **FlashAttention** | Memory-efficient attention; required for long context. |
| **KV cache reuse** | Don't recompute attention K/V across decoding steps. |
| **Continuous batching** | vLLM/TGI dynamically batch in-flight requests. |
| **PagedAttention** (vLLM) | KV cache stored in non-contiguous blocks; raises throughput dramatically. |
| **Speculative decoding** | Small draft model proposes tokens; large model verifies in parallel. |
| **CUDA graphs** | Reduce kernel-launch overhead for fixed shapes. |

Full deep-dive in [inference-cost-optimization.md](inference-cost-optimization.md).

---

<a name="uc5"></a>
## 7. Use Case 5 — Serving

Pick the server by model type:

| Model type | Server |
|---|---|
| LLM (decoder-only generation) | **vLLM** (default), TGI, TensorRT-LLM, NVIDIA NIM |
| Encoder / classifier / embedding | **TorchServe**, Triton, FastAPI + ONNX Runtime |
| Diffusion (image gen) | Diffusers + custom FastAPI; xformers / Flash backends |
| Multi-modal LLM | vLLM (recent versions support VLMs) or NIM |

**vLLM minimal example:**
```python
from vllm import LLM, SamplingParams
llm = LLM(model="meta-llama/Llama-3-8B-Instruct", tensor_parallel_size=2)
out = llm.generate(["Write a haiku about Mumbai."], SamplingParams(temperature=0.7, max_tokens=64))
```

vLLM gives you a streaming OpenAI-compatible HTTP server with one CLI flag.

For embedding/classifier endpoints (intent classification, reranker, safety filter) TorchServe or a slim FastAPI + ONNX Runtime is often the right call — see [usecase-with-tensorflow.md](usecase-with-tensorflow.md) for TF alternatives.

---

<a name="uc6"></a>
## 8. Use Case 6 — Multimodal & Custom Architectures

Multimodal LLMs (LLaVA, Idefics, Qwen-VL, Pixtral) are PyTorch-native. Same for diffusion (Stable Diffusion, Flux) via the **Diffusers** library.

```python
from diffusers import StableDiffusionPipeline
import torch
pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-2-1", torch_dtype=torch.float16).to("cuda")
img = pipe("a calico cat astronaut on Mars, cinematic").images[0]
```

When you need a custom architecture — e.g., a small adapter that fuses image features into an LLM's embedding space — PyTorch's `nn.Module` makes it natural. TF would be unusual here.

See [multimodal-models.md](multimodal-models.md) for the depth tour.

---

<a name="uc7"></a>
## 9. Use Case 7 — Quick Research Prototyping

PyTorch's superpower is **iteration speed**. You can drop a `print(tensor.shape)` between any two ops, set a breakpoint, inspect gradients via `.grad`. The eager model means the *Python* debugger *just works*.

Pair with:
- **PyTorch Lightning** for boilerplate-free training loops with built-in DDP, checkpointing, logging.
- **Weights & Biases** or **MLflow** for experiment tracking.
- **Jupyter / VS Code interactive** for exploration.

Read 10 research repos on arXiv → 9 are PyTorch. This matters when interviews ask "have you reproduced a paper" — the answer is almost always PyTorch.

---

<a name="ecosystem"></a>
## 10. The Ecosystem Around PyTorch

Things you should be able to name:

- **Hugging Face** — Transformers, Datasets, Tokenizers, PEFT, TRL, Accelerate, Diffusers, Evaluate.
- **PyTorch Lightning / Fabric** — training loop abstraction.
- **DeepSpeed** — ZeRO sharding, offloading, inference engine.
- **bitsandbytes** — 8-bit and 4-bit quantization (powers QLoRA).
- **xformers / FlashAttention** — memory-efficient attention kernels.
- **vLLM / TGI / TensorRT-LLM** — LLM inference servers.
- **TorchServe** — general PyTorch model server.
- **PyTorch Geometric** — graphs (GNNs).
- **TorchAudio / TorchVision** — modality libs.
- **Sentence-Transformers** — embeddings.
- **PEFT** — adapters (LoRA, QLoRA, prefix tuning).
- **TRL** — SFT + DPO + RLHF training utilities.
- **ExecuTorch** — on-device PyTorch (mobile/edge).
- **ONNX** — interchange for cross-framework deployment.

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Official
- 📖 [PyTorch Docs](https://pytorch.org/docs/stable/index.html) — reference
- 🚀 [PyTorch Tutorials](https://pytorch.org/tutorials/) — the official quickstarts
- 🎓 [Deep Learning with PyTorch (book, free)](https://pytorch.org/assets/deep-learning/Deep-Learning-with-PyTorch.pdf)
- 📦 [PyTorch GitHub](https://github.com/pytorch/pytorch)

### Companion libraries
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) — models & tokenizers
- [PEFT](https://huggingface.co/docs/peft/index) — LoRA / QLoRA
- [TRL](https://huggingface.co/docs/trl/index) — SFTTrainer / DPOTrainer
- [Accelerate](https://huggingface.co/docs/accelerate/index) — multi-GPU made simple
- [Diffusers](https://huggingface.co/docs/diffusers/index) — image/audio gen
- [vLLM](https://docs.vllm.ai/) — LLM inference server
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) — training-loop abstraction

### Learn-from-code repos
- 🎥 [Andrej Karpathy — nanoGPT](https://github.com/karpathy/nanoGPT) — read every line
- 🎥 [Karpathy — "Let's Build GPT" video](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- 📦 [PyTorch Examples](https://github.com/pytorch/examples) — small canonical models

### Distributed-training references
- [PyTorch DDP tutorial](https://pytorch.org/tutorials/intermediate/ddp_tutorial.html)
- [FSDP (Fully Sharded Data Parallel) tutorial](https://pytorch.org/tutorials/intermediate/FSDP_tutorial.html)
- [DeepSpeed docs](https://www.deepspeed.ai/)

### Related files in this repo
- [huggingface-ecosystem.md](huggingface-ecosystem.md) — what you'll actually import most
- [usecase-with-tensorflow.md](usecase-with-tensorflow.md) — the alternative framework
- [../03-fine-tuning/fine-tuning.md](../03-fine-tuning/fine-tuning.md) — what you'll do with PyTorch first
- [../03-fine-tuning/parameter-efficient-tuning-methods.md](../03-fine-tuning/parameter-efficient-tuning-methods.md) — LoRA/QLoRA

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: Why is PyTorch dominant in GenAI?**
A: Eager-first ergonomics, dynamic graphs, Pythonic API, and the network effect — Hugging Face anchored on PyTorch and every research repo / inference engine / quant library followed. The ecosystem moat is huge.

**Q: What is autograd?**
A: PyTorch's automatic differentiation engine. Every tensor op records a node in a dynamic computation graph; calling `.backward()` traverses it to compute gradients. Lets you write models as plain Python and get gradients for free.

**Q: Eager vs graph mode? `torch.compile`?**
A: Eager runs op-by-op as you write. `torch.compile` (since 2.0) traces the model into an optimized graph (TorchDynamo + Inductor) for 1.3–2x speedups with minimal code changes. Mostly transparent; falls back to eager on unsupported ops.

**Q: DDP vs FSDP vs DeepSpeed ZeRO?**
A: DDP — full model copy per GPU, gradients all-reduced. Fine when model fits per GPU. FSDP — shards parameters, gradients, and optimizer states across GPUs; allows training models larger than one GPU. DeepSpeed ZeRO 1/2/3 — Microsoft's equivalent with CPU/NVMe offload. FSDP is PyTorch-native; DeepSpeed is more featured for huge scale.

**Q: How would you fine-tune a 70B model with limited compute?**
A: QLoRA via PEFT — 4-bit NF4 quantized base in bitsandbytes, LoRA adapters in bf16, paged optimizers, FSDP across a few A100/H100s, Accelerate or DeepSpeed for the launcher. Mostly the recipe in `trl`'s SFTTrainer examples.

**Q: What's FlashAttention?**
A: Memory-efficient attention kernel that computes softmax(Q·Kᵀ/√d)·V without materializing the full N×N attention matrix. Slashes memory from O(N²) to O(N) and is faster. Essential for long-context training and inference.

**Q: How do you serve an LLM at scale?**
A: vLLM (or TGI / TensorRT-LLM / NIM). They give continuous batching + PagedAttention + multi-LoRA + OpenAI-compatible HTTP. For 7B–70B on a few GPUs, vLLM with `tensor_parallel_size` is usually the right starting point.

**Q: PyTorch vs TensorFlow today?**
A: PyTorch for training/research/LLMs; TensorFlow when the deployment target dictates (TFLite for mobile, TF-Serving in established estates, TFX for governed pipelines). See [usecase-with-tensorflow.md](usecase-with-tensorflow.md).

**Q: How do you debug a model that diverges during training?**
A: First, log loss every step + gradient norms. NaN gradients → likely LR too high, bf16 vs fp16 issue, or exploding values; gradient clipping helps. Plateau → LR too low or data issue. Inspect a few batches manually. Use `torch.autograd.detect_anomaly()` to find the offending op (slow; debug-only).

**Q: Mixed precision — what and why?**
A: Train activations and computations in bf16/fp16 (faster, less memory) while keeping master weights and gradients in fp32 for stability. bf16 is safer than fp16 (wider exponent range) — use it on Ampere+ GPUs. ~2x throughput + memory.

**Q: When would you NOT use PyTorch?**
A: When deploying to mobile/edge/browser where TFLite or TF.js / ExecuTorch is the runtime; when working in a Google Cloud TF/TPU shop where the rest of the pipeline is TF; when interfacing with a TFX-based MLOps stack.

---

## Cheat-Sheet

```
Primitives:    Tensor + Autograd + nn.Module
Training:      transformers + PEFT + TRL + Accelerate (or DeepSpeed/FSDP)
Inference:     vLLM (LLMs) | TorchServe (classifiers) | Diffusers (images)
Optimize:      torch.compile, bf16, FlashAttention, KV cache, vLLM batching
Quantize:      bitsandbytes (QLoRA), GPTQ, AWQ
Multi-GPU:     DDP < FSDP < DeepSpeed ZeRO (in order of complexity/scale)
Edge:          ExecuTorch | ONNX Runtime

Default GenAI stack in 2026:
  PyTorch + Hugging Face + PEFT + TRL + Accelerate + vLLM
```

**Mental model:** *PyTorch is the lingua franca of GenAI. Everything else slots into it.*
