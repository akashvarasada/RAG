# Fine-Tuning LLMs — A Senior Engineer's Field Guide

> **Topic:** Model Customization / Fine-tuning
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Words You Must Know First](#primer)
1. [What Fine-Tuning Really Means](#what-it-is)
2. [Fine-Tuning vs Prompting vs RAG — When to Choose What](#vs-rag)
3. [Types of Fine-Tuning](#types)
4. [The Full-Parameter Fine-Tuning Workflow](#workflow)
5. [Data: The 80% That Decides Success](#data)
6. [Training Mechanics (Loss, Tokens, Hyperparams)](#mechanics)
7. [Evaluation — Did Fine-Tuning Help?](#evaluation)
8. [Common Pitfalls](#pitfalls)
9. [Practical Use Cases](#use-cases)
10. [External Resources & Further Reading](#resources)
11. [Interview Q&A](#qa)

> PEFT (Parameter-Efficient Fine-Tuning — LoRA / QLoRA / prompt tuning / adapters) gets its own file: [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md).

---

<a name="primer"></a>
## 0. Beginner Primer — Words You Must Know First

Before this page makes sense, you need a feel for these terms:

| Word | What it means (plain English) |
|---|---|
| **Pre-training** | The factory training of a base LLM — read most of the internet, learn language. Done by big labs (Meta, OpenAI, Mistral). Costs millions. |
| **Fine-tuning** | A *small* extra training on top of a pre-trained model using *your* data. Costs little. The subject of this page. |
| **Weights / parameters** | The billions of numbers inside a model. Training = adjusting those numbers. |
| **Token** | A chunk of text the model sees as one unit. ~4 characters in English, on average. "Hello world" ≈ 2 tokens. |
| **Loss** | One number that says "how wrong was the model on this batch?" Training works by repeatedly reducing it. |
| **Epoch** | One full pass over your training dataset. Most fine-tunes use 1–3 epochs. |
| **Learning rate (LR)** | How big a step the optimizer takes each batch. Wrong LR is the #1 cause of bad fine-tunes. |
| **GPU / VRAM** | Graphics card and its memory. Fine-tuning needs lots of VRAM; large models need 80GB+ GPUs. |
| **Base vs Instruct model** | Base = raw "next-token predictor." Instruct = already trained to follow chat instructions. Most fine-tunes start from Instruct. |
| **SFT** | Supervised Fine-Tuning — show the model `(input, ideal output)` pairs. The standard recipe. |
| **PEFT / LoRA / QLoRA** | Cheap fine-tuning that updates only a tiny fraction of weights. See [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md). |
| **Hugging Face (HF)** | The "GitHub for ML models" — where you'll download base models and upload your fine-tuned ones. |

If those are clear, the rest will land. New to all of this? Skim Hugging Face's [free LLM Course](https://huggingface.co/learn/llm-course) first.

---

<a name="what-it is"></a>
## 1. What Fine-Tuning Really Means

**Fine-tuning** = take a pre-trained model and continue training it on your own data so it adapts to a new style, format, or domain.

**Analogy — the new hire:**
- **Pre-training** is school + college: the model learned the language and general world knowledge from the public internet.
- **Fine-tuning** is the onboarding playbook your company gives a new joiner — same person, same brain, but now they know your tone, your jargon, your forms.
- **Prompting** is sticking a sticky-note on their monitor for one task.
- **RAG** is giving them access to your company's wiki to look things up.

You usually **don't fine-tune to teach facts** — you fine-tune to teach **behaviour, format, or style**. Facts belong in RAG.

---

<a name="vs-rag"></a>
## 2. Fine-Tuning vs Prompting vs RAG — When to Choose What

| Need | Best Tool | Why |
|---|---|---|
| Up-to-date facts, citations | **RAG** | New facts arrive daily; you don't want to retrain weekly. |
| Consistent JSON output / brand voice / refusal style | **Fine-tune** | A behaviour pattern is hard to fit in a prompt reliably. |
| One-off task, low volume | **Prompting** | Cheapest and fastest; no infra. |
| New domain language (medical, legal jargon) | **Fine-tune** or domain-pretrain | Vocabulary the base model barely saw. |
| Tool-using agent | **Prompting + RAG**, fine-tune only if cheaper models can't follow the schema | Fine-tuning for tools usually solves a prompt-engineering failure. |

**Interview rule of thumb:** *"Fine-tune for form, RAG for facts, prompt for one-offs."*

You can combine them — e.g., a fine-tuned model for tone, sitting on top of a RAG pipeline for facts.

---

<a name="types"></a>
## 3. Types of Fine-Tuning

### 3.1 Continued pre-training (a.k.a. domain-adaptive pre-training)
Keep training the base LM on raw unlabeled domain text (clinical notes, legal contracts) with the next-token objective. Teaches **vocabulary and domain prior**, not behaviour.

### 3.2 Supervised Fine-Tuning (SFT)
The standard. Train on `(prompt, response)` pairs so the model learns to produce the response shape you want. **This is what people usually mean by "fine-tuning".**

### 3.3 Instruction Tuning
A specific flavour of SFT where the dataset is many `(instruction, response)` pairs across diverse tasks — turns a base model into a chat-following model.

### 3.4 Preference Optimization (RLHF / DPO / ORPO)
After SFT, teach the model **which of two outputs is better** using human preference pairs.
- **RLHF** — reward model + PPO. Powerful, complex, unstable.
- **DPO (Direct Preference Optimization)** — same outcome via a single loss, no separate reward model. Modern default.
- **ORPO** — merges SFT and preference learning into one step.

### 3.5 PEFT (LoRA, QLoRA, prefix tuning, etc.)
Train **only a small fraction** of weights. See dedicated file.

**Typical post-training stack today:** Base model → SFT → DPO. RLHF used by frontier labs only.

---

<a name="workflow"></a>
## 4. The Full-Parameter Fine-Tuning Workflow

```
1. Define the behaviour change you want (write it down in one sentence)
2. Collect/curate dataset (5k–50k high-quality examples beats 1M noisy)
3. Pick base model (size matched to budget; instruct vs base)
4. Format data (chat template matters!)
5. Train (Hugging Face Trainer / TRL / Axolotl / Unsloth)
6. Evaluate on a held-out set + side-by-side vs base
7. Quantize / merge / serve
8. Monitor in production; collect failure cases for next round
```

**Hello-world with Hugging Face Transformers (SFT, full parameter):**

```python
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset

model_id = "meta-llama/Llama-3-8B"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype="bfloat16")

ds = load_dataset("json", data_files="train.jsonl")["train"]

args = TrainingArguments(
    output_dir="out",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=2e-5,
    num_train_epochs=3,
    bf16=True,
    logging_steps=20,
    save_steps=500,
)

SFTTrainer(model=model, tokenizer=tok, args=args, train_dataset=ds,
           dataset_text_field="text", max_seq_length=2048).train()
```

For anything bigger than ~7B parameters, full fine-tuning needs serious GPUs (A100/H100, multiple nodes). That's why **LoRA/QLoRA dominates in practice** — see PEFT file.

---

<a name="data"></a>
## 5. Data — The 80% That Decides Success

**Quality > quantity, always.** A study from Meta (LIMA, 2023) showed 1,000 carefully curated examples can rival 50k noisy ones.

### Dataset hygiene checklist
- **Deduplicate** — near-duplicates teach the model to overfit phrases.
- **Decontaminate** — remove anything that overlaps with your eval set. (Otherwise eval numbers lie.)
- **Balance** — if 90% of examples are refunds, the model learns to talk about refunds even when asked about delivery.
- **Cover edge cases** — refusals, ambiguous inputs, multilingual if needed.
- **Format consistency** — same chat template, same system prompt at train and inference.

### Format example (chat template)
```json
{"messages": [
  {"role": "system", "content": "You are an Acme support agent."},
  {"role": "user", "content": "I want a refund for order #123."},
  {"role": "assistant", "content": "I've checked order #123... [policy answer]"}
]}
```

**Common mistake:** training with one template, serving with another — the model silently degrades. *Always apply the model's official chat template via `tokenizer.apply_chat_template`.*

---

<a name="mechanics"></a>
## 6. Training Mechanics

### Objective
Standard causal language-modeling loss — cross-entropy on next token. For SFT, you typically **mask the prompt tokens** so loss is computed only on the response (otherwise the model wastes capacity learning to predict your prompts).

### Key hyperparameters
- **Learning rate**: 1e-5 to 5e-5 for full fine-tune; 1e-4 to 3e-4 for LoRA. Wrong LR is the #1 cause of "fine-tuning made it worse."
- **Epochs**: 1–3 typically. More → overfit.
- **Batch size**: use gradient accumulation if GPU-bound.
- **Warmup ratio**: 0.03–0.10 — prevents early instability.
- **Weight decay**: 0.01–0.1.
- **bf16/fp16**: bf16 if your GPU supports it (A100+) — more stable.

### What to watch during training
- Training loss going down + eval loss going up → **overfitting**, stop early.
- Loss spikes → LR too high or bad data row; check the offending step.
- Loss plateaus near base-model level → dataset too small or too easy.

---

<a name="evaluation"></a>
## 7. Evaluation — Did Fine-Tuning Actually Help?

You **must** measure against the base model, not in isolation.

### Three layers
1. **Automatic metrics on a held-out set:** exact-match, ROUGE/BLEU for summarization, format-validity rate (does it produce valid JSON?), task-specific accuracy.
2. **LLM-as-judge:** use a stronger model to score side-by-side outputs against the base model. Cheap, scales, but biased — use it as a signal, not gospel.
3. **Human eval:** 50–200 cases reviewed by domain experts. Required before launch.

### A/B testing in production
Route, say, 10% of traffic to the fine-tuned model. Track:
- Task success rate (e.g., resolved-without-escalation)
- User thumbs up/down
- Latency and cost delta
Roll out only if win is statistically real and side effects (refusals, hallucinations) didn't get worse.

### Regression testing
Always run an "abilities" eval — does the fine-tuned model still pass your original safety, multilingual, and reasoning checks? Common shock: fine-tuning on customer-support data makes the model worse at maths because you've nudged its distribution.

---

<a name="pitfalls"></a>
## 8. Common Pitfalls

1. **Catastrophic forgetting** — model learns your task but forgets general skills. Mitigate with a small % of general data in the mix, or use PEFT (LoRA adapters don't touch base weights).
2. **Overfitting to format quirks** — model learns to always start with "Sure! ". Diversify your assistant responses.
3. **Train/serve template mismatch** — see §5.
4. **Evaluating only on the dev set you trained on** — your numbers are fiction.
5. **Trying to teach facts via fine-tuning** — leaks slowly, hallucinates around edges. Use RAG.
6. **Skipping safety re-evaluation** — fine-tuning can *unalign* a safety-tuned model. Re-run red-team (Garak) after.
7. **Choosing the wrong base** — fine-tuning a base model when you needed instruct; or vice versa. Instruct is usually a better starting point unless you're doing heavy task-specific work.

---

<a name="use-cases"></a>
## 9. Practical Use Cases (talk-tracks)

| Use Case | Why fine-tune |
|---|---|
| **Strict JSON tool-call format** | A 7B fine-tuned model can hit 99% format compliance vs ~85% with prompting alone, at 1/10th the cost of GPT-4. |
| **Brand voice / chatbot persona** | Tone consistency across thousands of responses; prompt-only persona drifts. |
| **Domain summarization (radiology reports)** | Base model uses wrong vocabulary; fine-tune on 20k paired report/summary examples. |
| **Refusal & safety alignment for an internal tool** | Tighten what the model is willing to do for your specific compliance regime. |
| **Code generation in a private DSL** | Base model never saw your DSL; SFT on 5k examples teaches the syntax. |
| **Multilingual support for a low-resource language** | Continued pre-training on the target language, then SFT for tasks. |

**My go-to interview story:** *"We had GPT-4 doing claim-letter generation at $0.04/call with 88% acceptance. I curated 12k expert-reviewed letters, did LoRA SFT on Llama-3-8B, evaluated with LLM-as-judge + 200 human reviews. Hit 91% acceptance at $0.002/call. Saved ~$30k/month. Re-ran Garak after — no new safety regressions."*

---

<a name="resources"></a>
## 10. External Resources & Further Reading

### Official & free courses
- 🎓 [Hugging Face LLM Course](https://huggingface.co/learn/llm-course) — the canonical starting point
- 📖 [HF Transformers docs — Training](https://huggingface.co/docs/transformers/training)
- 📖 [TRL (Transformer Reinforcement Learning) docs](https://huggingface.co/docs/trl/index) — `SFTTrainer`, `DPOTrainer`
- 🎓 [Maxime Labonne — LLM Course on GitHub](https://github.com/mlabonne/llm-course) — practical notebooks for full fine-tune, LoRA, DPO

### Tooling
- [Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl) — YAML-driven fine-tuning, widely used
- [Unsloth](https://github.com/unslothai/unsloth) — 2x faster QLoRA fine-tuning on consumer GPUs
- [Hugging Face AutoTrain](https://huggingface.co/autotrain) — no-code fine-tuning UI
- [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) — popular alternative trainer

### Papers worth reading once
- 📜 [InstructGPT (Ouyang et al., 2022)](https://arxiv.org/abs/2203.02155) — the original SFT + RLHF recipe
- 📜 [DPO (Rafailov et al., 2023)](https://arxiv.org/abs/2305.18290) — Direct Preference Optimization
- 📜 [LIMA (Zhou et al., 2023)](https://arxiv.org/abs/2305.11206) — "1,000 carefully curated examples beat 50k noisy ones"
- 📜 [QLoRA (Dettmers et al., 2023)](https://arxiv.org/abs/2305.14314)

### Video walkthroughs
- 🎥 [Andrej Karpathy — "Let's build GPT"](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- 🎥 [Sebastian Raschka — fine-tuning videos](https://magazine.sebastianraschka.com/) (his blog is gold)

### Related files in this repo
- [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md) — LoRA / QLoRA deep dive
- [../04-frameworks/huggingface-ecosystem.md](../04-frameworks/huggingface-ecosystem.md) — the tooling around HF
- [../04-frameworks/usecase-with-pytorch.md](../04-frameworks/usecase-with-pytorch.md) — the framework you'll write training code in
- [../07-mlops-and-deployment/ab-testing-llm-evaluation.md](../07-mlops-and-deployment/ab-testing-llm-evaluation.md) — how to know your fine-tune actually helped
- [../06-safety-and-security/garak.md](../06-safety-and-security/garak.md) — re-test safety after fine-tuning (fine-tuning can *unalign* a safe model)

---

<a name="qa"></a>
## 11. Interview Q&A

**Q: When would you fine-tune vs use RAG?**
A: Fine-tune for behaviour, format, tone, domain language; RAG for facts that change and need citation. Often combine: fine-tuned model wrapping a RAG retriever.

**Q: Walk me through your fine-tuning workflow end to end.**
A: (1) Pin down the behavior change. (2) Curate a small high-quality dataset (deduped, balanced, with edge cases). (3) Pick base model + chat template. (4) PEFT (LoRA/QLoRA) unless I genuinely need full-parameter. (5) Train with low LR, 1–3 epochs, monitor train/eval loss split. (6) Evaluate against base model with task metrics + LLM-judge + human review. (7) Safety re-test (Garak / red team). (8) Canary roll-out, A/B against base, monitor in prod.

**Q: What is catastrophic forgetting and how do you avoid it?**
A: When fine-tuning on a narrow distribution erodes general abilities. Mitigate by: mixing general data into the training mix, using LoRA (base weights frozen), keeping epochs low, evaluating on a broad ability suite, not just your target task.

**Q: SFT vs RLHF vs DPO?**
A: SFT teaches by imitation (one good answer per prompt). RLHF teaches by preferences (this is better than that) using a reward model + PPO. DPO achieves the same as RLHF without a separate reward model — one stable loss. Today: SFT → DPO is the modern default; RLHF is heavyweight and used mostly by frontier labs.

**Q: How do you pick a base model size?**
A: Match to (a) task complexity, (b) latency/cost SLA, (c) GPU budget. For format-following tasks, 7B is often enough. For complex reasoning, 70B or larger. Start small, scale up only if eval demands it.

**Q: Why mask the prompt during loss computation?**
A: You want gradients to come only from the response tokens — the model isn't supposed to learn to predict your prompts. Otherwise capacity is wasted and quality suffers.

**Q: How do you know fine-tuning actually helped, not hurt?**
A: Side-by-side against base model on (1) held-out task metrics, (2) general-abilities regression suite (so you catch forgetting), (3) safety/red-team suite, (4) blind human eval on 100+ cases.

**Q: Cost considerations?**
A: Full SFT of a 7B model: ~1 A100 day for 50k examples. LoRA on the same: a few hours on a single 24GB GPU. QLoRA can run on 16GB. Inference cost saved is the bigger win — a fine-tuned 8B can beat zero-shot 70B for a narrow task.

---

## Cheat-Sheet

```
Fine-tune for FORM (style, format, behaviour)
RAG for FACTS (up-to-date, citable)
Prompt for ONE-OFFS

Workflow:  define → data → base model → train → eval vs base → safety → ship → monitor
Modern stack:  SFT (+ optional DPO), with LoRA/QLoRA for compute thrift
Killer eval:  held-out metrics + LLM-judge + human review + regression suite + Garak
```

**Mental model:** *Fine-tuning is onboarding. Pick the right hire (base model), give them a short, well-edited handbook (data), measure them on the job (eval), and never let them forget what they already knew.*
