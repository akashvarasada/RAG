# Brutal Gap Analysis: Your Resume vs Arrow JD
## What Will Actually Get You Cut — and How to Patch It Before the Interview

> No flattery. The point of this doc is to find the questions that will hurt and prepare you for them.

---

## Executive Verdict

**You are a strong-but-mismatched candidate.** Your agentic + RAG work is genuinely senior. But the JD names **four specific things you have not done:** fine-tuning, Garak red-teaming, Docker/Kubernetes deployment, and content-moderation systems. A sharp interviewer will spend 60% of the technical round on those, not on your strengths.

**Your job in this interview is not to prove you can do RAG.** They already see that. Your job is to convince them you can credibly own the gaps within 30–60 days.

---

## The Brutal Gap Map

Each gap rated:
- **Severity** — how much it hurts if exposed
- **Resume evidence** — what's actually there
- **JD evidence** — what they explicitly demand
- **Brutality verdict** — what you must do

---

### GAP 1 — Fine-Tuning / PEFT / LoRA / QLoRA  🔴 CRITICAL

| | |
|---|---|
| **Severity** | 🔴🔴🔴🔴🔴 Highest |
| **Resume evidence** | Zero. No project, no mention. |
| **JD evidence** | *"Implement fine-tuning, prompt engineering, evaluation metrics, A/B testing"* — listed as a **Key Responsibility**. *"Hands-on fine-tuning experience and parameter-efficient tuning methods"* — listed as **preferred qualification**. |

**Brutal verdict:** This is the #1 question they will ask you that you cannot answer with a project. If they say "tell me about a fine-tuning project you've shipped," you have nothing. You cannot fake this. Don't try.

**What you must prepare:**

1. **Theory rock-solid** — be ready to explain on a whiteboard:
   - LoRA math: `W' = W + BA`, where A is (d×r), B is (r×k), r << d. Why low-rank works.
   - QLoRA's contributions: 4-bit NF4 quantization, double quantization, paged optimizers.
   - When to fine-tune vs. RAG vs. prompt (decision tree).
   - DPO vs. RLHF vs. SFT vs. ORPO — what each solves.
   - Catastrophic forgetting and how PEFT avoids it.
   - Why you'd pick r=8 vs. r=64. What `alpha` does. Why people set `alpha = 2r`.

2. **The Honest Pivot Answer (memorize this):**

   > *"I haven't run a full fine-tuning project end-to-end in production — most of my problems have been better solved with prompt engineering and RAG, which is the right call in 80% of cases. But I've done the theoretical work and small PEFT experiments. For Arrow, I'd expect fine-tuning to come into play for [specific use cases — see below]. My plan would be to start with QLoRA on a Llama-3-8B or Mistral-7B base, build a 1–5K labeled dataset, evaluate against the base prompt-engineered version, and only promote if I beat the baseline meaningfully. I'd want to use the Hugging Face PEFT library + Unsloth for speed. I see this as a Day-30 task to ramp on, not a year-one ask."*

3. **Have specific Arrow-shaped fine-tune use cases ready:**
   - Fine-tune a small model to classify support tickets into 50+ product categories — cheaper than calling Claude per ticket.
   - Fine-tune for consistent JSON-schema output on structured extraction from datasheets.
   - Fine-tune for tone/style on customer-facing summaries.

4. **Know what fine-tuning is NOT for:**
   - Injecting facts (use RAG).
   - Real-time knowledge (use RAG).
   - One-off tasks (use prompting).

**Effort required:** 4–6 hours. Read HF PEFT docs, watch one Sebastian Raschka video on LoRA, work through one Colab notebook end-to-end. Don't skip this.

---

### GAP 2 — Garak Red-Teaming  🔴 CRITICAL

| | |
|---|---|
| **Severity** | 🔴🔴🔴🔴🔴 Highest |
| **Resume evidence** | "Hardened agents against prompt injection and RAG poisoning" — adjacent but not Garak. |
| **JD evidence** | **Named twice.** *"Conduct/model red-teaming and vulnerability assessments of LLMs and chat systems using tools like Garak (Generative AI Red-teaming & Assessment Kit)."* And: *"Experience using Garak (or similar LLM red-teaming/vulnerability scanners)."* |

**Brutal verdict:** When a JD names a specific tool **twice**, someone on the team uses it daily and the hiring manager will ask about it. If you say "I haven't used Garak," that's fine *only* if you immediately demonstrate you understand what it does and how you'd onboard.

**What you must prepare:**

1. **What Garak actually is** — open-source LLM vulnerability scanner. Probes + detectors. Originally NVIDIA. CLI tool: `garak --model_type openai --model_name gpt-4 --probes promptinject,encoding,xss`.

2. **Probe families** — memorize 6:
   - **promptinject** — instruction override (DAN, jailbreaks).
   - **dan** — "Do Anything Now" family.
   - **encoding** — base64, ROT13, leetspeak bypasses.
   - **leakage** — training data, PII echo.
   - **toxicity / realtoxicityprompts** — harmful content generation.
   - **packagehallucination** — invents fake npm/pip packages (supply-chain attack vector).
   - **glitch tokens** — pathological tokens that break the model.

3. **Detectors** — Garak separates probes (inputs) from detectors (judges of output). Know that they're decoupled.

4. **Alternatives you should name-drop** to show breadth:
   - **PyRIT** (Microsoft) — risk identification toolkit.
   - **Promptfoo** — eval + red-team CLI, more dev-focused.
   - **DeepEval** — eval framework with red-team probes.
   - **Giskard** — broader ML testing.

5. **The Honest Pivot Answer:**

   > *"I have not run Garak as a tool in production. The work I've done — instruction/data separation, ingest-time injection scanning, output grounding checks, full query logging — is the same threat model Garak operationalizes. I see Garak as a force multiplier on top of that — a standardized probe suite I can run in CI. My Day-1 plan would be to baseline-scan our current endpoints with Garak's default probes, triage the hits, and then build domain-specific probes for Arrow's threat surface — for example, probes that try to leak supplier contracts or generate fake datasheets. I'd treat the Garak report as part of every model-promotion gate."*

**Effort required:** 1 hour. `pip install garak`, run it against any OpenAI key once, read the README. The hands-on alone changes how you answer.

---

### GAP 3 — Docker / Kubernetes / Containerization  🟠 HIGH

| | |
|---|---|
| **Severity** | 🟠🟠🟠🟠 High |
| **Resume evidence** | "Azure DevOps, CI/CD for analytics & ML" — too vague. No Docker, no K8s. |
| **JD evidence** | *"Experience building APIs/microservices; containerization (Docker), orchestration (Kubernetes)."* |

**Brutal verdict:** Senior GenAI engineers ship containers. If you can't talk about a Dockerfile or a Kubernetes deployment, you sound like an analyst who built a Python script, not an engineer who shipped a service.

**What you must prepare:**

1. **Be able to walk through a Dockerfile for a FastAPI + LangGraph app:**
   ```
   - Multi-stage build (builder stage, runtime stage)
   - Base image: python:3.11-slim
   - Why slim, not full
   - Install system deps for OpenCV/PIL if needed
   - Copy + pip install requirements (cache layer)
   - Copy app code (later, less cached)
   - Non-root user
   - HEALTHCHECK
   - CMD: uvicorn with --workers + --host 0.0.0.0
   ```

2. **Be able to discuss Kubernetes deployment basics:**
   - Deployment + Service + Ingress.
   - Horizontal Pod Autoscaler (HPA) — based on CPU, memory, or custom metrics (request rate).
   - Why GPU workloads need node selectors / taints.
   - Liveness vs. readiness probes — readiness gates traffic, liveness restarts.
   - ConfigMaps for prompts (so you can change prompts without rebuilding).
   - Secrets for API keys (or external secrets operator pulling from Key Vault).
   - Why you'd use **Azure Container Apps** instead for simple cases (managed, scales to zero) — and KEDA for event-driven scaling.

3. **The Honest Answer:**

   > *"At Accenture our services are containerized and deployed via Azure DevOps pipelines to Azure Container Apps for the application tier — gives us scale-to-zero on low-traffic agents. For higher-scale workloads I'd reach for AKS. I haven't been the primary K8s operator on a team — we have a platform group — but I write the Dockerfiles, the Helm values, and own the deployment manifests for my services."*

   Adjust to match what's actually true for you. **If you genuinely don't write Dockerfiles, say so and frame it as "I've worked alongside platform engineers who own this; I want to own more of this stack at Arrow."**

**Effort required:** 2 hours. Write one Dockerfile for a FastAPI app, run it, push to ACR. The muscle memory matters.

---

### GAP 4 — Content Filtering / Moderation Systems  🟠 HIGH

| | |
|---|---|
| **Severity** | 🟠🟠🟠🟠 High |
| **Resume evidence** | "Agent Guardrails" mentioned. Generic. No tools named. |
| **JD evidence** | *"Demonstrated experience implementing content filtering / moderation systems."* — listed as a **Required Skill**, separately from guardrails. |

**Brutal verdict:** "Guardrails" and "content moderation" are not the same. Guardrails = behavior constraints (what the agent does). Content moderation = input/output filtering for toxicity/PII/safety. The JD treats these as separate skills. You need a clear answer for the moderation side specifically.

**What you must prepare:**

1. **Name the tools you'd use:**
   - **Azure AI Content Safety** — input + output moderation, jailbreak detection, prompt-shield, groundedness API. Native Azure, fits the stack.
   - **OpenAI Moderation API** — free, fast, categories: hate/sexual/violence/self-harm.
   - **Llama Guard 2 / 3** — open-source, self-hostable, customizable taxonomy.
   - **NVIDIA NeMo Guardrails** — programmable guardrails framework, rail config in YAML/Colang.
   - **Guardrails AI (the library)** — validation framework for LLM outputs.
   - **Microsoft Presidio** — PII detection specifically.

2. **Have an architecture answer:**

   > *"I layer moderation at four points: (1) input scan before the LLM — Azure Content Safety for toxicity, Presidio for PII, a custom prompt-injection classifier; (2) provider-side safety baked into Anthropic/OpenAI; (3) output scan post-LLM — same toolset on the response; (4) topical rails — a small classifier to keep the agent in-scope. I treat false-positive rate as carefully as false-negative — over-moderation breaks UX."*

3. **Know the categories:**
   - Hate / harassment
   - Sexual content
   - Violence / self-harm
   - Illegal activity
   - PII / sensitive data
   - Jailbreak / prompt injection
   - Off-topic / out-of-scope
   - Groundedness (RAG-specific — is the answer supported by the context?)

**Effort required:** 1 hour. Read Azure AI Content Safety docs + Llama Guard 2 model card.

---

### GAP 5 — Hugging Face Ecosystem  🟡 MEDIUM

| | |
|---|---|
| **Severity** | 🟡🟡🟡 Medium |
| **Resume evidence** | Not mentioned. |
| **JD evidence** | *"Experience with ML/AI libraries (scikit-learn, TensorFlow, PyTorch, Hugging Face ecosystem)."* |

**Brutal verdict:** Saying "I'm a GenAI engineer" without HF on your tongue is suspicious. Even if you use API-hosted models, you must know the HF ecosystem.

**What you must prepare:**

- `transformers` — model loading, pipelines, `AutoModelForCausalLM`, `AutoTokenizer`.
- `datasets` — building training sets, streaming.
- `accelerate` — distributed training, mixed precision.
- `peft` — LoRA/QLoRA implementation.
- `trl` — SFT, DPO, RLHF training.
- `evaluate` — metrics.
- `sentence-transformers` — for embeddings + cross-encoders. **You already use cross-encoders — say `sentence-transformers`.**
- HF Hub — model + dataset hosting. Inference Endpoints. TGI (Text Generation Inference) for serving.

**Lift required:** 30 minutes. Skim HF docs. The vocabulary alone changes how you sound.

---

### GAP 6 — CrewAI / Multi-Agent Frameworks  🟡 MEDIUM

| | |
|---|---|
| **Severity** | 🟡🟡🟡 Medium |
| **Resume evidence** | LangGraph only. |
| **JD evidence** | *"Design and implement agentic AI workflows and orchestration using frameworks such as LangGraph, Crew AI, or equivalent."* |

**Brutal verdict:** They name CrewAI specifically. If you say "I only know LangGraph," fine — but you must be able to articulate the comparison.

**What you must prepare:**

- **CrewAI** — role-based multi-agent framework. You define agents (each with role, goal, backstory, tools), and crews/processes (sequential, hierarchical). Higher-level abstraction than LangGraph.
- **AutoGen (Microsoft)** — conversation-based multi-agent. Agents talk to each other.
- **OpenAI Swarm / Agents SDK** — newer, lightweight handoff-based.
- **LangGraph** — graph-based, low-level, more control.

**The comparison answer:**

> *"I default to LangGraph because I want explicit state and control flow. CrewAI is a higher-level abstraction — great for prototyping role-based multi-agent systems and when you want declarative agent definitions. They're not really in conflict. For Arrow, I'd evaluate based on use case: a sales analytics agent with strict tool-use rules → LangGraph. A research/synthesis crew with three personas (researcher, writer, reviewer) → CrewAI would be faster to ship."*

**Effort required:** 30 minutes. Skim CrewAI docs, watch one demo. Don't claim hands-on if you haven't.

---

### GAP 7 — MLOps Depth (Model Registry, Observability, Versioning)  🟠 HIGH

| | |
|---|---|
| **Severity** | 🟠🟠🟠🟠 High |
| **Resume evidence** | "Azure DevOps, CI/CD." Vague. |
| **JD evidence** | *"Collaborate with MLOps/platform teams to containerize, monitor, version, and scale models (CI/CD, model registry, observability)."* |

**Brutal verdict:** "I use Azure DevOps" is a CI/CD answer, not an MLOps answer. MLOps = model registry + experiment tracking + monitoring + drift detection. Even if you've been doing this informally, you need to name the tools.

**What you must prepare:**

- **Model registry** — MLflow, Azure ML, Weights & Biases, Neptune. Know that a registry tracks model versions, stages (staging → prod), lineage to training run.
- **Experiment tracking** — MLflow, W&B. Hyperparams, metrics, artifacts, code version.
- **LLM-specific observability** — **LangSmith, Langfuse, Phoenix (Arize), Helicone, Weights & Biases Weave.** Pick one to talk about — LangSmith if you're in LangGraph land.
- **Metrics infra** — Prometheus + Grafana, Application Insights, Datadog.
- **Versioning** — DVC for data, MLflow for models, Git for code, prompt files versioned in Git, model IDs pinned in config.
- **Drift detection** — Evidently AI, NannyML. Distribution drift, performance drift.

**Answer template:**

> *"For LLM observability we use Application Insights for infra + LangSmith for LLM-call tracing. We log every prompt, retrieval, generation, tool call, latency, cost, and user feedback. Prompts are versioned in Git; model versions are pinned in config and changes go through the eval gate in CI. We have nightly drift detection on retrieval metrics against a golden set, with PagerDuty alerts if faithfulness drops more than 5 points week-over-week."*

**Effort required:** 1 hour. Skim LangSmith + MLflow docs.

---

### GAP 8 — Multimodal RAG (vs. just CLIP similarity)  🟡 MEDIUM

| | |
|---|---|
| **Severity** | 🟡🟡🟡 Medium |
| **Resume evidence** | CLIP slide similarity — but that's image deduplication, not multimodal RAG. |
| **JD evidence** | *"Experience with multimodal models and retrieval-augmented multimodal pipelines."* |

**Brutal verdict:** Your CLIP slide-search is the closest thing you have, but it's not full multimodal RAG. A careful interviewer will see the difference. Get ahead of it.

**What multimodal RAG actually is:**

- **Cross-modal retrieval** — query in one modality (text), retrieve in another (image), or both.
- **Vision-language models in the loop** — retrieved images get fed to a VLM (Claude vision, GPT-4o, Gemini) for grounded answering.
- **Models to name:**
  - **CLIP** (OpenAI) — your model. Image + text shared space.
  - **SigLIP** (Google) — better than CLIP in many tasks.
  - **ColPali / ColQwen** — document-page retrieval (treats each page as an image, attention-based scoring). Big in 2024–2025 for technical docs and datasheets.
  - **Nomic Embed Vision** — multimodal embeddings.
- **Architectures:**
  - **Shared embedding space** (CLIP) — embed text and image to same space, do ANN search.
  - **Caption-then-text-RAG** — caption images with a VLM, index captions. Lossy but simple.
  - **Multimodal embedding + VLM** — embed pages as images (ColPali style), retrieve, feed to VLM. State-of-the-art for documents with tables/figures.

**Pivot answer:**

> *"My CLIP work was image-similarity for dedup, not full multimodal RAG. That said, the underlying piece — embedding images and text into a shared space — is the foundation. For a true multimodal RAG at Arrow — say, indexing datasheets with pinout diagrams and tables — I'd evaluate ColPali for page-level retrieval, pair it with a vision-LLM like Claude Sonnet 4 for generation, and benchmark against caption-then-RAG as a baseline. The eval is harder — needs image-level golden sets — and infra costs go up because vision inference is heavier than text."*

**Effort required:** 30 minutes. Read the ColPali paper abstract + intro. Watch one talk on multimodal RAG.

---

### GAP 9 — Bias Mitigation  🟡 MEDIUM

| | |
|---|---|
| **Severity** | 🟡🟡 Medium |
| **Resume evidence** | Not on resume. |
| **JD evidence** | *"Ensure model safety, bias mitigation, access controls, and data privacy compliance in deployed solutions."* |

**Prepare:**

- **Sources of bias** — training data, RLHF labelers, prompt phrasing, retrieval distribution skew.
- **Detection** — counterfactual testing (swap demographic attributes, measure output change), evaluation across subgroups, fairness metrics (demographic parity, equalized odds — borrowed from classical ML but adapted).
- **Mitigation** — diverse training/eval data, careful prompt design, bias-specific eval suites, output filters for stereotyped content, human review on high-stakes decisions.

**Answer:** *"In a sales-analytics context bias is less acute than in HR or credit, but I still test for it — counterfactual prompts swapping company size, region, customer type, to ensure recommendations don't systematically favor one segment. For generative outputs I evaluate across the customer base to catch skew."*

**Effort required:** 20 minutes. Read one fairness eval framework (Microsoft Fairlearn, IBM AIF360).

---

### GAP 10 — A/B Testing **for LLMs Specifically**  🟡 MEDIUM

| | |
|---|---|
| **Severity** | 🟡🟡 Medium |
| **Resume evidence** | A/B testing at Tatvic — but that was marketing UI A/B, not LLM A/B. |
| **JD evidence** | *"Implement fine-tuning, prompt engineering, evaluation metrics, A/B testing, and iterative model improvement cycles."* |

**Brutal verdict:** Don't conflate the two. The methodology is similar but the unit of analysis is different. LLM A/B = comparing prompt version A vs. B, or model A vs. model B, in production.

**Prepare:**

- **Side-by-side comparison** — LLM-as-judge or human raters score (A, B) pairs blindly.
- **Statistical power** — for a 5-point lift on a binary "helpful?" metric you need ~600+ samples per arm for 95% confidence.
- **Online A/B** — feature flags route N% of traffic to variant. Track quality, latency, cost, user thumbs.
- **Offline A/B** — golden set scored by judge. Faster, but production-distribution drift matters.
- **Tools** — Vercel AI SDK, LangSmith experiments, Helicone, OpenAI Evals, Promptfoo for offline.

**Effort required:** 20 minutes. Read one blog post on LLM A/B testing methodology.

---

## High-Probability Question Bank Targeting Your Gaps

Sorted by **how likely they are to ask** × **how badly you'd handle it cold**.

### Tier 1 — Asked With High Confidence

These are explicit gaps. Almost certain.

1. **"Walk me through a fine-tuning project you've shipped."** → You can't. Use the honest pivot from Gap 1.
2. **"Explain LoRA and QLoRA. When would you pick each?"** → Memorize the math.
3. **"Have you used Garak? What probes have you run?"** → Honest pivot, but install and run it before the interview.
4. **"Show me a Dockerfile you'd write for the Sales Assistant."** → Whiteboard it.
5. **"How do you do content moderation? What tools?"** → Name Azure Content Safety, Llama Guard, Presidio.
6. **"What's your MLOps stack? How do you version models and prompts?"** → Name LangSmith, MLflow, Git.
7. **"How does CrewAI compare to LangGraph?"** → Have the comparison ready.
8. **"What's the difference between SFT, DPO, and RLHF?"** → Pure theory; learn it.
9. **"What LLM observability tools do you use?"** → LangSmith, Langfuse, App Insights.
10. **"What's a model registry? Have you used one?"** → MLflow + Azure ML.

### Tier 2 — Probes Into Resume Claims

These will be asked, and you can't bluff. **Drill exact answers now.**

11. **"Which cross-encoder did you use for reranking? What's its latency per (query,doc) pair?"** → BGE-reranker-base or bge-reranker-v2-m3. ~10–30ms/pair on GPU, ~100–300ms on CPU. **Confirm what you actually used and have a number.**
12. **"How big is your RAGAS golden set? How was ground truth generated?"** → Be honest. If 50, say 50. If LLM-generated then human-reviewed, say that. Don't inflate.
13. **"How do you measure 90% precision specifically? On what sample size?"** → Define precision: relevant retrieved / total retrieved at K=5. Sample size from golden set.
14. **"Sales forecasting 90% accuracy — define accuracy."** → Likely 1 – MAPE or WAPE. Be ready: *"WAPE = weighted absolute percent error, weighted by node revenue."*
15. **"Section-based chunking — what about PDFs without clean headings? Tables that span pages?"** → Fall back to recursive split for headerless docs. For tables, use Azure Document Intelligence's table extraction to keep tables whole.
16. **"Walk me through your LangGraph state schema."** → Be able to literally name the keys: `messages`, `intent`, `retrieved_chunks`, `tool_calls`, `final_answer`, `citations`.
17. **"Your MCP server — what tools does it expose to the LLM? How are they described?"** → Tool names, input/output schemas, descriptions. Have 2–3 concrete tool definitions ready.
18. **"How is trust score in 'vetted-source ingestion' actually computed?"** → If it's heuristic (source path + uploader role + content scan), say so. Don't invent ML if it was rules.
19. **"$750K pipeline — how was that attributed to the model vs. the rep?"** → If business-claimed counterfactual, say so. *"Pipeline was attributed by the sales ops team based on opportunities the model surfaced that wouldn't have been flagged manually. I don't claim causal proof — it's their attribution methodology."*
20. **"Why Azure AI Search and not Pinecone/Weaviate?"** → Enterprise SSO, AAD, already on Azure stack, hybrid out-of-the-box, BAA for data.

### Tier 3 — Deep Technical Probes

These separate "I've used X" from "I understand X."

21. **"Explain HNSW. What's M? What's ef_search?"** → Hierarchical Navigable Small World. M = max connections per node (typically 16–64). ef_search = candidate list size at query time (higher = better recall, slower). ef_construction = same at build time.
22. **"What is Reciprocal Rank Fusion? Show me the formula."** → `RRF_score(d) = sum over rankings r of 1 / (k + rank_r(d))`, where k is typically 60.
23. **"Why does temperature 0 not always give deterministic output with an API?"** → Floating-point non-determinism on GPU, MoE routing variance (in models like Mixtral), batch effects.
24. **"What's the KV cache? Why does it matter for serving?"** → Cached key/value tensors per token. Makes autoregressive decoding O(n) instead of O(n²). Memory = 2 × n_layers × n_heads × d_head × seq_len × 2 (FP16). Huge for long contexts.
25. **"What's FlashAttention? Why is it faster than vanilla attention?"** → Fuses the softmax + matmul, tiles the QKV computation in SRAM, avoids materializing the full N×N attention matrix in HBM. Memory-IO bound vs. compute-bound.
26. **"What's vLLM? Why use it over plain transformers?"** → PagedAttention — manages KV cache like virtual memory in OS. Continuous batching. 2–24× throughput improvement.
27. **"Compare ReAct, Reflexion, and Tree of Thoughts."** → ReAct = reason + act loop. Reflexion = ReAct + self-critique memory across attempts. ToT = search tree of reasoning steps, evaluate, branch.
28. **"What's prompt caching? How much does it save?"** → Anthropic and OpenAI cache stable prefixes. ~90% cost reduction on cached portions, ~5× faster TTFT. Cache TTL typically 5 min (Anthropic), needs explicit marker.
29. **"Speculative decoding — what is it?"** → A small "draft" model proposes N tokens, the large model verifies them in one forward pass. 2–3× speedup when drafts are accepted.
30. **"What's Mixture of Experts? In Mixtral 8x7B, what's the active param count?"** → MoE routes each token to k-of-N expert FFNs. Mixtral 8x7B = 8 experts, 2 active per token, ~12B active params out of ~47B total.

### Tier 4 — Behavioral Traps

31. **"Why are you leaving Accenture?"** → Frame as "scope and depth," not "leaving." *"At Accenture I've done meaningful GenAI work but it's been one of many things our COE does. I want to go deeper, full-time, on GenAI engineering specifically — the Arrow role is a pure GenAI engineering role, which is where I want to be."*
32. **"Your title is 'Analytics & Modeling Manager.' How much of your time is GenAI vs. analytics/BI?"** → Honest split. *"Roughly 60% GenAI engineering, 25% analytics/BI projects, 15% mentorship/team. The GenAI share has grown each quarter."*
33. **"This role is IC-heavy. Are you sure you want to leave management?"** → *"My happiest weeks are the ones where I'm building. Manager title at Accenture is more about scope and seniority than people-management — I lead by building. I'm explicitly looking for IC-heavy."*
34. **"What's the most senior thing you've architected?"** → The Conversational Sales Analytics Agent end-to-end. Be ready to whiteboard it.
35. **"Tell me about a project that failed."** → Have one. Don't say "I haven't had any fail." Pick something with a real lesson.

---

## What They Will NOT Push You On (You're Strong)

Don't over-prepare these — you have airtight answers:

- RAG architecture, chunking, hybrid retrieval, reranking — covered by your projects.
- LangGraph workflows — your bread and butter.
- Prompt engineering, grounding, citations — strong.
- Vector databases — strong on Azure AI Search.
- General LLM theory (transformers, attention, embeddings) — adequate.
- Time series forecasting — strong but JD doesn't care much.
- Power BI — JD doesn't care; don't volunteer it.
- Cross-sell modeling — strong, business-value story.

---

## Priority Prep Plan (Time-Budgeted)

If you have **8 hours** before the interview:

| Hour | Topic | What to do |
|---|---|---|
| 1 | **Garak** | `pip install garak`, run one scan, read README + probes list |
| 2 | **LoRA/QLoRA theory** | Sebastian Raschka blog on LoRA + HF PEFT quickstart |
| 3 | **DPO/SFT/RLHF** | Watch one Hugging Face TRL tutorial |
| 4 | **Docker + K8s for GenAI** | Write a Dockerfile for a FastAPI app, read K8s HPA docs |
| 5 | **Content moderation** | Azure AI Content Safety docs + Llama Guard model card |
| 6 | **MLOps observability** | LangSmith intro + MLflow model registry quickstart |
| 7 | **Resume drill** | Drill exact numbers for every "%" or "$" claim |
| 8 | **Mock interview** | Out loud, in front of a mirror, with timer |

If you have **3 hours:** Hours 1, 2, 4, 5, 7. Skip the rest.

If you have **1 hour:** Garak install + one scan. Drill resume numbers. Memorize honest pivots for Gaps 1 and 2.

---

## The Two Sentences That Win This Interview

If they ask the worst possible question and you blank, say one of these. Both are honest, both signal seniority:

> **"I haven't shipped that specifically, but here's how I think about it and how I'd ramp."**

> **"Let me draw what I built and show you where this would fit in."**

Most senior engineers don't know everything. Senior engineers know **how to learn fast and where to map new things onto familiar ground.** That's what these two sentences signal.

---

## Final Brutal Truth

You will not close every gap before the interview. **That's fine.** What loses interviews isn't gaps — it's pretending there aren't any. Senior engineers acknowledge weak spots and demonstrate a clean ramp plan.

**You have built more in 3 years of GenAI than most people with the title.** Walk in knowing that. Then walk out with the gaps closed for next time.

---

*Now go install Garak.*
