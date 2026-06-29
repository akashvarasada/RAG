# MLOps / LLMOps for Generative AI

> **Topic:** Productionizing LLM systems
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — DevOps, MLOps, LLMOps](#primer)
1. [LLMOps vs Classical MLOps](#vs)
2. [The Reference Architecture](#architecture)
3. [CI/CD for LLM Apps](#cicd)
4. [Model Registry & Artifact Management](#registry)
5. [Prompt & Config Versioning](#prompt-versioning)
6. [Observability — Traces, Metrics, Evals](#observability)
7. [Deployment Patterns (Canary, Shadow, Multi-Model)](#deployment)
8. [Drift, Feedback Loops & Continuous Improvement](#drift)
9. [Tooling Landscape](#tools)
10. [Practical Use Case Walk-through](#use-case)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — DevOps, MLOps, LLMOps

The names look similar; each adds new concerns:

```
   DevOps  (2010s)
   ──────────────
   Ship code reliably.
   Tools: Git, CI/CD pipelines, Docker, Kubernetes, monitoring.

   MLOps  (2018+)
   ──────────────
   Same idea, but the artifact is a TRAINED MODEL.
   New worries: data versioning, model drift, retraining, eval before deploy,
                model registry, A/B by traffic split.

   LLMOps  (2023+)
   ──────────────
   MLOps for systems built on LLMs.
   New worries: prompt versioning, retrieval-index versioning, token cost,
                LLM-as-judge evals, hallucination/refusal monitoring,
                jailbreak red-team in CI, vendor model drift.
```

**Analogy:** DevOps = shipping software. MLOps = shipping software that *learned*. LLMOps = shipping software where the *model is rented from a foundation-model lab*, your prompts steer it, and your retrieval index keeps it grounded.

### Words you'll see
| Word | Plain meaning |
|---|---|
| **CI** (Continuous Integration) | Automatic build + tests on every code change. |
| **CD** (Continuous Delivery/Deployment) | Auto-promote code through environments. |
| **Registry** | The "source of truth" store for model artifacts (weights, adapters, prompts). |
| **Canary** | Roll a new version to 1–5% of traffic first, watch, then expand. |
| **Shadow** | Mirror real traffic to the new version, drop the response, compare offline. |
| **Observability** | Traces + metrics + logs that let you debug what happened. |
| **Trace** | One end-to-end record of a single user request (every LLM call, tool, etc.). |
| **Drift** | When the world changes (queries, retrieval data, vendor model) and quality decays. |
| **Golden set** | A small frozen test set you re-run on every release to detect regressions. |
| **LLM-as-judge** | Using a stronger LLM to grade outputs of another LLM. |
| **A/B test** | Split traffic between two versions, measure which wins on a metric. |
| **Feature flag** | A toggle controlling which version a user sees. Lets you ship dark and turn on later. |

---

<a name="vs"></a>
## 1. LLMOps vs Classical MLOps

LLMOps inherits MLOps and adds problems specific to GenAI.

| Dimension | Classical MLOps | LLMOps additions |
|---|---|---|
| Artifact | Model weights | Weights **+ prompts + retrieval index + tool definitions** |
| Eval | Accuracy/F1 on a test set | Faithfulness, toxicity, jailbreak rate, cost/latency, **LLM-as-judge**, human eval |
| Drift | Feature drift | **Prompt drift**, **retrieval drift**, model-version drift, jailbreak-attack drift |
| Latency budget | ~ms | 100–2000ms; streaming UX matters |
| Cost | Compute | Per-token cost — orders of magnitude variance |
| Safety | Bias | Jailbreaks, PII leakage, hallucination, prompt injection |
| Versioning | Code + weights | Code + weights + prompts + index + tool registry + guardrail config |

**Analogy — the restaurant vs the food truck:**
Classical MLOps is the food truck: one menu, one kitchen, one quality bar. LLMOps is a full restaurant — multiple kitchens (LLM + retrieval + tools + safety), seasonal menus (prompts that change), and a constantly-shifting supplier (model vendor) who can change ingredients without notice.

---

<a name="architecture"></a>
## 2. The Reference Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────────┐
│  Code repo  │───►│ CI pipeline  │───►│  Model registry  │
│ (prompts,   │    │ - lint/test  │    │  (HF Hub / MLflow│
│  configs,   │    │ - garak smoke│    │   / Vertex / SM) │
│  graphs)    │    │ - eval suite │    └────────┬─────────┘
└─────────────┘    └──────────────┘             │
                                                ▼
                       ┌──────────────────────────────┐
                       │  Container build (Docker)    │
                       │  + Inference engine (vLLM)   │
                       └──────────────┬───────────────┘
                                      ▼
   ┌──────────────────────────────────────────────────────────┐
   │  Kubernetes / managed service (Vertex / Azure / Bedrock) │
   │  - HPA on GPU/req/queue depth                            │
   │  - Canary + shadow deploy                                │
   └──────────────┬─────────────────────────────────────┬─────┘
                  │                                     │
                  ▼                                     ▼
       ┌──────────────────┐                  ┌──────────────────┐
       │ Observability    │                  │ Feature store +  │
       │ traces, metrics, │                  │ vector DB +      │
       │ evals, costs     │                  │ tool registry    │
       └──────────────────┘                  └──────────────────┘
                  │
                  ▼
          ┌────────────────┐
          │ Eval pipelines │ ◄── nightly Garak, RAGAS, human eval
          └────────────────┘
```

Memorize that diagram; you'll redraw it at the whiteboard.

---

<a name="cicd"></a>
## 3. CI/CD for LLM Apps

Treat **prompts, retrieval configs, and graph definitions as code**. They get PR-reviewed, tested, and versioned.

### CI per PR (gates merge)
1. **Lint** — Python (ruff/black), config schemas (Pydantic).
2. **Unit tests** — pure-Python tools, parsers, validators.
3. **Snapshot tests** — for deterministic-temperature LLM calls (record/replay).
4. **Eval smoke suite** — 50–200 cases that must pass (faithfulness, format compliance).
5. **Garak smoke** — fast red-team suite (5 min).
6. **Cost/latency budget check** — fail if p95 latency > SLO on test traffic.

### CD pipeline
1. Build Docker image (model server + inference engine).
2. Push to container registry.
3. Tag and register artifacts in **model registry** (weights, adapters, prompts, retrieval index version).
4. Deploy to staging.
5. Run **shadow traffic eval** — production traffic mirrored to new version, no user-visible response; compare metrics.
6. **Canary** — 1% → 5% → 25% → 100% with health gates.
7. Rollback on regression.

### Nightly
- Full Garak suite.
- RAGAS / domain-eval on golden set.
- Cost / latency trend report.
- Drift dashboards refresh.

---

<a name="registry"></a>
## 4. Model Registry & Artifact Management

A registry is the **single source of truth for "what's running."** Track:

- **Base model** (provider + ID + version/SHA).
- **Adapters** (LoRA files, hash, training run ID).
- **Prompts** (version + commit SHA).
- **Retrieval index** (vector DB collection name + index version + embedding model version).
- **Tool definitions** (tool registry version).
- **Guardrail config** (Llama Guard version, Presidio recognizer set).
- **Eval scores** at registration time (faithfulness, latency, cost, Garak fail rate).

Tools: **MLflow Model Registry**, **Hugging Face Hub** (private repo per artifact), **Weights & Biases Artifacts**, **Vertex AI Model Registry**, **SageMaker Model Registry**, **Azure ML Model Registry**.

**Naming convention example:**
`acme-support/v2.3.1-llama3-8b-lora42-index2025q4-prompts7a3b9c`

Reading that string, you know base model, adapter, index, and prompt commit. Reproducible roll-backs in seconds.

---

<a name="prompt-versioning"></a>
## 5. Prompt & Config Versioning

Prompts drift faster than code. Treat them as first-class assets.

**Patterns:**
- Store prompts in a versioned directory (`/prompts/v3/support_system.md`).
- Reference by version in code, not inline.
- A/B prompt versions via a feature-flag / config service.
- Every prompt change → eval suite → PR review.
- Tag the prompt version in every log line.

**Tools:** LangSmith Prompts, PromptLayer, Promptfoo (for eval), Langfuse Prompts, Helicone, native git for the discipline-first approach.

**Anti-pattern:** "let's change the system prompt in the admin UI." Prompts that bypass code review become silent bugs.

---

<a name="observability"></a>
## 6. Observability — Traces, Metrics, Evals

Three layers. You need all three.

### Traces (per-request)
For every LLM call:
- `trace_id` linking to user session and graph run
- model + version, prompt template + version
- input + output tokens (and $)
- tool calls + results
- guardrail verdicts
- final latency, time-to-first-token, time-to-last-token
- success/error/refused

Tools: **LangSmith**, **Langfuse**, **Arize Phoenix**, **WhyLabs / Arize AI**, **Helicone**, **AgentOps**. All export OpenTelemetry; you can also wire to **Datadog / Grafana Tempo / Jaeger**.

### Metrics (aggregated)
- p50/p95/p99 latency overall and per route
- Tokens in/out per request, cost per request
- Throughput (RPS), GPU utilization, queue depth
- Refusal rate, guardrail-block rate, schema-fail rate
- LLM-as-judge eval rate (sampled live traffic)
- Garak smoke pass rate trend

### Evals (continuous quality)
- **Online judge** — sample 1–10% of live traffic; LLM-judge scores it on faithfulness, helpfulness, refusal correctness.
- **Golden-set eval** — run nightly against frozen test set.
- **Human eval** — weekly 100-sample review by domain SMEs.
- **User feedback** — thumbs up/down, follow-up message rate.

---

<a name="deployment"></a>
## 7. Deployment Patterns

| Pattern | When | Cost | Risk |
|---|---|---|---|
| **Blue-green** | Major version bumps | High (two full envs) | Low |
| **Canary** | Default for LLM apps | Moderate | Low |
| **Shadow** | Validating before user impact | Compute 2x | Zero user impact |
| **A/B split** | Comparing two prompts/models | Low | Low |
| **Multi-armed bandit** | Optimizing among 3+ variants | Low | Low |
| **Per-tenant routing** | SaaS with custom adapters | Low | Low |

**LLM-specific deploy tips:**
- **Shadow traffic** is uniquely valuable for LLMs — you can compare new vs old responses on identical inputs without user impact, then have an LLM judge or human review pick the winner.
- **Per-tenant LoRA hot-swap** with vLLM lets one base model serve many fine-tunes — one of the biggest cost wins in LLMOps.
- **Streaming** matters; canary should test time-to-first-token, not just total latency.

---

<a name="drift"></a>
## 8. Drift, Feedback Loops & Continuous Improvement

### Drift types you'll see
- **Query drift** — users start asking different questions.
- **Retrieval drift** — your index goes stale; recall drops.
- **Vendor drift** — `gpt-4o-mini` silently re-trained; behaviour changes.
- **Prompt-injection drift** — new jailbreak patterns appear in your traffic.
- **Cost drift** — average tokens-per-call creeps up.

### Detection
- Embedding-distance drift on incoming queries (KS test).
- Eval-score regression on golden set vs last week.
- Refusal-rate / fail-rate alerts.
- Garak nightly trend.

### The improvement loop
```
Production logs (with PII redacted)
       │
       ▼
 Sample bad / low-rated cases   ◄─ user thumbs-down, LLM-judge low scores, manual review
       │
       ▼
 Add to eval golden set + fine-tune dataset
       │
       ▼
 Retrain LoRA / refine prompt / extend retrieval corpus
       │
       ▼
 Eval against pre-existing golden set (no regression!) + new cases
       │
       ▼
 Shadow → Canary → Roll out
```

Bake this loop into a sprint cadence — biweekly is realistic.

---

<a name="tools"></a>
## 9. Tooling Landscape

| Need | Open-source / Self-host | Managed |
|---|---|---|
| **Tracing** | Langfuse, Arize Phoenix, OpenTelemetry | LangSmith, Helicone, Datadog LLM Obs |
| **Eval** | RAGAS, DeepEval, Promptfoo, Giskard | LangSmith Eval, Arize, Vertex Eval, Azure AI Eval |
| **Registry** | MLflow, HF Hub private | Vertex AI, SageMaker, Azure ML |
| **Orchestration** | Kubeflow, Airflow, Prefect | Vertex Pipelines, Azure ML Pipelines |
| **Red-team** | Garak, PyRIT | Azure AI Safety eval |
| **Vector DB** | Qdrant, Weaviate, Milvus | Pinecone, Vertex Vector, Azure AI Search, Bedrock Knowledge Bases |
| **Serving** | vLLM, TGI, Triton | NIM, Vertex Endpoint, Azure OpenAI, Bedrock |
| **Containers/K8s** | Docker, K8s, KServe | GKE/AKS/EKS, Vertex/SageMaker endpoints |
| **Secrets** | HashiCorp Vault | Azure Key Vault, AWS Secrets Manager |

Senior interview move: name at least one open-source and one managed tool per row.

---

<a name="use-case"></a>
## 10. Practical Use Case Walk-through

**Scenario:** Production RAG chatbot for an Indian bank.

**Pipeline:**
1. **CI per PR** — pytest, prompt-lint, RAGAS quick eval (faithfulness ≥ 0.85), Garak smoke (5 min), latency budget check.
2. **CD** — Docker image with vLLM + base model, LoRA adapter mounted from S3, Helm chart pinning all artifact versions.
3. **Deploy** — K8s with GPU node pool, KEDA autoscaling on queue depth; canary 1% → 25% → 100%; shadow stage runs on every release.
4. **Registry** — MLflow tracks model, adapter, prompt-version, index-version, Garak score, RAGAS scores, p95 latency at registration.
5. **Observability** — LangSmith for traces (sampled at 5%), Prometheus for infra, Grafana dashboards: tokens/$, RAGAS rolling avg, Garak nightly score, refusal rate.
6. **Continuous improvement** — Weekly: sample 200 thumbs-down → human review → 80 added to golden eval; quarterly LoRA refresh.
7. **Safety** — Llama Guard 3 inline; Presidio with PAN/Aadhaar recognizers; HITL approval flow for sensitive intents.
8. **Governance** — every prompt change goes through PR review with the data-protection officer's bot-reviewer required for any change touching PII flow.

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Tracing / observability platforms
- 🔍 [LangSmith](https://www.langchain.com/langsmith) — LLM-native tracing & eval
- 🔍 [Langfuse](https://langfuse.com/) — open-source LLM observability
- 🔍 [Arize Phoenix](https://docs.arize.com/phoenix) — open-source LLM tracing
- 🔍 [Helicone](https://helicone.ai/)
- 🔍 [AgentOps](https://www.agentops.ai/) — agent-specific tracing
- 🔍 [OpenTelemetry GenAI semantic conventions](https://opentelemetry.io/docs/specs/semconv/gen-ai/)

### Eval libraries (for CI)
- [Promptfoo](https://www.promptfoo.dev/) — config-driven prompt/eval testing
- [DeepEval](https://github.com/confident-ai/deepeval) — pytest-style LLM evals
- [Ragas](https://docs.ragas.io/) — RAG-specific metrics
- [TruLens](https://www.trulens.org/) — feedback functions for evals
- [LangSmith Eval](https://docs.smith.langchain.com/evaluation/quickstart) — managed

### Model & artifact registries
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html)
- [Hugging Face Hub (private repos)](https://huggingface.co/docs/hub/repositories)
- [Weights & Biases Artifacts](https://docs.wandb.ai/guides/artifacts)
- [Vertex AI Model Registry](https://cloud.google.com/vertex-ai/docs/model-registry/introduction)
- [SageMaker Model Registry](https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html)
- [Azure ML Model Registry](https://learn.microsoft.com/azure/machine-learning/concept-model-management-and-deployment)

### Deployment / feature flags
- [GrowthBook](https://www.growthbook.io/) (OSS)
- [LaunchDarkly](https://launchdarkly.com/)
- [Optimizely](https://www.optimizely.com/)
- [Argo Rollouts (K8s)](https://argoproj.github.io/argo-rollouts/) — canary, blue-green
- [Flagger (K8s)](https://flagger.app/)

### Reference reading
- 📖 [Google's "MLOps: Continuous delivery and automation pipelines"](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- 📰 [Chip Huyen — "Designing Machine Learning Systems"](https://huyenchip.com/ml-interviews-book/) (book)
- 📰 [Eugene Yan — "Patterns for Building LLM-based Systems"](https://eugeneyan.com/writing/llm-patterns/)
- 📰 [Andrew Ng — "AI for Everyone" (Coursera, free audit)](https://www.coursera.org/learn/ai-for-everyone)

### Related files in this repo
- [ab-testing-llm-evaluation.md](ab-testing-llm-evaluation.md) — the eval half of LLMOps
- [docker-kubernetes-for-ai.md](docker-kubernetes-for-ai.md) — the runtime half
- [inference-cost-optimization.md](inference-cost-optimization.md) — the cost half
- [azure-ai-services.md](azure-ai-services.md) — Azure-shop reference architecture
- [../06-safety-and-security/garak.md](../06-safety-and-security/garak.md) — Garak as CI gate
- [../06-safety-and-security/llm-security-data-governance.md](../06-safety-and-security/llm-security-data-governance.md)

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: How is LLMOps different from MLOps?**
A: The "model" is now a composite — weights + prompts + retrieval index + tools + guardrails — each independently versioned. Eval is multi-dimensional (faithfulness, safety, cost, latency) and partly subjective (needs human/LLM judge). Drift is also drift in *attacks*, not just data. Cost-per-call is a first-class concern; tokens cost real money.

**Q: What do you put in your model registry?**
A: Base model, adapters, retrieval index version, embedding model version, prompt commit, tool registry version, guardrail config, plus eval scores at registration. The registry artifact is the *system state*, not just weights.

**Q: How do you handle prompt versioning?**
A: Prompts live in the repo, referenced by version. Every change is a PR with eval-suite results attached. Production reads prompts by version; logs tag every call with the prompt version. Never edit prompts in an admin UI without code review.

**Q: How do you safely roll out a new model version?**
A: Build → register (with eval scores) → deploy to staging → shadow against prod traffic → compare via LLM-judge or human review → canary 1% with health gates (latency, refusal, eval score) → expand. Rollback in seconds via the registry pointer.

**Q: How do you detect drift in production?**
A: Query embedding drift via statistical tests, eval-score regression on rotating golden sets, refusal-rate alerts, vendor-version monitoring (vendor model versions can change), Garak trend lines, user-feedback rate. Each metric has a threshold that pages on regression.

**Q: How do you measure cost?**
A: Tokens per request × per-token price (per model). Tag every trace with (model, prompt-version, route) so you can attribute. Watch tokens-per-request trend; prompt bloat is the silent killer. Budget per route; alert on overspend.

**Q: How do you handle a regression caused by a vendor model update?**
A: Two defenses: (1) pin model versions whenever possible (e.g., `gpt-4o-2024-08-06`, not `gpt-4o`); (2) keep evals running continuously so you catch regressions within hours and can switch routes or models. Maintain at least one alternate provider for critical paths.

**Q: Observability stack you'd pick for an Azure-shop?**
A: Azure Monitor + Application Insights for infra/HTTP; LangSmith or Azure AI Foundry tracing for LLM traces; Azure AI Foundry Evaluation for eval pipelines; Azure Content Safety for guardrails; everything tagged with correlation ID. Logs → Log Analytics → KQL dashboards.

**Q: How do you do continuous improvement without breaking existing behaviour?**
A: Maintain a frozen "regression golden set" of known-good cases. Every retrain or prompt change must pass regression *before* improving on new cases. Only ship a candidate when (a) it beats the previous version on the new test set and (b) doesn't regress on the regression set.

**Q: How small can the LLMOps stack get?**
A: Minimum viable: git for code/prompts; Docker + a serving runtime (vLLM/TGI); LangSmith or Langfuse for traces; a JSON file as a registry; a golden eval set + Garak smoke in CI. You can run this with one engineer and add tooling as the system scales.

---

## Cheat-Sheet

```
LLMOps artifact = weights + adapters + prompts + index + tools + guardrails
Treat each as versioned, all tagged in every trace.

CI gate per PR: lint + unit + snapshot + eval smoke + Garak smoke + cost/latency budget
CD: build → register (with eval) → staging → shadow → canary → roll out
Registry: MLflow / HF Hub / Vertex / SageMaker / Azure ML
Observability: traces (LangSmith/Langfuse) + metrics (Prom) + evals (golden+judge+human)
Continuous loop: log → sample → label → improve → eval → ship

Deploy patterns: canary (default) | shadow (validate) | per-tenant LoRA hot-swap
Drift signals: query, retrieval, vendor, attack, cost
```

**Mental model:** *In MLOps you ship a model. In LLMOps you ship a system — and you must own its eval, its cost, and its safety with the same rigor.*
