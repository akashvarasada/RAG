# Azure AI Services for Generative AI

> **Topic:** Cloud GenAI on Azure
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)
> **Note:** JD says *"Azure AI Services preferred."* This page tells you what to know.

---

## Table of Contents

0. [Beginner Primer — What Azure Brings to GenAI](#primer)
1. [The Azure GenAI Stack — One Picture](#stack)
2. [Azure OpenAI Service (AOAI)](#aoai)
3. [Azure AI Foundry (formerly Azure AI Studio)](#foundry)
4. [Azure AI Search (formerly Cognitive Search)](#search)
5. [Azure AI Content Safety](#content-safety)
6. [Azure AI Document Intelligence (formerly Form Recognizer)](#doc-intel)
7. [Other AI Services Worth Knowing](#other)
8. [Reference Architecture — Enterprise RAG on Azure](#ref-arch)
9. [Security, Identity & Networking](#security)
10. [Cost & Quotas — the Real-World Gotchas](#cost)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — What Azure Brings to GenAI

```
   Why Azure shows up in enterprise GenAI roles
   ─────────────────────────────────────────────────────────────
   1. Azure OpenAI Service = OpenAI models (GPT-4o, etc.) with
      ENTERPRISE wrappings (your data stays in your tenant, no
      training-on-customer-data, region pinning, compliance certs).

   2. Azure AI Search = production-grade vector + keyword + hybrid
      search; built-in indexers that pull from Blob/SharePoint/SQL
      and auto-embed for RAG.

   3. Azure AI Content Safety = managed moderation + jailbreak
      shield + groundedness check.

   4. Azure AI Foundry = the workspace tying it all together
      (model catalog, prompt flow, eval, tracing).

   ⇒ A complete RAG/agent stack without leaving Azure.
```

### Words you'll see
| Word | Plain meaning |
|---|---|
| **AOAI** (Azure OpenAI) | OpenAI's models served via Azure's API and compliance. |
| **Deployment** | Your *named instance* of a model in a region (e.g., `gpt-4o-prod`). Code calls the deployment name. |
| **PAYG / PTU** | Pay-As-You-Go (per-token) vs Provisioned Throughput Units (reserved capacity). |
| **Foundry** | The portal & SDK ("project workspace") that ties services together. |
| **AI Search** | Azure's vector DB / search service. Successor of "Cognitive Search." |
| **Content Safety** | Azure's hosted moderation service. |
| **Prompt Shield** | The jailbreak-detection feature inside Content Safety. |
| **Groundedness** | A check: "Is the model's answer actually supported by the provided context?" |
| **Document Intelligence** | Azure's OCR + layout extraction (formerly Form Recognizer). |
| **Managed Identity** | Cloud-native auth so services authenticate without static API keys. |
| **Private Endpoint** | A private network path to a managed service — no public internet. |
| **Entra ID** | Microsoft's identity service (formerly Azure AD). |

### Two starting points
- 🌐 [Azure OpenAI Service — overview](https://learn.microsoft.com/azure/ai-services/openai/overview)
- 🚀 [Azure AI Foundry — quickstart](https://learn.microsoft.com/azure/ai-studio/quickstarts/get-started-playground)

---

<a name="stack"></a>
## 1. The Azure GenAI Stack — One Picture

```
┌──────────────────────────────────────────────────────────────┐
│                Azure AI Foundry (workspace + portal)         │
│ ┌────────────────────┐  ┌──────────────────────────────────┐ │
│ │ Model catalog +    │  │ Prompt flow + Evaluation +       │ │
│ │ deployments        │  │ Tracing + Safety eval            │ │
│ └────────────────────┘  └──────────────────────────────────┘ │
└─────────────┬─────────────────────┬──────────────────────────┘
              │                     │
              ▼                     ▼
   ┌──────────────────┐   ┌──────────────────────┐
   │  Azure OpenAI    │   │   Azure AI Search    │
   │  GPT-4o, etc.    │   │   (vector + BM25)    │
   └──────────────────┘   └──────────────────────┘
              │                     │
              ▼                     ▼
   ┌──────────────────┐   ┌──────────────────────┐
   │ Azure AI         │   │ Azure AI Document    │
   │ Content Safety   │   │ Intelligence (OCR)   │
   └──────────────────┘   └──────────────────────┘

  Identity:   Entra ID (Managed Identity)
  Network:    Private endpoints + VNet
  Compute:    Azure Container Apps / AKS / AML compute
  Storage:    Blob + Cosmos DB
  Observ.:    App Insights + Log Analytics + AI Foundry tracing
```

That diagram is your reference design for almost any "Azure GenAI" interview question.

---

<a name="aoai"></a>
## 2. Azure OpenAI Service (AOAI)

**Azure OpenAI** = OpenAI's models (GPT-4o, GPT-4.1, GPT-5 series, o-series reasoning, text-embedding-3-large/small, DALL-E, Whisper) served through Azure's API surface with enterprise controls.

### Key differences from openai.com
- **Region-scoped deployments** — you create a *deployment name* per model per region. Code refers to deployments, not model IDs.
- **Data stays in the Azure tenant** — no training-on-customer-data; covered by Azure's compliance.
- **Two API surfaces**: legacy `azure_endpoint` + `api-version`, and the newer "AI Foundry" unified inference URL.
- **Pay-as-you-go (PAYG)** vs **Provisioned Throughput Units (PTU)** vs **Batch** — see Cost section.
- **Content filters** are on by default (configurable via Content Safety).

### Minimal call
```python
from openai import AzureOpenAI

client = AzureOpenAI(
    api_key=os.environ["AOAI_KEY"],
    azure_endpoint="https://my-aoai.openai.azure.com/",
    api_version="2024-10-21",
)
resp = client.chat.completions.create(
    model="gpt-4o-prod",                          # this is your deployment name
    messages=[{"role":"user","content":"hi"}],
)
```

### Auth
Use **Managed Identity + Azure AD token**, not API keys. Required in mature deployments.
```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
token_provider = get_bearer_token_provider(
    DefaultAzureCredential(),
    "https://cognitiveservices.azure.com/.default")
client = AzureOpenAI(azure_endpoint=..., azure_ad_token_provider=token_provider, api_version=...)
```

### Capabilities to name-drop
- **JSON mode / Structured outputs** (Pydantic-schema enforced).
- **Function calling / Tools**.
- **Assistants API** (managed agent loop with threads, file search, code interpreter).
- **Realtime API** (low-latency audio/voice, GPT-4o-realtime).
- **Vision** (image input on GPT-4o / GPT-5).
- **Embeddings** (`text-embedding-3-large` is the default for new projects; ada-002 is legacy).
- **Batch API** — discount up to 50% for non-realtime workloads (24h SLA).
- **Stored Completions / Evaluation** for offline eval pipelines.
- **Custom data deployments / Fine-tuning** for select models.

---

<a name="foundry"></a>
## 3. Azure AI Foundry (formerly Azure AI Studio)

The umbrella console + SDK for building GenAI apps on Azure.

### What lives here
- **Model Catalog** — all the OpenAI models *plus* Meta Llama, Mistral, Cohere, Phi, NVIDIA NIM, etc., behind one API.
- **Prompt Flow** — visual + YAML pipeline editor for prompt/RAG/agent flows. Versioned, deployable as endpoints.
- **Evaluation** — built-in evaluators (groundedness, relevance, coherence, fluency, safety, custom).
- **Tracing** — OpenTelemetry-based tracing UI for runs.
- **Content Safety** integration.
- **Foundry Agents** — managed agent loop (knowledge sources, tools, action sets).

### Why interviewers ask about it
It's how Azure pulls everything into one workflow: catalog → develop → evaluate → deploy → monitor. If the JD says "Azure AI Services preferred," they likely expect you to know Foundry by name.

### Key SDK (2026)
```python
from azure.ai.projects import AIProjectClient
from azure.identity import DefaultAzureCredential

proj = AIProjectClient.from_connection_string(
    credential=DefaultAzureCredential(),
    conn_str="<endpoint>;<subscription_id>;<rg>;<workspace>")

# Inference client - works for OpenAI and serverless catalog models alike
inf = proj.inference.get_chat_completions_client()
resp = inf.complete(model="gpt-4o", messages=[{"role":"user","content":"hi"}])
```

---

<a name="search"></a>
## 4. Azure AI Search (formerly Cognitive Search)

The **enterprise-grade vector + keyword search service**. The Azure-native vector DB.

### What it gives you
- **Vector search** (HNSW), keyword (BM25), and **hybrid** scoring (RRF / weighted).
- **Semantic ranker** (cross-encoder reranker on the top results — strong quality boost).
- **Filters, facets, sort** on metadata fields.
- **Built-in indexers / skillsets** — pull from Blob/Cosmos/SQL/SharePoint, OCR, extract entities, embed, and index (all without writing pipelines).
- **Integrated vectorization** — define an embedding deployment, the indexer embeds for you.
- **Security**: RBAC, field-level encryption, document-level **security filters** for per-user access control.
- **Replication, multi-region failover, autoscale.**

### Why pick it over standalone vector DBs
Production maturity, deep Azure integration (Identity, networking, monitoring), built-in indexers that obviate a custom ingestion pipeline, and hybrid+semantic ranking out of the box.

### Trade-off
Pricier than self-hosted alternatives (Qdrant, Weaviate, pgvector). The integration savings often pay for it in enterprise contexts.

---

<a name="content-safety"></a>
## 5. Azure AI Content Safety

Hosted moderation. Single REST call returns:

- **Hate / Violence / Sexual / Self-harm** with severity 0/2/4/6 (configurable thresholds).
- **Prompt Shield** — jailbreak + indirect prompt injection detection.
- **Groundedness** — RAG-specific: is the answer supported by the provided context?
- **Protected material** — copyrighted text/code in outputs.
- **Custom categories** — train your own classifiers in the portal.

Pair with the LLM call: input → Content Safety → LLM → Content Safety → user.

Full deep-dive in [content-filtering-moderation.md](content-filtering-moderation.md).

---

<a name="doc-intel"></a>
## 6. Azure AI Document Intelligence

OCR + layout extraction. Used for invoices, IDs, receipts, contracts, forms.

- **Prebuilt models** — invoice, receipt, ID, business card, contract.
- **Layout API** — text + tables + paragraphs + figures with bounding boxes.
- **Custom extraction** — train a model on 5+ samples for domain-specific forms.
- **Read API** — pure OCR.

For multimodal RAG over scanned docs, Doc Intel is the standard preprocessor → its output (markdown + tables) goes into the chunker → Azure AI Search index. See [multimodal-models.md](multimodal-models.md).

---

<a name="other"></a>
## 7. Other AI Services Worth Knowing

| Service | What it does |
|---|---|
| **Azure AI Speech** | ASR + TTS + speech translation + speaker recognition. Whisper available; custom voices supported. |
| **Azure AI Language** | NER, sentiment, key phrase, PII detection, QnA, summarization. |
| **Azure AI Vision** | Image analysis, OCR, face detection (limited access), background removal. |
| **Azure AI Translator** | 100+ language translation. |
| **Azure Machine Learning (AML)** | The platform for full custom training: compute, pipelines, registry, endpoints. Distinct from Foundry. |
| **Azure Cosmos DB** | Vector search support directly (Mongo vCore, NoSQL API). An alternative to Azure AI Search for chat memory + vectors. |
| **PostgreSQL Flexible Server with pgvector** | Cheap RAG vector store for moderate scale. |
| **Azure Functions / Container Apps / AKS** | Compute for the API tier. |

---

<a name="ref-arch"></a>
## 8. Reference Architecture — Enterprise RAG on Azure

A whiteboard-ready answer for "design a RAG system on Azure."

```
                          ┌────────────────────────────┐
   user (Entra ID)─────►  │  Azure Front Door / APIM   │
                          └─────────────┬──────────────┘
                                        ▼
                          ┌────────────────────────────┐
                          │  Azure Container Apps /    │
                          │  AKS (your API)            │
                          └─────────────┬──────────────┘
            ┌───────────────────────────┼──────────────────────────────┐
            ▼                           ▼                              ▼
  ┌──────────────────┐     ┌──────────────────────┐       ┌──────────────────────┐
  │ Azure AI         │     │ Azure AI Search      │       │ Azure OpenAI         │
  │ Content Safety   │     │ (hybrid + semantic   │       │ (gpt-4o / embeddings)│
  │ (input + output) │     │  reranker)           │       │                      │
  └──────────────────┘     └──────────┬───────────┘       └──────────────────────┘
                                      │ indexed via indexer + integrated vectorization
                                      ▼
                          ┌──────────────────────────────┐
                          │ Blob Storage (raw docs)      │
                          │  ←── Document Intelligence   │
                          │      (OCR + layout)          │
                          └──────────────────────────────┘
            ┌────────────────────────────────────────────┐
            │ Cosmos DB (chat history, session state)    │
            └────────────────────────────────────────────┘
   Observability: App Insights + Log Analytics + Foundry tracing
   Auth: Entra ID Managed Identity end-to-end (no API keys)
   Network: Private endpoints; VNet integration; no public egress
```

**Variants:**
- For agentic flows: layer **LangGraph** on the API tier; LangGraph checkpointer in Cosmos DB. See [langgraph.md](langgraph.md).
- For multimodal: add **Doc Intelligence → markdown** in the indexing flow; consider ColPali-style retrieval for image-heavy docs.
- For fine-tuned models: deploy to **AML managed online endpoint** (with vLLM image) or Foundry serverless if the model is in the catalog.

---

<a name="security"></a>
## 9. Security, Identity & Networking

What separates a senior answer from a junior one:

- **Entra ID + Managed Identity** for all service-to-service auth. No API keys in code or secret store.
- **Private Endpoints** on every Azure resource (AOAI, Search, Storage, Cosmos). Disable public network access.
- **Customer-managed keys (CMK)** for data-at-rest encryption.
- **RBAC** scoped to least privilege (`Cognitive Services OpenAI User`, `Search Index Data Reader/Contributor`).
- **Document-level security** in AI Search — index `permission` field; query with user-context filters so retrieval respects access control.
- **Data residency** — pin deployments to specific regions; verify each service supports the region you need.
- **Compliance** — Azure covers SOC2, ISO 27001, HIPAA, FedRAMP; AOAI has additional data-handling commitments.
- **Logging** — Diagnostic settings to Log Analytics on every resource; alerts on anomalous usage.

---

<a name="cost"></a>
## 10. Cost & Quotas — Real-World Gotchas

- **AOAI quotas are per region per deployment**. PAYG has TPM (tokens per minute) limits — bump in advance for prod. Quota-exceeded errors are silent killers in launches.
- **PTU (Provisioned Throughput)** = reserved capacity priced per-month. Cheaper at high volume, predictable latency, requires Microsoft sales contact. Good for steady-state workloads >~1M tokens/hour.
- **Batch API** — 50% cheaper, 24-hour completion. Use for offline classification, eval runs, embedding backfills.
- **Embeddings are not free** — re-embedding the entire corpus on every model change costs real money. Plan for incremental indexing.
- **AI Search tier** — Standard S1/S2/S3 vs Storage-optimized vs Basic. Vector indices need vector capacity SKUs.
- **Egress to Azure OpenAI region** — keep your API tier in the same region as your AOAI deployment to avoid cross-region latency and inter-region egress charges.
- **Reserved instances** on compute (Container Apps / AKS) for sustained workloads.

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Service docs (the canonical sources)
- 📖 [Azure OpenAI Service docs](https://learn.microsoft.com/azure/ai-services/openai/)
- 📖 [Azure AI Foundry docs](https://learn.microsoft.com/azure/ai-studio/)
- 📖 [Azure AI Search docs](https://learn.microsoft.com/azure/search/)
- 📖 [Azure AI Content Safety docs](https://learn.microsoft.com/azure/ai-services/content-safety/)
- 📖 [Azure AI Document Intelligence docs](https://learn.microsoft.com/azure/ai-services/document-intelligence/)
- 📖 [Azure AI Speech docs](https://learn.microsoft.com/azure/ai-services/speech-service/)
- 📖 [Azure Machine Learning docs](https://learn.microsoft.com/azure/machine-learning/)

### Tutorials & quickstarts
- 🚀 [Build a chatbot using Azure OpenAI + AI Search](https://learn.microsoft.com/azure/ai-studio/tutorials/deploy-chat-web-app)
- 🚀 [Azure-Samples on GitHub](https://github.com/Azure-Samples) — search "openai", "rag", "azure-search"
- 🚀 [Azure AI App Templates](https://aka.ms/azd-templates)
- 🎓 [Microsoft Learn — "Develop AI agents on Azure"](https://learn.microsoft.com/training/paths/develop-ai-agents-azure/)

### SDKs
- 🐍 [`openai` Python SDK with Azure config](https://github.com/openai/openai-python)
- 🐍 [`azure-ai-projects`](https://pypi.org/project/azure-ai-projects/) — Foundry SDK
- 🐍 [`azure-search-documents`](https://pypi.org/project/azure-search-documents/) — AI Search SDK
- 🐍 [`azure-ai-contentsafety`](https://pypi.org/project/azure-ai-contentsafety/)
- 🐍 [`azure-ai-documentintelligence`](https://pypi.org/project/azure-ai-documentintelligence/)
- 🐍 [`azure-identity`](https://pypi.org/project/azure-identity/) — DefaultAzureCredential for Managed Identity

### Pricing & quotas
- 💰 [Azure OpenAI pricing](https://azure.microsoft.com/pricing/details/cognitive-services/openai-service/)
- 💰 [Azure AI Search pricing](https://azure.microsoft.com/pricing/details/search/)
- 💰 [Quota management for Azure OpenAI](https://learn.microsoft.com/azure/ai-services/openai/how-to/quota)

### Architecture references
- 🏗️ [Microsoft — "Baseline OpenAI End-to-End Chat Reference Architecture"](https://learn.microsoft.com/azure/architecture/ai-ml/architecture/baseline-openai-e2e-chat)
- 🏗️ [Azure Well-Architected Framework — Generative AI workloads](https://learn.microsoft.com/azure/well-architected/ai/)

### Useful blogs / community
- 📰 [Azure AI Blog](https://techcommunity.microsoft.com/category/azure-ai-services)
- 📰 [Azure Architecture Center](https://learn.microsoft.com/azure/architecture/)
- 📺 [Microsoft AI Show YouTube](https://www.youtube.com/playlist?list=PLlrxD0HtieHi3WJSj7Q5h9-D0SKb-cyzz)

### Related files in this repo
- [mlops-for-llms.md](mlops-for-llms.md) — Azure-shop observability stack
- [docker-kubernetes-for-ai.md](docker-kubernetes-for-ai.md) — AKS for the API tier
- [../06-safety-and-security/content-filtering-moderation.md](../06-safety-and-security/content-filtering-moderation.md) — Content Safety deep dive
- [../06-safety-and-security/llm-security-data-governance.md](../06-safety-and-security/llm-security-data-governance.md) — identity & compliance
- [../01-rag-fundamentals/chapter-04-vector-databases.md](../01-rag-fundamentals/chapter-04-vector-databases.md) — Azure AI Search as a vector DB

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: Walk me through the Azure stack for a RAG chatbot.**
A: APIM in front → Container Apps (or AKS) hosting the API → Azure AI Content Safety on input → Azure AI Search (hybrid + semantic ranker) retrieves → Azure OpenAI generates → Content Safety on output → response. Docs ingested via Document Intelligence → Blob Storage → AI Search indexer with integrated vectorization. Auth via Entra ID Managed Identity end-to-end; everything on private endpoints. Tracing in App Insights and Foundry.

**Q: Azure OpenAI vs OpenAI.com — why pick Azure?**
A: Enterprise compliance (data stays in tenant, no training-on-customer-data), Entra ID auth, private networking, regional deployments, integration with the rest of Azure (Search, Content Safety, AML), and Provisioned Throughput for predictable latency at scale.

**Q: AOAI deployment vs model?**
A: A "model" is the underlying foundation model (gpt-4o, gpt-4o-mini). A "deployment" is your named instance of that model in a region with a quota and pricing tier. Your code talks to the deployment name. Allows you to swap models behind the same code by re-pointing the deployment.

**Q: PAYG vs PTU vs Batch?**
A: PAYG — per-token, no commitment, subject to TPM quotas. PTU — reserved throughput, predictable latency, monthly commit, cheaper at scale, requires Microsoft. Batch — 50% discount, 24h completion SLA, perfect for embeddings and bulk evals.

**Q: How does Azure AI Search differ from Pinecone/Qdrant/Weaviate?**
A: It's a vector + keyword + hybrid + semantic-reranker search service with built-in indexers (Blob/Cosmos/SQL/SharePoint) and integrated vectorization. Pricier than self-hosted, but eliminates the pipeline plumbing in enterprise contexts and ships with hybrid + semantic ranker out of the box.

**Q: What is "semantic ranker" in AI Search?**
A: A cross-encoder L2 reranker that re-scores the top results using a deep model trained on real query-doc relevance signals. Typically a 5–10 point recall@k boost over hybrid alone. Available as a feature on Standard tier and above.

**Q: How do you enforce per-user document access in RAG?**
A: Index a `permission` field (e.g., list of group IDs allowed) on each chunk. At query time, filter the search by the calling user's group memberships (looked up from Entra ID). Retrieval only ever surfaces docs the user can see; the LLM can't leak what it can't retrieve.

**Q: What does Azure AI Content Safety give you?**
A: Hosted moderation: Hate/Violence/Sexual/Self-harm severity scoring; Prompt Shield (jailbreak + indirect injection); Groundedness check for RAG; Protected Material detection; custom-category classifiers. Apply on both input and output. See [content-filtering-moderation.md](content-filtering-moderation.md).

**Q: Document Intelligence vs raw OCR?**
A: DI returns structured layout (paragraphs, tables, key-value pairs, figures) with bounding boxes — far better for RAG than flat OCR. Use the Layout API output (markdown or JSON) as the chunking input.

**Q: How do you do MLOps on Azure?**
A: Code in Azure DevOps / GitHub; build pipelines run lint + tests + Foundry Evaluation on a golden set; artifacts versioned in AML Model Registry or Foundry; deployment via Bicep / Terraform to Container Apps or AML managed endpoints; tracing in App Insights + Foundry; canary via Front Door traffic split or Container Apps revisions; Garak smoke + Content Safety regression in CI. See [mlops-for-llms.md](mlops-for-llms.md).

**Q: What if the model I want isn't in Azure OpenAI?**
A: Foundry's Model Catalog has Meta Llama, Mistral, Cohere, NVIDIA NIM, Phi, and more under "Models as a Service" (serverless) or "Managed Compute" (you bring the GPU SKU). Same SDK; different model card. Or self-host on AKS with vLLM behind an AML endpoint.

**Q: How do you keep production AOAI calls stable?**
A: Pin model versions (`gpt-4o-2024-08-06`); deploy with explicit version in the deployment name; monitor TPM headroom; PTU for steady high-volume routes; secondary region with active-active failover; retry with exponential backoff on 429s; circuit-breaker on chronic failures.

**Q: Cost optimization on Azure?**
A: PTU for steady workloads, Batch API for offline jobs, smaller embedding model where quality allows (`text-embedding-3-small`), aggressive caching of deterministic prompts, prompt-engineering to trim tokens, route by query class (cheap model for easy queries, GPT-4o only when needed), eviction of stale index entries. See [inference-cost-optimization.md](inference-cost-optimization.md).

---

## Cheat-Sheet

```
Anchor services:
  Azure OpenAI Service (AOAI)     - GPT-4o / embeddings / images / Whisper / Realtime
  Azure AI Foundry                - workspace + Model Catalog + Prompt Flow + Eval
  Azure AI Search                 - hybrid + semantic ranker; built-in indexers
  Azure AI Content Safety         - Prompt Shield + Groundedness + categories
  Azure AI Document Intelligence  - OCR + layout for ingestion

Identity:  Entra ID Managed Identity, no API keys
Network:   private endpoints, VNet, no public egress
Compute:   Container Apps / AKS / AML endpoints
Storage:   Blob (raw), Cosmos DB (state), AI Search (vectors)

Billing:   PAYG (TPM quota), PTU (reserved), Batch (50% off, 24h)
```

**Mental model:** *Azure's GenAI offering is "OpenAI in a compliance suit" plus an integrated search + safety + ingest stack. The interview win is reciting the reference architecture and naming the right service for each box.*
