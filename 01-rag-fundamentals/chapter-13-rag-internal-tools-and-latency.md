# Building a RAG Application — Complete Tools & Frameworks Guide

RAG (Retrieval-Augmented Generation) has many moving parts. This chapter walks you through every step, the tools available, when to use each, and how to optimize latency.

---

## 1. What Is RAG? (Quick Refresher)

**RAG = Retrieval-Augmented Generation**

Instead of asking an LLM to answer from memory, you:
1. **Retrieve** relevant documents from your knowledge base.
2. **Augment** the LLM's prompt with those documents.
3. **Generate** an answer grounded in the retrieved content.

### Analogy: Open-Book Exam

- **Vanilla LLM** = Student answering from memory (may hallucinate).
- **RAG** = Student with a textbook open on their desk. Looks up relevant pages before answering.

**Why RAG?**
- Reduces hallucinations.
- Handles fresh/private data the model wasn't trained on.
- Cheaper than fine-tuning.
- Citations/sources are traceable.

---

## 2. The RAG Pipeline (End-to-End)

```
┌────────────────┐
│ 1. Documents   │ (PDFs, websites, DBs)
└───────┬────────┘
        ▼
┌────────────────┐
│ 2. Load/Parse  │ Extract text
└───────┬────────┘
        ▼
┌────────────────┐
│ 3. Chunk       │ Split into pieces
└───────┬────────┘
        ▼
┌────────────────┐
│ 4. Embed       │ Text → vectors
└───────┬────────┘
        ▼
┌────────────────┐
│ 5. Store       │ Vector DB
└───────┬────────┘
        ▼
─────── QUERY TIME ───────
        ▼
┌────────────────┐
│ 6. Embed Query │
└───────┬────────┘
        ▼
┌────────────────┐
│ 7. Retrieve    │ Top-K similar chunks
└───────┬────────┘
        ▼
┌────────────────┐
│ 8. Rerank      │ (Optional) Improve ranking
└───────┬────────┘
        ▼
┌────────────────┐
│ 9. Generate    │ LLM answers with context
└───────┬────────┘
        ▼
     ANSWER
```

Now let's break each step down with tools.

---

## Step 1: Document Loading & Parsing

Extract text from PDFs, HTML, Word docs, images, etc.

### Tools

| Tool | Best For | Pros | Cons |
|------|----------|------|------|
| **LangChain Document Loaders** | Everything (150+ loaders) | Huge ecosystem, one API for all sources | Sometimes buggy, abstraction overhead |
| **LlamaIndex Loaders** | Same, RAG-focused | Cleaner API for RAG use cases | Fewer integrations than LangChain |
| **PyPDF / PyPDF2** | Simple PDFs | Lightweight, fast | Bad with tables, images, complex layouts |
| **PyMuPDF (fitz)** | Complex PDFs | Fast, handles layouts well | Slightly harder API |
| **Unstructured.io** | Mixed formats | Excellent for tables, images, complex docs | Slower, heavier dependencies |
| **LlamaParse** | Very complex PDFs | AI-powered, best-in-class parsing | Paid API, requires cloud |
| **Docling (IBM)** | Enterprise docs | Great for tables & layout | Newer, smaller community |
| **Marker / MinerU** | Academic PDFs | Excellent for research papers | Slower, GPU helpful |
| **BeautifulSoup / Playwright** | Web scraping | Full control | Manual work |

### Analogy

- **PyPDF** = A pair of scissors — cuts basic paper.
- **Unstructured** = A paper shredder that also sorts by type.
- **LlamaParse** = A professional scanner with AI OCR.

### When to Use What

- **Simple text PDFs** → PyPDF or PyMuPDF.
- **PDFs with tables/images** → Unstructured or LlamaParse.
- **Enterprise-grade** → Unstructured, Docling, LlamaParse.
- **Web content** → Playwright + BeautifulSoup, or Firecrawl.
- **Building a POC** → LangChain/LlamaIndex loaders (they wrap most of these).

---

## Step 2: Chunking (Splitting Documents)

Break large documents into smaller pieces so they fit into context windows and are precise for retrieval.

### Why Chunking Matters

Too big → LLM sees irrelevant text, wastes tokens.
Too small → Loses context, splits ideas mid-sentence.

### Tools & Strategies

| Strategy | Tool | Pros | Cons |
|----------|------|------|------|
| **Fixed-size chunking** | LangChain `CharacterTextSplitter` | Simple, fast | Splits mid-sentence |
| **Recursive chunking** | LangChain `RecursiveCharacterTextSplitter` | Respects paragraph/sentence boundaries | Still not "semantic" |
| **Semantic chunking** | LangChain `SemanticChunker`, LlamaIndex | Splits at meaning boundaries | Slower, needs embedding model |
| **Sentence-based** | NLTK, spaCy sentencizer | Preserves sentence integrity | May be too small |
| **Layout-aware** | Unstructured, Docling | Respects document structure (headings, tables) | Complex to set up |
| **Agentic chunking** | Custom w/ LLM | Best quality, adaptive | Slow and expensive |
| **Sliding window** | LangChain w/ overlap | Preserves context at boundaries | Redundant data |

### Analogy

- **Fixed-size** = Cutting a book every 500 characters, mid-word.
- **Recursive** = Cutting by paragraphs; if too big, by sentences; if too big, by words.
- **Semantic** = A human reading the book and cutting at topic changes.

### Rules of Thumb

- **Chunk size:** 256-1024 tokens (start with 512).
- **Overlap:** 10-20% of chunk size (helps preserve context).
- **For code/tables:** Preserve structure, don't split mid-block.

---

## Step 3: Embedding Models

Convert text chunks into vectors (numerical representations).

### Tools

| Model | Provider | Pros | Cons |
|-------|----------|------|------|
| **OpenAI `text-embedding-3-large`** | OpenAI | Excellent quality, easy API | Paid per token, cloud-only |
| **OpenAI `text-embedding-3-small`** | OpenAI | Cheap, fast, still good | Cloud-only |
| **Cohere embed-v3** | Cohere | Strong multilingual, reranker also available | Paid API |
| **Voyage AI (voyage-3)** | Voyage | Best-in-class quality (often beats OpenAI) | Paid |
| **BGE-M3** | BAAI (open source) | Free, multilingual, strong | Self-host required |
| **E5 series** | Microsoft (open source) | Free, high quality | Self-host |
| **Nomic Embed** | Nomic (open source) | Free, long context | Self-host |
| **Sentence Transformers (all-MiniLM-L6-v2)** | HuggingFace | Very fast, small | Weaker quality |
| **Jina Embeddings** | Jina AI | Long context, multilingual | Newer |
| **Gemini text-embedding-004** | Google | Strong, good pricing | Google Cloud tied |

### Analogy

- **OpenAI/Voyage** = A luxury translator — expensive but excellent.
- **BGE / E5** = A skilled DIY translator — free but you host it.
- **MiniLM** = A pocket dictionary — fast, not deep.

### When to Use What

- **Best quality, paid:** Voyage AI, OpenAI text-embedding-3-large, Cohere v3.
- **Best free/open source:** BGE-M3, Nomic Embed.
- **Fast + cheap:** OpenAI text-embedding-3-small, MiniLM.
- **Multilingual:** BGE-M3, Cohere, Voyage.
- **Long documents:** Jina, BGE-M3 (support 8k+ tokens).

### Key Insight

Embeddings are the **foundation of retrieval quality**. A mediocre embedding model = mediocre RAG. Don't skimp here.

---

## Step 4: Vector Databases

Store embeddings and enable fast similarity search.

### Tools

| Vector DB | Type | Pros | Cons |
|-----------|------|------|------|
| **ChromaDB** | Open source, local | Easy to start, no infra needed | Not for massive scale |
| **Pinecone** | Managed cloud | Great scale, easy, filtering | Paid, closed source |
| **Weaviate** | Open source or cloud | Rich features (hybrid search, modules) | More complex setup |
| **Qdrant** | Open source or cloud | Very fast (Rust), great filtering | Slightly smaller community |
| **Milvus** | Open source | Massive scale, mature | Complex to operate |
| **pgvector** | Postgres extension | SQL familiarity, use existing DB | Slower at very high scale |
| **LanceDB** | Embedded/serverless | Zero infra, fast, disk-based | Newer, less battle-tested |
| **Turbopuffer** | Serverless (S3-based) | Ultra cheap at scale, no infra | Newer, US-only regions |
| **FAISS** | Library (Facebook) | Fastest in-memory, free | No persistence, no server |
| **Elasticsearch / OpenSearch** | Search engine + vectors | Great hybrid (BM25 + vector) | Heavy, expensive |
| **Redis Stack** | In-memory | Ultra low latency | Expensive memory |
| **MongoDB Atlas Vector Search** | Managed DB | Familiar Mongo API | Newer feature |
| **Azure AI Search** | Managed | Enterprise ready, hybrid | Azure-locked |
| **Vertex AI Vector Search** | GCP managed | Scales huge | GCP-locked |

### Analogy

- **ChromaDB** = A Post-it notes board in your office (great for small projects).
- **Pinecone** = Renting a warehouse (managed, pay-as-you-go).
- **Qdrant / Weaviate** = Building your own warehouse (control, one-time setup).
- **pgvector** = Adding shelves to your existing library (leverage what you have).
- **Turbopuffer** = A pay-per-use storage locker (cheap, cloud-native).
- **FAISS** = Your desk drawer — fastest access but small.

### When to Use What

| Scenario | Recommendation |
|----------|----------------|
| **Prototype / < 100k vectors** | ChromaDB, LanceDB, FAISS |
| **Production, cloud-friendly** | Pinecone, Qdrant Cloud, Weaviate Cloud |
| **Have PostgreSQL already** | pgvector |
| **Massive scale (100M+)** | Milvus, Turbopuffer, Vertex AI |
| **Ultra low latency needed** | Redis Stack, FAISS in-memory |
| **Hybrid search (keyword + vector)** | Weaviate, Elasticsearch, Qdrant |
| **Cheap serverless** | Turbopuffer, LanceDB |
| **Enterprise / Azure shop** | Azure AI Search |

### The Latest Trend

**Turbopuffer** deserves special mention — it stores vectors on S3 (object storage), making it 10-100× cheaper than traditional vector DBs at scale. Ideal for RAG with millions of documents that aren't queried constantly.

---

## Step 5: Retrieval Strategies

Not just "find top-K vectors" — modern RAG uses smarter retrieval.

### Techniques

| Technique | What It Does | Tool |
|-----------|--------------|------|
| **Dense retrieval** | Standard vector similarity | Any vector DB |
| **Sparse retrieval (BM25)** | Keyword-based | Elasticsearch, Rank-BM25 |
| **Hybrid search** | Combine dense + sparse | Weaviate, Qdrant, Elastic |
| **Query expansion** | Rewrite query for better recall | LangChain, custom |
| **HyDE (Hypothetical Doc Embeddings)** | Generate fake answer, embed that | LlamaIndex, LangChain |
| **Multi-query** | Generate multiple query variations | LangChain MultiQueryRetriever |
| **Parent-child chunking** | Retrieve small chunks, use larger parent for context | LlamaIndex, LangChain |
| **Contextual retrieval** | Add doc context to each chunk (Anthropic technique) | Custom |
| **Graph RAG** | Use knowledge graph for retrieval | Microsoft GraphRAG, Neo4j |

### Analogy

- **Dense retrieval** = Searching by meaning ("furry pet" finds "cat").
- **Sparse (BM25)** = Searching by exact words ("cat" finds "cat" only).
- **Hybrid** = Best of both — meaning AND exact matches.
- **HyDE** = Instead of searching for the question, imagine the answer first, then find similar docs.

### When to Use What

- **Simple facts** → Dense retrieval.
- **Names, codes, IDs** → Hybrid (BM25 shines on exact matches).
- **Ambiguous queries** → Multi-query + HyDE.
- **Complex reasoning across docs** → Graph RAG.
- **Documents with strong hierarchy** → Parent-child chunking.

---

## Step 6: Reranking (Optional but Powerful)

After retrieval, re-order results using a more accurate but slower model.

### Tools

| Reranker | Type | Pros | Cons |
|----------|------|------|------|
| **Cohere Rerank** | API | State-of-the-art, easy | Paid API |
| **Voyage Rerank** | API | Excellent quality | Paid |
| **BGE Reranker (bge-reranker-v2-m3)** | Open source | Free, very strong | Self-host, slower |
| **Jina Reranker** | API + open source | Multilingual, decent | Newer |
| **Cross-encoders (Sentence Transformers)** | Open source | Free, well-known | Slow on many pairs |
| **ColBERT / ColBERTv2** | Open source | Fine-grained, accurate | Complex to deploy |
| **LLM-as-reranker** | Use GPT/Claude | Highly flexible | Expensive, slow |

### Analogy

- **Retrieval** = Google's initial page of 10 links (fast, approximate).
- **Reranker** = A human expert reading those 10 pages and re-ordering by true relevance.

### When to Use

Always consider adding a reranker if:
- Accuracy matters more than latency.
- Your dataset has many similar documents.
- You have budget for an extra ~100ms per query.

**Impact:** Rerankers can improve retrieval quality by 20-50% at the cost of some latency.

---

## Step 7: LLM (Generation)

The model that reads context + query and produces the final answer.

### Tools

| LLM | Provider | Pros | Cons |
|-----|----------|------|------|
| **Claude Opus 4.7, Sonnet 4.5** | Anthropic | Best reasoning, coding, long context | Paid |
| **GPT-4o, GPT-5** | OpenAI | Fast, multimodal, tool use | Paid |
| **Gemini 2.5 Pro** | Google | 2M context, cheap for long docs | Paid |
| **Llama 3.3 / Llama 4** | Meta (open) | Free to run, strong | Requires GPUs |
| **Mistral / Mixtral** | Mistral | Efficient MoE, strong | Some open, some paid |
| **DeepSeek V3 / R1** | DeepSeek | Cheap API, reasoning | Newer |
| **Qwen 2.5** | Alibaba (open) | Multilingual, small models | Self-host |
| **Phi-4** | Microsoft (open) | Small but capable | Limited context |
| **Groq (hardware)** | Groq | Ultra fast inference (Llama, Mixtral) | Limited models |

### Analogy

- **Claude / GPT-4** = A senior consultant. Expensive but excellent.
- **Llama / Mistral** = A capable junior — cheaper, you manage them.
- **Groq** = A caffeinated intern — fast but limited models.

### When to Use What

- **Complex reasoning, code** → Claude Opus/Sonnet, GPT-4/5, DeepSeek R1.
- **Cheap simple RAG** → GPT-4o mini, Claude Haiku, Gemini Flash.
- **Self-hosted / private** → Llama 3.3, Mistral, Qwen.
- **Ultra-low latency** → Groq (Llama on their custom hardware).
- **Long documents in context** → Gemini (2M context) or Claude (200k).

---

## Step 8: Orchestration Frameworks

Tie all steps together into a pipeline.

### Tools

| Framework | Pros | Cons |
|-----------|------|------|
| **LangChain** | Huge ecosystem, many integrations | Complex, changing API |
| **LlamaIndex** | Focused on RAG, cleaner | Smaller ecosystem than LangChain |
| **Haystack (deepset)** | Production-ready, pipelines | Slightly steeper learning curve |
| **DSPy** | Prompt optimization, declarative | New paradigm, learning curve |
| **Semantic Kernel** | Microsoft ecosystem, .NET friendly | Less Python-focused |
| **Custom (no framework)** | Full control, no bloat | You write everything |

### Analogy

- **LangChain** = A Swiss Army knife with 500 blades.
- **LlamaIndex** = A specialized set for RAG cooking.
- **Haystack** = An industrial food processor for production.
- **DSPy** = A robot chef that learns recipes on its own.
- **Custom code** = Cooking from scratch.

### When to Use What

- **Fast prototyping** → LangChain or LlamaIndex.
- **RAG-focused** → LlamaIndex.
- **Production robustness** → Haystack, or custom code.
- **Prompt optimization matters** → DSPy.
- **Full control, minimal deps** → Custom.

---

## Step 9: Evaluation

How do you know your RAG is good?

### Tools

| Tool | Focus | Pros | Cons |
|------|-------|------|------|
| **RAGAS** | RAG-specific metrics | Purpose-built for RAG | Depends on LLM judges |
| **DeepEval** | Comprehensive testing | Pytest-like, easy CI | Newer |
| **TruLens** | Observability + eval | Great for production | Setup effort |
| **LangSmith (LangChain)** | Tracing + eval | Best for LangChain users | Paid, LangChain-tied |
| **Arize Phoenix** | Open-source LLM observability | Free, good UI | Setup |
| **Langfuse** | Open-source tracing + eval | Self-hostable | Setup |
| **Weights & Biases (W&B)** | ML experiment tracking | Mature, general | Not RAG-specific |
| **PromptFoo** | Prompt testing | Simple, YAML config | Focused on prompts |

### Key Metrics to Track

| Metric | What It Measures |
|--------|------------------|
| **Retrieval precision** | Are retrieved chunks relevant? |
| **Retrieval recall** | Did we find all relevant chunks? |
| **Faithfulness** | Does answer match retrieved context? |
| **Answer relevance** | Is the answer on-topic? |
| **Context relevance** | Are chunks useful for the answer? |
| **Latency** | Speed of each step |
| **Cost** | $ per query |

### Analogy

- **RAGAS** = A specialized RAG report card.
- **LangSmith / Langfuse** = Security cameras watching every query.
- **DeepEval** = Unit tests for your RAG.

---

## Step 10: Deployment

Get your RAG in front of users.

### Tools

| Tool | Purpose | Pros | Cons |
|------|---------|------|------|
| **FastAPI** | Python API framework | Fast, async, auto-docs | You build the frontend |
| **Streamlit / Gradio** | Quick UI for demos | Instant UI, easy | Not for production UI |
| **Chainlit** | Chat UI for LLMs | Built for chat apps | Newer |
| **Next.js + Vercel** | Full web app | Modern, scalable | Requires JS skills |
| **Docker + Kubernetes** | Containerization | Portable, scalable | Complex to master |
| **AWS Lambda / Cloud Run** | Serverless | Auto-scales, cheap idle | Cold starts |
| **Modal / Replicate** | ML-focused serverless | GPU support, easy | Vendor lock |
| **BentoML** | ML model serving | Model versioning, packaging | Learning curve |
| **Ray Serve** | Distributed serving | Scales huge | Complex |
| **Anthropic/OpenAI API + Vercel** | Managed everything | Zero infra | Vendor lock |

### Analogy

- **Streamlit** = A cardboard sign — quick, disposable.
- **FastAPI + Docker** = A brick-and-mortar shop — solid, customizable.
- **Kubernetes** = A shopping mall — huge, complex, needs management.
- **Lambda / Cloud Run** = A pop-up shop — appears when needed, disappears when not.

### When to Use What

- **Demo / POC** → Streamlit or Gradio (10-line UI).
- **Chat interface** → Chainlit or custom Next.js.
- **API only** → FastAPI + Docker.
- **Auto-scaling, unpredictable traffic** → Lambda, Cloud Run, Modal.
- **Enterprise** → Kubernetes + FastAPI, or SageMaker/Vertex AI.

---

## The Recommended Stack (Beginner-Friendly)

For someone starting today, this is a rock-solid stack:

```
┌─────────────────────────────────┐
│  Frontend: Streamlit / Chainlit │
├─────────────────────────────────┤
│  API: FastAPI                   │
├─────────────────────────────────┤
│  Orchestration: LlamaIndex      │
├─────────────────────────────────┤
│  Chunking: RecursiveTextSplitter│
├─────────────────────────────────┤
│  Embeddings: OpenAI-3-small     │
│              or BGE-M3          │
├─────────────────────────────────┤
│  Vector DB: ChromaDB (dev)      │
│             Qdrant (prod)       │
├─────────────────────────────────┤
│  Reranker: Cohere Rerank        │
├─────────────────────────────────┤
│  LLM: GPT-4o or Claude Sonnet   │
├─────────────────────────────────┤
│  Eval: RAGAS                    │
├─────────────────────────────────┤
│  Deploy: Docker + Cloud Run     │
└─────────────────────────────────┘
```

---

## Latency Breakdown — Real-World Example

Let's trace a query through a typical production RAG pipeline.

### Setup

- User asks: *"What are the side effects of Aspirin?"*
- 100,000 documents in the knowledge base.
- Cloud-hosted setup.

### Latency Table (Typical)

| Step | Operation | Time | % of Total |
|------|-----------|------|-----------|
| 1 | Receive request | ~5 ms | 0.3% |
| 2 | Embed query (OpenAI API) | ~150 ms | 8% |
| 3 | Vector DB search (Pinecone) | ~50 ms | 3% |
| 4 | Fetch top-20 chunks | ~30 ms | 2% |
| 5 | Rerank (Cohere top-5) | ~200 ms | 11% |
| 6 | Build prompt | ~5 ms | 0.3% |
| 7 | LLM generation (GPT-4o) | ~1400 ms | 74% |
| 8 | Post-process + return | ~10 ms | 0.5% |
| **TOTAL** | | **~1.85 seconds** | 100% |

### Visualization

```
Total Query Time: ~1.85 seconds

Embed Query      ████ 150ms
Vector Search    ██ 50ms
Fetch Chunks     █ 30ms
Rerank           █████ 200ms
Prompt Build     ▏ 5ms
LLM Generate     ████████████████████████████████ 1400ms
Post-process     ▏ 10ms
                 ─────────────────────────────────────────
                 0ms                              1850ms
```

### The Big Insight

**The LLM is 74% of your latency.** Everything else is noise.

---

## How to Optimize Each Step

### 1. Embed Query (150 ms → 20 ms)

**Problem:** OpenAI API round trip is slow.

**Optimizations:**
- **Local embedding model:** BGE-M3 or MiniLM runs in ~20 ms locally.
- **Cache embeddings** for repeated queries (Redis).
- **Batch requests** if handling multiple users.

### 2. Vector Search (50 ms → 10 ms)

**Optimizations:**
- **In-memory DBs:** FAISS or Redis Stack (~5 ms).
- **Better index:** HNSW instead of flat search.
- **Reduce dimensions:** Matryoshka embeddings (256d instead of 1536d).
- **Quantize vectors:** int8 instead of float32.

### 3. Rerank (200 ms → 50 ms)

**Optimizations:**
- **Self-host BGE reranker** on GPU.
- **Rerank fewer candidates** (top-10 instead of top-20).
- **Skip rerank** for simple queries.

### 4. LLM Generation (1400 ms → 400 ms) — HIGHEST IMPACT

This is where the big wins are:

**Streaming:**
- Show tokens as they arrive.
- Perceived latency drops dramatically.
- Time to first token (TTFT) is what matters.

**Model choice:**
- GPT-4o → GPT-4o mini (~3× faster).
- Claude Opus → Claude Haiku (~5× faster).
- Use Groq (Llama on custom hardware) → 500+ tokens/sec.

**Prompt caching (huge win):**
- Anthropic prompt caching: repeat context is 90% cheaper and faster.
- OpenAI: automatic caching for prefixes.

**Shorter output:**
- Ask for concise answers.
- Use `max_tokens` to cap length.

**Parallel calls:**
- If you need multiple LLM calls, run them in parallel.

**Speculative decoding:**
- Small model drafts, big model verifies. Doubles speed.

### 5. End-to-End Optimizations

**Pre-compute embeddings:** Never embed at ingest time during query.

**Cache common queries:** Redis cache for repeated Q&A pairs.

**Semantic cache:** If a new query is 95% similar to a cached one, return the cached answer.

**Fan-out and fastest wins:** Query multiple retrievers in parallel, use the first good result.

**Approximate first, refine later:** Fast retrieval → user sees partial answer → deep search refines it.

---

## Optimized Latency (After Improvements)

| Step | Before | After | How |
|------|--------|-------|-----|
| Embed query | 150 ms | 20 ms | Local BGE model |
| Vector search | 50 ms | 10 ms | HNSW + int8 |
| Fetch chunks | 30 ms | 30 ms | Same |
| Rerank | 200 ms | 50 ms | Self-hosted, fewer candidates |
| Prompt build | 5 ms | 5 ms | Same |
| **LLM (TTFT)** | 1400 ms | **300 ms** | Streaming + Groq/Haiku + prompt cache |
| Post-process | 10 ms | 10 ms | Same |
| **TOTAL (to first token)** | **~1850 ms** | **~425 ms** | **~4× faster** |

The user starts seeing an answer in **under half a second** instead of nearly 2 seconds.

---

## Rule-of-Thumb Latency Targets

For a good user experience:

| Metric | Target |
|--------|--------|
| Time to first token (TTFT) | < 500 ms |
| Full response (short) | < 2 s |
| Full response (long/complex) | < 5 s |
| Retrieval alone | < 100 ms |
| Reranking alone | < 100 ms |

If you exceed these, users notice — and abandon.

---

## Cost Optimization (Bonus)

Latency and cost often go together. Quick wins:

1. **Prompt caching** (Anthropic/OpenAI): 90% cheaper on repeated context.
2. **Smaller models** for simple queries (route by complexity).
3. **Batch API** (OpenAI/Anthropic): 50% cheaper, async only.
4. **Local embeddings** eliminate embedding API costs entirely.
5. **Fine-tune a small model** for specific domains — Haiku fine-tuned can match Sonnet at 10× cheaper.

---

## Summary Cheat Sheet

```
STEP              | Best Tool (Prod)      | Best Tool (Dev)
------------------|-----------------------|----------------
Loader            | Unstructured          | LlamaIndex loaders
Chunker           | Semantic chunker      | RecursiveTextSplitter
Embeddings        | Voyage / OpenAI-3     | BGE-M3 (local)
Vector DB         | Qdrant / Pinecone     | ChromaDB
Retrieval         | Hybrid + HyDE         | Dense
Reranker          | Cohere / BGE          | Skip
LLM               | Claude Sonnet / GPT-4 | GPT-4o mini
Orchestration     | LlamaIndex / Haystack | LangChain
Evaluation        | RAGAS + Langfuse      | RAGAS
Deployment        | FastAPI + K8s         | Streamlit
```

---

## Final Interview-Ready Takeaways

1. **RAG is a pipeline** with ~10 steps. Each step has multiple tool options.
2. **The LLM is your latency bottleneck** (often 60-80% of total time). Optimize it first.
3. **Embeddings quality > vector DB choice.** A bad embedding kills good retrieval.
4. **Rerankers give 20-50% quality boost** for ~100 ms cost — usually worth it.
5. **Streaming is a UX cheat code** — perceived latency drops even if total time is the same.
6. **Prompt caching is a huge win** — 90% cheaper and faster on repeated context.
7. **Start with managed tools (Pinecone, OpenAI), migrate to self-hosted (Qdrant, BGE) at scale** for cost.
8. **Evaluation matters as much as building** — RAGAS + Langfuse should be in place from day 1.

If an interviewer asks "How would you build a RAG system?" — walk them through the 10 steps, name 2-3 tools per step, and mention latency tradeoffs. That answer will beat 95% of candidates.
