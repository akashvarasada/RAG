# Chapter 12 — Interview Masterclass

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [The RAG Interview Landscape in 2026](#interview-landscape)
2. [System Design Walkthroughs](#system-design)
3. [Design: Customer Support Chatbot](#design-1)
4. [Design: Enterprise Knowledge Base](#design-2)
5. [Design: Multi-Source Research Assistant](#design-3)
6. [Trade-off Questions](#tradeoffs)
7. [Failure Mode and Debugging Scenarios](#failure-modes)
8. [Architecture Deep Dives](#architecture-deep-dives)
9. [2026 Trends You Should Know](#2026-trends)
10. [Mock Interview Q&A — 30 Questions](#mock-qa)

---

## The RAG Interview Landscape in 2026

RAG interviews fall into three categories:

**ML Engineer / AI Engineer roles** — expect system design (design a RAG system for X), deep technical questions on embeddings, retrieval algorithms, evaluation, and production concerns (latency, cost, scale).

**Senior / Staff Engineer roles** — everything above, plus architecture decisions, trade-off analysis, failure mode diagnosis, and 2026 trends (multi-modal RAG, long-context models, GraphRAG).

**Applied Scientist / Research roles** — deeper on evaluation methodology, experimental design, benchmark interpretation, and model selection rationale.

**Key differentiators in 2026 interviews:**
- Knowing RAGAS evaluation deeply (not just knowing it exists)
- Understanding hybrid search and when it beats dense-only
- Knowing LangGraph for agentic RAG patterns
- Discussing long-context models (1M token context) vs RAG trade-offs
- GraphRAG and knowledge graph-enhanced retrieval

---

## System Design Walkthroughs

### The framework

Every RAG system design answer should cover these sections:

```
1. Clarify requirements
   - Scale (QPS, corpus size, latency SLA)
   - Freshness (real-time vs batch updates)
   - Accuracy requirements (can we afford hallucinations?)
   - Domain (general or specialised?)

2. Data ingestion
   - Sources and loaders
   - Chunking strategy and rationale
   - Metadata to extract and store

3. Embedding and indexing
   - Embedding model choice and rationale
   - Vector DB choice and rationale
   - Index type (HNSW params)

4. Retrieval
   - Dense-only or hybrid?
   - Re-ranking?
   - Metadata filtering?

5. Generation
   - LLM choice
   - Prompt design (grounding, citation, fallback)
   - Streaming?

6. Evaluation
   - RAGAS metrics, test set, quality gate

7. Production
   - Latency budget
   - Caching strategy
   - Observability (Langfuse)
   - Scaling (HPA, async)
```

---

## Design 1: Customer Support Chatbot

**Prompt:** "Design a RAG-based customer support chatbot for a large e-commerce company."

### Clarify first
- 10,000 support interactions/day → ~12 QPS peak
- Knowledge base: 500 product docs, 200 policy PDFs, 10,000 historical support tickets
- Latency SLA: < 2 seconds to first token
- Must not hallucinate — answers must be verifiable

### Architecture

**Ingestion:**
- Product docs and policies → `MarkdownHeaderTextSplitter` to preserve section hierarchy, then `RecursiveCharacterTextSplitter` for oversized sections (chunk_size=512, overlap=50)
- Support tickets → extract resolved ticket summaries as "known solutions" with product/category metadata
- Metadata per chunk: `{source, page, section, product_category, doc_type: policy|faq|ticket, last_updated}`

**Embedding:** `text-embedding-3-large` (privacy concern: data to OpenAI API — acceptable for e-commerce) or `bge-m3` for self-hosted option

**Vector DB:** Qdrant — rich payload filtering, production-grade open source
- Payload indexes on: `product_category`, `doc_type`, `language`

**Retrieval:**
- Hybrid search: dense (60%) + BM25 (40%) with RRF — critical for product SKU matching (BM25) + policy understanding (dense)
- Metadata pre-filter: route by product category extracted from the query
- Cross-encoder re-ranker (MiniLM-L-6) — top-20 → top-5
- Similarity threshold: 0.72 — below this, escalate to human agent

**Generation:**
- GPT-4o-mini for simple lookups; GPT-4o for complex policy reasoning (query router)
- System prompt with strict grounding + citation + escalation instruction
- Streaming for UX
- Conversational RAG with `ConversationSummaryBufferMemory`

**Evaluation:** RAGAS weekly on 100-question ground truth set; thumbs up/down tracking; fallback rate monitoring (< 10% target)

**Production:** Semantic cache (Redis, TTL=1h, threshold=0.92); FastAPI + uvicorn (4 workers); Kubernetes (3–10 replicas HPA); Langfuse tracing

---

## Design 2: Enterprise Knowledge Base

**Prompt:** "Design an internal knowledge base system for a 5,000-person company. It needs to answer questions from HR, Legal, Engineering, and Finance documents."

### Key challenge
Multi-department = different vocabularies, access controls, and document structures.

### Architecture decisions

**Access control layer:**
```python
# Each chunk carries department + clearance metadata
chunk_metadata = {
    "department":   "legal",
    "clearance":    "all_staff",   # or "managers", "c_suite"
    "doc_type":     "policy",
}

# At query time, filter by user's department access
def get_user_filters(user_id: str) -> dict:
    user_profile = user_db.get(user_id)
    return {
        "department": {"$in": user_profile.accessible_departments},
        "clearance":  {"$in": user_profile.clearance_levels}
    }
```

**Department-specific chunking:**
- HR: MarkdownHeaderTextSplitter (handbooks are well-structured)
- Legal: SemanticChunker (contracts need coherent clause boundaries)
- Engineering: Language-aware code chunker for technical docs + code
- Finance: Table-aware chunker to preserve tabular data integrity

**Multi-index routing:**
```python
# Route queries to department-specific indices for cleaner retrieval
department_indices = {
    "hr":          hr_vectorstore,
    "legal":       legal_vectorstore,
    "engineering": eng_vectorstore,
    "finance":     finance_vectorstore,
    "general":     general_vectorstore,
}

# Router LLM determines which index(es) to search
def route_to_departments(question: str) -> list[str]:
    ...
```

**Self-hosted stack:** `bge-m3` embedding (data stays on-prem), Qdrant cluster, open-source Langfuse

**Update pipeline:** Nightly sync from SharePoint / Confluence via Langchain loaders; incremental hash-based update — only re-index changed files

---

## Design 3: Multi-Source Research Assistant

**Prompt:** "Design a research assistant that can answer questions by combining information from internal research papers, a live web search, and a proprietary database."

### Key challenge
Three source types with different freshness, reliability, and format.

### Architecture

**Source priority and trust:**
```
1. Proprietary DB (highest trust, structured, real-time)
2. Internal research papers (high trust, static, curated)
3. Web search (low trust, real-time, unvetted)
```

**Agentic RAG with LangGraph:**
```python
# Agent decides which sources to query based on question type
# "What is our Q3 revenue?" → proprietary DB only
# "What does the literature say about transformer architectures?" → research papers
# "What happened in AI last week?" → web search
# "How does our approach compare to state of the art?" → papers + web

state = {
    "question":     str,
    "sources_used": list,
    "db_results":   list,
    "paper_results": list,
    "web_results":  list,
    "final_answer": str
}
```

**Citation trust levels in the prompt:**
```
System: When answering, use sources in priority order:
1. Proprietary database results (mark as [DB])
2. Internal research papers (mark as [Paper])
3. Web search results (mark as [Web])
If sources conflict, prefer higher-priority source and note the discrepancy.
```

**Freshness handling:** Web results expire (TTL=15min cache). Paper index refreshed weekly. DB results always fetched live (no caching).

---

## Trade-off Questions

These are the questions designed to assess whether you understand the *why*, not just the *what*.

### "When would you NOT use RAG?"

RAG adds latency and complexity. Skip it when:
- The knowledge base is small enough to fit in a single prompt (< 50 pages total)
- Questions are purely conversational/creative with no factual grounding needed
- Strict real-time latency requirements (< 100ms) that retrieval can't meet
- The problem is better served by fine-tuning (changing model behaviour, not knowledge)

### "Long-context LLMs (1M tokens) vs RAG — when does RAG still win?"

Long-context models can hold thousands of pages in a single prompt. RAG still wins when:
- Knowledge base is too large even for 1M context (millions of documents)
- Cost: 1M-token prompts are very expensive per query; RAG passes only 3–5 chunks
- Latency: processing 1M tokens takes seconds; retrieval returns in milliseconds
- Precision: RAG retrieves relevant chunks; long-context models may "lose" information in the middle
- Privacy: RAG keeps most data out of the prompt; long-context requires sending all data to the LLM API

### "Hybrid search vs pure dense — when is pure dense enough?"

Pure dense is sufficient when: vocabulary is consistent between queries and documents, your corpus is small (< 100K chunks), queries are conceptual/analytical rather than factual lookups, and there are no product codes, IDs, or rare proper nouns. Hybrid becomes essential when: queries contain exact identifiers, the query style differs greatly from document style, or when high recall is critical (missing 10% of answers is unacceptable).

### "Re-ranking vs increasing k — which is better?"

Increasing k returns more chunks but passes all of them to the LLM, increasing noise and cost. Re-ranking filters a larger candidate pool down to fewer, higher-quality chunks — the LLM receives less but better context. Re-ranking wins on precision (less LLM confusion, lower hallucination). Increasing k wins on recall at the cost of precision. The production pattern: retrieve k=20–50, re-rank to k=5 — best of both.

### "When do you fine-tune the embedding model vs use a general one?"

Fine-tune when: (1) domain vocabulary is truly foreign to the base model (medical, legal, internal jargon), (2) RAGAS context recall is below 0.70 despite good chunking and metadata filtering, and (3) you have or can generate 1,000+ labelled (query, relevant_chunk, irrelevant_chunk) triplets. General models handle 80% of enterprise RAG cases without fine-tuning. Fine-tuning is expensive (compute + data labelling) and should be a last resort after exhausting architectural improvements.

---

## Failure Mode and Debugging Scenarios

### Scenario: "Context recall is 0.55 — how do you investigate?"

Step 1: Identify the worst-performing questions (lowest recall) from RAGAS results.
Step 2: For each, manually run the retriever and inspect what was returned.
Step 3: Check if the correct chunk exists in the index (vector DB query for exact text).
- If it exists but wasn't retrieved: embedding distance too large → try HyDE, semantic chunking, or fine-tuning
- If it doesn't exist: chunking split it — increase overlap or switch strategy
- If it exists and score is close to threshold: lower the threshold, or increase k
Step 4: Check if the answer requires combining multiple chunks (multi-hop) → try sub-question or multi-query

### Scenario: "Faithfulness is 0.60 — the LLM is hallucinating despite context"

Possible causes:
1. Context is ambiguous → LLM fills gaps with parametric knowledge
2. System prompt too weak → add explicit "ONLY from context" instruction
3. LLM model too capable at filling gaps → try chain-of-verification
4. Context chunks are correct but poorly formatted → check context injection format
5. Temperature too high → set to 0 for factual RAG

### Scenario: "P99 latency is 8 seconds, SLA is 3 seconds"

Profile with Langfuse to identify bottleneck:
1. LLM generation (most common): enable streaming → reduces perceived latency; consider faster model
2. Re-ranker: switch from bge-reranker-v2-m3 to MiniLM-L-6-v2 (~3x faster)
3. Query embedding: switch from API to local bge-small (~10x faster)
4. No caching: add semantic cache — FAQ-heavy workloads see 50%+ cache hit rate
5. Sequential retrieval: parallelize dense + sparse searches

---

## Architecture Deep Dives

### GraphRAG

**GraphRAG** (Microsoft, 2024) builds a knowledge graph on top of the document corpus. Entities and their relationships are extracted and stored in a graph. Queries are answered by traversing the graph for related entities, then retrieving relevant passages.

**When to use:** Queries requiring reasoning over relationships — "Who reported to the CFO in 2024?" or "Which products are affected by the recall?" — that vector search can't answer because the relationship spans multiple documents.

**Trade-off:** Much more expensive to build (entity extraction with LLM), harder to maintain, but dramatically better for relational queries.

### Agentic RAG vs Pipeline RAG

**Pipeline RAG** is a fixed sequence: retrieve → augment → generate. Deterministic, fast, predictable.

**Agentic RAG** uses an LLM to decide the retrieval strategy at each step. Can loop, retry, use multiple tools, and self-correct. Much more powerful for complex queries but non-deterministic, harder to debug, and adds latency.

**Rule:** Use pipeline RAG for 80% of use cases (simple Q&A). Add agents when queries require multi-step reasoning, access to multiple heterogeneous sources, or self-correction loops.

### RAG vs SQL for structured data

RAG over tabular/structured data is often the wrong choice. For precise numerical queries, SQL is more reliable. A hybrid approach: use RAG for natural language policy questions, route numerical/aggregation questions to a Text-to-SQL system.

---

## 2026 Trends You Should Know

### 1. Long-context models as RAG complement

GPT-4.1 (1M context), Gemini 2.0 Flash (1M context), Claude 3.7 (200K). These don't replace RAG but reduce the need for it in specific scenarios. The production pattern: use RAG for large corpora, long-context for real-time context assembly over pre-filtered small sets.

### 2. Structured outputs and tool calling for RAG

LLMs can now call tools to perform retrieval themselves. Rather than RAG injecting context into the prompt, the LLM uses function calling to query the vector DB. This enables more targeted, multi-hop retrieval but requires a more robust agent loop.

### 3. Multi-modal RAG

RAG over images, tables, charts, and videos. Key tools: `ColPali` (vision embedding model for document images), `LlamaIndex` multi-modal index. Interview tip: describe how you'd handle PDFs with charts — extract images, generate captions, embed captions alongside text.

### 4. Speculative RAG

Like speculative decoding for LLMs, speculative RAG pre-fetches context for the most likely follow-up questions while the current answer is being generated. Reduces perceived latency for conversational RAG.

### 5. Contextual embeddings

Anthropic's contextual embeddings (2024) prepend chunk-level context from the parent document before embedding. Improves retrieval quality by giving each chunk awareness of its surrounding document context. Implemented as: for each chunk, prepend "This chunk is from [document summary], section [section name]..." before embedding.

---

## Mock Interview Q&A — 30 Questions

### Fundamentals (know cold)

1. What are the two phases of RAG and what happens in each?
2. Why does RAG outperform pure LLM generation for factual tasks?
3. What is an embedding and how is it created?
4. Why must you use the same embedding model for indexing and querying?
5. What is cosine similarity and why is it preferred over Euclidean distance for semantic search?
6. Name five types of chunking strategies and when to use each.
7. What is chunk overlap and what's the optimal range?
8. What is HNSW and how does ANN search work?
9. What is the difference between context precision and context recall?
10. What is faithfulness in RAGAS and what causes low faithfulness?

### Retrieval (understand deeply)

11. What is hybrid search and when does it outperform dense-only search?
12. What is RRF and why is it better than score averaging for fusion?
13. What is a cross-encoder re-ranker and how does it differ from a bi-encoder?
14. What is MMR and when do you use it?
15. What is HyDE and what problem does it solve?
16. What is multi-query retrieval and RAG Fusion?
17. Explain the parent-child chunking pattern.
18. What is contextual compression and how does it work?

### Production (impress)

19. How do you reduce RAG latency from 3 seconds to under 1 second?
20. What is semantic caching and how does it differ from regular key-value caching?
21. Walk me through how you'd implement CI/CD for a RAG system.
22. What observability tools do you use for RAG and what do you track?
23. How do you handle knowledge base updates without downtime?
24. What is your approach to A/B testing RAG variants?
25. How do you control cost in a production RAG deployment?

### Design and trade-offs (show expertise)

26. Design a RAG system for a medical information chatbot.
27. When would you choose Qdrant over Pinecone?
28. When does RAG lose to long-context models, and when does it win?
29. Your RAGAS context recall is 0.55. Walk me through your investigation.
30. How would you add access control to a RAG system used by multiple departments?

---

## Final Checklist Before the Interview

- [ ] Can explain the two RAG phases and all components without hesitation
- [ ] Know all RAGAS metrics, what low scores mean, and concrete fixes
- [ ] Can walk through a complete system design in 20 minutes
- [ ] Understand HNSW index parameters (M, ef_construct, ef)
- [ ] Know hybrid search with RRF and why it beats dense-only
- [ ] Can explain parent-child chunking and when to use it
- [ ] Know the difference between LangChain (agents, chains) and LlamaIndex (data, query engines)
- [ ] Can discuss at least 3 production optimisations (caching, streaming, routing)
- [ ] Know Langfuse for observability
- [ ] Aware of 2026 trends: long-context models, GraphRAG, multi-modal RAG, contextual embeddings

---

*End of Chapter 12 — Interview Masterclass. You have now completed the full RAG curriculum. Good luck!*
