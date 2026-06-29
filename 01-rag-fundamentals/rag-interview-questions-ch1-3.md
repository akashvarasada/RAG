# RAG Interview Questions — Chapters 1, 2 & 3

> **Purpose:** Complete interview preparation guide covering RAG fundamentals, chunking strategies, and embeddings.  
> **Target:** Senior ML / AI Engineer interviews, June 2026.  
> **Format:** Question → Model Answer → Key Points to Hit

---

## How to Use This File

Each question includes:
- **The question** as an interviewer would ask it
- **Model answer** — what a strong candidate says
- **Key points** — the specific technical details that signal depth

Questions are rated by frequency:
- `[VERY COMMON]` — appears in nearly every RAG interview
- `[COMMON]` — appears in most RAG interviews
- `[ADVANCED]` — differentiates senior candidates

---

## Part 1 — What is RAG (Chapter 1 Questions)

---

### Q1 `[VERY COMMON]`
**"Explain RAG to me like you were designing it from scratch."**

**Model answer:**

Start with the problem. LLMs have three fundamental limitations: frozen knowledge (training cutoff), hallucination (they generate plausible-sounding text even when they don't know the answer), and no source attribution (you can't audit where an answer came from).

RAG solves all three by separating knowledge storage from language generation. There are two distinct phases.

The offline indexing phase happens once: you load documents, split them into chunks (typically 256–512 tokens), convert each chunk into a vector using an embedding model, and store those vectors in a vector database alongside the original text and metadata.

The online query phase happens on every request: you embed the user's query using the same embedding model, search the vector database for the most semantically similar chunks (top-k similarity search), inject those chunks into the LLM's prompt as context, and generate a grounded answer.

The key insight is that the LLM no longer needs to *know* things — it only needs to *read and synthesise* things that are retrieved for it at query time.

**Key points to hit:**
- Two phases: indexing (offline) and querying (online)
- Same embedding model for both documents and queries
- LLM's role is synthesis, not knowledge storage
- Mention failure modes: chunk boundary issues, poor retrieval, hallucination despite context

---

### Q2 `[VERY COMMON]`
**"What are the failure modes of RAG? How do you debug them?"**

**Model answer:**

There are six major failure modes:

1. **Answer not found** — the correct chunk wasn't in the top-k results. Usually caused by bad chunking (answer split across boundaries), too-small k, or embedding model mismatch. Fix: improve chunking strategy, increase k, or add parent-child retrieval.

2. **Wrong answer retrieved** — semantically similar but factually unrelated chunks are returned. Fix: add metadata filtering to restrict search to relevant document sections. Check if your embedding model confuses domain-specific terms.

3. **Hallucination despite context** — the LLM ignores the retrieved context and generates from parametric memory. Fix: tighten the system prompt ("Answer ONLY from the context below. If not present, say so."), reduce context noise by lowering k.

4. **Noisy context** — top-k too high, so irrelevant chunks dilute the relevant ones. Fix: reduce k, add a re-ranker, use MMR (Maximal Marginal Relevance) for diversity-aware retrieval.

5. **Stale answers** — knowledge base not updated. Fix: add an incremental indexing pipeline with change detection.

6. **No source attribution** — forgetting to attach metadata. Fix: always store `doc.metadata` per chunk and include it in the prompt.

**Debugging workflow:** Start with RAGAS evaluation — measure context precision (are retrieved chunks relevant?), context recall (does the answer appear in retrieved chunks?), and faithfulness (is the generated answer grounded in context?). This points directly to which component is failing.

**Key points to hit:**
- Distinguish retrieval failures (wrong chunks) from generation failures (LLM ignores context)
- RAGAS as the debugging tool
- Concrete fixes for each mode

---

### Q3 `[VERY COMMON]`
**"How is RAG different from just stuffing the entire document into the context window?"**

**Model answer:**

Full document stuffing doesn't scale. You can't fit 10,000 documents into one prompt — even with 1M-token context windows, the cost per query would be enormous and latency unacceptable.

RAG is precision retrieval: instead of sending everything, you fetch only the 3–5 most relevant pages for this specific query. The embedding similarity search is what enables that precision — it finds relevant content semantically, not just by keyword.

There are also quality arguments: research shows LLMs suffer from "lost in the middle" — they attend well to the beginning and end of long contexts but miss content in the middle. By sending only the most relevant chunks, you keep the LLM's attention focused on what matters.

That said, for very small knowledge bases (say, a single 10-page handbook), stuffing is a valid approach with lower engineering overhead.

**Key points to hit:**
- Scale argument (cost + latency)
- "Lost in the middle" phenomenon
- When stuffing is actually appropriate (small corpora)

---

### Q4 `[COMMON]`
**"When would you use RAG vs fine-tuning? Can you use both?"**

**Model answer:**

RAG and fine-tuning solve different problems. RAG handles *what the model knows* — factual grounding, up-to-date knowledge, proprietary information. Fine-tuning handles *how the model behaves* — tone, output format, domain-specific reasoning patterns, terminology usage.

Use RAG when: knowledge updates frequently, you need source attribution, the knowledge base is large, or your data is proprietary and can't be baked into model weights.

Use fine-tuning when: you need a specific output format (structured JSON, a particular writing style), the model doesn't understand domain-specific terminology at all (the language itself is foreign to it), or you want to suppress certain default behaviours.

In production, you often use both: fine-tune the base model on domain language and output style, then use RAG to ground it in specific factual content. They're complementary, not competing.

**Key points to hit:**
- RAG = knowledge; fine-tuning = behaviour
- The complementary relationship
- Data privacy advantage of RAG (knowledge stays external)

---

### Q5 `[COMMON]`
**"What is the role of the embedding model in RAG, and how do you choose one?"**

**Model answer:**

The embedding model is the semantic bridge between natural language and the vector space used for similarity search. It encodes both document chunks and user queries as vectors, and retrieval quality is only as good as the model's ability to make semantically similar content land near each other in vector space.

Choosing a model involves five criteria:

1. **Retrieval benchmarks** — check MTEB (Massive Text Embedding Benchmark), specifically the retrieval sub-tasks from BEIR. This gives standardised quality comparisons.

2. **Domain match** — a model trained on general web text may not understand medical codes, legal terms, or internal jargon. Always benchmark on your own data, not just MTEB.

3. **Dimensionality** — higher dimensions encode finer distinctions but increase storage and index build time. 1536 dimensions is the practical sweet spot for most applications.

4. **Data privacy** — if your documents contain sensitive information, you may need a self-hosted open-source model (like bge-m3) rather than sending data to an API.

5. **Inference cost and latency** — for real-time query embedding, a 7B-parameter model like e5-mistral may be too slow. API models like text-embedding-3-large add network latency.

**Key points to hit:**
- MTEB as the benchmark standard
- Domain-specific evaluation on your own data
- The privacy/cost/accuracy triad

---

### Q6 `[COMMON]`
**"What is context precision and context recall in the context of RAG evaluation?"**

**Model answer:**

These are two of the four core RAGAS metrics for evaluating retrieval quality.

**Context precision** measures: of all the chunks you retrieved, how many were actually relevant to answering the question? High context precision means you retrieved mostly useful content with little noise. Low precision means the LLM is wading through irrelevant chunks to find the answer — which increases hallucination risk and reduces answer quality.

**Context recall** measures: does the retrieved set contain all the information needed to fully answer the question? High recall means the answer is findable in the retrieved chunks. Low recall means critical information was missed — the system retrieved the wrong things.

These two metrics are often in tension: increasing k (more chunks) improves recall but hurts precision. The right balance depends on use case — a medical information system prioritises recall (never miss critical info) while a customer chatbot might prioritise precision (stay focused).

**Key points to hit:**
- Precision = quality of retrieved set; recall = completeness of retrieved set
- Trade-off with k parameter
- Use-case-specific priorities

---

### Q7 `[ADVANCED]`
**"Design a RAG system for a customer support chatbot for a large e-commerce company."**

**Model answer:**

Data sources: product catalogue, support ticket history, FAQ documents, policy PDFs, and return/refund guidelines.

**Indexing pipeline:**
- Use `MarkdownHeaderTextSplitter` for structured policy docs (inherit section metadata)
- Use `RecursiveCharacterTextSplitter` (512 tokens, 50 overlap) for unstructured support articles
- Embed with `text-embedding-3-large` or `bge-m3` depending on data privacy requirements
- Store in Qdrant or Chroma with rich metadata: category (policy, product, FAQ), department, last_updated, language

**Query pipeline:**
- Apply metadata pre-filter by product category and department before vector search
- Retrieve top-10, then re-rank with a cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to get top-3
- Use parent-child chunking so matched child chunks surface full policy section context
- System prompt enforces faithfulness: "Answer ONLY from context. If unavailable, escalate to human agent."
- Append source metadata (policy name, version, section) to every response

**Evaluation:** Track RAGAS faithfulness and answer relevancy. Set up user feedback loop (thumbs up/down). Monitor for topic drift and missing knowledge by analysing low-confidence queries.

**Key points to hit:**
- Mixed chunking strategies per document type
- Metadata filtering before vector search
- Re-ranking as a precision step
- Escalation path when context is missing
- Evaluation and monitoring

---

## Part 2 — Chunking (Chapter 2 Questions)

---

### Q8 `[VERY COMMON]`
**"Walk me through how you would chunk a 500-page PDF employee handbook."**

**Model answer:**

First inspect the document structure. Does it have consistent headings (H1, H2, H3)? For a well-structured PDF, convert it to Markdown (using `pymupdf` or `unstructured`) and use `MarkdownHeaderTextSplitter`. This creates chunks aligned with section boundaries and inherits the section hierarchy as metadata — every chunk knows it came from "Section 4 — Refund Policy → Electronics Returns."

For sections that are still too large after header splitting, apply `RecursiveCharacterTextSplitter` as a second pass with chunk_size=512 and chunk_overlap=50.

Implement parent-child retrieval: embed the small child chunks (200 tokens) for precise retrieval, but return the parent section chunks (2000 tokens) to the LLM so it has full context.

Store rich metadata per chunk: source filename, page number, document version, section title, department, last_updated. This enables metadata filtering at query time — for example, restricting HR policy queries to only HR-department chunks.

Validate the chunk quality by running representative queries through RAGAS before deploying. Low context recall means chunk boundaries are cutting answers; adjust overlap or switch to semantic chunking for the problematic sections.

**Key points to hit:**
- Inspect structure first, choose strategy based on structure
- Header-based splitting for structured docs
- Parent-child for precision + context
- Rich metadata for filtering
- Validate with RAGAS

---

### Q9 `[VERY COMMON]`
**"What is chunk overlap and why does it matter?"**

**Model answer:**

Chunk overlap is the number of characters or tokens that the end of one chunk shares with the beginning of the next.

It matters because meaningful information often spans chunk boundaries. Without overlap, a question whose answer is split — half at the end of chunk N, half at the start of chunk N+1 — will never be fully retrievable. Neither chunk contains the complete answer, and neither will score high enough on similarity search.

Overlap ensures that content near a boundary appears fully in at least one chunk. The sweet spot is 10–15% of the chunk size. For 512-token chunks, that's 50–75 tokens of overlap.

The downside is redundant storage and the potential for near-duplicate chunks to both appear in the top-k results, wasting context window space with repeated information. This is handled by a deduplication step or by using MMR (Maximal Marginal Relevance), which penalises similarity to already-selected chunks.

**Key points to hit:**
- Boundary problem motivates overlap
- 10–15% sweet spot
- Deduplication or MMR to handle near-duplicates

---

### Q10 `[COMMON]`
**"What is RecursiveCharacterTextSplitter and why is it the default?"**

**Model answer:**

`RecursiveCharacterTextSplitter` tries a prioritised list of separators in order: paragraph breaks (`\n\n`), newlines (`\n`), sentence ends (`. `), word boundaries (` `), and finally characters as a last resort.

It tries the highest-priority separator first. If the resulting chunks are still too large, it tries the next separator. This means it always produces the most semantically coherent split possible for a given `chunk_size` — preferring to split at paragraph breaks, falling back to sentences, then words.

It's the default for general text because it requires no document structure, respects natural language units, handles mixed content (prose, lists, code snippets), and the LangChain implementation is battle-tested and configurable.

The main limitation is uneven chunk sizes, which can create some very short chunks (single sentences) and some near-limit chunks side by side. For documents with consistent heading structure, `MarkdownHeaderTextSplitter` or `HTMLHeaderTextSplitter` are better choices.

**Key points to hit:**
- Priority list of separators
- Falls back gracefully through the hierarchy
- Best for general unstructured text
- When structure-aware splitters are better

---

### Q11 `[COMMON]`
**"Explain parent-child chunking and when you'd use it."**

**Model answer:**

Parent-child chunking solves the retrieval-vs-context trade-off. Small chunks (200 tokens) produce precise, focused embeddings that retrieve accurately. But they give the LLM too little context — the surrounding information that makes an answer make sense is cut off. Large chunks give rich context but their embeddings are diluted averages over too much content, reducing retrieval precision.

The solution: index *child* chunks (small, precise) in the vector database for retrieval. But store *parent* chunks (large, context-rich) in a separate docstore. When a child chunk matches a query, look up its parent's ID and return the full parent to the LLM.

In LangChain, `ParentDocumentRetriever` implements this automatically: child chunks go into the vector store, parent chunks go into an `InMemoryStore` (or a persistent docstore), and the retriever handles the lookup transparently.

Use it when: your documents have clear section hierarchy (sections → paragraphs), users ask specific factual questions that appear in a specific paragraph but the LLM needs surrounding section context to answer well, and retrieval precision matters (you want to match precisely but generate with context).

**Key points to hit:**
- The core trade-off it solves
- Child chunks → vector DB; parent chunks → docstore
- LangChain's `ParentDocumentRetriever`
- When to choose it

---

### Q12 `[COMMON]`
**"A user asks about your electronics return policy and the system retrieves chunks about electronics manufacturing instead. What went wrong and how do you fix it?"**

**Model answer:**

This is a false positive retrieval — semantically similar content but factually unrelated.

Several things could have caused it:

1. **Missing metadata filtering** — the most likely cause. Both "electronics returns" and "electronics manufacturing" contain "electronics" in similar semantic contexts. Without metadata filtering, both appear in the top-k. Fix: add `department: "Customer Service"` or `section: "Returns"` metadata to policy chunks during indexing, then filter at retrieval time.

2. **Chunk boundary issue** — the return policy chunk may be split such that the word "electronics" is near content about products, pulling in manufacturing chunks. Fix: review the chunking and use document-aware splitting so the policy section is self-contained.

3. **Embedding model limitation** — the model may embed "electronics" similarly regardless of context. Fix: consider domain fine-tuning or switch to a model with better domain separation.

4. **top-k too high** — if k=10, more irrelevant chunks get included. Fix: reduce k to 4–5 and add a re-ranker to improve precision on the shortlist.

The comprehensive fix: metadata filtering (most impactful), reduce k, add cross-encoder re-ranking, validate with RAGAS context precision metrics.

**Key points to hit:**
- Metadata filtering as the primary fix
- Chunk boundary as a potential secondary cause
- Re-ranker for precision
- RAGAS context precision to validate the fix

---

### Q13 `[ADVANCED]`
**"How do you choose chunk size, and how do you validate that choice?"**

**Model answer:**

There's no universally optimal chunk size — it depends on three factors: query type, document type, and LLM context window cost.

For fact-lookup queries (specific Q&A), smaller chunks (256–512 tokens) produce more focused embeddings that match the query better. For reasoning or summarisation tasks, larger chunks (512–1024 tokens) give the LLM the context it needs to reason across a section.

For dense technical documents (API docs, tables, specifications), smaller chunks isolate specific facts. For narrative prose or reports, larger chunks preserve the coherence of arguments.

My process: start at 512 tokens with 50-token overlap as the default. Index a representative sample and run RAGAS evaluation with a diverse set of 20–50 real queries.

- **Context recall below 0.7** → the answer isn't in the retrieved chunks → increase chunk size or add more overlap (the answer is split across boundaries)
- **Context precision below 0.7** → too much irrelevant content retrieved → decrease chunk size (chunks are too broad, embedding is diluted)
- **Faithfulness below 0.8** → LLM is ignoring context → check context quality and system prompt, not chunk size

Iterate until both precision and recall are above 0.75 on your actual query distribution. The right chunk size is empirical, not theoretical.

**Key points to hit:**
- No universal answer — factors matter
- RAGAS as the validation framework
- Specific metric → specific fix mapping
- Empirical iteration, not theoretical rules

---

## Part 3 — Embeddings (Chapter 3 Questions)

---

### Q14 `[VERY COMMON]`
**"Walk me through exactly what happens when you call `embed_query('What is the return policy?')`"**

**Model answer:**

Five stages:

1. **Tokenisation** — the text is split into sub-word tokens using BPE or WordPiece. "return" stays as one token; "policy" may split into "pol" + "icy" depending on the vocabulary. Each token maps to an integer ID in a 50,000-token vocabulary.

2. **Token embedding lookup** — each token ID is looked up in a learned embedding table (shape: vocab_size × d_model). This gives a dense vector per token — at this stage with no awareness of neighbours.

3. **Positional encoding** — positional information is added (either as additive sinusoidal encoding or as RoPE inside the attention layers) so the model knows the position of each token in the sequence.

4. **Transformer layers** — the sequence passes through N stacked layers (typically 12–24). Each layer runs multi-head self-attention (every token attends to every other token and updates its vector based on context) followed by a position-wise feed-forward network. After N layers, each token's vector encodes its meaning *in the context of the entire input*.

5. **Pooling + normalisation** — the per-token vectors are collapsed into a single vector via mean pooling (average all token vectors) or [CLS] token pooling. The result is L2-normalised to unit length. This is the embedding — e.g. a vector of shape (1536,).

**Key points to hit:**
- All five stages in order
- Contextualisation is the key stage (self-attention)
- Pooling strategy (mean vs CLS)
- L2 normalisation at the end

---

### Q15 `[VERY COMMON]`
**"Why must you use the same embedding model for documents and queries?"**

**Model answer:**

Each embedding model learns its own independent coordinate system for semantic space. During training, the model is optimised to place similar texts nearby within *its own geometry*. There is no universal embedding space that all models share.

If you embed documents with model A and queries with model B, the vectors exist in geometrically unrelated spaces. Cosine similarity between them measures nothing meaningful — it's like comparing GPS coordinates where one set uses WGS84 and the other uses a local coordinate system. The numbers overlap in range but describe completely different locations.

In practice, this means your retriever will return random chunks rather than relevant ones. The failure is silent — no error is thrown, similarity scores still fall between 0 and 1, but they're meaningless.

The practical implication: if you ever change your embedding model, you must re-embed your entire document corpus before deploying. There is no way to "convert" old embeddings to a new model's space.

**Key points to hit:**
- Each model has its own coordinate system (not a universal space)
- The failure is silent — looks normal, produces garbage
- Re-embedding requirement when changing models

---

### Q16 `[VERY COMMON]`
**"Why do we use cosine similarity instead of Euclidean distance for embedding search?"**

**Model answer:**

Euclidean distance measures the straight-line distance between two vector endpoints. The problem is that vector magnitude correlates with document length, not semantic relevance. A long document about refund policies has a larger magnitude vector than a short sentence about refund policies — simply because it has more tokens contributing to the mean-pooled output.

Euclidean distance would say these two are "far apart" even though they're about the same topic. Cosine similarity ignores magnitude entirely — it measures only the angle between the vectors, not the length. The long document and the short sentence both point in the "refund policy direction" and get a high cosine similarity score.

In practice, most production embedding models L2-normalise their outputs to unit length (magnitude = 1). When all vectors have magnitude 1, dot product equals cosine similarity — so vector databases use the faster dot product operation rather than computing the full cosine formula. The geometric interpretation holds but the computation is cheaper.

**Key points to hit:**
- Euclidean is fooled by magnitude (document length)
- Cosine measures direction, not length
- L2 normalisation → dot product = cosine similarity (performance optimisation)

---

### Q17 `[COMMON]`
**"What is MTEB and how do you use it to select an embedding model?"**

**Model answer:**

MTEB (Massive Text Embedding Benchmark) is the industry-standard evaluation framework for embedding models, covering 56 tasks across retrieval, classification, clustering, semantic similarity, reranking, and summarisation in multiple languages.

For RAG specifically, the relevant sub-benchmark is BEIR (Benchmarking Information Retrieval) — it evaluates retrieval quality across 18 diverse datasets with different domain characteristics (medical, legal, financial, general).

How to use MTEB in model selection:

1. **Shortlist** by overall MTEB retrieval score — this gives a quality ranking of available models
2. **Filter** by your constraints: open source vs API, dimensionality, multilingual needs, inference latency
3. **Evaluate on your own data** — MTEB measures general performance. A model that ranks 8th on MTEB might rank 1st on your specific medical corpus if fine-tuned for that domain. Always run your own query set through candidate models and measure retrieval metrics on your actual data before committing.

The MTEB leaderboard is at huggingface.co/spaces/mteb/leaderboard and is updated regularly as new models are released.

**Key points to hit:**
- 56 tasks, includes retrieval sub-tasks (BEIR)
- Use it as a filter, not the final decision
- Always validate on your own domain data
- Dynamic — check for new models regularly

---

### Q18 `[COMMON]`
**"What is Matryoshka Representation Learning and why does it matter for production RAG?"**

**Model answer:**

MRL is a training technique introduced in 2022 that produces embedding models where the first N dimensions are maximally informative on their own, the first 2N dimensions are better, and so on — like Russian nesting dolls.

Traditional embedding models are trained to minimise loss across the entire vector. MRL adds an additional loss term that simultaneously optimises every prefix of the vector. The result: you can truncate a 3072-dim vector to 256 or 512 dimensions and still get a very capable embedding.

Why it matters in production: vector storage and ANN index build time both scale linearly with dimensions. For a 10M-chunk knowledge base, 3072-dim float32 vectors require 120 GB of storage and a proportionally large HNSW index. Truncating to 512 dims cuts storage to 20 GB with typically less than 5% accuracy loss — a compelling engineering trade-off.

OpenAI's `text-embedding-3-large` and `text-embedding-3-small` both support MRL via the `dimensions` parameter. You can specify `dimensions=512` in the API call and get a properly truncated, renormalised vector directly.

**Key points to hit:**
- Training technique, not a separate model
- Enables lossless-ish truncation
- Storage savings are the primary production motivation (6x for 3072 → 512)
- OpenAI's 3-large supports it natively

---

### Q19 `[COMMON]`
**"What is a bi-encoder vs a cross-encoder, and where does each appear in a RAG pipeline?"**

**Model answer:**

A **bi-encoder** (also called a dual encoder) embeds the query and the document independently into vectors, then computes similarity with a dot product or cosine. Because embedding is independent, you pre-embed all documents offline and only embed the query at inference time. This makes retrieval O(1) per query regardless of corpus size — you just look up the pre-computed dot products.

A **cross-encoder** takes the (query, document) pair as a single concatenated input and produces a single relevance score. Because it sees both together, it can model complex cross-attention interactions between query and document — much more accurate than a bi-encoder. But it can't pre-compute anything: it must process every (query, document) pair fresh at query time, making it O(n) in corpus size.

In a RAG pipeline:
- **Retrieval phase** → bi-encoder. Used to search millions of chunks in milliseconds via ANN index.
- **Re-ranking phase** → cross-encoder. Applied to the shortlist (top 20–50 from the bi-encoder) to re-score and select the final top-3 to top-5 for the LLM.

This two-stage architecture gives you the speed of bi-encoder search with the accuracy of cross-encoder reranking.

**Key points to hit:**
- Bi-encoder: independent encoding → pre-computable → O(1) → used in retriever
- Cross-encoder: joint encoding → can't pre-compute → O(n) → used in re-ranker
- Two-stage pipeline combines both strengths

---

### Q20 `[COMMON]`
**"When would you fine-tune an embedding model, and how?"**

**Model answer:**

Fine-tune when your domain has significant proprietary vocabulary or semantic relationships that general models don't capture, and you can demonstrate this with low RAGAS context recall on your actual queries (below ~0.70) despite good chunking.

You need labelled (query, relevant_chunk, irrelevant_chunk) triplets. For most organisations, these can be generated synthetically: use an LLM to generate diverse queries for each chunk, and use random other chunks as negatives.

The standard training approach is Multiple Negatives Ranking Loss (MNRL) with the `sentence-transformers` library. MNRL is effective because it treats all other documents in the batch as implicit negatives — you get N-1 negatives for free with each positive pair, making training data efficient.

Fine-tuning a model like `bge-large-en-v1.5` typically requires 3–5 epochs over a few thousand examples, runs on a single GPU, and can be done in a few hours. Gains of 10–25% on domain-specific retrieval metrics are realistic.

The cost-benefit argument: fine-tuning is worth it when (a) data is specialised enough that MTEB-leading models underperform, (b) you have at least 1,000 labelled pairs or can generate them, and (c) the retrieval accuracy improvement translates to business value.

**Key points to hit:**
- Trigger: low context recall despite good chunking
- Synthetic data generation to bootstrap training data
- MNRL loss as the state-of-the-art objective
- Realistic gains (10–25%), realistic effort (few hours on one GPU)

---

### Q21 `[ADVANCED]`
**"How does dimensionality affect RAG performance, and how do you decide what dimensionality to use?"**

**Model answer:**

More dimensions give the model more axes along which to encode fine-grained semantic distinctions. Up to roughly 1536 dimensions, there are consistent quality gains on most retrieval benchmarks. Beyond that, gains are marginal — you're mostly paying in storage and compute.

The practical costs scale linearly: a 3072-dim vector takes 4x the storage and 4x the HNSW index memory of a 768-dim vector. For a 10M-chunk corpus, that difference is 12 GB vs 3 GB of vector storage — plus proportional index build time and RAM requirements.

For the decision framework:
- **Fewer than 1M chunks**: use the model's native dimensionality — storage isn't the constraint yet.
- **1M–10M chunks**: consider 1536 dims (good accuracy, manageable storage). If using `text-embedding-3-large` with MRL, truncate to 1536.
- **10M+ chunks**: seriously consider MRL truncation to 512–768 dims. The storage savings justify the ~3–5% accuracy trade-off.
- **Real-time query embedding latency matters**: smaller dimensions are faster to compute and faster to search. For sub-100ms latency requirements, 512 dims may be necessary.

Validate each dimensionality option with RAGAS on your actual query set — the theoretical accuracy difference may be smaller or larger on your specific domain.

**Key points to hit:**
- Diminishing returns beyond ~1536 dims
- Storage + compute scale linearly
- Decision threshold by corpus size
- MRL as the practical tool for tuning this
- Empirical validation as the final arbiter

---

## Quick-Reference: 30-Second Answers

For rapid-fire or warm-up questions:

| Question | 30-second answer |
|---|---|
| What is RAG? | Architecture pattern: retrieve relevant documents at query time, inject as context into LLM prompt before generating. Solves knowledge cutoff, hallucination, and source attribution. |
| What is a chunk? | A small piece of a document (256–512 tokens) with text, source reference, and metadata. The unit of retrieval. |
| What is an embedding? | A dense vector encoding semantic meaning. Similar texts → nearby vectors. Produced by a transformer encoder model. |
| What is cosine similarity? | Measures the angle between two vectors. Used for retrieval because it ignores magnitude (document length), only measuring semantic direction. |
| What is a vector DB? | A database optimised for similarity search over millions of vectors using ANN (Approximate Nearest Neighbor) algorithms like HNSW. |
| What is a re-ranker? | A cross-encoder model that re-scores a shortlist of retrieved chunks for precise relevance ranking. Applied after initial vector search. |
| RAG vs fine-tuning? | RAG = what it knows (facts, current data). Fine-tuning = how it behaves (tone, format, style). They're complementary. |
| What is RAGAS? | Evaluation framework for RAG: measures context precision, context recall, faithfulness, and answer relevancy. |
| What is MRL? | Matryoshka Representation Learning — training technique enabling vector truncation. First N dims are meaningful on their own. Allows storage/accuracy trade-off. |
| What is parent-child chunking? | Index small child chunks for precise retrieval; return their large parent chunks to the LLM for context richness. |

---

*This file covers Chapters 1–3. Interview questions for Chapters 4–12 (Vector Databases, Advanced Retrieval, Prompt Engineering, Building, Evaluation, Production, Deployment, and System Design) will be added as those chapters are completed.*
