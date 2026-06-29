# Chapter 5 — Retrieval Techniques

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [Dense vs Sparse Retrieval](#dense-vs-sparse)
2. [BM25 — The Sparse Retrieval Standard](#bm25)
3. [Hybrid Search — Combining Dense and Sparse](#hybrid-search)
4. [Reciprocal Rank Fusion (RRF)](#reciprocal-rank-fusion)
5. [Re-ranking with Cross-encoders](#re-ranking)
6. [Maximal Marginal Relevance (MMR)](#mmr)
7. [Similarity Thresholds and Score Filtering](#similarity-thresholds)
8. [Multi-vector Retrieval (ColBERT)](#multi-vector-colbert)
9. [Retrieval Pipeline — Full Production Stack](#full-retrieval-pipeline)

---

## Dense vs Sparse Retrieval

These are the two fundamental retrieval paradigms. Both are used in production RAG — understanding the tradeoff is critical.

### Dense Retrieval (Semantic Search)

Encodes text as a dense vector where every dimension contributes to the representation. Similarity is measured by cosine/dot product.

**Strengths:**
- Captures semantic meaning — matches paraphrases ("refund" ≈ "money back")
- Works for conceptual queries ("how do I cancel?")
- Language-agnostic with multilingual models

**Weaknesses:**
- Misses exact keyword matches — "SKU-4821" may not match "what about SKU-4821?"
- Struggles with rare proper nouns, codes, and technical identifiers
- Black box — hard to debug why a document was retrieved

### Sparse Retrieval (Keyword Search)

Represents text as a sparse vector of term weights — most dimensions are zero, non-zero only for terms that appear. TF-IDF and BM25 are the classic algorithms.

**Strengths:**
- Exact keyword matching — "SKU-4821" finds exactly "SKU-4821"
- Interpretable — you know exactly which terms drove the match
- No embedding required at query time — fast

**Weaknesses:**
- No semantic understanding — "refund" ≠ "money back"
- Vocabulary mismatch — if the user phrases a question differently from the document, match fails
- Stop-word sensitivity and language-dependent

### The verdict

Neither is universally better. **Hybrid search** (combining both) consistently outperforms either alone on real-world benchmarks. The standard production approach in 2026 is dense + sparse with RRF fusion.

---

## BM25 — The Sparse Retrieval Standard

**BM25 (Best Match 25)** is the gold standard for sparse retrieval, used by Elasticsearch, OpenSearch, Weaviate, and Pinecone's sparse index.

### The formula

```
BM25(q, d) = Σ IDF(qᵢ) × [f(qᵢ, d) × (k₁ + 1)] / [f(qᵢ, d) + k₁ × (1 - b + b × |d|/avgdl)]
```

Where:
- `f(qᵢ, d)` = term frequency of query term qᵢ in document d
- `|d|` = document length
- `avgdl` = average document length across corpus
- `k₁` = term frequency saturation (default 1.5) — controls how much repeated terms boost the score
- `b` = length normalisation (default 0.75) — penalises longer documents

**Key insight:** BM25 is TF-IDF with two improvements: (1) term frequency saturation — the 10th occurrence of a word matters much less than the 1st, and (2) document length normalisation — a word in a short document is more meaningful than in a long one.

### BM25 in Python

```python
from rank_bm25 import BM25Okapi

# Tokenise corpus
corpus = [
    "Electronics have a 15-day return window",
    "Customers may return items within 30 days of purchase",
    "Items must be unused and in original packaging",
    "Contact support to initiate a return request"
]
tokenised_corpus = [doc.lower().split() for doc in corpus]

bm25 = BM25Okapi(tokenised_corpus)

# Query
query = "electronics return window"
tokenised_query = query.lower().split()
scores = bm25.get_scores(tokenised_query)
top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:3]
```

### BM25 in LangChain

```python
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

# BM25 over a list of documents
bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5
```

---

## Hybrid Search — Combining Dense and Sparse

Hybrid search runs both dense (vector) and sparse (BM25/keyword) retrieval, then combines the ranked lists.

**Why it works:** Dense retrieval catches semantically similar documents that share no keywords. Sparse retrieval catches exact matches that share no semantic relationship in embedding space. Their failure modes are complementary — their union covers the full retrieval need.

Consistently shown to improve NDCG (Normalised Discounted Cumulative Gain) by 5–15% over either alone on standard retrieval benchmarks.

### Architecture

```
User Query
    │
    ├──► Dense Retriever (embedding model → vector DB)
    │         └──► Top-50 candidates + scores
    │
    ├──► Sparse Retriever (BM25 / keyword index)
    │         └──► Top-50 candidates + scores
    │
    └──► Fusion Algorithm (RRF or linear combination)
              └──► Unified top-k ranking
```

### LangChain EnsembleRetriever

```python
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain.retrievers import EnsembleRetriever
from langchain_openai import OpenAIEmbeddings

# Dense retriever
vectorstore = Chroma.from_documents(chunks, OpenAIEmbeddings())
dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

# Sparse retriever
sparse_retriever = BM25Retriever.from_documents(chunks)
sparse_retriever.k = 10

# Ensemble with weights (alpha: weight on dense)
ensemble_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.6, 0.4]    # 60% dense, 40% sparse
)

# Returns merged, deduplicated, re-ranked results
docs = ensemble_retriever.invoke("What is the electronics return window?")
```

---

## Reciprocal Rank Fusion (RRF)

RRF is the most popular fusion algorithm for combining ranked lists from multiple retrievers. It's simple, robust, and doesn't require score normalisation.

### The formula

```
RRF_score(d) = Σ 1 / (k + rank_in_list_i(d))
```

Where:
- `rank_in_list_i(d)` = the rank position of document d in retriever i's results (1-indexed)
- `k` = constant (default 60) — reduces the impact of very high rankings

### Why RRF over score normalisation?

Different retrievers produce scores on incompatible scales: BM25 scores are unbounded floats, cosine similarities are 0–1. Direct averaging is meaningless. RRF uses only *rank positions*, which are always comparable.

```python
def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """
    ranked_lists: list of lists, each containing document IDs in ranked order
    Returns: list of (doc_id, rrf_score) sorted by score descending
    """
    scores = {}
    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)

# Example
dense_results  = ["chunk_3", "chunk_1", "chunk_7", "chunk_2", "chunk_5"]
sparse_results = ["chunk_1", "chunk_3", "chunk_9", "chunk_4", "chunk_2"]

fused = reciprocal_rank_fusion([dense_results, sparse_results])
# [("chunk_3", 0.0323), ("chunk_1", 0.0323), ("chunk_2", 0.0161), ...]
```

### RRF in Weaviate (native)

```python
results = collection.query.hybrid(
    query="electronics return window",
    fusion_type=weaviate.classes.query.HybridFusion.RELATIVE_SCORE,
    # Or use RANKED for RRF
    alpha=0.5,
    limit=10
)
```

---

## Re-ranking with Cross-encoders

After initial retrieval (dense + sparse + RRF), a cross-encoder re-ranker provides a second, more accurate pass over the candidate set.

### Why re-ranking works

The retriever (bi-encoder) encodes query and document independently — fast but approximate. The re-ranker (cross-encoder) sees both together, enabling complex cross-attention between query and document terms — much more accurate but only feasible on a small candidate set.

```
Initial retrieval (bi-encoder): top-50 candidates in ~10ms
Re-ranking (cross-encoder):     re-score top-50, return top-5 in ~100ms
LLM sees:                       only the top-5 high-quality chunks
```

### Using cross-encoders in LangChain

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# Load cross-encoder model
cross_encoder = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

# Wrap the base retriever
reranker = CrossEncoderReranker(model=cross_encoder, top_n=4)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=ensemble_retriever   # from hybrid search above
)

# This retrieves 10, re-ranks, returns top 4
docs = compression_retriever.invoke("What is the electronics return window?")
```

### Popular cross-encoder models

| Model | Size | Speed | Quality | Best for |
|---|---|---|---|---|
| `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22M params | Fastest | Good | Production default |
| `cross-encoder/ms-marco-MiniLM-L-12-v2` | 33M params | Fast | Better | Higher quality |
| `BAAI/bge-reranker-v2-m3` | 568M params | Slow | Best | Max quality |
| `cross-encoder/ms-marco-electra-base` | 110M params | Medium | Very good | Balance |

### Cohere Rerank API

```python
import cohere

co = cohere.Client("YOUR_API_KEY")

# Re-rank using Cohere's hosted model
reranked = co.rerank(
    model="rerank-english-v3.0",
    query="What is the electronics return window?",
    documents=[doc.page_content for doc in initial_results],
    top_n=4
)

# Map back to original documents
top_docs = [initial_results[r.index] for r in reranked.results]
```

---

## Maximal Marginal Relevance (MMR)

MMR addresses a problem that pure top-k similarity search has: **redundancy**. If your knowledge base has 10 very similar chunks about electronics returns, pure top-k returns all 10 — wasting context window space with near-duplicate content.

**MMR balances relevance and diversity.** It selects documents that are simultaneously relevant to the query AND different from already-selected documents.

### The formula

```
MMR(d) = λ × similarity(d, query) - (1 - λ) × max_similarity(d, already_selected)
```

Where:
- `λ` (lambda) controls the relevance-diversity trade-off:
  - `λ = 1.0` → pure similarity (same as standard top-k)
  - `λ = 0.0` → pure diversity
  - `λ = 0.5` → balanced (typical default)

### MMR in LangChain

```python
# Using MMR retrieval instead of standard similarity
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,           # number of documents to return
        "fetch_k": 20,    # initial candidate pool (fetch more, then MMR select k)
        "lambda_mult": 0.5  # diversity balance
    }
)

docs = retriever.invoke("What are the return policy conditions?")
# Returns 4 documents that are both relevant AND diverse — no near-duplicates
```

**When to use MMR:** When your corpus has high content overlap (e.g. multiple FAQ entries about the same topic, versioned documents with similar content). It prevents the LLM from receiving 4 chunks that all say essentially the same thing.

---

## Similarity Thresholds and Score Filtering

Not all retrieved chunks should be passed to the LLM. Below a certain similarity threshold, chunks are noise. Setting a minimum score filter prevents low-quality context from confusing the LLM.

```python
from langchain_community.vectorstores import Qdrant

# Retrieve with score, filter below threshold
docs_and_scores = vectorstore.similarity_search_with_score(
    query="What is the electronics return window?",
    k=10
)

SIMILARITY_THRESHOLD = 0.75
filtered_docs = [
    doc for doc, score in docs_and_scores
    if score >= SIMILARITY_THRESHOLD
]

if not filtered_docs:
    # No relevant content found — tell the LLM explicitly
    return "I don't have information about that in my knowledge base."
```

**How to set the threshold:** Run your query set through the pipeline, inspect the scores of relevant vs irrelevant chunks. Find the score where precision and recall are balanced. Typical range: 0.70–0.85 for normalised cosine similarity.

---

## Multi-vector Retrieval (ColBERT)

**ColBERT (Contextualized Late Interaction over BERT)** is a more powerful retrieval model that stores multiple vectors per document rather than one.

### How it works

- **Standard bi-encoder:** one vector per document (pooled)
- **ColBERT:** one vector *per token* in the document

At query time, each query token vector finds its most similar document token vector (MaxSim). The document score is the sum of MaxSim scores across all query tokens.

```
Query: "electronics return window"  →  3 query token vectors

Document: "Electronics have a 15-day return window..."
         →  ~10 document token vectors

Score = MaxSim("electronics", doc_tokens)
      + MaxSim("return", doc_tokens)
      + MaxSim("window", doc_tokens)
```

**Why it's better:** It handles the case where query term "return" matches document term "refund" through token-level attention, while still being much faster than a cross-encoder because document token vectors are pre-computed.

**The tradeoff:** Storage is 10–100x higher than standard bi-encoders (one vector per token instead of one per document).

### ColBERT in practice (Qdrant late interaction)

```python
# bge-m3 outputs ColBERT vectors natively
from FlagEmbedding import BGEM3FlagModel

model = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

# Get dense + sparse + colbert vectors in one call
embeddings = model.encode(
    ["Electronics have a 15-day return window..."],
    return_dense=True,
    return_sparse=True,
    return_colbert_vecs=True
)

dense_vec    = embeddings["dense_vecs"][0]      # shape: (1024,)
sparse_vec   = embeddings["lexical_weights"][0]  # dict: {token_id: weight}
colbert_vecs = embeddings["colbert_vecs"][0]     # shape: (seq_len, 1024)
```

---

## Full Retrieval Pipeline — Production Stack

Putting it all together — the complete retrieval pipeline used in high-quality production RAG:

```python
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.vectorstores import Qdrant

# --- Stage 1: Dense retriever
dense_retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 20}   # over-retrieve for re-ranking
)

# --- Stage 2: Sparse retriever
sparse_retriever = BM25Retriever.from_documents(all_chunks)
sparse_retriever.k = 20

# --- Stage 3: Hybrid fusion (RRF via EnsembleRetriever)
hybrid_retriever = EnsembleRetriever(
    retrievers=[dense_retriever, sparse_retriever],
    weights=[0.6, 0.4]
)

# --- Stage 4: Cross-encoder re-ranking
cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
reranker = CrossEncoderReranker(model=cross_encoder, top_n=5)

final_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=hybrid_retriever
)

# --- Full chain
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(
        f"[Source: {d.metadata.get('source','?')} p{d.metadata.get('page','?')}]\n{d.page_content}"
        for d in docs
    )

prompt = ChatPromptTemplate.from_template("""
Answer based ONLY on the following context.
If the answer is not in the context, say "I don't have that information."

Context:
{context}

Question: {question}
""")

chain = (
    {"context": final_retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

answer = chain.invoke("What is the electronics return window?")
```

### Latency budget for this pipeline

| Stage | Typical latency |
|---|---|
| Query embedding | 20–50ms (API) |
| Dense ANN search | 5–20ms |
| BM25 search | 1–5ms |
| RRF fusion | < 1ms |
| Cross-encoder re-rank (top-50) | 50–200ms |
| LLM generation | 500ms–3s |
| **Total** | **~600ms–3.5s** |

For sub-500ms total latency requirements: skip the cross-encoder, use MMR instead, or use a faster re-ranker (MiniLM-L-6).

---

## Interview Questions

**Q: "Explain hybrid search and why it outperforms either dense or sparse retrieval alone."**

Dense retrieval (semantic) and sparse retrieval (keyword) have complementary failure modes. Dense retrieval misses exact keyword matches — product codes, proper nouns, rare technical terms — because the embedding model averages over broad semantic context. Sparse retrieval misses paraphrases — "cancel subscription" vs "terminate my plan." Combining both with RRF fusion consistently achieves 5–15% higher NDCG on retrieval benchmarks. The EnsembleRetriever in LangChain implements this with configurable weights.

**Q: "What is RRF and why use it over score averaging for fusion?"**

Reciprocal Rank Fusion uses only rank positions (not raw scores) to combine lists: each document's score is Σ 1/(60 + rank_i). Raw scores from different retrievers are on incompatible scales — BM25 scores are unbounded floats; cosine similarities are 0–1. You can't meaningfully average them. RRF only requires knowing that document A ranked 3rd in list 1 and 1st in list 2, making it inherently scale-invariant.

**Q: "When would you add a re-ranker, and what's the latency cost?"**

Add a re-ranker when retrieval precision is the bottleneck — RAGAS context precision is below ~0.75 despite good chunking and metadata filtering. Re-ranking the top-20–50 candidates with a MiniLM cross-encoder adds ~50–100ms. Using a larger model like bge-reranker-v2-m3 adds ~150–300ms. Always measure: for many applications the accuracy gain justifies the latency. For latency-critical APIs (< 200ms total), skip the re-ranker and optimise chunking instead.

**Q: "What is MMR and when do you use it?"**

Maximal Marginal Relevance penalises documents that are too similar to already-selected documents, balancing relevance and diversity in the retrieved set. Use it when your corpus has high content overlap — multiple versions of the same policy, similar FAQ entries — where pure top-k would return near-duplicate chunks, wasting context window space. Controlled by the lambda parameter: 1.0 = pure relevance, 0.0 = pure diversity, 0.5 = balanced.

---

*End of Chapter 5. Continue to Chapter 6 — Advanced RAG Patterns.*
