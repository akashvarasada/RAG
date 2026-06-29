# Chapter 3 — Embeddings & Embedding Models

> **Course:** Building RAG Applications from Scratch  
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [The Analogy — The Galactic Map](#the-analogy)
2. [How an Embedding Model Works — Inside the Transformer](#inside-the-transformer)
3. [The Critical Rule — Same Model for Documents and Queries](#the-critical-rule)
4. [Dimensionality — What It Means and Why It Matters](#dimensionality)
5. [Matryoshka Representation Learning (MRL)](#matryoshka-representation-learning)
6. [Major Embedding Models in 2026](#major-embedding-models)
7. [Model Selection Framework](#model-selection-framework)
8. [The Embedding Pipeline — Production Code](#production-pipeline)
9. [Embedding Fine-tuning](#embedding-fine-tuning)
10. [Distance Metrics — Cosine vs Dot Product vs Euclidean](#distance-metrics)

---

## The Analogy — The Galactic Map

Imagine a galaxy of stars. Every concept in human language — every word, sentence, paragraph — occupies a unique position in this galaxy. The rule governing the galaxy: **things that appear in similar contexts cluster near each other.**

- "Dog" and "cat" are neighbouring stars — they've both appeared in millions of sentences about pets, feeding, vets, fur.
- "Dog" and "neutron star" are in completely different arms of the galaxy.
- "Myocardial infarction" and "heart attack" are the same star, essentially.

An **embedding model** is a telescope that tells you the exact *galactic coordinates* of any piece of text. Those coordinates are the embedding vector — a list of 768 or 1536 or 3072 floating-point numbers, each one a position along a different semantic dimension.

When you do retrieval in RAG, you're asking: **which stored stars are nearest to the query star?**

---

## Inside the Transformer — Five Stages from Text to Vector

### Stage 1 — Tokenisation

The input text is split into **tokens** — not words, but sub-word units (BPE or WordPiece tokenisation). This lets the model handle any word, including invented ones, by combining known sub-word pieces.

```
Input:  "Electronics return window"
Tokens: ["Elect", "ron", "ics", "▁return", "▁window"]
IDs:    [38714, 1952, 3781, 7783, 3997]
```

Each token maps to an integer index into a vocabulary of ~50,000 tokens.

---

### Stage 2 — Token Embedding Lookup (Input Layer)

Each token ID is looked up in a learned **embedding table** — a matrix of shape `(vocab_size × d_model)`. The result is a dense vector for each token.

At this stage each token has its own vector with **no awareness of neighbouring tokens**.

```python
# Conceptually:
token_vectors = embedding_table[token_ids]
# Shape: (sequence_length, d_model)  e.g. (5, 768)
```

---

### Stage 3 — Positional Encoding

The transformer has no inherent sense of order. Without positional information, "dog bites man" and "man bites dog" would produce identical representations.

**Positional encodings** are added to each token vector so the model knows each token's position in the sequence.

```python
# Classic approach (BERT):
position_aware_vectors = token_vectors + positional_encoding

# Modern approach (RoPE — Rotary Position Embedding):
# Applied inside attention layers, not added to input
# Used by BGE, E5-mistral, most 2024+ models
```

---

### Stage 4 — Transformer Layers (Contextualisation)

This is the core mechanism. The sequence passes through N stacked transformer layers. Each layer has two sub-components:

1. **Multi-head self-attention** — every token looks at every other token and updates its vector based on context. "Return" in a customer service context now attends strongly to "refund" and "window", not "go back".

2. **Feed-forward network** — per-token non-linear transformation applied independently.

After N layers, each token's vector encodes its meaning **in the context of the whole sentence**:

```
Layer 1:  "return" → slightly adjusted for position
Layer 6:  "return" → attending to "electronics" and "window"
Layer 12: "return" → fully contextualised as "send product back for refund"
```

Typical depths: 12 layers (BERT-base), 24 layers (BERT-large), up to 32+ for large embedding models.

---

### Stage 5 — Pooling → Final Vector

After all transformer layers, there is one vector *per token*. Pooling collapses this into a **single vector representing the whole input**.

Three strategies:

| Strategy | How | Best for |
|---|---|---|
| **Mean pooling** (most common) | Average all token vectors | Sentences, paragraphs — balanced |
| **[CLS] token pooling** | Use the special [CLS] token's vector, trained to represent the sequence | BERT-family models |
| **Max pooling** | Take the max value per dimension across all tokens | Capturing presence of specific features |

```python
import torch

# Mean pooling (most common in modern models)
def mean_pool(token_embeddings, attention_mask):
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / \
           torch.clamp(input_mask_expanded.sum(1), min=1e-9)

# Final step: L2 normalisation (so cosine similarity = dot product)
embeddings = torch.nn.functional.normalize(pooled_output, p=2, dim=1)
```

The output is a single vector — e.g. shape `(1536,)` — this is the embedding you store in the vector DB.

---

## The Critical Rule — Same Model for Documents and Queries

This is the most important practical rule in embedding-based RAG.

> **The query embedding and all document chunk embeddings must be produced by the same model.**

Each model learns its own coordinate system for semantic space. If you embed documents with `text-embedding-3-large` and queries with `bge-m3`, the vectors live in geometrically unrelated spaces. Cosine similarity between them is meaningless.

```python
# WRONG — garbage similarity scores
doc_emb   = openai_embed("Electronics return within 30 days")   # Model A
query_emb = cohere_embed("What is the return window?")          # Model B
score = cosine_similarity(doc_emb, query_emb)                   # meaningless!

# RIGHT — same model, same coordinate space
embedder = OpenAIEmbeddings(model="text-embedding-3-large")
doc_emb   = embedder.embed_documents(["Electronics return within 30 days"])
query_emb = embedder.embed_query("What is the return window?")
score = cosine_similarity(doc_emb, query_emb)                   # meaningful
```

**If you change your embedding model, you must re-embed your entire document corpus.** There is no way to mix embeddings from different models.

---

## Dimensionality

Each dimension in an embedding vector is a learned feature axis — an abstract direction in semantic space that the model discovered was useful for distinguishing meanings.

**More dimensions = more axes = more capacity to encode fine-grained distinctions.**

### Storage impact

| Dimensions | Storage per vector | 1 million vectors | 10 million vectors |
|---|---|---|---|
| 384 (small models) | 1.5 KB | 1.5 GB | 15 GB |
| 768 (BERT-base) | 3 KB | 3 GB | 30 GB |
| 1024 (bge-m3) | 4 KB | 4 GB | 40 GB |
| 1536 (ada-002, 3-small) | 6 KB | 6 GB | 60 GB |
| 3072 (3-large) | 12 KB | 12 GB | 120 GB |

*Assumes float32. Using int8 quantisation reduces these by 4x.*

For most enterprise RAG: **1536 dimensions hits the sweet spot** — strong accuracy with manageable storage.

---

## Matryoshka Representation Learning (MRL)

Introduced in Kusupati et al. 2022 and built into `text-embedding-3-large`. MRL trains embedding models such that **the first N dimensions are maximally informative on their own**.

This enables **lossless truncation** — you can take just the first 512 dimensions of a 3072-dim vector and still get a very capable embedding, at 6x lower storage cost.

```python
from openai import OpenAI
client = OpenAI()

# Full precision — 3072 dims, max accuracy
response = client.embeddings.create(
    input="Electronics return window",
    model="text-embedding-3-large"
)
full_vec = response.data[0].embedding   # 3072 floats

# Truncated — 512 dims, ~96% as good, 6x cheaper to store
small_vec = full_vec[:512]

# IMPORTANT: truncate both documents AND queries identically
# If docs are 512-dim, queries must also be truncated to 512-dim
```

Or use the `dimensions` parameter directly:

```python
response = client.embeddings.create(
    input="Electronics return window",
    model="text-embedding-3-large",
    dimensions=512    # API handles truncation + renormalisation
)
```

**Why it matters for production:** For a 10M-chunk knowledge base, switching from 3072 to 512 dims cuts vector storage from 120 GB to 20 GB and speeds up ANN index building significantly — with typically less than 5% accuracy loss.

---

## Major Embedding Models in 2026

### text-embedding-3-large (OpenAI)

```python
from langchain_openai import OpenAIEmbeddings

embedder = OpenAIEmbeddings(model="text-embedding-3-large")
```

| Attribute | Value |
|---|---|
| Dimensions | 3072 (MRL — can truncate) |
| MTEB score | ~64.6 |
| Cost | $0.13 / 1M tokens |
| Language | English-primary, multilingual |
| Data privacy | Sends data to OpenAI API |

**Best for:** Default choice for most enterprise RAG. Highest API accuracy, MRL support, minimal setup. Choose this unless cost or data privacy constraints force otherwise.

---

### BAAI/bge-m3 (BAAI — open source)

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cuda"},
    encode_kwargs={"normalize_embeddings": True}
)
```

| Attribute | Value |
|---|---|
| Dimensions | 1024 |
| MTEB score | ~64.3 |
| Cost | Self-hosted (free) |
| Language | 100+ languages |
| Special feature | Outputs dense + sparse + colBERT vectors simultaneously |

**Best for:** Best open-source choice in 2026. Multilingual corpora. Hybrid search pipelines — the triple output (dense + sparse + colBERT) is uniquely powerful for combining vector and keyword search. No data leaves your infrastructure.

---

### embed-english-v3.0 (Cohere)

```python
from langchain_cohere import CohereEmbeddings

embedder = CohereEmbeddings(model="embed-english-v3.0")
```

| Attribute | Value |
|---|---|
| Dimensions | 1024 |
| MTEB score | ~64.5 |
| Cost | $0.10 / 1M tokens |
| Language | English + multilingual variant available |
| Special feature | Native int8 quantisation support |

**Best for:** Cost-sensitive deployments where OpenAI pricing is a concern. Int8 quantisation cuts storage by 4x with minimal quality loss. Strong multilingual support.

---

### intfloat/e5-mistral-7b-instruct (Microsoft — open source)

```python
from langchain_community.embeddings import HuggingFaceEmbeddings

embedder = HuggingFaceEmbeddings(
    model_name="intfloat/e5-mistral-7b-instruct",
    model_kwargs={"device": "cuda"},
)
```

| Attribute | Value |
|---|---|
| Dimensions | 4096 |
| MTEB score | ~66.6 (highest) |
| Cost | Self-hosted (needs serious GPU) |
| Parameters | 7 billion |
| Language | Multilingual |

**Best for:** Mission-critical retrieval where accuracy above all else. Legal, medical, research RAG where a missed retrieval has real consequences. Not suitable for latency-sensitive applications without GPU investment.

---

## Model Selection Framework

Use this decision tree in interviews and in practice:

```
1. Does your data leave your infrastructure?
   NO  → Use bge-m3 (open source, self-hosted)
   YES → Continue

2. Is multilingual support required?
   YES → Use bge-m3 or embed-multilingual-v3.0 (Cohere)
   NO  → Continue

3. Do you need the highest possible accuracy?
   YES + GPU budget → Use e5-mistral-7b-instruct
   NO  → Continue

4. Is cost per million tokens a primary concern?
   YES → Use embed-english-v3.0 (Cohere, $0.10/1M)
   NO  → Use text-embedding-3-large (OpenAI, $0.13/1M)

5. Domain-specific? (medical, legal, code)
   Consider fine-tuning on top of bge-m3 or ada-002 base
```

**Always benchmark on your own domain data** — MTEB scores reflect general performance. A model with a lower MTEB score may outperform on your specific corpus if fine-tuned.

---

## Production Pipeline

### Complete indexing pipeline

```python
import os
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

# 1. Load — all PDFs in a directory
loader = DirectoryLoader("./docs/", glob="**/*.pdf", loader_cls=PyPDFLoader)
raw_docs = loader.load()
print(f"Loaded {len(raw_docs)} pages from {len(set(d.metadata['source'] for d in raw_docs))} files")

# 2. Chunk
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=50,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_documents(raw_docs)
print(f"Created {len(chunks)} chunks")

# 3. Embed and store
embedder = OpenAIEmbeddings(model="text-embedding-3-large")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedder,
    persist_directory="./chroma_db",
    collection_name="handbook_v4",
    collection_metadata={"hnsw:space": "cosine"}  # ensure cosine similarity
)
print(f"Indexed {len(chunks)} chunks into Chroma")
```

### Query pipeline

```python
# Load existing vectorstore
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedder,        # MUST be same model as indexing
    collection_name="handbook_v4"
)

# Similarity search with scores
query = "What is the electronics return window?"
results = vectorstore.similarity_search_with_score(query, k=4)

for doc, score in results:
    print(f"Score: {score:.3f} | {doc.metadata['source']} p{doc.metadata.get('page','?')}")
    print(f"  {doc.page_content[:120]}...")
    print()

# Output:
# Score: 0.921 | handbook.pdf p23
#   Electronics have a 15-day return window. Items must be unused...
# Score: 0.847 | handbook.pdf p22
#   Customers may return items within 30 days of purchase...
```

### Batching large corpora efficiently

```python
# For large corpora (>10k chunks), batch embedding calls to avoid rate limits
from langchain_openai import OpenAIEmbeddings

embedder = OpenAIEmbeddings(
    model="text-embedding-3-large",
    chunk_size=1000,    # batch size for API calls (default=1000)
    max_retries=3,      # retry on rate limit errors
)

# LangChain handles batching automatically in from_documents()
vectorstore = Chroma.from_documents(
    documents=chunks,   # can be 100k+ chunks
    embedding=embedder, # batched automatically
    persist_directory="./chroma_db"
)
```

---

## Embedding Fine-tuning

Out-of-the-box models are trained on general web text. For highly specialised domains, fine-tuning teaches the model domain-specific semantic relationships.

### When to fine-tune

- Your domain has significant proprietary vocabulary (internal product names, medical codes, legal terms, internal jargon)
- RAGAS context recall is below ~0.70 despite good chunking
- You have or can generate labelled (query, relevant_chunk, irrelevant_chunk) triplets
- Quality gains justify the cost (compute + data labelling)

### Fine-tuning with sentence-transformers

```python
from sentence_transformers import SentenceTransformer, losses, InputExample
from torch.utils.data import DataLoader

# Training data: (anchor, positive, negative) triplets
# Positive = relevant chunk; Negative = irrelevant chunk
train_examples = [
    InputExample(texts=[
        "What is the MI treatment protocol?",                    # anchor (query)
        "Myocardial infarction requires immediate aspirin and PCI...",  # positive
        "The employee vacation policy allows 15 days per year...",      # negative
    ]),
    # ... thousands more triplets
]

# Load base model
model = SentenceTransformer("BAAI/bge-large-en-v1.5")

# Multiple Negatives Ranking Loss — state of the art for retrieval fine-tuning
train_loss = losses.MultipleNegativesRankingLoss(model)

dataloader = DataLoader(train_examples, batch_size=16, shuffle=True)

model.fit(
    train_objectives=[(dataloader, train_loss)],
    epochs=3,
    warmup_steps=100,
    output_path="./fine_tuned_domain_embedder",
    show_progress_bar=True
)
```

### Generating training data synthetically

When labelled data is scarce, use an LLM to generate synthetic query-document pairs:

```python
from openai import OpenAI
client = OpenAI()

def generate_queries_for_chunk(chunk_text: str, n: int = 5) -> list[str]:
    """Generate n synthetic queries that this chunk would answer."""
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{
            "role": "user",
            "content": f"""Generate {n} diverse questions that the following passage answers.
Return only the questions, one per line.

Passage:
{chunk_text}"""
        }]
    )
    return response.choices[0].message.content.strip().split('\n')

# For each chunk, generate synthetic queries → (query, chunk) positive pairs
# Use random other chunks as negatives
```

---

## Distance Metrics

### Cosine Similarity (default for RAG)

Measures the **angle** between two vectors, ignoring magnitude.

```
cosine_similarity(A, B) = (A · B) / (||A|| × ||B||)
```

Range: -1 (opposite) to +1 (identical direction). In RAG: 0 to 1 (embeddings are non-negative after normalisation).

**Why cosine for RAG:** Magnitude correlates with document length, not relevance. A short chunk and a long chunk about the same topic should be equally retrievable. Cosine similarity ignores length, measuring only directional similarity.

### Dot Product

When vectors are **L2-normalised** (magnitude = 1), dot product equals cosine similarity:

```
A · B = cosine_similarity(A, B)   when ||A|| = ||B|| = 1
```

Most production embedding models normalise their outputs. When normalised, dot product is preferred because it's faster (no division required) and SIMD-optimised in vector databases.

### Euclidean Distance (L2)

Measures straight-line distance between vector endpoints. **Do not use for RAG** — it's fooled by magnitude. A long document about dogs and a short sentence about dogs have large Euclidean distance despite identical semantic direction.

### Summary

| Metric | Formula | Normalised vectors | Use in RAG |
|---|---|---|---|
| Cosine similarity | (A·B)/(‖A‖‖B‖) | = dot product | Default — magnitude-invariant |
| Dot product | A·B | = cosine | Preferred when vectors are normalised |
| Euclidean (L2) | √Σ(Aᵢ−Bᵢ)² | ≠ cosine | Avoid — length-biased |

```python
import numpy as np

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    return np.dot(a, b)  # assumes unit vectors

# Verify: for normalised vectors, these are identical
a_norm = a / np.linalg.norm(a)
b_norm = b / np.linalg.norm(b)
assert abs(cosine_similarity(a_norm, b_norm) - dot_product(a_norm, b_norm)) < 1e-6
```

---

*End of Chapter 3. Continue to Chapter 4 — Vector Databases (HNSW, FAISS, Pinecone, Weaviate, Chroma, Qdrant).*
