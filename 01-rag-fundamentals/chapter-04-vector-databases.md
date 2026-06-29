# Chapter 4 — Vector Databases

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [What is a Vector Database?](#what-is-a-vector-database)
2. [How ANN Search Works — HNSW](#how-ann-search-works)
3. [IVF — Inverted File Index](#ivf)
4. [HNSW vs IVF — When to Use Which](#hnsw-vs-ivf)
5. [Major Vector Databases Compared](#major-vector-databases)
6. [FAISS — In-process Library](#faiss)
7. [Chroma — Local-first Dev DB](#chroma)
8. [Pinecone — Managed Cloud](#pinecone)
9. [Weaviate — Hybrid Search Native](#weaviate)
10. [Qdrant — Production Open Source](#qdrant)
11. [Metadata Filtering Deep Dive](#metadata-filtering)
12. [Indexing Strategies and Tradeoffs](#indexing-strategies)
13. [Quantization for Storage Reduction](#quantization-for-storage-reduction)
14. [Production Considerations](#production-considerations)

---

## What is a Vector Database?

A vector database is a specialised data store designed to store, index, and query high-dimensional vectors efficiently by **similarity** — finding the vectors nearest to a query vector — rather than by exact match.

**Why not just use PostgreSQL with a vector column?**

A naive exact nearest-neighbour search over 10 million 1536-dimensional vectors requires computing the dot product between the query and every stored vector — roughly 10M × 1536 multiplications per query. At even 1ns per operation, that's ~15 seconds per query. Useless for production.

Vector databases solve this with **Approximate Nearest Neighbor (ANN)** indexing algorithms that trade a small accuracy loss for orders-of-magnitude faster search. They find the *approximate* top-k neighbours in milliseconds.

**Analogy:** Finding the nearest coffee shop. Exact search = measuring your distance to every coffee shop in the city. ANN = looking at a pre-built neighbourhood map that groups nearby shops into zones. You check your zone first, then adjacent zones. You might miss a shop that's technically 2 metres closer but on the other side of a zone boundary — but you find a great result in 10ms.

---

## How ANN Search Works — HNSW

**Hierarchical Navigable Small World (HNSW)** is the dominant ANN algorithm in production vector databases (used by Qdrant, Weaviate, Chroma, pgvector, and others).

### The core insight

HNSW builds a layered graph of vectors. Each layer is a "small world network" — every node can reach every other node in a small number of hops. The top layer has few nodes (long-range connections), lower layers have more nodes (shorter-range connections). Search starts at the top (coarse, fast) and zooms in downward.

```
Layer 2 (sparse):   A ——————————————————— E
                         \             /
Layer 1 (medium):   A —— B —— C —— D —— E
                    |    |    |    |    |
Layer 0 (dense):    A-a-b B-c-d C-e-f D-g-h E-i-j
                    ^all vectors live here^
```

### Search algorithm

1. Enter the graph at a random node in the top layer
2. Greedily move to the neighbour nearest to the query vector
3. When no neighbour is closer, descend one layer and repeat
4. At layer 0, return the k nearest vectors found

### Key HNSW parameters

```python
# When creating a Qdrant collection:
from qdrant_client.models import HnswConfigDiff

hnsw_config = HnswConfigDiff(
    m=16,           # Number of bidirectional links per node.
                    # Higher M = better recall, more RAM, slower index build.
                    # Range: 4–64. Default 16 is good for most cases.

    ef_construct=100,  # Size of the candidate set during index build.
                       # Higher = better quality index, much slower build.
                       # Range: 50–500. 100 is a safe default.

    ef=128,         # Size of the candidate set during search (ef_search).
                    # Higher = better recall, slower queries.
                    # Tune this at query time — increase until recall plateaus.
)
```

**The key tradeoff:** Higher `m` and `ef_construct` → better recall at query time → more RAM and slower index build. Tune based on your recall requirements.

---

## IVF — Inverted File Index

**IVF (Inverted File Index)** is the older ANN algorithm used by FAISS and some other libraries. It's simpler and more memory-efficient than HNSW for very large corpora.

### How it works

1. **Training phase:** Cluster all vectors using k-means into `nlist` clusters (e.g. 1000 clusters). Each cluster has a centroid.
2. **Index phase:** For each vector, store it under its nearest centroid's bucket.
3. **Search phase:** Embed the query → find the `nprobe` nearest centroids → search only the vectors in those `nprobe` buckets → return top-k.

```python
import faiss

d = 1536          # vector dimension
nlist = 1000      # number of clusters

quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFFlat(quantizer, d, nlist)

# Must train on a representative sample before indexing
index.train(training_vectors)    # needs ~39 × nlist vectors minimum
index.add(all_vectors)

index.nprobe = 10   # search 10 clusters at query time (tradeoff: recall vs speed)
D, I = index.search(query_vector, k=5)
```

### IVF variants

- `IndexIVFFlat` — exact distances within each searched cluster
- `IndexIVFPQ` — Product Quantisation compression (4–16x storage reduction, slight accuracy loss)
- `IndexIVFSQ` — Scalar Quantisation (int8, 4x reduction)

---

## HNSW vs IVF — When to Use Which

| | HNSW | IVF |
|---|---|---|
| Recall quality | Higher at same speed | Slightly lower |
| RAM usage | High (graph stored in RAM) | Lower (can use disk) |
| Index build time | Slower | Faster |
| Requires training data | No | Yes (k-means on sample) |
| Supports updates | Yes (add vectors any time) | Retraining needed for big updates |
| Best corpus size | 1M–100M vectors | 10M–1B+ vectors (with PQ compression) |
| Used by | Qdrant, Weaviate, pgvector | FAISS, some large-scale systems |

**Rule of thumb:** Use HNSW for most RAG applications (up to ~50M vectors). Use IVF+PQ when you need to scale to hundreds of millions of vectors with constrained RAM.

---

## Major Vector Databases Compared

| Database | Type | Best for | Hybrid search | Managed cloud |
|---|---|---|---|---|
| FAISS | Library (in-process) | Prototyping, research | No | No |
| Chroma | Embedded / server | Local dev, small-medium | Basic | No |
| Pinecone | Managed SaaS | Quick production, no infra | Yes (sparse+dense) | Yes only |
| Weaviate | Open source + cloud | Hybrid search, knowledge graphs | Excellent (native BM25) | Yes |
| Qdrant | Open source + cloud | Production, filtering, efficiency | Yes | Yes |
| pgvector | PostgreSQL extension | Existing Postgres stack | Via pg_trgm | Via RDS etc. |
| Milvus | Open source | Massive scale (billions) | Yes | Yes (Zilliz) |

---

## FAISS

**Facebook AI Similarity Search** — a C++ library with Python bindings. Not a database — it has no persistence, no metadata storage, no server. Pure ANN index in memory.

```python
import faiss
import numpy as np

d = 1536
index = faiss.IndexHNSWFlat(d, 32)   # HNSW with M=32
index.hnsw.efConstruction = 128

# Add vectors
vectors = np.random.randn(10000, d).astype('float32')
faiss.normalize_L2(vectors)           # L2-normalise for cosine similarity
index.add(vectors)

# Search
query = np.random.randn(1, d).astype('float32')
faiss.normalize_L2(query)
index.hnsw.efSearch = 64
D, I = index.search(query, k=5)      # D=distances, I=indices

# Persist
faiss.write_index(index, "my_index.faiss")
index = faiss.read_index("my_index.faiss")
```

**When to use:** Prototyping, academic research, embedding inside a larger application when you manage metadata separately. Not suitable for production RAG without wrapping it with your own metadata store and API layer.

---

## Chroma

**Chroma** is the go-to vector database for development and small-to-medium production RAG. It runs embedded in-process (no server needed) or as a standalone server.

```python
import chromadb
from chromadb.config import Settings

# Embedded mode (simplest — no server)
client = chromadb.PersistentClient(path="./chroma_db")

# Or server mode
client = chromadb.HttpClient(host="localhost", port=8000)

# Create collection
collection = client.get_or_create_collection(
    name="handbook_v4",
    metadata={"hnsw:space": "cosine"}    # use cosine similarity
)

# Add documents (Chroma handles embedding if you pass an embedding function)
collection.add(
    documents=["Electronics have a 15-day return window...",
               "Items must be unused and in original packaging..."],
    metadatas=[{"section": "returns", "page": 23},
               {"section": "returns", "page": 22}],
    ids=["chunk_1", "chunk_2"]
)

# Query
results = collection.query(
    query_texts=["What is the electronics return window?"],
    n_results=4,
    where={"section": "returns"},        # metadata filter
    include=["documents", "metadatas", "distances"]
)
```

**With LangChain:**
```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

vectorstore = Chroma(
    collection_name="handbook_v4",
    embedding_function=OpenAIEmbeddings(model="text-embedding-3-large"),
    persist_directory="./chroma_db"
)

# Retriever with filtering
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 5, "filter": {"section": "returns"}}
)
```

**Limitations:** Not designed for hundreds of millions of vectors. Filtering performance degrades on very large collections (pre-filter is brute force). For production at scale, migrate to Qdrant or Weaviate.

---

## Pinecone

**Pinecone** is the leading fully-managed vector database. You provision an index via API, push vectors, and query — no infrastructure to manage.

```python
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="YOUR_API_KEY")

# Create index
pc.create_index(
    name="handbook-prod",
    dimension=1536,
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)

index = pc.Index("handbook-prod")

# Upsert vectors with metadata
index.upsert(vectors=[
    {
        "id": "chunk_001",
        "values": [0.023, -0.041, ...],    # 1536 floats
        "metadata": {
            "text": "Electronics have a 15-day return window...",
            "source": "handbook_v4.pdf",
            "section": "returns",
            "page": 23
        }
    }
])

# Query with metadata filtering
results = index.query(
    vector=[0.019, -0.038, ...],
    top_k=5,
    filter={"section": {"$eq": "returns"}},    # Pinecone filter syntax
    include_metadata=True
)
```

**Hybrid search (dense + sparse):**
```python
from pinecone_text.sparse import BM25Encoder

bm25 = BM25Encoder()
bm25.fit(corpus_texts)

# Upsert with both dense and sparse vectors
index.upsert(vectors=[{
    "id": "chunk_001",
    "values": dense_vector,           # from embedding model
    "sparse_values": bm25.encode_documents(["Electronics..."]),
}])

# Hybrid query
results = index.query(
    vector=dense_query,
    sparse_vector=bm25.encode_queries(["return policy electronics"]),
    top_k=5,
    alpha=0.5    # 0=pure sparse (BM25), 1=pure dense (semantic)
)
```

**Best for:** Teams that want zero infrastructure overhead and are happy with a managed SaaS. More expensive than self-hosted at scale but saves significant engineering time.

---

## Weaviate

**Weaviate** has the most powerful native hybrid search of any vector database — BM25 and vector search are first-class citizens, combined with a GraphQL query interface and a schema system with object relationships.

```python
import weaviate
from weaviate.classes.config import Configure, Property, DataType

client = weaviate.connect_to_local()

# Define schema
client.collections.create(
    "HandbookChunk",
    vectorizer_config=Configure.Vectorizer.text2vec_openai(
        model="text-embedding-3-large"
    ),
    properties=[
        Property(name="content",  data_type=DataType.TEXT),
        Property(name="section",  data_type=DataType.TEXT),
        Property(name="page",     data_type=DataType.INT),
        Property(name="source",   data_type=DataType.TEXT),
    ]
)

collection = client.collections.get("HandbookChunk")

# Insert
collection.data.insert({
    "content": "Electronics have a 15-day return window...",
    "section": "returns",
    "page": 23,
    "source": "handbook_v4.pdf"
})

# Pure vector search
results = collection.query.near_text(
    query="What is the electronics return policy?",
    limit=5,
    filters=weaviate.classes.query.Filter.by_property("section").equal("returns")
)

# Hybrid search (BM25 + vector, combined with RRF fusion)
results = collection.query.hybrid(
    query="electronics return window",
    alpha=0.5,     # 0=BM25, 1=vector
    limit=5
)
```

**Best for:** Applications requiring hybrid search out of the box, graph-like relationships between documents, or multi-modal (text + image) retrieval. Native BM25 eliminates the need for a separate Elasticsearch instance.

---

## Qdrant

**Qdrant** is the recommended open-source choice for production RAG in 2026. Written in Rust, it offers excellent performance, rich filtering, payload indexing, and a clean REST/gRPC API.

```python
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue
)

client = QdrantClient(host="localhost", port=6333)

# Create collection
client.create_collection(
    collection_name="handbook",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
)

# Create payload index for fast metadata filtering
client.create_payload_index(
    collection_name="handbook",
    field_name="section",
    field_schema="keyword"
)

# Upsert points
client.upsert(
    collection_name="handbook",
    points=[
        PointStruct(
            id=1,
            vector=[0.023, -0.041, ...],
            payload={
                "text":    "Electronics have a 15-day return window...",
                "section": "returns",
                "page":    23,
                "source":  "handbook_v4.pdf"
            }
        )
    ]
)

# Search with filtering
results = client.search(
    collection_name="handbook",
    query_vector=[0.019, -0.038, ...],
    query_filter=Filter(
        must=[FieldCondition(key="section", match=MatchValue(value="returns"))]
    ),
    limit=5,
    with_payload=True
)
```

**With LangChain:**
```python
from langchain_community.vectorstores import Qdrant
from qdrant_client import QdrantClient

client = QdrantClient(host="localhost", port=6333)

vectorstore = Qdrant(
    client=client,
    collection_name="handbook",
    embeddings=OpenAIEmbeddings(model="text-embedding-3-large")
)

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 5,
        "filter": Filter(must=[FieldCondition(key="section", match=MatchValue(value="returns"))])
    }
)
```

**Best for:** Production RAG systems requiring rich filtering, excellent performance, open-source control, and horizontal scaling.

---

## Metadata Filtering Deep Dive

Metadata filtering is one of the most impactful production techniques in RAG. It restricts the ANN search to only the relevant subset of your corpus before computing vector similarities.

### Pre-filtering vs Post-filtering

**Pre-filtering:** Filter first, then search within the filtered set. Implemented by building a payload index (inverted index on metadata fields). More accurate — the ANN search only sees relevant candidates. Qdrant and Weaviate do this natively.

**Post-filtering:** Run ANN search first, then filter the results. Faster index construction but may return fewer than k results if many top-k results are filtered out. Avoid for high-selectivity filters.

```python
# Qdrant pre-filtering (recommended)
# First build a payload index on the field:
client.create_payload_index("handbook", field_name="department", field_schema="keyword")
client.create_payload_index("handbook", field_name="last_updated", field_schema="datetime")

# Query: ANN runs only within the filtered subset
results = client.search(
    collection_name="handbook",
    query_vector=query_vec,
    query_filter=Filter(
        must=[
            FieldCondition(key="department", match=MatchValue(value="HR")),
        ],
        should=[
            FieldCondition(key="doc_version", match=MatchValue(value="v4")),
            FieldCondition(key="doc_version", match=MatchValue(value="v5")),
        ]
    ),
    limit=5
)
```

### Useful metadata fields to store

```python
chunk_metadata = {
    # Source identification
    "source":        "employee_handbook_v4.pdf",
    "doc_id":        "handbook_v4",
    "doc_version":   "v4.2",
    "chunk_id":      "handbook_v4_p23_c3",

    # Document structure
    "page":          23,
    "section":       "Refund Policy",
    "subsection":    "Electronics",

    # Business context
    "department":    "Customer Service",
    "audience":      "all_staff",
    "language":      "en",
    "region":        "US",

    # Freshness
    "created_at":    "2025-11-01",
    "last_updated":  "2026-01-15",
    "expires_at":    "2027-01-01",

    # Content properties
    "content_type":  "policy",     # policy, faq, procedure, reference
    "word_count":    142,
}
```

---

## Indexing Strategies and Tradeoffs

### Batch vs streaming indexing

**Batch:** Collect documents, chunk all, embed all, upsert all. Efficient — embedding API calls are batched. Suitable for initial corpus load and periodic refreshes.

```python
# Batch indexing with progress tracking
from tqdm import tqdm

BATCH_SIZE = 100
for i in tqdm(range(0, len(chunks), BATCH_SIZE)):
    batch = chunks[i:i + BATCH_SIZE]
    texts = [c.page_content for c in batch]
    metas = [c.metadata for c in batch]
    ids   = [c.metadata["chunk_id"] for c in batch]

    vecs = embedder.embed_documents(texts)   # single batched API call

    client.upsert(collection_name="handbook", points=[
        PointStruct(id=ids[j], vector=vecs[j], payload=metas[j])
        for j in range(len(batch))
    ])
```

**Streaming:** Index documents as they arrive. Necessary for real-time knowledge bases (support tickets, live documents). Requires a queue (Kafka, SQS) and worker processes.

### Incremental updates

```python
# Delete old version, insert new version
def update_document(doc_id: str, new_chunks: list):
    # Delete all existing chunks for this document
    client.delete(
        collection_name="handbook",
        points_selector=Filter(
            must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
        )
    )
    # Insert new chunks
    client.upsert(collection_name="handbook", points=new_chunks)
```

---

## Quantization for Storage Reduction

Quantization is the technique of representing high-precision floating-point vectors with smaller, lower-precision numbers — trading a small amount of accuracy for **massive** reductions in storage and RAM. For RAG at scale, it is often the single biggest cost lever you have.

### Why quantization matters

A 1536-dimensional vector stored as `float32` takes **6.1 KB** per vector. At 10M vectors that's **~60 GB of RAM** — before the HNSW graph overhead. Cloud instances with 64+ GB RAM are expensive; quantization shrinks the footprint enough to fit on commodity hardware.

| Representation | Bits/dim | Bytes for 1536-d vector | 10M vectors footprint |
|---|---|---|---|
| `float32` (raw) | 32 | 6,144 B | ~61 GB |
| `float16` | 16 | 3,072 B | ~31 GB |
| `int8` (scalar quant) | 8 | 1,536 B | ~15 GB |
| Product Quantization (PQ-64) | ~4 | 64 B | ~640 MB |
| Binary | 1 | 192 B | ~1.9 GB |

### The three main flavours

**1. Scalar Quantization (SQ)** — Map each `float32` dimension to an `int8` in `[-128, 127]` using min/max (or quantile) bounds learned from a sample. 4x storage reduction, ~1% recall loss, no training of complex structures required. The safe default for most production RAG systems.

```python
from qdrant_client.models import (
    ScalarQuantization, ScalarQuantizationConfig, ScalarType,
    VectorParams, Distance,
)

client.create_collection(
    collection_name="handbook_sq",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    quantization_config=ScalarQuantization(
        scalar=ScalarQuantizationConfig(
            type=ScalarType.INT8,
            quantile=0.99,        # clip top/bottom 1% to handle outliers
            always_ram=True,      # keep quantised vectors in RAM, originals on disk
        )
    ),
)
```

**2. Product Quantization (PQ)** — Split each vector into `m` sub-vectors (e.g. 1536-d → 64 sub-vectors of 24 dims). Run k-means on each sub-vector space to get 256 centroids (8 bits). Each original vector becomes `m` bytes — a 1536-d vector compresses to **64 bytes (96x reduction)**. Recall drops more (3–8%) but the storage savings are enormous. Used by FAISS at billion-scale.

```python
import faiss

d = 1536
m = 64            # number of sub-quantisers (must divide d)
nbits = 8         # bits per code → 256 centroids per sub-space

# IVFPQ: IVF clustering + PQ compression
quantizer = faiss.IndexFlatL2(d)
index = faiss.IndexIVFPQ(quantizer, d, nlist=1000, M=m, nbits=nbits)

index.train(training_vectors)     # learns IVF centroids + PQ codebooks
index.add(all_vectors)
index.nprobe = 16
```

**3. Binary Quantization (BQ)** — Map each dimension to 1 bit: positive → 1, negative → 0. 32x reduction. Distance becomes Hamming distance (XOR + popcount) — extremely fast on modern CPUs (AVX-512). Recall drops noticeably (5–10%) on its own but works **brilliantly when combined with rescoring** (see below). Best suited to high-dimensional models trained with binarisation in mind (e.g. recent Cohere and OpenAI embeddings).

```python
from qdrant_client.models import BinaryQuantization, BinaryQuantizationConfig

client.create_collection(
    collection_name="handbook_bq",
    vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    quantization_config=BinaryQuantization(
        binary=BinaryQuantizationConfig(always_ram=True)
    ),
)
```

### The rescoring trick — recover accuracy almost for free

The killer pattern: **search with quantised vectors, rescore the top candidates with originals.**

1. ANN search over quantised vectors → retrieve `oversampling × k` candidates (e.g. 3× more than you need). Fast and cheap.
2. Fetch the original `float32` vectors for *only* those candidates from disk.
3. Recompute exact distances → re-rank → return top `k`.

This recovers most of the recall lost to quantization while keeping the index small enough to fit in RAM. With binary quantization + 4x oversampling, recall@10 typically reaches **98–99% of the unquantised baseline**.

```python
from qdrant_client.models import SearchParams, QuantizationSearchParams

results = client.search(
    collection_name="handbook_bq",
    query_vector=query_vec,
    limit=10,
    search_params=SearchParams(
        quantization=QuantizationSearchParams(
            ignore=False,
            rescore=True,         # fetch originals for top candidates and re-rank
            oversampling=4.0,     # search 40 candidates, return best 10
        )
    ),
)
```

### Choosing a quantization strategy

| Corpus size | Recommended | Why |
|---|---|---|
| < 1M vectors | None (or SQ) | Storage isn't a constraint yet |
| 1M – 50M vectors | Scalar (int8) + rescore | Best simplicity-to-savings ratio |
| 50M – 500M | Binary + rescore, or PQ | RAM becomes the dominant cost |
| 500M+ | PQ (IVFPQ) | Only way to fit billions of vectors |

### Practical pitfalls

- **Train on representative data.** Scalar and product quantization learn parameters from a sample. If the sample doesn't match your true distribution (e.g. you trained on English text but production includes code), quantization error spikes.
- **Always benchmark recall.** Quantization changes the index — re-run your eval harness (Chapter 9) on a labelled query set before flipping it on in production. A 2% recall drop can quietly tank answer quality.
- **Store originals.** Keep the unquantised `float32` vectors on disk (Qdrant's `always_ram=False` for originals does this automatically). You need them for rescoring and for re-quantising if you change parameters later.
- **Don't quantize twice.** If your embedding model already outputs `int8` or binary vectors (some MRL-trained models do), additional quantization at the database layer is wasted and harmful.
- **Outliers wreck SQ.** A few dimensions with extreme values stretch the int8 range and crush precision on normal dimensions. Use `quantile=0.99` rather than `quantile=1.0` to clip them.

### Combining with HNSW

Quantization is orthogonal to the ANN index — you can layer it on top of HNSW or IVF. In Qdrant, HNSW + scalar quantization is the most common production setup: the graph still navigates quickly, each vector comparison is 4x faster (int8 SIMD vs float32), and the whole index fits in a fraction of the RAM.

---

## Production Considerations

### Choosing the right distance metric

Always configure your collection's distance metric to match your embedding model's output:

- Normalised vectors (most modern models) → `COSINE` or `DOT` (equivalent, dot is faster)
- Un-normalised vectors → `COSINE` (normalises automatically)
- Never use `EUCLID` for semantic search

### Capacity planning

| Corpus size | Recommended DB | Architecture | Est. RAM needed |
|---|---|---|---|
| < 100K chunks | Chroma (embedded) | Single process | < 1 GB |
| 100K – 5M chunks | Qdrant or Weaviate | Single node | 4–32 GB |
| 5M – 50M chunks | Qdrant cluster or Pinecone | 3-node cluster | 64–256 GB |
| 50M+ chunks | Milvus or Qdrant distributed | Distributed | Custom |

### Monitoring

Key metrics to track in production:
- **Query latency p50/p95/p99** — alert if p99 > 500ms
- **Index size** — track growth to plan capacity
- **Recall@k** — run periodic ground-truth evaluation
- **Cache hit rate** — if using semantic caching (Chapter 10)

---

## Interview Questions

**Q: "What is HNSW and why is it used in vector databases?"**

HNSW builds a hierarchical graph of vectors across multiple layers. Search starts at the top layer (sparse, long-range connections) and greedily navigates toward the query vector, descending layers until reaching the dense base layer. It finds approximate nearest neighbours in O(log n) time with configurable recall. Used because it offers the best recall-vs-speed tradeoff of any ANN algorithm for in-memory indices.

**Q: "How does metadata filtering work in a vector database, and why does it matter for RAG?"**

Pre-filtering builds an inverted index (payload index) on metadata fields. When a query arrives, the database restricts the ANN search space to only vectors matching the filter before computing similarities. This prevents false positive retrievals — without filtering, a query about HR refund policies might return chunks from finance or legal documents that happen to be semantically similar. Always build payload indexes on frequently filtered fields.

**Q: "How would you choose between Pinecone, Weaviate, and Qdrant?"**

Pinecone: no infra to manage, fastest to production, most expensive at scale. Use when engineering bandwidth is limited. Weaviate: best native hybrid search (BM25 + vector), schema and graph relationships, good for knowledge bases where keyword precision matters alongside semantic search. Qdrant: best open-source performance, richest filtering, Rust-based efficiency, runs anywhere. Use for production systems requiring control, cost efficiency, and strong filtering.

**Q: "What is the difference between pre-filtering and post-filtering in vector search?"**

Pre-filtering: build a payload index → filter the corpus → run ANN within the filtered subset → always returns k results from the relevant set. Post-filtering: run ANN on full corpus → filter results afterward → may return fewer than k valid results if many top-k vectors are filtered out. Pre-filtering is more accurate and should be the default. Post-filtering is used when the filter is very permissive (touches >50% of the corpus) and index size makes pre-filtering expensive.

---

*End of Chapter 4. Continue to Chapter 5 — Retrieval Techniques.*
