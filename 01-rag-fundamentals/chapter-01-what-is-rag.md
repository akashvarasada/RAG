# Chapter 1 — What is RAG? Foundations, Terminology & Architecture

> **Course:** Building RAG Applications from Scratch  
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [The Core Problem — Why LLMs Alone Aren't Enough](#the-core-problem)
2. [What RAG Is](#what-rag-is)
3. [The Two Phases of RAG](#the-two-phases-of-rag)
4. [Key Terminology](#key-terminology)
5. [The RAG Pipeline — End to End](#the-rag-pipeline)
6. [RAG vs Fine-tuning](#rag-vs-fine-tuning)
7. [Naive RAG vs Advanced RAG vs Modular RAG](#generations-of-rag)
8. [Faithfulness vs Answer Relevancy](#faithfulness-vs-answer-relevancy)

---

## The Core Problem — Why LLMs Alone Aren't Enough

Large Language Models have three fundamental limitations that make them unreliable for real business applications:

### 1. Frozen Knowledge (Knowledge Cutoff)
LLMs are trained on data up to a certain date and then frozen. Any information created after that date — your company's internal wiki, a new product launch, a policy update from yesterday — simply does not exist inside the model. The model may confidently answer about the old state of affairs, having no awareness that things changed.

**Analogy:** A brilliant doctor who graduated in 2023 and has read no medical journals since. They don't know about a drug approved in 2024 — but might confidently describe a similar older drug instead.

### 2. Hallucination
LLMs are trained to produce fluent, *probable* text — not necessarily *true* text. When they don't know something, they don't say "I don't know." They generate a plausible-sounding answer. This is called hallucination.

**Example:** Ask an LLM "What is our SLA for enterprise customers?" with no context. It will fabricate a plausible-sounding SLA from its training on generic business documents. It will be wrong and sound right.

### 3. No Source Attribution
A raw LLM response is a black box. You cannot audit which document produced which claim. For legal, medical, or enterprise use cases this is a compliance blocker — you need to know *where* the answer came from.

---

## What RAG Is

**Retrieval-Augmented Generation (RAG)** is an architectural pattern — not a model, not a library — that enhances LLM outputs by:

1. **Retrieving** relevant external documents at query time
2. **Augmenting** the LLM's prompt with that retrieved context
3. **Generating** an answer grounded in the retrieved documents

> First introduced in Lewis et al. 2020 (Facebook AI Research). Now the dominant pattern for enterprise LLM applications requiring factual accuracy, up-to-date knowledge, and source attribution.

**Analogy:** RAG is the difference between a lawyer working from memory and a lawyer who, before answering your question, walks into their firm's library, pulls the three most relevant case files, reads them, and then answers based on what they just read.

### How RAG solves the three problems

| Problem | RAG Fix |
|---|---|
| Frozen knowledge | Retrieves fresh documents at query time; knowledge base lives outside the model and updates in real-time |
| Hallucination | System prompt instructs: "Answer ONLY from the provided context. If the answer is not in the context, say so." |
| No source attribution | System knows exactly which chunks were retrieved; appends source metadata (document name, page, URL) to the answer |

---

## The Two Phases of RAG

Every RAG system has two distinct phases. Confusing them is a common interview mistake.

### Phase 1 — Indexing (Offline)

Happens once (or on a schedule). Prepares your knowledge base for retrieval.

```
Raw Documents → Chunker → Embedding Model → Vector Database
```

Steps:
1. **Load** documents (PDFs, HTML, databases, APIs)
2. **Chunk** — split into small, manageable passages
3. **Embed** — convert each chunk into a vector using an embedding model
4. **Store** — save vectors (plus original text and metadata) into a vector database

### Phase 2 — Querying (Online)

Happens on every user request, in real time.

```
User Query → Embed Query → Vector Search → Retrieved Chunks → Augmented Prompt → LLM → Answer
```

Steps:
1. **Embed the query** using the *same* embedding model used during indexing
2. **Similarity search** — find the top-k most similar chunk vectors in the vector DB
3. **Augment** — insert retrieved chunks into the LLM prompt as context
4. **Generate** — LLM synthesises an answer grounded in the context
5. **Return** — answer with source citations

---

## Key Terminology

### Chunk
A small, manageable piece of a larger document — a paragraph or a few sentences.

**Analogy:** A library book is too big to hand someone during a conversation. You photocopy the relevant two pages. That photocopy is a chunk.

**Technical details:**
- Has text content, a source reference (`doc_id`, page number), and metadata (author, date, section title)
- Typical sizes: 256–1024 tokens
- Overlap (e.g. 50 tokens) added between chunks so context isn't lost at boundaries

---

### Embedding
A vector (list of floating-point numbers) that encodes the semantic meaning of a piece of text in a high-dimensional space. Similar meanings → nearby vectors.

**Analogy:** A huge map where every sentence in the world has a location. "Dogs bark" and "Canines make noise" are plotted almost at the same spot. "Stock market crashed" is miles away.

**Technical details:**
- Produced by a transformer-based neural encoder model (e.g. `text-embedding-3-large`, `bge-m3`)
- Common dimensions: 768, 1024, 1536, 3072
- Distance between vectors (cosine similarity, dot product) measures semantic similarity

---

### Vector Database
A specialised database optimised to store, index, and search vectors by similarity — not exact match.

**Analogy:** A normal database finds the exact record with `WHERE id = 42`. A vector DB finds the 10 most similar items — like a GPS "find things near this location" search.

**Technical details:**
- Uses Approximate Nearest Neighbor (ANN) algorithms: HNSW (Hierarchical Navigable Small World) or IVF (Inverted File Index)
- Searches millions of vectors in milliseconds
- Popular options: Pinecone, Weaviate, Qdrant, Chroma, FAISS (library, not a full DB)

---

### Retriever
The component that takes a query and returns the top-k most relevant chunks from the vector DB.

**Analogy:** Your research assistant. You say "find me documents about quarterly revenue in Southeast Asia" and they come back with the top 5 most relevant pages.

**Technical details:**
- Embeds the query using the same model used to embed the documents (mismatch breaks retrieval)
- Computes cosine similarity between the query vector and all stored vectors
- Returns the top-k chunks (typically k=3 to 10)

---

### Context Window / Prompt Augmentation
The retrieved chunks are inserted into the LLM's prompt as additional context before the user's question.

**Analogy:** You ask a consultant a question, but before they answer, you hand them the 5 most relevant memos from the company's files. They answer based on those memos, not just their memory.

**Typical augmented prompt structure:**
```
System: You are a helpful assistant. Answer ONLY based on the context below.
        If the answer is not in the context, say "I don't have that information."

Context:
[Chunk 1 text]
[Chunk 2 text]
[Chunk 3 text]

User: What is the refund policy for premium plans?
```

---

### Re-ranker (Cross-encoder)
A second-pass model that re-scores retrieved chunks for relevance *after* the initial vector search.

**Analogy:** The research assistant gives you 20 documents (fast first pass). Then a senior analyst reads all 20 and picks the actual best 5 (slow, precise second pass).

**Technical details:**
- Uses a cross-encoder model (e.g. `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- Takes (query, chunk) pairs and outputs a relevance score
- Much more accurate than bi-encoder retrieval
- Too slow for the full corpus — always applied to a pre-filtered shortlist of 20–50 candidates

---

### Bi-encoder vs Cross-encoder
| | Bi-encoder | Cross-encoder |
|---|---|---|
| How it works | Embeds query and document independently, then computes dot product | Takes (query, document) together as input, outputs single relevance score |
| Speed | Fast — O(1) per query | Slow — O(n) in candidate list size |
| Accuracy | Good | Much better |
| Use in RAG | Retriever (first pass) | Re-ranker (second pass on shortlist) |

---

### Metadata Filtering
Restricting the vector search to only chunks that match certain metadata criteria before the similarity comparison runs.

**Example:**
```python
results = vectorstore.similarity_search(
    query="What is the return window for electronics?",
    k=5,
    filter={"department": "Customer Service", "doc_version": "v4"}
)
```

Metadata filtering prevents false positives — e.g. a query about electronics returns matching a chunk about electronics manufacturing.

---

### Faithfulness vs Answer Relevancy

**Faithfulness:** Is the generated answer grounded in the retrieved context? (Did the LLM make something up, or cite what it was given?)

**Answer Relevancy:** Is the answer actually useful for the question asked? (Did the LLM address what was asked, even if grounded?)

Both must be high. A faithful but irrelevant answer is useless. A relevant but unfaithful answer is dangerous.

---

## The RAG Pipeline — End to End

### Indexing pipeline (Python with LangChain)

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load
loader = PyPDFLoader("company_docs.pdf")
docs = loader.load()

# 2. Chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# 3. Embed + store (LangChain handles batching internally)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OpenAIEmbeddings(model="text-embedding-3-large"),
    persist_directory="./chroma_db"
)
print(f"Indexed {len(chunks)} chunks")
```

### Query pipeline (LCEL — modern LangChain)

```python
from langchain.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

prompt = ChatPromptTemplate.from_template("""
Answer ONLY based on this context. If the answer is not here, say so.

Context:
{context}

Question: {question}
""")

chain = (
    {"context": vectorstore.as_retriever(search_kwargs={"k": 4}),
     "question": RunnablePassthrough()}
    | prompt
    | ChatOpenAI(model="gpt-4o")
    | StrOutputParser()
)

answer = chain.invoke("What is the refund policy?")
```

---

## RAG vs Fine-tuning

This comparison appears in almost every RAG interview.

| | RAG | Fine-tuning |
|---|---|---|
| Knowledge updates | Real-time — just re-index | Requires full re-training |
| Cost | Low — inference only | High — GPU training cost |
| Hallucination control | High — context-grounded | Medium |
| Proprietary knowledge | Excellent | Good but data leakage risk |
| Reasoning / output style | Unchanged from base model | Can be shaped |
| Source attribution | Built-in | Not available |
| Best for | Facts, docs, knowledge bases | Tone, format, domain language |

**Interview answer:** "RAG and fine-tuning are complementary, not competing. RAG handles factual grounding; fine-tuning shapes the model's behaviour. In production you'd often use both — fine-tune for style and domain language, RAG for live knowledge retrieval."

---

## Generations of RAG

### Naive RAG
Basic pipeline: chunk → embed → retrieve → generate. Simple and fast. Suffers from poor retrieval quality on ambiguous queries and context bleeding.

### Advanced RAG
Adds: query rewriting, HyDE (Hypothetical Document Embeddings), re-ranking, parent-document retrieval, and feedback loops. Significantly better accuracy.

### Modular RAG
Fully flexible architecture where components (retriever, re-ranker, memory, router, query rewriter) can be mixed and matched based on use case. The 2024–2026 standard for production systems.

---

## Common Failure Modes

| Failure | Cause | Fix |
|---|---|---|
| Answer not found | Poor chunking — answer split across boundaries | Adjust chunk size and overlap; use parent-child chunking |
| Wrong answer retrieved | Low top-k or missing metadata filter | Increase k; add metadata filtering |
| Hallucination despite context | Ambiguous context; model ignores it | Tighten system prompt; add faithfulness guardrails |
| Noisy context | top-k too high; irrelevant chunks passed | Reduce k; add re-ranker; use MMR retrieval |
| Stale answers | Knowledge base not updated | Add incremental indexing pipeline; set update schedule |
| No source attribution | Not implemented | Append `doc.metadata` to each retrieved chunk in the prompt |

---

*End of Chapter 1. Continue to Chapter 2 — Chunking Strategies.*
