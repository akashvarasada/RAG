# Chapter 2 — Chunking Strategies

> **Course:** Building RAG Applications from Scratch  
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [Why Chunking Is the Most Underrated Decision in RAG](#why-chunking-matters)
2. [The Chunking Problem — The Analogy](#the-analogy)
3. [Strategy 1 — Fixed-size Chunking](#strategy-1--fixed-size)
4. [Strategy 2 — Fixed-size with Overlap](#strategy-2--fixed-size-with-overlap)
5. [Strategy 3 — Recursive Character Splitting](#strategy-3--recursive-character-splitting)
6. [Strategy 4 — Semantic Chunking](#strategy-4--semantic-chunking)
7. [Strategy 5 — Document-aware Chunking](#strategy-5--document-aware-chunking)
8. [The Parent-Child Chunking Pattern](#the-parent-child-chunking-pattern)
9. [Choosing Chunk Size — Decision Guide](#choosing-chunk-size)
10. [Metadata — The Secret Weapon](#metadata)
11. [Strategy Comparison Table](#strategy-comparison)

---

## Why Chunking Matters

Most beginners focus on the LLM or the vector database. Chunking feels like a technical detail. **It is not.** It is the single decision that most affects whether the retriever finds the right content.

Bad chunking causes:
- The answer is **split across two chunks** — neither scores high enough to be retrieved
- A chunk contains **too much irrelevant noise** — the LLM ignores the embedded answer
- Context from one section **bleeds into an unrelated section** — confusing the embedding
- **Boundary misses** — a query about topic A retrieves a chunk that's 80% topic A and 20% topic B, but the answer is in the 20% part

Chunking happens once, offline, during indexing — but its quality determines everything about retrieval quality at every future query.

---

## The Analogy

You run a library reference desk. A student asks: "What did Einstein say about time?"

You can't hand them the entire 800-page collected works. You need to give them the right *pages* — specific, focused, relevant passages.

But here's the catch: **how you divided those 800 pages into indexable units months ago** determines whether you can find the right answer today.

- If you stapled every 5 pages together arbitrarily, you might get half of Einstein's quote on one page and the other half on the next — in different packets, retrievable separately, neither complete.
- If you stapled by chapter and topic, every chunk is self-contained and meaningful.

That's the chunking problem.

---

## Strategy 1 — Fixed-size

The simplest approach: slice every N characters, regardless of word or sentence boundaries.

```python
def fixed_size_chunk(text: str, chunk_size: int = 512) -> list[str]:
    return [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]

chunks = fixed_size_chunk(document, chunk_size=512)
# Result: ["...end of sentence A. Start of se", "ntence B continues here..."]
# ^^^ Cut mid-sentence — embedding quality suffers significantly
```

**Pros:**
- Predictable chunk count
- Zero configuration
- Fastest to implement

**Cons:**
- Cuts mid-word and mid-sentence
- Embedding quality suffers at boundaries
- Almost always outperformed by better strategies

**When to use:** As a baseline benchmark only. Never in production.

---

## Strategy 2 — Fixed-size with Overlap

Each chunk repeats the last N characters of the previous chunk. The "overlap window" ensures content near a boundary appears fully in at least one chunk.

```python
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,   # last 50 chars of chunk N become first 50 chars of chunk N+1
    separator=" "       # at least split on spaces, not mid-word
)
chunks = splitter.split_text(document)
```

### Overlap sizing guide

| Overlap | Result |
|---|---|
| < 10% of chunk_size | Boundary misses still frequent |
| 10–15% (sweet spot) | Good balance — ~50–100 tokens for 512-token chunks |
| > 20% | Redundant storage; embeddings confused by noise |

**Pros:**
- Simple
- Significantly reduces boundary misses

**Cons:**
- Redundant storage (proportional to overlap %)
- Can return near-duplicate chunks (chunk N and N+1 overlap) — handle with deduplication or MMR retrieval
- Still cuts mid-sentence without a sentence-aware separator

---

## Strategy 3 — Recursive Character Splitting

The **workhorse of production RAG**. Tries a priority list of separators in order, ensuring the most semantically coherent split possible for a given chunk size.

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " ", ""],
    # Priority 1: paragraph break   (\n\n)
    # Priority 2: newline            (\n)
    # Priority 3: sentence end       (. )
    # Priority 4: word boundary      ( )
    # Priority 5: character          (last resort)
    length_function=len,   # or use a token counter for more accurate sizing
)
chunks = splitter.split_documents(docs)
```

**How it works:** It tries the first separator. If the resulting chunks are still too large, it tries the next separator. This means it always produces the most semantically coherent split possible for a given `chunk_size`.

**Pros:**
- Respects natural language boundaries
- Handles mixed content (prose, code, lists)
- Works out of the box for general text

**Cons:**
- Uneven chunk sizes
- May need separator tuning for specialised document types (Markdown, HTML, code)

**When to use:** Default choice for general unstructured text. If asked "what chunker do you use by default?" in an interview, this is the correct answer.

### Token-based vs character-based sizing

```python
import tiktoken

def token_length(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")  # OpenAI's encoding
    return len(enc.encode(text))

splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,       # now means 512 TOKENS, not characters
    chunk_overlap=50,
    length_function=token_length,
)
```

Token-based sizing is more accurate for controlling context window usage because LLMs charge and limit by tokens, not characters.

---

## Strategy 4 — Semantic Chunking

Rather than splitting on characters or structure, semantic chunking embeds each sentence and groups consecutive sentences by similarity. When cosine similarity between adjacent sentences drops below a threshold, that's a chunk boundary.

```python
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings

splitter = SemanticChunker(
    embeddings=OpenAIEmbeddings(),
    breakpoint_threshold_type="percentile",   # or "standard_deviation", "interquartile"
    breakpoint_threshold_amount=95            # split at 95th percentile drop in similarity
)
chunks = splitter.split_text(document)
```

**Analogy:** Reading a book and drawing a line every time the topic genuinely changes. Semantic chunking does that automatically by measuring meaning-shift between sentences.

**How it works internally:**
1. Split text into sentences
2. Embed each sentence
3. Compute cosine similarity between consecutive sentence pairs
4. Find pairs where similarity drops sharply (below threshold) — these are boundaries
5. Group sentences between boundaries into chunks

**Pros:**
- Best semantic coherence — chunk boundaries align with true topic shifts
- Ideal chunk boundaries for embedding quality
- Chunks naturally contain complete thoughts

**Cons:**
- Every sentence gets embedded during indexing — expensive at scale
- Requires an embedding API call per sentence
- Produces highly variable chunk sizes
- Slower indexing — not suitable for real-time ingestion pipelines

**When to use:** High-value, smaller knowledge bases where quality matters more than indexing speed. Legal contracts, medical literature, research papers.

---

## Strategy 5 — Document-aware Chunking

For structured documents — Markdown wikis, HTML pages, PDF reports with headings — use the document's own structure as split signals. Headers, horizontal rules, and section breaks are semantically meaningful boundaries.

### Markdown splitting

```python
from langchain.text_splitter import MarkdownHeaderTextSplitter

headers_to_split_on = [
    ("#",   "h1"),
    ("##",  "h2"),
    ("###", "h3"),
]
splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(markdown_document)

# Each chunk carries metadata:
# chunk.metadata = {"h1": "Employee Handbook", "h2": "Refund Policy", "h3": "Electronics"}
# chunk.page_content = "Electronics have a 15-day return window..."
```

### HTML splitting

```python
from langchain.text_splitter import HTMLHeaderTextSplitter

headers_to_split_on = [("h1", "h1"), ("h2", "h2"), ("h3", "h3")]
splitter = HTMLHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
chunks = splitter.split_text(html_document)
```

**Killer feature:** Metadata inheritance. Every chunk knows exactly which section it came from, enabling **metadata filtering** at retrieval time:

```python
# Only search the "Legal" section
results = vectorstore.similarity_search(
    query="What are the indemnification limits?",
    k=5,
    filter={"h2": "Legal Terms"}
)
```

**Pros:**
- Preserves section context
- Rich metadata per chunk (section, subsection, document version)
- Natural alignment between chunk boundaries and content structure
- Enables precise metadata filtering

**Cons:**
- Requires structured input — fails on unstructured PDFs
- Chunk sizes can be very uneven (short sections vs long sections)
- Needs a second-pass recursive splitter for oversized sections

**When to use:** Internal wikis, employee handbooks, API documentation, any Markdown or HTML content with consistent heading structure.

---

## The Parent-Child Chunking Pattern

This advanced strategy elegantly solves the **retrieval-vs-context tradeoff**:

- **Small chunks** → precise retrieval (embedding captures a focused meaning)
- **Large chunks** → rich context for the LLM (complete picture around the answer)

**The problem:** Small chunks retrieve precisely but give the LLM too little context. Large chunks give rich context but retrieve imprecisely (the embedding averages over too much content, diluting the signal).

**The solution:** Index small child chunks for retrieval, but when a child chunk matches, return its large parent chunk to the LLM.

```
Document → split into PARENT chunks (2000 tokens each)
         → each parent split into CHILD chunks (200 tokens each)
         → embed and index only the child chunks in vector DB
         → store parent chunks in a docstore

At query time:
1. Embed query → find most similar CHILD chunks
2. Look up each child's PARENT chunk ID
3. Fetch full PARENT chunks from docstore
4. Pass parent chunks (not child chunks) to the LLM
```

```python
from langchain.retrievers import ParentDocumentRetriever
from langchain.storage import InMemoryStore
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Small chunks — used for precise retrieval
child_splitter = RecursiveCharacterTextSplitter(chunk_size=200)

# Large chunks — returned to the LLM for context richness
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=2000)

# Docstore holds the parent chunks (not embedded)
docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=docstore,
    child_splitter=child_splitter,
    parent_splitter=parent_splitter,
)

# Index (embeds children, stores parents in docstore)
retriever.add_documents(docs)

# Retrieve (matches children → returns parents)
results = retriever.get_relevant_documents("What is the electronics return window?")
# Returns full 2000-token parent chunks, not the 200-token child that matched
```

**When to use:** Documents with clear hierarchical structure (sections → paragraphs). Legal documents, technical manuals, policy handbooks — any time retrieval precision AND context richness both matter.

---

## Choosing Chunk Size

There is no universal answer. Use this framework:

| Factor | Smaller chunks (128–256 tokens) | Larger chunks (512–1024 tokens) |
|---|---|---|
| Query type | Fact lookups, precise Q&A | Summarisation, reasoning tasks |
| Document type | Dense technical docs, tables | Narrative prose, reports |
| Retrieval precision | Higher — fewer false positives | Lower — more noise in context |
| LLM context richness | Lower — may lack context | Higher — more complete picture |
| Cost | More chunks = more embeddings | Fewer chunks = fewer embeddings |
| Index build time | Slower | Faster |

**Recommended starting point:** 512 tokens with 50-token overlap for general enterprise documents.

**How to validate:** Use RAGAS evaluation (Chapter 9):
- **Context precision low** (irrelevant content retrieved) → reduce chunk size
- **Context recall low** (answer not found) → increase chunk size or add more overlap
- Iterate with your actual query distribution

---

## Metadata

Every chunk should store metadata alongside its text. This is what enables **metadata filtering**, which dramatically improves retrieval precision by restricting the search space before the vector similarity comparison runs.

```python
# When indexing — add rich metadata
chunk = Document(
    page_content="Electronics have a 15-day return window...",
    metadata={
        "source":        "employee_handbook_v4.pdf",
        "page":          23,
        "section":       "Refund Policy",
        "subsection":    "Electronics",
        "last_updated":  "2025-11-01",
        "department":    "Customer Service",
        "doc_version":   "v4.2",
        "chunk_id":      "handbook_v4_p23_c3",
        "language":      "en",
    }
)

# At query time — pre-filter by metadata before vector search
results = vectorstore.similarity_search(
    query="What is the electronics return window?",
    k=5,
    filter={
        "department": "Customer Service",
        "doc_version": "v4.2"
    }
)
```

**Why metadata filtering matters:** Without it, a query about "electronics returns" might also retrieve chunks about electronics manufacturing — both contain "electronics" in similar semantic contexts. Metadata filtering eliminates entire irrelevant sections before the cosine similarity even runs.

---

## Strategy Comparison

| Strategy | Accuracy | Cost | Speed | Best for |
|---|---|---|---|---|
| Fixed-size | Low | Low | Fastest | Baseline benchmarks only |
| Fixed + overlap | Medium | Low | Fast | Simple, cost-sensitive use cases |
| Recursive | Medium-High | Low | Fast | General text — **production default** |
| Semantic | High | High | Slow | High-value, smaller corpora |
| Document-aware | High | Low | Fast | Structured Markdown/HTML documents |
| Parent-child | Highest | Medium | Medium | When both precision and context matter |

---

*End of Chapter 2. Continue to Chapter 3 — Embeddings & Embedding Models.*
