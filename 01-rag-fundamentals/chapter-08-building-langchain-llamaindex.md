# Chapter 8 — Building with LangChain & LlamaIndex

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [LangChain vs LlamaIndex — When to Use Which](#langchain-vs-llamaindex)
2. [LangChain — Complete RAG Pipeline](#langchain-pipeline)
3. [LCEL — LangChain Expression Language Deep Dive](#lcel-deep-dive)
4. [LangChain Document Loaders](#document-loaders)
5. [Memory and Conversation History](#memory)
6. [LlamaIndex — Core Concepts](#llamaindex-concepts)
7. [LlamaIndex — Complete Pipeline](#llamaindex-pipeline)
8. [LlamaIndex Query Engines](#query-engines)
9. [LlamaIndex Sub-Question Query Engine](#sub-question)
10. [Agents in RAG (LangChain)](#agents)
11. [Full Production Application Structure](#production-structure)

---

## LangChain vs LlamaIndex — When to Use Which

| | LangChain | LlamaIndex |
|---|---|---|
| Core strength | Chains, agents, tool use, orchestration | Data ingestion, indexing, query engine abstractions |
| Learning curve | Steeper (more concepts) | Gentler for pure RAG |
| Community / ecosystem | Larger | Smaller but growing |
| Agent support | Excellent (LangGraph) | Good (agent workflows) |
| Document ingestion | Good (80+ loaders) | Excellent (150+ connectors) |
| Query strategies | Manual / explicit | Built-in (sub-question, tree, etc.) |
| Best for | Complex pipelines with agents, tools, workflows | Data-heavy RAG, multiple indices, knowledge graphs |

**Rule of thumb:** Start with LangChain for its ecosystem and agent capabilities. Use LlamaIndex when you need its sophisticated query engine abstractions or its richer document processing connectors.

Both can be combined — LlamaIndex for ingestion + indexing, LangChain for the agent/chain layer.

---

## LangChain — Complete RAG Pipeline

This is the full production pipeline combining everything from previous chapters.

```python
import os
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Qdrant
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from qdrant_client import QdrantClient

# ──────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────
EMBEDDING_MODEL  = "text-embedding-3-large"
LLM_MODEL        = "gpt-4o"
CHUNK_SIZE       = 512
CHUNK_OVERLAP    = 50
TOP_K_RETRIEVE   = 20   # retrieve more for re-ranking
TOP_K_FINAL      = 5    # return after re-ranking
COLLECTION_NAME  = "handbook"
QDRANT_HOST      = "localhost"

# ──────────────────────────────────────────────
# INDEXING PIPELINE
# ──────────────────────────────────────────────
def build_index(docs_path: str) -> None:
    """Run once to build the vector index from documents."""

    # 1. Load
    loader = DirectoryLoader(docs_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
    raw_docs = loader.load()
    print(f"Loaded {len(raw_docs)} pages")

    # 2. Chunk
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"Created {len(chunks)} chunks")

    # 3. Embed + store
    embedder = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    Qdrant.from_documents(
        documents=chunks,
        embedding=embedder,
        url=f"http://{QDRANT_HOST}:6333",
        collection_name=COLLECTION_NAME,
    )
    print(f"Indexed {len(chunks)} chunks into Qdrant")

# ──────────────────────────────────────────────
# RETRIEVAL SETUP
# ──────────────────────────────────────────────
def build_retriever(chunks_for_bm25: list):
    """Build the hybrid retriever with re-ranking."""

    # Dense retriever
    embedder   = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    qdrant_vs  = Qdrant(
        client=QdrantClient(host=QDRANT_HOST),
        collection_name=COLLECTION_NAME,
        embeddings=embedder,
    )
    dense_retriever = qdrant_vs.as_retriever(search_kwargs={"k": TOP_K_RETRIEVE})

    # Sparse retriever
    sparse_retriever = BM25Retriever.from_documents(chunks_for_bm25)
    sparse_retriever.k = TOP_K_RETRIEVE

    # Hybrid fusion
    hybrid = EnsembleRetriever(
        retrievers=[dense_retriever, sparse_retriever],
        weights=[0.6, 0.4]
    )

    # Cross-encoder re-ranker
    cross_enc = HuggingFaceCrossEncoder(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranker  = CrossEncoderReranker(model=cross_enc, top_n=TOP_K_FINAL)

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=hybrid
    )

# ──────────────────────────────────────────────
# RAG CHAIN
# ──────────────────────────────────────────────
def build_rag_chain(retriever):
    """Build the LCEL RAG chain."""

    def format_docs(docs):
        parts = []
        for i, doc in enumerate(docs, start=1):
            src = doc.metadata.get("source", "?")
            pg  = doc.metadata.get("page", "?")
            parts.append(f"[Doc {i}: {src} p.{pg}]\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant.
Answer ONLY based on the provided context documents.
If the answer is not in the context, say so clearly.
Cite document numbers like [Doc 1] after claims.

Context:
{context}"""),
        ("human", "{question}")
    ])

    llm = ChatOpenAI(model=LLM_MODEL, temperature=0)

    return (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
```

---

## LCEL — LangChain Expression Language Deep Dive

LCEL uses the `|` pipe operator to compose "runnables." Every component in LangChain (prompts, LLMs, retrievers, output parsers, functions) implements the `Runnable` interface with `.invoke()`, `.stream()`, and `.batch()` methods.

```python
from langchain_core.runnables import (
    RunnablePassthrough,
    RunnableParallel,
    RunnableLambda,
    RunnableBranch
)

# RunnablePassthrough — pass input through unchanged
chain = {"context": retriever, "question": RunnablePassthrough()} | prompt | llm

# RunnableParallel — run multiple branches in parallel, merge results
parallel = RunnableParallel({
    "dense_docs":  dense_retriever,
    "sparse_docs": sparse_retriever,
})

# RunnableLambda — wrap any Python function as a runnable
format_fn = RunnableLambda(lambda docs: "\n\n".join(d.page_content for d in docs))

# RunnableBranch — conditional routing
route = RunnableBranch(
    (lambda x: len(x["question"]) < 20, short_chain),   # condition + chain
    (lambda x: "code" in x["question"],  code_chain),
    default_chain   # fallback
)

# Streaming (works with any LCEL chain)
for chunk in chain.stream({"question": "What is the return policy?"}):
    print(chunk, end="", flush=True)

# Batch (parallel processing of multiple inputs)
answers = chain.batch([
    {"question": "What is the return policy?"},
    {"question": "How do I initiate a return?"},
    {"question": "What is the electronics window?"},
])

# Async (for FastAPI / async applications)
answer = await chain.ainvoke({"question": "What is the return policy?"})
```

### Adding error handling

```python
from langchain_core.runnables import RunnableWithFallbacks

primary_chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()
fallback_chain = prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()

robust_chain = primary_chain.with_fallbacks([fallback_chain])
```

---

## LangChain Document Loaders

LangChain has 80+ loaders. Key ones for enterprise RAG:

```python
from langchain_community.document_loaders import (
    PyPDFLoader,          # PDFs
    UnstructuredFileLoader,  # Any file type (needs unstructured library)
    WebBaseLoader,        # Web pages
    CSVLoader,            # CSV files
    JSONLoader,           # JSON files with jq path
    NotionDBLoader,       # Notion databases
    ConfluenceLoader,     # Confluence pages
    GitLoader,            # Git repositories (code)
    YoutubeAudioLoader,   # YouTube transcripts
    S3FileLoader,         # AWS S3 files
)

# PDF — page-by-page
loader = PyPDFLoader("handbook.pdf")
docs = loader.load()   # one Document per page

# Multiple PDFs in parallel
from langchain_community.document_loaders import PyPDFDirectoryLoader
loader = PyPDFDirectoryLoader("./docs/")
docs = loader.load()

# Web pages
loader = WebBaseLoader(["https://docs.company.com/returns", "https://docs.company.com/faq"])
docs = loader.load()

# JSON with jq path selector
loader = JSONLoader(
    file_path="policies.json",
    jq_schema=".policies[].content",
    text_content=True
)
docs = loader.load()

# Notion
loader = NotionDBLoader(
    integration_token=os.getenv("NOTION_TOKEN"),
    database_id="your-database-id"
)
docs = loader.load()
```

---

## Memory and Conversation History

LangChain provides several memory types for conversational RAG:

```python
from langchain.memory import (
    ConversationBufferMemory,        # keep all messages
    ConversationBufferWindowMemory,  # keep last k turns
    ConversationSummaryMemory,       # summarise old turns
    ConversationSummaryBufferMemory, # hybrid: buffer recent, summarise old
)
from langchain_openai import ChatOpenAI

# Recommended: summary buffer — best of both worlds
memory = ConversationSummaryBufferMemory(
    llm=ChatOpenAI(model="gpt-4o-mini"),
    max_token_limit=2000,            # summarise if history exceeds this
    memory_key="chat_history",
    return_messages=True
)

# Add messages manually
memory.save_context(
    {"input": "What is the return window?"},
    {"output": "30 days for standard items, 15 for electronics."}
)

# Retrieve history
history = memory.load_memory_variables({})["chat_history"]
```

---

## LlamaIndex — Core Concepts

LlamaIndex organises around five core abstractions:

| Concept | What it is |
|---|---|
| **Document** | Raw loaded content with metadata |
| **Node** | A chunk of a document (LlamaIndex's equivalent of LangChain's Document chunk) |
| **Index** | The structure that stores and enables retrieval over nodes |
| **Retriever** | Component that fetches relevant nodes given a query |
| **Query Engine** | Higher-level interface that retrieves + synthesises an answer |

---

## LlamaIndex — Complete Pipeline

```python
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
)
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.node_parser import SentenceSplitter

# ── Configure global settings ──
Settings.llm        = OpenAI(model="gpt-4o",          temperature=0)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-large")
Settings.node_parser = SentenceSplitter(chunk_size=512, chunk_overlap=50)

# ── Load documents ──
documents = SimpleDirectoryReader("./docs").load_data()
print(f"Loaded {len(documents)} documents")

# ── Build index (chunks + embeds + stores) ──
index = VectorStoreIndex.from_documents(
    documents,
    show_progress=True
)

# ── Persist index ──
index.storage_context.persist(persist_dir="./llamaindex_storage")

# ── Load persisted index ──
from llama_index.core import load_index_from_storage
storage_context = StorageContext.from_defaults(persist_dir="./llamaindex_storage")
index = load_index_from_storage(storage_context)

# ── Query ──
query_engine = index.as_query_engine(similarity_top_k=5)
response = query_engine.query("What is the electronics return window?")
print(response.response)
print("\nSources:")
for node in response.source_nodes:
    print(f"  Score: {node.score:.3f} | {node.metadata.get('file_name','?')}")
```

### With Qdrant vector store

```python
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

qdrant_client = QdrantClient(host="localhost", port=6333)

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name="handbook_llama"
)

storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context
)
```

---

## LlamaIndex Query Engines

LlamaIndex provides several built-in query engine types — a key advantage over LangChain for complex retrieval scenarios.

### RetrieverQueryEngine — standard retrieval + synthesis

```python
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.postprocessor import SimilarityPostprocessor, MetadataReplacementPostProcessor

retriever = VectorIndexRetriever(index=index, similarity_top_k=10)

query_engine = RetrieverQueryEngine.from_args(
    retriever=retriever,
    node_postprocessors=[
        SimilarityPostprocessor(similarity_cutoff=0.75),     # filter low-score nodes
    ],
    verbose=True
)
```

### RouterQueryEngine — route to different indices

```python
from llama_index.core.query_engine import RouterQueryEngine
from llama_index.core.selectors import LLMSingleSelector
from llama_index.core.tools import QueryEngineTool

policy_tool = QueryEngineTool.from_defaults(
    query_engine=policy_engine,
    description="Answers questions about return policies and procedures."
)

faq_tool = QueryEngineTool.from_defaults(
    query_engine=faq_engine,
    description="Answers frequently asked questions about products."
)

router = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[policy_tool, faq_tool]
)

response = router.query("What is the return policy?")
# LLM routes to policy_engine based on the question
```

---

## LlamaIndex Sub-Question Query Engine

For complex multi-part questions, the sub-question engine breaks the question into sub-questions, retrieves for each, and synthesises a final answer.

```python
from llama_index.core.query_engine import SubQuestionQueryEngine
from llama_index.core.tools import QueryEngineTool

tools = [
    QueryEngineTool.from_defaults(
        query_engine=returns_engine,
        name="returns_policy",
        description="Contains information about return policies, windows, and procedures."
    ),
    QueryEngineTool.from_defaults(
        query_engine=pricing_engine,
        name="pricing",
        description="Contains information about product prices and fees."
    ),
]

sub_question_engine = SubQuestionQueryEngine.from_defaults(
    query_engine_tools=tools,
    verbose=True
)

response = sub_question_engine.query(
    "What is the return window AND what is the restocking fee?"
)
# Generates two sub-questions:
# 1. "What is the return window?" → returns_policy
# 2. "What is the restocking fee?" → pricing
# Then synthesises both into a unified answer
```

---

## Agents in RAG (LangChain)

RAG agents use LLMs as reasoning engines to decide what to retrieve and from where.

```python
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

@tool
def search_policies(query: str) -> str:
    """Search company policies, return procedures, and guidelines."""
    docs = policy_retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)

@tool
def search_products(query: str) -> str:
    """Search product catalogue, specifications, and pricing."""
    docs = product_retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)

@tool
def lookup_order(order_id: str) -> str:
    """Look up a specific order by ID in the order database."""
    return order_db.get(order_id, "Order not found.")

tools = [search_policies, search_products, lookup_order]

agent_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a customer support agent. Use the provided tools to answer questions accurately."),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder("agent_scratchpad"),
])

llm   = ChatOpenAI(model="gpt-4o", temperature=0)
agent = create_openai_tools_agent(llm, tools, agent_prompt)

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True,
    max_iterations=5,
    handle_parsing_errors=True
)

response = agent_executor.invoke({
    "input": "My order #12345 has a damaged laptop. What is my return option?",
    "chat_history": []
})
```

---

## Full Production Application Structure

```
rag_app/
├── config.py                   # All configuration constants
├── indexing/
│   ├── loaders.py              # Document loading logic
│   ├── chunkers.py             # Chunking strategies
│   └── pipeline.py             # Full indexing pipeline
├── retrieval/
│   ├── dense.py                # Dense retriever setup
│   ├── sparse.py               # BM25 retriever setup
│   ├── hybrid.py               # EnsembleRetriever
│   └── reranker.py             # Cross-encoder setup
├── generation/
│   ├── prompts.py              # All prompt templates
│   ├── chains.py               # LCEL chain definitions
│   └── memory.py               # Conversation memory management
├── api/
│   ├── main.py                 # FastAPI application
│   ├── models.py               # Pydantic request/response models
│   └── middleware.py           # Auth, rate limiting, logging
├── evaluation/
│   ├── ragas_eval.py           # RAGAS evaluation scripts
│   └── test_queries.json       # Ground truth Q&A pairs
└── monitoring/
    ├── langfuse_setup.py       # Tracing with Langfuse
    └── metrics.py              # Custom metric collection
```

---

## Interview Questions

**Q: "What is LCEL and why was it introduced?"**

LCEL (LangChain Expression Language) uses the `|` pipe operator to compose LangChain components (runnables) into chains. It was introduced to replace the verbose and less flexible older chain classes (LLMChain, RetrievalQAChain). Benefits: uniform `.invoke()/.stream()/.batch()/.ainvoke()` interface across all components, built-in streaming, automatic async support, easier debugging via LangSmith, and composable branching with `RunnableParallel` and `RunnableBranch`.

**Q: "When would you use LlamaIndex instead of LangChain for RAG?"**

LlamaIndex for data-heavy RAG with multiple sources or complex query routing: it has 150+ native data connectors, built-in query engine abstractions (sub-question, router, tree), and better support for combining multiple indices. LangChain when you need agents with tool use, complex multi-step workflows, or LangGraph state machines. They're not mutually exclusive — LlamaIndex for ingestion/indexing, LangChain agents on top.

**Q: "How do you handle conversation history in a production RAG system?"**

Three key decisions: (1) query contextualisation — rewrite follow-up questions as standalone queries using the chat history before retrieval; (2) history management — use `ConversationSummaryBufferMemory` to keep recent turns verbatim and summarise older turns; (3) context injection — include the conversation history in the QA prompt so the LLM can reference prior answers. Without query contextualisation, follow-up questions like "what about electronics?" retrieve nothing useful.

---

*End of Chapter 8. Continue to Chapter 9 — Evaluation & Metrics (RAGAS).*
