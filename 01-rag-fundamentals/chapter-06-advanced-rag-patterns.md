# Chapter 6 — Advanced RAG Patterns

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [Why Naive RAG Fails](#why-naive-rag-fails)
2. [Query Rewriting](#query-rewriting)
3. [HyDE — Hypothetical Document Embeddings](#hyde)
4. [Multi-Query Retrieval](#multi-query-retrieval)
5. [RAG Fusion](#rag-fusion)
6. [Step-Back Prompting](#step-back-prompting)
7. [Contextual Compression](#contextual-compression)
8. [Self-RAG — Retrieval on Demand](#self-rag)
9. [Corrective RAG (CRAG)](#corrective-rag)
10. [Agentic RAG with LangGraph](#agentic-rag)
11. [Pattern Selection Guide](#pattern-selection-guide)

---

## Why Naive RAG Fails

Naive RAG — embed query → retrieve top-k → generate — breaks in several real-world scenarios:

| Failure scenario | Example | Root cause |
|---|---|---|
| Vague query | "Tell me about the policy" | No specific signal for retrieval |
| Multi-part question | "What is the return window AND the restocking fee?" | Single query can't retrieve for two distinct facts |
| Mismatch between question style and document style | User asks question; docs written as statements | Embedding space mismatch |
| Requires background knowledge | "Is our SLA compliant with GDPR Article 17?" | Query too specific; needs context to understand |
| Wrong vocabulary | "Can I send it back?" (return policy) | Keyword gap between user language and doc language |

Advanced RAG patterns address these failures by transforming the query, generating multiple queries, or adding feedback loops.

---

## Query Rewriting

Before embedding and retrieving, rewrite the user's query into a form more likely to match indexed documents.

**Why it works:** Users ask questions conversationally. Documents are written as statements. The embedding space for "What is the refund policy?" and "Refund policy: customers may return items within 30 days" is surprisingly different. Rewriting the question into a declarative statement closes this gap.

### LLM-based query rewriting

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

rewrite_prompt = ChatPromptTemplate.from_messages([
    ("system", """You are an expert at rewriting search queries to improve retrieval.
Rewrite the user's question into a clear, keyword-rich search query.
Remove filler words. Use nouns and key terms.
Return ONLY the rewritten query, nothing else."""),
    ("human", "{question}")
])

query_rewriter = rewrite_prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()

# Example
original = "Hey, what happens if I want to send something back?"
rewritten = query_rewriter.invoke({"question": original})
# → "return policy procedure conditions refund"
```

### Conversation-aware query rewriting

In multi-turn conversations, users refer to prior context: "What about electronics specifically?" without stating the subject. The rewriter must contextualise against the conversation history.

```python
contextualise_prompt = ChatPromptTemplate.from_messages([
    ("system", """Given the conversation history, rewrite the latest question
as a standalone question that can be understood without the history.
Return ONLY the rewritten question."""),
    ("placeholder", "{chat_history}"),
    ("human", "{question}")
])

contextualise_chain = contextualise_prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()

chat_history = [
    ("user", "What is the general return policy?"),
    ("assistant", "Customers can return items within 30 days..."),
]
follow_up = "What about electronics specifically?"

standalone = contextualise_chain.invoke({
    "chat_history": chat_history,
    "question": follow_up
})
# → "What is the return policy for electronics?"
```

---

## HyDE — Hypothetical Document Embeddings

**HyDE** inverts the retrieval logic. Instead of embedding the question and searching for similar documents, it asks the LLM to **generate a hypothetical answer document**, embeds that, and uses it to search.

**Why it works:** The gap between "What is the electronics return window?" (a question) and "Electronics have a 15-day return window" (a statement) is larger in embedding space than the gap between "Electronics have a 15-day return window" (generated) and "Electronics have a 15-day return window" (actual document). Hypothetical documents and real documents are more similar to each other than questions are to documents.

```
Query: "What is the electronics return window?"
    │
    ▼
LLM generates hypothetical answer:
    "Based on typical retail policies, electronics usually have a
     14-21 day return window with original packaging required..."
    │
    ▼
Embed the HYPOTHETICAL ANSWER (not the original question)
    │
    ▼
Search vector DB — finds documents similar to the hypothetical answer
    │
    ▼
Return actual retrieved documents to LLM for grounded generation
```

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.output_parsers import StrOutputParser

# Step 1: Generate hypothetical document
hyde_prompt = ChatPromptTemplate.from_template("""
Write a short passage that directly answers this question.
Write as if you are the document that contains the answer.
Keep it to 2-3 sentences.

Question: {question}
""")

generate_hypothetical = (
    hyde_prompt
    | ChatOpenAI(model="gpt-4o-mini")
    | StrOutputParser()
)

# Step 2: Embed hypothetical and retrieve
def hyde_retriever(question: str, vectorstore, k: int = 5):
    hypothetical = generate_hypothetical.invoke({"question": question})
    hypothetical_embedding = OpenAIEmbeddings().embed_query(hypothetical)
    return vectorstore.similarity_search_by_vector(hypothetical_embedding, k=k)

docs = hyde_retriever("What is the electronics return window?", vectorstore)
```

**Tradeoff:** Adds one LLM call per query (latency + cost). Most effective when the question-document style gap is large (FAQ vs policy document, question vs code comments). Test with RAGAS — not always better than standard retrieval.

---

## Multi-Query Retrieval

A single query may not capture all angles of a complex question. Multi-query generates **N reformulations** of the original question, retrieves for each, and merges the results.

**Why it works:** Different phrasings retrieve different relevant chunks. "What is the refund timeline?" retrieves differently from "How long does a return take?" even if they mean the same thing. Running both and merging gives more complete coverage.

```python
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
    llm=ChatOpenAI(model="gpt-4o-mini"),
    include_original=True  # also include original query's results
)

# Internally generates 3 query variants, retrieves for each, deduplicates
docs = multi_query_retriever.invoke("What is the refund timeline?")

# Generated queries might be:
# 1. "How long does a refund take to process?"
# 2. "Refund processing time business days"
# 3. "When will I receive my refund after return?"
```

### Custom multi-query prompt

```python
from langchain_core.prompts import ChatPromptTemplate

multi_query_prompt = ChatPromptTemplate.from_template("""
Generate 4 different versions of this question to improve document retrieval.
Each version should use different vocabulary while preserving the intent.
Return one question per line, no numbering.

Original question: {question}
""")

custom_retriever = MultiQueryRetriever.from_llm(
    retriever=base_retriever,
    llm=ChatOpenAI(model="gpt-4o-mini"),
    prompt=multi_query_prompt
)
```

**Latency cost:** One LLM call + N parallel retrieval calls. If N=3, adds ~50–100ms for query generation, parallel retrieval adds minimal extra time.

---

## RAG Fusion

RAG Fusion extends multi-query by adding RRF fusion over the multi-query results, producing a better-ranked final set than simple deduplication.

```
Original query → LLM generates N sub-queries
                        │
          ┌─────────────┼─────────────┐
          ▼             ▼             ▼
     Retrieve-1    Retrieve-2    Retrieve-3
     (10 docs)     (10 docs)     (10 docs)
          │             │             │
          └─────────────┼─────────────┘
                        ▼
                  RRF Fusion
                  (combine rank lists)
                        │
                        ▼
               Final top-k unified ranking
```

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

def generate_queries(question: str, n: int = 4) -> list[str]:
    prompt = ChatPromptTemplate.from_template(
        "Generate {n} search queries to answer: {question}\nReturn one per line."
    )
    chain = prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()
    result = chain.invoke({"question": question, "n": n})
    return [q.strip() for q in result.strip().split("\n") if q.strip()]

def reciprocal_rank_fusion(ranked_lists: list[list], k: int = 60):
    scores = {}
    for ranked_list in ranked_lists:
        for rank, doc in enumerate(ranked_list, start=1):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1 / (k + rank)
    sorted_docs = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    return sorted_docs

def rag_fusion_retrieve(question: str, retriever, n_queries: int = 4, top_k: int = 5):
    queries = generate_queries(question, n_queries)
    queries.append(question)  # include original
    all_results = [retriever.invoke(q) for q in queries]
    return reciprocal_rank_fusion(all_results)[:top_k]
```

---

## Step-Back Prompting

Some questions are too specific for direct retrieval. "Is our warranty policy compliant with California Civil Code 1792?" won't match any document — because documents talk about warranties, not legal compliance of warranties.

**Step-Back Prompting** asks the LLM to generate a more abstract "step-back" question, retrieves for that, then uses both the abstract context and the original question together.

```python
step_back_prompt = ChatPromptTemplate.from_template("""
You are an expert at taking specific questions and stepping back to find
the more general concept needed to answer them.

Original question: {question}

Generate a more general background question whose answer would help
answer the original question. Return ONLY the step-back question.
""")

step_back_chain = step_back_prompt | ChatOpenAI(model="gpt-4o-mini") | StrOutputParser()

# Example
original = "Is our warranty policy compliant with California Civil Code 1792?"
step_back = step_back_chain.invoke({"question": original})
# → "What does our company's warranty policy state?"

# Retrieve for BOTH questions
original_docs  = retriever.invoke(original)
abstract_docs  = retriever.invoke(step_back)
combined_context = original_docs + abstract_docs   # deduplicate before passing to LLM
```

---

## Contextual Compression

Instead of passing entire chunks to the LLM, contextual compression extracts only the most relevant sentences from each retrieved chunk.

**Why:** A 512-token chunk about refund policy might contain 450 tokens of irrelevant setup and only 62 tokens that answer the specific question. Compressing removes the noise, fits more relevant content in the context window, and reduces hallucination risk.

```python
from langchain.retrievers.document_compressors import LLMChainExtractor
from langchain.retrievers import ContextualCompressionRetriever
from langchain_openai import ChatOpenAI

# LLM-based compressor: extracts relevant sentences
compressor = LLMChainExtractor.from_llm(ChatOpenAI(model="gpt-4o-mini"))

compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 5})
)

# Each returned document contains only the relevant portion
compressed_docs = compression_retriever.invoke("What is the electronics return window?")
# Instead of 512-token chunk, returns: "Electronics have a 15-day return window."
```

### EmbeddingsFilter — faster, cheaper compression

```python
from langchain.retrievers.document_compressors import EmbeddingsFilter
from langchain_openai import OpenAIEmbeddings

# Filter chunks by embedding similarity to query (no LLM call needed)
embeddings_filter = EmbeddingsFilter(
    embeddings=OpenAIEmbeddings(),
    similarity_threshold=0.76
)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=embeddings_filter,
    base_retriever=vectorstore.as_retriever(search_kwargs={"k": 10})
)
```

---

## Self-RAG — Retrieval on Demand

**Self-RAG** (Asai et al. 2023) teaches the LLM to decide *when* to retrieve. Not every question needs retrieval — "What is 2+2?" should be answered directly. Self-RAG adds special tokens to the LLM output:

- `[Retrieve]` — should I retrieve for this?
- `[IsRel]` — is the retrieved passage relevant?
- `[IsSup]` — does my response faithfully follow the retrieved passage?
- `[IsUse]` — is the response useful for the query?

In practice (without a fine-tuned Self-RAG model), you implement this as an agent decision:

```python
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

decide_prompt = ChatPromptTemplate.from_messages([
    ("system", """Decide if the following question requires retrieving external documents.
Answer YES if the question asks about specific facts, policies, procedures, or recent events.
Answer NO if it can be answered from general knowledge or is a simple calculation.
Return ONLY YES or NO."""),
    ("human", "{question}")
])

def adaptive_rag(question: str, retriever, llm):
    needs_retrieval = (
        decide_prompt
        | ChatOpenAI(model="gpt-4o-mini")
    ).invoke({"question": question}).content.strip()

    if needs_retrieval == "YES":
        docs = retriever.invoke(question)
        context = "\n\n".join(d.page_content for d in docs)
        return llm.invoke(f"Context:\n{context}\n\nQuestion: {question}")
    else:
        return llm.invoke(question)  # direct generation, no retrieval overhead
```

---

## Corrective RAG (CRAG)

**CRAG** adds a relevance grader after retrieval. If the retrieved documents are deemed irrelevant, it falls back to web search before generating.

```
Query → Retrieve → Grade relevance of each chunk
                        │
              ┌─────────┴──────────┐
              ▼                    ▼
        CORRECT (relevant)   INCORRECT (irrelevant)
              │                    │
              ▼                    ▼
        Use retrieved docs     Web search for current info
              │                    │
              └─────────┬──────────┘
                        ▼
                  Generate answer
```

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_community.tools import TavilySearchResults

grader_prompt = ChatPromptTemplate.from_template("""
Is the following document relevant to answering the question?
Answer YES or NO only.

Document: {document}
Question: {question}
""")

grader = grader_prompt | ChatOpenAI(model="gpt-4o-mini")
web_search = TavilySearchResults(max_results=3)

def corrective_rag(question: str, retriever):
    docs = retriever.invoke(question)

    # Grade each document
    relevant_docs = []
    needs_web_search = False

    for doc in docs:
        grade = grader.invoke({
            "document": doc.page_content,
            "question": question
        }).content.strip()

        if grade == "YES":
            relevant_docs.append(doc)
        else:
            needs_web_search = True

    # Fall back to web search if no relevant docs found
    if not relevant_docs or needs_web_search:
        web_results = web_search.invoke({"query": question})
        web_docs = [Document(page_content=r["content"]) for r in web_results]
        relevant_docs.extend(web_docs)

    return relevant_docs
```

---

## Agentic RAG with LangGraph

The most powerful advanced pattern: a LangGraph agent that adaptively decides which retrieval strategy to use, grades results, and loops until it has sufficient information to answer.

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

class RAGState(TypedDict):
    question:       str
    query_rewrites: list[str]
    retrieved_docs: list
    grade_score:    str    # "sufficient" | "insufficient"
    final_answer:   str
    iteration:      int

def rewrite_query(state: RAGState) -> RAGState:
    rewrites = multi_query_chain.invoke({"question": state["question"]})
    return {"query_rewrites": rewrites, "iteration": state.get("iteration", 0) + 1}

def retrieve(state: RAGState) -> RAGState:
    all_docs = []
    for q in state["query_rewrites"]:
        all_docs.extend(retriever.invoke(q))
    # Deduplicate
    seen = set()
    unique_docs = [d for d in all_docs if d.page_content not in seen and not seen.add(d.page_content)]
    return {"retrieved_docs": unique_docs}

def grade_documents(state: RAGState) -> RAGState:
    question = state["question"]
    docs = state["retrieved_docs"]
    grade_prompt = f"Do these documents contain enough information to answer: '{question}'?\nDocuments: {[d.page_content[:200] for d in docs[:3]]}\nAnswer YES or NO."
    grade = llm.invoke(grade_prompt).content.strip()
    return {"grade_score": "sufficient" if grade == "YES" else "insufficient"}

def generate_answer(state: RAGState) -> RAGState:
    context = "\n\n".join(d.page_content for d in state["retrieved_docs"])
    answer = llm.invoke(f"Context:\n{context}\n\nQuestion: {state['question']}")
    return {"final_answer": answer.content}

def decide_next(state: RAGState) -> str:
    if state["grade_score"] == "sufficient":
        return "generate"
    if state.get("iteration", 0) >= 3:
        return "generate"   # stop after 3 iterations
    return "rewrite"        # try again with different queries

# Build graph
graph = StateGraph(RAGState)
graph.add_node("rewrite",  rewrite_query)
graph.add_node("retrieve", retrieve)
graph.add_node("grade",    grade_documents)
graph.add_node("generate", generate_answer)

graph.set_entry_point("rewrite")
graph.add_edge("rewrite",  "retrieve")
graph.add_edge("retrieve", "grade")
graph.add_conditional_edges("grade", decide_next, {"generate": "generate", "rewrite": "rewrite"})
graph.add_edge("generate", END)

app = graph.compile()
result = app.invoke({"question": "What is the electronics return window?", "iteration": 0})
```

---

## Pattern Selection Guide

| Your problem | Pattern to use |
|---|---|
| Query is too vague or colloquial | Query rewriting |
| Question style doesn't match document style | HyDE |
| Multi-part questions or low recall | Multi-query retrieval |
| Need best possible recall | RAG Fusion (multi-query + RRF) |
| Question requires background context | Step-back prompting |
| Chunks contain too much noise | Contextual compression |
| Retrieved docs sometimes irrelevant | CRAG with relevance grading |
| Not every query needs retrieval | Self-RAG / adaptive retrieval |
| Complex multi-step reasoning needed | Agentic RAG (LangGraph) |

---

## Interview Questions

**Q: "What is HyDE and when would you use it?"**

HyDE generates a hypothetical answer document using the LLM, then uses that hypothetical document's embedding (instead of the question's embedding) to search the vector database. This works because embedding space is closer between two statements (generated vs actual answer) than between a question and a statement. Use it when your queries are questions and your indexed content is declarative statements — the style mismatch causes the question embedding to land far from the answer document in vector space.

**Q: "Explain the difference between multi-query retrieval and RAG Fusion."**

Multi-query generates N query reformulations, retrieves for each, and deduplicates the results. RAG Fusion does everything multi-query does, but adds RRF (Reciprocal Rank Fusion) over the N ranked lists instead of simple deduplication. RRF produces a better-calibrated final ranking because it accounts for where each document ranked across all queries, not just whether it appeared.

**Q: "Design an advanced RAG pipeline for a query about a very specific product SKU that also needs semantic understanding of return policies."**

This needs hybrid search. The SKU is a keyword that dense retrieval may miss — sparse BM25 retrieval handles it precisely. The policy understanding requires semantic embedding. Use EnsembleRetriever with BM25 + dense search (RRF fusion), add metadata filtering on the product category, and apply a cross-encoder re-ranker to get the final top-5. The BM25 component ensures the specific SKU is matched; the dense component ensures the policy language is semantically matched.

**Q: "What is CRAG and what problem does it solve?"**

Corrective RAG addresses the case where the retrieved documents are simply irrelevant — for example, when the user asks about something not in your knowledge base or asks a very recent event question. CRAG grades each retrieved document for relevance, and if the grade is "irrelevant," triggers a web search fallback before generating. This prevents the LLM from hallucinating an answer based on irrelevant context.

---

*End of Chapter 6. Continue to Chapter 7 — Prompt Engineering for RAG.*
