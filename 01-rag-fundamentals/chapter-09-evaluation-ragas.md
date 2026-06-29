# Chapter 9 — Evaluation & Metrics (RAGAS)

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [Why Evaluation is Non-negotiable](#why-evaluation)
2. [The RAGAS Framework — Core Metrics](#ragas-framework)
3. [Context Precision](#context-precision)
4. [Context Recall](#context-recall)
5. [Faithfulness](#faithfulness)
6. [Answer Relevancy](#answer-relevancy)
7. [Running RAGAS — Code](#running-ragas)
8. [Building a Test Dataset](#test-dataset)
9. [LLM-as-Judge — Trulens](#trulens)
10. [Component-Level Evaluation](#component-evaluation)
11. [Online Evaluation — User Feedback](#online-evaluation)
12. [Evaluation-Driven Development](#evaluation-driven)

---

## Why Evaluation is Non-negotiable

"It feels like it's working" is not a deployment criterion. Without measurement:
- You can't tell if a code change improved or degraded retrieval quality
- You can't compare chunking strategies, embedding models, or prompt variants
- You can't set a quality SLA ("we guarantee 80% of answers are faithful")
- You can't detect quality regressions after knowledge base updates

**Evaluation enables engineering.** Every decision in this course — chunk size, embedding model, top-k, re-ranker — should be validated with RAGAS metrics, not intuition.

---

## The RAGAS Framework — Core Metrics

**RAGAS (Retrieval-Augmented Generation Assessment)** is the industry-standard framework for evaluating RAG pipelines end-to-end. It measures four dimensions, each targeting a different component.

```
                    ┌─────────────────────────────────────────────────────┐
                    │                  RAG Pipeline                        │
  User Query ──► Retriever ──► [Retrieved Chunks] ──► LLM ──► Answer     │
       │              │                │                │         │        │
       │              │                │                │         │        │
       │         Context          Context            Faith-    Answer      │
       │         Recall           Precision          fulness   Relevancy   │
       │         (did we get      (are retrieved     (is the   (does the   │
       │          the right       chunks relevant?)   answer    answer     │
       │          chunks?)                            grounded? address    │
       │                                                        the query?)│
       └─────────────────────────────────────────────────────────────────┘
```

| Metric | Component evaluated | Score range | Good score |
|---|---|---|---|
| Context precision | Retriever quality | 0–1 | > 0.75 |
| Context recall | Retriever coverage | 0–1 | > 0.75 |
| Faithfulness | LLM grounding | 0–1 | > 0.80 |
| Answer relevancy | End-to-end quality | 0–1 | > 0.75 |

---

## Context Precision

**Definition:** Of all the chunks that were retrieved, what fraction were actually relevant to answering the question?

```
Context Precision = (relevant retrieved chunks) / (total retrieved chunks)
```

**High precision, low recall:** You retrieved 5 chunks, 4 are relevant, 1 is noise. 4/5 = 0.80 precision. But maybe the 5th chunk that would have completed the answer wasn't retrieved.

**Low precision:** You retrieved 10 chunks to be safe. Only 3 were relevant. 3/10 = 0.30 precision. The LLM receives 7 noisy chunks that dilute the real answer and increase hallucination risk.

**What low precision tells you:**
- Top-k is too high — reduce k
- Metadata filtering is missing — add filters
- Embedding model is retrieving semantically related but factually irrelevant chunks
- Consider adding a re-ranker

---

## Context Recall

**Definition:** Of all the information needed to answer the question (from ground truth), how much was present in the retrieved chunks?

```
Context Recall = (ground truth sentences covered by retrieved chunks) 
               / (total ground truth sentences)
```

**Low recall is the most dangerous failure mode** — the answer simply isn't in the context, and the LLM either says "I don't know" or hallucinates.

**What low recall tells you:**
- Chunk boundaries are splitting the answer — increase overlap or chunk size
- Top-k is too low — increase k
- Embedding model isn't capturing the semantic relationship — try a different model or fine-tune
- Parent-child chunking may help

---

## Faithfulness

**Definition:** Is every factual claim in the generated answer supported by the retrieved context?

```
Faithfulness = (claims in answer that are supported by context)
             / (total claims in answer)
```

**Faithfulness ≠ correctness.** A faithful answer says only what the context says — even if the context is wrong. Faithfulness measures whether the LLM stayed grounded, not whether it was right.

**What low faithfulness tells you:**
- System prompt doesn't adequately constrain the LLM
- LLM is supplementing context with parametric knowledge
- Context is ambiguous — LLM is making inferences beyond what's stated
- Consider chain-of-verification (generate, then check each claim against context)

---

## Answer Relevancy

**Definition:** Does the generated answer actually address the user's question?

Measured by generating N reversed questions from the answer, embedding them, and measuring cosine similarity to the original question. High similarity = the answer is on-topic.

**Low answer relevancy tells you:**
- LLM is going off-topic (rambling, adding tangential information)
- Prompt doesn't constrain scope
- Retrieved context is peripherally related — it's about the topic but not the specific question

---

## Running RAGAS — Code

### Installation

```bash
pip install ragas langchain-openai
```

### Dataset format

```python
from datasets import Dataset

# RAGAS requires a dataset with these fields:
eval_dataset = Dataset.from_dict({
    "question": [
        "What is the electronics return window?",
        "How long does a refund take to process?",
        "What condition must returned items be in?",
    ],
    "answer": [
        "Electronics have a 15-day return window.",
        "Refunds are processed within 5-7 business days.",
        "Items must be unused and in original packaging.",
    ],
    "contexts": [
        # list of retrieved chunks per question
        ["Electronics have a 15-day return window...", "Standard items 30 days..."],
        ["Refunds processed within 5-7 business days...", "After we receive the item..."],
        ["Items must be unused and in original packaging...", "Electronics exception..."],
    ],
    "ground_truth": [
        # reference answers for context recall calculation
        "Electronics have a 15-day return window.",
        "Refunds take 5-7 business days after receipt.",
        "Items must be unused and in their original packaging.",
    ]
})
```

### Running full evaluation

```python
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    faithfulness,
    answer_relevancy,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# Configure the LLM and embeddings used for RAGAS evaluation
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper

ragas_llm   = LangchainLLMWrapper(ChatOpenAI(model="gpt-4o"))
ragas_emb   = LangchainEmbeddingsWrapper(OpenAIEmbeddings())

results = evaluate(
    dataset=eval_dataset,
    metrics=[context_precision, context_recall, faithfulness, answer_relevancy],
    llm=ragas_llm,
    embeddings=ragas_emb,
)

print(results)
# {'context_precision': 0.81, 'context_recall': 0.73, 'faithfulness': 0.89, 'answer_relevancy': 0.84}

# Convert to DataFrame for analysis
df = results.to_pandas()
print(df[["question", "context_precision", "faithfulness"]].to_string())
```

### Interpreting and acting on results

```python
# Identify the worst-performing questions
worst_recall = df.nsmallest(5, "context_recall")[["question", "context_recall", "contexts"]]
print("Questions with lowest context recall (missing information):")
print(worst_recall.to_string())

worst_faithful = df.nsmallest(5, "faithfulness")[["question", "faithfulness", "answer"]]
print("\nQuestions where LLM hallucinated:")
print(worst_faithful.to_string())
```

---

## Building a Test Dataset

A RAGAS evaluation requires a ground-truth dataset. How to build one:

### Option 1 — Manual curation (gold standard)

```python
# Create a spreadsheet with domain experts:
# - Column A: representative user questions
# - Column B: correct answers
# - Column C: which document section contains the answer

# Start with ~50 diverse questions covering:
# - Simple factual lookups
# - Multi-hop questions requiring two pieces of info
# - Negative questions ("Can I return an opened item?")
# - Edge cases ("What about gift purchases?")
```

### Option 2 — Synthetic generation with LLM (scalable)

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import JsonOutputParser

generate_qa_prompt = ChatPromptTemplate.from_template("""
Given this document chunk, generate {n} diverse question-answer pairs.
Cover different aspects of the content.
Return as JSON array: [{{"question": "...", "answer": "..."}}]

Document:
{chunk_text}
""")

chain = generate_qa_prompt | ChatOpenAI(model="gpt-4o") | JsonOutputParser()

all_qa_pairs = []
for chunk in chunks:
    pairs = chain.invoke({"chunk_text": chunk.page_content, "n": 3})
    for pair in pairs:
        all_qa_pairs.append({
            "question":    pair["question"],
            "ground_truth": pair["answer"],
            "source_chunk": chunk.page_content
        })

print(f"Generated {len(all_qa_pairs)} Q&A pairs")
```

### Option 3 — RAGAS synthetic data generation

```python
from ragas.testset.generator import TestsetGenerator
from ragas.testset.evolutions import simple, reasoning, multi_context
from llama_index.core import SimpleDirectoryReader

documents = SimpleDirectoryReader("./docs").load_data()

generator = TestsetGenerator.with_openai()
testset = generator.generate_with_llamaindex_docs(
    documents,
    test_size=50,
    distributions={
        simple:        0.5,   # 50% simple single-hop questions
        reasoning:     0.25,  # 25% requiring reasoning
        multi_context: 0.25,  # 25% requiring multiple chunks
    }
)
testset_df = testset.to_pandas()
```

---

## LLM-as-Judge — Trulens

**TruLens** is an alternative evaluation framework using LLMs as judges, with a feedback functions approach.

```python
from trulens_eval import TruChain, Feedback, Tru
from trulens_eval.feedback.provider import OpenAI as TruOpenAI

tru = Tru()
provider = TruOpenAI(model_engine="gpt-4o")

# Define feedback functions
f_qa_relevance  = Feedback(provider.relevance).on_input_output()
f_context_rel   = Feedback(provider.context_relevance).on_input().on(context_selector)
f_groundedness  = Feedback(provider.groundedness_measure_with_cot_reasons).on(
    source=context_selector,
    statement=TruChain.output
)

# Wrap your chain with TruLens
tru_recorder = TruChain(
    rag_chain,
    app_id="rag-v1",
    feedbacks=[f_qa_relevance, f_context_rel, f_groundedness]
)

# Run with recording
with tru_recorder as recording:
    answer = rag_chain.invoke("What is the electronics return window?")

# View results in dashboard
tru.run_dashboard()  # opens at http://localhost:8501
```

---

## Component-Level Evaluation

Instead of evaluating the full pipeline, isolate each component.

### Retriever evaluation

```python
from ragas.metrics import ContextPrecision, ContextRecall

# Evaluate retriever in isolation
def evaluate_retriever(retriever, eval_questions: list, ground_truths: list):
    results = []
    for question, gt in zip(eval_questions, ground_truths):
        docs = retriever.invoke(question)
        contexts = [d.page_content for d in docs]
        results.append({
            "question":     question,
            "contexts":     contexts,
            "ground_truth": gt
        })
    dataset = Dataset.from_list(results)
    return evaluate(dataset, metrics=[context_precision, context_recall])

# Compare two retrieval strategies
baseline_scores = evaluate_retriever(dense_retriever, questions, gts)
hybrid_scores   = evaluate_retriever(hybrid_retriever, questions, gts)

print(f"Context recall  — Baseline: {baseline_scores['context_recall']:.3f} | Hybrid: {hybrid_scores['context_recall']:.3f}")
print(f"Context precision — Baseline: {baseline_scores['context_precision']:.3f} | Hybrid: {hybrid_scores['context_precision']:.3f}")
```

### Chunking strategy evaluation

```python
strategies = {
    "fixed_512":    RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=50),
    "fixed_256":    RecursiveCharacterTextSplitter(chunk_size=256, chunk_overlap=25),
    "semantic":     SemanticChunker(OpenAIEmbeddings()),
}

results = {}
for name, splitter in strategies.items():
    chunks = splitter.split_documents(raw_docs)
    vs = Chroma.from_documents(chunks, OpenAIEmbeddings(), collection_name=name)
    retriever = vs.as_retriever(search_kwargs={"k": 5})
    scores = evaluate_retriever(retriever, questions, ground_truths)
    results[name] = scores["context_recall"]
    print(f"{name}: context_recall = {scores['context_recall']:.3f}")
```

---

## Online Evaluation — User Feedback

RAGAS evaluates offline. Online evaluation captures real user signal.

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class FeedbackRequest(BaseModel):
    session_id: str
    question:   str
    answer:     str
    thumbs:     str   # "up" or "down"
    comment:    str = ""

@app.post("/feedback")
async def collect_feedback(req: FeedbackRequest):
    # Store in analytics DB
    analytics_db.insert({
        "session_id": req.session_id,
        "question":   req.question,
        "answer":     req.answer,
        "thumbs":     req.thumbs,
        "comment":    req.comment,
        "timestamp":  datetime.utcnow().isoformat()
    })
    return {"status": "recorded"}

# Metrics to track:
# - Thumbs-up rate over time
# - Questions that consistently get thumbs-down (knowledge gaps)
# - Answers that get corrective comments (common errors)
# - Fallback rate ("I don't have that information") — signals knowledge base gaps
```

---

## Evaluation-Driven Development

The recommended workflow for every RAG component change:

```
1. Establish baseline
   └─ Run RAGAS on ground truth dataset with current pipeline
   └─ Record: precision=0.72, recall=0.68, faithfulness=0.85, relevancy=0.80

2. Hypothesise improvement
   └─ "Hybrid search will improve recall"

3. Implement change
   └─ Add BM25 + RRF to retriever

4. Re-evaluate
   └─ New scores: precision=0.74, recall=0.79, faithfulness=0.85, relevancy=0.81
   └─ Context recall improved +16% ✓

5. Accept or reject
   └─ Accept if improvement > 3% on target metric with no regression on others
   └─ Document the change and scores in a change log

6. Deploy
   └─ Monitor online metrics (thumbs-up rate) for real-world confirmation
```

---

## Interview Questions

**Q: "Walk me through the four RAGAS metrics and what low scores on each tell you."**

Context precision = what fraction of retrieved chunks are relevant. Low score → top-k too high, missing metadata filtering, or retriever is noisy. Context recall = what fraction of the ground truth information was found in retrieved chunks. Low score → answer split across chunk boundaries, top-k too low, embedding model not matching query style. Faithfulness = what fraction of answer claims are supported by context. Low score → LLM is supplementing context with parametric knowledge; tighten the system prompt. Answer relevancy = does the answer address the question. Low score → off-topic generation; the retrieved context is peripherally related or the prompt doesn't constrain scope.

**Q: "How do you build a ground truth evaluation dataset for RAG?"**

Three approaches: manual curation by domain experts (highest quality, expensive, start here for ~50 representative queries); synthetic generation using an LLM to generate question-answer pairs for each chunk (scalable, needs human review); or RAGAS's built-in testset generator which creates simple, reasoning, and multi-context questions automatically from documents. A good test set covers simple lookups, multi-hop questions, negative questions, and edge cases.

**Q: "How do you use RAGAS to decide between two chunking strategies?"**

Index both strategies separately into different collections. Run the same retriever and generator against both. Evaluate both against the same ground truth dataset using RAGAS. Compare context_precision and context_recall — these measure retrieval quality, which is what chunking affects. Accept the strategy with the higher recall if precision doesn't regress significantly. This is evaluation-driven development applied to chunking.

---

*End of Chapter 9. Continue to Chapter 10 — Production Design & Optimisation.*
