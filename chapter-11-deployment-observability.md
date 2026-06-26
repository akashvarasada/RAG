# Chapter 11 — Deployment & Observability

> **Course:** Building RAG Applications from Scratch
> **Level:** Interview-ready (2026)

---

## Table of Contents

1. [FastAPI Backend for RAG](#fastapi)
2. [Dockerising the RAG Stack](#docker)
3. [Kubernetes Deployment](#kubernetes)
4. [CI/CD for RAG Pipelines](#cicd)
5. [Observability with Langfuse](#langfuse)
6. [Observability with Helicone](#helicone)
7. [Custom Metrics and Alerting](#metrics)
8. [Knowledge Base Update Pipelines](#kb-updates)
9. [A/B Testing RAG Variants](#ab-testing)

---

## FastAPI Backend for RAG

```python
# main.py
from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import uvicorn
import logging
from contextlib import asynccontextmanager

from retrieval.hybrid import build_retriever
from generation.chains import build_rag_chain
from monitoring.metrics import increment_counter, record_latency

logger = logging.getLogger(__name__)

# ── Lifespan: load heavy resources once at startup ──
retriever = None
rag_chain  = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, rag_chain
    logger.info("Loading retriever and RAG chain...")
    retriever = build_retriever()
    rag_chain  = build_rag_chain(retriever)
    logger.info("Ready.")
    yield
    logger.info("Shutting down.")

app = FastAPI(title="RAG API", version="1.0.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── Request / Response models ──
class QueryRequest(BaseModel):
    question:   str          = Field(..., min_length=1, max_length=1000)
    session_id: Optional[str] = None
    filters:    Optional[dict] = None

class Source(BaseModel):
    source:  str
    page:    int
    section: str = ""

class QueryResponse(BaseModel):
    answer:     str
    sources:    list[Source]
    session_id: str
    latency_ms: int

# ── Main query endpoint ──
@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    import time, uuid
    start = time.time()
    sid   = req.session_id or str(uuid.uuid4())

    try:
        answer = await rag_chain.ainvoke({"question": req.question})
        latency = int((time.time() - start) * 1000)

        increment_counter("queries_total")
        record_latency("query_latency_ms", latency)

        return QueryResponse(
            answer=answer,
            sources=[],        # populate from retrieved docs
            session_id=sid,
            latency_ms=latency
        )

    except Exception as e:
        logger.exception(f"Query failed: {e}")
        increment_counter("query_errors_total")
        raise HTTPException(status_code=500, detail="An error occurred processing your request.")

@app.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0"}

@app.get("/metrics")
async def metrics():
    # Expose Prometheus metrics
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000,
                workers=4, reload=False)
```

---

## Dockerising the RAG Stack

### Application Dockerfile

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# System dependencies for unstructured, pypdf, etc.
RUN apt-get update && apt-get install -y \
    gcc g++ libmagic1 poppler-utils tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code
COPY . .

# Non-root user for security
RUN useradd -m appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### Docker Compose — full stack

```yaml
# docker-compose.yml
version: "3.9"

services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - QDRANT_HOST=qdrant
      - REDIS_HOST=redis
    depends_on:
      qdrant:
        condition: service_healthy
      redis:
        condition: service_healthy
    restart: unless-stopped

  qdrant:
    image: qdrant/qdrant:v1.9.0
    ports:
      - "6333:6333"
      - "6334:6334"   # gRPC
    volumes:
      - qdrant_data:/qdrant/storage
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/health"]
      interval: 10s
      timeout: 5s
      retries: 5

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 3s
      retries: 5

  langfuse:
    image: ghcr.io/langfuse/langfuse:latest
    ports:
      - "3000:3000"
    environment:
      - DATABASE_URL=postgresql://langfuse:langfuse@postgres:5432/langfuse
      - NEXTAUTH_SECRET=my-secret
      - SALT=my-salt
    depends_on:
      - postgres

  postgres:
    image: postgres:15-alpine
    environment:
      - POSTGRES_USER=langfuse
      - POSTGRES_PASSWORD=langfuse
      - POSTGRES_DB=langfuse
    volumes:
      - postgres_data:/var/lib/postgresql/data

volumes:
  qdrant_data:
  redis_data:
  postgres_data:
```

---

## Kubernetes Deployment

```yaml
# k8s/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-api
  namespace: production
spec:
  replicas: 3
  selector:
    matchLabels:
      app: rag-api
  template:
    metadata:
      labels:
        app: rag-api
    spec:
      containers:
      - name: rag-api
        image: your-registry/rag-api:v1.2.0
        ports:
        - containerPort: 8000
        env:
        - name: OPENAI_API_KEY
          valueFrom:
            secretKeyRef:
              name: api-secrets
              key: openai-api-key
        - name: QDRANT_HOST
          value: "qdrant-service"
        resources:
          requests:
            memory: "512Mi"
            cpu: "250m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
---
apiVersion: v1
kind: Service
metadata:
  name: rag-api-service
spec:
  selector:
    app: rag-api
  ports:
  - port: 80
    targetPort: 8000
  type: LoadBalancer
---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rag-api
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

---

## CI/CD for RAG Pipelines

RAG CI/CD has an extra concern beyond normal software: **knowledge base regression** — a code change might not break unit tests but might degrade retrieval quality.

```yaml
# .github/workflows/rag_pipeline.yml
name: RAG CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  unit-tests:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v4
    - name: Set up Python
      uses: actions/setup-python@v4
      with:
        python-version: "3.11"
    - name: Install dependencies
      run: pip install -r requirements.txt -r requirements-dev.txt
    - name: Run unit tests
      run: pytest tests/unit/ -v

  rag-quality-gate:
    runs-on: ubuntu-latest
    needs: unit-tests
    steps:
    - uses: actions/checkout@v4
    - name: Install dependencies
      run: pip install -r requirements.txt
    - name: Run RAGAS evaluation
      env:
        OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
      run: |
        python scripts/ragas_eval.py \
          --test-set tests/eval/ground_truth.json \
          --output-file eval_results.json
    - name: Quality gate check
      run: |
        python scripts/check_quality_gate.py \
          --results eval_results.json \
          --min-context-recall 0.72 \
          --min-faithfulness 0.80 \
          --fail-on-regression

  build-and-push:
    runs-on: ubuntu-latest
    needs: rag-quality-gate
    if: github.ref == 'refs/heads/main'
    steps:
    - name: Build and push Docker image
      run: |
        docker build -t your-registry/rag-api:${{ github.sha }} .
        docker push your-registry/rag-api:${{ github.sha }}

  deploy:
    runs-on: ubuntu-latest
    needs: build-and-push
    steps:
    - name: Deploy to Kubernetes
      run: |
        kubectl set image deployment/rag-api \
          rag-api=your-registry/rag-api:${{ github.sha }} \
          --namespace=production
```

### Quality gate check script

```python
# scripts/check_quality_gate.py
import json
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--results",             required=True)
parser.add_argument("--min-context-recall",  type=float, default=0.70)
parser.add_argument("--min-faithfulness",    type=float, default=0.80)
parser.add_argument("--fail-on-regression",  action="store_true")
args = parser.parse_args()

with open(args.results) as f:
    results = json.load(f)

failures = []
if results["context_recall"] < args.min_context_recall:
    failures.append(f"Context recall {results['context_recall']:.3f} < {args.min_context_recall}")
if results["faithfulness"] < args.min_faithfulness:
    failures.append(f"Faithfulness {results['faithfulness']:.3f} < {args.min_faithfulness}")

if failures:
    print("QUALITY GATE FAILED:")
    for f in failures:
        print(f"  ✗ {f}")
    sys.exit(1)

print(f"Quality gate passed: recall={results['context_recall']:.3f}, faithfulness={results['faithfulness']:.3f}")
sys.exit(0)
```

---

## Observability with Langfuse

**Langfuse** is the leading open-source LLM observability platform for tracing RAG pipelines. It captures every LLM call, retrieval step, token count, and latency.

```python
# setup
from langfuse.callback import CallbackHandler
from langfuse import Langfuse

langfuse_client = Langfuse(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000")
)

# LangChain integration — wrap chain with Langfuse callback
langfuse_handler = CallbackHandler()

answer = rag_chain.invoke(
    {"question": "What is the electronics return window?"},
    config={"callbacks": [langfuse_handler]}
)
# Langfuse now has a trace showing:
# - Total latency
# - Retrieval step: query used, number of documents returned, document IDs
# - LLM step: model, prompt tokens, completion tokens, cost, output
```

### Manual tracing

```python
# For more control over trace structure
trace = langfuse_client.trace(
    name="rag-query",
    metadata={"session_id": session_id, "user_id": user_id}
)

retrieval_span = trace.span(name="retrieval", input={"query": question})
docs = retriever.invoke(question)
retrieval_span.end(output={"n_docs": len(docs), "top_score": docs[0].metadata.get("score")})

gen_span = trace.span(name="generation", input={"question": question, "n_context_docs": len(docs)})
answer = llm.invoke(build_prompt(docs, question)).content
gen_span.end(output={"answer_length": len(answer)})

trace.update(output={"answer": answer})
```

---

## Observability with Helicone

**Helicone** wraps the OpenAI API with a proxy that logs every call, no SDK change required.

```python
from openai import OpenAI

# Change just the base_url — all calls are proxied through Helicone
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://oai.helicone.ai/v1",
    default_headers={
        "Helicone-Auth": f"Bearer {os.getenv('HELICONE_API_KEY')}",
        "Helicone-Property-SessionId": session_id,
        "Helicone-Property-UserId":    user_id,
    }
)
# All OpenAI API calls now tracked in Helicone dashboard
```

---

## Custom Metrics and Alerting

```python
# monitoring/metrics.py
from prometheus_client import Counter, Histogram, Gauge

# Define metrics
QUERY_COUNTER = Counter(
    "rag_queries_total",
    "Total number of RAG queries",
    ["route", "cached"]
)

LATENCY_HISTOGRAM = Histogram(
    "rag_query_latency_seconds",
    "Query latency in seconds",
    ["stage"],   # retrieval, generation, total
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0]
)

CACHE_HIT_RATE = Gauge(
    "rag_cache_hit_rate",
    "Semantic cache hit rate (rolling 5 min)"
)

FALLBACK_RATE = Gauge(
    "rag_fallback_rate",
    "Rate of 'I don't have that information' responses"
)

RAGAS_SCORES = Gauge(
    "rag_ragas_score",
    "Latest RAGAS evaluation scores",
    ["metric"]   # context_precision, context_recall, faithfulness, answer_relevancy
)

# Usage
def record_query(route: str, cached: bool, latency: float):
    QUERY_COUNTER.labels(route=route, cached=str(cached)).inc()
    LATENCY_HISTOGRAM.labels(stage="total").observe(latency)
```

### Alerting rules (Prometheus)

```yaml
# alerts.yml
groups:
- name: rag_alerts
  rules:
  - alert: HighQueryLatency
    expr: histogram_quantile(0.95, rate(rag_query_latency_seconds_bucket[5m])) > 3.0
    for: 2m
    annotations:
      summary: "RAG P95 latency exceeds 3s"

  - alert: HighFallbackRate
    expr: rag_fallback_rate > 0.15
    for: 5m
    annotations:
      summary: "More than 15% of queries return no-answer — knowledge base may have gaps"

  - alert: RAGASRegressionContextRecall
    expr: rag_ragas_score{metric="context_recall"} < 0.65
    for: 1m
    annotations:
      summary: "Context recall has dropped below 0.65 — retrieval quality degraded"
```

---

## Knowledge Base Update Pipelines

```python
# indexing/update_pipeline.py
import hashlib
from datetime import datetime

class IncrementalIndexer:
    def __init__(self, vectorstore, doc_registry: dict):
        self.vectorstore  = vectorstore
        self.doc_registry = doc_registry  # {doc_id: content_hash}

    def compute_hash(self, content: str) -> str:
        return hashlib.md5(content.encode()).hexdigest()

    def update_document(self, doc_path: str) -> dict:
        doc_id = Path(doc_path).stem
        content = Path(doc_path).read_text()
        new_hash = self.compute_hash(content)

        # Skip if unchanged
        if self.doc_registry.get(doc_id) == new_hash:
            return {"action": "skipped", "doc_id": doc_id}

        # Delete existing chunks
        self.vectorstore.delete(filter={"doc_id": doc_id})

        # Re-chunk and re-embed
        chunks = splitter.split_documents([Document(page_content=content,
                                                      metadata={"doc_id": doc_id,
                                                                "updated_at": datetime.utcnow().isoformat()})])
        self.vectorstore.add_documents(chunks)

        # Update registry
        self.doc_registry[doc_id] = new_hash
        return {"action": "updated", "doc_id": doc_id, "n_chunks": len(chunks)}

    def run_full_sync(self, docs_dir: str) -> list[dict]:
        results = []
        for doc_path in Path(docs_dir).glob("**/*.pdf"):
            result = self.update_document(str(doc_path))
            results.append(result)
        return results
```

---

## A/B Testing RAG Variants

```python
import random
from fastapi import Request

# Define variants
VARIANTS = {
    "control":   {"k": 5,  "reranker": False, "hybrid": False},
    "hybrid":    {"k": 10, "reranker": False, "hybrid": True},
    "full":      {"k": 10, "reranker": True,  "hybrid": True},
}

def assign_variant(session_id: str) -> str:
    """Deterministic assignment — same session always gets same variant."""
    h = int(hashlib.md5(session_id.encode()).hexdigest(), 16) % 100
    if h < 34:   return "control"
    elif h < 67: return "hybrid"
    else:        return "full"

@app.post("/query")
async def query(req: QueryRequest):
    variant_name = assign_variant(req.session_id or "anon")
    config       = VARIANTS[variant_name]

    answer = await build_rag_chain_with_config(config).ainvoke(req.question)

    # Log variant assignment for analysis
    langfuse_client.trace(
        name="rag-query",
        metadata={"variant": variant_name, "session_id": req.session_id}
    )
    return {"answer": answer, "variant": variant_name}
```

---

## Interview Questions

**Q: "How do you deploy a RAG system that needs zero-downtime knowledge base updates?"**

Use an incremental indexer that compares content hashes of documents — only re-index changed files. Delete old chunks by doc_id filter, insert new chunks. Maintain the semantic cache TTL at the same interval as your update schedule to avoid serving stale cached answers. For hot updates: maintain two collections (blue/green), update the inactive one, then swap the active pointer atomically.

**Q: "What metrics would you track for a production RAG system?"**

Four categories: (1) Query metrics — total queries, latency p50/p95/p99, error rate; (2) Retrieval quality — context precision and recall from periodic RAGAS runs, cache hit rate; (3) Generation quality — faithfulness, fallback rate ("I don't have that information" = knowledge gap signal), user thumbs-up rate; (4) Cost — tokens per query, cost per query, API error rate. Alert on: P95 latency > 3s, fallback rate > 15%, RAGAS context recall < 0.65, error rate > 1%.

**Q: "How would you add observability to a LangChain RAG pipeline?"**

Add Langfuse callback to all chain invocations. This captures: trace hierarchy (retrieval → LLM call), latency per step, prompt content, model used, token counts and cost, and output. For custom spans (e.g. tracking re-ranking quality), use manual trace spans. Expose Prometheus metrics for real-time alerting. Set up a Grafana dashboard with latency p95, cache hit rate, and RAGAS score trends.

---

*End of Chapter 11. Continue to Chapter 12 — Interview Masterclass.*
