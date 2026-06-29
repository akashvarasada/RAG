# Docker & Kubernetes for AI Workloads

> **Topic:** Containerization & orchestration for LLM systems
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Containers, Orchestration, GPUs](#primer)
1. [Why Containers for AI](#why)
2. [Docker for AI — The Essentials](#docker)
3. [Dockerfile Patterns for GPU Inference](#dockerfile)
4. [Kubernetes — Mental Model](#k8s-mental)
5. [GPU Scheduling on Kubernetes](#gpu)
6. [Autoscaling LLM Workloads (HPA, KEDA, Karpenter)](#autoscale)
7. [Serving Frameworks on Kubernetes (KServe, NIM, BentoML)](#serving)
8. [Storage, Secrets & Networking](#infra)
9. [Practical Deployment Patterns](#patterns)
10. [Cost & Operational Pitfalls](#pitfalls)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Containers, Orchestration, GPUs

If you're new to infra, these three concepts unlock the page:

### Container (Docker)
A **container** is a "frozen, portable computer" — a package containing your code, runtime, libraries, and OS bits. It runs the same way on any host.

```
   Your app + python + CUDA + libraries  ─►  one Docker image
   Image runs on:   your laptop  =  staging  =  production
```

**Analogy:** A container is a shipping container — the contents go anywhere a port has the right crane.

### Orchestration (Kubernetes / K8s)
**Kubernetes (K8s)** is the system that runs *many* containers across *many* servers — restarting failed ones, autoscaling, networking, load-balancing. It's the harbor that schedules all the shipping containers.

```
   Single Docker host             Kubernetes cluster
   ─────────────────              ──────────────────
   1 server, you run              N servers, K8s decides where each container
   `docker run` manually          goes; restarts crashes; scales under load;
                                  rolls out new versions safely
```

### GPU (Graphics Processing Unit)
LLM inference needs **GPUs** — chips with thousands of small cores good at the matrix math LLMs are made of. NVIDIA dominates this space (CUDA = NVIDIA's programming layer).

### Words you'll see
| Word | Plain meaning |
|---|---|
| **Image** | A built Docker template (immutable, versioned). |
| **Container** | A running instance of an image. |
| **Pod** | The smallest K8s unit — one or more containers running together. |
| **Deployment** | A K8s object that keeps N copies of your pod running. |
| **Service** | A stable network endpoint for a set of pods. |
| **Ingress** | The "front door" — routes external HTTP into your services. |
| **HPA** (Horizontal Pod Autoscaler) | Adds/removes pods based on a metric. |
| **KEDA** | Like HPA but scales on *anything* (queue depth, Prometheus query). |
| **Karpenter / Cluster Autoscaler** | Adds/removes underlying servers when pods can't fit. |
| **GPU Operator** | The bridge that lets K8s schedule GPUs. |
| **MIG** (Multi-Instance GPU) | Hardware partition of one A100/H100 into smaller GPUs. |
| **vLLM** | High-throughput LLM inference server. The OSS default. |
| **TGI** (Text Generation Inference) | Hugging Face's LLM server, alternative to vLLM. |
| **NIM** (NVIDIA Inference Microservices) | NVIDIA's prebuilt optimized LLM containers. |
| **PVC** (Persistent Volume Claim) | A piece of disk attached to a pod. |
| **Helm** | Package manager for K8s — "apt-get for Kubernetes." |

If those are clear, the rest is detail.

---

<a name="why"></a>
## 1. Why Containers for AI

Containers solved a real AI problem: **reproducible CUDA/cuDNN/Python environments**. Before Docker, "works on my GPU" was a daily curse.

**Analogy — the shipping container:**
Before standard containers, every cargo type needed its own ship and dockworkers. With ISO containers, the same crane handles every cargo from any port. Docker did the same for software: a ready-to-run unit with its runtime, libraries, model weights — works on any host with a compatible Docker engine and GPU driver.

Kubernetes is the **port** — it orchestrates how many containers run where, how they scale, how they're networked, how they fail over.

---

<a name="docker"></a>
## 2. Docker for AI — The Essentials

### Base images you should know
| Image | When |
|---|---|
| `nvidia/cuda:12.x-cudnn-runtime-ubuntu22.04` | Generic CUDA + cuDNN runtime base. |
| `nvcr.io/nvidia/pytorch:24.10-py3` | NVIDIA's PyTorch image — kernels, FlashAttention, NCCL pre-tuned. |
| `vllm/vllm-openai:latest` | vLLM OpenAI-compatible server. |
| `ghcr.io/huggingface/text-generation-inference:latest` | Hugging Face TGI. |
| `nvcr.io/nim/...` | NVIDIA NIM container — packaged optimized model + server. |
| `python:3.11-slim` | CPU-only API tier (no model in this image). |

### Runtime: NVIDIA Container Toolkit
GPUs in containers require the **NVIDIA Container Toolkit** on the host. Run with `--gpus all` (Docker) or `--runtime=nvidia`. No driver inside the container; the host's driver is mounted.

```bash
docker run --gpus all -p 8000:8000 \
  -v $HOME/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:latest \
  --model meta-llama/Llama-3-8B-Instruct
```

### Image hygiene
- **Multi-stage builds** to keep images small (a 6 GB image takes minutes to pull on cold start).
- **Don't bake the model into the image** — mount it from a volume or download at startup from object storage with a sha256 verify. (Model layers are huge and bloat your registry.)
- **Pin everything**: base image digest, Python deps, model SHA.
- **Scan images** (Trivy, Snyk, Defender for Containers).
- **Non-root user**, no sudo, read-only filesystem where possible.

---

<a name="dockerfile"></a>
## 3. Dockerfile Patterns for GPU Inference

```dockerfile
# Stage 1: builder
FROM nvcr.io/nvidia/pytorch:24.10-py3 AS builder
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Stage 2: runtime
FROM nvcr.io/nvidia/pytorch:24.10-py3
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages
COPY app/ ./app/
ENV HF_HOME=/models \
    TRANSFORMERS_OFFLINE=0 \
    NCCL_DEBUG=INFO \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD curl -f http://localhost:8000/health || exit 1
USER 1000
CMD ["python","-m","app.server"]
```

**Notes:**
- Long `start-period` for the healthcheck — model load can take minutes.
- `PYTHONUNBUFFERED=1` so logs flush.
- HF cache mounted into `/models` (a volume, not baked in).

---

<a name="k8s-mental"></a>
## 4. Kubernetes — Mental Model

You don't need to know every CRD, but the building blocks:

| Resource | Role |
|---|---|
| **Pod** | One or more containers co-scheduled; smallest unit. |
| **Deployment** | Stateless replica set you scale up/down. |
| **StatefulSet** | Pods with identity + stable storage (e.g., a vector DB). |
| **Service** | Stable in-cluster IP/DNS for a set of pods. |
| **Ingress / Gateway** | External HTTP routing into Services. |
| **ConfigMap / Secret** | Config and secrets injected into pods. |
| **HPA / KEDA** | Autoscalers based on CPU/GPU/custom metrics/queue depth. |
| **Job / CronJob** | Batch tasks (eval runs, embedding backfills). |
| **PVC / StorageClass** | Persistent volumes for model caches. |
| **NodePool / Karpenter** | Pools of nodes; Karpenter / Cluster Autoscaler adds nodes on demand. |
| **CRDs / Operators** | KServe, NIM Operator, NVIDIA GPU Operator etc. |

A typical LLM serving deployment is just a **Deployment** of `N` GPU pods behind a **Service** behind an **Ingress**, autoscaled by **HPA/KEDA**, with model weights on a shared PVC or pulled from object storage at startup.

---

<a name="gpu"></a>
## 5. GPU Scheduling on Kubernetes

### Requesting GPUs
```yaml
resources:
  limits:
    nvidia.com/gpu: 1
nodeSelector:
  cloud.google.com/gke-accelerator: nvidia-l4   # or AKS / EKS equivalents
```

The **NVIDIA GPU Operator** installs the driver, container runtime, and device plugin so the cluster understands `nvidia.com/gpu`.

### Sharing a GPU across pods (when you have few GPUs)
- **MIG** (Multi-Instance GPU) — A100/H100/H200 hardware partitions; each MIG slice looks like a small GPU. Strict isolation.
- **Time-slicing** — software round-robin; lower isolation; OK for dev / inference of tiny models.
- **MPS** (Multi-Process Service) — multi-tenant CUDA context sharing; harder to set up; rare in prod.

### Multi-GPU per pod
For models bigger than one GPU you need `tensor_parallel_size > 1` and the pod requests multiple GPUs that are physically on the same node. Use **node selectors** for NVLink/topology.

### Common gotchas
- **Pod stuck pending** = GPU node pool exhausted. Karpenter or Cluster Autoscaler must be configured for the right SKUs.
- **Driver/CUDA mismatch** — host driver must be ≥ container CUDA toolkit minor version. The GPU Operator manages this.
- **Cold start** — pulling a 30 GB image plus 60 GB of model weights on cold spin is *minutes*. Pre-pull on the node (DaemonSet) or use shared volumes.

---

<a name="autoscale"></a>
## 6. Autoscaling LLM Workloads (HPA, KEDA, Karpenter)

### What metric to scale on?
- **CPU/RAM** — useless for GPU pods; the bottleneck is GPU.
- **GPU utilization** — better. Exposed by DCGM exporter → Prometheus → KEDA.
- **Queue depth / in-flight requests** — the *best* metric for LLM serving. Latency holds while you have headroom; spikes when you don't.
- **Time-to-first-token p95** — quality SLO; scale up before users notice.

### KEDA recipe
KEDA (Kubernetes Event-Driven Autoscaler) lets you scale on custom metrics — Prometheus query, queue depth, etc.

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-llama
spec:
  scaleTargetRef:
    name: vllm-llama
  minReplicaCount: 1
  maxReplicaCount: 12
  triggers:
  - type: prometheus
    metadata:
      serverAddress: http://prometheus.monitoring:9090
      query: avg_over_time(vllm_pending_requests[1m])
      threshold: "8"
```

### Karpenter / Cluster Autoscaler
Pods scale fast; *nodes* take 60–180s to provision. Pre-warm a small floor of GPU nodes. **Spot/Preemptible GPUs** can cut cost 60–80% but need graceful-shutdown handling — LLMs are stateless during a request, so you can drain mid-flight gracefully if requests are bounded.

### Scale-to-zero
For low-traffic models: KEDA scales to zero between requests; first request triggers a cold start. Acceptable for dev/internal tools; not for user-facing chat unless you accept multi-minute first-token latency.

---

<a name="serving"></a>
## 7. Serving Frameworks on Kubernetes

| Framework | When |
|---|---|
| **vLLM** (raw Deployment + Service) | Default open-source LLM serving. Simple, fast, multi-LoRA, OpenAI-compatible. |
| **Hugging Face TGI** | Alternative; tight HF integration. |
| **NVIDIA NIM** | Vendor-packaged optimized inference (TensorRT-LLM under the hood) + a NIM Operator. Best per-GPU throughput, paid. |
| **KServe** | K8s-native model-serving CRD. Multi-framework (sklearn/PyTorch/TF/transformers). Mature ecosystem (Istio-based). |
| **BentoML / OpenLLM** | DX-friendly model serving with built-in Bento OCI bundles and adapters. |
| **Triton Inference Server** | Multi-framework, multi-model, with ensemble pipelines and dynamic batching. Heavy but very capable. |
| **Ray Serve** | If you already run Ray; flexible Python-native deployment graph. |

**Default 2026 recipe for self-hosted LLMs:** a `Deployment` of `vllm/vllm-openai` pods, OpenAI-compatible endpoint, KEDA scaling on queue depth, Karpenter adding GPU nodes from a spot pool. Add Triton or NIM if you need extreme throughput per GPU.

---

<a name="infra"></a>
## 8. Storage, Secrets & Networking

### Storage
- **Model weights on a fast read-only PVC** (e.g., a ReadOnlyMany NFS/EFS/Azure Files) shared across pods. Pods start up reading the same weights — no per-pod re-download.
- **Or** pull from object storage at startup with `aria2c` / `s5cmd` (parallel), verify sha256.
- **Hugging Face cache** mounted as `HF_HOME` to a persistent volume.

### Secrets
- **External Secrets Operator** + cloud secret store (Azure Key Vault / AWS Secrets Manager / GCP Secret Manager).
- **Workload Identity** (GKE) / **Pod Identity** (EKS) / **Azure AD Workload Identity** (AKS) — pods authenticate to cloud APIs via a federated identity, no static keys.

### Networking
- **Service mesh** (Istio / Linkerd) for mTLS between services, traffic-splitting, observability.
- **Ingress / Gateway API** for external HTTP, with **WAF** in front.
- **NetworkPolicies** — default deny; allow only known peer pods.
- **Egress** controlled; LLM pods rarely need internet. If they call external APIs, route through an egress proxy with allowlists.

---

<a name="patterns"></a>
## 9. Practical Deployment Patterns

| Pattern | Description |
|---|---|
| **API tier + GPU tier separation** | API pods (CPU, scale aggressively, cheap) call GPU pods (expensive, scale conservatively). API does prompt building, retrieval, validation, output filtering. |
| **One base model + many LoRA adapters** | Single vLLM Deployment, adapters loaded on demand via `LoRARequest` — see [parameter-efficient-tuning-methods.md](parameter-efficient-tuning-methods.md). |
| **Canary via traffic split** | Two Deployments behind one Service, weighted routing (Istio VirtualService / Gateway API). Or two Argo Rollouts revisions. |
| **Shadow deployment** | Mirror a % of traffic to a new model version, drop response, log it for offline eval. |
| **Tenant-aware routing** | Header-based router selects the LoRA adapter or the prompt version for each tenant. |
| **Batch + Online split** | Batch nightly jobs in CronJobs on spot/preemptible GPUs; online traffic on reserved GPUs. |
| **Hot/cold model tiering** | Popular models always loaded; rare models scale-to-zero with cold-start tolerance. |
| **Per-tenant isolation** | Namespace per tenant + RBAC + NetworkPolicy + resource quotas. |

---

<a name="pitfalls"></a>
## 10. Cost & Operational Pitfalls

- **Idle GPUs are very expensive.** Pack adapters onto shared base models, use scale-to-zero for low-traffic models, use spot GPUs where workloads tolerate preemption.
- **Cold start is the silent killer.** A 30 GB image + 60 GB of weights = 5+ min boot. Mitigations: pre-pulled images on the node (`spec.imagePullPolicy: IfNotPresent` plus a DaemonSet that warms images), shared model PVC, larger minReplicas floor.
- **OOMKills with no clue.** Set proper `requests`/`limits`; monitor with `kube_pod_oom_killed_total`; tune vLLM `--gpu-memory-utilization`.
- **NCCL / multi-GPU instability.** Topology matters — NVLink vs PCIe; set `NCCL_TOPO_FILE` correctly. Use the GPU Operator and DCGM.
- **Driver upgrades stuck pods.** Drain carefully; GPU pods don't always restart cleanly.
- **Logs at scale.** Stream LLM token logs cost a fortune in Splunk/Datadog. Sample, structure, route to cheaper storage.
- **PII in logs.** LLM request bodies often contain PII; redact at the sidecar (Presidio or app-level) before they reach observability.
- **Secrets leakage.** Never log model API keys; envvars are visible to anyone with pod-exec.

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Docker basics
- 📖 [Docker official docs](https://docs.docker.com/)
- 🎓 [Docker — "Getting Started" tutorial](https://docs.docker.com/get-started/)
- 📦 [Best practices for writing Dockerfiles](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)

### Kubernetes basics
- 📖 [Kubernetes official docs](https://kubernetes.io/docs/home/)
- 🎓 [Kubernetes by Example](https://kubernetesbyexample.com/)
- 🎓 [Free Linux Foundation course — "Intro to Kubernetes"](https://training.linuxfoundation.org/training/introduction-to-kubernetes/)
- 📖 [Helm docs](https://helm.sh/docs/)

### GPU on Kubernetes
- 📦 [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/index.html)
- 📦 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/index.html)
- 📦 [MIG (Multi-Instance GPU) docs](https://docs.nvidia.com/datacenter/tesla/mig-user-guide/)
- 📦 [DCGM Exporter (GPU metrics)](https://github.com/NVIDIA/dcgm-exporter)

### Autoscaling
- 🚀 [KEDA docs](https://keda.sh/)
- 🚀 [Karpenter (AWS) docs](https://karpenter.sh/)
- 🚀 [Cluster Autoscaler (GKE/AKS/EKS)](https://github.com/kubernetes/autoscaler/tree/master/cluster-autoscaler)

### Serving frameworks
- 🤖 [vLLM docs](https://docs.vllm.ai/)
- 🤖 [Hugging Face TGI](https://huggingface.co/docs/text-generation-inference/index)
- 🤖 [KServe docs](https://kserve.github.io/website/)
- 🤖 [NVIDIA NIM](https://docs.nvidia.com/nim/large-language-models/latest/introduction.html)
- 🤖 [BentoML / OpenLLM](https://docs.bentoml.com/)
- 🤖 [Ray Serve](https://docs.ray.io/en/latest/serve/index.html)
- 🤖 [NVIDIA Triton Inference Server](https://github.com/triton-inference-server/server)

### Managed K8s
- ☁️ [AWS EKS](https://docs.aws.amazon.com/eks/)
- ☁️ [Azure AKS](https://learn.microsoft.com/azure/aks/)
- ☁️ [Google GKE](https://cloud.google.com/kubernetes-engine/docs)

### Books worth a skim
- 📚 [Kubernetes Up & Running (Hightower, Burns, Beda)](https://www.oreilly.com/library/view/kubernetes-up-and/9781098110192/)
- 📚 [The Kubernetes Book (Nigel Poulton)](https://nigelpoulton.com/books/)

### Related files in this repo
- [mlops-for-llms.md](mlops-for-llms.md)
- [inference-cost-optimization.md](inference-cost-optimization.md) — what runs *inside* these pods
- [azure-ai-services.md](azure-ai-services.md) — Azure-specific managed alternatives

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: How do you containerize an LLM serving stack?**
A: Base image from NVIDIA PyTorch or directly the serving framework image (vLLM, TGI). Don't bake model weights into the image; mount via PVC or pull at startup from object storage with hash verification. Multi-stage build, pinned dep digests, non-root user, image scanned, healthcheck with a long start period for warm-up.

**Q: How do you request and isolate GPUs in K8s?**
A: NVIDIA GPU Operator on the cluster exposes `nvidia.com/gpu` as a schedulable resource. Pods request it under `limits`. For shared use: MIG on A100/H100 for hardware isolation, time-slicing for soft isolation, or single-pod-per-GPU when the model is large.

**Q: How do you autoscale an LLM service?**
A: CPU/RAM is useless; scale on **queue depth or in-flight requests** via KEDA + Prometheus (DCGM exporter for GPU metrics). Karpenter or Cluster Autoscaler provisions GPU nodes from a spot pool. Floor of N pods to avoid cold starts; scale to zero only for non-realtime workloads.

**Q: Spot/preemptible GPUs — when and how?**
A: Cheap (60–80% off), but interruptible. Safe when requests are bounded (< 60s), responses idempotent, and you handle graceful drain. Mix: reserved GPUs for online, spot for batch jobs (eval runs, embedding backfills, fine-tuning).

**Q: How do you do canary or A/B deploys for LLMs?**
A: Two Deployments behind a Service with traffic split via Istio VirtualService / Gateway API / Argo Rollouts. Tag every trace with the variant. Shadow before canary — mirror traffic to the new version, drop response, compare offline.

**Q: How do you handle huge model weights at startup?**
A: Either shared **ReadOnlyMany PVC** across pods, or parallel pull from object storage (`s5cmd`, `aria2c`) on startup with SHA verification. Pre-pull images on nodes via DaemonSet to avoid the long pull on cold start.

**Q: KServe vs raw Deployment?**
A: Raw Deployment is simpler; you control everything explicitly. KServe gives you a CRD (`InferenceService`) with built-in autoscaling, traffic split, transformer/predictor split, and multi-framework support. Pick KServe when you want a standard interface across many model types; raw Deployment when you only serve LLMs and need minimum moving parts.

**Q: vLLM vs Triton vs NIM?**
A: vLLM — OSS default, easy, PagedAttention + continuous batching + multi-LoRA, OpenAI API. Triton — multi-framework + ensembles + dynamic batching, heavier. NIM — NVIDIA's commercial, TensorRT-LLM-optimized container with the best per-GPU throughput; pay for it.

**Q: How do you secure the K8s GenAI stack?**
A: Workload Identity (no static keys), External Secrets Operator + cloud secret store, mTLS via service mesh, NetworkPolicy default-deny, egress proxy with allowlist, image signing and scanning, non-root pods, ReadOnly root FS where possible, Pod Security Standards = restricted. Plus Garak/Content Safety at the app layer.

**Q: How do you handle observability?**
A: Logs → Loki / Splunk / Datadog (sampled). Metrics → Prometheus (DCGM for GPU, app metrics for LLM serving). Traces → OpenTelemetry from the API tier including LLM call spans (LangSmith / Langfuse / Arize / App Insights). One trace_id across the user request → retrieval → LLM call → tools → response.

**Q: What's the most underrated K8s skill for LLM serving?**
A: Autoscaler tuning. Default HPA scales too slowly for LLM bursts; KEDA on queue depth + a fast Karpenter node pool with pre-warmed images makes the difference between users waiting 30s and 4 minutes for a cold start.

---

## Cheat-Sheet

```
Docker:
  base: vllm/vllm-openai | nvcr.io/nvidia/pytorch | TGI | NIM
  --gpus all + NVIDIA Container Toolkit
  multi-stage; pin deps; non-root; healthcheck with long start_period
  DON'T bake weights into the image

Kubernetes essentials:
  Deployment + Service + Ingress + HPA/KEDA + PVC
  nvidia.com/gpu via GPU Operator
  MIG for hard share, time-slicing for soft share
  KEDA scales on queue depth / pending requests
  Karpenter / Cluster Autoscaler for GPU node pools (spot + reserved)

Serving frameworks:
  vLLM (default OSS) | TGI | NIM | KServe | BentoML | Triton

Patterns:
  CPU API tier  →  GPU LLM tier (separation)
  One base + many LoRAs (vLLM multi-LoRA)
  Canary via traffic split + shadow before canary
  Spot GPUs for batch; reserved for online

Watch out:
  cold starts (image pull + weight load minutes)
  OOMKills (set GPU mem util)
  idle GPUs cost > engineers
  PII in logs (redact at the sidecar)
```

**Mental model:** *The container is the unit of reproducibility; Kubernetes is the unit of scale. Master the two and you can ship a model anywhere a customer can run a cluster.*
