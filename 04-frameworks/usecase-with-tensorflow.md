# TensorFlow — Use Cases for a GenAI Engineer

> **Topic:** TensorFlow / Keras / TF-Serving
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — What Even Is TensorFlow?](#primer)
1. [Where TensorFlow Sits in 2026](#where)
2. [TensorFlow vs PyTorch — Honest Comparison](#vs-pytorch)
3. [When You'd Actually Reach for TF as a GenAI Engineer](#when)
4. [Use Case 1 — Production-grade Embedding & Classifier Microservice](#uc1)
5. [Use Case 2 — On-device / Edge Inference (TFLite)](#uc2)
6. [Use Case 3 — TF-Hub / Keras-NLP Quick Wins](#uc3)
7. [Use Case 4 — Large-scale Training on TPUs](#uc4)
8. [Use Case 5 — TF-Serving for Multi-Model REST/gRPC](#uc5)
9. [Use Case 6 — TFX for Production ML Pipelines](#uc6)
10. [Interop with PyTorch / Hugging Face](#interop)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — What Even Is TensorFlow?

**TensorFlow (TF)** is Google's deep-learning library. Like PyTorch, it lets you build/train/serve neural networks on GPUs (Graphics Processing Units) and TPUs (Tensor Processing Units — Google's custom AI chips).

```
   The two big AI frameworks
   ──────────────────────────────────────────────
   PyTorch (Meta)      →  loved by researchers; the default for modern LLMs
   TensorFlow (Google) →  strongest where DEPLOYMENT is constrained:
                            mobile (TFLite), browser (TF.js), TPUs, edge,
                            and big enterprise estates already on TF
```

### Words you'll see, in plain English
| Word | Plain meaning |
|---|---|
| **Tensor** | A multi-dimensional array. Same idea as PyTorch — different library. |
| **Keras** | The friendly high-level API. Keras 3 runs on TF, PyTorch, *or* JAX backends. |
| **TFLite** | TF for mobile/embedded — runs the model on a phone or microcontroller. |
| **TF.js** | TF for the browser — model runs client-side in JavaScript. |
| **TF-Serving** | A production server for multiple TF models via REST/gRPC. |
| **TFX** | TensorFlow Extended — end-to-end ML pipeline framework (data validation → train → eval → deploy). |
| **TPU** | Tensor Processing Unit — Google's custom AI chip. Most ergonomic from TF. |
| **SavedModel** | TF's standard packaging format — a directory you can serve or convert. |
| **JAX** | Google's newer numerical library. Has taken over much of what TF was used for in research. |

### Honest take for a GenAI engineer in 2026
You'll mostly write **PyTorch** for LLM work. You'll touch TF when the **deployment target dictates** — mobile, browser, edge, or an existing TF-Serving estate. Treat this page as a "know enough to talk competently" guide.

Brand new? Start with [TF's beginner quickstart](https://www.tensorflow.org/tutorials/quickstart/beginner).

---

<a name="where"></a>
## 1. Where TensorFlow Sits in 2026

PyTorch dominates LLM **research** and most modern fine-tuning. TensorFlow has lost share there. But TF is still strong in:

- **Production inference** (TF-Serving, TFLite, TF.js — proven, mature, multi-platform).
- **On-device / edge** (mobile, microcontrollers, browsers — TFLite & TF.js are best-in-class).
- **TPUs** — Google's accelerators are most ergonomic from TF (though JAX has taken much of this).
- **Established enterprise stacks** (Google Cloud Vertex AI is TF-friendly, legacy classifiers in TF.estimator).
- **TFX pipelines** for governed end-to-end ML.

**Analogy — the family minivan vs the sports car:**
PyTorch is the sports car researchers love (fast iteration, dynamic). TensorFlow is the family minivan that's been doing the school run for 10 years — less exciting, but every accessory exists, the warranty is solid, and it ships kids reliably to school every day.

You should be conversant in TF even if your daily driver is PyTorch — many enterprise codebases (and JD checkboxes) still ask for it.

---

<a name="vs-pytorch"></a>
## 2. TensorFlow vs PyTorch — Honest Comparison

| Dimension | TensorFlow | PyTorch |
|---|---|---|
| Default execution | Eager since TF2; graph via `@tf.function` | Eager; graph via `torch.compile` |
| Research adoption | Minority for LLMs | Majority for LLMs |
| Production tooling | TF-Serving, TFLite, TF.js, TFX — best-in-class breadth | TorchServe, TorchScript, ExecuTorch — younger, catching up |
| Mobile/edge | TFLite is the leader | ExecuTorch + ONNX runtime, improving |
| TPU support | First-class native | Via XLA, slightly more friction |
| API stability | Notorious breakage between TF1↔TF2, Keras 2↔3 | More stable |
| GenAI ecosystem | KerasNLP / KerasCV, decent | Hugging Face, vLLM, all major LLM libs — primary |

**Interview line:** *"PyTorch for training and research. TensorFlow when I need TFLite, TF-Serving, TF.js, or a TFX pipeline — i.e., when the deployment target dictates."*

---

<a name="when"></a>
## 3. When You'd Actually Reach for TF as a GenAI Engineer

1. You need to **deploy a small classifier (PII detector, intent classifier, content filter) on mobile or browser** → TFLite / TF.js.
2. You're shipping into an **existing TF-Serving / Vertex AI estate** and don't get to pick the framework.
3. You're using **TFX** for a regulated end-to-end pipeline (lineage, validation, model registry).
4. You're training **classical tabular models at scale on TPUs** in Google Cloud.
5. A **research repo you need to use is TF-only** (rarer, but happens).
6. You're integrating with **Google's enterprise APIs** (Vertex AI Pipelines, BigQuery ML) that prefer TF artifacts.

For LLM fine-tuning, generation, multimodal RAG — you'll generally use PyTorch + Hugging Face. TF is a complement, not the headline.

---

<a name="uc1"></a>
## 4. Use Case 1 — Production Embedding & Classifier Microservice

**Scenario:** Your RAG pipeline needs a fast in-house **intent classifier** that routes a query to one of 5 retrievers (FAQ, product, billing, etc.). Latency budget: 10ms. Throughput: thousands of QPS.

A 7B LLM is overkill. A distilled BERT classifier in TF, served with TF-Serving on CPU, hits the SLA at a fraction of the cost.

```python
import tensorflow as tf
from transformers import TFAutoModelForSequenceClassification, AutoTokenizer

model_name = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(model_name)
model = TFAutoModelForSequenceClassification.from_pretrained(model_name, num_labels=5)

# ... fine-tune with model.fit on (text, label) data ...

# Save in TF SavedModel format
model.save_pretrained("intent_classifier_tf", saved_model=True)
```

Serve:
```bash
docker run -p 8501:8501 \
  -v /models/intent_classifier_tf:/models/intent/1 \
  -e MODEL_NAME=intent tensorflow/serving
```
gRPC + REST out of the box, batching, versioning, A/B traffic split — all built in.

---

<a name="uc2"></a>
## 5. Use Case 2 — On-Device / Edge Inference (TFLite)

**Scenario:** A mobile app for an insurance agent needs **on-device PII redaction** of customer photos and notes — privacy regulations forbid cloud upload of raw PII.

```python
converter = tf.lite.TFLiteConverter.from_saved_model("pii_model_tf")
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]    # half-precision
tflite_model = converter.convert()
open("pii.tflite", "wb").write(tflite_model)
```

On Android/iOS the same `.tflite` ships in the app bundle and runs in milliseconds. Same workflow for embedded devices (TFLite Micro).

**Why TF here:** TFLite still has the strongest ecosystem for mobile/edge — broader operator coverage, more delegate options (NNAPI, Core ML, GPU, Hexagon), better quantization tooling. PyTorch's ExecuTorch is catching up but isn't there yet for all targets.

---

<a name="uc3"></a>
## 6. Use Case 3 — TF-Hub / Keras-NLP / Keras-CV Quick Wins

**Scenario:** You need a working baseline for a content-moderation classifier *today*.

```python
import keras_nlp

classifier = keras_nlp.models.BertClassifier.from_preset(
    "bert_base_en_uncased", num_classes=2)
classifier.fit(train_ds, validation_data=val_ds, epochs=3)
classifier.predict(["You are amazing!", "I hate you."])
```

Two lines to a strong baseline. KerasNLP and KerasCV ship preset models (BERT, GPT-2, T5, ALBERT, RoBERTa, CLIP-style image-text) with sane training/inference scaffolding. Good for production-shape baselines without leaving the TF ecosystem.

Keras 3 (the current version) supports **PyTorch, TF, and JAX backends** — meaning you can write your model in Keras once and run it on any of the three. Useful for portability.

---

<a name="uc4"></a>
## 7. Use Case 4 — Large-Scale Training on TPUs

**Scenario:** Pre-train or large-scale fine-tune a 1B model on Google Cloud TPUs.

```python
resolver = tf.distribute.cluster_resolver.TPUClusterResolver()
tf.config.experimental_connect_to_cluster(resolver)
tf.tpu.experimental.initialize_tpu_system(resolver)
strategy = tf.distribute.TPUStrategy(resolver)

with strategy.scope():
    model = build_my_model()
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy")

model.fit(distributed_dataset, epochs=10)
```

TPUs are cost-effective for very large training jobs and TF integrates cleanly. (JAX is now Google's most ergonomic TPU front-end; TF is still very usable.) Most teams won't touch this — but if you talk TPU experience at a Google-shop interview, TF is the natural language.

---

<a name="uc5"></a>
## 8. Use Case 5 — TF-Serving for Multi-Model REST/gRPC

TF-Serving's underrated strengths:
- **Built-in model versioning** — drop a new `/2/` folder, it loads alongside `/1/`, you traffic-split.
- **Batching by config** — micro-batches requests at the server for GPU efficiency.
- **gRPC + REST** out of the box.
- **Multi-model** in one server.
- **Hot reload** on artifact change.

For inference workloads that are *not* large generative LLMs (embedding generators, classifiers, rerankers, safety filters), TF-Serving is still excellent and operationally well-understood.

For LLM serving specifically you'd still pick **vLLM / TGI / TensorRT-LLM**, not TF-Serving — see [inference-cost-optimization.md](inference-cost-optimization.md).

---

<a name="uc6"></a>
## 9. Use Case 6 — TFX for Production ML Pipelines

**TFX** (TensorFlow Extended) is Google's end-to-end MLOps framework:

```
ExampleGen → StatisticsGen → SchemaGen → ExampleValidator
   → Transform → Trainer → Evaluator → Pusher
```

Each component is a typed step with lineage tracking. Pairs with **Kubeflow** or **Vertex AI Pipelines** for orchestration; **ML Metadata (MLMD)** for lineage; **TF Data Validation (TFDV)** for schema drift; **TensorFlow Model Analysis (TFMA)** for slice-based evaluation.

Where it shines: regulated/audited environments that need **data validation, lineage, and bias slicing as first-class citizens**. Heavier than MLflow but more governed.

For GenAI specifically, TFX is overkill — pure LLM workflows usually live in lighter stacks (LangSmith / Weights & Biases / MLflow). TFX shows up in mixed pipelines where you have classical ML + LLM components.

---

<a name="interop"></a>
## 10. Interop with PyTorch / Hugging Face

You don't have to commit. Modern stacks mix.

- **Hugging Face Transformers** has TF classes (`TFAutoModelForSequenceClassification` etc.) for many models. Train in either; deploy in either.
- **ONNX** as a neutral interchange — train in PyTorch, convert to ONNX, deploy via ONNX Runtime (CPU/GPU/mobile).
- **Keras 3** can run your model on TF, PyTorch, or JAX backends.
- **Optimum** (HF) bridges to TFLite/ONNX/OpenVINO for deployment.

Typical pragmatic flow: train in PyTorch (research velocity) → export to ONNX or TFLite (production target) → deploy on the target runtime (mobile, edge, TF-Serving).

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Official
- 📖 [TensorFlow Docs](https://www.tensorflow.org/api_docs)
- 🚀 [TensorFlow Tutorials](https://www.tensorflow.org/tutorials)
- 📦 [TF GitHub](https://github.com/tensorflow/tensorflow)
- 🎓 [TensorFlow Developer Certificate study guide](https://www.tensorflow.org/certificate)

### Component-specific
- [Keras 3 Docs](https://keras.io/) — works on TF, PyTorch, JAX
- [KerasNLP](https://keras.io/keras_nlp/) — BERT/GPT-style models
- [KerasCV](https://keras.io/keras_cv/) — vision models
- [TFLite](https://www.tensorflow.org/lite) — mobile/embedded
- [TF.js](https://www.tensorflow.org/js) — browser/Node
- [TF-Serving](https://www.tensorflow.org/tfx/guide/serving)
- [TFX (TensorFlow Extended)](https://www.tensorflow.org/tfx) — production pipelines

### Bridges to other ecosystems
- [Optimum (Hugging Face)](https://huggingface.co/docs/optimum/index) — convert HF models to TFLite/ONNX
- [ONNX (Open Neural Network Exchange)](https://onnx.ai/) — neutral format between PyTorch/TF/runtimes

### Beginner reading
- 🎓 [Deep Learning with Python, F. Chollet (Keras creator) — book](https://www.manning.com/books/deep-learning-with-python-second-edition)
- 🎥 [TensorFlow YouTube channel](https://www.youtube.com/@TensorFlow)

### Related files in this repo
- [usecase-with-pytorch.md](usecase-with-pytorch.md) — the primary framework
- [huggingface-ecosystem.md](huggingface-ecosystem.md) — Optimum bridges HF↔TFLite/ONNX
- [../05-multimodal-and-slms/small-language-models.md](../05-multimodal-and-slms/small-language-models.md) — TFLite shines for on-device SLMs/TLMs

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: When would you prefer TensorFlow over PyTorch?**
A: When the deployment target dictates — TFLite for mobile/edge, TF.js for browser, TF-Serving in an established estate, TFX pipelines for governed end-to-end ML, or TPU-heavy training. For LLM research and most fine-tuning, I default to PyTorch + Hugging Face.

**Q: What's the difference between TFLite and TF.js?**
A: TFLite is for mobile/embedded/edge (Android, iOS, microcontrollers); TF.js runs in the browser or Node. Both convert from SavedModel via quantization and op-set pruning.

**Q: What is `tf.function` and when does it matter?**
A: A decorator that traces a Python function into a tf.Graph for performance. TF2 is eager by default; `@tf.function` re-enables graph execution for hot paths. Matters when you need throughput and graph-level optimizations.

**Q: TF-Serving vs TorchServe vs vLLM?**
A: TF-Serving — mature multi-model server for classifiers/embeddings; great versioning and batching. TorchServe — PyTorch equivalent. vLLM — specialized for LLM serving with PagedAttention, continuous batching, multi-LoRA; not a general-purpose model server.

**Q: What does TFX give you that MLflow doesn't?**
A: First-class data validation (TFDV), lineage (MLMD), and slice-based evaluation (TFMA) as components in a typed pipeline. Heavier, more opinionated. MLflow is simpler tracking + registry.

**Q: How do you quantize a TF model for mobile?**
A: Via `tf.lite.TFLiteConverter` — post-training int8 quantization with a representative dataset; or quantization-aware training for higher accuracy. Optimize for size, latency, or both via `Optimize.DEFAULT`.

**Q: Have you used TPUs?**
A: (If yes) Yes — TPU strategy in TF gives you near-linear scaling on Google Cloud. (If no) Familiar with the workflow — `TPUClusterResolver` + `TPUStrategy` — but mainstream LLM training I do is GPU-based.

**Q: How do you serve a Hugging Face model with TF-Serving?**
A: Load via `TFAutoModel...`, save with `save_pretrained(..., saved_model=True)` which produces a TF SavedModel directory, mount it into TF-Serving via Docker. Wrap any tokenizer logic in a small REST shim (TF-Serving doesn't tokenize).

**Q: Why has PyTorch overtaken TF in GenAI?**
A: Eager-first ergonomics from day one, Hugging Face Transformers anchored on PyTorch, faster research iteration, and PyTorch's `torch.compile` plus the broader CUDA ecosystem (FlashAttention, bitsandbytes, vLLM) consolidated around it. TF's research mindshare eroded.

---

## Cheat-Sheet

```
Reach for TF when the *deployment* dictates:
  - Mobile / edge / browser   → TFLite, TF.js
  - Established TF-Serving estate
  - TFX pipelines (regulated ML governance)
  - TPU-heavy training on Google Cloud

Don't reach for TF when:
  - Training/fine-tuning modern LLMs        (use PyTorch + HF)
  - Serving LLMs                            (use vLLM / TGI)
  - Cutting-edge research repos             (most are PyTorch)

Bridge:
  - HF Transformers has TF classes (TFAutoModel...)
  - Keras 3 runs on PyTorch / TF / JAX backends
  - ONNX is the lingua franca for cross-framework deployment
```

**Mental model:** *Pick the framework that fits the deployment target, not the other way around. TF still rules where the runtime is constrained — mobile, browser, edge, TPU.*
