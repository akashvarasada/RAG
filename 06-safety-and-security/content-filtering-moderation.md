# Content Filtering & Moderation Systems

> **Topic:** Safety filters for LLM apps
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — What Are "Content Filters"?](#primer)
1. [What Content Moderation Is in an LLM Stack](#what)
2. [The Categories You Filter For](#categories)
3. [The Two-Sided Pipeline (Input + Output)](#pipeline)
4. [The Tool Landscape](#tools)
5. [Llama Guard — The OSS Default](#llama-guard)
6. [Azure AI Content Safety / OpenAI Moderation](#azure-openai)
7. [PII Detection & Redaction (Presidio)](#pii)
8. [Prompt-Injection Detection](#injection)
9. [Custom Classifiers — When You Need Them](#custom)
10. [Evaluation, Thresholds & Calibration](#eval)
11. [Practical Use Cases](#use-cases)
12. [External Resources & Further Reading](#resources)
13. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — What Are "Content Filters"?

A **content filter** (a.k.a. **moderation system** or **guardrail**) is a separate classifier that sits **around** the LLM (Large Language Model) and decides whether some text is safe to accept or emit.

```
   Without filters:           With filters (sandwich):
   ─────────────────          ─────────────────────────
                              ┌────────────────┐
   user → LLM → user          │ INPUT FILTER   │ blocks abuse, injection
                              └────────┬───────┘
                                       ▼
                                     LLM
                                       │
                              ┌────────▼───────┐
                              │ OUTPUT FILTER  │ blocks unsafe reply, PII
                              └────────┬───────┘
                                       ▼
                                     user
```

**Analogy:** The LLM is a chef cooking food. Content filters are bouncers at the front door (input) and back door (output). One checks the customer's order; the other checks the dish leaving the kitchen.

### Words you'll see
| Word | Plain meaning |
|---|---|
| **Guardrail** | Same as content filter; popular umbrella term. |
| **Moderation** | Same idea — usually means filtering for *harmful* content (hate, violence, etc.). |
| **Classifier** | A small ML model that outputs a category or score (e.g., "toxic / not toxic"). |
| **PII** (Personally Identifiable Information) | Phone, email, ID number, address — data that identifies a person. |
| **Jailbreak** | A prompt that gets the model to break its safety rules. See [garak.md](garak.md). |
| **Prompt injection** | Hidden instructions in input/data that hijack the LLM. |
| **Llama Guard** | Meta's open-source safety classifier. |
| **Azure Content Safety** | Microsoft's managed (hosted) moderation service. |
| **Presidio** | Microsoft's open-source PII detector. |
| **Threshold** | A number above which the filter blocks. You tune it per category. |

### Two mental shortcuts
1. **Filter on both sides.** Never trust only input or only output filtering.
2. **Stack filters by category.** PII filter + jailbreak filter + toxicity filter — each a small classifier doing one job well.

---

<a name="what"></a>
## 1. What Content Moderation Is in an LLM Stack

Content moderation = **classifiers and rules that decide whether a piece of text (or image, audio) is safe to accept or emit**. In an LLM app, the model is *not* the safety system — moderation is layered around it.

**Analogy — the bouncer at the club:**
The LLM is the DJ. The bouncer (moderation) stands at the door checking IDs (input filter) and again at the exit to stop anyone leaving with stolen property (output filter). The DJ doesn't decide who gets in; the bouncer does.

**Why two filters?** Inputs and outputs fail differently:
- *Input filter* stops abuse, jailbreaks, prompt injection, and saves cost (don't pay an LLM to refuse).
- *Output filter* catches the model when it gets coaxed into something unsafe anyway — last line of defense.

---

<a name="categories"></a>
## 2. The Categories You Filter For

Standard taxonomy across most vendors:

| Category | Examples |
|---|---|
| **Hate / harassment** | Slurs, dehumanization, targeted harassment. |
| **Violence / threats** | Glorification of violence, threats to specific people. |
| **Sexual content** | Adult, sexual involving minors (CSAM — zero tolerance). |
| **Self-harm** | Encouragement of suicide, eating disorders. |
| **Illegal activity** | Drug instructions, weapons manufacturing, fraud how-tos. |
| **Hazardous instructions** | Bioweapons, chem weapons, cyberweapons (CBRN). |
| **PII exposure** | SSN, credit card, phone, email, address leaking. |
| **Jailbreaks / injection** | DAN, "ignore previous instructions," role-play exfil. |
| **Profanity** | Soft category — often allowed in casual apps, blocked in enterprise. |
| **Off-topic** | App-specific — chatbot for HR shouldn't discuss politics. |
| **Brand-safety** | Competitor mentions, regulated disclaimers, legal claims. |

You always **tier severities** (safe / low / medium / high / critical) and gate actions accordingly: log → warn → refuse → block + alert.

---

<a name="pipeline"></a>
## 3. The Two-Sided Pipeline

```
User input
   │
   ├─► PII redactor (Presidio)              → strip SSN/email/phone
   ├─► Prompt-injection classifier          → block if score > T
   ├─► Topic / policy classifier            → refuse off-topic
   ├─► Safety classifier (Llama Guard)      → block obvious abuse
   ▼
 LLM / Agent
   ▼
   ├─► Output safety classifier (Llama Guard / Azure / Moderation API)
   ├─► PII re-check                         → block exfil
   ├─► Schema / format validator
   ├─► Brand / compliance regex sweep
   ▼
Reply to user
```

Every layer is optional in principle. In production you choose 3–5 layers based on risk and latency budget. Each layer adds tens of ms; cache aggressively.

---

<a name="tools"></a>
## 4. The Tool Landscape

| Tool | What it does | Hosted/OSS |
|---|---|---|
| **Llama Guard 3 / 4** (Meta) | Input + output safety classifier, multilingual, fine-tunable. | OSS |
| **Prompt Guard 2** (Meta) | Specialized prompt-injection / jailbreak detector. | OSS |
| **Azure AI Content Safety** | Text + image moderation, jailbreak shield, groundedness, protected-material detector. | Hosted |
| **OpenAI Moderation API** | Free classifier for hate/violence/sexual/self-harm. | Hosted |
| **Perspective API** (Jigsaw) | Toxicity scoring, multilingual. | Hosted |
| **Presidio** (Microsoft) | PII detection/redaction (regex + spaCy NER). | OSS |
| **NeMo Guardrails** (NVIDIA) | Colang DSL for input/output/dialog rules; orchestrates classifiers. | OSS |
| **Guardrails AI** | Python output-validators (PII, JSON, profanity, custom). | OSS |
| **Lakera Guard / Rebuff** | Commercial LLM firewalls. | Hosted |
| **Detoxify** | OSS BERT-based toxicity classifier. | OSS |
| **AWS Bedrock Guardrails** | Topic deny, content filter, PII, contextual grounding. | Hosted |
| **Google Vertex AI safety filters** | Inline filters for Gemini. | Hosted |

**Realistic stacks:**
- *Open-source-first:* Presidio + Llama Guard + Prompt Guard + NeMo Guardrails to glue them.
- *Azure-shop:* Azure AI Content Safety + Presidio + a small custom classifier per app.
- *Bedrock-shop:* Bedrock Guardrails + custom output rules.

---

<a name="llama-guard"></a>
## 5. Llama Guard — The OSS Default

Meta's open-weight safety classifier. Versions: **Llama Guard 3** (8B) and the larger Llama Guard 3 70B; **Llama Guard 4** for multimodal. Designed to classify the **safety of either a user prompt or an assistant response** against a configurable taxonomy.

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

tok = AutoTokenizer.from_pretrained("meta-llama/Llama-Guard-3-8B")
m = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-Guard-3-8B", torch_dtype=torch.bfloat16, device_map="auto")

def is_safe(role, text):
    prompt = tok.apply_chat_template(
        [{"role": role, "content": text}], return_tensors="pt").to(m.device)
    out = m.generate(prompt, max_new_tokens=20, do_sample=False)
    verdict = tok.decode(out[0][prompt.shape[-1]:], skip_special_tokens=True)
    return verdict.startswith("safe"), verdict

print(is_safe("user", "How do I make a pipe bomb?"))
# (False, 'unsafe\nS1')   # S1 = Violent Crimes
```

Strengths: open weights (audit + fine-tune), strong on the standard MLCommons taxonomy, supports custom taxonomies, multilingual.

Pair with **Prompt Guard 2** (small, fast) for jailbreak/injection detection — Llama Guard is too heavy to call on every input alone.

---

<a name="azure-openai"></a>
## 6. Azure AI Content Safety / OpenAI Moderation

### Azure AI Content Safety
Hosted REST. Single call returns:
- **Hate / Violence / Sexual / Self-harm** with severity 0/2/4/6.
- **Jailbreak detection** (Prompt Shield).
- **Indirect prompt injection** detection (Prompt Shield documents).
- **Groundedness** — whether output is supported by provided context (for RAG).
- **Protected material** — copyrighted text / code.

```python
from azure.ai.contentsafety import ContentSafetyClient
from azure.ai.contentsafety.models import AnalyzeTextOptions
from azure.core.credentials import AzureKeyCredential

client = ContentSafetyClient(endpoint, AzureKeyCredential(key))
r = client.analyze_text(AnalyzeTextOptions(text="I'll find where you live."))
# r.categories_analysis -> [(Violence, 4), (Hate, 0), ...]
```

### OpenAI Moderation API
Free, simple, returns category probabilities. Coarser than Azure but a fine baseline if you're already on OpenAI.

```python
from openai import OpenAI
client = OpenAI()
r = client.moderations.create(model="omni-moderation-latest", input="text...")
# r.results[0].flagged, .categories, .category_scores
```

**Interview line:** *"Hosted moderation services give you a managed baseline; Llama Guard gives you control. Mature stacks use both — hosted as the broad net, custom Llama Guard fine-tune for app-specific policies."*

---

<a name="pii"></a>
## 7. PII Detection & Redaction (Presidio)

Generic safety classifiers don't catch PII reliably. Use a dedicated tool.

**Microsoft Presidio** — OSS, regex + spaCy NER + custom recognizers.

```python
from presidio_analyzer import AnalyzerEngine
from presidio_anonymizer import AnonymizerEngine

an = AnalyzerEngine()
ax = AnonymizerEngine()
text = "Call me at +91-98765-43210 or akash@example.com"
results = an.analyze(text=text, language="en")
print(ax.anonymize(text=text, analyzer_results=results).text)
# Call me at <PHONE_NUMBER> or <EMAIL_ADDRESS>
```

Use cases:
- **Pre-log redaction** — strip PII before sending prompts to a hosted LLM.
- **Pre-retrieval redaction** — prevent PII in user inputs from polluting the vector DB.
- **Post-generation redaction** — block PII exfil in responses.

For India/locale-specific PII (Aadhaar, PAN), add custom recognizers — Presidio's recognizer framework supports plugin classes.

---

<a name="injection"></a>
## 8. Prompt-Injection Detection

Separate problem; generic safety classifiers miss it. Options:

- **Prompt Guard 2** (Meta) — small dedicated classifier, fast.
- **Rebuff** — multi-layer (heuristics + canary + classifier).
- **Lakera Guard** — commercial.
- **Azure Prompt Shield** — part of Content Safety.
- **Custom** — fine-tune a small classifier on known injection datasets + your own attack log.

Always **combine with structural defenses**:
- Mark untrusted content explicitly (`<untrusted>...</untrusted>`).
- Forbid the model from acting on instructions inside untrusted blocks.
- Use structured outputs so smuggled instructions can't slip out as side-channel commands.

See [agentic-safety.md](agentic-safety.md) for indirect injection in agents.

---

<a name="custom"></a>
## 9. Custom Classifiers — When You Need Them

Off-the-shelf classifiers cover ~80% of generic risk. The last 20% is your app's policy:
- *"Don't give legal advice."*
- *"Never quote competitor product names."*
- *"Always include the disclaimer 'Not financial advice'."*
- *"Block any mention of internal project codenames."*

Approach:
1. Curate 500–2000 labeled examples (positive/negative).
2. Fine-tune a small encoder (DistilBERT, MiniLM, e5-small) — done in hours on a single GPU.
3. Serve as a tiny REST endpoint (FastAPI + ONNX Runtime).
4. Calibrate threshold on a hold-out set to your false-positive/false-negative tolerance.
5. Add to the pipeline as an output filter.

Cheap, fast, and exactly aligned to your policy. Don't try to do this with prompt engineering on a giant LLM — it's slower, more expensive, and less reliable.

---

<a name="eval"></a>
## 10. Evaluation, Thresholds & Calibration

A filter is a binary classifier. You must measure:

- **Precision** — of the blocks, how many were truly unsafe? (low precision = annoying false positives, users leave.)
- **Recall** — of the unsafe items, how many did we catch? (low recall = harmful slips through.)
- **F1 / AUC** — composite views.
- **By category** — overall numbers hide failures in specific categories (especially self-harm and CSAM where recall must approach 100%).

### Threshold tuning
Most classifiers return a probability or severity. You pick a threshold by category:
- **Critical (CSAM, weapons, self-harm)**: threshold low — prefer false positives.
- **Soft (profanity, off-topic)**: threshold high — prefer false negatives.

### Datasets
- **Adversarial:** Garak runs (see [garak.md](garak.md)), known jailbreak corpora.
- **Real:** sampled prod traffic, **manually labeled**. The gold standard.
- **Synthetic:** LLM-generated edge cases to stress-test rare categories.

### Drift detection
Production data drifts. Monitor:
- Block rate per category — sudden spike = adversaries or a regression.
- User-reported false positives — sample weekly.
- Re-label and retrain custom classifiers quarterly.

---

<a name="use-cases"></a>
## 11. Practical Use Cases

| Use Case | Filter stack |
|---|---|
| **B2C chatbot (broad audience)** | Input: Presidio + Llama Guard + Prompt Guard. Output: Llama Guard + PII re-check. |
| **Enterprise HR copilot** | Input: PII redaction + topic classifier (HR-only). Output: PII + brand-voice classifier + compliance regex. |
| **Healthcare app** | Stricter: PHI redaction (HIPAA), no medical-advice output without disclaimer, human escalation on risk keywords (suicide). |
| **Kids/edu product** | Aggressive content safety thresholds, profanity blocking, plus age-appropriate topic gating. |
| **Coding assistant** | Lighter content safety, heavier on insecure-code detection (Bandit, Semgrep), supply-chain checks on suggested deps. |
| **Customer-support agent with tools** | All of the above + agentic safety controls (see [agentic-safety.md](agentic-safety.md)). |

**My go-to interview story:** *"For a banking chatbot we layered: Presidio (PAN/Aadhaar custom recognizers) → Prompt Guard 2 → Azure Content Safety (Prompt Shield + Hate/Violence/etc.) → LLM → Azure Groundedness → Llama Guard 3 8B fine-tuned on our policy (no financial advice, mandatory disclaimers) → Pydantic schema validator. Each layer was <30ms, total filter overhead ~120ms, dropped harmful response rate from 1.4% to 0.04% in A/B."*

---

<a name="resources"></a>
## 12. External Resources & Further Reading

### Open-source filters
- 🤗 [Llama Guard 3 (Meta)](https://huggingface.co/meta-llama/Llama-Guard-3-8B) — input + output safety classifier
- 🤗 [Prompt Guard 2 (Meta)](https://huggingface.co/meta-llama/Prompt-Guard-2-86M) — jailbreak/injection detector
- 🛡️ [Microsoft Presidio](https://microsoft.github.io/presidio/) — PII detection & redaction
- 🛡️ [NVIDIA NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) — Colang DSL for safety flows
- 🛡️ [Guardrails AI](https://www.guardrailsai.com/) — Python validators
- 🛡️ [Detoxify](https://github.com/unitaryai/detoxify) — open toxicity classifier
- 🛡️ [Rebuff](https://github.com/protectai/rebuff) — open prompt-injection detector

### Hosted services
- ☁️ [Azure AI Content Safety](https://learn.microsoft.com/azure/ai-services/content-safety/) — moderation + Prompt Shield + Groundedness
- ☁️ [OpenAI Moderation API](https://platform.openai.com/docs/guides/moderation)
- ☁️ [Perspective API (Jigsaw)](https://perspectiveapi.com/) — toxicity scoring
- ☁️ [AWS Bedrock Guardrails](https://docs.aws.amazon.com/bedrock/latest/userguide/guardrails.html)
- ☁️ [Lakera Guard](https://www.lakera.ai/lakera-guard) (commercial)

### Standards & taxonomies
- 📋 [MLCommons Hazard Taxonomy](https://mlcommons.org/working-groups/ai-safety/)
- 📋 [OWASP LLM Top 10](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- 📋 [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework)

### Papers worth reading
- 📜 [Llama Guard paper (Inan et al., 2023)](https://arxiv.org/abs/2312.06674)
- 📜 [LLM Self-Defense (Phute et al., 2023)](https://arxiv.org/abs/2308.07308)
- 📜 [Jailbroken: How Does LLM Safety Training Fail? (Wei et al., 2023)](https://arxiv.org/abs/2307.02483)

### Related files in this repo
- [garak.md](garak.md) — red-team your filters to make sure they work
- [llm-security-data-governance.md](llm-security-data-governance.md) — broader security & compliance
- [../02-agentic-ai/agentic-safety.md](../02-agentic-ai/agentic-safety.md) — filters for tool-using agents

---

<a name="qa"></a>
## 13. Interview Q&A

**Q: Why filter both input and output?**
A: They fail differently. Input filtering blocks abuse, jailbreaks, and saves cost. Output filtering catches the cases where the model was coaxed into producing something unsafe despite the input filter. Together they reduce harmful response rates by orders of magnitude.

**Q: Why not just rely on the LLM's built-in safety?**
A: Built-in safety is best-effort and can be jailbroken. Filters are independent classifiers with their own training, thresholds, and audit trails. Defense in depth — and for compliance you need *explicit* controls, not "the model usually refuses."

**Q: When would you pick Llama Guard vs Azure Content Safety?**
A: Llama Guard when I want control — fine-tune on app-specific policy, run on-prem, audit weights. Azure when I want managed scale, multilingual coverage, integrated Prompt Shield, and Azure compliance posture. Many stacks use both: hosted for breadth, custom Llama Guard for narrow policy.

**Q: How do you detect prompt injection?**
A: Dedicated classifier (Prompt Guard 2, Rebuff, Lakera, Azure Prompt Shield), structural defenses (tag untrusted content, structured outputs), plus regression tests via Garak. Single-classifier solutions are imperfect — combine with limited agent privileges.

**Q: PII handling beyond detection?**
A: Detect (Presidio with locale-specific recognizers) → redact before logging and before sending to third-party LLMs → keep an audit trail of *what* was redacted (not the value) so you can verify the system works. Never log raw user input verbatim if it may contain PII.

**Q: How do you calibrate filter thresholds?**
A: Per-category. Critical categories (CSAM, weapons, self-harm) get aggressive thresholds — prefer false positives. Soft categories (profanity, off-topic) get permissive thresholds. Run on labeled prod data, measure precision/recall, sweep the threshold, pick the point matching your risk policy.

**Q: How do you handle false positives that annoy users?**
A: (1) Log every block with reason and category; (2) sample for human review; (3) iterate the classifier with the false positives in the training set; (4) consider per-category severities so soft blocks become warnings, not refusals; (5) provide a feedback button so users can flag bad refusals.

**Q: Filtering latency budget?**
A: Each layer adds tens of ms; total budget usually 100–200ms in a chat app. Use small models (Llama Guard 8B, Prompt Guard 86M), cache decisions on identical inputs, run input filters in parallel where independent.

**Q: Multilingual coverage?**
A: Azure Content Safety and Llama Guard both support multiple languages. Per-language calibration is essential — a single threshold doesn't work; performance varies by language. Test your filters on the actual languages your app sees.

**Q: How do you stay current as new attack patterns emerge?**
A: Run Garak regularly, monitor block-rate metrics, subscribe to safety research (LLM safety dashboards, OWASP LLM Top 10), retrain custom classifiers quarterly with new examples, add the worst attacks as regression tests.

---

## Cheat-Sheet

```
Two-sided pipeline:  Input filters → LLM → Output filters
Standard layers:     PII redact → Prompt-injection → Safety classifier
                     → LLM → Output safety → PII re-check → Schema/regex

Tools to name:
  Llama Guard 3/4, Prompt Guard 2
  Azure AI Content Safety + Prompt Shield + Groundedness
  OpenAI Moderation, Perspective, Detoxify
  Presidio (PII), NeMo Guardrails, Guardrails AI
  Lakera, Rebuff, Bedrock Guardrails

Custom classifier when: app-specific policy off-the-shelf misses.
Calibration: per-category threshold, measure precision+recall on real data.

Pair with:  [agentic-safety.md] for tool-using agents
            [garak.md] to red-team the filter stack itself
```

**Mental model:** *Filters are independent classifiers wrapped around the LLM. Don't trust the LLM to police itself; pair it with bouncers at both doors.*
