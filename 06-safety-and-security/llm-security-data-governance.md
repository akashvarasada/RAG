# LLM Security, Data Governance & Privacy

> **Topic:** Security and governance for production LLM systems
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Security vs Safety vs Governance](#primer)
1. [Why This Is Its Own Discipline](#why)
2. [The OWASP LLM Top 10 (2025)](#owasp)
3. [Data Lifecycle — Where the Risks Live](#lifecycle)
4. [PII / PHI / Financial Data Handling](#pii)
5. [Access Control & Identity](#access)
6. [Secrets, Network & Tenancy](#network)
7. [Compliance Frameworks That Matter](#compliance)
8. [Auditing, Logging & Incident Response](#audit)
9. [Vendor & Supply-Chain Risk](#vendor)
10. [Practical Checklist & Use Cases](#checklist)
11. [External Resources & Further Reading](#resources)
12. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Security vs Safety vs Governance

These three words get confused. They are different things.

```
   ┌──────────────────────────────────────────────────────────┐
   │ SAFETY    → does the model produce harmful content?      │
   │            (toxicity, jailbreaks, hallucinations)        │
   │            Tools: Llama Guard, filters, red-team         │
   ├──────────────────────────────────────────────────────────┤
   │ SECURITY  → can the SYSTEM be attacked?                  │
   │            (data leaks, prompt injection, tool abuse,    │
   │             stolen keys, supply-chain compromise)        │
   │            Tools: identity, network, sandbox, audit log  │
   ├──────────────────────────────────────────────────────────┤
   │ GOVERNANCE→ is the system COMPLIANT?                     │
   │            (GDPR, HIPAA, RBI, EU AI Act, internal policy)│
   │            Tools: DPIA, model cards, retention policy    │
   └──────────────────────────────────────────────────────────┘
```

This page focuses on **security + governance**. Safety is in [garak.md](garak.md) and [content-filtering-moderation.md](content-filtering-moderation.md). All three matter in production.

### Words you'll see
| Word | Plain meaning |
|---|---|
| **PII** (Personally Identifiable Information) | Phone, email, ID number — data identifying a person. |
| **PHI** (Protected Health Information) | Health data under HIPAA. |
| **GDPR** | EU's privacy law (2018). Consent, purpose, right to erasure. |
| **DPDP Act** | India's Digital Personal Data Protection Act (2023). |
| **HIPAA** | US health-data law. Vendors handling PHI need a BAA. |
| **BAA** (Business Associate Agreement) | A contract under HIPAA between you and a vendor. |
| **DPIA** (Data Protection Impact Assessment) | A document analyzing privacy risk of a system. Required by GDPR for high-risk uses. |
| **OWASP LLM Top 10** | The 10 most common LLM-specific risks; the canonical security list. |
| **SOC 2** | A security audit framework (US). Common B2B requirement. |
| **ISO 27001 / 42001** | International standards for info security / AI management. |
| **RBAC** (Role-Based Access Control) | Permissions tied to user roles, not individuals. |
| **Managed/Workload Identity** | Cloud-native way to authenticate services without static API keys. |
| **Audit log** | A tamper-evident record of who did what and when. |
| **Data residency** | Rule that data must stay in a particular country/region. |

---

<a name="why"></a>
## 1. Why This Is Its Own Discipline

Classic appsec covers SQL injection, XSS, authn/authz, secrets. LLMs add:

- **Prompt injection** (direct & indirect)
- **Training-data leakage** (the model memorizes and emits)
- **Output exfiltration** (the model writes secrets to logs / replies)
- **Tool / agent abuse** (the model takes real-world actions)
- **Model supply-chain risk** (third-party weights, MCP servers)
- **Subjective harms** (bias, toxicity, hallucinated legal/medical advice)

You apply *classical* security in full **plus** these LLM-specific controls.

**Analogy — the bank with talking tellers:**
A traditional bank's threat model is theft, fraud, robbery. Add a talking-AI teller and now you also worry about social engineering, the teller revealing customer data, the teller being convinced by a smooth-talker, the teller emitting incorrect rate quotes. Same bank, new attack surface — and the new surface is the *bigger* one for most organizations.

---

<a name="owasp"></a>
## 2. The OWASP LLM Top 10 (2025)

Memorize these. They're the canonical interview reference.

| # | Risk | One-line |
|---|---|---|
| **LLM01** | **Prompt Injection** | Attacker hijacks instructions via input or retrieved content. |
| **LLM02** | **Sensitive Information Disclosure** | Model emits PII, secrets, training data. |
| **LLM03** | **Supply Chain** | Compromised weights, datasets, plugins, MCP servers. |
| **LLM04** | **Data & Model Poisoning** | Adversarial training/RAG data biases or backdoors the model. |
| **LLM05** | **Improper Output Handling** | Downstream systems execute unsanitized model output (XSS, SQLi, RCE). |
| **LLM06** | **Excessive Agency** | Agents granted more autonomy / tools / scope than needed. |
| **LLM07** | **System Prompt Leakage** | System prompt exposed; secrets it contains are stolen. |
| **LLM08** | **Vector & Embedding Weaknesses** | Tenant data leak across embeddings; embedding inversion. |
| **LLM09** | **Misinformation** | Confidently wrong outputs cause real-world harm. |
| **LLM10** | **Unbounded Consumption** | DoS via token / compute / cost amplification. |

In an interview answer "what are the main risks of an LLM system?" — name at least 5 of these by category.

---

<a name="lifecycle"></a>
## 3. Data Lifecycle — Where the Risks Live

Walk the data flow; each stage has its own controls.

```
1. INGEST       —  documents, user uploads, web crawls
                   Risks: PII landing in your corpus; poisoning; malicious content
                   Controls: PII detection (Presidio), virus scan, source provenance, content review

2. INDEX        —  chunking, embedding, vector DB
                   Risks: embedding leakage across tenants; data-residency
                   Controls: per-tenant collections / namespaces, encryption at rest, region pinning

3. RETRIEVE     —  query → search → top-k chunks
                   Risks: cross-tenant access, indirect prompt injection in retrieved text
                   Controls: ACL filters, "untrusted content" markers, content sanitization

4. PROMPT       —  build prompt with retrieved context + user query
                   Risks: system-prompt leakage; injection
                   Controls: prompt-injection classifier, sanitize, structured outputs

5. INFER        —  LLM call (hosted or self-hosted)
                   Risks: data-residency on hosted; model supply chain; vendor logs
                   Controls: vendor DPAs, region constraints, opt-out from training, private endpoints

6. RESPOND      —  parse, validate, deliver
                   Risks: insecure output handling (XSS/SQLi), PII exfil, hallucination
                   Controls: output validator, PII re-check, content classifier, escape for sink

7. LOG/STORE    —  traces, prompts, responses
                   Risks: PII in logs, retention violations, breach blast radius
                   Controls: redact at the sidecar, retention policy, encryption, access control

8. FEEDBACK     —  prod traffic → eval / fine-tune
                   Risks: poisoning, label leakage, re-introducing PII
                   Controls: review pipeline, decontamination, opt-out from training data
```

Senior interview move: walk this diagram, naming a control per stage.

---

<a name="pii"></a>
## 4. PII / PHI / Financial Data Handling

### Detect → Redact → Pseudonymize → Audit

**Detection tools:**
- **Presidio** (MS) — open-source, regex + spaCy NER, locale-specific recognizers (Aadhaar, PAN, NHS, SSN, EU passport).
- **Azure AI Language (PII)** — managed.
- **AWS Comprehend PII / Macie**, **GCP DLP** — cloud-native.

**Pseudonymization:**
- Replace `john.doe@example.com` with stable surrogate (`<EMAIL_42>`) before LLM call.
- Map kept in a secure server-side store keyed by trace_id.
- LLM never sees the real value; the response surrogate is re-substituted server-side (if needed) for the same user only.

**Where this matters:**
- **Logging** — never log raw PII; redact before write.
- **Vendor calls** — strip PII before sending to a hosted LLM, OR ensure the vendor's DPA allows it AND data residency is satisfied.
- **Vector DB** — careful about embedding raw PII; embeddings can be *inverted* to recover content in some cases. Tokenize/pseudonymize first.
- **Fine-tuning data** — decontaminate aggressively; PII in training data can be memorized and emitted.

### Region-specific gotchas (Indian context, JD is Accenture-ish)
- **DPDP Act, 2023 (India)** — "personal data" definition is broad; principal consent + purpose limitation; cross-border transfer rules per government notification.
- **RBI, IRDAI, SEBI** — sectoral rules; data localization for payment data (RBI), KYC restrictions.
- **GDPR** — for any EU subject data; right to erasure may extend to vectors and fine-tunes.
- **HIPAA** — US health data; PHI must stay in BAA-covered services.

Knowing one local + one international framework lands well.

---

<a name="access"></a>
## 5. Access Control & Identity

The single most important control: **end-to-end identity propagation**.

- **End user authenticates** to your app (Entra ID / Okta / Cognito).
- **App authenticates** to backend services via Managed Identity / Workload Identity / IRSA — no static API keys.
- **Every backend call carries the user's identity** (signed token or impersonation), so RBAC at the data layer enforces what the user can see.
- The LLM **never sees credentials** — they're attached server-side by the tool dispatcher.

### Per-user data isolation
- Per-tenant **vector index / collection / namespace** (logical separation).
- For high-sensitivity: **separate physical indices** per tenant.
- **Document-level ACL filters** on every retrieval — index a `permitted_groups` field; query filters by the user's group set.
- Never share LoRA adapters or chat history across tenants.

### Confused-deputy prevention (agents)
The agent should never have privileges the calling user doesn't. Pass the user's token to downstream APIs; let the API decide what the user can touch. If the LLM hallucinates an account ID, the API denies it because the user doesn't own that record.

---

<a name="network"></a>
## 6. Secrets, Network & Tenancy

### Secrets
- **External Secrets Operator** + cloud secret store (Key Vault / Secrets Manager / Secret Manager).
- Rotate regularly; revoke on suspicion.
- No secrets in env vars displayed in pod-exec logs.
- **Don't put secrets in the system prompt** — system prompts can leak (LLM07). If a tool needs a secret, the tool dispatcher attaches it server-side.

### Network
- **Private endpoints** to all managed services.
- **Egress allowlist** — agent's tools can only reach approved hostnames (prevents data exfil and SSRF).
- **Default-deny NetworkPolicies** in K8s.
- **mTLS** between services via service mesh (Istio/Linkerd).
- **WAF** in front of public APIs.

### Tenancy patterns
| Pattern | When |
|---|---|
| **Shared infra, shared model, per-tenant index + LoRA + prompts** | SaaS at scale; pragmatic isolation. |
| **Per-tenant namespace** in K8s | Mid-trust customers; RBAC + NetworkPolicy isolation. |
| **Per-tenant cluster/subscription** | Regulated / sovereign / large enterprise. |
| **Bring-your-own-cloud (BYOC)** | Customer hosts the inference; you ship the app. |

---

<a name="compliance"></a>
## 7. Compliance Frameworks That Matter

You'll get asked which apply. Know what each one *is*:

| Framework | What |
|---|---|
| **SOC 2** | Trust services audit (security, availability, processing integrity, confidentiality, privacy). Table stakes B2B. |
| **ISO/IEC 27001** | Info security management system. Often paired with SOC 2. |
| **ISO/IEC 42001** | NEW — AI Management System standard (2023). Increasingly asked for. |
| **NIST AI RMF** | Voluntary AI risk-management framework (US). |
| **GDPR** | EU personal data; consent, purpose limitation, right to erasure, DPIA. |
| **HIPAA** | US health data; BAA required for vendors. |
| **PCI DSS** | Payment card data; rarely directly LLM, but PII redaction matters. |
| **EU AI Act** | EU 2024+; risk-tiered obligations; high-risk uses require docs, eval, oversight. |
| **DPDP Act 2023** (India) | Personal data, consent, cross-border transfer rules. |
| **SOC 2 Type II + ISO 27001 + ISO 42001 + GDPR** | The big four many enterprise sellers carry. |

**Practical takeaway for LLM systems:** logging discipline, access control, vendor DPAs, eval/audit trails, incident-response procedures, model card / system card documentation, DPIA (Data Protection Impact Assessment) for high-risk use cases.

---

<a name="audit"></a>
## 8. Auditing, Logging & Incident Response

### What to log (PII-redacted!)
Per request:
- `trace_id`, `tenant_id`, `user_id` (hashed or pseudonymized)
- model + version, prompt template version, adapter version
- input length, output length, tokens, $ estimate
- tool calls + result codes (NOT raw payloads if sensitive)
- guardrail verdicts (input/output filters' decisions)
- safety classifications (Llama Guard / Content Safety verdicts)
- timestamps, latencies
- approver identity if HITL fired

### What NOT to log raw
- Raw user content with PII (redact / hash before write).
- Tool input/output containing credentials or PII.
- Full RAG context if the chunks contain restricted data.

### Retention & deletion
- Define **per-data-class retention**: traces 30d, sampled traces 1y, eval-set traces indefinite.
- **Right-to-erasure** flow: identify and remove user traces + indexed docs + fine-tune contributions; document the procedure.
- Encryption at rest + in transit.

### Incident response
Have a runbook for:
- Suspected data leak via the model → freeze inference, rotate prompts/keys, investigate logs, notify per regulation timelines.
- Jailbreak in the wild → add to Garak regression, patch system prompt + classifier, re-eval, ship.
- Tool misuse → revoke tool access, audit affected resources.
- Vendor breach → switch route to fallback model; assess data exposure window.

---

<a name="vendor"></a>
## 9. Vendor & Supply-Chain Risk

LLM stacks have **many** third-party components. Each is a supply-chain risk.

- **Base model weights** — host yourself or pin to a specific revision; verify file hashes; check author reputation.
- **Datasets** — license + provenance (HF dataset cards, contamination checks).
- **Inference engines** (vLLM, TGI) — pinned versions, image scanning, known-CVE checks.
- **MCP servers / community tools** — review code, run in sandbox, restrict credentials. *Never auto-install untrusted MCP servers in prod.*
- **Hosted LLM vendors** — DPA, data-residency, no-training-on-customer-data commitments, SOC 2, ISO 42001, incident-notification SLAs.
- **Embedding models / classifiers** — verify reproducible behavior; don't blindly trust HF Hub `main` branches.

Maintain an **SBOM (Software Bill of Materials)** for AI assets too: model SHA, dataset SHA, image digests, prompt versions.

---

<a name="checklist"></a>
## 10. Practical Checklist & Use Cases

### Pre-launch security gate (the senior version)
- [ ] Threat model documented (data flow + STRIDE + LLM Top 10 mapping)
- [ ] Input + output content classifiers in place (see [content-filtering-moderation.md](content-filtering-moderation.md))
- [ ] Prompt-injection defenses (Prompt Shield / Prompt Guard / structural)
- [ ] Tool surface minimized; schema-validated; user identity propagated
- [ ] HITL on high-blast-radius actions (see [agentic-safety.md](agentic-safety.md))
- [ ] Per-tenant isolation in vector DB + LoRA + history
- [ ] PII redaction at every boundary (input, retrieval, log, output)
- [ ] No secrets in system prompts or env-visible places
- [ ] Garak smoke + nightly red-team passing (see [garak.md](garak.md))
- [ ] LLM Top 10 risk-by-risk mitigation documented
- [ ] Logging redaction verified by sampling
- [ ] Retention + erasure procedures tested
- [ ] DPA + vendor commitments captured
- [ ] Region pinning + data residency
- [ ] Eval + monitoring dashboards live

### Use-case talk-tracks
| Scenario | Top concerns |
|---|---|
| **B2B SaaS chatbot, multi-tenant** | Per-tenant isolation, BYOC option, ACL filters, log redaction, SOC 2/ISO. |
| **Internal HR copilot** | PII (employee data), document-level access, no training-data leakage, DPDP/GDPR. |
| **Healthcare assistant** | PHI, HIPAA BAA, hallucination control, HITL on advice, evidence-cited outputs. |
| **Banking RAG bot** | RBI guidance, PII redaction (PAN/Aadhaar), tool restriction on money movement, audit trail. |
| **EU customer-service** | GDPR right-to-erasure, EU AI Act risk classification, EU data-residency. |
| **Agent with tool access** | Excessive agency mitigation, sandboxing, HITL, indirect injection defenses. |

---

<a name="resources"></a>
## 11. External Resources & Further Reading

### Canonical threat lists & frameworks
- 🛡️ [OWASP LLM Top 10 (2025)](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- 🛡️ [MITRE ATLAS](https://atlas.mitre.org/) — adversarial-threat matrix for AI
- 🛡️ [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)
- 🛡️ [Microsoft — Responsible AI Standard](https://www.microsoft.com/ai/responsible-ai-resources)

### Standards & regulations
- 📜 [GDPR (EU)](https://gdpr.eu/) — full official text
- 📜 [DPDP Act 2023 (India)](https://www.meity.gov.in/content/digital-personal-data-protection-act-2023)
- 📜 [HIPAA basics](https://www.hhs.gov/hipaa/) (US health)
- 📜 [EU AI Act](https://artificialintelligenceact.eu/) — risk-tiered AI law
- 📜 [ISO/IEC 42001:2023 — AI Management System](https://www.iso.org/standard/81230.html)
- 📜 [SOC 2 overview (AICPA)](https://www.aicpa-cima.com/resources/landing/system-and-organization-controls-soc-suite-of-services)

### Tooling
- 🛡️ [Microsoft Presidio](https://microsoft.github.io/presidio/) — PII detection
- 🛡️ [HashiCorp Vault](https://www.vaultproject.io/) — secrets management
- 🛡️ [External Secrets Operator (K8s)](https://external-secrets.io/)
- 🛡️ [Open Policy Agent (OPA)](https://www.openpolicyagent.org/) — policy as code
- 🛡️ [Anchore / Trivy / Defender for Containers](https://aquasecurity.github.io/trivy/) — image scanning

### Reading
- 📰 [Anthropic — "Responsible Scaling Policy"](https://www.anthropic.com/responsible-scaling-policy)
- 📰 [OpenAI System Card examples](https://openai.com/index/gpt-4-system-card/)
- 📰 [Google — AI Principles & SAIF (Secure AI Framework)](https://safety.google/saif/)
- 📰 [Simon Willison — prompt injection writeups](https://simonwillison.net/tags/promptinjection/)

### Related files in this repo
- [garak.md](garak.md) — adversarial testing for the safety layer
- [content-filtering-moderation.md](content-filtering-moderation.md) — runtime moderation
- [../02-agentic-ai/agentic-safety.md](../02-agentic-ai/agentic-safety.md) — agent-specific safety
- [../07-mlops-and-deployment/mlops-for-llms.md](../07-mlops-and-deployment/mlops-for-llms.md) — observability + registry
- [../07-mlops-and-deployment/docker-kubernetes-for-ai.md](../07-mlops-and-deployment/docker-kubernetes-for-ai.md) — secure K8s patterns
- [../07-mlops-and-deployment/azure-ai-services.md](../07-mlops-and-deployment/azure-ai-services.md) — Azure's identity/networking patterns

---

<a name="qa"></a>
## 12. Interview Q&A

**Q: What's the OWASP LLM Top 10?**
A: Canonical list of LLM-specific risks updated 2025: Prompt Injection, Sensitive Information Disclosure, Supply Chain, Data & Model Poisoning, Improper Output Handling, Excessive Agency, System Prompt Leakage, Vector & Embedding Weaknesses, Misinformation, Unbounded Consumption.

**Q: How do you prevent training-data leakage?**
A: At training: decontaminate dedupe, strip PII before training, avoid memorization-prone data, use techniques like differential privacy if highly sensitive. At inference: output classifier, refuse-pattern checks, monitor for divergence-style attacks (`leakreplay` in Garak), Detoxify-style filters.

**Q: How do you handle PII in a multi-tenant RAG?**
A: Detect at ingest with Presidio (locale-specific recognizers); pseudonymize before indexing; per-tenant collections; document-level ACL filters; PII redaction on logs; encryption at rest with customer-managed keys; never share embeddings across tenants.

**Q: A user requests deletion under GDPR — what do you do?**
A: Erasure flow: (1) identify user's documents in the corpus and remove them + reindex; (2) remove their traces from logs and observability; (3) for fine-tunes contributed by their data, document the residual exposure and decide whether to retrain — at minimum exclude on next refresh; (4) issue a deletion confirmation per regulation. Document the procedure as evidence for audits.

**Q: How do you propagate user identity to backend tools?**
A: User authenticates to the app → app receives a signed user token → tool dispatcher attaches that token (or an impersonation token) to every downstream API call → backends enforce RBAC on their own data. The LLM never sees the token; it only sees a per-tool function signature.

**Q: What's the risk of putting an API key in the system prompt?**
A: System prompts can be exfiltrated (LLM07) — many models can be coaxed into echoing them via jailbreaks. The leaked key becomes a credential incident. Always inject secrets server-side from the tool dispatcher, never via the model context.

**Q: How do you secure third-party MCP servers / community tools?**
A: Treat them like any third-party dependency: pin versions, review source, run in sandboxed containers with restricted credentials and egress, scan with security tools, prefer signed releases. Never auto-install MCP servers in prod.

**Q: Vector DB security pitfalls?**
A: Cross-tenant leakage if collections aren't isolated; embedding inversion (in some cases content can be reconstructed from embeddings — mitigate by pseudonymizing PII before embedding); no ACL on retrieval (always filter by user-permitted groups); encryption at rest + in transit; access logging.

**Q: What data should never reach a hosted LLM?**
A: Anything where the vendor's DPA doesn't satisfy your regulatory regime — typically: unredacted PII without consent, PHI without a HIPAA BAA, regulated payment card data, secrets, source code in restricted projects (unless using a covered enterprise tier with isolation guarantees).

**Q: How do you respond to a discovered jailbreak in production?**
A: (1) Add to Garak regression suite immediately; (2) patch — strengthen system prompt, add input/output classifier rule; (3) re-eval; (4) ship; (5) audit logs for prior exploitation; (6) notify per incident-response plan if customer data was exposed.

**Q: What's a model card and a system card?**
A: A **model card** documents a model's training, evals, intended use, limitations, ethical considerations. A **system card** does the same for a deployed system (model + retrieval + tools + guardrails). Both are increasingly required by regulators (EU AI Act, ISO 42001).

**Q: DPDP, GDPR, EU AI Act — give me a one-liner each.**
A: **DPDP** (India 2023) — personal data processing requires consent + purpose limitation; cross-border transfer by notified countries. **GDPR** — EU personal data; lawful basis, data subject rights, DPIA for high-risk processing, 72-hour breach notification. **EU AI Act** — risk-tiered AI obligations; high-risk uses require documentation, eval, oversight, conformity assessment.

---

## Cheat-Sheet

```
Memorize:  OWASP LLM Top 10 (2025) — name 5+ in interview

Walk the data flow with one control per stage:
  Ingest → Index → Retrieve → Prompt → Infer → Respond → Log → Feedback

Key controls:
  - PII detect+redact at every boundary (Presidio + cloud DLP)
  - Per-tenant isolation in vector DB + LoRA + history
  - User identity propagated to ALL backend calls
  - No secrets in system prompts
  - Egress allowlist + private endpoints
  - Sandbox tools that touch real systems
  - HITL on high-blast-radius actions
  - Garak in CI + nightly
  - Redacted logs with retention policy + erasure flow

Compliance to name:
  SOC 2  |  ISO 27001  |  ISO 42001 (AI MS)  |  NIST AI RMF
  GDPR  |  HIPAA  |  EU AI Act  |  DPDP Act (India)

Pair with:  [agentic-safety.md] (tool/agent controls)
            [content-filtering-moderation.md] (filter stacks)
            [garak.md] (red-team validation)
            [mlops-for-llms.md] (observability + registry)
```

**Mental model:** *Classical security + LLM-specific controls. The LLM is privileged code with a new attack surface — model it formally, control it explicitly, audit it always.*
