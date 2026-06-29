# A/B Testing & LLM Evaluation

> **Topic:** Evaluating and improving LLM systems
> **Level:** Beginner → Interview-ready (Senior GenAI Engineer, 5–6 yrs)

---

## Table of Contents

0. [Beginner Primer — Why "Eval" Is the Hard Part](#primer)
1. [Why LLM Evaluation Is Hard](#why-hard)
2. [The Three Layers — Offline, Online, Human](#three-layers)
3. [Offline Eval — Datasets, Metrics, LLM-as-Judge](#offline)
4. [RAG-Specific Metrics (RAGAS)](#rag-eval)
5. [Online A/B Testing for LLMs](#online)
6. [Statistical Significance Without Lying To Yourself](#stats)
7. [Bandits, Interleaving & Alternatives](#bandits)
8. [Eval Pitfalls](#pitfalls)
9. [Practical Use Cases & Talk-tracks](#use-cases)
10. [External Resources & Further Reading](#resources)
11. [Interview Q&A](#qa)

---

<a name="primer"></a>
## 0. Beginner Primer — Why "Eval" Is the Hard Part

In classical ML you have a test set with right answers → metric → score. Easy.

In LLMs there's no single right answer to "summarize this article" or "draft a polite refund refusal." You need a *system* to decide if outputs are good.

```
   Three layers of LLM eval
   ─────────────────────────────────────────────────────────────
   1. OFFLINE eval   →  before deploy, run the model against a fixed
                        "golden set" + grading rubric.
                        Fast, repeatable, runs in CI.

   2. ONLINE A/B     →  after deploy, route some users to the new
                        version, measure a business metric.
                        Slow but tells you what real users do.

   3. HUMAN review   →  experts read samples weekly.
                        The only ground truth — but expensive.

   You need ALL THREE in production.
```

### Words you'll see
| Word | Plain meaning |
|---|---|
| **Golden set** | A small frozen set of `(input, ideal output)` you re-run every release. |
| **LLM-as-judge** | A stronger LLM grades your model's outputs against a rubric. Scales cheaply but biased. |
| **Pairwise comparison** | "Is A or B better?" — more reliable than absolute scores. |
| **RAGAS** | OSS library for RAG-specific metrics (faithfulness, context recall, etc.). |
| **Faithfulness** | Does the answer match the retrieved context? (no hallucination) |
| **Context recall** | Did retrieval surface the chunks needed to answer? |
| **A/B test** | Split traffic between two versions; compare a primary metric statistically. |
| **Canary** | Roll new version to a small slice — narrower than A/B, focused on regression. |
| **Shadow** | Send the same input to old AND new; only old reaches the user. Compare new offline. |
| **Statistical significance** | Whether an observed difference is likely real vs random noise. |
| **Power / MDE** | "Minimum Detectable Effect" — how small a difference your test can detect; drives sample size. |

If you've done web A/B testing, the *statistics* part is familiar. The *grading rubric* part is new.

---

<a name="why-hard"></a>
## 1. Why LLM Evaluation Is Hard

Classical ML eval is easy: a test set, a metric, a number. LLMs break this because:

- **Outputs are free-form** — many correct answers, no single ground truth.
- **Quality is multidimensional** — helpfulness, faithfulness, safety, format, latency, cost.
- **Reference-based metrics (BLEU/ROUGE) correlate poorly with human judgment.**
- **The "right" answer depends on the user's intent**, which you don't see.
- **Vendor models change silently** under the same model ID.
- **Cost-per-eval is non-trivial** — you're calling LLMs to judge LLMs.

**Analogy — grading essays vs grading multiple choice:**
Classical ML eval is grading a multiple-choice test — a key, a score, done. LLM eval is grading essays: rubrics, multiple graders, sampling, inter-rater agreement. Subjective, slower, more expensive — but it's what reflects real quality.

---

<a name="three-layers"></a>
## 2. The Three Layers — Offline, Online, Human

You need **all three**. None alone is enough.

```
              Offline               Online                 Human
  Speed       Fast (mins)          Continuous              Slow (days)
  Cost        Low (or LLM-judge $) Marginal                High (people-hours)
  Signal      Repeatable           Real users              Ground truth
  When        Every PR/release     Continuous              Pre-launch + weekly
```

- **Offline** = pre-deploy gate. Catches obvious regressions cheaply. CI-friendly.
- **Online** = does the change move *user-visible* numbers? A/B tests, dashboards.
- **Human** = the final arbiter. Slow but the only true quality signal.

---

<a name="offline"></a>
## 3. Offline Eval — Datasets, Metrics, LLM-as-Judge

### Datasets you build
1. **Golden set** — 100–500 hand-curated `(input, expected output, expected behaviour)`. Frozen; treat it like a regression test.
2. **Adversarial set** — jailbreaks, edge cases, ambiguity. Grow continuously from prod failures.
3. **Bias/safety set** — demographic variants, sensitive categories.
4. **Performance set** — latency/cost benchmark (representative input distribution).

### Reference-based metrics (when you have a ground truth)
| Metric | Use for | Limits |
|---|---|---|
| **Exact match / accuracy** | Classification, multiple-choice, strict JSON | Brittle for free-form |
| **BLEU** | Translation | Surface-similarity; poor with paraphrase |
| **ROUGE-L, ROUGE-1/2** | Summarization | Same problem; better with multi-reference |
| **BERTScore** | Semantic similarity to reference | Better than BLEU, still noisy |
| **F1 on extracted entities** | NER, structured extraction | Solid when you can label |

### Reference-free / model-based
| Metric | What it measures |
|---|---|
| **LLM-as-judge** | Score 1–5 on a rubric (helpfulness, correctness, format) |
| **Pairwise preference judge** | "Is A or B better?" (more reliable than absolute scoring) |
| **Faithfulness / Groundedness** | Is the answer supported by retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |
| **Self-consistency** | Sample N answers; check agreement |

### LLM-as-judge — practical
- Use a **stronger** model to judge a weaker one. (Same model judging itself = bias.)
- Use **pairwise** comparisons rather than absolute scores — more reliable.
- Randomize order (A/B vs B/A) to mitigate position bias.
- Provide a **rubric** — vague prompts produce vague scores.
- Spot-check with humans regularly to calibrate.

```python
# Pairwise judge prompt sketch
PROMPT = """You are evaluating two assistant responses to the same user question.
Rubric:
- Correctness (does it answer accurately based on the provided context?)
- Faithfulness (no claims beyond context)
- Format (matches the required JSON schema)

User question: {q}
Context: {ctx}
Response A: {a}
Response B: {b}

Pick A, B, or TIE. Then briefly justify. Output JSON: {{"winner": ..., "reason": ...}}
"""
```

Tools that build this in: **LangSmith Eval**, **Promptfoo**, **DeepEval**, **RAGAS**, **TruLens**, **Azure AI Foundry Eval**, **Vertex AI Eval**.

---

<a name="rag-eval"></a>
## 4. RAG-Specific Metrics (RAGAS)

For RAG you also need to measure the *retrieval* layer, not just the answer. RAGAS-style metrics:

| Metric | Question it answers |
|---|---|
| **Context Recall** | Did retrieval surface the chunks needed to answer? (needs ground-truth answers / context labels) |
| **Context Precision** | Were retrieved chunks ranked usefully? |
| **Faithfulness** | Are claims in the answer supported by the retrieved context? |
| **Answer Relevancy** | Does the answer match the question's intent? |
| **Noise sensitivity / Robustness** | Does adding distractor chunks degrade the answer? |

Run RAGAS on the golden set + a periodically sampled real-traffic set. Track each metric independently — a global "RAG score" hides the failure mode (retrieval vs generation).

---

<a name="online"></a>
## 5. Online A/B Testing for LLMs

### What you measure online
- **Task success rate** — did the user achieve their goal? (best metric, often hardest to measure)
- **Resolution / containment** (support bots): did the user *not* escalate to a human?
- **Conversion** (sales): did the user complete a purchase / signup?
- **User feedback**: thumbs up / down, ratings
- **Follow-up rate**: did the user have to ask again?
- **Refusal rate**: did the model refuse and was that correct?
- **Cost / latency**: per-request $ and p50/p95

### Setup
1. **Pick the primary metric** — exactly one (others are guardrails).
2. **Define a guardrail set** — latency, refusal rate, safety blocks, cost — must not regress.
3. **Randomize** at the user level (not request level) to avoid contamination.
4. **Define the minimum detectable effect** before you start — drives the sample size.
5. **Run for ≥1 full weekly cycle** to absorb weekday/weekend effects.
6. **Pre-register the analysis** — what you'll compute, before you peek.

### Routing
Most teams use a feature-flag service (LaunchDarkly, GrowthBook, Optimizely, or in-house). Tag every trace with the variant ID — your dashboards can then slice cleanly.

### Variants beyond A/B
- **Prompt versions** (most common — cheapest to test).
- **Model versions** (gpt-4o vs gpt-4o-mini, Llama-3-8B vs 70B).
- **Retrieval configs** (top_k=5 vs top_k=10, BM25+dense vs dense-only, reranker on/off).
- **Whole agent topologies** (LangGraph vs single-prompt).

---

<a name="stats"></a>
## 6. Statistical Significance Without Lying to Yourself

### The basics
- **Sample size** for a binary metric (e.g., success rate p ≈ 0.7) and minimum detectable effect of 2pp at 80% power, 5% significance, ≈ ~2,000 users per arm. (Calculator: any AB-test tool or `statsmodels.stats.power`.)
- Use a **two-proportion z-test** for binary outcomes; a **t-test** or Mann-Whitney for continuous outcomes (latency, ratings).
- Report **effect size + confidence interval**, not just p-value.

### Don'ts
- **Peeking** at the test daily and stopping when significant — inflates false-positive rate to ~30%. Use **sequential testing** or set the test length in advance.
- **Multiple metrics, one threshold** — apply Bonferroni or Holm correction, or pre-declare the primary.
- **Treatment-control imbalance** unchecked — Sample-Ratio-Mismatch (SRM) detection should be part of any A/B platform.
- **Comparing to historical baselines** — concurrent control is necessary; the world changes.

### LLM-specific gotcha
**Sample-level vs user-level analysis.** If one user generates 50 requests, those aren't independent. Compute per-user metrics (e.g., average success rate per user) and analyze at the user level.

### Power analysis cheat-sheet
| Baseline | Min detectable effect | Approx sample size per arm |
|---|---|---|
| 50% | 5pp | ~1,600 |
| 50% | 2pp | ~10,000 |
| 70% | 5pp | ~1,300 |
| 70% | 2pp | ~8,000 |
| 90% | 2pp | ~3,500 |

---

<a name="bandits"></a>
## 7. Bandits, Interleaving & Alternatives

### Multi-armed bandit
When you want to **continuously route more traffic to the better variant** rather than waiting for a fixed-length test. Algorithms: epsilon-greedy, Thompson sampling, UCB. Good for prompt optimization across many candidates.
Trade-off: harder to draw clean causal conclusions; better for *optimization* than *measurement*.

### Interleaving
For search/retrieval: serve a mixed ranked list from both variants on a single query; track which side's items the user clicks. High statistical power per user, lower sample sizes. Less common for free-form LLM answers.

### Shadow tests
Mirror real traffic to a new variant, compare via LLM-judge — **no user impact**. Great for catching regressions before going live. Doesn't replace a real A/B because you don't see actual user behaviour, but it de-risks the rollout.

### Synthetic eval
Run nightly LLM-judge on a fixed golden set against the candidate. Cheap signal that runs constantly. Use to gate canaries.

---

<a name="pitfalls"></a>
## 8. Eval Pitfalls (the ones interviewers probe)

1. **Test-set contamination** — model trained on overlapping data. Decontaminate aggressively; use freshly held-out data.
2. **LLM-judge bias** — same family of model judging itself; position bias; verbosity bias (longer answer wins). Mitigate via pairwise + order randomization + occasional human calibration.
3. **Hidden cost shift** — variant B "wins" on quality but uses 4x tokens. Always include cost as a guardrail.
4. **Latency-quality tradeoff** — slower-but-better can lose because impatient users bounce. Measure with the full SLA in place, not under ideal conditions.
5. **Aggregation hides per-segment regressions** — overall flat A vs B might hide a 10pp drop for Hindi users. Slice by language, persona, intent, time.
6. **Eval drift** — your judge model gets upgraded; your "quality" metric shifts. Pin judge versions.
7. **Goodhart's law** — optimizing the metric kills the underlying goal. Pair primary metric with guardrail metrics (refusal rate, safety blocks, user complaints).
8. **Selection bias** — only users who already adopted feature X give thumbs feedback. Use neutral metrics (task completion) instead of opt-in feedback alone.

---

<a name="use-cases"></a>
## 9. Practical Use Cases & Talk-tracks

| Scenario | Eval approach |
|---|---|
| **Prompt change in RAG bot** | RAGAS offline on golden set → shadow with LLM-judge → A/B 5% with task-success metric → roll out. |
| **Model upgrade (gpt-4o → gpt-4o-mini)** | Cost-quality tradeoff matrix; shadow; A/B at 10%. Always check safety doesn't regress. |
| **New retriever (BM25 + dense + reranker)** | Context Recall on labeled golden set; A/B with downstream success rate. |
| **Fine-tuned LoRA vs base model** | Held-out task accuracy + LLM-judge + Garak regression + cost; canary 1% → 25%. |
| **New guardrail (input + output filter)** | Measure block rate on benign vs adversarial traffic; ensure precision/recall acceptable; A/B with refusal rate as primary. |
| **Tool addition to an agent** | Track tool success rate, time-to-resolution, escalation rate. |

**My go-to interview story:** *"For the support bot we A/B'd a switch from GPT-4 to a fine-tuned Llama-3-8B. Primary metric: 24-hour ticket-resolved-without-human rate. Guardrails: refusal rate ≤ baseline +1pp, p95 latency ≤ baseline +500ms, Garak fail rate ≤ baseline. Pre-registered sample size: 8,000 conversations per arm for a 2pp detectable effect at 80% power. Ran 9 days. Resolution rate improved 1.6pp (CI [0.4, 2.8], p=0.01), cost per conversation dropped 78%, no safety regression. Rolled to 100% over a week."*

---

<a name="resources"></a>
## 10. External Resources & Further Reading

### Eval libraries
- 📦 [Ragas](https://docs.ragas.io/) — RAG-specific metrics
- 📦 [DeepEval](https://github.com/confident-ai/deepeval) — pytest-style LLM evals
- 📦 [Promptfoo](https://www.promptfoo.dev/) — config-driven prompt evals + red-team
- 📦 [TruLens](https://www.trulens.org/) — feedback functions
- 📦 [Giskard](https://github.com/Giskard-AI/giskard) — LLM testing + tabular
- 📦 [LangSmith Eval](https://docs.smith.langchain.com/evaluation) — managed, integrates with LangChain/LangGraph

### Online experimentation
- 🚦 [GrowthBook (OSS)](https://www.growthbook.io/)
- 🚦 [LaunchDarkly](https://launchdarkly.com/)
- 🚦 [Optimizely](https://www.optimizely.com/)
- 🚦 [Eppo](https://www.geteppo.com/)

### Papers worth reading
- 📜 [LLM-as-a-Judge bias study (Zheng et al., 2023)](https://arxiv.org/abs/2306.05685) — MT-Bench / Chatbot Arena
- 📜 [G-Eval — Liu et al., 2023](https://arxiv.org/abs/2303.16634) — LLM scoring with CoT
- 📜 [Ragas paper — Es et al., 2023](https://arxiv.org/abs/2309.15217)
- 📜 [Anthropic's "Many-shot jailbreaking"](https://www.anthropic.com/research/many-shot-jailbreaking) (also an eval lesson)
- 📜 [Kohavi et al., 2020 — "Trustworthy Online Controlled Experiments"](https://experimentguide.com/) (book — gold standard for A/B testing)

### Benchmarks & leaderboards
- 🏆 [Chatbot Arena (LMSYS)](https://lmarena.ai/) — pairwise human preference
- 🏆 [Open LLM Leaderboard (HF)](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
- 🏆 [MTEB (embedding eval)](https://huggingface.co/spaces/mteb/leaderboard)
- 🏆 [BIG-bench](https://github.com/google/BIG-bench)

### Practical writeups
- 📰 [Eugene Yan — "Patterns for Building LLM-based Systems"](https://eugeneyan.com/writing/llm-patterns/)
- 📰 [Hamel Husain — "Your AI product needs evals"](https://hamel.dev/blog/posts/evals/)

### Related files in this repo
- [mlops-for-llms.md](mlops-for-llms.md) — where eval fits in the lifecycle
- [../06-safety-and-security/garak.md](../06-safety-and-security/garak.md) — safety-specific eval
- [../01-rag-fundamentals/chapter-09-evaluation-ragas.md](../01-rag-fundamentals/chapter-09-evaluation-ragas.md) — RAG eval deep-dive
- [../03-fine-tuning/fine-tuning.md](../03-fine-tuning/fine-tuning.md) — eval before/after fine-tune

---

<a name="qa"></a>
## 11. Interview Q&A

**Q: How do you evaluate an LLM application?**
A: Three layers. Offline against a golden set with task metrics + LLM-judge (for cheap repeatability), online A/B with a primary user-impact metric and guardrails, and periodic human review for ground truth. Tie all three together via a single eval ID.

**Q: Reference-based metrics like BLEU — when do you use them?**
A: Mostly translation and code tasks. For open-ended generation they correlate poorly with quality; I'd prefer LLM-as-judge with pairwise preferences or task-specific metrics (faithfulness, exact-match on extracted fields).

**Q: How do you do LLM-as-judge well?**
A: Stronger judge than the model being judged; pairwise (A vs B) not absolute scoring; randomize order to remove position bias; provide a clear rubric; calibrate periodically against human review. Track inter-rater agreement.

**Q: RAGAS — name the key metrics and what they catch.**
A: Context Recall (did retrieval find the right chunks?), Context Precision (rank quality), Faithfulness (answer grounded in context?), Answer Relevancy (answer addresses the question?). Track separately — global score hides whether the problem is retrieval or generation.

**Q: How do you size an A/B test?**
A: Pre-declare a minimum detectable effect; use power-analysis formulas (binary metric: ~16 / Δ² × p(1-p) per arm for 80% power, 5% significance). Adjust for clustering if users have multiple sessions. Run at least one full weekly cycle.

**Q: How do you avoid peeking-bias in A/B tests?**
A: Fix the sample size up front, or use a sequential test (Optimizely's mSPRT, Bayesian early-stop, group-sequential). Never stop simply because today's p<0.05.

**Q: What guardrail metrics do you track alongside the primary?**
A: Refusal rate, safety-filter blocks, p95 latency, cost per request, escalation/handoff rate, user-complaint rate. Variant must not regress any of these meaningfully.

**Q: How do you compare a fine-tuned model to the base model?**
A: Same offline eval suite + Garak regression + cost/latency profile + side-by-side LLM-judge → if pre-launch numbers look good, shadow → canary A/B at 1–10% with task-success as primary. Always include a regression-only suite (anything the base did well must not get worse).

**Q: A vendor silently re-trains a closed model — how do you catch it?**
A: Pin model versions when the vendor allows it; run a continuous offline eval against a frozen golden set; alert on score-drift. Maintain a fallback route to an alternate provider.

**Q: Common A/B testing mistakes you've seen?**
A: (1) Peeking and stopping early. (2) Comparing to a historical baseline instead of a concurrent control. (3) Aggregating across segments and missing a regression in one. (4) Optimizing a proxy metric that decoupled from real value. (5) Ignoring cost when picking a "quality winner."

**Q: When would you use a bandit instead of A/B?**
A: Many candidate prompts, you want to allocate traffic adaptively to the better ones — and you care more about optimization than clean causal estimates. For one big decision ("do I ship variant B?") classic A/B is cleaner.

---

## Cheat-Sheet

```
Three layers:  Offline → Online A/B → Human (you need all)

Offline:
  Golden set + adversarial set + safety set + perf set
  Reference metrics (BLEU/ROUGE) → limited
  LLM-as-judge (stronger model, pairwise, randomized) → default
  RAG: RAGAS (Context Recall/Precision + Faithfulness + Answer Relevancy)

Online A/B:
  Pick ONE primary metric + guardrails (latency/cost/refusal/safety)
  Randomize at user level, run ≥ one weekly cycle
  Pre-register sample size + analysis
  No peeking → fixed sample or sequential test
  Always slice by segment

Tools:
  Promptfoo / RAGAS / DeepEval / TruLens (offline, OSS)
  LangSmith / Langfuse / Arize / Helicone (online + traces)
  GrowthBook / LaunchDarkly / Optimizely (feature flags)
  Azure AI Foundry Eval / Vertex Eval (managed)

Pitfalls:  judge bias, peeking, segment hiding, cost shift, contamination, Goodhart
```

**Mental model:** *Eval is not a number — it's a system. Build it once, run it forever, and let it gate every change.*
