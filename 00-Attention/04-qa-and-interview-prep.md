# Q&A and Interview Preparation

Complete Q&A from the learning session + interview questions likely to come from these topics.

---

# Part 1: Session Q&A (Questions I Asked)

## Q1: Difference between Attention, Self-Attention, and Multi-Head Attention?

**Answer:**

- **Attention (General):** Any mechanism where one sequence looks at another to figure out what's important. Q comes from one seq; K, V from another (or same).

- **Self-Attention:** A specific type where Q, K, V ALL come from the SAME sequence. Every word in a sentence attends to every other word in the same sentence.

- **Multi-Head Attention:** A *way of running* attention — do it multiple times in parallel with different learned projections, then combine results. Not a different type, but a technique.

**Analogy:**
- **Attention** = "Looking at things that matter."
- **Self-Attention** = "Everyone in the same room looks at everyone else in that room."
- **Multi-Head Attention** = "8 different people do the looking, each with different glasses, then compare notes."

---

## Q2: Block 4: Encoder Layer (repeated 6 times) — Why 6 times? How is 6 derived?

**Answer:**

6 was chosen **empirically** — through experimentation, not derived from any formula.

The authors tried different numbers (2, 4, 6, 8) and found 6 gave the best balance between:
- Performance (accuracy)
- Computational cost
- Diminishing returns after that point

**Analogy:** Like editing an essay. Each pass improves it. After 6 passes, the essay is very good. A 7th helps a little, a 20th adds nothing.

**Important:** 6 is NOT a magic number. Modern models use 12 (BERT-Base), 24 (BERT-Large), 80 (LLaMA-3 70B), 96 (GPT-3), or more.

---

## Q3: Block 5: Decoder Layer (repeated 6 times) — Why 6 times? How is 6 derived?

**Answer:**

Same empirical reason as Q2. The authors picked 6 for the decoder to match the encoder — symmetric design that balanced accuracy with efficiency for their translation experiments.

---

## Q4: Do we need to have same layer count for Encoder and Decoder? 6 for both or can be different?

**Answer:**

**No, they don't have to match.** Equal count is a convention, not a rule.

- **Original Transformer:** 6 + 6 (symmetric).
- **T5, BART:** Also symmetric.
- **Modern LLMs (GPT, LLaMA):** Decoder-only — question is moot.
- **Some research variants:** Deeper encoder + shallower decoder (or vice versa).

**When would you use asymmetric layers?**
- **Deeper encoder** when input understanding is hard (e.g., summarization).
- **Deeper decoder** when generation is hard (e.g., creative writing).

**Trade-offs:**
| Choice | Pros | Cons |
|--------|------|------|
| Equal | Symmetric, simple | May over/under-invest one side |
| More encoder | Better input comprehension | Slower for long inputs |
| More decoder | Better generation | Slower during inference |

---

## Q5: What is a learned projection? Explain in simple terms with examples.

**Answer:**

**A learned projection = multiplying a vector by a matrix whose values are learned during training.**

- **Projection** = Transforming a vector into another vector (potentially different size).
- **Learned** = The matrix isn't hand-coded; the model figures out best values through training.

**Analogy — The Photocopier With Adjustable Settings:**

Imagine a photocopier with dials for brightness, contrast, zoom, and rotation. The copier **learns the best dial settings** for a specific job. If you want to highlight text, it learns to increase contrast.

**Where in Transformers?**
- W_Q, W_K, W_V — projecting embeddings to Q, K, V.
- W_O — projecting multi-head output back.
- Feed-Forward Network's two layers.
- Final output layer projecting to vocabulary size.

**Example:**

```
Embedding for "cat" = [0.5, 0.3, 0.8, 0.2]
W_Q = a 4×4 matrix (learned during training)
Q_cat = [0.5, 0.3, 0.8, 0.2] × W_Q = [0.9, 0.1, 0.4, 0.6]
```

The W_Q matrix was learned so that this transformation produces a useful "query" representation.

---

## Q6: What is output embedding (Shifted Right)? In GPT we just ask question — in Transformer, what is practical example for English-to-French translation?

**Answer:**

**Output Embedding (Shifted Right)** is a training technique. The decoder is fed the target sequence, but shifted one position with a `<START>` token prepended.

**For "I love you" → "Je t'aime":**

```
Encoder Input:      "I love you"  →  Encoder produces context vectors

Decoder Input:      "<START>"    "Je"       "t'aime"
                       │           │            │
                       ▼           ▼            ▼
Decoder Predicts:    "Je"       "t'aime"    "<END>"
```

At each position, the decoder sees everything **up to but not including** the word to predict next.

**Why?** During inference, we don't have the answer yet — we generate one token at a time. Training with "shifted right" mimics this process.

**How does this differ from GPT?**

GPT is decoder-only — no encoder. Input is just:
`"User: What's the capital of France? Assistant: The capital is"` → predicts `"Paris"`.

No separate "output embedding" because GPT only has one input stream. But the same "shift right" logic applies internally.

**Analogy:** Teaching a child to recite a poem — you say a word, they say the next word. Their input is always one step behind their output.

---

## Q7: Is sequence length = context length (like 128k / 256k, 1M etc)?

**Answer:**

**Essentially yes**, with nuance:

- **Sequence Length:** Number of tokens in a *specific* input.
- **Context Length:** The *maximum* sequence length the model can handle.

**Analogy — The Whiteboard:**
- **Whiteboard size** = context length (fixed limit).
- **What you write today** = sequence length (varies).

**Modern context lengths:**
| Model | Context Length |
|-------|----------------|
| Original Transformer | 512 |
| GPT-3 | 2,048 |
| GPT-4 Turbo | 128,000 |
| Claude 3.5 Sonnet | 200,000 |
| Gemini 1.5 Pro | 1,000,000+ |

**Important:** 128k tokens ≠ 128k words. Roughly 1 token = 0.75 words.

**What limits context length?**
1. **Memory:** Attention is O(n²). Doubling length quadruples memory.
2. **Positional encoding:** Model trained on max N positions can't handle beyond that.

---

## Q8: How do they update models? GPT-3 to 3.5 to 4/5 — did parameters increase? Fine-tuning only or new context?

**Answer:**

Every version combines **5 techniques**:

1. **Bigger model** (more parameters)
2. **More/better training data**
3. **Better training techniques**
4. **Fine-tuning** for specific behaviors
5. **RLHF** (Reinforcement Learning from Human Feedback)

**Version timeline:**
- **GPT-3 (2020):** 175B params. Pure scale.
- **GPT-3.5 (2022):** ~175B params. Same size, but added RLHF for chat.
- **GPT-4 (2023):** Rumored ~1.7T (using Mixture of Experts). Better data + multimodal.
- **GPT-5 / Modern:** Reasoning training, longer context, tool use.

**Recent trend:** Parameters don't always grow. Smaller, smarter models (via distillation, MoE) often match bigger ones.

---

## Q9: Can GPT-4/5 search the web if query isn't in knowledge base? How do they build newer versions?

**Answer:**

**Yes, via TOOL USE — not built-in knowledge.**

The base model still doesn't know beyond its training cutoff. But it's trained to **invoke external tools** (like web search) when needed.

**Flow:**
```
User: "Who won 2024 World Cup?"
  ↓
Model outputs: [SEARCH: "2024 World Cup winner"]
  ↓
System runs search, gets results
  ↓
Search results inserted into model's context
  ↓
Model reads results and answers with sources
```

**Building newer versions (8-step recipe):**
1. Pre-training on massive data
2. Supervised Fine-Tuning (SFT)
3. RLHF or RLAIF (AI feedback)
4. Constitutional AI / Safety training
5. Reasoning training (chain-of-thought)
6. Tool use training
7. Multimodal training (images, audio)
8. Testing, red-teaming, iteration

---

## Q10: How do models add formatting (tables, markdown, code)?

**Answer:**

**Two sources:**

1. **Pre-training exposure:** Model reads billions of Markdown files, GitHub code, Stack Overflow, Wikipedia tables, Reddit posts. It absorbs formatting patterns naturally.

2. **Fine-tuning:** Trainers explicitly show ideal formatted responses ("For comparisons, use tables"). RLHF reinforces this — humans prefer well-formatted answers.

**Style adaptation:**
- Simple question → prose
- Comparison → table
- Steps → numbered list
- Code → code block
- Long explanation → headers + sections

**Programming languages:** More code of a language in training data = better model at that language. Python & JavaScript are usually strongest.

---

## Q11: How did DeepSeek train with much lower computing cost? What made it cheaper?

**Answer:**

DeepSeek-V3 trained for ~$5.6M vs GPT-4's ~$100M+. Roughly **20× cheaper.** How:

**7 Key Techniques:**

1. **Mixture of Experts (MoE):** 671B total params, only 37B active per token. Large capacity, small compute per query.

2. **Multi-Head Latent Attention (MLA):** Compressed Key/Value caches. Same info, ~10× less memory.

3. **FP8 Precision Training:** 8-bit numbers instead of 16-bit. Half the memory and compute. Required engineering tricks for stability.

4. **Efficient Data Curation:** Curated high-quality data + curriculum learning + distillation from larger models.

5. **Pure RL for Reasoning:** DeepSeek-R1 self-taught reasoning by trying math problems and rewarding correct answers. No expensive human labels.

6. **Engineering Excellence:** Custom GPU kernels, overlapping compute/comm, pipeline parallelism, MoE load balancing.

7. **Constraint-driven innovation:** Couldn't buy H100 GPUs (US export controls), had to make older H800s work harder — forced efficiency.

**Bigger picture:** Proved frontier AI doesn't require billions. Smart engineering + efficient architectures = competitive models at 5-10% traditional cost.

---

# Part 2: Attention Is All You Need — Top 20 Interview Questions

## Q1: What is a Transformer?

A neural network architecture that uses attention (not recurrence) to process sequences. It reads all tokens in parallel and lets every token look at every other token.

## Q2: Why is it called "Attention Is All You Need"?

Before this paper, attention was a helper on top of RNNs. The authors proved you can throw away the RNN entirely and use only attention — hence "all you need."

## Q3: What are Q, K, V?

Query (what a token is looking for), Key (what a token advertises), Value (the actual info it shares). All three are learned linear projections of the input embedding.

## Q4: What is self-attention?

Attention within a single sequence — every token attends to every other token in the same sequence (including itself).

## Q5: Why do we divide by √d_k in the attention formula?

To keep dot products from becoming too large as dimensions grow, which would cause softmax to become extremely peaked (essentially picking one word only) and gradients to vanish.

## Q6: What is multi-head attention?

Running attention multiple times in parallel with different learned projections, then concatenating results. Each head can capture different types of relationships.

## Q7: Why do we need positional encoding?

Attention treats input as a set — it has no notion of order. Positional encoding injects position info so the model knows "the cat sat" ≠ "sat cat the."

## Q8: What's the difference between encoder and decoder?

Encoder reads the full input and creates rich representations. Decoder generates output token by token, using both its own past outputs and the encoder's representations.

## Q9: What is cross-attention?

In the decoder, attention where Query comes from the decoder and Keys/Values come from the encoder — this is how the decoder "listens" to the source.

## Q10: What is masked attention?

In the decoder's self-attention, we mask out future positions so the model can't cheat by peeking at what it's about to generate.

## Q11: What's a residual connection?

Adding a layer's input to its output. Prevents information loss and helps train very deep networks.

## Q12: What does layer normalization do?

Rescales the outputs of a layer to have consistent mean and variance, stabilizing training.

## Q13: What is the FFN in a Transformer?

A 2-layer fully connected network applied to each token independently. It adds capacity to process the attention output.

## Q14: How many layers were in the original Transformer?

6 encoder layers and 6 decoder layers.

## Q15: What's the difference between BERT and GPT?

BERT is encoder-only (understanding tasks). GPT is decoder-only (generation tasks). Both are Transformer variants.

## Q16: What are the limitations of Transformers?

(1) Quadratic memory in sequence length — attention is O(n²). (2) Need lots of data. (3) Expensive to train.

## Q17: What's the complexity of self-attention?

O(n²·d), where n = sequence length, d = embedding dimension. Compare to RNN's O(n·d²).

## Q18: What happens if you remove positional encoding?

The model would treat the input as a bag of words — losing all order information. "Dog bites man" and "Man bites dog" would look identical.

## Q19: Can Transformers handle any sequence length?

In principle yes, but they're trained on fixed max lengths. Beyond that, quality degrades unless techniques like RoPE or ALiBi are used.

## Q20: Why do we use softmax at the end of the decoder?

To convert the final vector into a probability distribution over the vocabulary, from which we pick the next token.

---

# Part 3: GPT-3 and LLM Interview Questions

## Q1: What is GPT-3 architecturally?

Decoder-only Transformer with 96 layers, 96 attention heads, 12,288-dim embeddings, 175B parameters, trained via next-token prediction on ~570 GB of text.

## Q2: How is GPT-3 different from the original Transformer?

The original Transformer has both encoder and decoder (for translation). GPT-3 is decoder-only. It also removes cross-attention (since no encoder to attend to). Each block has just masked self-attention + FFN.

## Q3: Where does GPT-3 store its knowledge?

In its 175 billion parameters — distributed across all layers. There's no database. Facts are compressed into the weights during training. FFN layers hold much of the factual knowledge; attention layers hold relationships.

## Q4: Does GPT-3 search a database when answering?

No. Every answer is the result of a forward pass through the network — pure computation. Attention within the model focuses on relevant input tokens, but no external search happens.

## Q5: How does GPT-3 answer so fast?

Modern GPUs (A100, H100) can do trillions of operations per second. GPT-3's forward pass takes milliseconds per token. Streaming shows tokens as they arrive, feeling instant.

## Q6: What is RLHF?

Reinforcement Learning from Human Feedback. Humans rank model outputs; a reward model learns their preferences; the main model is refined to maximize the reward. It's what made ChatGPT useful, not just capable.

## Q7: What is Mixture of Experts (MoE)?

An architecture where the model has multiple "expert" sub-networks; a router picks which expert(s) handle each token. Large total capacity, small active compute per query.

## Q8: How does GPT-4 use MoE?

Rumored to have ~8 experts of ~220B params each (~1.76T total, ~220B active per query). This gives high capacity without proportional compute cost.

## Q9: Can GPT-4/5 access the internet?

The base model can't. But it can invoke external tools (web search, code execution, etc.) — a capability called "tool use" or "function calling," trained via examples.

## Q10: What is a token?

A small piece of text — usually a word or subword. Models process tokens, not raw characters. Roughly 1 token = 0.75 words in English.

## Q11: What is a context window?

The maximum number of tokens a model can process at once (input + output). GPT-4 Turbo has 128k, Claude has 200k, Gemini 1.5 Pro has 1M+.

## Q12: Why is longer context useful?

Enables processing entire books, long conversations, detailed instructions, or many retrieved documents (RAG). Quality can degrade with very long contexts (lost-in-the-middle effect).

## Q13: What is fine-tuning?

Taking a pre-trained model and continuing training on a smaller, specific dataset to specialize it (e.g., for legal text, medical Q&A, or a specific style).

## Q14: What is distillation?

Training a smaller "student" model to mimic a larger "teacher" model. The student learns to produce similar outputs — much cheaper to run.

## Q15: What is quantization?

Reducing the precision of parameters (e.g., FP16 → INT8 or INT4) to save memory and speed up inference, with minimal accuracy loss.

## Q16: What is the difference between GPT-4 and o1?

o1 (and similar "reasoning models") is trained to output long chains of reasoning before final answers, spending more compute at test time. GPT-4 answers more directly.

## Q17: What does DeepSeek do differently to train so cheaply?

Combines MoE (large capacity, small active), MLA (compressed KV cache), FP8 precision, curated data, self-taught reasoning via RL, and world-class engineering. Total cost: ~$5.6M vs $100M+ for GPT-4.

## Q18: What is a reasoning model?

A model trained to "think step by step" before answering, producing long chains of reasoning. Better at math, logic, code — worse at speed/cost per query.

## Q19: What happens when GPT-3 doesn't know something?

It hallucinates — generates plausible-sounding but wrong info. This is because it doesn't "know it doesn't know" — it just predicts the most likely next tokens.

## Q20: What is prompt engineering?

Crafting inputs to steer the model toward better outputs — using techniques like few-shot examples, chain-of-thought, role-playing, or explicit formatting instructions.

---

# Part 4: Follow-Up Questions Interviewers Often Ask

- "Can you draw the architecture on the whiteboard?"
- "Why not just use one attention head with a bigger dimension?"
- "What's the difference between additive and dot-product attention?"
- "How do you handle very long documents?"
- "What optimizations exist (FlashAttention, sparse attention, etc.)?"
- "How does positional encoding actually work mathematically (sin/cos)?"
- "Why do modern LLMs use decoder-only architectures?"
- "What's the role of the temperature parameter in softmax?"
- "How does batch size affect training?"
- "What is gradient accumulation?"
- "How do you evaluate an LLM?"
- "What's the difference between pre-training, fine-tuning, and RLHF?"
- "Explain LoRA vs full fine-tuning."
- "What are the ethical concerns with LLMs?"
- "How does RAG differ from fine-tuning?"

---

# Part 5: Common Mistakes Candidates Make

1. **Confusing Q, K, V origins** — All three come from the *same input* (in self-attention). In cross-attention, K, V come from encoder while Q from decoder.

2. **Saying "attention replaces embeddings"** — No! Attention operates *on* embeddings.

3. **Forgetting positional encoding is added** — People often skip this and say "the model just knows order."

4. **Mixing up masked attention and padding masks** — They're different masks for different purposes (causal masking vs ignoring padding tokens).

5. **Saying Transformers have "infinite memory"** — They have limited context length; attention is quadratic.

6. **Confusing BERT (encoder-only) with the original Transformer (encoder-decoder).**

7. **Forgetting the √d_k scaling** — A classic gotcha.

8. **Believing GPT searches a database** — It computes; it doesn't search.

9. **Thinking bigger model always = better** — Recent models show smarter architectures beat brute size.

10. **Confusing tools (web search) with base model knowledge.**

11. **Not knowing training vs inference difference** — Especially for shifted-right output embeddings.

12. **Saying "GPT-3 understands language"** — Say "it predicts next tokens using learned patterns" to be precise.

---

# Part 6: One-Line Cheat Answers (Rapid Recall)

| Term | One-Line Answer |
|------|-----------------|
| Attention | "Every token decides how much to focus on every other token." |
| Self-Attention | "Q, K, V all from same sequence." |
| Multi-Head | "Run attention many times in parallel with different learned lenses." |
| Q, K, V | "Question, Key label, Value content — all learned from input." |
| Encoder | "Reads input, builds understanding." |
| Decoder | "Generates output token by token." |
| Softmax | "Converts scores to probabilities that sum to 1." |
| Positional Encoding | "Adds order info so attention knows position." |
| Residual | "Add input back to output to preserve original info." |
| LayerNorm | "Rescale numbers for training stability." |
| Masking | "Hide future tokens during decoder training." |
| RLHF | "Reinforcement learning from human preferences." |
| MoE | "Many expert sub-networks; router picks which to use." |
| Distillation | "Small model learns to mimic big model." |
| Context Window | "Max tokens the model can handle at once." |
| Fine-Tuning | "Continue training on smaller task-specific data." |
| Hallucination | "Model generates plausible but wrong content." |
| Tool Use | "Model invokes external functions like search or code." |

---

# Part 7: Memory Tricks (Rapid Recall)

- **Q, K, V** → "Question, Key, Value" (library: question, book spine, book content).
- **Encoder vs Decoder** → "Ears vs Mouth" (En-coder = Ears; De-coder = Delivers).
- **Attention** → "Spotlight in a room."
- **Multi-Head** → "Detectives investigating same crime, different specialties."
- **Positional Encoding** → "Seat numbers in a theater."
- **Masking** → "No spoilers when writing left-to-right."
- **Residual** → "Save your rough draft."
- **Softmax** → "Slicing a pizza — pieces add to 1."
- **RLHF** → "Chef learning from customer taste ratings."
- **MoE** → "Hospital with specialists — only relevant one activates."
- **Distillation** → "Small student learns from smart teacher."
- **GPT knowledge storage** → "Compressed library in 175B bottles."
- **GPT speed** → "Calculator, not encyclopedia."

---

# Final Interview Advice

1. **Explain the *why*, not just the *what*.** Interviewers love hearing motivation.

2. **Use analogies.** They show deep understanding better than jargon.

3. **Be precise about self-attention vs cross-attention.** Common tripping point.

4. **Know the tradeoffs.** Every design choice (layers, heads, context length) has pros/cons.

5. **Stay updated.** Mention recent models (DeepSeek, Claude, GPT-5, reasoning models) — shows you follow the field.

6. **Draw the architecture.** Practice drawing the Transformer and GPT architecture on a whiteboard.

7. **Practice the math intuitively.** You don't need to derive backprop, but explaining "why scaled dot-product" or "why softmax" shows depth.

8. **Say "I don't know" when you don't.** Better than bluffing.

Good luck!
