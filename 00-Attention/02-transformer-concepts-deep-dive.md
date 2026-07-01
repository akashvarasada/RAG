# Transformer Concepts — Deep Dive

Follow-up clarifications on tricky Transformer concepts. These are the questions interviewers love to probe.

---

## 1. Attention vs Self-Attention vs Multi-Head Attention

These three terms confuse almost everyone. Let's separate them clearly.

### Attention (The General Concept)

**Definition:** A mechanism where one sequence looks at another sequence to decide what's important.

**Analogy:** You're translating a French sentence. As you write each English word, you glance back at the French sentence to pick relevant parts.

- **Q comes from:** Sequence A (e.g., the English being written)
- **K, V come from:** Sequence B (e.g., the French being read)

This is also called **Cross-Attention** — two *different* sequences talking to each other.

### Self-Attention (Attention to Itself)

**Definition:** Attention where **Q, K, and V all come from the SAME sequence**.

**Analogy:** Imagine a team meeting where every member listens to every other member (including themselves) to understand their role in the project.

- **Q, K, V all come from:** The same sequence.

**Example:** In "The cat sat on the mat," the word "sat" attends to "cat," "mat," and even itself — all within the same sentence.

### Multi-Head Attention (The Parallel Trick)

**Definition:** Running attention **multiple times in parallel**, each with different learned projections, then combining the results.

**Important:** Multi-Head is *how* you run attention, not *what type* it is. You can have:
- **Multi-Head Self-Attention** (used in encoder)
- **Multi-Head Cross-Attention** (used in decoder's second sub-block)

**Analogy:** Instead of one detective investigating a crime, you hire 8 detectives — each with a different specialty (fingerprints, motive, alibi, footprints, etc.). Each one runs the same "investigation process" but through their own lens. Then you combine their reports.

### Visual Summary

```
                    ATTENTION (general concept)
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
       SELF-ATTENTION              CROSS-ATTENTION
   (Q, K, V from same seq)      (Q from one, K/V from another)
             │                             │
             └──────────────┬──────────────┘
                            ▼
              Can BOTH be run as "Multi-Head"
              (multiple parallel copies with different weights)
```

### Comparison Table

| Feature | Attention | Self-Attention | Multi-Head Attention |
|---------|-----------|----------------|-----------------------|
| **What it is** | General mechanism | Special case of attention | Way of running attention |
| **Q source** | Any sequence | Same sequence | Same or different |
| **K, V source** | Any sequence | Same sequence as Q | Same as regular attention, but per head |
| **Number of runs** | 1 | 1 | h (usually 8) |
| **Where used** | Everywhere | Encoder, decoder's first block | Everywhere in Transformer |

### Simple Analogy Summary

- **Attention** = "Looking at things that matter."
- **Self-Attention** = "Everyone in the same room looks at everyone else in the same room."
- **Multi-Head Attention** = "8 different people do the looking, each with a different pair of glasses, then compare notes."

**Key Takeaway:** Self-attention is a *type* of attention (same sequence). Multi-head is a *way of running* attention (multiple parallel copies).

---

## 2. Why 6 Encoder Layers? How Is 6 Derived?

### The Honest Answer: **It's Empirical, Not Magical**

The number 6 was **chosen by experimentation**, not derived from any formula. The authors of the paper tried different numbers (2, 4, 6, 8...) and found 6 gave the best trade-off between:

- **Performance** — More layers = better accuracy (up to a point).
- **Computational cost** — More layers = slower training and inference.
- **Diminishing returns** — After 6, gains got smaller for the specific translation task they tested.

### Analogy: Editing an Essay

Think of each layer as an **editing pass** on an essay:

- Pass 1: Fix spelling and grammar.
- Pass 2: Improve word choice.
- Pass 3: Fix sentence flow.
- Pass 4: Improve paragraph structure.
- Pass 5: Add depth to arguments.
- Pass 6: Final polish.

After 6 passes, the essay is very good. A 7th pass might help a little, but a 20th pass wouldn't add much. The authors found 6 was the sweet spot for their machine translation task.

### What Do More Layers Actually Do?

Each layer refines the representation:

- **Layer 1:** Captures basic word-level patterns (grammar, part of speech).
- **Layer 2-3:** Captures phrase-level patterns (noun phrases, verb phrases).
- **Layer 4-5:** Captures sentence-level meaning.
- **Layer 6:** Captures high-level semantic understanding.

Not always this clean, but the intuition holds: **deeper = more abstract patterns**.

### Modern Models Use Many More Layers

The "6" from the original paper is *not* a universal rule. Modern models:

| Model | Encoder/Decoder Layers |
|-------|------------------------|
| Original Transformer (2017) | 6 |
| BERT-Base | 12 (encoder only) |
| BERT-Large | 24 (encoder only) |
| GPT-3 | 96 (decoder only) |
| GPT-4 | 100+ (estimated) |
| LLaMA-3 70B | 80 |

More layers = more capacity to learn complex patterns, but also more compute needed.

**Key Takeaway:** 6 was chosen through trial and error for a specific task in 2017. It's not a magic number — modern models use dozens or hundreds.

---

## 3. Why 6 Decoder Layers? Same Reason.

Everything from Section 2 applies here. The authors picked 6 for the decoder for the **same empirical reason**: it balanced accuracy with efficiency for their translation experiments.

### Why the Same Number as Encoder?

Two practical reasons:

1. **Symmetry is elegant** — Easier to reason about and implement.
2. **Balanced capacity** — Encoder builds understanding, decoder generates output. If one is much deeper than the other, one side may bottleneck the other.

But this is a **convention, not a rule**. See Section 4 below.

**Key Takeaway:** 6 decoder layers matched the encoder in the original paper for symmetry and empirical performance.

---

## 4. Do Encoder and Decoder Need the Same Number of Layers?

### Short Answer: **No, They Don't Have to Match.**

The original Transformer used 6 + 6 for elegance and empirical results, but nothing forces them to be equal.

### Real-World Examples of Asymmetric Designs

**Example 1: T5 (Google's Text-to-Text Transfer Transformer)**
- T5-Base: 12 encoder + 12 decoder (symmetric)
- T5 variants have been tried with asymmetric configs during research.

**Example 2: BART (Facebook)**
- Uses 12 encoder + 12 decoder (matched).

**Example 3: mBART, Marian MT**
- Some translation-focused models experiment with deeper encoders and shallower decoders.

**Example 4: Modern LLMs (GPT, LLaMA)**
- These are **decoder-only** — no encoder at all! So the question becomes moot.

### When Would You Use Asymmetric Layers?

- **Deeper encoder + shallower decoder:** When input understanding is the hard part (e.g., summarization — need to understand a long document but generate a short summary).
- **Shallower encoder + deeper decoder:** When generation is the hard part (e.g., creative writing from a short prompt).

### Trade-Offs

| Choice | Pros | Cons |
|--------|------|------|
| **Equal layers (6+6)** | Symmetric, simple | May over/under-invest in one side |
| **More encoder** | Better input comprehension | Slower for tasks with long inputs |
| **More decoder** | Better generation quality | Slower during inference |

### The Real-World Takeaway

For **most standard applications**, keeping encoder and decoder equal (in the original paper's spirit) is fine. Asymmetric designs are used when you have a specific reason based on the task.

**Key Takeaway:** Equal layers is convention, not law. Asymmetric designs exist and can be justified by the task.

---

## 5. What Is a Learned Projection?

### The Simple Definition

A **learned projection** = **multiplying a vector by a matrix whose values are learned during training**.

Just that. Nothing more.

### Let's Unpack It

**Projection** = Taking a vector and transforming it into another vector (often of a different size or "shape").

**Learned** = The matrix used for this transformation isn't hand-coded; the model figures out the best values through training.

### Analogy 1: The Photocopier With Adjustable Settings

Imagine a photocopier with dials for brightness, contrast, zoom, and rotation. When you feed a document through:

- **Raw document** = your input vector.
- **Dials** = the matrix (weights).
- **Copied output** = your projected vector.

Now, the trick: **the copier learns the best dial settings for a specific job**. If your job is to highlight text, it learns to increase contrast. If your job is to zoom into details, it learns to zoom.

That's a learned projection: a transformation whose settings the model learns.

### Analogy 2: A Translator's Cheat Sheet

You're a translator. You have a **cheat sheet** (matrix) that says:
- If you see "cat" in English, look for a word that means "small furry animal" in French.
- If you see "big," look for words emphasizing size.

Initially, your cheat sheet is random. Over time, you refine it based on feedback ("That translation was wrong, adjust here"). Eventually, your cheat sheet is finely tuned.

That's a learned projection: a lookup/transformation the model refines through experience.

### The Math (Simple)

If `x` is a vector of size 4 and `W` is a matrix of size 4×3:

```
x = [1, 2, 3, 4]

W = [ [0.1, 0.2, 0.3],
      [0.4, 0.5, 0.6],
      [0.7, 0.8, 0.9],
      [1.0, 1.1, 1.2] ]

output = x · W = [some vector of size 3]
```

The output is `x` "projected" into a 3-dimensional space. The values in `W` are **learned** during training — they start random and get adjusted to minimize error.

### Where Are Learned Projections in Transformers?

**Everywhere.** Specifically:

1. **W_Q, W_K, W_V** — projecting embeddings to Q, K, V.
2. **W_O** — projecting multi-head output back to model dimension.
3. **Feed-Forward Network's two layers** — both are learned projections.
4. **Final output layer** — projects to vocabulary size.

### A Concrete Example (Q, K, V Projections)

Say your embedding for "cat" is: `[0.5, 0.3, 0.8, 0.2]` (dimension = 4).

You have three learned matrices, each of size 4×4:

- `W_Q`, `W_K`, `W_V`

To get Q for "cat":
```
Q_cat = [0.5, 0.3, 0.8, 0.2] × W_Q = [0.9, 0.1, 0.4, 0.6]
```

The `W_Q` matrix was learned so that this transformation produces a useful "query" representation. Same for K and V, with their own matrices.

### Why "Learned"?

The alternative would be to hand-write these matrices — like manually deciding: "For Q, boost dimension 1 by 0.7 and reduce dimension 3 by 0.2." No human could do this well for millions of parameters.

Instead, the model:
1. Starts with random matrices.
2. Makes predictions (initially bad).
3. Compares predictions to correct answers.
4. Adjusts the matrices slightly to reduce errors.
5. Repeats billions of times.

Eventually, the matrices are excellent — they're "learned."

**Key Takeaway:** A learned projection is just a matrix multiplication where the matrix values are figured out by training, not hand-designed.

---

## 6. Output Embedding (Shifted Right) — What Is It?

Great question! This is subtle and often glossed over.

### The Context: Training vs Inference

To understand this, we need to know the difference between **training** and **inference** for a translation model.

### The Setup: English → French Translation

We want to translate: **"I love you"** → **"Je t'aime"**

### During Training

We already have the correct answer: `"Je t'aime"`. We want to teach the model to produce it.

Here's the clever trick: we feed the correct French answer to the decoder as input, but **shifted right by one position**.

**What does "shifted right" mean?**

Original French: `["Je", "t'aime"]`
Shifted right: `["<START>", "Je", "t'aime"]` (with `<START>` inserted at the beginning)

Or more precisely:
- **Input to decoder:** `["<START>", "Je", "t'aime"]`
- **Expected output:** `["Je", "t'aime", "<END>"]`

So at each position, the model predicts the **next** token given all previous tokens.

### Why Shift Right? The Intuition

Think of it like this: you're teaching a student to complete sentences.

- You say: **"<START>"** → Student learns to predict: **"Je"**
- You say: **"<START> Je"** → Student learns to predict: **"t'aime"**
- You say: **"<START> Je t'aime"** → Student learns to predict: **"<END>"**

At each step, the student sees everything **up to but not including** the word they should predict next. Hence the "shift" — the input is the output, one step behind.

### Visualized

```
Encoder Input:      "I love you"
                    ────────────────
                          │
                          ▼  (encoded context)
                    ┌──────────┐
                    │ ENCODER  │
                    └──────────┘
                          │
                          ▼

Decoder Input:      "<START>"    "Je"       "t'aime"
                       │           │            │
                       ▼           ▼            ▼
Decoder Predicts:    "Je"       "t'aime"    "<END>"
                    (position 1) (pos 2)    (pos 3)
```

Notice: **input at position t** → **predict word at position t+1**.

### The "Output Embedding" Part

- **"Output" embedding** = embedding for the *target* language (French) — the output of the model.
- **"Shifted right"** = the input to the decoder is the target sequence, but shifted one position to the right, with a `<START>` token at the beginning.

Compare this to the "Input Embedding" (which is for the source language — English — going into the encoder).

### Why Not Just Feed Everything at Once?

**Because during inference (real use), we don't have the answer yet!**

At inference time, we generate one token at a time:
1. Feed `<START>` → get "Je"
2. Feed `<START> Je` → get "t'aime"
3. Feed `<START> Je t'aime` → get `<END>`
4. Stop.

Training with "shifted right" mimics this exact process — we train the model to predict the next token given everything before it.

### How Is This Different From GPT?

GPT is a **decoder-only** model — no encoder. So the input to GPT is just:

`"User: What's the capital of France? Assistant: The capital is"` → predicts `"Paris"`.

There's no separate "output embedding" because GPT only has one input stream. But the same "shift right" logic applies internally — at each position, predict the next token.

### The Practical Example (Full Detail)

Let's do English → French for **"I love you"** → **"Je t'aime"**:

**Step 1: Encoder side**
```
Input Embedding: embeddings for ["I", "love", "you"]
+ Positional Encoding
→ Encoder produces context vectors
```

**Step 2: Decoder side (during training)**
```
Output Embedding (Shifted Right):
  Input to decoder:  ["<START>", "Je", "t'aime"]
                     [positions:  0,     1,      2]

  Expected output:   ["Je", "t'aime", "<END>"]
                     [positions:  0,   1,       2]
```

**Step 3: Decoder uses encoder's context via cross-attention** to produce the French output.

**Step 4: During inference**
```
Iteration 1: Input = ["<START>"]                → Output = "Je"
Iteration 2: Input = ["<START>", "Je"]          → Output = "t'aime"
Iteration 3: Input = ["<START>", "Je", "t'aime"] → Output = "<END>"
Stop.
```

### One More Analogy

Imagine teaching a child to recite a poem:

- You say a word, they say the next word.
- You say "Twinkle" → they say "twinkle."
- You say "Twinkle twinkle" → they say "little."
- You say "Twinkle twinkle little" → they say "star."

The child's **input** is always one step behind their **output** — that's the "shift right." Their mind holds the whole poem, but at each moment, they see the past and predict the future.

**Key Takeaway:** "Output Embedding (Shifted Right)" means feeding the target sequence to the decoder, shifted one position with `<START>` prepended, so the model learns to predict each next token given all previous ones.

---

## 7. Is Sequence Length = Context Length?

### Short Answer: **Essentially Yes — They Refer to the Same Thing.**

But there's nuance. Let's clarify.

### Definitions

- **Sequence Length:** The number of tokens in a single input to the model.
- **Context Length (or Context Window):** The **maximum** sequence length the model can handle at once.

So:
- **Sequence length** varies per input (some inputs are 100 tokens, some are 10,000).
- **Context length** is a **fixed limit** — the maximum sequence length the model supports.

### Analogy: The Whiteboard

Imagine your model is a person who writes on a whiteboard.

- **Whiteboard size** = context length (e.g., 128,000 tokens fits on the board).
- **What you actually write today** = sequence length (maybe 500 words today, maybe 50,000 tomorrow).

The whiteboard limits *how much* you can ever write. But your daily writing can be anywhere from tiny to filling the whole board.

### Modern Context Lengths

| Model | Context Length |
|-------|----------------|
| Original Transformer (2017) | 512 tokens |
| GPT-2 | 1,024 tokens |
| GPT-3 | 2,048 tokens |
| GPT-4 Turbo | 128,000 tokens |
| Claude 3.5 Sonnet | 200,000 tokens |
| Gemini 1.5 Pro | 1,000,000+ tokens |
| Claude Sonnet 4.5 / Opus 4.7 | 200,000 tokens |

### Why "128k, 256k, 1M"?

These are the **context lengths** — the maximum number of tokens the model can process at once, including both your input (prompt) and its output (response).

**Important:** 128k tokens ≠ 128k words. Rough conversion:
- 1 token ≈ 0.75 words in English.
- 128,000 tokens ≈ 96,000 words ≈ a 300-page book.

### Why Does Context Length Matter?

Longer context = model can process:
- **Bigger documents** (entire books, contracts).
- **Longer conversations** (remembers earlier turns).
- **More detailed instructions.**
- **More retrieved documents** (in RAG systems).

### What Limits Context Length?

Two main constraints:

1. **Memory (RAM/VRAM):** Attention is O(n²) in sequence length. Doubling context length quadruples memory.

   Example: A 128k context might need many GBs of VRAM. Going to 256k would need 4× more.

2. **Positional encoding limits:** The model needs to represent every position uniquely. If trained on max 128k positions, it doesn't know how to handle position 200,000.

### Advanced: Different Terms You'll See

Sometimes people use these interchangeably, sometimes not:

| Term | Common Meaning |
|------|----------------|
| **Sequence length** | Length of a specific input |
| **Context length** | Max sequence length supported |
| **Context window** | Same as context length |
| **Token limit** | Same as context length |
| **Max tokens** | Sometimes context length, sometimes output-only |

**Sanity check:** When a marketing page says "GPT-4 has a 128k context window," they mean the model can process up to 128,000 tokens per request — input + output combined.

### Practical Example

You have a 100-page PDF (~50,000 tokens). You want to ask questions about it.

- If your model has a **128k context window**: Fits comfortably.
- If your model has a **4k context window**: You'd need to split the PDF and use RAG (Retrieval-Augmented Generation).

**Key Takeaway:** Sequence length is what you actually feed in; context length is the maximum the model can handle. Marketing terms like "128k context" refer to the maximum.

---

## Quick Mental Model Recap

- **Attention types:** Self (same seq) vs Cross (different seqs). Multi-head is how you run them.
- **6 layers:** Chosen by experiment, not derived. Modern models use way more.
- **Encoder/Decoder symmetry:** Convention, not requirement.
- **Learned projection:** A matrix multiplication where the matrix values come from training.
- **Output Embedding (Shifted Right):** Training trick — feed target sequence shifted by one, so model learns "predict next token."
- **Sequence vs Context Length:** Sequence = actual input; Context = maximum supported.
