# Fine-Tuning Explanation — How PrepMind Was Built

This document explains the full three-stage pipeline used to turn the raw
**Qwen/Qwen3-14B** base model into **PrepMind**, a GenAI / Agentic-AI knowledge
assistant, using **Unsloth** on Google Colab.

```
Base Model (Qwen3-14B)
   │
   ▼
Stage 1: Non-Instruction Fine-Tuning   (domain knowledge)
   │
   ▼
Stage 2: Instruction Fine-Tuning       (assistant behavior)
   │
   ▼
Stage 3: DPO Preference Alignment      (response quality & human tone)
   │
   ▼
Final Assistant (PrepMind)
```

An intuitive analogy: **training a new hire for a specialized job.**
Stage 1 is reading the company's internal documents (absorbing vocabulary and
context). Stage 2 is on-the-job training with a manual ("when asked X, answer Y").
Stage 3 is mentor feedback after real interactions ("both answers were correct,
but this one landed better — do more of that").

---

## Why fine-tune at all?

A base LLM is a *text completer*: it predicts the next token of whatever you give
it. It has broad knowledge but (a) no instruction-following behavior, (b) no
consistent persona or tone, and (c) no preference for genuinely *good* answers
over merely plausible ones. Prompting alone can partially patch (a) and (b), but
baking the behavior into the weights gives consistent results without re-explaining
everything in every prompt.

## Why Qwen3-14B?

- **Open weights** — can be downloaded, fine-tuned end-to-end, and self-hosted.
  None of this pipeline is possible against a closed API.
- **14B is the sweet spot** for a single-GPU project: strong capability, and with
  4-bit quantization + LoRA it fits in a Colab GPU's VRAM.
- Modern architecture (RoPE, ChatML chat format) that Unsloth supports natively.

## Why Unsloth?

Unsloth reimplements the performance-critical training kernels (attention, RoPE,
cross-entropy) in custom Triton code. Same math, ~2x faster training, and
significantly lower VRAM — which is precisely what makes a 14B fine-tune feasible
on a single Colab GPU.

## LoRA / QLoRA configuration used

| Setting | Value | Why |
|---|---|---|
| Quantization | 4-bit NF4 (QLoRA) | Frozen 14B base fits in ~12 GB VRAM |
| LoRA rank `r` | 32 | Good capacity/efficiency balance |
| `lora_alpha` | 32 | Standard 1:1 with rank |
| Target modules | q/k/v/o_proj, gate/up/down_proj | All attention + MLP projections |
| Dropout | 0 | Small clean dataset; Unsloth fast-path |
| Gradient checkpointing | `"unsloth"` | Extra VRAM savings for long sequences |
| Seed | 3407 | Reproducibility |

The same adapters are trained continuously through all three stages — each
notebook loads the previous stage's checkpoint and continues.

---

## Stage 1 — Non-Instruction Fine-Tuning (Continued Pre-Training)

- **Data:** `data/non_instruction_data.txt` — 63 sections of raw explanatory text
  about transformers, RAG, agents, fine-tuning, DPO, deployment. No Q&A format.
- **Objective:** plain next-token prediction (causal LM), identical to original
  pretraining, just on a narrow domain corpus.
- **Key hyperparameters:** learning rate **5e-5** (gentler than SFT — we want to
  *shift* representations, not overwrite them), packing enabled, 3 epochs.
- **What it achieves:** the model becomes more fluent in domain terminology and
  style *before* any assistant behavior is taught. It is still not an assistant
  after this stage — ask it a question and it will continue the text, not answer.

## Stage 2 — Instruction Fine-Tuning (SFT)

- **Data:** `data/instruction_dataset.jsonl` — 139 conversations in ChatML
  `messages` format, all sharing one system prompt (the "friendly expert tutor"
  persona).
- **Formatting:** each conversation is rendered with the ChatML chat template
  (`<|im_start|>role ... <|im_end|>`). The template must match exactly at
  inference time.
- **Loss masking:** `train_on_responses_only` sets labels to -100 for everything
  except the assistant's response tokens — the model is only graded on the
  answers it produces, never on reproducing the question.
- **Key hyperparameters:** learning rate **2e-4** (standard for LoRA SFT),
  3 epochs, small held-out validation split to watch for overfitting.
- **What it achieves:** this is the stage that turns a text-completer into an
  assistant — it now answers questions directly, in a consistent format and
  persona.

## Stage 3 — DPO Preference Alignment

- **Data:** `data/preference_dataset.jsonl` — 80 triples of
  (prompt, chosen response, rejected response). Both responses answer the same
  question; the chosen one is better along a *quality* dimension (tone, structure,
  completeness, concreteness) while the rejected one is plausible but flatter.
  Rejected responses are deliberately **not** garbage — subtle contrasts teach the
  model fine-grained taste; obvious contrasts teach it nothing new.
- **Method:** Direct Preference Optimization. The loss increases the margin
  between the model's log-probability of the chosen vs. rejected response,
  measured relative to a frozen reference. Unlike RLHF there is no separate
  reward model and no PPO loop — just a stable classification-style loss.
- **Reference model:** `ref_model=None` with LoRA — TRL computes reference
  log-probs by temporarily disabling the adapters. This is the standard
  memory-efficient QLoRA-DPO setup (no second 14B model in VRAM).
- **Key hyperparameters:** `beta = 0.1` (anchoring strength to the reference),
  learning rate **5e-6** (DPO is a refinement, not a rewrite), 3 epochs.
- **Metrics to watch:** `rewards/accuracies` should climb toward 1.0
  (the model prefers chosen over rejected) and `rewards/margins` should grow.
- **What it achieves:** SFT teaches *competence*, DPO teaches *taste*. Same
  knowledge, but answers become warmer, better structured, more complete —
  the "human touch" the project asks for.

---

## Why three stages instead of one?

Each stage fixes something the others cannot:

- DPO cannot run on a base model — it refines preferences between two
  *already-coherent* responses; it does not teach instruction-following from
  scratch.
- SFT alone produces correct-but-flat answers — it imitates its training
  examples but has no mechanism to compare "fine" against "genuinely good."
- CPT alone produces no assistant behavior at all — but skipping it means the
  instruction stage must teach domain vocabulary *and* format at once, and
  domain fluency suffers.

## Risks managed along the way

- **Catastrophic forgetting** — mitigated with LoRA (base weights frozen), a
  modest learning rate, few epochs, and out-of-domain spot checks.
- **Overfitting** — validation split monitored during SFT; small high-quality
  datasets overfit fast.
- **Template mismatch** — the single most common cause of "my fine-tune got
  worse"; the same ChatML template is attached in training and inference, and
  the tokenizer is saved with every checkpoint.
