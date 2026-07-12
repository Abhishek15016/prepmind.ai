# PrepMind — GenAI / Agentic-AI Knowledge Assistant

A domain-specific AI assistant built by fine-tuning the open-source
**Qwen/Qwen3-14B** model with **[Unsloth](https://github.com/unslothai/unsloth)**
through a complete three-stage pipeline — continued pre-training, instruction
fine-tuning, and DPO preference alignment — entirely on **Google Colab**.

```
Base Model (Qwen3-14B)
   │
   ▼
Stage 1: Non-Instruction Fine-Tuning      notebooks/non_instruction_finetuning.ipynb
   │
   ▼
Stage 2: Instruction Fine-Tuning (SFT)    notebooks/instruction_finetuning.ipynb
   │
   ▼
Stage 3: DPO Preference Alignment         notebooks/dpo_alignment.ipynb
   │
   ▼
Final Assistant: PrepMind                 src/inference.py
```

---

## 1. Business problem

Teams and learners working with Generative AI and Agentic AI face a flood of
fast-moving concepts — RAG, LoRA/QLoRA, DPO, agents, tool use, multi-agent
frameworks — scattered across papers, blogs, and docs. General-purpose chatbots
answer these questions inconsistently: sometimes accurate but robotic, sometimes
fluent but shallow, and rarely in a voice suited to *learning* (analogies,
production insight, interview-ready takeaways).

**PrepMind** solves this with a specialized knowledge assistant that:

- answers GenAI / agentic-AI questions **accurately and in depth**
- explains with **intuitive analogies and a natural human touch**
- adds **practical production insight and interview-ready takeaways**
- runs on **self-hosted open weights** — no API dependency, full data privacy

The demo showcase: the **Top-10 super-hot GenAI/agentic questions** (Will RAG
die? Are agents overhyped? Fine-tuning vs RAG vs agents — what to master?)
answered by the final model.

## 2. Dataset details

All three datasets were purpose-built for this domain and live in [data/](data/):

| File | Records | Format | Used in |
|---|---|---|---|
| `non_instruction_data.txt` | 63 sections (~113 KB) | Raw domain text, sections split by an 80-char `=` rule | Stage 1 |
| `instruction_dataset.jsonl` | 139 conversations | `{"messages": [system, user, assistant]}` (ChatML roles) | Stage 2 |
| `preference_dataset.jsonl` | 80 pairs | `{"prompt": [...], "chosen": [...], "rejected": [...]}` | Stage 3 |

**Design choices:**

- One consistent **system prompt / persona** across instruction and preference
  data: *"a friendly expert tutor in Generative AI and Agentic AI…"*
- Topics span transformers & attention, RAG & embeddings, LoRA/QLoRA, SFT, DPO/
  ORPO/RLHF, agents (ReAct, tool use, memory, multi-agent), prompt engineering,
  evaluation, hallucination & safety, deployment.
- Preference pairs are **deliberately subtle**: the rejected answer is factually
  fine but flat, incomplete, or robotic — the chosen answer adds structure,
  warmth, and concreteness. Subtle contrasts are what teach DPO real "taste";
  obviously-broken rejected answers teach nothing new.

## 3. Base model

- **Model:** [Qwen/Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) — loaded as
  `unsloth/Qwen3-14B-Base` (the raw, non-instruction-tuned variant)
- **Why:** open weights (fine-tunable end-to-end, self-hostable), modern
  architecture, and 14B is the largest size that trains comfortably on a single
  Colab GPU with QLoRA + Unsloth.
- **Loading:** 4-bit NF4 quantization (QLoRA) — the frozen base fits in ~12 GB VRAM.

## 4. Stage 1 — Non-instruction fine-tuning approach

Notebook: [notebooks/non_instruction_finetuning.ipynb](notebooks/non_instruction_finetuning.ipynb)

- Plain **causal-LM (next-token prediction)** on raw domain text — no chat
  format, no Q&A. This is continued pre-training / domain adaptation.
- Shifts the model's vocabulary and internal representations toward GenAI /
  agentic topics *before* teaching it to behave like an assistant.
- Gentle learning rate (**5e-5**), sequence packing, 3 epochs.
- Also produces the **base-model evaluation** (before any training) used in the
  final comparison.

## 5. Stage 2 — Instruction fine-tuning approach

Notebook: [notebooks/instruction_finetuning.ipynb](notebooks/instruction_finetuning.ipynb)

- Loads the Stage-1 checkpoint and continues training the same LoRA adapters.
- Conversations rendered with the **ChatML chat template**
  (`<|im_start|>role … <|im_end|>`) — the exact same template used at inference.
- **Loss masking** via Unsloth's `train_on_responses_only`: loss is computed
  only on assistant-response tokens, never on the prompt.
- LR **2e-4**, 3 epochs, small held-out validation split to watch overfitting.
- Output: a model that actually *answers questions* in a consistent persona.

## 6. Stage 3 — DPO alignment approach

Notebook: [notebooks/dpo_alignment.ipynb](notebooks/dpo_alignment.ipynb)

- **Direct Preference Optimization** on 80 (prompt, chosen, rejected) triples.
- `ref_model=None` — TRL computes reference log-probs by temporarily disabling
  the LoRA adapters, so no second 14B model needs to fit in VRAM (the standard
  memory-efficient QLoRA-DPO setup, patched by Unsloth's `PatchDPOTrainer`).
- **beta 0.1**, LR **5e-6**, 3 epochs (~30 optimizer steps).
- Watched `rewards/accuracies` (→ 1.0) and `rewards/margins` (growing) during
  training.
- **SFT teaches competence; DPO teaches taste** — same knowledge, but the model
  now *prefers* the warmer, better-structured, more complete answer.

## 7. LoRA / QLoRA configuration

| Setting | Value |
|---|---|
| Quantization | 4-bit NF4 (QLoRA) |
| LoRA rank `r` / `lora_alpha` | 32 / 32 |
| Target modules | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| LoRA dropout / bias | 0 / none |
| Max sequence length | 2048 |
| Gradient checkpointing | `"unsloth"` |
| Optimizer | `adamw_8bit` |
| Effective batch size | 8 (per-device 1–2 × grad-accum 8–4) |
| Seed | 3407 |

The same adapters are trained continuously through all three stages; each
notebook loads the previous checkpoint from Google Drive and continues.

## 8. Training screenshots / logs

All three stages ran on a **Google Colab T4 (16 GB)**.

| Stage | Steps | Time | Peak VRAM | Key metric |
|---|---|---|---|---|
| 1 — CPT | 24 (3 epochs) | 8.9 min | 12.0 GB | loss ~2.5 → ~2.4 |
| 2 — SFT | 51 (3 epochs) | 18.3 min | 13.3 GB | train loss 2.13 → 1.29 |
| 3 — DPO | 30 (3 epochs) | — | — | `rewards/accuracies` = **1.0**, margins 20 → 49 |

**Stage 1 — non-instruction fine-tuning (causal LM on domain text):**

![Stage 1 CPT training loss](reports/screenshots/stage1_cpt_training.jpg)

**Stage 2 — instruction fine-tuning (loss on assistant responses only, with validation):**

![Stage 2 SFT training and validation loss](reports/screenshots/stage2_sft_training.jpg)

**Stage 3 — DPO (note `rewards/accuracies` pinned at 1.0 and growing `rewards/margins`):**

![Stage 3 DPO metrics](reports/screenshots/stage3_dpo_metrics.jpg)
![Stage 3 DPO metrics — final steps](reports/screenshots/stage3_dpo_metrics_end.jpg)

## 9. Before vs after — output comparison

Full verbatim transcripts: [reports/final_evaluation.md](reports/final_evaluation.md)
· raw JSON: [reports/eval_outputs/](reports/eval_outputs/)

**Prompt:** *"What is DPO and how is it different from RLHF?"*

**Base model** — answers one line, then interviews itself until the token limit:

> DPO stands for Direct Preference Optimization. It is a new training method that uses human preferences to train LLMs. […]
> **Question: What are the advantages of DPO?**
> Answer: DPO has several advantages over RLHF. […]
> **Question: What are the disadvantages of DPO?**
> Answer: […] *(keeps generating fake Q&A turns — never stops)*

**SFT model** — direct, accurate, structured, stops cleanly:

> DPO (Direct Preference Optimization) is a method for aligning a language model with human preferences by directly optimizing a loss computed from (prompt, chosen, rejected) triplets — no PPO, no reward model, no RL loop. […] RLHF, in contrast, uses a three-stage process: first SFT, then training a separate reward model, then PPO. […] Practically, DPO is easier to implement, more sample-efficient, and more stable.

**DPO model (PrepMind)** — same content, warmer narrative voice, interview-ready close:

> DPO is a way to align a language model with human preference data that skips the RLHF middle step entirely — no reward model, no PPO training loop. The idea is simple: given a prompt and two responses (chosen and rejected) […] **Interview takeaway:** DPO trades some of RLHF's fine-grained control for simplicity — it's the alignment method of choice for open-source fine-tuning.

Measured across all 8 evaluation prompts (5-point scale, 5 axes):
**Base 2.0 → SFT 4.2 → DPO 4.8** average.

## 10. Repository structure

```
PrepMind/
├── data/
│   ├── non_instruction_data.txt      # Stage 1 corpus (63 sections)
│   ├── instruction_dataset.jsonl     # Stage 2 conversations (139)
│   └── preference_dataset.jsonl      # Stage 3 preference pairs (80)
├── notebooks/
│   ├── non_instruction_finetuning.ipynb
│   ├── instruction_finetuning.ipynb
│   ├── dpo_alignment.ipynb
│   ├── demo_inference.ipynb          # chat with the final model on Colab
│   └── gradio_demo.ipynb             # side-by-side 3-stage web UI (public link)
├── reports/
│   ├── base_model_evaluation.md
│   ├── sft_model_comparison.md
│   ├── final_evaluation.md
│   ├── fine_tuning_explanation.md
│   └── eval_outputs/                 # raw model outputs (base/sft/dpo + demo)
├── scripts/
│   └── upload_adapters_to_hf.py      # one-time upload of adapters to HF Hub
├── src/
│   └── inference.py
├── README.md
└── requirements.txt
```

## 11. How to run

**Training (Google Colab, GPU runtime — L4/A100 recommended, T4 works):**

1. Open the three notebooks in order on Colab; each mounts Google Drive and
   saves its checkpoint to `MyDrive/prepmind/` for the next one.
2. In each notebook, either clone this repo or upload the `data/` folder.
3. Run top to bottom: Stage 1 → Stage 2 → Stage 3.

**Live demo — side-by-side web UI (best for presenting):**

Open [notebooks/gradio_demo.ipynb](notebooks/gradio_demo.ipynb) on Colab with a
GPU runtime. It loads the 4-bit base **once** and hot-swaps all three stage
adapters, serving a Gradio app (with a public `gradio.live` link) where one
question is answered by Stage 1 (CPT), Stage 2 (SFT), and Stage 3 (DPO) in
three parallel chat panels — the whole pipeline story on one screen.

**Simple chat demo (Colab):**

Open [notebooks/demo_inference.ipynb](notebooks/demo_inference.ipynb) on Colab
with a GPU runtime. It loads `stage3_dpo_lora` from your Drive and gives you an
interactive chat cell plus the top-10 hot-questions showcase. No datasets or
training needed.

**Model weights (Hugging Face Hub):** GitHub can't host the adapters (~514 MB
each, over its 100 MB file limit), so all three stage checkpoints are published
on the Hub — the demo notebooks load them from there by default (`SOURCE = "hub"`),
no Google Drive needed:

| Stage | Model |
|---|---|
| 1 — Non-instruction CPT | [abhishek15016/prepmind-qwen3-14b-stage1-cpt](https://huggingface.co/abhishek15016/prepmind-qwen3-14b-stage1-cpt) |
| 2 — Instruction SFT | [abhishek15016/prepmind-qwen3-14b-stage2-sft](https://huggingface.co/abhishek15016/prepmind-qwen3-14b-stage2-sft) |
| 3 — DPO aligned (final) | [abhishek15016/prepmind-qwen3-14b-stage3-dpo](https://huggingface.co/abhishek15016/prepmind-qwen3-14b-stage3-dpo) |

They were uploaded once with `python scripts/upload_adapters_to_hf.py --user abhishek15016`.

**Inference (local — requires an NVIDIA GPU with ~12 GB+ VRAM):**

```bash
pip install -r requirements.txt
# interactive chat
python src/inference.py --model abhishek15016/prepmind-qwen3-14b-stage3-dpo
# one-shot question
python src/inference.py --model abhishek15016/prepmind-qwen3-14b-stage3-dpo --question "What is DPO?"
```

## 12. Final observations

- **The base model had knowledge but zero behavior.** Most answers opened with a
  roughly correct paragraph, then spiraled into self-generated `Question:/Answer:`
  turns on 7 of 8 prompts, running to the token limit every time.
- **SFT was the single largest jump** (avg score 2.0 → 4.2): direct answers,
  clean stopping, consistent tutor persona with "interview takeaway" closers,
  and structured formatting appeared all at once.
- **DPO polished quality, not knowledge** (4.2 → 4.8): better length calibration
  (its ReAct answer is half the SFT length with the same content), warmer
  narrative tone, more complete checklists, more memorable phrasing.
- **Honest limitation:** DPO occasionally trades precision for fluency — one
  answer picked up a wrong VRAM figure the SFT answer didn't have. DPO optimizes
  *preference*, not *truthfulness*; the final model itself explains this
  distinction when asked about hallucination.
- Full evidence: [reports/final_evaluation.md](reports/final_evaluation.md) and
  the top-10 hot-questions demo in
  [reports/eval_outputs/demo_top10.json](reports/eval_outputs/demo_top10.json).

## 13. Challenges faced

- **Fitting 14B on one Colab GPU** — solved with QLoRA (4-bit base) + Unsloth's
  memory-efficient kernels and gradient checkpointing.
- **Embedding-layer training for CPT** — Unsloth's continued-pretraining recipe
  optionally trains `embed_tokens`/`lm_head`, but for 14B that adds ~1.5B trainable
  parameters and does not fit in Colab VRAM; standard LoRA modules were sufficient
  since the domain introduces no new vocabulary.
- **Reference model for DPO in low VRAM** — used the adapter-disabling trick
  (`ref_model=None`) instead of loading a second 14B model.
- **Chat-template consistency** — the #1 silent quality killer; the exact ChatML
  template is attached in training and shipped with every saved checkpoint.
- **Colab session limits** — checkpoints saved to Drive after every stage so any
  disconnect only costs the current stage.
- **Preference-data quality** — early rejected samples were "too obviously bad";
  rewritten to be plausible-but-flat so DPO learns a fine-grained signal.

## 14. Future improvements

- Grow the preference dataset (300–1000 pairs) with LLM-judge-assisted ranking
  of sampled SFT outputs.
- Try **ORPO** (single-stage, no reference model) and compare against DPO.
- Add a **RAG layer** over fresh papers/blogs so knowledge stays current while
  the fine-tune keeps the voice.
- Export **GGUF (q4_k_m)** for local serving via llama.cpp / Ollama.
- Automated **LLM-as-judge evaluation** with win-rates on held-out prompts,
  replacing manual scoring.
- Larger CPT corpus (papers, docs) for deeper domain fluency.

---

*Built with [Unsloth](https://github.com/unslothai/unsloth) 🦥 on Google Colab.*
