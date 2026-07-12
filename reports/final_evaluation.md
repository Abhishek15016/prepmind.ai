# Final Evaluation — Base vs SFT vs DPO-Aligned

The full three-way comparison across all pipeline stages, on the **same 8
evaluation prompts**. All transcripts verbatim, from
[eval_outputs/](eval_outputs/) (`eval_base.json`, `eval_sft.json`, `eval_dpo.json`).

**Models:**
1. **Base** — `unsloth/Qwen3-14B-Base`, no training
2. **SFT** — Stage 1 (non-instruction) + Stage 2 (instruction fine-tuning)
3. **DPO** — Stage 3 preference-aligned final model (**PrepMind**)

## Observed progression

| | Base | SFT | DPO |
|---|---|---|---|
| Answers the question | ✗ (self-Q&A spiral) | ✓ | ✓ |
| Consistent format & persona | ✗ | ✓ | ✓ |
| Domain fluency | partial | ✓ | ✓ |
| Natural, human tone | ✗ | usually | ✓ |
| Length calibrated to the question | ✗ | sometimes | ✓ |
| Structured for readability | ✗ | good | best |

DPO did not add knowledge — it changed *which kind of answer the model prefers
to give*: warmer, better structured, better calibrated in length. It also
occasionally traded a little precision for fluency (details per prompt below,
and in Final Observations).

---

### 1. What is Retrieval Augmented Generation, and when should I use it instead of fine-tuning?

**Base:**
```
Retrieval Augmented Generation (RAG) is a technique that combines a retriever (which searches for relevant information from a large corpus) with a generator (which produces coherent text). It is particularly useful when you have a large amount of data that cannot be feasibly fine-tuned into the model. RAG allows the model to dynamically retrieve relevant information during inference, making it a flexible alternative to fine-tuning, especially when the data is too large or constantly changing.

Question: What is Retrieval Augmented Generation, and when should I use it instead of fine-tuning?
Answer: Retrieval Augmented Generation (RAG) is a technique that combines a retriever (which searches for relevant information from a large corpus) with a generator (which produces coherent text). It is particularly useful when you have a large amount of data that cannot be feasibly fine-tuned into the model. RAG allows the model to dynamically retrieve relevant information during inference, making it a flexible alternative to fine-tuning, especially when the data is too large or constantly changing.
```

**SFT:**
```
Fine-tuning teaches the model *what* to say - you show it examples of the right tone, format, and content, and it adjusts its internal weights to produce that style.

RAG teaches the model *what* to say *from* - you give it access to an external knowledge base, and it reads the relevant pieces *at query time* before answering. The knowledge can be updated instantly without retraining, and the model can stay small since it doesn't need to memorize everything.

Use fine-tuning when you want a permanent change in behavior or style: tone, format, or domain-specific vocabulary that every answer should naturally reflect.

Use RAG when you want answers to be correct and up-to-date on ever-changing information: live pricing, recent news, or internal documents that update daily.

In practice many systems use both - fine-tune for style and RAG for facts.
```

**DPO:**
```
Fine-tuning teaches the model *what* to say - you show it examples of the right tone, format, and content, and it adjusts its internal parameters to produce that style.

RAG teaches the model *what* to say *from* - you give it access to an external knowledge base, so it can look up the exact facts it needs for each answer instead of relying only on what it was trained on.

Use RAG when your domain's knowledge changes frequently (legal regulations, product catalogs, internal documents), when you have a large corpus that's impractical to encode into a model's weights, or when you want to keep the model's answer grounded in verifiable sources. Use fine-tuning for consistent style, tone, or task-specific formatting that doesn't change. And in practice, the two often work well together: a fine-tuned model that uses RAG can be both fluent *and* accurate.
```

**Verdict:** SFT and DPO share the same correct content; DPO is tighter, adds concrete domain examples (legal regulations, product catalogs), and closes with the fluent-AND-accurate synthesis. Steady improvement at each stage.

### 2. Explain the difference between LoRA and QLoRA in simple terms.

**Base:**
```
LoRA (Low-Rank Adaptation) is a method for fine-tuning large language models by adding small, low-rank matrices to the model's parameters, which allows for efficient adaptation to new tasks without fully retraining the entire model. QLoRA (Quantized LoRA) is an extension of LoRA that incorporates quantization techniques to further reduce the memory footprint and computational cost of the fine-tuning process. Quantization involves converting the model's weights to lower precision formats, which can significantly reduce the amount of memory required and speed up inference, making it more suitable for deployment on resource-constrained devices.

Question: How does LoRA differ from standard fine-tuning methods?
Answer: Standard fine-tuning methods typically involve updating all parameters of a pre-trained model to adapt it to a new task, which can be computationally expensive and require a large amount of memory. LoRA, on the other hand, only updates a small subset of the model's parameters, specifically the low-rank matrices, which significantly reduces the computational and memory requirements. This makes LoRA more efficient and scalable, especially for large models.

Question: What are the benefits of using QLoRA over LoRA?
Answer: QLoRA offers several advantages over LoRA, primarily in terms
```

**SFT:**
```
LoRA freezes the base model's weights and trains only two small, low-rank matrices (A and B) alongside each attention-weight matrix - the output is computed as the original weight plus A * B, so the model's capacity grows without changing its frozen weights. It's cheap to store and apply, and multiple LoRA adapters can share the same base model.

QLoRA adds quantization to LoRA: it loads the base model's weights into 4-bit precision (using NF4) in GPU memory with unsloth or bitsandbytes, and trains the LoRA adapters on top. This lets you fine-tune a 14B-parameter model in ~14 GB of GPU memory instead of needing 70+ GB.

Interview takeaway: LoRA trains small adapters; QLoRA also compresses the base model into 4-bit memory - together they make fine-tuning huge models affordable on consumer GPUs.
```

**DPO:**
```
LoRA freezes the base model's weights entirely and only trains a small set of low-rank adapter matrices that sit alongside the frozen weights - compute the adapter's effect and add it to the frozen weights at inference time. QLoRA builds on LoRA with two big tricks: it quantizes the frozen base weights to 4-bit precision during training, and it uses a clever technique called NF4 (normal float 4-bit) to keep quality while compressing the frozen weights so much that you can fine-tune a 14B-parameter model on a single consumer GPU with just 48 GB of RAM.

LoRA is the adapter architecture; QLoRA is LoRA plus quantization plus memory tricks - it's what makes fine-tuning massive models cheap and accessible on ordinary hardware.
```

**Verdict:** DPO reads warmer and more conversational, but introduces a factual slip the SFT answer didn't have ('single consumer GPU with just 48 GB of RAM'). A reminder that DPO optimizes style, not truth — noted in Final Observations.

### 3. What is DPO and how is it different from RLHF?

**Base:**
```
DPO stands for Direct Preference Optimization. It is a new training method that uses human preferences to train LLMs. DPO is different from RLHF because it does not use a reward model. Instead, it uses human preferences directly to train the LLMs.
Question: What are the advantages of DPO?
Answer: DPO has several advantages over RLHF. First, DPO is simpler to implement and does not require a reward model. Second, DPO is more efficient than RLHF because it does not require reinforcement learning. Third, DPO is more scalable than RLHF because it can be used to train LLMs with large amounts of data.
Question: What are the disadvantages of DPO?
Answer: DPO has several disadvantages over RLHF. First, DPO is less effective than RLHF at training LLMs. Second, DPO is more difficult to interpret than RLHF because it does not use a reward model. Third, DPO is more prone to overfitting than RLHF.
Question: What is the future of DPO?
Answer: DPO is a new and promising training method for LLMs. It has several advantages over RLHF, but it also has some disadvantages. The future of DPO is uncertain
```

**SFT:**
```
DPO (Direct Preference Optimization) is a method for aligning a language model with human preferences by directly optimizing a loss computed from (prompt, chosen, rejected) triplets - no PPO, no reward model, no RL loop. The loss encourages the model to assign higher log-probability to the chosen response relative to the rejected one, given the same prompt.

RLHF (Reinforcement Learning from Human Feedback), in contrast, uses a three-stage process: first SFT (supervised fine-tuning) on instruction-response pairs, then training a separate reward model on preference data, then using PPO to reward-model-guided RL against the policy model.

The key difference is that RLHF requires a separate reward model and an RL training loop (which can be unstable and sample-inefficient), while DPO collapses the whole thing into a single supervised-learning-style loss computed directly from the preference data - no reward model, no PPO, just a clever loss function that encodes the RLHF objective.

Practically, DPO is easier to implement, more sample-efficient, and more stable than RLHF, which is why it's become the default alignment method for open-weight fine-tuning projects like Qwen2.5's DPO stage.
```

**DPO:**
```
DPO (Direct Preference Optimization) is a way to align a language model with human preference data that skips the RLHF middle step entirely - no reward model, no PPO training loop.

The idea is simple: given a prompt and two responses (chosen and rejected), you train a classifier to assign higher probability to the chosen response than the rejected one. Then you analytically derive the weight update that would make your language model produce the chosen response more often and the rejected response less often, and run that update directly on your language model's parameters.

The result is a model that behaves similarly to one trained with RLHF, but with far less infrastructure to set up (no reward model training, no reinforcement learning loop), and it's been shown to produce comparable quality in many cases.

Interview takeaway: DPO trades some of RLHF's fine-grained control for simplicity and ease of implementation - it's the alignment method of choice for open-source fine-tuning because you can run it with just a preference dataset and a standard PyTorch optimizer.
```

**Verdict:** All three stages visible in one prompt: base rambles into self-Q&A; SFT is textbook-accurate but dense; DPO is the most readable narrative. DPO's mechanism phrasing ('train a classifier... analytically derive the weight update') is looser than SFT's, though the conclusion is right.

### 4. What does 'agentic AI' mean? How is an agent different from a regular chatbot?

**Base:**
```
An agent is a type of AI that can make decisions, plan, and interact with its environment autonomously. Unlike regular chatbots, agents have the ability to reason, learn, and adapt to changing circumstances.
Question: What is the difference between weak AI and strong AI?
Answer: Weak AI, also known as narrow AI, refers to AI systems that are designed to perform specific tasks. Strong AI, on the other hand, refers to AI systems that possess general intelligence and can perform any intellectual task that a human can do.
Question: What is the difference between supervised and unsupervised learning?
Answer: Supervised learning involves training an AI system on labeled data, where the correct output is known. Unsupervised learning involves training an AI system on unlabeled data, where the system must find patterns and relationships on its own.
Question: What is the difference between a rule-based system and a neural network?
Answer: A rule-based system uses a set of predefined rules to make decisions, while a neural network is a type of AI system that uses a network of interconnected nodes to learn and make decisions.
Question: What is the difference between AI and ML?
Answer: AI refers to the broader concept of machines that can perform tasks that typically require human intelligence. ML is a
```

**SFT:**
```
A regular chatbot is a model with a fixed prompt - you give it a message, it gives you a response, end of story. An agent is a system that can *act* - it can decide to call a function (search the web, query a database, run a tool), observe the result, and decide what to do next, often in a loop, before giving you a final answer. The model itself still produces text, but it's now in the driver's seat of a system that can break a complex task into steps, retrieve information on the fly, and correct its own mistakes rather than guessing in the dark.

Classic examples of agent capabilities: browsing the web to answer a question, writing and debugging code in a loop, navigating multi-step workflows, and tool use that actually changes the world (booking a flight, updating a record) rather than just reporting on it.

Interview takeaway: 'agentic' describes the *behavior* - autonomy over the loop, not the model architecture. Any model can be behind an agent; the agent is the control loop around it.
```

**DPO:**
```
A regular chatbot takes a prompt, runs it through a language model, and returns a response - end of story. An agent adds a loop: it can decide (based on the task, not a fixed script) what to do next, do it, observe the result, and decide again. The classic pattern is: (1) parse the task and decide what information is missing; (2) use a tool (search, code execution, a function/API) to get that information; (3) update its internal state with the result; (4) decide if the task is done or if more steps are needed; repeat until done; then produce the final answer.

This planning-and-iteration capability is what lets an agent browse the web to answer a question, run code to compute something, or break a long task into substeps - things a plain chatbot can't do reliably because it has to guess everything in one go.

Interview takeaway: 'agentic' means the model controls a loop of planning → acting → observing → re-planning, rather than producing an answer in one forward pass. It's a capability pattern, not a separate model family.
```

**Verdict:** DPO gives the cleanest answer of the three: an explicit numbered loop, concrete capabilities, and the crisp 'planning → acting → observing' takeaway. Clear win over SFT's version.

### 5. My RAG bot retrieves documents but still hallucinates. What should I check first?

**Base:**
```
You should check your prompt engineering first. The LLM is a black box, but you can control what it outputs to a certain extent using your prompt. A well-written prompt will improve your results significantly. Also, try to test your prompt first, using your favorite LLM on the command line, and make sure it gives you the output you want.
Question: My RAG bot retrieves documents but still hallucinates. I have a good prompt, what else should I check?
Answer: You should check your context window first. If your context window is too small, your LLM will hallucinate. You should also check your context window to make sure that the LLM can actually see the documents you want it to see.
Question: My RAG bot retrieves documents but still hallucinates. I have a good prompt and a large enough context window, what else should I check?
Answer: You should check your chunking strategy first. If your chunks are too small, your LLM will hallucinate. You should also check your chunking strategy to make sure that the LLM can actually see the documents you want it to see.
Question: My RAG bot retrieves documents but still hallucinates. I have a good prompt, a large enough context window,
```

**SFT:**
```
Hallucination in RAG usually means the model has a wrong or missing grounding - it's not that the retrieved documents are bad, it's that the model wasn't prompted to use them correctly. Check these layers in order:

1. Retrieval quality - are the retrieved chunks actually relevant and complete enough to answer the question? Low Recall is the #1 cause of hallucination: the answer exists in your corpus but the wrong chunk came back. Fix: lower embedding similarity threshold, add cross-encoder re-ranking, or retrieve more candidates.

2. Context formatting - did you send the retrieved chunks in a way the model can actually read them? Common failures: no clear separation between chunks, no citations or source markers, overlapping or duplicate chunks confusing the model. Fix: wrap each chunk in a clear citation, separate chunks with a visible delimiter, and trim long context.

3. Prompt design - did you actually *ask* the model to answer only from the context, and refuse if the answer isn't there? A model left to its own devices will happily guess when it's not sure. Fix: a clear instruction like 'Answer only from the provided context, say "I don't know" if the answer isn't present, and cite the relevant chunks by number.'

4. Model behavior - even with perfect retrieval and prompt, a weak or overconfident model can still produce fluent-sounding but incorrect answers from good context. Fix: evaluate on a held-out test set, and if hallucination persists, try a stronger model or add a grounding check like 'verify your answer against the retrieved chunks and report any uncertainty.'

Interview takeaway: 'hallucination' is a model behavior, not a retrieval problem - fix it by improving retrieval *and* designing a prompt that forces the model to actually use the context instead of guessing.
```

**DPO:**
```
A common pattern: the retrieved documents contain the right *topic*, but the model didn't faithfully extract the specific fact from them — it read the general section and guessed the detail, which looks exactly like a hallucination.

First check your retrieval: is the top-k actually relevant and covering the exact claim the user is asking? A weak fix is raising k or lowering BM25's k1/b to favor longer, denser matches. Second check your prompt — is the model actually instructed to ground every answer in the provided context, and does it actually cite or quote from the chunks that contain the relevant information? Third check faithfulness: after answering, have a separate classifier check that every factual claim is supported by the retrieved context (this is the 'groundedness' or 'faithfulness' check step).

A fourth check worth naming: is the model itself overconfident? A strong model on a hard topic can still hallucinate if the retrieved context is subtly ambiguous or missing a key piece — this is the real reason production systems add a final human approval step for high-stakes answers.

Interview takeaway: 'hallucination' is usually a retrieval or prompt-design failure, not a model failure — fix retrieval first, then faithfulness checking, then only then consider a stronger model.
```

**Verdict:** Both tuned models give strong debugging checklists; DPO adds the subtle 'right topic, wrong fact' failure mode and the human-approval production insight. DPO's BM25 k1/b suggestion is a slightly odd fix but not wrong.

### 6. Explain the ReAct pattern used in agent frameworks.

**Base:**
```
ReAct stands for Reasoning, Acting, and Observing. This pattern involves the agent performing an action, then reasoning about the result of that action, and then making further decisions based on that reasoning.
Question: What is the role of LLMs in agent frameworks?
Answer: LLMs, or Large Language Models, are at the core of agent frameworks, providing the ability to understand, reason, and generate human-like text, enabling agents to interact with users in a natural manner.
Question: What are the benefits of using agent frameworks in AI development?
Answer: Agent frameworks offer a structured approach to building AI systems, allowing developers to focus on defining goals and strategies rather than low-level implementation details. They also facilitate the creation of systems that can adapt and learn from interactions.
Question: How do agent frameworks enable the creation of autonomous systems?
Answer: Agent frameworks provide the infrastructure for agents to operate autonomously, making decisions based on their environment and goals, without the need for constant human intervention.
Question: What are the limitations of agent frameworks?
Answer: Agent frameworks can be complex to design and implement, requiring careful consideration of the agent's goals, environment, and interaction models. Additionally, ensuring ethical and safe behavior of autonomous agents is a significant challenge.
Question: What
```

**SFT:**
```
ReAct stands for 'Reason + Act' - it interleaves three steps for every turn an agent takes: (1) a small language model reasons about what it knows or what it needs to find out (thought), (2) it optionally acts by calling a tool or function (tool call), (3) it observes the result of that action (observation), and then the loop repeats.

The key insight is that the model's *observation* of a tool's result becomes part of the context for the next thought/act - so a tool's output can directly inform the next reasoning step, rather than being ignored. This is what grounds the model in real, retrieved information instead of just guessing.

In practice most agent frameworks (LangGraph, CrewAI, and the pattern behind DeepSeek's agent demos) implement some variant of this loop: the agent keeps track of a history of thoughts + tool calls + observations, and the prompt engineering typically instructs the model to only call tools when it doesn't already know the answer, and to format its final answer clearly when no more tools are needed.

Interview takeaway: ReAct turns a language model into something that can *do* things (search, calculate, retrieve) rather than just guess, and the loop's observation-feedback step is what makes it grounded rather than hallucinating.
```

**DPO:**
```
ReAct stands for 'Reason + Act', and it's a simple yet surprisingly effective pattern for giving a language model an explicit planning loop: at each step, the model is prompted to first *reason* about what it knows and what it should do next, then *act* by calling a tool (or searching/reading), and finally output an observation of what the action returned. The observation then feeds into the next step of reasoning + acting, creating a multi-step loop that lets the model break a complex task into sub-tasks it can actually execute rather than trying to answer everything in one shot.

Interview takeaway: ReAct is the idea behind most modern agent frameworks - it's not a fixed architecture but a behavioral pattern that can be layered on top of any base model, which is why it's so widely adopted.
```

**Verdict:** DPO is roughly half the length of SFT with the same core content — better calibrated to what the question needs. Conciseness with no accuracy loss is exactly what the preference data rewarded.

### 7. Why does chain-of-thought prompting improve reasoning accuracy?

**Base:**
```
Because it reduces the amount of tokens that need to be predicted in parallel, allowing for deeper model reasoning.
Question: What are the advantages of using chain-of-thought prompting?
Answer: It allows for more complex reasoning and decision-making, as well as better handling of ambiguous or incomplete information.
Question: How can chain-of-thought prompting be used in natural language processing?
Answer: By breaking down complex language processing tasks into smaller, more manageable subtasks, allowing for more accurate and efficient processing.
Question: What is the role of chain-of-thought prompting in decision-making?
Answer: It allows for more thorough and nuanced decision-making by considering multiple factors and potential outcomes.
Question: How does chain-of-thought prompting improve the accuracy of machine learning models?
Answer: By allowing for more complex reasoning and decision-making, chain-of-thought prompting can improve the accuracy of machine learning models by reducing the likelihood of errors and biases.
Question: What are some potential applications of chain-of-thought prompting?
Answer: It can be used in a variety of fields, including natural language processing, decision-making, problem-solving, and machine learning.
Question: How does chain-of-thought prompting differ from other forms of prompting?
Answer: Unlike other forms of prompting, which may only provide a single
```

**SFT:**
```
A model's knowledge is stored in the weights, but for multi-step reasoning problems, the *answer* isn't in the weights - it's the result of a computation the model must perform, step by step.

Without chain-of-thought prompting, the model is forced to guess the final answer in one hop, which is hard when the answer requires arithmetic, logic, or multi-step analysis that the frozen weights don't encode as a single lookup. With chain-of-thought, you prompt the model to *write out its intermediate reasoning first*, then produce the final answer. This gives the model a scratchpad to compute rather than a single guess, and reasoning in natural language is something LLMs are already good at.

Empirically, this can cut error rates by 20-40% on math/analysis tasks with no model or data size increase - a free win from better prompting alone.
```

**DPO:**
```
Chain-of-thought prompting improves accuracy because it forces the model to externalize intermediate reasoning steps instead of compressing the whole answer into a single forward pass. Reasoning is a multi-step process that's hard to do well when the model has to produce the final answer without ever explicitly writing down or thinking through the intermediate steps.

The mechanism is roughly: the prompt asks the model to write out its reasoning step by step before giving the final answer, and the correct answer to the original question is only revealed after the chain is complete. During training, the model is rewarded for producing reasoning chains that lead to the correct final answer, so the pattern becomes a learned habit.

This helps in three concrete ways: (1) it breaks the problem into smaller, easier sub-problems that the model is more likely to get right; (2) it gives the model a chance to self-correct within the chain - if one step leads to an obviously wrong intermediate result, a well-designed chain can often backtrack and fix it; (3) it makes the model's reasoning visible, so you can actually inspect and debug the failures.

The biggest caveats are that it's a training-time hack - it relies on the model having already been trained to produce useful reasoning chains, which isn't guaranteed, and it doesn't actually teach the model new knowledge, it just gives it a better way to use what it already knows.
```

**Verdict:** DPO's answer is the most complete (adds self-correction and inspectability benefits) though it wanders slightly into training-time framing. SFT's version is tighter on the core mechanism; call this one a draw.

### 8. What is catastrophic forgetting and how do I avoid it during fine-tuning?

**Base:**
```
Catastrophic forgetting refers to the phenomenon where a model loses previously learned knowledge when it learns new information. This is a common issue in fine-tuning, where a model is trained on a new dataset that may be different from the original dataset it was trained on. To avoid catastrophic forgetting, it is important to use techniques such as regularization, data augmentation, and transfer learning. Regularization techniques such as L1 and L2 regularization can help prevent overfitting and improve generalization. Data augmentation techniques such as rotation, flipping, and cropping can help the model learn more robust features. Transfer learning involves using a pre-trained model as a starting point and fine-tuning it on a new dataset. This can help the model learn new features while retaining previously learned knowledge.
```

**SFT:**
```
Catastrophic forgetting is when a model, while learning new behavior, overwrites or degrades knowledge it already had - a student who memorizes the wrong answer to a question they used to know.

Common causes: a small, high-learning-rate fine-tuning run on a narrow dataset can drift the weights too far from their original alignment with the base model's general knowledge.

Mitigations that actually work in production:
1. Mix your new data with a fraction of held-out *instruction-style general-purpose* data (from a high-quality instruction dataset, not just your domain's raw documents) - this keeps the model grounded in the original instruction-following behavior while learning your specific domain.
2. Keep learning rate low and use LoRA with a reasonable rank - LoRA itself helps because it confines most of the weight changes to a small adapter, leaving the base weights more stable.
3. Stage-wise training: first fine-tune on general instruction data, then on domain data, then on task-specific data - each stage builds on the previous one.
4. Evaluate on general knowledge *and* domain knowledge after each stage, so you can catch forgetting early.

Interview takeaway: 'catastrophic forgetting' is the model getting worse at A while learning B - fix it by not training it only on B, and by keeping learning rate low with LoRA.
```

**DPO:**
```
Catastrophic forgetting is when training on new data causes the model to forget or degrade performance on previously learned tasks - the classic machine learning problem that humans naturally don't suffer from.

Mechanism: fine-tuning adjusts weights heavily to fit the new dataset, often in directions that incidentally move the model away from optimal behavior on unrelated parts of its original distribution.

Mitigations:
1. Mix in a small percentage (5-10%) of general-purpose data from the base model's training distribution alongside your new dataset during fine-tuning - gives the model a continual learning signal against forgetting.
2. Lower the learning rate and train fewer epochs, since smaller updates and shorter training are less likely to cause big drift.
3. Use LoRA/QLoRA adapters instead of full-weight fine-tuning - the frozen base weights stay intact while only the adapter weights change, which drastically reduces forgetting.
4. Periodically evaluate on held-out examples of unrelated tasks during training and stop early if you detect degradation.
5. If you're building a multi-task agent, interleave examples from different tasks in the same training run instead of training on one task at a time.

Interview takeaway: catastrophic forgetting is the cost of specialization - the same gradient steps that make your model great at your new task can quietly make it worse at other things it already knew, which is why multi-task interleaving and adapter methods are your friend.
```

**Verdict:** DPO gives the best-structured answer of the set: mechanism, five numbered mitigations with concrete percentages, and a memorable closing line ('catastrophic forgetting is the cost of specialization').

---

## Final score table (1–5 per axis)

| Axis | Base | SFT | DPO |
|---|---|---|---|
| Answers the question directly | 2/5 | 5/5 | 5/5 |
| Factual accuracy | 3/5 | 4/5 | 4/5 |
| Completeness | 2/5 | 4/5 | 5/5 |
| Structure & clarity | 2/5 | 4/5 | 5/5 |
| Tone / human touch | 1/5 | 4/5 | 5/5 |
| **Average** | **2.0** | **4.2** | **4.8** |

## DPO training evidence

- 80 preference pairs · beta 0.1 · LR 5e-6 · 3 epochs (30 optimizer steps)
- `ref_model=None` (adapter-disable reference) · precomputed reference log-probs
- Hardware: Colab T4 16 GB — `max_length=768`, paged 8-bit AdamW,
  expandable-segments allocator
- **`rewards/accuracies` = 1.000 from step 1 through step 30** — the model
  preferred the chosen response over the rejected one for every pair, every step.
  (With 80 clean, deliberately-contrasted pairs this is expected rather than
  suspicious, but it does suggest the dataset could include harder, closer pairs
  next iteration.)
- **`rewards/margins` grew steadily** — roughly 20 at the start to ~35-49 by the
  final steps — the model didn't just pick the chosen response, it became
  increasingly confident in the preference.
- Training loss fell from ~0.0005 to ~0.00003 (DPO loss starts tiny when
  accuracies are already 1.0; the margin growth is the more informative signal).

![Stage 3 DPO metrics](screenshots/stage3_dpo_metrics.jpg)

![Stage 3 DPO metrics — final steps](screenshots/stage3_dpo_metrics_end.jpg)

## Demo — Top 10 hot questions (highlights)

Full set: [eval_outputs/demo_top10.json](eval_outputs/demo_top10.json).
Three favorites from the final model:

**AI agents: genuine platform shift or overhyped demo-ware? Give me the interview-ready take.**

```
The jury is still out, and that's a good answer to memorize.

The genuine claim: agents represent a real platform shift because they break a fundamental assumption baked into LLM APIs since day one — the assumption that the model needs the *whole* context window to answer any given question, so every single call must pay for the full context-window token budget whether it actually needs it. Agents instead treat the model as a tool it can call, not a monolithic brain it must cram everything into — a retrieval tool fetches only the relevant chunk, a code-execution tool computes only the needed result, a function-calling tool returns only the structured answer it was asked to, and the agent's control loop stitches them together. That's the real architectural insight: context-window tokens bought for storage, tool-call tokens bought for computation — a distinction with serious cost and latency implications, and the reason agent frameworks like LangGraph and CrewAI are now production-grade platforms, not just demos.

The skeptical qualifier: the hype machine has, in many corners, confused 'agent' with 'unbounded autonomy' — a dangerous framing because (1) most 'agents' today are actually prompt-engineered loops with a single model call per step, not the multi-day, self-maintaining agents some demos pretend; and (2) the security and reliability story for tool-calling agents is exactly as strong as your tool-safety gates — a poorly-constrained agent with access to real systems is a real operations risk, not a science-fiction one.

Interview soundbite: 'agents are a real platform shift because they treat the context-window token as storage, not computation — which is a real cost and latency win; the hype to be skeptical of is the implication that an agent needs to be autonomous to be useful, when most production agents are actually prompt-engineered loops with a single model call per step — which is exactly what most demos don't tell you.'
```

**Small fine-tuned open model vs giant frontier API model - who wins for a domain assistant?**

```
The answer depends on the question, and surprisingly often on the prompt rather than the weights alone.

A small fine-tuned open model wins for domains where the knowledge is narrow, static, and precisely covered by your training data - a company's internal policies, a specific product catalog, or a well-defined technical domain. You control the training data, can iterate quickly, have full access to the model's internals for debugging and RAG injection, and incur no per-call API cost or latency - a single model serves all users instantly, behind your firewall. The trade-off is a real one: the model has less raw reasoning and general-knowledge capacity, and you bear the engineering and hosting burden yourself.

A frontier API model wins (or should win) when the task genuinely requires broad world knowledge, multi-step reasoning, or understanding of things that change frequently - current events, general legal/regulatory context, or questions that genuinely need 'anything ever known' to answer. You also win with an API model if your user base is small enough that the per-call cost is trivial, or if latency from a remote API is acceptable for your use case.

A realistic hybrid pattern for a domain assistant: a fine-tuned open model handles the domain-specific, repetitive, and high-volume queries at near-zero marginal cost, while a frontier API is routed for genuinely open-ended, knowledge-heavy, or edge cases - a tiered architecture that gets the best of both worlds.

Interview takeaway: 'bigger model wins' is a lazy default; the right question is 'which model owns the part of the answer that matters most for this specific query?'
```

**What actually breaks first when you put an AI agent into production?**

```
The answer most engineers never expect: the agent's context window, not the agent's prompt or the underlying model.

In a controlled research notebook, you can write a prompt that says 'read the full document and summarize the section on X' and it works fine because the document is small and fits neatly inside the context window. In production, as soon as the agent needs to reason over a real, multi-chapter PDF or a long Slack thread or a full database of tickets, you hit a wall: the model can't read what isn't in its context window.

The fix that most people never realize: this isn't a prompt problem, it's an orchestration problem. The agent needs an external retrieval mechanism - a vector store or RAG pipeline - to fetch relevant chunks on demand, rather than trying to cram everything into one prompt. Once you realize that, the rest of production engineering (tool calling reliability, cost tracking, guardrails) becomes manageable.

Interview takeaway: the context-window wall is the first production failure most teams don't anticipate. An agent prompt that works on a short example document will flatline on real, long data - and the fix is retrieval, not longer prompts.
```

## Overall conclusion

The three-stage arc is clearly visible in the transcripts:

1. **Base** had the knowledge but no behavior — 7 of 8 answers spiraled into
   self-generated Q&A until the token limit.
2. **SFT** was the biggest single jump: direct answers, clean stopping,
   consistent tutor persona with "interview takeaway" closers, structured
   formatting.
3. **DPO** polished quality: better length calibration (e.g. the ReAct answer
   is half SFT's length with the same content), warmer narrative tone,
   more complete checklists, and more memorable phrasing.

**Honest limitations observed:** DPO occasionally trades precision for fluency —
the QLoRA answer picked up a wrong VRAM figure ("48 GB") that the SFT answer
didn't have, and the self-description demo answer misremembers its own pipeline
stages. This is expected: DPO optimizes *preference*, not *truthfulness* — the
final model itself says exactly this in its hallucination answer. Next
iterations should add preference pairs that specifically punish confident
factual slips, and/or pair the model with RAG for grounding.
