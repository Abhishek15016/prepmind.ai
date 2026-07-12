"""PrepMind — simple inference script for the final DPO-aligned assistant.

Loads the Stage-3 DPO LoRA checkpoint (base Qwen3-14B in 4-bit + adapters) and
runs an interactive question-answer loop in the terminal.

Usage:
    python src/inference.py --model /path/to/stage3_dpo_lora
    python src/inference.py --model /path/to/stage3_dpo_lora --question "What is DPO?"

Requirements: a CUDA GPU with ~12 GB+ VRAM (the base model loads in 4-bit).
"""

import argparse

import torch
from transformers import TextStreamer
from unsloth import FastLanguageModel

# Must match the system prompt used during instruction fine-tuning and DPO.
SYSTEM_PROMPT = (
    "You are a friendly expert tutor in Generative AI and Agentic AI. "
    "Explain concepts in depth with intuitive analogies, practical production insight, "
    "and interview-ready takeaways, in a clear and engaging style."
)

MAX_SEQ_LENGTH = 2048


def load_model(model_path: str):
    print(f"Loading model from {model_path} (this can take a few minutes)...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )
    # When loading from the HF Hub, the tokenizer resolves from the base model,
    # which has no chat template — re-attach the ChatML template used in training.
    from unsloth.chat_templates import get_chat_template
    tokenizer = get_chat_template(tokenizer, chat_template="chatml")
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def answer(model, tokenizer, question: str, max_new_tokens: int, temperature: float) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    streamer = TextStreamer(tokenizer, skip_prompt=True)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=0.9,
            do_sample=True,
            streamer=streamer,
        )
    return tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
    )


def main():
    parser = argparse.ArgumentParser(description="Chat with the PrepMind assistant.")
    parser.add_argument(
        "--model",
        default="stage3_dpo_lora",
        help="Path to the DPO-aligned LoRA checkpoint (default: stage3_dpo_lora)",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Ask a single question and exit (omit for interactive mode)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)

    if args.question:
        answer(model, tokenizer, args.question, args.max_new_tokens, args.temperature)
        return

    print("\nPrepMind — GenAI / Agentic AI knowledge assistant")
    print("Type your question and press Enter. Type 'exit' or 'quit' to leave.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break
        print("\nPrepMind: ", end="", flush=True)
        answer(model, tokenizer, question, args.max_new_tokens, args.temperature)
        print()


if __name__ == "__main__":
    main()
