"""Upload the three PrepMind stage adapters to the Hugging Face Hub.

GitHub cannot host the checkpoints (~514 MB each; GitHub's limit is 100 MB/file),
so the Hub is where the model weights live. After uploading, the demo notebooks
can load them with SOURCE = "hub" — no Google Drive needed, and anyone can run
the demo.

Usage (from the repo root, with the local checkpoint copies in prepmind/):

    pip install huggingface_hub
    python scripts/upload_adapters_to_hf.py --user <your-hf-username> --token hf_xxx

Get a WRITE token at https://huggingface.co/settings/tokens. Instead of --token
you can also run `huggingface-cli login` once, or set the HF_TOKEN env var.
"""

import argparse
import os

from huggingface_hub import HfApi

STAGES = [
    ("prepmind/stage1_cpt_lora", "prepmind-qwen3-14b-stage1-cpt",
     "Stage 1: non-instruction (continued pre-training) LoRA adapter"),
    ("prepmind/stage2_sft_lora", "prepmind-qwen3-14b-stage2-sft",
     "Stage 2: instruction fine-tuned (SFT) LoRA adapter"),
    ("prepmind/stage3_dpo_lora", "prepmind-qwen3-14b-stage3-dpo",
     "Stage 3: DPO preference-aligned LoRA adapter (final PrepMind model)"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", required=True, help="Your Hugging Face username")
    parser.add_argument("--token", default=None,
                        help="HF write token (or use HF_TOKEN env / huggingface-cli login)")
    parser.add_argument("--private", action="store_true",
                        help="Create the model repos as private")
    args = parser.parse_args()

    token = args.token or os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    for local_dir, repo_name, description in STAGES:
        if not os.path.isdir(local_dir):
            print(f"SKIP {local_dir} — folder not found (copy it from Drive first)")
            continue
        repo_id = f"{args.user}/{repo_name}"
        print(f"\n=== {local_dir}  ->  https://huggingface.co/{repo_id} ===")
        api.create_repo(repo_id=repo_id, repo_type="model",
                        private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=local_dir,
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Upload PrepMind adapter — {description}",
        )
        print(f"done: {repo_id}")

    print("\nAll done. In the demo notebooks set:")
    print(f'  SOURCE = "hub"')
    print(f'  HF_USER = "{args.user}"')


if __name__ == "__main__":
    main()
