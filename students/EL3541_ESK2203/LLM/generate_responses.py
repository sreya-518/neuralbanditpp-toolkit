import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


MODELS = {
    "math": "Qwen/Qwen2.5-Math-1.5B-Instruct",
    "coding": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "general": "google/gemma-2-2b-it"
}

MAX_TOKENS = {
    "math": 512,
    "coding": 1024,
    "qa": 256
}


def format_prompt(prompt, domain):

    if domain == "math":
        return (
            prompt
            + "\n\nSolve the problem and put your "
            "final numerical answer in \\boxed{}."
        )

    if domain == "coding":
        return (
            prompt
            + "\n\nReturn the complete Python function "
            "implementation. Return code only."
        )

    if domain == "qa":
        return (
            prompt
            + "\n\nProvide only the short factual "
            "answer without explanation."
        )

    raise ValueError(f"Unknown domain: {domain}")


def load_completed(output_path, model_key):

    completed = set()

    if not output_path.exists():
        return completed

    # Recover an incomplete final line if interrupted.
    with output_path.open("rb+") as f:

        while True:

            position = f.tell()
            line = f.readline()

            if not line:
                break

            try:
                record = json.loads(line)

            except (json.JSONDecodeError, UnicodeDecodeError):

                if f.read(1):
                    raise ValueError(
                        "Corrupted record inside output file"
                    )

                f.seek(position)
                f.truncate()
                break

            if record["model"] != model_key:
                raise ValueError("Incorrect model in output")

            completed.add(record["id"])

        # Ensure the final record ends with a newline.
        f.seek(0, 2)

        if f.tell() > 0:
            f.seek(-1, 2)

            if f.read(1) != b"\n":
                f.write(b"\n")

    return completed


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=MODELS,
        required=True
    )

    parser.add_argument(
        "--output-dir",
        default="data/responses_v2"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    df = pd.read_parquet("data/prompts.parquet")

    if df["id"].duplicated().any():
        raise ValueError("Duplicate prompt IDs")

    # Shuffle reproducibly so early results include
    # multiple domains.
    df = df.sample(
        frac=1,
        random_state=42
    ).reset_index(drop=True)

    if args.limit is not None:
        df = df.head(args.limit)

    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / f"responses_{args.model}.jsonl"
    )

    completed = load_completed(
        output_path,
        args.model
    )

    pending = df[
        ~df["id"].isin(completed)
    ]

    total = len(pending)

    print("Total target prompts:", len(df))
    print("Already completed:", len(df) - total)
    print("Remaining prompts:", total)

    if total == 0:
        print("All prompts already completed.")
        return

    model_name = MODELS[args.model]

    print(f"Loading {model_name}...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    model.eval()

    start_run = time.perf_counter()

    with output_path.open("a", encoding="utf-8") as f:

        for i, (_, row) in enumerate(
            pending.iterrows(),
            start=1
        ):

            prompt = format_prompt(
                row["prompt"],
                row["domain"]
            )

            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]

            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(
                [text],
                return_tensors="pt",
                add_special_tokens=False
            ).to(model.device)

            max_tokens = MAX_TOKENS[row["domain"]]

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            start = time.perf_counter()

            with torch.inference_mode():

                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            latency = time.perf_counter() - start

            generated = outputs[0][
                inputs.input_ids.shape[1]:
            ]

            response = tokenizer.decode(
                generated,
                skip_special_tokens=True
            )

            record = {
                "id": row["id"],
                "domain": row["domain"],
                "model": args.model,
                "model_name": model_name,
                "response": response,
                "latency_seconds": latency,
                "generated_tokens": len(generated),
                "max_new_tokens": max_tokens,
                "hit_token_limit": (
                    len(generated) >= max_tokens
                ),
                "prompt_version": "v3"
            }

            f.write(json.dumps(record) + "\n")
            f.flush()

            elapsed = time.perf_counter() - start_run

            average_time = elapsed / i

            remaining_hours = (
                average_time * (total - i) / 3600
            )

            print(
                f"[{i}/{total}] "
                f"{row['id']} | "
                f"{row['domain']} | "
                f"{latency:.2f}s | "
                f"ETA: {remaining_hours:.2f} hrs",
                flush=True
            )

    print(f"Saved responses to {output_path}")


if __name__ == "__main__":
    main()