"""Cache seven frozen Yes/No Qwen scores for each prepared Covertype row."""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np

from run import cache_for, read_rows

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
COVERS = ("Spruce/Fir", "Lodgepole Pine", "Ponderosa Pine", "Cottonwood/Willow",
          "Aspen", "Douglas-fir", "Krummholz")
FEATURES = ("Elevation", "Aspect", "Slope", "Horizontal distance to hydrology",
            "Vertical distance to hydrology", "Horizontal distance to roadways",
            "Hillshade at 9am", "Hillshade at noon", "Hillshade at 3pm",
            "Horizontal distance to fire points")
AREAS = ("Rawah", "Neota", "Comanche Peak", "Cache la Poudre")


def context_text(row):
    # Bytes 12 and 13 contain the true label and padding. Use only bytes 0–11.
    fields = [f"{name}: quantile bin {int(value) % 5 + 1} of 5"
              for name, value in zip(FEATURES, row[:10])]
    fields += [f"Wilderness area: {AREAS[int(row[10]) - 50]}",
               f"UCI soil type code: {int(row[11]) - 53}"]
    return "\n".join(fields)


def score_missing(rows, missing, db, batch_size, device_name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    device = torch.device(device_name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
    ).to(device).eval()

    def token_ids(answer):
        encodings = [tokenizer.encode(s, add_special_tokens=False)
                     for s in (answer, " " + answer)]
        return sorted({ids[0] for ids in encodings if len(ids) == 1})

    yes, no = token_ids("Yes"), token_ids("No")
    if not yes or not no or set(yes).intersection(no):
        raise RuntimeError("Tokenizer lacks distinct one-token Yes/No variants.")
    with torch.inference_mode():
        for start in range(0, len(missing), batch_size):
            batch = missing[start:start + batch_size]
            prompts = []
            for row_id in batch:
                context = context_text(rows[row_id])
                for cover in COVERS:
                    content = (
                        f"Forest plot measurements:\n{context}\n"
                        f"Is the dominant forest cover type {cover}? Answer Yes or No."
                    )
                    prompts.append(tokenizer.apply_chat_template(
                        [{"role": "user", "content": content}], tokenize=False,
                        add_generation_prompt=True
                    ))
            inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                               return_tensors="pt").to(device)
            logits = model(**inputs).logits[:, -1].float()
            values = torch.sigmoid(logits[:, yes].logsumexp(1) - logits[:, no].logsumexp(1))
            values = values.cpu().numpy().astype("<f4").reshape(-1, len(COVERS))
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite model scores.")
            db.executemany("INSERT INTO scores VALUES (?, ?)",
                           [(i, value.tobytes()) for i, value in zip(batch, values)])
            db.commit()
            print(f"Scored {min(start + len(batch), len(missing))}/{len(missing)} missing rows",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--batch-size", type=int, default=2, help="Rows per batch, seven prompts per row")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive.")
    rows = read_rows(args.data)
    with closing(cache_for(args.cache, rows)) as db:
        done = {row[0] for row in db.execute("SELECT row_id FROM scores")}
        missing = [i for i in range(len(rows)) if i not in done]
        print(f"Reusing {len(done):,} cached rows. Scoring {len(missing):,} more.")
        if missing:
            score_missing(rows, missing, db, args.batch_size, args.device)


if __name__ == "__main__":
    main()
