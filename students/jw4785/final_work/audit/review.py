"""Rebuild the blind scorer audit and verify its recorded observations (Python 3.9+)."""
import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = "conservative_spotcheck.json"
MODELS = [
    "mistralai/mistral-7b-chat",
    "WizardLM/WizardLM-13B-V1.2",
    "claude-instant-v1",
    "claude-v2",
]
# 20 responses per action, proportional to the approximate 3:1 development split.
QUOTAS = {"train": 15, "validation": 5}
SEED = "20261126-audit-v1"
ID_PREFIX = re.compile(rb'^\{"sample_id": "([^"]+)"')


def locate_sources(root):
    roots = [root] if root else [HERE.parents[1], HERE.parents[1] / "original",
                                 HERE.parent, HERE.parents[2]]
    for parent in roots:
        for candidate in (parent, parent / "NeuralBandit_Final_Project"):
            if (candidate / "01_Stage1_Data_Audit").is_dir():
                return candidate
    raise FileNotFoundError("Pass --project followed by the original project directory.")


def sample(project):
    stage1 = project / "01_Stage1_Data_Audit"
    stage2 = project / "02_Stage2_Baselines"
    earlier = json.loads((stage1 / "audit" / PRIOR).read_text())["reviewed_cases"]
    exclude = {(r["sample_id"], r["model"]) for r in earlier}
    contexts = {}
    for line in (stage2 / "data/router_contexts.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["split"] in QUOTAS
        contexts[row["sample_id"]] = row
    groups = defaultdict(list)
    for question_id, ctx in contexts.items():
        for model in MODELS:
            if (question_id, model) in exclude:
                continue
            key = hashlib.sha256(f"{SEED}|{question_id}|{model}".encode()).hexdigest()
            groups[ctx["split"], model].append((key, question_id))
    picks = [(question_id, model) for model in MODELS for split, size in QUOTAS.items()
             for _, question_id in sorted(groups[split, model])[:size]]
    wanted_ids = {q.encode() for q, _ in picks}
    wanted = set(picks)
    answers = {}
    with gzip.open(stage1 / "data/evaluator_feedback.jsonl.gz", "rb") as f:
        for encoded in f:
            # Stage 1 mixes splits in one compressed file. Read the ID prefix only;
            # decode a feedback row solely when its ID is on the development allowlist.
            raw_id = ID_PREFIX.match(encoded).group(1)
            if raw_id not in wanted_ids:
                continue
            row = json.loads(encoded)
            assert row["split"] in QUOTAS
            pair = (row["sample_id"], row["model"])
            if pair in wanted:
                answers[pair] = {**contexts[pair[0]], **row}
    return [answers[pair] for pair in picks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    parser.add_argument("--blind", action="store_true", help="Display questions and complete responses only")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--stop", type=int, default=len(MODELS) * sum(QUOTAS.values()))
    args = parser.parse_args()
    rows = sample(locate_sources(args.project))
    if args.blind:
        for i, row in enumerate(rows, start=1):
            if args.start <= i <= args.stop:
                print(f'[{i:02}] {row["question"]}\n{row["response"]}\n')
        return
    with (HERE / "observations.csv").open() as f:
        notes = list(csv.DictReader(f))
    assert len(rows) == len(notes)
    counts = Counter()
    for i, (row, note) in enumerate(zip(rows, notes), start=1):
        assert (note["sample_id"], note["model"]) == (row["sample_id"], row["model"])
        observed = Decimal(note["read_value"]) if note["read_value"] else None
        extracted = Decimal(row["numeric_prediction"])
        reference = Decimal(row["gold_answer"])
        counts["reviewed"] += 1
        counts["readable_final_number" if observed is not None else "no_clear_final_number"] += 1
        counts["extraction_agreement"] += observed == extracted
        counts["gold_number_agreement"] += observed == reference
        counts["metric_agreement"] += (observed is not None and
                                       (observed == reference) == bool(row["numeric_match"]))
        counts[row["scorer_reason"]] += 1
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
