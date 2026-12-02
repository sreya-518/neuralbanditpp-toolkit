"""Reproduce a targeted search for scale words in retained development responses."""
import gzip
import json
import re
from pathlib import Path
from decimal import Decimal
import argparse

from review import ID_PREFIX, locate_sources

SCALE_WORD = re.compile(r"\b\d[\d.,]*\s+(?:thousand|hundred|million|billion|dozen)\b", re.I)
# Human-readable annotations made by the assistant after reviewing the flagged
# question/response pairs. These three cases are deliberately selected examples.
EXAMPLES = {
    ("grade-school-math.dev.402", "claude-instant-v1"): (192, 1_000_000),
    ("grade-school-math.dev.402", "claude-v2"): (192, 1_000_000),
    ("grade-school-math.dev.3967", "mistralai/mistral-7b-chat"): (Decimal(".75"), 12),
}


def review_cases(project):
    dev_contexts = (project / "02_Stage2_Baselines/data/router_contexts.jsonl").read_text().splitlines()
    dev_ids = set()
    for line in dev_contexts:
        context = json.loads(line)
        assert context["split"] in ("train", "validation")
        dev_ids.add(context["sample_id"].encode())
    flagged = 0
    examples = []
    with gzip.open(project / "01_Stage1_Data_Audit/data/evaluator_feedback.jsonl.gz", "rb") as handle:
        for encoded in handle:
            if ID_PREFIX.match(encoded).group(1) not in dev_ids:
                continue
            row = json.loads(encoded)
            final = row["response"].strip().split("\n\n")[-1].strip()
            if row["numeric_match"] or not SCALE_WORD.search(final):
                continue
            flagged += 1
            pair = (row["sample_id"], row["model"])
            if pair in EXAMPLES:
                mantissa, scale = EXAMPLES[pair]
                assert Decimal(row["numeric_prediction"]) == mantissa
                assert Decimal(row["gold_answer"]) == mantissa * scale
                examples.append({
                    "sample_id": pair[0],
                    "model": pair[1],
                    "split": row["split"],
                    "stored_prediction": row["numeric_prediction"],
                    "interpreted_scale": scale,
                    "equivalent_reference": row["gold_answer"],
                    "stored_match": row["numeric_match"],
                })
    assert len(examples) == len(EXAMPLES)
    return {"flagged_nonmatching_development_responses": flagged, "verified_examples": examples}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path)
    print(json.dumps(review_cases(locate_sources(parser.parse_args().project)), indent=2))
