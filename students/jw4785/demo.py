"""Route a math question with the frozen cost-aware NeuralBandit1 checkpoint."""
import argparse
import gzip
import json

import numpy as np

from final_work.routing.common import (
    HERE, RESULTS, STAGE2, NeuralBandit1, QuestionFeatures, bounded_reward, read_json,
)


def first_validation_question():
    with (STAGE2 / "data/router_contexts.jsonl").open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream)
        return min((row for row in rows if row["split"] == "validation"),
                   key=lambda row: row["sample_id"])


def selected_feedback(sample_id, model):
    with gzip.open(STAGE2 / "data/router_feedback.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["split"], row["sample_id"], row["model"]) == ("validation", sample_id, model):
                return row
    raise LookupError(f"No validation observation for {sample_id} and {model}")


def route(question=None):
    """Return predictions for all four arms and cached feedback only for the chosen arm."""
    sample = first_validation_question() if question is None else None
    question = sample["question"] if sample else question.strip()
    if not question:
        raise ValueError("Enter a question containing at least one non-space character.")

    freeze = read_json(RESULTS / "freeze.json")
    models = freeze["models"]
    penalty = read_json(HERE / "protocol.json")["primary_lambda"]
    encoder = QuestionFeatures.load(STAGE2 / "checkpoints")
    features = encoder.transform([question])[0]
    with np.load(RESULTS / "primary_seed0.npz", allow_pickle=False) as weights:
        if str(weights["class"]) != "CostAwareNB1" or int(weights["n_actions"]) != len(models):
            raise ValueError("Unexpected primary checkpoint or number of routing actions")
        # The extension changes exploration during training. Its frozen scoring
        # network uses the original NB1 forward pass and the learned weights.
        policy = NeuralBandit1(int(weights["n_features"]), len(models),
                               hidden_size=int(weights["hidden_size"]))
        policy.W1 = weights["W1"]
        policy.W2 = weights["W2"]
    predictions = policy.predict(features)
    action = int(np.argmax(predictions))
    model = models[action]
    observation = None
    if sample is not None:
        feedback = selected_feedback(sample["sample_id"], model)
        match = feedback["numeric_match"]
        cost = feedback["historical_cost_usd"]
        observation = {"numeric_match": match, "historical_cost_usd": cost,
                       "bounded_reward": float(bounded_reward(match, cost, penalty, freeze["cost_cap_usd"]))}
    return {"question": question, "sample_id": sample["sample_id"] if sample else None,
            "predicted_rewards": dict(zip(models, predictions.tolist())), "selected_model": model,
            "feedback": observation, "penalty": penalty, "cost_cap_usd": freeze["cost_cap_usd"]}


def show(result):
    """Print the decision first, followed by any available selected-arm feedback."""
    print(f"Question ({result['sample_id'] or 'new text'})")
    print(result["question"])
    print("\nPredicted bounded reward")
    for model, score in result["predicted_rewards"].items():
        marker = "  <-- selected" if model == result["selected_model"] else ""
        print(f"  {model:30s} {score:.4f}{marker}")
    observation = result["feedback"]
    if observation is None:
        print("\nNo feedback is available for this new text. No live model was called.")
    else:
        print(f"\nCached observation for {result['selected_model']}")
        print(f"  Numeric final-answer match   {observation['numeric_match']}")
        print(f"  Historical cost (USD)        {observation['historical_cost_usd']:.8f}")
        print(f"  Observed bounded reward      {observation['bounded_reward']:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="Route new text. Omit to show a cached validation example.")
    args = parser.parse_args()
    if args.question is not None and not args.question.strip():
        parser.error("--question must contain at least one non-space character")
    show(route(args.question))
