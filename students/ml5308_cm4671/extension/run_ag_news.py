"""Reproduce the full AG News comparison from the frozen Qwen score cache."""
import argparse
import os
from pathlib import Path

# Set the BLAS thread count before importing NumPy for this CLI.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np
import pandas as pd

SEED = 42
ORDER_SEEDS = (101, 102, 103, 104, 105)
N_ARTICLES = 7600
HERE = Path(__file__).resolve().parent
SCORE_COLUMNS = ["score_world", "score_sports", "score_business", "score_sci_tech"]
METHODS = ["LLM-only", "LinUCB-only", "LLM + LinUCB", "NeuralBandit2"]


# Policy implementations from the original Colab experiment.
def run_linucb(features, labels_for_reward, starting_scores, alpha=0.5):
    n_rounds, n_features = features.shape
    n_actions = starting_scores.shape[1]
    inverse = np.repeat(np.eye(n_features)[None, :, :], n_actions, axis=0)
    targets = np.zeros((n_actions, n_features))
    rewards = np.zeros(n_rounds, dtype=int)
    rng = np.random.default_rng(SEED)

    for t, x in enumerate(features):
        projected = inverse @ x
        correction = (targets * projected).sum(axis=1)
        uncertainty = np.sqrt(np.maximum(projected @ x, 0))
        scores = starting_scores[t] + correction + alpha * uncertainty
        best_actions = np.flatnonzero(scores == scores.max())
        action = int(rng.choice(best_actions))

        # The environment reveals only the chosen action's reward.
        reward = int(action == labels_for_reward[t])
        rewards[t] = reward

        # Update only the chosen action's ridge model.
        v = projected[action]
        inverse[action] -= np.outer(v, v) / (1 + x @ v)
        targets[action] += (reward - starting_scores[t, action]) * x

    return rewards


def run_weighted_linucb(features, true_labels, llm_scores, weight, alpha=0.5):
    n_rounds, n_features = features.shape
    n_actions = llm_scores.shape[1]

    inverse = np.repeat(np.eye(n_features)[None, :, :], n_actions, axis=0)
    targets = np.zeros((n_actions, n_features))
    rewards = np.zeros(n_rounds, dtype=int)
    rng = np.random.default_rng(SEED)

    for t, x in enumerate(features):
        projected = inverse @ x
        correction = (targets * projected).sum(axis=1)
        uncertainty = np.sqrt(np.maximum(projected @ x, 0))

        action_scores = llm_scores[t] + weight * correction + alpha * uncertainty
        best_actions = np.flatnonzero(action_scores == action_scores.max())
        action = int(rng.choice(best_actions))

        # Observe the reward after choosing a category.
        reward = int(action == true_labels[t])
        rewards[t] = reward

        # Update the model for the chosen category.
        v = projected[action]
        inverse[action] -= np.outer(v, v) / (1 + x @ v)
        targets[action] += (reward - llm_scores[t, action]) * x

    return rewards


def run_neuralbandit2_text(features, labels_for_reward, n_actions, seed):
    rng = np.random.default_rng(seed)
    action_gamma = 0.005
    model_gamma = 0.1
    configs = [
        (width, rate)
        for width in (1, 5, 25, 50, 100)
        for rate in (0.01, 0.1, 1.0)
    ]
    n_models = len(configs)

    hidden_weights = [
        rng.uniform(-0.5, 0.5, (n_actions, width, features.shape[1]))
        for width, _ in configs
    ]
    output_weights = [
        rng.uniform(-0.5, 0.5, (n_actions, width))
        for width, _ in configs
    ]
    log_weights = np.zeros(n_models)
    rewards = np.zeros(len(features), dtype=int)

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-np.clip(value, -60, 60)))

    for t, x in enumerate(features):
        # EXP3 chooses one configuration to score all four labels.
        weights = np.exp(log_weights - log_weights.max())
        model_probs = (
            (1 - model_gamma) * weights / weights.sum()
            + model_gamma / n_models
        )
        chosen_model = rng.choice(n_models, p=model_probs)

        hidden = sigmoid(hidden_weights[chosen_model] @ x)
        estimates = sigmoid((output_weights[chosen_model] * hidden).sum(axis=1))
        greedy_action = int(estimates.argmax())
        action_probs = np.full(n_actions, action_gamma / n_actions)
        action_probs[greedy_action] += 1 - action_gamma
        action = rng.choice(n_actions, p=action_probs)

        # The environment reveals only the chosen label's binary reward.
        reward = int(action == labels_for_reward[t])
        rewards[t] = reward

        for m, (_, rate) in enumerate(configs):
            w_hidden = hidden_weights[m][action]
            w_output = output_weights[m][action]
            h = sigmoid(w_hidden @ x)
            estimate = sigmoid(w_output @ h)
            delta = (reward - estimate) * estimate * (1 - estimate)
            step = rate * delta / action_probs[action]

            w_hidden += step * np.outer(w_output * h * (1 - h), x)
            w_output += step * h

        log_weights[chosen_model] += (
            model_gamma * reward / (n_models * model_probs[chosen_model])
        )

    return rewards


def compare_ag_news(features, labels_for_reward, qwen_scores):
    return pd.DataFrame({
        "LLM-only": (qwen_scores.argmax(axis=1) == labels_for_reward).astype(int),
        "LinUCB-only": run_linucb(
            features, labels_for_reward, np.zeros_like(qwen_scores), alpha=0.5
        ),
        "LLM + LinUCB": run_weighted_linucb(
            features, labels_for_reward, qwen_scores, weight=0.50, alpha=0.5
        ),
        "NeuralBandit2": run_neuralbandit2_text(
            features, labels_for_reward, n_actions=qwen_scores.shape[1], seed=SEED
        ),
    })


def load_inputs(score_path):
    from datasets import load_dataset
    from sklearn.feature_extraction.text import HashingVectorizer

    saved = pd.read_csv(score_path).set_index(
        "article_id", verify_integrity=True
    ).sort_index()
    np.testing.assert_array_equal(saved.index.to_numpy(), np.arange(N_ARTICLES))

    articles = load_dataset("fancyzhx/ag_news", split="test")
    labels = np.asarray(articles["label"])
    np.testing.assert_array_equal(saved["true_label"].to_numpy(), labels)
    scores = saved[SCORE_COLUMNS].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Cached scores must be finite values between 0 and 1.")

    vectorizer = HashingVectorizer(n_features=128, norm="l2")
    hashed_text = vectorizer.transform(list(articles["text"])).toarray()
    features = np.column_stack([np.ones(N_ARTICLES), hashed_text])
    return features, labels, scores


def evaluate(features, labels, scores):
    logs = []
    rounds = np.arange(1, len(labels) + 1)
    for seed in ORDER_SEEDS:
        order = np.random.default_rng(seed).permutation(len(labels))
        rewards = compare_ag_news(features[order], labels[order], scores[order])
        logs.append(rewards.assign(shuffle_seed=seed, round=rounds, article_id=order))
        print(f"Finished article order {seed}", flush=True)
    return pd.concat(logs, ignore_index=True)


def write_results(log, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    output_dir.mkdir(parents=True, exist_ok=True)
    log.to_csv(output_dir / "ag_news_7600_five_shuffles_round_rewards.csv", index=False)

    by_seed = log.groupby("shuffle_seed")
    overall = by_seed[METHODS].mean()
    late = by_seed.tail(1000).groupby("shuffle_seed")[METHODS].mean()
    summary = pd.DataFrame({
        "Mean overall accuracy": overall.mean(),
        "Sample SD": overall.std(ddof=1),
        "Min overall accuracy": overall.min(),
        "Max overall accuracy": overall.max(),
        "Mean last 1,000 rounds": late.mean(),
    }).rename_axis("Method")
    summary.to_csv(output_dir / "ag_news_7600_five_shuffles_summary.csv")
    print("Accuracy (%), with sample SD in percentage points")
    print((100 * summary).round(2).to_string())

    cumulative = by_seed[METHODS].cumsum().div(log["round"], axis=0)
    by_round = cumulative.groupby(log["round"])
    mean, low, high = by_round.mean(), by_round.min(), by_round.max()
    rounds = mean.index.to_numpy()
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for method, style in zip(METHODS, ("-", "--", "-.", ":")):
        line, = ax.plot(rounds, mean[method], linestyle=style, label=method)
        ax.fill_between(
            rounds, low[method].to_numpy(), high[method].to_numpy(),
            color=line.get_color(), alpha=0.12,
        )
    ax.set(xlabel="Round", ylabel="Cumulative accuracy", xlim=(1, N_ARTICLES), ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(output_dir / "ag_news_7600_cumulative_accuracy.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scores", type=Path,
        default=HERE / "ag_news_qwen25_05b_yesno_test_full_n7600.csv",
        help="Path to the cached full-test Qwen scores.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("ag_news_results"),
        help="Directory for generated CSVs and figure.",
    )
    args = parser.parse_args()
    if not args.scores.is_file():
        parser.error(f"Score cache does not exist: {args.scores}")
    if args.output_dir.resolve() == HERE:
        parser.error("Choose an output directory separate from the bundled extension files.")
    log = evaluate(*load_inputs(args.scores))
    write_results(log, args.output_dir)


if __name__ == "__main__":
    main()
