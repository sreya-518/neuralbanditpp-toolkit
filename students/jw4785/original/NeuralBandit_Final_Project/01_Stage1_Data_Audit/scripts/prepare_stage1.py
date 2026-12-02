"""Rebuild Stage 1 from pinned public caches; no LLM inference or training."""
import argparse
import ast
import gzip
import hashlib
import json
import re
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_sources import DataOnlyUnpickler
from scoring import number, score


HF_REVISION = '784021482c3f320c6619ed4b3bb3b41a21424fcb'
GSM_REVISION = '3101c7d5072418e28b9008a6636bde82a006892c'
CACHE_SHA = 'ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d'
MODEL_NAMES = {
    'mistralai/mistral-7b-chat': 'Mistral 7B',
    'WizardLM/WizardLM-13B-V1.2': 'WizardLM 13B',
    'claude-instant-v1': 'Claude Instant',
    'claude-v2': 'Claude V2',
}
MODELS = list(MODEL_NAMES)
ACCEPTED = {'explicit_answer_cue', 'final_equation_rhs', 'single_value_final_paragraph'}


def download(url, path, expected_sha=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + '.partial')
        with urllib.request.urlopen(url, timeout=60) as response, temp.open('wb') as handle:
            while block := response.read(1024 * 1024):
                handle.write(block)
        temp.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha and digest != expected_sha:
        raise ValueError('Source checksum mismatch: ' + str(path))
    return digest


def write_jsonl(path, records, compressed=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if compressed else open
    with opener(path, 'wt', encoding='utf-8') as handle:
        for record in records:
            # Escape Unicode line separators to keep one physical line per record.
            handle.write(json.dumps(record, ensure_ascii=True) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('downloads/routerbench_0shot.pkl'))
    parser.add_argument('--gold', type=Path, default=Path('downloads/gsm8k_train.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('rebuilt'))
    args = parser.parse_args()
    out = args.output
    for sub in ['data', 'results']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    cache_url = f'https://huggingface.co/datasets/withmartian/routerbench/resolve/{HF_REVISION}/routerbench_0shot.pkl'
    gold_url = f'https://raw.githubusercontent.com/openai/grade-school-math/{GSM_REVISION}/grade_school_math/data/train.jsonl'
    cache_sha = download(cache_url, args.cache, CACHE_SHA)
    gold_sha = download(gold_url, args.gold)
    with args.cache.open('rb') as handle:
        raw = DataOnlyUnpickler(handle).load()
    if not isinstance(raw, pd.DataFrame):
        raise ValueError('Expected a DataFrame')
    gsm = raw.loc[raw['eval_name'].eq('grade-school-math')].reset_index(drop=True)
    del raw
    with args.gold.open(encoding='utf-8') as handle:
        official = [json.loads(s) for s in handle]
    gold = {r['question']: number(r['answer'].rsplit('####', 1)[-1].strip()) for r in official}
    official_indices = {r['question']: i for i, r in enumerate(official)}
    contexts = []
    headers = set()
    for row in gsm.itertuples():
        parts = ast.literal_eval(row.prompt)
        assert isinstance(parts, list) and len(parts) == 2 and all(isinstance(s, str) for s in parts)
        headers.add(parts[0])
        question = parts[1].strip()
        assert question in gold and gold[question] is not None
        assert int(row.sample_id.rsplit('.', 1)[-1]) == official_indices[question]
        qhash = hashlib.sha256(re.sub(r'\s+', ' ', question).strip().encode()).hexdigest()
        contexts.append({'sample_id': row.sample_id, 'question': question, 'question_sha256': qhash})
    assert len(headers) == 1
    assert len({r['sample_id'] for r in contexts}) == len(contexts)
    assert len({r['question_sha256'] for r in contexts}) == len(contexts)
    # Fixed by question hash, without consulting correctness or costs.
    order = sorted(range(len(contexts)), key=lambda i: hashlib.sha256(('42|' + contexts[i]['question_sha256']).encode()).hexdigest())
    n_train, n_val = int(.6 * len(contexts)), int(.2 * len(contexts))
    for rank, i in enumerate(order):
        contexts[i]['split'] = 'train' if rank < n_train else 'validation' if rank < n_train + n_val else 'test'
    all_models = [c.removesuffix('|total_cost') for c in gsm if c.endswith('|total_cost')]
    records = []
    for i, row in gsm.iterrows():
        context = contexts[i]
        for model in all_models:
            parts = ast.literal_eval(row[model + '|model_response'])
            assert isinstance(parts, list) and len(parts) == 1 and isinstance(parts[0], str)
            response = parts[0]
            prediction, reason = score(response, context['question'])
            cost = float(row[model + '|total_cost'])
            native = float(row[model])
            assert np.isfinite(cost) and cost >= 0 and np.isfinite(native)
            records.append({
                'sample_id': context['sample_id'], 'split': context['split'], 'model': model,
                'numeric_match': int(prediction is not None and prediction == gold[context['question']]),
                'numeric_prediction': str(prediction) if prediction is not None else None,
                'gold_answer': str(gold[context['question']]), 'scorer_reason': reason,
                'parse_eligible': reason in ACCEPTED, 'historical_cost_usd': cost,
                'native_performance': native, 'response': response,
            })
    feedback = pd.DataFrame(records)
    coverage = feedback.groupby('model').agg(
        cached_rows=('sample_id', 'size'), parse_eligible_rows=('parse_eligible', 'sum'),
        parse_coverage=('parse_eligible', 'mean'))
    coverage.to_csv(out / 'results/model_parse_coverage.csv')
    feedback.groupby(['model', 'scorer_reason']).size().rename('rows').to_csv(out / 'results/scorer_reason_counts.csv')
    availability = feedback[feedback.model.isin(MODELS)].pivot(index='sample_id', columns='model', values='parse_eligible')
    common = set(availability.index[availability.all(axis=1)])
    selected_contexts = [r for r in contexts if r['sample_id'] in common]
    selected = feedback[feedback.sample_id.isin(common) & feedback.model.isin(MODELS)].copy()
    train = selected[selected.split.eq('train')].copy()
    y = train.pivot(index='sample_id', columns='model', values='numeric_match').reindex(columns=MODELS)
    c = train.pivot(index='sample_id', columns='model', values='historical_cost_usd').reindex(columns=MODELS)
    assert y.notna().all().all() and c.notna().all().all()
    stats = train.groupby('model').agg(
        n_questions=('sample_id', 'size'), numeric_match_rate=('numeric_match', 'mean'),
        mean_historical_cost_usd=('historical_cost_usd', 'mean')).reindex(MODELS)
    stats['historical_cost_per_1000'] = 1000 * stats.mean_historical_cost_usd
    stats.to_csv(out / 'results/train_model_comparison.csv')
    rescue = pd.DataFrame(index=MODELS, columns=MODELS, dtype=int)
    for a in MODELS:
        for b in MODELS:
            rescue.loc[a, b] = int(((y[a] == 1) & (y[b] == 0)).sum())
    rescue.to_csv(out / 'results/train_pairwise_rescue_counts.csv')
    oracle_match = y.max(axis=1)
    oracle_cost = c.where(y.eq(oracle_match, axis=0)).min(axis=1)
    best = stats.numeric_match_rate.idxmax()
    cost_cap = float(c.max().max())
    normalized_cost = (c / cost_cap).clip(upper=1)
    utility_rows = []
    for penalty in [0, .1, .25, .5, 1, 2, 4]:
        reward = (y + penalty * (1 - normalized_cost)) / (1 + penalty)
        best_fixed = reward.mean().idxmax()
        utility_rows.append({
            'cost_penalty': penalty, 'best_fixed_model': best_fixed,
            'best_fixed_mean_reward': float(reward.mean().max()),
            'hindsight_oracle_mean_reward': float(reward.max(axis=1).mean()),
            'empirical_oracle_gap': float(reward.max(axis=1).mean() - reward.mean().max()),
        })
    pd.DataFrame(utility_rows).to_csv(out / 'results/train_utility_headroom.csv', index=False)
    split_rows = pd.DataFrame(contexts).drop(columns='question')
    split_rows['primary_eligible'] = split_rows.sample_id.isin(common)
    split_rows.to_csv(out / 'data/question_splits.csv', index=False)
    write_jsonl(out / 'data/learner_contexts.jsonl', selected_contexts)
    write_jsonl(out / 'data/evaluator_feedback.jsonl.gz', selected.to_dict('records'), compressed=True)
    assert len(selected) == len(selected_contexts) * len(MODELS)
    for a in ['train', 'validation', 'test']:
        ids_a = {r['question_sha256'] for r in selected_contexts if r['split'] == a}
        for b in ['train', 'validation', 'test']:
            if a != b:
                assert ids_a.isdisjoint({r['question_sha256'] for r in selected_contexts if r['split'] == b})
    summary = {
        'source_revision': HF_REVISION, 'source_sha256': cache_sha,
        'gold_revision': GSM_REVISION, 'gold_sha256': gold_sha,
        'source_urls': {'cache': cache_url, 'gold': gold_url},
        'source_questions': len(contexts), 'source_models': len(all_models),
        'source_rows_complete': len(contexts) * len(all_models),
        'original_gsm8k_split': 'train', 'fixed_prompt_demonstrations': next(iter(headers)).count('Question:'),
        'primary_models': MODELS, 'primary_questions': len(selected_contexts),
        'full_split_counts': pd.Series([r['split'] for r in contexts]).value_counts().to_dict(),
        'primary_split_counts': pd.Series([r['split'] for r in selected_contexts]).value_counts().to_dict(),
        'scorer': 'conservative_numeric_final_match_v1',
        'metric_scope': 'conditional numeric final-answer match on the format-filtered common subset',
        'best_fixed_train_model': best, 'best_fixed_train_match_rate': float(stats.loc[best, 'numeric_match_rate']),
        'hindsight_train_oracle_match_rate': float(oracle_match.mean()),
        'training_rescue_questions': int((oracle_match > y[best]).sum()),
        'hindsight_train_oracle_cost_per_1000': float(oracle_cost.mean() * 1000),
        'uniform_random_expected_train_match_rate': float(y.to_numpy().mean()),
        'uniform_random_expected_train_cost_per_1000': float(c.to_numpy().mean() * 1000),
        'train_cost_cap_usd': cost_cap,
        'scoring_status': 'exploratory; 32 training responses independently inspected; no definite extraction errors observed',
        'heldout_outcome_metrics_computed': False,
        'versions': {'numpy': np.__version__, 'pandas': pd.__version__, 'matplotlib': matplotlib.__version__},
    }
    (out / 'results/summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    config = {
        'track': 8, 'models': MODELS, 'dataset': 'RouterBench GSM8K filtered common subset',
        'source_revision': HF_REVISION, 'split_seed': 42, 'split_fraction': [.6, .2, .2],
        'context_fields': ['question'], 'feedback_fields': ['numeric_match', 'historical_cost_usd'],
        'scorer': summary['scorer'], 'primary_questions': summary['primary_questions'],
        'cost_normalization_cap_from_training': cost_cap,
        'bounded_reward_formula': '(numeric_match + lambda * (1 - min(cost/cap,1))) / (1 + lambda)',
        'feedback_protocol': 'each interaction reveals only the selected action feedback; do not read other action columns',
        'test_protocol': 'question-disjoint internal holdout; no tuning on test; no official GSM8K-test cached outputs available',
    }
    (out / 'experiment_config.json').write_text(json.dumps(config, indent=2))
    fig, ax = plt.subplots(figsize=(8.5, 5), layout='constrained')
    colors = ['#506cce', '#269d91', '#da9b21', '#a04b88']
    for j, model in enumerate(MODELS):
        x, yy = stats.loc[model, 'historical_cost_per_1000'], stats.loc[model, 'numeric_match_rate'] * 100
        ax.scatter(x, yy, s=85, color=colors[j], zorder=3)
        ax.annotate(MODEL_NAMES[model], (x, yy), xytext=(7, -15 if j == 3 else 7), textcoords='offset points', fontsize=10)
    ax.set_xscale('log')
    ax.set_xlim(.06, 12)
    ax.set_ylim(25, 100)
    ax.set_xlabel('Archived estimated cost per 1,000 queries (USD; log scale)')
    ax.set_ylabel('Numeric final-answer match (%)')
    ax.set_title(f'Stage 1: same {len(y):,} eligible training questions')
    ax.grid(alpha=.2)
    fig.savefig(out / 'results/cost_accuracy_train.png', dpi=170)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
