"""Compute preregistered Track 5 metrics from completed interaction traces."""

import numpy as np


def alarm_matches(drift_rounds, alarm_rounds, rounds, match_window):
    """One post-change alarm per drift with windows clipped at the next change."""
    alarms = sorted(alarm_rounds)
    matches = {}
    for index, drift in enumerate(drift_rounds):
        stop = min(drift + match_window, rounds + 1)
        if index + 1 < len(drift_rounds):
            stop = min(stop, drift_rounds[index + 1])
        matched = next((alarm for alarm in alarms if drift <= alarm < stop), None)
        if matched is not None:
            matches[drift] = matched
    return matches, len(alarms) - len(matches)


def drift_metrics(rewards, drift_rounds, settings, *, alarms=None, replay_rounds=None):
    """Report each drift independently, using one-based first-new-mapping rounds."""
    rewards = np.asarray(rewards)
    if rewards.ndim != 1 or not len(rewards) or not np.isin(rewards, (0, 1)).all():
        raise ValueError("Drift metrics require a nonempty vector of binary rewards")
    drift_rounds = list(drift_rounds)
    if drift_rounds != sorted(set(drift_rounds)) or any(not 2 <= d <= len(rewards) for d in drift_rounds):
        raise ValueError("Drift starts must be increasing and within the trajectory")
    pre_window, post_window = settings["pre_window"], settings["post_window"]
    block_size, blocks_needed = settings["recovery_block"], settings["recovery_blocks"]
    matches, extras = ({}, None) if alarms is None else alarm_matches(
        drift_rounds, alarms, len(rewards), settings["alarm_match_window"]
    )
    rows = []
    edges = [1, *drift_rounds, len(rewards) + 1]
    for previous, drift, following in zip(edges, edges[1:], edges[2:]):
        start, end = drift - 1, following - 1
        pre = rewards[max(previous - 1, start - pre_window):start]
        post = rewards[start:min(start + post_window, end)]
        pre_mean = float(pre.mean())
        recovery = None
        recovery_status = "insufficient_reference"
        if len(pre) == pre_window:
            streak = 0
            recovery_status = "right_censored"
            threshold = pre_mean * settings["recovery_fraction"]
            for finish in range(start + block_size, end + 1, block_size):
                average = rewards[finish - block_size:finish].mean()
                streak = streak + 1 if average >= threshold else 0
                if streak == blocks_needed:
                    recovery = finish - start
                    recovery_status = "recovered"
                    break
        old_samples = sample_count = age_sum = 0
        if replay_rounds is not None:
            sampled = replay_rounds[start:start + len(post)]
            rows_at = np.arange(drift, drift + len(sampled))[:, None]
            present = sampled > 0
            sample_count = int(present.sum())
            old_samples = int((present & (sampled < drift)).sum())
            age_sum = int(np.where(present, rows_at - sampled, 0).sum())
        alarm = matches.get(drift)
        regret = len(post) - int(post.sum())
        rows.append({
            "drift_round": drift, "pre_window_rounds": len(pre), "pre_mean_reward": pre_mean,
            "post_window_rounds": len(post), "post_observed_oracle_regret": regret,
            "post_window_oracle_regret": regret if len(post) == post_window else None,
            "recovery_status": recovery_status, "recovery_rounds": recovery,
            "recovery_observed_rounds": end - start,
            "matched_alarm_round": alarm, "detection_delay": alarm - drift if alarm is not None else None,
            "post_replay_records": sample_count, "post_pre_drift_replay_records": old_samples,
            "post_replay_mean_age": age_sum / sample_count if sample_count else None,
            "post_pre_drift_replay_fraction": old_samples / sample_count if sample_count else None,
        })
    detection = {
        "alarm_hits": len(matches) if alarms is not None else None,
        "alarm_misses": len(drift_rounds) - len(matches) if alarms is not None else None,
        "extra_alarms": extras,
        "mean_detection_delay": float(np.mean([a - d for d, a in matches.items()])) if matches else None,
        "stationary_false_alarms_per_10000": (
            extras * 10000 / len(rewards) if extras is not None and not drift_rounds else None
        ),
    }
    return rows, detection


def aligned_reward_blocks(rewards, drifts, block, extent):
    """Average complete relative-time blocks within each seed before cross-seed analysis."""
    block_count = extent // block
    positions = np.arange(-block_count, block_count) * block
    buckets = [[] for _ in positions]
    edges = [1, *drifts, len(rewards) + 1]
    for previous, drift, following in zip(edges, edges[1:], edges[2:]):
        for index, offset in enumerate(positions):
            start = drift + offset
            if start >= previous and start + block <= following:
                buckets[index].append(float(rewards[start - 1:start - 1 + block].mean()))
    return {int(offset): float(np.mean(values)) for offset, values in zip(positions, buckets) if values}
