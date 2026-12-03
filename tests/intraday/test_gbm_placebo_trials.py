"""§3 C placebo permutation p-values (day-block) and the append-only trial ledger (H3)."""

import json

import numpy as np
import pandas as pd
import pytest

from intraday.placebos import (
    permutation_p,
    random_entry_outcomes,
    shuffle_labels_within_bucket,
)
from intraday.trial_log import dsr_trial_count, log_trial, read_trials


def _book(signal: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_days, per = 80, 20
    score = rng.normal(0, 1, n_days * per)
    return pd.DataFrame(
        {
            "day": np.repeat(np.arange(n_days), per),
            "tod_bucket": np.tile(np.repeat([0, 1], per // 2), n_days),
            "score": score,
            "r": signal * score + rng.normal(0, 1, n_days * per),
        }
    )


def _top_mean(df):
    return df.loc[df["score"] >= df["score"].quantile(0.9), "r"].mean()


def test_signal_beats_both_placebos():
    df = _book(0.5)
    assert permutation_p(_top_mean, df, shuffle_labels_within_bucket, n=200) < 0.05
    assert permutation_p(_top_mean, df, random_entry_outcomes, n=200) < 0.05


def test_null_does_not_beat_placebo():
    df = _book(0.0, seed=3)
    assert permutation_p(_top_mean, df, shuffle_labels_within_bucket, n=200) > 0.05


def test_p_value_bounds():
    df = _book(0.0, seed=4)
    p = permutation_p(_top_mean, df, shuffle_labels_within_bucket, n=50)
    assert 1 / 51 <= p <= 1.0


def test_trial_ledger_append_only_and_counts(tmp_path):
    log = tmp_path / "trials.jsonl"
    assert dsr_trial_count(log) == 1  # empty ledger -> at least 1
    log_trial("t1", "label_configs", description="primary", config={"stop": 1}, dataset="oos",
              path=log)
    log_trial("t2", "model_free_sorts", description="vwap", config={}, dataset="oos", path=log)
    log_trial("p1", "power_planted", description="+0.25R", config={}, dataset="synthetic",
              path=log)
    assert dsr_trial_count(log) == 2  # planted runs are not OOS trials
    assert [r["trial_id"] for r in read_trials(log)] == ["t1", "t2", "p1"]
    with pytest.raises(ValueError):
        log_trial("t1", "benchmarks", description="dup", config={}, dataset="oos", path=log)
    with pytest.raises(ValueError):
        log_trial("t9", "not_registered", description="x", config={}, dataset="oos", path=log)
    lines = log.read_text().splitlines()
    assert all(json.loads(line)["ts"] for line in lines)
