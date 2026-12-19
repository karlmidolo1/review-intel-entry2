import numpy as np
import pandas as pd
from review_intel.entry2 import fingerprint, metrics, choose_split


def test_holdout_hash_covers_text_and_rating():
    rv = pd.DataFrame({
        "review_id": [10, 11], "date": pd.to_datetime(["2012-04-04", "2012-04-05"]),
        "score": [1, 5], "text_html": ["bad", "good"],
    })
    ix = np.array([0, 1])
    before = fingerprint(rv, ix)
    assert before == fingerprint(rv.copy(), ix)
    rv.loc[0, "text_html"] = "changed"
    assert fingerprint(rv, ix) != before


def test_weekly_metrics_and_baseline():
    rv = pd.DataFrame({
        "date": pd.to_datetime(["2012-04-04", "2012-04-04", "2012-04-11", "2012-04-11"]),
        "y": [1, 0, 0, 1], "score": [1, 5, 5, 1],
    })
    cfg = {"seed": 3217, "replies_per_week": 1, "bootstrap_repeats": 10}
    result, _ = metrics(rv, np.arange(4), np.array([2, 1, 0, 3]), cfg)
    assert result["precision_at_300"] == 1
    assert result["baseline_precision_at_300"] == 0.5
    assert result["precision_at_300_ci_low"] == 1


def test_random_split_disjoint_and_same_sizes():
    rv = pd.DataFrame({"date": pd.date_range("2011-01-01", periods=30)})
    original = (np.arange(10), np.arange(10, 15), np.arange(15, 25))
    cfg = {"seed": 3217, "train_start": "2010-01-01", "test_end": "2012-10-22"}
    a, b, c = choose_split(rv, original, cfg, "random")
    assert (len(a), len(b), len(c)) == (10, 5, 10)
    assert len(set(a) | set(b) | set(c)) == 25
