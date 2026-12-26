"""E2 holdout DR must use a reward model fit on the training period only."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from cbope.data import USER_COLS, featurize, time_split
from cbope.reward_model import RewardModel, holdout_q

ROOT = Path(__file__).resolve().parents[1]


def _logs(n=400, seed=0, holdout_shift=False):
    rng = np.random.default_rng(seed)
    d = {c: rng.choice(["a", "b", "c"], n) for c in USER_COLS}
    item = rng.integers(0, 80, n)
    # Training period: clicks only for items < 40. Holdout (optional shift):
    # clicks only for items >= 40, so a model that saw holdout labels differs.
    click = (item < 40).astype(int)
    if holdout_shift:
        cut = int(n * 0.7)
        click[cut:] = (item[cut:] >= 40).astype(int)
    d.update(timestamp=pd.date_range("2019-11-24", periods=n, freq="min"),
             item_id=item, position=rng.integers(1, 4, n), click=click,
             propensity_score=np.full(n, 1 / 80))
    for k in range(80):
        d[f"user-item_affinity_{k}"] = rng.random(n)
    logs, _ = featurize(pd.DataFrame(d))
    return logs


def _spy_fit(monkeypatch):
    seen = []
    orig = RewardModel.fit

    def fit(self, logs):
        seen.append(logs)
        return orig(self, logs)

    monkeypatch.setattr(RewardModel, "fit", fit)
    return seen


def test_holdout_q_fits_only_on_training_rows(monkeypatch):
    logs = _logs(holdout_shift=True)
    tr, te = time_split(logs, 0.7)
    seen = _spy_fit(monkeypatch)
    q = holdout_q(tr, te, seed=0)
    assert q.shape == (len(te), 80)
    assert len(seen) == 1
    fitted = seen[0]
    assert len(fitted) == len(tr)
    # Every fitted timestamp is strictly before every holdout timestamp.
    assert fitted.timestamp.max() < te.timestamp.min()
    holdout_ts = set(te.timestamp.tolist())
    assert not holdout_ts & set(fitted.timestamp.tolist())
    np.testing.assert_array_equal(fitted.reward, tr.reward)


def test_holdout_q_ignores_holdout_labels():
    base = _logs(holdout_shift=False)
    shifted = _logs(holdout_shift=True)
    tr_a, te_a = time_split(base, 0.7)
    tr_b, te_b = time_split(shifted, 0.7)
    # Same training rows, different holdout labels.
    np.testing.assert_array_equal(tr_a.reward, tr_b.reward)
    assert not np.array_equal(te_a.reward, te_b.reward)
    np.testing.assert_array_equal(holdout_q(tr_a, te_a), holdout_q(tr_b, te_b))


def test_holdout_q_equals_direct_train_fit():
    tr, te = time_split(_logs(holdout_shift=True), 0.7)
    expected = RewardModel(seed=0).fit(tr).predict_all(te)
    np.testing.assert_array_equal(holdout_q(tr, te, seed=0), expected)


def test_driver_e2_does_not_slice_full_log_cross_fit():
    src = (ROOT / "scripts" / "run_experiments.py").read_text()
    tree = ast.parse(src)
    assigns = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigns.setdefault(node.targets[0].id, []).append(node.value)
    assert "q_te" in assigns
    for value in assigns["q_te"]:
        # q_te must not be a slice of q_all (the E1 cross-fit over the full log).
        names = {n.id for n in ast.walk(value) if isinstance(n, ast.Name)}
        assert "q_all" not in names, ast.dump(value)
    assert "q_te = q_all[len(tr):]" not in src
    assert any(isinstance(v, ast.Name) and v.id == "q_pol" for v in assigns["q_te"])
    # q_pol itself comes from the train-only helper.
    assert any(isinstance(v, ast.Call) and getattr(v.func, "id", None) == "holdout_q"
               for v in assigns["q_pol"])
