from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.fraud_screen import (FEATURE_ORDER, V_COLUMNS, alert_count,
                              load_model, make_features, net_saving,
                              rank_alerts, screen)

MODEL_PATH = Path("models/fraud_rf.joblib")

def toy_transactions(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=V_COLUMNS)
    df["Amount"] = np.round(np.exp(rng.normal(3, 1, n)), 2)
    df["Class"] = (rng.random(n) < 0.1).astype(int)
    df.loc[df.Class == 1, "V14"] -= 4     # make fraud learnable
    return df

#---features---
def test_features_have_expected_columns_and_order():
    X = make_features(toy_transactions())
    assert list(X.columns) == FEATURE_ORDER

def test_log_amount_is_log1p_of_amount():
    df = toy_transactions(5)
    df["Amount"] = [0.0, 1.0, 10.0, 100.0, 1000.0]
    assert np.allclose(make_features(df)["log_amount"], np.log1p(df["Amount"]))

def test_missing_columns_raise_a_clear_error():
    with pytest.raises(ValueError, match="Missing columns"):
        make_features(toy_transactions().drop(columns=["V3", "Amount"]))

def test_features_do_not_modify_the_input():
    df = toy_transactions()
    before = df.copy()
    make_features(df)
    pd.testing.assert_frame_equal(df, before)

#---budget and ranking---
def test_alert_count_matches_the_notebook():
    assert alert_count(92_198, 0.2) == 184

def test_alert_count_is_at_least_one():
    assert alert_count(10, 0.01) == 1

@pytest.mark.parametrize("bad", [0, -1, 100.5])
def test_alert_count_rejects_bad_budgets(bad):
    with pytest.raises(ValueError):
        alert_count(1000, bad)

def test_rank_alerts_returns_riskiest_first():
    scores = [0.1, 0.9, 0.3, 0.7, 0.2]
    assert list(rank_alerts(scores, 40)) == [1, 3]

def test_rank_alerts_is_deterministic_with_ties():
    scores = np.zeros(10)
    assert list(rank_alerts(scores, 30)) == [0, 1, 2]

#---money---
def test_net_saving_by_hand():
    # alerts on rows 0 and 1: row 0 is fraud worth 100, row 1 is legitimate.
    # saving = 100 - 2 alerts * fee 5 = 90. The fraud on row 2 was missed.
    amounts, fraud = [100, 50, 10], [1, 0, 1]
    assert net_saving(amounts, fraud, [0, 1], review_fee=5) == 90.0

def test_net_saving_with_no_alerts_is_zero():
    assert net_saving([100, 50], [1, 0], [], review_fee=5) == 0.0

def test_reviewing_only_legitimate_transactions_loses_the_fees():
    assert net_saving([10, 20], [0, 0], [0, 1], review_fee=3) == -6.0

#---end to end---
def test_screen_flags_the_right_number_and_sorts_by_risk():
    df = toy_transactions()
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(make_features(df), df["Class"])
    out = screen(model, df, budget_pct=5)
    assert len(out) == len(df)
    assert out["review"].sum() == alert_count(len(df), 5)
    assert out["risk_score"].is_monotonic_decreasing
    assert out.head(int(out["review"].sum()))["review"].all()

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="saved model not present")
def test_saved_model_expects_the_same_features_as_the_code():
    model = load_model(MODEL_PATH)
    assert list(model.feature_names_in_) == FEATURE_ORDER

@pytest.mark.skipif(not MODEL_PATH.exists(), reason="saved model not present")
def test_saved_model_scores_are_valid_numbers():
    out = screen(load_model(MODEL_PATH), toy_transactions(50), budget_pct=10)
    assert out["risk_score"].between(0, 1).all()