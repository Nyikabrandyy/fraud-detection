"""The model ranks transactions for human review. It never decides that 
someone is guilty: it only says which transactions deserve a second look.
"""
import joblib
import numpy as np
import pandas as pd

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURE_ORDER = V_COLUMNS + ["log_amount"]

def make_features(df):
    """Build the model's input table from raw transactions."""
    missing = [c for c in V_COLUMNS + ["Amount"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    X = df[V_COLUMNS].copy()
    X["log_amount"] = np.log1p(df["Amount"].clip(lower=0))
    return X[FEATURE_ORDER]

def alert_count(n_rows, budget_pct):
    """How many transactions a review budget (in % of rows) allows."""
    if not 0 < budget_pct <= 100:
        raise ValueError("budget_pct must be above 0 and at most 100")
    return max(1, int(round(n_rows * budget_pct / 100)))

def rank_alerts(scores, budget_pct):
    """Positions of the transactions to review, riskiest first."""
    scores = np.asarray(scores)
    k = alert_count(len(scores), budget_pct)
    return np.argsort(-scores, kind="stable")[:k]

def net_saving(amounts, is_fraud, alert_idx, review_fee):
    """Fraud amounts caught by the alerts, minus the review fee for every alert."""
    amounts = np.asarray(amounts, dtype=float)
    is_fraud = np.asarray(is_fraud)
    idx = np.asarray(alert_idx, dtype=int)
    caught = amounts[idx][is_fraud[idx] == 1].sum()
    return float(caught - review_fee * len(idx))

def load_model(path):
    return joblib.load(path)

def screen(model, df, budget_pct=0.2):
    """Score transactions and flag the riskiest budget_pct % for review."""
    out = df.copy()
    out["risk_score"] = model.predict_proba(make_features(df))[:, 1]
    flag = np.zeros(len(out), dtype=bool)
    flag[rank_alerts(out["risk_score"].to_numpy(), budget_pct)] = True
    out["review"] = flag
    return out.sort_values("risk_score", ascending=False, kind="stable")