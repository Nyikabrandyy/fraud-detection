import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fraud_screen import (V_COLUMNS, load_model, make_features,
                              net_saving, rank_alerts)

st.set_page_config(page_title="Fraud review screening", layout="wide")

@st.cache_resource
def get_model():
    return load_model(ROOT / "models" / "fraud_rf.joblib")

@st.cache_data
def get_demo():
    return pd.read_csv(ROOT / "app" / "sample_transactions.csv")

@st.cache_data
def get_scores(features):
    return get_model().predict_proba(make_features(features))[:, 1]

st.title("Transaction fraud screening")
st.caption(
    "This tool ranks transactions so a human review team knows where to look first. "
    "It does not decide that anyone is guilty."
)

#---sidebar---
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader(
        "Upload a CSV (columns V1-V28 and Amount; Class optional)", type="csv")
    st.header("Review settings")
    budget = st.slider("Review budget (% of transactions)", 0.05, 2.0, 0.2, 0.05)
    fee = st.number_input("Cost of one review (an assumption)", min_value=0.0,
                          value=5.0, step=1.0)

#---data---
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception:
        st.error("Could not read that file as CSV.")
        st.stop()
    source = f"Uploaded file: {uploaded.name}"
else:
    df = get_demo()
    source = ("Demo data: a random 15,000 of the 92,198 transactions in the locked "
              "test period, which the model never saw during training.")
st.write(source)

needed = V_COLUMNS + ["Amount"]
missing = [c for c in needed if c not in df.columns]
if missing:
    st.error(f"Missing columns: {','.join(missing[:6])}"
             f"{' ...' if len(missing) > 6 else ''}")
    st.stop()

features = df[needed].apply(pd.to_numeric, errors="coerce")
if features.isna().any().any():
    st.error("Some V1-V28 or Amount values are empty or not numbers. Please fix the file.")
    st.stop()

#----scoring
scores = get_scores(features)
idx = rank_alerts(scores, budget)
k = len(idx)
amount = features["Amount"].to_numpy(float)

has_labels = ("Class" in df.columns and df["Class"].notna().all()
              and set(df["Class"].unique()) <= {0, 1})

c1, c2, c3, c4 = st.columns(4)
c1.metric("Transactions scored", f"{len(df):,}")
c2.metric("Flagged for review", f"{k:,}")

if has_labels:
    y = df["Class"].astype(int).to_numpy()
    total_fraud = int(y.sum())
    caught = int(y[idx].sum())
    c3.metric("Frauds caught", f"{caught} of {total_fraud}")
    c4.metric("Net saving", f"{net_saving(amount, y, idx, fee):,.0f}")
    if total_fraud > 0:
        share = amount[idx][y[idx] ==1].sum() / amount[y == 1].sum()
        st.write(f"Precision of the flagged list: **{caught / k:.1%}**.")
else:
    st.info("No Usable Class column (0 = legitimate, 1 = fraud), so only the ranking "
            "is shown. Savings need known outcomes.")

#---saving curve
if has_labels and total_fraud > 0:
    st.subheader("Net saving at different review budgets")
    grid = np.round(np.arange(0.05, 2.0001, 0.05), 2)
    curve = pd.DataFrame({
        "Review budget (%)": grid,
        "Net saving": [net_saving(amount, y, rank_alerts(scores, b), fee) for b in grid],
    })
    st.line_chart(curve, x="Review budget (%)", y="Net saving")
    best = curve.loc[curve["Net saving"].idxmax()]
    st.caption(
        f"On this data and with a review cost of {fee:g}, the best budget is "
        f"{best['Review budget (%)']:g}% (the range shown is 0.05% to 2%)."
    )

#---- flagged list
st.subheader("Transactions to review, riskiest first")
table = pd.DataFrame({
    "row": idx + 1,
    "Amount": amount[idx],
    "risk_score": scores[idx].round(3),
})
if has_labels:
    table["actual_fraud"] = np.where(y[idx] == 1, "yes", "no")
st.dataframe(table, hide_index=True)

ranked = df.copy()
ranked["risk_score"] = scores
ranked["review"] = False
ranked.loc[ranked.index[idx], "review"] = True
ranked = ranked.sort_values("risk_score", ascending=False, kind="stable")
st.download_button("Download the full ranked list (CSV)",
                   ranked.to_csv(index=False).encode("utf-8"),
                   file_name="ranked_transactions.csv", mime="text/csv")

with st.expander("How to read this, and its limits"):
    st.markdown(
        "- **Risk score is a ranking, not a probability.** The model was trained on all "
        "frauds but only 20% of legitimate rows, so a score of 0.8 does not mean an 80% "
        "chance of fraud, Higher simply means riskier than lower.\n"
        "- **The review cost is an assumption.** The dataset has no real costs. Change it "
        "in the sidebar to see how the best budget moves.\n"
        "- **Savings assume a reviewed fraud is fully stopped,** which is optimistic.\n"
        "- **The data is old and narrow:** two days of European card transactions from "
        "2013, with anonymised features (V1-V28). Fraud patterns change, so this is a "
        "demonstration, not a production system.\n"
        "- **Flagged does not mean guilty.** A flagged transactions is only one a human "
        "should look at."
    )