import argparse

import pandas as pd

from src.fraud_screen import load_model, screen

def main():
    p = argparse.ArgumentParser(description="Rank transactions for fraud review.")
    p.add_argument("--input", required=True, help="CSV with columns V1..V28 and Amount")
    p.add_argument("--output", required=True, help="where to write the ranked CSV")
    p.add_argument("--budget", type=float, default=0.2, help="percent of rows to flag")
    p.add_argument("--model", default="models/fraud_rf.joblib")
    args = p.parse_args()

    df = pd.read_csv(args.input)
    ranked = screen(load_model(args.model), df, args.budget)
    ranked.to_csv(args.output, index=False)
    print(f"{len(df):,} transactions scored; {int(ranked['review'].sum())} flagged for review.")
    print(f"Ranked list written to {args.output}")

if __name__ == "__main__":
    main()