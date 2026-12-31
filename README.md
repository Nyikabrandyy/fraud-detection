# Transaction fraud screening with a review budget

A fraud team can only look at a tiny fraction of transactions. This project builds a model that **ranks transactions so reviewers know where to look first**, and answers the practical question: *how many should we review?*

It never decides that anyone is guilty. It produces a ranked list for a human to check.

![The demo app](images/app_screenshot.png)

## Result in one paragraph

On a **locked test period the model never saw** (92,198 transactions, 114 frauds), reviewing only the riskiest **0.2% of transactions (184 alerts)** caught **90 of the 114 frauds (79%)** and **75% of the fraud money**. About half of the flagged transactions were real fraud. With an assumed review cost of 5 per alert, the net saving was 11,438. The review cost is my assumption, not a fact from the data (see "Money" below).

| Locked test period | Result |
|---|---|
| Transactions / frauds | 92,198 / 114 (0.12%) |
| PR-AUC | 0.793 |
| ROC-AUC | 0.949 |
| Review budget | top 0.2% = 184 alerts |
| Frauds caught | 90 of 114 (78.9%) |
| Precision of the alert list | 48.9% |
| Fraud amount caught | 12,358 of 16,412 (75.3%) |
| Net saving, review cost 1 / 5 / 10 / 25 | 12,174 / 11,438 / 10,518 / 7,758 |

With only 114 frauds, the 79% has real uncertainty: a rough 95% range is 71% to 86%.

## The data and its credit

The data is the "creditcard" dataset: card transactions by European cardholders over **two days in September 2013**, collected and analysed during a research collaboration between **Worldline and the Machine Learning Group of ULB (Université Libre de Bruxelles)**. I downloaded it from OpenML (dataset id 1597).

- 284,807 transactions, 492 frauds (0.172%).
- `Time` (seconds from the first transaction), `Amount`, `Class` (1 = fraud), and 28 features `V1`-`V28`. The V features are **anonymised PCA components**, so I can say which matter but not what they mean.

Please cite the authors if you reuse the data: Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson and Gianluca Bontempi, *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE Symposium on Computational Intelligence and Data Mining (CIDM), 2015.

**Licence note.** I did not find a formal licence statement on the pages I could read, so I treat this as research data: I credit its authors, I do **not** redistribute the full file (the `data/` folder is git-ignored), and the repo includes only a 15,000-row sample (`app/sample_transactions.csv`) so the demo runs out of the box. Check the original source for its terms before reusing the data.

## What I did, and why

1. **Cleaning.** Removed 1,081 exact duplicate rows, leaving 283,726 transactions and **473 frauds (0.167%)**.
2. **Exploration.** Fraud rate per hour is noisy but higher in the quiet night hours. Fraud amounts are not simply small: they spike at tiny values, near 1.00 and just above 100. My hypothesis is test charges and round amounts. Several V features separate fraud strongly (V17, V14, V12, V10).
3. **Time-based split, not random.** Fraud comes in related bursts, so a random split would put near-copies on both sides and flatter the model. I trained on the first 36 hours (191,528 rows, 359 frauds) and **locked the last part** (92,198 rows, 114 frauds) until the very end. `Time` is not used as a feature, because it only means "seconds since the start of this two-day window".
4. **Metrics for rare events.** Accuracy would be 99.8% for a model that flags nothing. I use **PR-AUC** and **recall within a review budget** (the share of frauds found in the riskiest 0.1% or 0.5%).
5. **Baselines.** A random ranking scores PR-AUC 0.001. Amount alone scores 0.006. I ran 200 random seeds to check that one odd random ROC-AUC (0.377) was just noise on a 47-fraud validation set: the mean was 0.501 with a spread of 0.042.
6. **Model comparison with forward-chaining validation.** Three successive time windows (72, 52 and 88 validation frauds), each scored by a model trained only on earlier data. Training keeps all frauds and a random 20% of legitimate rows, to make training about five times faster on a small laptop.

   | Model (average of 3 windows) | PR-AUC | recall in top 0.5% |
   |---|---|---|
   | Logistic regression | 0.680 | 0.791 |
   | **Random forest** | **0.749** | 0.805 |
   | Gradient boosting | 0.735 | 0.807 |
   | Isolation forest (no labels) | 0.105 | 0.368 |

   Random forest and gradient boosting are statistically tied (their gap is smaller than each model's own window-to-window variation). I chose the random forest because it was the most stable across windows, not because it clearly won. The unsupervised Isolation Forest is far worse on PR-AUC even though its ROC-AUC (0.933) looks fine, which is why I do not rely on ROC-AUC here.
7. **Money.** A caught fraud saves its amount; every alert costs a review fee. The dataset has **no real review cost**, so I tested fees of 1, 5, 10 and 25. The best budget moves with the fee (top 0.5% at fee 1, 0.2% at fees 5 and 10, 0.1% at fee 25), and reviewing too much with an expensive fee loses money quickly. I fixed **top 0.2%** before touching the test set because on validation it was never more than about 8% below the best budget at any of the four fees (and was the best at fees 5 and 10). I also tried ranking by probability × amount: the result was mixed and within noise (one fraud of about 2,000 moves an average by about 700), so I kept the simpler ranking by probability.
8. **Final test.** One training run on all pre-test data, one pass over the locked test period, nothing tuned on it. The numbers are in the table above.
9. **What the model relies on.** Permutation importance (the drop in PR-AUC when a feature is shuffled): V14 (0.087), V17 (0.064), V4 (0.028), V10 (0.020), V12 (0.013). This agrees with the exploration. `log_amount` is not in the top ten.

![Permutation importance](images/importance.png)

## Limitations

- **Old, narrow data:** two days of 2013 European card transactions. Fraud patterns change, so this demonstrates a method and is not a production system.
- **Small number of frauds:** 473 after cleaning and 114 in the test period, so every figure has real uncertainty, and small differences between models are noise.
- **Anonymised features:** I can rank by them but cannot explain them in business terms.
- **Scores are not probabilities.** Because training kept only 20% of legitimate rows, a score of 0.8 does not mean an 80% chance of fraud. Use scores to rank.
- **The savings are illustrative.** The review cost is assumed, and the calculation assumes a reviewed fraud is fully stopped, which is optimistic.
- **One test period, one model per setting.** I did not tune hyperparameters, to keep the comparison honest and fast on modest hardware.

## Run it

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
(On macOS or Linux, activate with `source .venv/bin/activate`.)

**The demo app** (uses the saved model and the included sample):
```powershell
streamlit run app/streamlit_app.py
```
Move the review-budget slider and change the review cost. You can also upload your own CSV with columns `V1`-`V28` and `Amount`. If it has a `Class` column (0 or 1), the app also shows frauds caught, net saving and a saving-versus-budget curve.

**Rank a file from the command line:**
```powershell
python -m src.predict --input app/sample_transactions.csv --output ranked.csv --budget 0.2
```

**Tests:**
```powershell
python -m pytest -q
```
They cover the feature building, the review-budget arithmetic, tie handling, the net-saving calculation checked by hand, an end-to-end ranking, and a check that the saved model expects exactly the features the code builds.

**Reproduce the notebook.** Download the dataset (about 150 MB) from https://openml.org/data/v1/download/1673544/creditcard.arff, save it as `data/creditcard.arff`, and run `notebooks/01_fraud.ipynb` from the top.

## Repository layout

```
notebooks/01_fraud.ipynb      full analysis: cleaning, EDA, split, models, costs, final test
src/fraud_screen.py           features, review budget, ranking, net saving
src/predict.py                command-line scoring
tests/test_fraud_screen.py    automated tests
app/streamlit_app.py          demo app
app/sample_transactions.csv   15,000-row demo sample from the locked test period
models/fraud_rf.joblib        final random forest (about 0.4 MB)
models/model_card.json        what the model is, how it was trained, test results
images/                       figures used in this README
data/                         not in the repo (git-ignored); see "Reproduce the notebook"
```

## Questions I can answer about this project

- **Why not just maximise accuracy or ROC-AUC?** With 0.17% fraud they reward ordering the huge legitimate majority. PR-AUC and recall within a review budget measure what a fraud team actually needs: is the top of the list real fraud?
- **Why a time-based split?** Fraud arrives in related bursts and changes over time. Random splits leak near-copies and overstate performance.
- **Why undersample, and what does it cost?** It makes training about five times faster. The cost is that scores are inflated, so they are used for ranking only.
- **Why not call the model "a fraud detector"?** At this base rate, even a good model's alert list is about half false alarms. The honest use is prioritising human review.
- **What would change my mind?** A real review cost, a longer and more recent data period, and per-card history features, which this dataset does not have.