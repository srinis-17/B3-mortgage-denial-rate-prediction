# Will the Bank Say Yes?
### Predicting mortgage denials and interest rates in Massachusetts

**BA810 Supervised Machine Learning · Boston University Questrom · Team B3 · Fall 2026**

Buying a home usually means two questions: *will the bank approve my mortgage, and if so, at what rate?* Using public HMDA data for Massachusetts, we built two models to answer them, trained on 2024 applications and tested once on 2025 applications the models had never seen. We judged both against simple rules of thumb a home buyer or adviser might use.

| Task | Question | Rule of thumb to beat |
|---|---|---|
| **A · Classification** | Will a home-purchase application be denied? | Expect a denial if debt-to-income is 50% or more |
| **B · Regression** | For loans that are made, what interest rate will the borrower pay? | Quote last year's average rate |

---

## Results (2025 test year)

Gradient boosting won both tasks, with the random forest close behind.

**Denials:** 52,417 applications in 2025

| | Rule of thumb (DTI ≥ 50%) | Our model | Change |
|---|---|---|---|
| Cost per application* | 0.263 | **0.229** | 13% lower |
| Precision | 36% | **51%** | +15 points |
| Recall | 46% | **47%** | +1 point |
| False alarms | ~3,200 | **1,780** | ~44% fewer |
| Balanced accuracy | 0.695 | **0.719** | +0.024 |
| ROC AUC | — | **0.81** | |

\*Cost = (5 × missed denials + 1 × false alarms) / applications. Missing a denial is assumed to cost a buyer five times as much as a needless warning.

**Interest rates:** 47,211 loans made in 2025

| | Rule of thumb (2024 average) | Linear regression | Our model | Change vs. rule |
|---|---|---|---|---|
| MAE (pct. points) | 0.539 | 0.518 | **0.434** | 20% lower |
| RMSE (pct. points) | 0.861 | 0.770 | **0.589** | 32% lower |
| R² | −0.06 | 0.15 | **0.50** | |

### Key takeaways
- **Choosing the cutoff mattered more than tuning.** Hyperparameter search didn't beat the defaults. Moving the decision threshold from 0.5 to about 0.19 (close to the 0.17 implied by the 5:1 cost ratio) is what cut the cost.
- **Debt-to-income matters most for denials,** but 54.5% of denials happen to applicants *below* the 50% line, which the rule of thumb can never catch. Having a co-applicant or taking an FHA/VA loan lowers the risk.
- **Rates are driven by loan type, jumbo status and term.**
- **Fairness audits (A7, B5).** Race was never a model input, but we checked outcomes by group afterwards. The denial model flags approved Black applicants as likely denials about 1.3× as often as approved White applicants (4.8% vs 3.7%), so we recommend using it only to help buyers prepare, not to screen them out. The rate model over-predicts for every group (by 0.15 to 0.31 points), likely because rates fell between 2024 and 2025.

---

## Data

- **Source:** [CFPB HMDA Data Browser](https://ffiec.cfpb.gov/data-browser/), Massachusetts, 2024 and 2025. The notebook downloads it directly from the CFPB API, so no data files are stored in this repo.
- **Market:** home purchase, principal residence, non-business, one-unit homes. That leaves **104,530 applications** (52,113 in 2024, 52,417 in 2025).
- **Outcome:** `action_taken` (originated / approved-not-accepted / denied); `interest_rate` for originated loans.

**12 features**, all known when the application is submitted: loan amount, income, property value, loan-to-value, debt-to-income, loan term, tract income relative to the metro area, owner-occupied units in the tract, loan type, lien status, conforming vs. jumbo, and whether there is a co-applicant.

**What we deliberately left out:**
- **Leaky columns** filled in after the decision (denial reasons, rate spread, closing costs, purchaser type).
- **Preapproval,** which leaks the outcome because of how HMDA codes denied preapprovals.
- **Race, ethnicity, sex, age and tract minority share** are never used as inputs. Race is used only in the fairness audits.

## Method

1. **Time-based split.** Train on 2024 and test once on 2025, to mimic using last year's data to advise this year's buyers.
2. **One preprocessing pipeline** (`ColumnTransformer`): median imputation, log transform of dollar amounts and scaling for numeric features; most-frequent imputation and one-hot encoding for categories. Debt-to-income ranges are converted to midpoints.
3. **Model comparison** by cross-validation: logistic/linear regression, k-NN, decision tree, random forest, gradient boosting (`HistGradientBoosting`).
4. **Tuning** with `RandomizedSearchCV`, plus cost-based threshold tuning with `TunedThresholdClassifierCV` for the denial model.
5. **One-time test on 2025,** then fairness audits by race.

## Repository contents

| File | Description |
|---|---|
| `B3-will-the-bank-say-yes.ipynb` | Full analysis with outputs: data, EDA, both tasks, fairness audits, conclusions, limitations |
| `README.md` | This file |

## How to run

Open the notebook in Google Colab (or Jupyter) and choose **Runtime → Run all**. The data (about 336,000 raw records) downloads automatically from the CFPB, which takes a few minutes. The last section saves the two final models as `.pkl` files. To run it locally:

```bash
pip install numpy pandas matplotlib seaborn statsmodels scipy joblib "scikit-learn>=1.5"
jupyter notebook B3-will-the-bank-say-yes.ipynb
```

## Limitations

- **HMDA has no credit scores,** so both models leave much of the outcome unexplained, and the denial model still misses about half of all denials.
- **The 5:1 cost ratio is an assumption,** not a measured figure. A 3:1 ratio would move the cutoff to about 0.25, and a 10:1 ratio would move it to about 0.09.
- **Rates move year to year,** so the rate model needs retraining annually.

## Team

| Member | Led |
|---|---|
| Hassan Imran Malik | Classifier comparison, tuning, cost-based cutoff, 2025 test (A3–A6) |
| Aryan | Denials EDA, baseline and logistic regression (A1–A2), fairness audit (A7) |
| Sharanya Srinivas | Rate baseline and OLS, regressor comparison, rate fairness audit (B1–B2, B5) |
| Lydia | Rates EDA, rate model tuning and 2025 test, saved models (B3–B4) |

Course: BA810 Supervised Machine Learning, Prof. Nachiketa Sahoo. The code adapts the course labs, and the notebook includes each member's AI-use disclosure.
