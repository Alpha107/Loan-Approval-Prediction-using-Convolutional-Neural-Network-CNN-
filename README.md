<h1 align="center">🏦 Loan Approval Prediction</h1>

<p align="center">Applicant details in, approve or reject out. A 1D CNN on tabular credit data, writing <code>predictions.csv</code>.</p>

<p align="center">
  <img src="https://img.shields.io/badge/model-Conv1D%20CNN-ff6f00" alt="CNN">
  <img src="https://img.shields.io/badge/accuracy-95.1%25%20(val)-brightgreen" alt="Accuracy">
  <img src="https://img.shields.io/badge/AUC-0.94%20(val)-blue" alt="AUC">
</p>

## Results

Epoch 20 of 20, from the notebook output:

| | Accuracy | AUC |
|---|---|---|
| Training | 94.91 % | 0.934 |
| **Validation (10 % hold-out)** | **95.11 %** | **0.940** |

Test-set predictions are written to `predictions.csv` (`id, loan_status`). The test file has no labels, so it can't be scored here.

## How it works

```mermaid
flowchart LR
    T["train / test CSV"] --> M["Fill gaps<br/>mode · mean"]
    M --> E["Encode categoricals<br/>home ownership · intent · grade · default"]
    E --> S["StandardScaler"]
    S --> C["Conv1D 64 → Dropout → Conv1D 32<br/>→ Dense 64 → sigmoid"]
    C --> P["predictions.csv"]
```

| Feature group | Examples |
|---|---|
| Personal | `person_home_ownership`, income |
| Loan | `loan_intent`, `loan_grade`, amount |
| Credit history | `cb_person_default_on_file` |

## Run it

```bash
pip install numpy pandas scikit-learn matplotlib tensorflow
jupyter notebook main.ipynb
```

Point the two `read_csv` calls at your train and test CSVs, and change the output path.

## Status & known issues

| Issue | Effect |
|---|---|
| The "actual vs predicted" plot is drawn from `np.random` placeholder data (labelled stock prices) | It doesn't show this model's results, so the old README image is gone |
| Data not in the repo; paths are `r"train dataset"` and `F:\CurrentWork\...` | Notebook won't run as cloned |
| Conv1D on tabular columns | Column order is arbitrary, so the "local patterns" are artificial. Gradient boosting is the usual baseline and isn't compared |
| Test-set gaps filled with the test set's own mode | Small inconsistency; fit imputers on train |
| Accuracy and AUC only | Per-class precision and recall aren't reported, so missed approvals vs bad loans is unknown |

## Roadmap

- [ ] Relative paths and a data note
- [ ] Real validation plots: ROC curve, confusion matrix
- [ ] Compare against XGBoost / LightGBM and a plain MLP
- [ ] SHAP explanations for each decision
