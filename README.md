# Explainable Term-Deposit Subscription Predictor

A machine-learning web app that predicts whether a bank client will subscribe to a term deposit after a telemarketing call, and explains each prediction with **LIME** and **SHAP**. Every explanation comes with diagnostics: LIME fidelity, SHAP reconstruction error, and agreement between the two methods.

- **Course:** Machine Learning
- **Project:** Building and Deploying an Explainable ML Application
- **Team:** Asad, Alishah and Mohammed Ali.

## Results at a glance

|                                 | Logistic regression (baseline) | **LightGBM (deployed)** |
| ------------------------------- | ------------------------------ | ----------------------- |
| 5-fold CV PR-AUC (training set) | 0.451                          | **0.473**               |
| Test PR-AUC                     | 0.454                          | **0.491**               |
| Test ROC-AUC                    | 0.800                          | **0.815**               |
| Test F1 at the Youden threshold | 0.487                          | **0.498**               |

Random Forest and XGBoost were also tuned (CV PR-AUC 0.469 and 0.470). Full records are in [`experiments/`](experiments/).

## Data

UCI Machine Learning Repository, _Bank Marketing_ (Moro, Cortez & Rita, 2014), file `bank-additional-full.csv`:
41,188 rows, of which 41,176 remain after removing 12 exact duplicates. There are 19 input features and a binary
target `y`. The column `duration` is dropped because it is only known after the call ends (target leakage).

The CSV is included in [`data/raw/`](data/raw/) (5.8 MB). To download it again:
<https://archive.ics.uci.edu/static/public/222/bank+marketing.zip> → `bank-additional.zip` →
`bank-additional/bank-additional-full.csv`. SHA-256: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`.

## Repository layout

```
app.py                         Streamlit app (loads artifacts only, never retrains)
.streamlit/config.toml         dark app theme (colours, font)
Dockerfile                     runtime image for the Streamlit app
docker-compose.yml             one-command local container setup
.dockerignore                  keeps the Docker build context small
src/
  config.py                    paths, feature lists, constants
  data.py                      loading, deterministic cleaning, stratified split
  features.py                  preprocessing pipeline + mapping of model columns back to original features
  explain.py                   LIME + SHAP pipeline, diagnostics, agreement metric, plots, plain-language text
  validation.py                input validation for the app (ranges, categories, logical consistency)
  ui_charts.py                 interactive Plotly charts for the app (LIME, SHAP waterfall, comparison, what-if)
  ui_fx.py                     presentation layer: CSS + JS effects (Three.js header, 3D tilt, animations)
notebooks/
  00_data_cleaning.ipynb       load raw data, stateless cleaning, export data/processed/bank_clean.csv (+ manifest)
  01_eda.ipynb                 exploratory data analysis
  02_modeling.ipynb            baseline + 3 black-box models, tuning, test evaluation, artifact export
  03_explanation_evaluation.ipynb   30-observation evaluation, case analysis, LIME seed stability (original LIME setup)
  04_explainability_toolkit.ipynb   course notebook 04 applied to our model: global surrogate, permutation importance,
                                    LIME by hand + zone radius, 20-run stability, SHAP scale/consistency, counterfactual, scorecard
  05_lime_fidelity_improvement.ipynb  why LIME's R² was low, the period-together fix, before/after on the same 30 clients
artifacts/                     saved model + explainers used by the app (see below)
experiments/                   experiment records (all CV results, test metrics, explanation evaluation)
scripts/fairness_audit.py      group-outcome audit by age group and marital status (loads artifacts, no retraining)
reports/Project_Report.docx    project report
reports/VIVA_GUIDE.md          viva preparation: one client end to end, likely questions with our answers
reports/figures/               figures used in the report
tests/                         pytest tests (pipeline + end-to-end Streamlit AppTest)
requirements.txt               pinned runtime dependencies (used by Streamlit Cloud)
requirements-dev.txt           extra pinned dependencies for notebooks, tests and the report
```

## Saved artifacts (`artifacts/`)

| File                       | Content                                                                                                                                                                              |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `model.joblib`             | Fitted sklearn `Pipeline` (preprocessing + LightGBM)                                                                                                                                 |
| `lime_explainer.pkl`       | Fitted `LimeTabularExplainer` (cloudpickle)                                                                                                                                          |
| `shap_explainer.pkl`       | `shap.TreeExplainer` (interventional, raw log-odds output, 200 background clients)                                                                                                   |
| `explainer_background.npz` | The data the explainers were built from. The app can rebuild the explainers from it if unpickling fails on the host; this rebuilds the explainers only and never retrains the model. |
| `metadata.json`            | Input schema, valid ranges, decision threshold, metrics, library versions, data hash                                                                                                 |
| `example_inputs.csv`       | 12 held-out test clients offered as examples in the app                                                                                                                              |

## Reproduce

Requires **Python 3.13** (the version used to create the artifacts).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt

# 1) re-run the analysis (02 rewrites artifacts/ and experiments/; the full grid search takes about an hour on 4 CPU threads)
jupyter nbconvert --to notebook --execute --inplace notebooks/00_data_cleaning.ipynb   # needed before 04
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/02_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/03_explanation_evaluation.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/04_explainability_toolkit.ipynb
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/05_lime_fidelity_improvement.ipynb
python scripts/fairness_audit.py   # about 4 minutes (SHAP on 2,000 test clients)

# 2) run the tests
python -m pytest -q

# 3) run the app
streamlit run app.py
```

## Run with Docker

Requires Docker Desktop or Docker Engine with Compose.

```bash
docker compose up --build
```

Open <http://localhost:8501>. The first build installs the pinned dependencies and can take a few minutes.

With plain Docker:

```bash
docker build -t ml-project-iba .
docker run --rm -p 8501:8501 ml-project-iba
```

The image contains the app code, `src/`, `artifacts/` and `.streamlit/`. It loads the saved model and explainers and never retrains. The notebooks, reports, experiments and raw data are excluded from the image. Stop Compose with `docker compose down`.

All randomness is seeded: split and CV use `random_state=42`, the 30 evaluation clients use seed 2026, and LIME uses seed 42 by default, adjustable in the app sidebar.

## Method summary

- **No leakage:** a single stratified 80/20 split. All learned preprocessing lives inside the `Pipeline`. Tuning uses 5-fold stratified CV on the training set. The decision threshold is chosen with Youden's J (max TPR − FPR) on out-of-fold training predictions. The test set is used once.
- **Model selection:** `GridSearchCV` for all four models: logistic regression (12 configurations), Random Forest (24), XGBoost (24) and LightGBM (24). Primary metric: PR-AUC; ROC-AUC is also recorded.
- **Explanations:** LIME and SHAP both explain the **log-odds of subscribe = yes**, f(x) = log(P / (1 − P)), on the **19 original features**. SHAP uses `TreeExplainer(model_output="raw")`; LIME runs in regression mode on the same log-odds. SHAP values of one-hot and derived columns are summed back to their source feature. The app converts the final log-odds back to a probability for the user.
- LIME reports its weighted R² (judged with the bands > 0.9 excellent, 0.7–0.9 good, 0.5–0.7 moderate, < 0.5 poor), the surrogate's prediction and the model's prediction.
- **LIME perturbs the economic period together.** Month, contact channel and the five economic indicators are changed as one block, always to a combination that occurs in the training data (`PeriodLimeExplainer` in `src/explain.py`; course notes Ch19 §2.15 "unrealistic samples", course notebook C.1). With independent perturbation, none of LIME's samples used a real economic period. On the same 30 test clients × 5 seeds (notebook 05), mean LIME R² rose from 0.46 to **0.78**, explanations with R² ≥ 0.7 from 0% to **80%**, and the gap between surrogate and model at the client fell from 1.07 to 0.51 log-odds. Agreement with SHAP on the main factors is similar (0.66 → 0.61), sign agreement is lower (0.90 → 0.83), and LIME can no longer tell the seven period features apart, so they are read and compared as one factor.
- SHAP reports the baseline E[f(X)], the reconstruction base + Σφ, and reconstruction − f(x)|, all in log-odds.
- Agreement is |top-3 LIME ∩ top-3 SHAP| / 3, plus sign agreement on the shared features, with the seven period features counted as one factor (`economic_period`). The agreement on the 19 separate features is also shown.
- LIME stability: the same client is explained with 5 seeds; the spread (SD, SD/|mean|), sign flips and rank changes of each weight are reported.
- **Fairness audit** (`scripts/fairness_audit.py`): on the full test set, by age group (under 30, 30–59, 60+) and marital status, it compares actual subscription rate, mean predicted probability, flag rate at the deployed threshold, recall, false-positive rate and ROC-AUC, and the share of mean |SHAP| that goes to age and marital status. The probabilities are calibrated in every group, but the single threshold flags 86% of clients aged 60+ against 14% of those aged 30–59 (base rates 41% vs 10%). Age ranks 9th of 19 features in mean |SHAP|, marital status 17th.
