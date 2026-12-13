"""Project-wide constants and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "bank-additional-full.csv"
# written by notebooks/00_data_cleaning.ipynb (stateless cleaning only, no split, no scaling)
DATA_CLEAN = ROOT / "data" / "processed" / "bank_clean.csv"
DATA_CLEAN_MANIFEST = ROOT / "data" / "processed" / "bank_clean_manifest.json"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
FIGURES = ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "y"

# 'duration' (length of the last call) is only known AFTER the call ends and almost
# determines the outcome (duration = 0 -> y = 'no'). The dataset authors say it must be
# dropped for a realistic predictive model, so it is excluded to avoid target leakage.
LEAKY_COLUMNS = ["duration"]

NUMERIC_FEATURES = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]

CATEGORICAL_FEATURES = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

# Column order used everywhere (app input, LIME, SHAP aggregation)
FEATURES = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "campaign", "pdays", "previous",
    "poutcome", "emp_var_rate", "cons_price_idx", "cons_conf_idx",
    "euribor3m", "nr_employed",
]

# pdays = 999 is a sentinel meaning "client was not previously contacted"
PDAYS_NEVER = 999

# Human-readable descriptions (used by the app and the report)
FEATURE_LABELS = {
    "age": "Age (years)",
    "job": "Job type",
    "marital": "Marital status",
    "education": "Education level",
    "default": "Has credit in default?",
    "housing": "Has housing loan?",
    "loan": "Has personal loan?",
    "contact": "Contact channel",
    "month": "Month of last contact",
    "day_of_week": "Weekday of last contact",
    "campaign": "Contacts during this campaign",
    "pdays": "Days since previous-campaign contact (999 = none recorded)",
    "previous": "Contacts before this campaign",
    "poutcome": "Outcome of previous campaign",
    "emp_var_rate": "Employment variation rate (quarterly)",
    "cons_price_idx": "Consumer price index (monthly)",
    "cons_conf_idx": "Consumer confidence index (monthly)",
    "euribor3m": "Euribor 3-month rate (daily)",
    "nr_employed": "Number of employees, thousands (quarterly)",
}

SHORT_LABELS = {
    "age": "age",
    "job": "job",
    "marital": "marital status",
    "education": "education",
    "default": "credit default",
    "housing": "housing loan",
    "loan": "personal loan",
    "contact": "contact channel",
    "month": "contact month",
    "day_of_week": "contact weekday",
    "campaign": "number of contacts this campaign",
    "pdays": "days since previous contact",
    "previous": "number of previous contacts",
    "poutcome": "previous campaign outcome",
    "emp_var_rate": "employment variation rate",
    "cons_price_idx": "consumer price index",
    "cons_conf_idx": "consumer confidence index",
    "euribor3m": "Euribor 3-month rate",
    "nr_employed": "number of employees (economy)",
}
