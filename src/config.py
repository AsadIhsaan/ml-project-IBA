"""Constants shared by the training scripts, the app and the tests."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_CLEAN = ROOT / "data" / "bank_clean.csv"
DATA_RAW = ROOT / "data" / "raw" / "bank-additional-full.csv"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
FIGURES = ROOT / "reports" / "figures"

TARGET = "y"
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
PDAYS_NEVER = 999

# 19 predictors. 'duration' is deliberately excluded: it is only known after
# the call and almost determines the target (leakage).
NUMERIC_FEATURES = [
    "age", "campaign", "pdays", "previous", "emp_var_rate",
    "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed",
]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "poutcome",
]
FEATURES = [
    "age", "job", "marital", "education", "default", "housing", "loan",
    "contact", "month", "day_of_week", "campaign", "pdays", "previous",
    "poutcome", "emp_var_rate", "cons_price_idx", "cons_conf_idx",
    "euribor3m", "nr_employed",
]

LABELS = {
    "age": "Age (years)",
    "job": "Job type",
    "marital": "Marital status",
    "education": "Education level",
    "default": "Credit in default?",
    "housing": "Housing loan?",
    "loan": "Personal loan?",
    "contact": "Contact channel",
    "month": "Month of contact",
    "day_of_week": "Weekday of contact",
    "campaign": "Contacts this campaign",
    "pdays": "Days since previous contact (999 = none)",
    "previous": "Contacts before this campaign",
    "poutcome": "Previous campaign outcome",
    "emp_var_rate": "Employment variation rate",
    "cons_price_idx": "Consumer price index",
    "cons_conf_idx": "Consumer confidence index",
    "euribor3m": "Euribor 3-month rate",
    "nr_employed": "Number of employees (thousands)",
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
    "campaign": "number of contacts",
    "pdays": "days since previous contact",
    "previous": "number of previous contacts",
    "poutcome": "previous campaign outcome",
    "emp_var_rate": "employment variation rate",
    "cons_price_idx": "consumer price index",
    "cons_conf_idx": "consumer confidence index",
    "euribor3m": "Euribor 3-month rate",
    "nr_employed": "number of employees",
}
