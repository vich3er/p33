"""Leakage-safe feature engineering and preprocessing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "loan_status"
NUMERIC = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate", "loan_percent_income", "cb_person_cred_hist_length"]
CATEGORICAL = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
ENGINEERED = ["income_to_loan_ratio", "emp_to_age_ratio", "cred_hist_to_age_ratio", "estimated_annual_interest", "interest_to_income_ratio"]
FEATURES = NUMERIC + CATEGORICAL
ALL_FEATURES = FEATURES + ENGINEERED
CATEGORICAL_OPTIONS = {
 "person_home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
 "loan_intent": ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
 "loan_grade": list("ABCDEFG"), "cb_person_default_on_file": ["Y", "N"]}

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "person_age" in out: out = out[out.person_age <= 100]
    if "person_emp_length" in out: out = out[out.person_emp_length.isna() | (out.person_emp_length <= 60)]
    if TARGET in out: out = out[out[TARGET].isin([0, 1])]
    return out.reset_index(drop=True)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    income = pd.to_numeric(x["person_income"], errors="coerce")
    amount = pd.to_numeric(x["loan_amnt"], errors="coerce")
    age = pd.to_numeric(x["person_age"], errors="coerce")
    emp = pd.to_numeric(x["person_emp_length"], errors="coerce")
    hist = pd.to_numeric(x["cb_person_cred_hist_length"], errors="coerce")
    rate = pd.to_numeric(x["loan_int_rate"], errors="coerce")
    x["income_to_loan_ratio"] = income / (amount + 1)
    x["emp_to_age_ratio"] = emp / (age + 1)
    x["cred_hist_to_age_ratio"] = hist / (age + 1)
    x["estimated_annual_interest"] = amount * (rate / 100.0)
    x["interest_to_income_ratio"] = x["estimated_annual_interest"] / (income + 1)
    x[ALL_FEATURES] = x[ALL_FEATURES].replace([np.inf, -np.inf], np.nan)
    return x

def build_preprocessor(features: list[str] | None = None) -> ColumnTransformer:
    selected = features or ALL_FEATURES
    nums = [c for c in selected if c not in CATEGORICAL]
    cats = [c for c in selected if c in CATEGORICAL]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([( "num", num_pipe, nums), ("cat", cat_pipe, cats)], remainder="drop", verbose_feature_names_out=False)

def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(df)
