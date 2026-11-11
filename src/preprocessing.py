"""Data loading, cleaning and feature engineering for the churn project.
Kept in its own file so eda.py, models.py and the tests can all reuse it."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = "data/Telco-Customer-Churn.csv"
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices", "AvgMonthlySpend"]
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def load_and_clean(path=DATA_PATH):
    """Read the csv and fix the TotalCharges column. Returns features X and target y (1 = churn)."""
    df = pd.read_csv(path)

    # TotalCharges is read in as text because 11 rows are blank spaces, so convert it
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].str.strip(), errors="coerce")
    # all 11 blanks have tenure 0 (brand new customers), so nothing has been billed yet -> 0
    df.loc[df.tenure == 0, "TotalCharges"] = 0.0

    # customerID is just a label, it would only add noise
    df = df.drop(columns="customerID")
    y = (df.pop("Churn") == "Yes").astype(int)

    # "No internet service" / "No phone service" mean the same as "No" so merge them
    for col in df.select_dtypes("object"):
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    return df, y


def add_features(df):
    """Create the three extra features I came up with after looking at the EDA."""
    df = df.copy()
    # customers with more services seemed to behave differently, so count them
    df["NumServices"] = (df[SERVICE_COLS] == "Yes").sum(axis=1) + (df.InternetService != "No").astype(int)
    # average amount paid per month so far (avoid dividing by 0 for new customers)
    df["AvgMonthlySpend"] = np.where(df.tenure > 0, df.TotalCharges / df.tenure.clip(lower=1), df.MonthlyCharges)
    # electronic check had the highest churn, automatic payment looked the safest
    df["AutoPay"] = df.PaymentMethod.str.contains("automatic").map({True: "Yes", False: "No"})
    return df


def build_preprocessor(df):
    """ColumnTransformer: scale numbers, one-hot encode categories.
    It goes inside the Pipeline so the scaler only learns from training data (no leakage)."""
    cat_cols = [c for c in df.columns if c not in NUM_COLS]
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), cat_cols)])
