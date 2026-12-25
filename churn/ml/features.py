"""Data cleaning and feature engineering shared by training and the API."""
import numpy as np
import pandas as pd

SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
            "TechSupport", "StreamingTV", "StreamingMovies"]
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "AvgMonthlySpend",
           "ChargeChange", "NumServices", "SeniorCitizen"]
CATEGORICAL = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
               "InternetService", *SERVICES, "Contract", "PaperlessBilling",
               "PaymentMethod", "TenureGroup", "AutoPay"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset="customerID").copy()
    # Blank TotalCharges belong to brand-new customers (tenure 0).
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df.loc[df["tenure"] == 0, "TotalCharges"] = 0
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["AvgMonthlySpend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"].clip(lower=1),
        df["MonthlyCharges"])
    df["ChargeChange"] = df["MonthlyCharges"] - df["AvgMonthlySpend"]
    df["NumServices"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["TenureGroup"] = pd.cut(
        df["tenure"], [-1, 12, 24, 48, np.inf],
        labels=["0-12", "13-24", "25-48", "49+"]).astype(str)
    df["AutoPay"] = np.where(
        df["PaymentMethod"].str.contains("automatic"), "Yes", "No")
    return df
