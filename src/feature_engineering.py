import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Tenure segments
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72],
        labels=["new", "growing", "established", "loyal"],
        include_lowest=True,
    )

    # Total services subscribed (digital adoption score)
    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    yes_no_map = {"Yes": 1, "No": 0, "No phone service": 0, "No internet service": 0}
    for col in service_cols:
        df[col + "_bin"] = df[col].map(yes_no_map)
    df["service_count"] = df[[c + "_bin" for c in service_cols]].sum(axis=1)

    # High-value digital services (security + support bundle)
    df["security_bundle"] = (
        df["OnlineSecurity_bin"] + df["OnlineBackup_bin"] + df["TechSupport_bin"]
    )
    df["streaming_bundle"] = df["StreamingTV_bin"] + df["StreamingMovies_bin"]

    # Spend per month of tenure (avoid div-by-zero for new customers)
    df["avg_monthly_spend"] = df["TotalCharges"] / (df["tenure"] + 1)

    # Monthly charges relative to mean (relative spend position)
    mean_monthly = df["MonthlyCharges"].mean()
    df["above_avg_spend"] = (df["MonthlyCharges"] > mean_monthly).astype(int)

    # Contract risk: month-to-month = high risk
    df["is_monthly_contract"] = (df["Contract"] == "Month-to-month").astype(int)

    # Paperless + electronic check combo (historically high churn)
    df["digital_payment_risk"] = (
        (df["PaperlessBilling"] == "Yes") &
        (df["PaymentMethod"] == "Electronic check")
    ).astype(int)

    # No dependents + no partner = single customer (different retention profile)
    df["is_single"] = (
        (df["Partner"] == "No") & (df["Dependents"] == "No")
    ).astype(int)

    # Long-term customer with month-to-month contract (anomaly flag)
    df["loyal_monthly_risk"] = (
        (df["tenure"] > 24) & (df["Contract"] == "Month-to-month")
    ).astype(int)

    # Fiber optic without security features (vulnerable profile)
    df["fiber_no_security"] = (
        (df["InternetService"] == "Fiber optic") &
        (df["OnlineSecurity"] == "No") &
        (df["TechSupport"] == "No")
    ).astype(int)

    return df


def encode_and_scale(df: pd.DataFrame, num_cols: list, fit_scaler=True, scaler=None):
    df = df.copy()

    # Label encode binary text columns
    binary_cols = [
        col for col in df.columns
        if df[col].dtype == object and df[col].nunique() == 2
    ]
    le = LabelEncoder()
    for col in binary_cols:
        df[col] = le.fit_transform(df[col])

    # One-hot encode remaining categorical columns
    cat_cols = [
        col for col in df.columns
        if df[col].dtype == object or str(df[col].dtype) == "category"
    ]
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Drop helper binary columns created during engineering
    bin_helper_cols = [c for c in df.columns if c.endswith("_bin")]
    df.drop(columns=bin_helper_cols, inplace=True, errors="ignore")

    # Scale numeric columns
    existing_num = [c for c in num_cols if c in df.columns]
    if fit_scaler:
        scaler = StandardScaler()
        df[existing_num] = scaler.fit_transform(df[existing_num])
    else:
        df[existing_num] = scaler.transform(df[existing_num])

    return df, scaler


def prepare_dataset(path: str):
    df = load_data(path)
    df = engineer_features(df)

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "avg_monthly_spend", "service_count"]

    drop_cols = ["customerID"]
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    X, scaler = encode_and_scale(X, num_cols)
    return X, y, scaler
