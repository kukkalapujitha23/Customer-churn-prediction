"""Exploratory data analysis: charts for the report, JSON for the dashboard."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from .features import add_features

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
GROUPS = ["Contract", "InternetService", "PaymentMethod", "TenureGroup", "TechSupport"]


def run_eda(df):
    FIG.mkdir(parents=True, exist_ok=True)
    data = add_features(df)
    data["churned"] = (data["Churn"] == "Yes").astype(int)
    summary = {"customers": len(data), "churn_rate": data["churned"].mean(),
               "avg_tenure": data["tenure"].mean(),
               "avg_monthly": data["MonthlyCharges"].mean(), "groups": {}}
    for col in GROUPS:
        g = data.groupby(col)["churned"].agg(["mean", "count"])
        summary["groups"][col] = [
            {"label": str(i), "rate": float(r["mean"]), "count": int(r["count"])}
            for i, r in g.iterrows()]
        ax = g["mean"].plot.barh(figsize=(7, 3.5), title=f"Churn rate by {col}")
        ax.set_xlabel("Churn rate")
        plt.tight_layout()
        plt.savefig(FIG / f"churn_by_{col}.png", dpi=120)
        plt.close()

    for col in ["tenure", "MonthlyCharges"]:
        plt.figure(figsize=(7, 3.5))
        sns.histplot(data, x=col, hue="Churn", bins=30, element="step")
        plt.tight_layout()
        plt.savefig(FIG / f"dist_{col}.png", dpi=120)
        plt.close()

    cols = ["tenure", "MonthlyCharges", "TotalCharges", "NumServices", "churned"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(data[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.tight_layout()
    plt.savefig(FIG / "correlation.png", dpi=120)
    plt.close()

    (ROOT / "reports" / "eda.json").write_text(json.dumps(summary, indent=2))
