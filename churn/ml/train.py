"""Run the whole pipeline:  python -m ml.train"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .eda import run_eda
from .explain import ChurnExplainer
from .features import CATEGORICAL, NUMERIC, add_features, clean

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# name: (model, hyperparameter search space)
MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=5000),
        {"model__C": loguniform(1e-3, 1e2)}),
    "Decision Tree": (
        DecisionTreeClassifier(max_depth=5, random_state=SEED),
        {"model__max_depth": randint(3, 10),
         "model__min_samples_leaf": randint(5, 100)}),
    "Random Forest": (
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED),
        {"model__n_estimators": randint(200, 500),
         "model__max_depth": randint(4, 16),
         "model__min_samples_leaf": randint(2, 30)}),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {"model__n_estimators": randint(80, 300),
         "model__learning_rate": loguniform(0.01, 0.2),
         "model__max_depth": randint(2, 5)}),
    "XGBoost": (
        XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=4,
                      random_state=SEED, n_jobs=1),
        {"model__n_estimators": randint(100, 500),
         "model__learning_rate": loguniform(0.01, 0.2),
         "model__max_depth": randint(2, 6),
         "model__subsample": uniform(0.6, 0.4),
         "model__colsample_bytree": uniform(0.6, 0.4)}),
}


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    df = clean(pd.read_csv(ROOT / "data" / "telco.csv"))
    y = (df["Churn"] == "Yes").astype(int)
    raw = df.drop(columns=["customerID", "Churn"])
    raw_train, raw_test, y_train, y_test = train_test_split(
        raw, y, test_size=0.2, stratify=y, random_state=SEED)
    run_eda(df.loc[raw_train.index.union(raw_test.index)])
    X_train, X_test = add_features(raw_train), add_features(raw_test)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    print("Comparing models (5-fold CV)")
    comparison = []
    for name, (model, _) in MODELS.items():
        s = cross_validate(make_pipeline(model), X_train, y_train, cv=cv,
                           scoring=["roc_auc", "average_precision"])
        comparison.append({"model": name,
                           "cv_auc": float(s["test_roc_auc"].mean()),
                           "cv_auc_std": float(s["test_roc_auc"].std()),
                           "cv_pr_auc": float(s["test_average_precision"].mean())})
        print(f"  {name:22s} AUC {comparison[-1]['cv_auc']:.4f}")

    print("Tuning hyperparameters")
    searches = {}
    for row in comparison:
        model, space = MODELS[row["model"]]
        search = RandomizedSearchCV(make_pipeline(model), space, n_iter=20, cv=cv,
                                    scoring="roc_auc", random_state=SEED, n_jobs=-1)
        search.fit(X_train, y_train)
        searches[row["model"]] = search
        row["tuned_auc"] = float(search.best_score_)
        print(f"  {row['model']:22s} AUC {search.best_score_:.4f}")

    best_name = max(searches, key=lambda n: searches[n].best_score_)
    best = searches[best_name].best_estimator_

    # Imbalance is handled by moving the decision threshold (chosen on training
    # data only), which keeps the predicted probabilities realistic.
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, oof)
    f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    threshold = float(thr[np.argmax(f1)])

    proba = best.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_test, proba)
    test = {"auc": roc_auc_score(y_test, proba),
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "f1": f1_score(y_test, pred),
            "confusion": confusion_matrix(y_test, pred).tolist()}
    print(f"Best: {best_name}, threshold {threshold:.3f}")
    print({k: v if k == "confusion" else round(v, 3) for k, v in test.items()})

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC = {test['auc']:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend()
    plt.tight_layout(); plt.savefig(ROOT / "reports/figures/roc_curve.png", dpi=120); plt.close()

    print("Computing SHAP values")
    background = raw_train.sample(200, random_state=SEED)
    explainer = ChurnExplainer(best, background)
    importance = np.abs(explainer.values(raw_test.sample(500, random_state=SEED))).mean(axis=0)
    ranked = sorted(zip(explainer.names, importance.tolist()), key=lambda p: -p[1])
    names, vals = zip(*ranked[:12])
    plt.figure(figsize=(7, 4.5))
    plt.barh(names[::-1], vals[::-1])
    plt.xlabel("Mean |SHAP value|")
    plt.tight_layout(); plt.savefig(ROOT / "reports/figures/shap_importance.png", dpi=120); plt.close()

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump({"pipeline": best, "threshold": threshold, "background": background,
                 "model_name": best_name}, ROOT / "models" / "churn.joblib")
    (ROOT / "reports" / "metrics.json").write_text(json.dumps({
        "best_model": best_name, "threshold": threshold,
        "best_params": {k.replace("model__", ""): getattr(v, "item", lambda: v)()
                        for k, v in searches[best_name].best_params_.items()},
        "comparison": comparison, "test": test,
        "importance": [{"feature": n, "value": v} for n, v in ranked[:12]],
    }, indent=2))


if __name__ == "__main__":
    main()
