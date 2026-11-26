"""Early Disease Prediction - EDA, cleaning, training, evaluation, SHAP.
Run:  python pipeline.py
Outputs: outputs/*.png, outputs/metrics.json, models/best_model.joblib
DISCLAIMER: educational project. Not for clinical diagnosis.
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
FEATURES = ["age", "bmi", "blood_pressure", "glucose", "cholesterol", "smoking"]
PLAUSIBLE = {  # clinically plausible ranges; values outside are treated as errors
    "age": (18, 100), "bmi": (12, 60), "blood_pressure": (60, 220),
    "glucose": (40, 400), "cholesterol": (80, 500),
}

# ---------------------------------------------------------------- load + clean
raw = pd.read_csv("data/dataset_extended.csv")
df = raw.copy()
n_bad = {}
for col, (lo, hi) in PLAUSIBLE.items():
    bad = ~df[col].between(lo, hi)
    n_bad[col] = int(bad.sum())
    df.loc[bad, col] = np.nan
rows_flagged = int(df[FEATURES].isna().any(axis=1).sum())
print("implausible values per column:", n_bad, "| rows flagged:", rows_flagged,
      f"({rows_flagged / len(df):.1%})")
assert df.patient_id.is_unique and set(df.label.unique()) == {0, 1}

# ---------------------------------------------------------------- EDA plots
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
raw.label.value_counts().sort_index().plot.bar(ax=ax[0], color=["#4C9F70", "#D1495B"])
ax[0].set_xticklabels(["No disease (0)", "Disease (1)"], rotation=0)
ax[0].set_title("Class distribution (5,000 rows)")
ax[1].bar(["Valid", "Flagged anomaly"], [len(df) - rows_flagged, rows_flagged], color=["#4C9F70", "#E0A100"])
ax[1].set_title("Data-quality check")
plt.tight_layout(); plt.savefig("outputs/eda1_class_and_quality.png", dpi=150); plt.close()

fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for a, c in zip(axes.ravel(), ["age", "bmi", "blood_pressure", "glucose", "cholesterol"]):
    sns.histplot(data=df, x=c, hue="label", kde=True, ax=a, palette=["#4C9F70", "#D1495B"], bins=30)
    a.set_title(f"{c} by label")
sns.countplot(data=df, x="smoking", hue="label", ax=axes[1, 2], palette=["#4C9F70", "#D1495B"])
axes[1, 2].set_title("smoking by label")
plt.tight_layout(); plt.savefig("outputs/eda2_distributions.png", dpi=150); plt.close()

plt.figure(figsize=(7, 5.5))
sns.heatmap(df[FEATURES + ["label"]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
plt.title("Correlation matrix"); plt.tight_layout()
plt.savefig("outputs/eda3_correlation.png", dpi=150); plt.close()

plt.figure(figsize=(8, 4.5))
sns.boxplot(data=raw[["blood_pressure", "glucose", "cholesterol"]].melt(), x="variable", y="value")
plt.title("Raw outliers (before cleaning)"); plt.tight_layout()
plt.savefig("outputs/eda4_outliers.png", dpi=150); plt.close()

# ---------------------------------------------------------------- split
X, y = df[FEATURES], df["label"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# class imbalance handling: class weights (data is ~50/50 but pipeline is imbalance-safe)
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
models = {
    "Logistic Regression": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                                     ("m", LogisticRegression(max_iter=1000, class_weight="balanced"))]),
    "Random Forest": Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                            class_weight="balanced", random_state=42))]),
    "XGBoost": Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("m", XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05,
                                             subsample=0.9, colsample_bytree=0.9, scale_pos_weight=spw,
                                             eval_metric="logloss", random_state=42))]),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
results, probs = {}, {}
for name, pipe in models.items():
    cv_auc = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    pipe.fit(X_tr, y_tr)
    pr = pipe.predict_proba(X_te)[:, 1]
    pd_ = (pr >= 0.5).astype(int)
    probs[name] = pr
    results[name] = dict(
        accuracy=accuracy_score(y_te, pd_), precision=precision_score(y_te, pd_),
        recall=recall_score(y_te, pd_), f1=f1_score(y_te, pd_), roc_auc=roc_auc_score(y_te, pr),
        cv_auc_mean=cv_auc.mean(), cv_auc_std=cv_auc.std())
    print(f"{name:20s}", {k: round(v, 3) for k, v in results[name].items()})

best = max(results, key=lambda k: results[k]["roc_auc"])
print("best model:", best)

# ---------------------------------------------------------------- result plots
plt.figure(figsize=(6.5, 5))
for name, pr in probs.items():
    fpr, tpr, _ = roc_curve(y_te, pr)
    plt.plot(fpr, tpr, label=f"{name} (AUC={results[name]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves (held-out test set)"); plt.legend(); plt.tight_layout()
plt.savefig("outputs/result1_roc.png", dpi=150); plt.close()

cm = confusion_matrix(y_te, (probs[best] >= 0.5).astype(int))
plt.figure(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No disease", "Disease"],
            yticklabels=["No disease", "Disease"])
plt.title(f"Confusion matrix - {best}"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("outputs/result2_confusion.png", dpi=150); plt.close()

# ---------------------------------------------------------------- SHAP (XGBoost)
xgb_pipe = models["XGBoost"]
Xt = pd.DataFrame(xgb_pipe.named_steps["imp"].transform(X_te), columns=FEATURES)
explainer = shap.TreeExplainer(xgb_pipe.named_steps["m"])
sv = explainer.shap_values(Xt)
plt.figure(); shap.summary_plot(sv, Xt, show=False); plt.tight_layout()
plt.savefig("outputs/shap1_summary.png", dpi=150, bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(sv, Xt, plot_type="bar", show=False); plt.tight_layout()
plt.savefig("outputs/shap2_importance.png", dpi=150, bbox_inches="tight"); plt.close()
shap_rank = dict(sorted(zip(FEATURES, np.abs(sv).mean(0).round(3).tolist()), key=lambda t: -t[1]))
print("mean |SHAP|:", shap_rank)

# ---------------------------------------------------------------- sanity check on teacher's 500 rows
orig = df.iloc[:500]
syn_only = df.iloc[500:]
chk = Pipeline([("imp", SimpleImputer(strategy="median")),
                ("m", RandomForestClassifier(300, min_samples_leaf=5, random_state=42))]).fit(
    syn_only[FEATURES], syn_only["label"])
auc_orig = roc_auc_score(orig["label"], chk.predict_proba(orig[FEATURES])[:, 1])
print("AUC on teacher's original 500 rows (trained on synthetic only):", round(auc_orig, 3))

# ---------------------------------------------------------------- save
joblib.dump({"model": models[best], "features": FEATURES, "name": best}, "models/best_model.joblib")
joblib.dump({"model": models["XGBoost"], "features": FEATURES, "name": "XGBoost"}, "models/xgboost_model.joblib")
json.dump(dict(n_rows=len(df), n_cols=raw.shape[1], anomaly_rows_flagged=rows_flagged,
               implausible_by_column=n_bad, best_model=best, results=results,
               shap_mean_abs=shap_rank, auc_on_original_500=auc_orig,
               class_balance=raw.label.value_counts(normalize=True).round(3).to_dict()),
          open("outputs/metrics.json", "w"), indent=2)
