"""
Train heart disease risk models on the UCI Cleveland dataset and export them
for client-side inference on GitHub Pages.

Two models are trained:
  basic    - 7 features a person can self-report without any medical tests
  clinical - all 13 features, including stress-test and fluoroscopy results

Both are exported to docs/model.json as raw tree structures, so the browser can
run inference and compute explanations without a backend.

Usage:  python train_model.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "heart_disease_uci.csv"
OUT = ROOT / "docs" / "model.json"
SEED = 42

# Features a user can answer from memory or a routine checkup.
BASIC_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "exang"]

# Everything above plus results that require an ECG, stress test, or fluoroscopy.
CLINICAL_FEATURES = BASIC_FEATURES + ["restecg", "thalach", "oldpeak", "slope", "ca", "thal"]


def load_data():
    """Load UCI Cleveland data. '?' marks missing values; only 6 rows are affected."""
    df = pd.read_csv(DATA)
    n_raw = len(df)
    df = df.replace("?", np.nan).dropna().astype(float)
    print(f"Loaded {n_raw} rows, {len(df)} after dropping {n_raw - len(df)} with missing values.")

    # 'num' is severity 0-4; collapse to binary presence of heart disease.
    y = (df["num"] > 0).astype(int)
    print(f"Positive rate: {y.mean():.1%}\n")
    return df, y


def evaluate(model, X, y, name):
    """Held-out test metrics plus 10-fold CV. CV is the honest number on 297 rows."""
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    model.fit(X_tr, y_tr)
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)

    cv = cross_val_score(
        model,
        X,
        y,
        cv=StratifiedKFold(10, shuffle=True, random_state=SEED),
        scoring="roc_auc",
        n_jobs=-1,
    )
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()

    metrics = {
        "cv_auc": round(float(cv.mean()), 4),
        "cv_auc_std": round(float(cv.std()), 4),
        "test_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "test_accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "test_sensitivity": round(float(tp / (tp + fn)), 4),  # catches true cases
        "test_specificity": round(float(tn / (tn + fp)), 4),
        "brier": round(float(brier_score_loss(y_te, proba)), 4),  # calibration
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }

    print(f"[{name}]  {len(X.columns)} features")
    print(f"  CV AUC (10-fold) : {metrics['cv_auc']:.4f} +/- {metrics['cv_auc_std']:.3f}")
    print(f"  Test AUC         : {metrics['test_auc']:.4f}")
    print(f"  Test accuracy    : {metrics['test_accuracy']:.1%}")
    print(f"  Sensitivity      : {metrics['test_sensitivity']:.1%}  (of people with disease, % caught)")
    print(f"  Specificity      : {metrics['test_specificity']:.1%}")
    print(f"  Brier score      : {metrics['brier']:.4f}  (lower = better calibrated)\n")
    return metrics


def export_tree(tree):
    """
    Flatten one sklearn tree into arrays the browser can walk.

    Node probabilities are normalized class-1 proportions. The browser needs
    these at *every* node (not just leaves) to compute decision-path
    contributions, where each split's contribution is child_prob - parent_prob.
    """
    t = tree.tree_
    counts = t.value[:, 0, :]  # (n_nodes, 2) class counts
    totals = counts.sum(axis=1)
    prob = counts[:, 1] / np.where(totals == 0, 1, totals)

    # Thresholds and probabilities are exported at full float precision, never
    # rounded. Rounding a threshold can flip a `value <= threshold` test when a
    # patient sits right on the boundary, routing them down the wrong branch to a
    # different leaf entirely. That silently changes predictions (verified: it
    # moved two test rows by ~0.004). JSON round-trips float64 exactly, so the
    # browser reproduces sklearn bit-for-bit.
    return {
        "l": t.children_left.tolist(),      # -1 at leaves
        "r": t.children_right.tolist(),
        "f": t.feature.tolist(),            # -2 at leaves
        "t": [float(v) for v in t.threshold],
        "v": [float(p) for p in prob],
    }


def build(df, y, features, name):
    X = df[features]
    # min_samples_leaf=5 guards against overfitting on a 297-row dataset and
    # keeps the exported JSON small.
    model = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        random_state=SEED,
        n_jobs=-1,
    )
    metrics = evaluate(model, X, y, name)

    # Refit on all data for the shipped model: with 297 rows, every row counts.
    model.fit(X, y)

    importances = sorted(
        ({"feature": f, "importance": round(float(i), 4)}
         for f, i in zip(features, model.feature_importances_)),
        key=lambda d: -d["importance"],
    )
    print(f"  Top features: {', '.join(d['feature'] for d in importances[:5])}\n")

    return {
        "features": features,
        "trees": [export_tree(t) for t in model.estimators_],
        "metrics": metrics,
        "importances": importances,
        "baseline": round(float(y.mean()), 4),  # population positive rate
    }, model


def main():
    df, y = load_data()

    basic, basic_model = build(df, y, BASIC_FEATURES, "BASIC - no medical tests needed")
    clinical, clinical_model = build(df, y, CLINICAL_FEATURES, "CLINICAL - needs test results")

    bundle = {
        "basic": basic,
        "clinical": clinical,
        "dataset": {
            "name": "UCI Cleveland Heart Disease",
            "source": "https://archive.ics.uci.edu/dataset/45/heart+disease",
            "n_rows": int(len(df)),
            "collected": "1988",
        },
    }

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(bundle, separators=(",", ":")))
    size_kb = OUT.stat().st_size / 1024
    print(f"Wrote {OUT.relative_to(ROOT)}  ({size_kb:.0f} KB)")

    # Export every row as a test vector so verify_js.js can confirm the browser
    # matches sklearn. Full coverage matters here: the float32 branching bug only
    # fired on the handful of rows sitting exactly on a split threshold.
    fixtures = []
    for i in range(len(df)):
        row = df.iloc[i]
        fixtures.append({
            "inputs": {f: float(row[f]) for f in CLINICAL_FEATURES},
            "basic_proba": float(basic_model.predict_proba(df[BASIC_FEATURES].iloc[[i]])[0, 1]),
            "clinical_proba": float(clinical_model.predict_proba(df[CLINICAL_FEATURES].iloc[[i]])[0, 1]),
        })
    (ROOT / "tests" / "fixtures.json").parent.mkdir(exist_ok=True)
    (ROOT / "tests" / "fixtures.json").write_text(json.dumps(fixtures, indent=2))
    print(f"Wrote tests/fixtures.json  ({len(fixtures)} test vectors)")


if __name__ == "__main__":
    main()
