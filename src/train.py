"""Train, tune, evaluate and save Flipkart customer satisfaction classifiers."""
from __future__ import annotations
import argparse, json, os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
from preprocessing import load_data, build_features, clean_text

RANDOM_STATE = 42

def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    text_col = "customer_remarks" if "customer_remarks" in cat_cols else None
    if text_col:
        cat_cols.remove(text_col)
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    transformers = []
    if cat_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", cat_pipe, cat_cols))
    if num_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler(with_mean=False))
        ])
        transformers.append(("numeric", num_pipe, num_cols))
    if text_col:
        text_pipe = Pipeline([
            ("clean", FunctionTransformer(lambda s: np.asarray([clean_text(x) for x in np.asarray(s).ravel()]), validate=False)),
            ("tfidf", TfidfVectorizer(max_features=12000, ngram_range=(1,2), min_df=3, sublinear_tf=True))
        ])
        transformers.append(("text", text_pipe, text_col))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)

def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    result = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=sorted(np.unique(y_test))).tolist(),
        "classification_report": classification_report(y_test, pred, output_dict=True, zero_division=0)
    }
    if hasattr(model, "predict_proba"):
        try:
            result["roc_auc_ovr_macro"] = float(roc_auc_score(y_test, model.predict_proba(X_test),
                multi_class="ovr", average="macro", labels=model.classes_))
        except Exception:
            result["roc_auc_ovr_macro"] = None
    else:
        result["roc_auc_ovr_macro"] = None
    return result

def main(data_path="data/raw/Customer_support_data.csv", output_dir="models"):
    raw = load_data(data_path)
    X, y = build_features(raw)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    pre = make_preprocessor(X)
    candidates = {
        "Logistic Regression": Pipeline([
            ("preprocess", pre),
            ("model", LogisticRegression(max_iter=500, class_weight="balanced", solver="lbfgs", C=1.0))
        ]),
        "Random Forest": Pipeline([
            ("preprocess", pre),
            ("model", RandomForestClassifier(n_estimators=250, min_samples_leaf=2,
                max_features="sqrt", class_weight="balanced_subsample", n_jobs=-1,
                random_state=RANDOM_STATE))
        ])
    }
    results = []
    fitted = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        results.append(evaluate(name, pipe, X_test, y_test))

    # Tune the linear baseline with randomized search and stratified CV.
    tune_pipe = Pipeline([
        ("preprocess", make_preprocessor(X)),
        ("model", LogisticRegression(max_iter=600, class_weight="balanced", solver="lbfgs"))
    ])
    search = RandomizedSearchCV(
        tune_pipe,
        param_distributions={"model__C": loguniform(0.03, 8.0)},
        n_iter=5, scoring="f1_macro", cv=3, random_state=RANDOM_STATE,
        n_jobs=-1, verbose=1, refit=True
    )
    search.fit(X_train, y_train)
    tuned = search.best_estimator_
    tuned_result = evaluate("Tuned Logistic Regression", tuned, X_test, y_test)
    tuned_result["best_params"] = search.best_params_
    results.append(tuned_result)

    # Select by macro-F1, which gives each CSAT class equal importance.
    best = max([(r["macro_f1"], r["model"]) for r in results], key=lambda z:z[0])[1]
    best_model = tuned if best == "Tuned Logistic Regression" else fitted[best]
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out/"best_model.joblib")
    pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","classification_report","best_params")} for r in results]).to_csv(out/"model_comparison.csv", index=False)
    payload = {
        "target": "CSAT Score", "best_model": best, "best_params": search.best_params_,
        "class_labels": sorted(map(int, y.unique())), "test_size": 0.20,
        "random_state": RANDOM_STATE, "metrics": results,
        "note": "Metrics are generated from the supplied dataset when this script is run; they are not hard-coded."
    }
    (out/"metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","classification_report","best_params")} for r in results]).to_string(index=False))
    print(f"\nBest model: {best}\nSaved to {out/'best_model.joblib'}")
    return best_model, results

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/Customer_support_data.csv")
    parser.add_argument("--output", default="models")
    args=parser.parse_args()
    main(args.data,args.output)
