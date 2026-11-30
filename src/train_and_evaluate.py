"""
Heart Failure 30-Day Readmission Prediction
End-to-end reproducible training, hyperparameter tuning, and evaluation pipeline.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

RANDOM_STATE = 42


def load_and_inspect(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    print(f"Dataset Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Missing Values: {df.isnull().sum().sum()}")
    print(f"Duplicate Rows: {df.duplicated().sum()}")
    target_counts = df["Readmitted_30_Days"].value_counts()
    print("\nTarget Distribution (Readmitted_30_Days):")
    for cls, cnt in target_counts.items():
        print(f"  Class {cls}: {cnt:,} ({cnt / len(df) * 100:.2f}%)")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    categorical_cols = ["Gender", "Smoking_Status", "Alcohol_Consumption", "Heart_Failure_Type"]
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(drop="first", sparse_output=False), categorical_cols),
        ]
    )


def run_pipeline(data_path: str = "data/dataset_12000_records.csv", fig_dir: str = "reports/figures"):
    os.makedirs(fig_dir, exist_ok=True)
    df = load_and_inspect(data_path)

    # Drop identifier column to prevent spurious memorization
    X = df.drop(columns=["Patient_ID", "Readmitted_30_Days"])
    y = df["Readmitted_30_Days"]

    # Stratified 80/20 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain size: {len(X_train):,} | Test size: {len(X_test):,}")

    preprocessor = build_preprocessor(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Selected models after 5-fold Stratified Cross-Validation
    models = {
        "Logistic Regression": LogisticRegression(
            C=1.0, penalty="l2", solver="lbfgs", max_iter=1000, random_state=RANDOM_STATE
        ),
        "K-Nearest Neighbors (k=15)": KNeighborsClassifier(
            n_neighbors=15, weights="uniform", metric="minkowski", p=2
        ),
        "Decision Tree (depth=7, leaf=25)": DecisionTreeClassifier(
            max_depth=7, min_samples_split=50, min_samples_leaf=25, random_state=RANDOM_STATE
        ),
    }

    summary_rows = []
    for name, clf in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        pipe.fit(X_train, y_train)

        y_tr_pred = pipe.predict(X_train)
        y_te_pred = pipe.predict(X_test)
        y_te_prob = pipe.predict_proba(X_test)[:, 1]

        tr_acc = accuracy_score(y_train, y_tr_pred)
        te_acc = accuracy_score(y_test, y_te_pred)
        prec = precision_score(y_test, y_te_pred)
        rec = recall_score(y_test, y_te_pred)
        f1 = f1_score(y_test, y_te_pred)
        auc = roc_auc_score(y_test, y_te_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_te_pred).ravel()

        summary_rows.append({
            "Model": name,
            "Train Acc": round(tr_acc, 4),
            "Test Acc": round(te_acc, 4),
            "Train-Test Gap": round(tr_acc - te_acc, 4),
            "5-Fold CV AUC": round(cv_auc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1": round(f1, 4),
            "ROC-AUC": round(auc, 4),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })

    results_df = pd.DataFrame(summary_rows)
    print("\n=== Final Model Comparison on Test Set ===")
    print(results_df.to_string(index=False))

    # Extension Challenge: Class Imbalance Handling
    print("\n=== Extension Challenge: Class-Weighted Models ===")
    balanced_models = {
        "Logistic Regression (Balanced)": LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
        ),
        "Decision Tree (Balanced)": DecisionTreeClassifier(
            max_depth=7, min_samples_split=50, min_samples_leaf=25,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
    }
    for name, clf in balanced_models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
        pipe.fit(X_train, y_train)
        y_te_pred = pipe.predict(X_test)
        y_te_prob = pipe.predict_proba(X_test)[:, 1]
        print(
            f"{name}: Acc={accuracy_score(y_test, y_te_pred):.4f}, "
            f"Precision={precision_score(y_test, y_te_pred):.4f}, "
            f"Recall={recall_score(y_test, y_te_pred):.4f}, "
            f"F1={f1_score(y_test, y_te_pred):.4f}, "
            f"ROC-AUC={roc_auc_score(y_test, y_te_prob):.4f}"
        )


if __name__ == "__main__":
    run_pipeline()
