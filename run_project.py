"""
TASK 2 - Wine Quality Prediction
End-to-end runnable pipeline.

Usage:
    python run_project.py
    python run_project.py --smoke-test
"""

from pathlib import Path
import argparse
import io
import zipfile
import urllib.request
import warnings
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"

import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.datasets import make_classification

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
LOCAL_DATA = ROOT / "data" / "WineQT-selected-columns.csv"
OUTPUT = ROOT / "outputs"
MODELS = ROOT / "models"
OUTPUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

UCI_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"

FEATURES = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide",
    "density", "pH", "sulphates", "alcohol"
]


def load_data():
    """Load the supplied CSV if valid; otherwise download official UCI data."""
    if LOCAL_DATA.exists():
        try:
            df = pd.read_csv(LOCAL_DATA)
            df = df.dropna(how="all")
            if "quality" in df.columns and len(df) > 20 and df["quality"].notna().any():
                print(f"Using local dataset: {LOCAL_DATA}")
                return df

            print("Local CSV is not usable: missing quality target and/or contains only empty rows.")
        except Exception as exc:
            print(f"Could not read local CSV: {exc}")

    print("Attempting to download the official UCI Wine Quality dataset...")
    try:
        raw = urllib.request.urlopen(UCI_URL, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            red = pd.read_csv(z.open("winequality-red.csv"), sep=";")
            white = pd.read_csv(z.open("winequality-white.csv"), sep=";")
        # Combine red and white wines and keep a source indicator for transparency.
        red["wine_type"] = "red"
        white["wine_type"] = "white"
        df = pd.concat([red, white], ignore_index=True)
        print(f"Downloaded UCI data: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as exc:
        raise RuntimeError(
            "No valid local dataset was found and the UCI download failed. "
            "Please place a valid Wine Quality CSV with a 'quality' column at "
            f"{LOCAL_DATA}, or run with --smoke-test. Original error: {exc}"
        )


def prepare(df):
    """Clean data, select numeric predictors and create a 3-class target."""
    df = df.copy()
    df = df.dropna(axis=0, how="all")

    # Normalize common column spellings.
    df.columns = [c.strip().lower().replace("_", " ") for c in df.columns]

    if "quality" not in df.columns:
        raise ValueError("Dataset must contain a 'quality' column.")

    # Keep only available physicochemical features.
    feature_cols = [c for c in FEATURES if c in df.columns]
    if len(feature_cols) < 10:
        raise ValueError(f"Expected at least 10 physicochemical features; found {len(feature_cols)}.")

    for col in feature_cols + ["quality"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=feature_cols + ["quality"]).copy()

    # 3-class feature engineering:
    # Low <=5, Medium =6, High >=7.
    df["quality_class"] = pd.cut(
        df["quality"],
        bins=[-np.inf, 5, 6, np.inf],
        labels=["Low", "Medium", "High"]
    )

    return df, feature_cols


def save_eda(df, feature_cols):
    """Create required EDA charts."""
    # Class distribution
    plt.figure(figsize=(8, 5))
    df["quality"].value_counts().sort_index().plot(kind="bar")
    plt.title("Wine Quality Score Distribution")
    plt.xlabel("Quality Score")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT / "01_quality_distribution.png", dpi=180)
    plt.close()

    # Distribution plots for all chemical features
    ncols = 3
    nrows = int(np.ceil(len(feature_cols) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 4 * nrows))
    axes = np.asarray(axes).reshape(-1)
    for ax, col in zip(axes, feature_cols):
        ax.hist(df[col].dropna(), bins=25, alpha=0.8)
        ax.set_title(col.title())
    for ax in axes[len(feature_cols):]:
        ax.remove()
    fig.suptitle("Distributions of Physicochemical Features", y=1.01)
    fig.tight_layout()
    fig.savefig(OUTPUT / "02_feature_distributions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Correlation heatmap
    plt.figure(figsize=(12, 9))
    corr = df[feature_cols + ["quality"]].corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT / "03_correlation_heatmap.png", dpi=180)
    plt.close()

    # 3-class distribution
    plt.figure(figsize=(8, 5))
    df["quality_class"].value_counts().reindex(["Low","Medium","High"]).plot(kind="bar")
    plt.title("Three-Class Wine Quality Distribution")
    plt.xlabel("Quality Class")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(OUTPUT / "04_three_class_distribution.png", dpi=180)
    plt.close()


def train_models(df, feature_cols):
    X = df[feature_cols]
    y = df["quality_class"]

    # Stratification preserves class ratios in train and test sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            random_state=42,
            class_weight="balanced_subsample",
            n_jobs=-1
        ),
        "SGD": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SGDClassifier(
                loss="log_loss",
                max_iter=3000,
                tol=1e-3,
                class_weight="balanced",
                random_state=42
            ))
        ]),
        "SVC": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                kernel="rbf",
                C=2.0,
                class_weight="balanced",
                random_state=42
            ))
        ])
    }

    results = []
    reports = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)
        macro_f1 = f1_score(y_test, pred, average="macro")

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Macro F1": macro_f1
        })

        report = classification_report(y_test, pred, digits=4)
        reports[name] = report
        print(f"\n{'='*70}\n{name}\n{'='*70}\n{report}")

        labels = ["Low", "Medium", "High"]
        cm = confusion_matrix(y_test, pred, labels=labels)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels)
        plt.title(f"{name} - Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(OUTPUT / f"confusion_matrix_{safe}.png", dpi=180)
        plt.close()

        joblib.dump(model, MODELS / f"{safe}.joblib")

    comparison = pd.DataFrame(results).sort_values(
        ["Accuracy", "Macro F1"], ascending=False
    )
    comparison.to_csv(OUTPUT / "model_comparison.csv", index=False)

    # Random Forest feature importance
    rf = models["Random Forest"]
    importance = pd.Series(
        rf.feature_importances_, index=feature_cols
    ).sort_values(ascending=True)

    plt.figure(figsize=(9, 6))
    importance.plot(kind="barh")
    plt.title("Random Forest Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(OUTPUT / "05_random_forest_feature_importance.png", dpi=180)
    plt.close()

    # Text report
    with open(OUTPUT / "classification_reports.txt", "w", encoding="utf-8") as f:
        for name, report in reports.items():
            f.write(f"{name}\n{'-'*len(name)}\n{report}\n\n")

    return comparison


def smoke_test():
    """Run the full pipeline on generated data to verify the code path."""
    X, y = make_classification(
        n_samples=1200,
        n_features=11,
        n_informative=8,
        n_redundant=1,
        n_classes=3,
        weights=[0.20, 0.60, 0.20],
        random_state=42
    )
    df = pd.DataFrame(X, columns=FEATURES)
    df["quality"] = pd.Series(y).map({0: 5, 1: 6, 2: 7})
    df["quality_class"] = pd.Series(y).map({0: "Low", 1: "Medium", 2: "High"})
    save_eda(df, FEATURES)
    comparison = train_models(df, FEATURES)
    print("\nSmoke test completed successfully.")
    print(comparison.to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run the complete pipeline on generated data.")
    args = parser.parse_args()

    if args.smoke_test:
        smoke_test()
        return

    df = load_data()
    print("\nDataset shape:", df.shape)
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nQuality class distribution:\n", df["quality"].value_counts().sort_index())

    df, feature_cols = prepare(df)

    print("\nSelected features:", feature_cols)
    print("\nThree-class distribution:")
    print(df["quality_class"].value_counts().reindex(["Low", "Medium", "High"]))

    save_eda(df, feature_cols)
    comparison = train_models(df, feature_cols)

    print("\nMODEL COMPARISON")
    print(comparison.to_string(index=False))

    best = comparison.iloc[0]
    print(
        f"\nRecommended model by test accuracy: {best['Model']} "
        f"(accuracy={best['Accuracy']:.4f}, macro-F1={best['Macro F1']:.4f})"
    )
    print(f"\nOutputs saved to: {OUTPUT}")
    print(f"Models saved to: {MODELS}")


if __name__ == "__main__":
    main()
