import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

RANDOM_SEED = 42
SPECIALTIES = [
    "General Medicine",
    "Cardiology",
    "Orthopedics",
    "Pulmonology",
    "Pediatrics",
    "Urgent Emergency Care",
]


def generate_synthetic_dataset(n_samples: int = 1200, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Generate a clean, reproducible synthetic clinical triage & visit dataset."""
    rng = np.random.default_rng(seed)

    age = rng.integers(5, 81, size=n_samples)
    severity = np.clip(np.round(rng.normal(5.3, 2.2, size=n_samples)), 1, 10).astype(int)
    duration_days = np.clip(rng.integers(1, 22, size=n_samples), 1, 21)
    chest_or_palp = rng.binomial(1, 0.18, size=n_samples)
    joint_or_back = rng.binomial(1, 0.20, size=n_samples)
    cough_or_breath = rng.binomial(1, 0.20, size=n_samples)
    fever_or_fatigue = rng.binomial(1, 0.35, size=n_samples)
    chronic_condition = rng.binomial(1, 0.28, size=n_samples)

    tiers = rng.choice(["Bronze", "Silver", "Gold", "Platinum"], size=n_samples, p=[0.20, 0.40, 0.30, 0.10])
    procedure_cost = np.round(rng.uniform(180.0, 2500.0, size=n_samples), 2)

    labels = []
    for i in range(n_samples):
        if severity[i] >= 9 or (chest_or_palp[i] == 1 and severity[i] >= 7):
            labels.append("Urgent Emergency Care")
        elif age[i] <= 14 and chest_or_palp[i] == 0:
            labels.append("Pediatrics")
        elif chest_or_palp[i] == 1 or (chronic_condition[i] == 1 and severity[i] >= 6 and joint_or_back[i] == 0):
            labels.append("Cardiology")
        elif joint_or_back[i] == 1 and cough_or_breath[i] == 0:
            labels.append("Orthopedics")
        elif cough_or_breath[i] == 1:
            labels.append("Pulmonology")
        else:
            labels.append("General Medicine")

    df = pd.DataFrame(
        {
            "age": age,
            "severity": severity,
            "duration_days": duration_days,
            "chest_or_palp": chest_or_palp,
            "joint_or_back": joint_or_back,
            "cough_or_breath": cough_or_breath,
            "fever_or_fatigue": fever_or_fatigue,
            "chronic_condition": chronic_condition,
            "insurance_tier": tiers,
            "procedure_cost": procedure_cost,
            "recommended_specialty": labels,
        }
    )
    return df


def main() -> None:
    df = generate_synthetic_dataset()
    df.to_csv("synthetic_hospital_data.csv", index=False)

    feature_cols = [
        "age",
        "severity",
        "duration_days",
        "chest_or_palp",
        "joint_or_back",
        "cough_or_breath",
        "fever_or_fatigue",
        "chronic_condition",
    ]
    X = df[feature_cols]
    y = df["recommended_specialty"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    # 1. Baseline Model: Logistic Regression
    baseline_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
        ]
    )
    baseline_model.fit(X_train, y_train)
    base_preds = baseline_model.predict(X_test)

    base_acc = accuracy_score(y_test, base_preds)
    base_prec = precision_score(y_test, base_preds, average="weighted", zero_division=0)
    base_rec = recall_score(y_test, base_preds, average="weighted", zero_division=0)
    base_f1 = f1_score(y_test, base_preds, average="weighted", zero_division=0)

    # 2. Tuned Model: Random Forest Classifier
    tuned_model = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
    )
    tuned_model.fit(X_train, y_train)
    tuned_preds = tuned_model.predict(X_test)

    tuned_acc = accuracy_score(y_test, tuned_preds)
    tuned_prec = precision_score(y_test, tuned_preds, average="weighted", zero_division=0)
    tuned_rec = recall_score(y_test, tuned_preds, average="weighted", zero_division=0)
    tuned_f1 = f1_score(y_test, tuned_preds, average="weighted", zero_division=0)

    print("=== MODEL EVALUATION COMPARISON ===")
    print(
        f"Baseline (Logistic Regression) -> Accuracy: {base_acc:.4f} | "
        f"Precision: {base_prec:.4f} | Recall: {base_rec:.4f} | F1: {base_f1:.4f}"
    )
    print(
        f"Tuned (Random Forest)          -> Accuracy: {tuned_acc:.4f} | "
        f"Precision: {tuned_prec:.4f} | Recall: {tuned_rec:.4f} | F1: {tuned_f1:.4f}"
    )
    print("\n--- Tuned Model Classification Report ---")
    print(classification_report(y_test, tuned_preds, zero_division=0))

    cm = confusion_matrix(y_test, tuned_preds, labels=SPECIALTIES)
    print("--- Tuned Model Confusion Matrix (rows=true, cols=predicted) ---")
    print(cm)

    # Save visual comparison + confusion matrix
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    metrics_df = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
            "Baseline (LogReg)": [base_acc, base_prec, base_rec, base_f1],
            "Tuned (RandomForest)": [tuned_acc, tuned_prec, tuned_rec, tuned_f1],
        }
    ).melt(id_vars="Metric", var_name="Model", value_name="Score")

    sns.barplot(data=metrics_df, x="Metric", y="Score", hue="Model", ax=axes[0], palette=["#64748B", "#0F766E"])
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Baseline vs. Tuned Model Metrics")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Teal" if "Teal" in plt.colormaps() else "Blues",
        xticklabels=SPECIALTIES,
        yticklabels=SPECIALTIES,
        ax=axes[1],
    )
    axes[1].set_title("Tuned Model Confusion Matrix")
    axes[1].set_xlabel("Predicted Specialty")
    axes[1].set_ylabel("Actual Specialty")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    plt.savefig("model_evaluation.png", dpi=180)
    plt.close()

    joblib.dump(
        {
            "model": tuned_model,
            "features": feature_cols,
            "baseline_metrics": {
                "accuracy": base_acc,
                "precision": base_prec,
                "recall": base_rec,
                "f1": base_f1,
            },
            "tuned_metrics": {
                "accuracy": tuned_acc,
                "precision": tuned_prec,
                "recall": tuned_rec,
                "f1": tuned_f1,
            },
        },
        "triage_model.joblib",
    )
    print("\nSaved synthetic_hospital_data.csv, model_evaluation.png, and triage_model.joblib successfully.")


if __name__ == "__main__":
    main()