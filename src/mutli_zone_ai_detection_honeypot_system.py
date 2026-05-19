
"""
Multi-Zone AI Detection Honeypot System
Combined MZAIR Detection Framework

This script merges leakage-controlled AI detection, baseline/ablation analysis,
detection-method comparison, single-zone vs multi-zone honeypot placement
comparison, and response/recovery evaluation into one reproducible pipeline.

Run:
    python mutli_zone_ai_detection_honeypot_system.py
"""

import os
import json
import zipfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "FInal_Dataset-MZAIR-Trace-Session-Augmented.csv"
FALLBACK_DATASET_PATH = BASE_DIR / "data" / "FInal_Dataset-MZAIR-Trace.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.25

OUTPUT_ZIP = "Combined_MZAIR_Detection_framework.zip"


ZONE_PRIORITY = {"user": 1, "shared": 2, "sensitive": 3, "backup": 4}
HIGH_RISK_OPERATIONS = ["write", "delete", "rename", "execute"]
HIGH_PRIORITY_ZONES = ["sensitive", "backup"]

# Light color theme. Text remains black.
COLORS = {
    "blue": "#A7C7E7",
    "orange": "#FFD8A8",
    "green": "#B7E4C7",
    "purple": "#D8BFD8",
    "red": "#F4B6C2",
    "gray": "#D9D9D9",
    "teal": "#BDEDE0",
    "yellow": "#FFF3B0",
    "black": "#000000",
    "grid": "#B8B8B8",
}

GENERATED_FILES = []


def remember_file(path):
    path = Path(path)
    if path.name not in GENERATED_FILES:
        GENERATED_FILES.append(path.name)
    return path


def set_light_plot_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "axes.titlecolor": "black",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })


# ----------------------------------------------------------------------
# Data loading and preparation
# ----------------------------------------------------------------------
def load_dataset():
    dataset_path = Path(DATASET_PATH)
    if not dataset_path.exists() and Path(FALLBACK_DATASET_PATH).exists():
        dataset_path = Path(FALLBACK_DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(dataset_path)

    for col in ["zone", "file_operation", "file_ext", "response_action", "operation_result", "risk_level", "scenario_class"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.lower().str.strip()

    if "file_ext" not in df.columns:
        df["file_ext"] = (
            df["honeyfile_path"].astype(str)
            .str.extract(r"(\.[A-Za-z0-9]+)$", expand=False)
            .fillna("unknown")
            .str.lower()
        )

    numeric_candidates = [
        "tier", "encryption_speed", "entropy_change", "bytes_read", "bytes_written",
        "rename_count", "delete_flag", "execute_flag", "zones_affected_count",
        "moving_to_higher_zone", "t_alert_ms", "t_contain_ms", "t_recover_ms", "t_first_trigger_ms",
        "file_loss_pct", "recovery_pct", "response_level", "files_encrypted", "files_saved",
        "files_recovered", "honeypot_present", "first_honeypot_trigger", "session_relative_ms"
    ]
    for col in numeric_candidates:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    return df


def get_feature_columns(df):
    numeric_cols = [
        "tier", "encryption_speed", "entropy_change", "bytes_read", "bytes_written",
        "rename_count", "delete_flag", "execute_flag", "zones_affected_count",
        "moving_to_higher_zone"
    ]
    categorical_cols = ["zone", "file_operation", "file_ext"]

    numeric_cols = [c for c in numeric_cols if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]
    return numeric_cols, categorical_cols


def split_dataset(df, numeric_cols, categorical_cols):
    X = df[numeric_cols + categorical_cols].copy()
    y = df["label"].astype(int)
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def make_preprocessor(numeric_cols, categorical_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])


# ----------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------
def classification_row(name, y_true, pred, score=None):
    if score is None:
        score = pred
    return {
        "Method": name,
        "Accuracy": round(accuracy_score(y_true, pred), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "Recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "F1": round(f1_score(y_true, pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, score), 4),
    }


# ----------------------------------------------------------------------
# Dataset summary
# ----------------------------------------------------------------------
def dataset_summary(df):
    rows = [
        {"Metric": "Records", "Value": len(df)},
        {"Metric": "Columns", "Value": df.shape[1]},
        {"Metric": "Missing values", "Value": int(df.isna().sum().sum())},
        {"Metric": "Duplicate records", "Value": int(df.duplicated().sum())},
        {"Metric": "Benign records", "Value": int((df["label"] == 0).sum())},
        {"Metric": "Ransomware-like records", "Value": int((df["label"] == 1).sum())},
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(remember_file("dataset_summary_results.csv"), index=False)

    zone_counts = df["zone"].value_counts().rename_axis("Zone").reset_index(name="Events")
    zone_counts.to_csv(remember_file("zone_distribution_results.csv"), index=False)

    operation_counts = df["file_operation"].value_counts().rename_axis("File Operation").reset_index(name="Events")
    operation_counts.to_csv(remember_file("file_operation_distribution_results.csv"), index=False)
    return summary, zone_counts, operation_counts


# ----------------------------------------------------------------------
# Detection models
# ----------------------------------------------------------------------
def evaluate_detection_models(X_train, X_test, y_train, y_test, numeric_cols, categorical_cols):
    preprocessor = make_preprocessor(numeric_cols, categorical_cols)
    models = {
        "MZAIR RF": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=RANDOM_STATE,
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    }

    rows = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        row = classification_row(name, y_test, pred, prob)
        row["Model"] = row.pop("Method")
        rows.append(row)
        fitted[name] = {"pipeline": pipe, "pred": pred, "prob": prob}

    results = pd.DataFrame(rows)[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]]
    results.to_csv(remember_file("leakage_controlled_detection_results.csv"), index=False)
    return results, fitted


# ----------------------------------------------------------------------
# Baseline and ablation analysis
# ----------------------------------------------------------------------
def baseline_and_ablation(df, X_train, X_test, y_train, y_test, numeric_cols, categorical_cols, test_index, train_index):
    rows = []

    majority_pred = np.full(len(y_test), y_train.mode()[0])
    row = classification_row("Majority-class baseline", y_test, majority_pred)
    rows.append(row)

    train_entropy = df.loc[train_index, "entropy_change"]
    best_thr, best_f1 = None, -1
    for thr in np.linspace(train_entropy.min(), train_entropy.max(), 101):
        pred_train = (train_entropy >= thr).astype(int)
        f1 = f1_score(y_train, pred_train, zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1

    test_entropy = df.loc[test_index, "entropy_change"]
    entropy_pred = (test_entropy >= best_thr).astype(int)
    rows.append(classification_row("Entropy-only threshold", y_test, entropy_pred, test_entropy))

    operation_pred = df.loc[test_index, "file_operation"].isin(HIGH_RISK_OPERATIONS).astype(int)
    rows.append(classification_row("Operation-only rule", y_test, operation_pred))

    zone_pred = df.loc[test_index, "zone"].isin(HIGH_PRIORITY_ZONES).astype(int)
    rows.append(classification_row("Zone-only rule", y_test, zone_pred))

    # Ablation: full feature set
    preprocessor_full = make_preprocessor(numeric_cols, categorical_cols)
    full_model = Pipeline([
        ("preprocess", preprocessor_full),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=8, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    full_model.fit(X_train, y_train)
    pred = full_model.predict(X_test)
    prob = full_model.predict_proba(X_test)[:, 1]
    rows.append(classification_row("Full leakage-controlled set", y_test, pred, prob))

    # Ablation: zone + operation
    zone_operation_cols = [c for c in ["zone", "file_operation"] if c in df.columns]
    X_zo = df[zone_operation_cols]
    X_zo_train = X_zo.loc[train_index]
    X_zo_test = X_zo.loc[test_index]
    zo_preprocessor = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), zone_operation_cols)])
    zo_model = Pipeline([
        ("preprocess", zo_preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    zo_model.fit(X_zo_train, y_train)
    pred = zo_model.predict(X_zo_test)
    prob = zo_model.predict_proba(X_zo_test)[:, 1]
    rows.append(classification_row("Only zone + operation", y_test, pred, prob))

    # Ablation: numeric behavior only
    numeric_behavior_cols = [
        c for c in numeric_cols
        if c not in ["tier", "zones_affected_count", "moving_to_higher_zone"]
    ]
    X_num = df[numeric_behavior_cols]
    X_num_train = X_num.loc[train_index]
    X_num_test = X_num.loc[test_index]
    num_model = Pipeline([
        ("scale", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    num_model.fit(X_num_train, y_train)
    pred = num_model.predict(X_num_test)
    prob = num_model.predict_proba(X_num_test)[:, 1]
    rows.append(classification_row("Only numeric behavior", y_test, pred, prob))

    results = pd.DataFrame(rows)
    results.to_csv(remember_file("baseline_ablation_results.csv"), index=False)
    return results


# ----------------------------------------------------------------------
# Detection method comparison
# ----------------------------------------------------------------------
def detection_method_comparison(df, y_test, rf_pred, rf_prob, test_index):
    rows = []

    train_index = df.index.difference(test_index)
    y_train = df.loc[train_index, "label"].astype(int)

    train_entropy = df.loc[train_index, "entropy_change"]
    best_thr, best_f1 = None, -1
    for thr in np.linspace(train_entropy.min(), train_entropy.max(), 101):
        pred_train = (train_entropy >= thr).astype(int)
        f1 = f1_score(y_train, pred_train, zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1

    y_true = y_test
    test_entropy = df.loc[test_index, "entropy_change"]
    entropy_pred = (test_entropy >= best_thr).astype(int)
    rows.append(classification_row("Entropy-only threshold", y_true, entropy_pred, test_entropy))

    operation_pred = df.loc[test_index, "file_operation"].isin(HIGH_RISK_OPERATIONS).astype(int)
    rows.append(classification_row("Operation-only rule", y_true, operation_pred))

    zone_pred = df.loc[test_index, "zone"].isin(HIGH_PRIORITY_ZONES).astype(int)
    rows.append(classification_row("Zone-only rule", y_true, zone_pred))

    hp_trigger_pred = df.loc[test_index, "first_honeypot_trigger"].astype(int)
    rows.append(classification_row("Honeypot-trigger only", y_true, hp_trigger_pred))

    rows.append(classification_row("AI-based RF", y_true, rf_pred, rf_prob))

    high_op_high_zone = (
        df.loc[test_index, "file_operation"].isin(HIGH_RISK_OPERATIONS)
        & df.loc[test_index, "zone"].isin(HIGH_PRIORITY_ZONES)
    ).astype(int)
    combined_pred = ((rf_pred == 1) | (hp_trigger_pred == 1) | (high_op_high_zone == 1)).astype(int)
    rows.append(classification_row("Combined MZAIR Detection", y_true, combined_pred, rf_prob))

    results = pd.DataFrame(rows)
    results = results.rename(columns={"Method": "Detection Method"})
    results.to_csv(remember_file("detection_method_comparison_results.csv"), index=False)

    attack_df = df[df["label"] == 1].copy()
    timing = pd.DataFrame([{
        "Detection Type": "Combined MZAIR Detection",
        "Avg T_first (s)": round(attack_df["t_first_trigger_ms"].mean() / 1000, 3),
        "Avg T_alert (s)": round(attack_df["t_alert_ms"].mean() / 1000, 3),
        "Avg T_contain (s)": round(attack_df["t_contain_ms"].mean() / 1000, 3),
    }])
    timing.to_csv(remember_file("detection_method_timing_summary.csv"), index=False)
    return results, timing


# ----------------------------------------------------------------------
# Honeypot placement comparison
# ----------------------------------------------------------------------
def honeypot_placement_comparison(df):
    attack_df = df[df["label"] == 1].copy()
    session_count = attack_df["attack_session_id"].nunique()
    policies = {
        "Single-zone user": ["user"],
        "Single-zone shared": ["shared"],
        "Single-zone sensitive": ["sensitive"],
        "Single-zone backup": ["backup"],
        "Multi-zone MZAIR": ["user", "shared", "sensitive", "backup"],
    }

    rows = []
    for policy, zones in policies.items():
        session_rows = []
        for sid, group in attack_df.groupby("attack_session_id"):
            matched = group[group["zone"].isin(zones)].sort_values("session_relative_ms")
            if not matched.empty:
                first = matched.iloc[0]
                t_first = first["session_relative_ms"] / 1000
                t_alert_from_start = t_first + (first["t_alert_ms"] / 1000)
                t_contain_from_start = t_alert_from_start + (first["t_contain_ms"] / 1000)
                session_rows.append({
                    "attack_session_id": sid,
                    "T_first (s)": t_first,
                    "T_alert (s)": t_alert_from_start,
                    "T_contain (s)": t_contain_from_start,
                })

        session_df = pd.DataFrame(session_rows)
        rows.append({
            "Placement": policy,
            "Zones Covered": len(zones),
            "Detected Sessions": len(session_df),
            "Coverage (%)": round((len(session_df) / session_count) * 100, 1) if session_count else 0,
            "T_first (s)": round(session_df["T_first (s)"].mean(), 3),
            "T_alert (s)": round(session_df["T_alert (s)"].mean(), 3),
            "T_contain (s)": round(session_df["T_contain (s)"].mean(), 3),
        })

    results = pd.DataFrame(rows)
    results.to_csv(remember_file("honeypot_placement_time_comparison_results.csv"), index=False)

    single_avg = results[results["Placement"].str.startswith("Single-zone")]
    mzair = results[results["Placement"] == "Multi-zone MZAIR"].iloc[0]
    reduction_rows = []
    for metric in ["T_first (s)", "T_alert (s)", "T_contain (s)"]:
        single_mean = single_avg[metric].mean()
        mzair_value = mzair[metric]
        reduction_rows.append({
            "Metric": metric,
            "Single-zone average (s)": round(single_mean, 3),
            "Multi-zone MZAIR (s)": round(mzair_value, 3),
            "Reduction (%)": round(((single_mean - mzair_value) / single_mean) * 100, 3),
        })
    reduction = pd.DataFrame(reduction_rows)
    reduction.to_csv(remember_file("honeypot_placement_time_reduction_summary.csv"), index=False)
    return results, reduction


# ----------------------------------------------------------------------
# Response, recovery, and priority protection
# ----------------------------------------------------------------------
def response_recovery_results(df):
    rows = []

    for scenario, group in df.groupby("scenario_class"):
        rows.append({
            "Scenario": scenario.title(),

            # Time metrics
            "T_alert (s)": round(group["t_alert_ms"].mean() / 1000, 2),
            "T_contain (s)": round(group["t_contain_ms"].mean() / 1000, 2),
            "T_recover (s)": round(group["t_recover_ms"].mean() / 1000, 2),

            # Loss and recovery metrics
            "Loss (%)": round(group["file_loss_pct"].mean(), 2),
            "Recovery (%)": round(group["recovery_pct"].mean(), 2),

            # File-level attack impact
            "Files Encrypted": round(group["files_encrypted"].mean(), 2),
            "Files Recovered": round(group["files_recovered"].mean(), 2),
            "Files Saved": round(group["files_saved"].mean(), 2),

            # Priority, containment, and cross-zone movement
            "Avg Response Level": round(group["response_level"].mean(), 2),
            "Zones Affected": round(group["zones_affected_count"].mean(), 2),
            "Spread to Higher Zone (%)": round(group["moving_to_higher_zone"].mean() * 100, 2),

            # Text-based details for result interpretation
            "Actions": ", ".join(sorted(group["response_action"].dropna().unique())),
            "Containment Status": ", ".join(sorted(group["containment_status"].dropna().unique())),
            "Recovery Status": ", ".join(map(str, sorted(group["recovery_status"].dropna().unique()))),
        })

    results = pd.DataFrame(rows)

    order = ["Low-Risk", "Moderate-Risk", "High-Risk"]
    results["_order"] = results["Scenario"].apply(lambda x: order.index(x) if x in order else 99)
    results = results.sort_values("_order").drop(columns="_order")

    results.to_csv(remember_file("response_recovery_results_full.csv"), index=False)

    # Priority protection summary: kept so existing main() and summary JSON do not break
    high_tier_attack = df[(df["label"] == 1) & (df["tier"].isin([3, 4]))]
    protected = high_tier_attack[high_tier_attack["response_level"].isin([4, 5])]
    pps = round((len(protected) / len(high_tier_attack)) * 100, 2) if len(high_tier_attack) else 0

    priority = pd.DataFrame([{
        "High-tier ransomware-like events": len(high_tier_attack),
        "Strongly protected high-tier events": len(protected),
        "Priority Protection Score (%)": pps,
    }])
    priority.to_csv(remember_file("priority_protection_results.csv"), index=False)

    return results, priority


# ----------------------------------------------------------------------
# Visualizations
# ----------------------------------------------------------------------
def save_figure(fig, png_name, pdf_name):
    fig.savefig(remember_file(png_name), dpi=300, bbox_inches="tight")
    fig.savefig(remember_file(pdf_name), bbox_inches="tight")
    plt.close(fig)


def plot_dataset_summary(zone_counts, operation_counts):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].bar(zone_counts["Zone"], zone_counts["Events"], color=[COLORS["blue"], COLORS["green"], COLORS["purple"], COLORS["yellow"]])
    axes[0].set_title("Zone Distribution")
    axes[0].set_ylabel("Events")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[1].bar(operation_counts["File Operation"], operation_counts["Events"], color=COLORS["orange"])
    axes[1].set_title("File Operation Distribution")
    axes[1].set_ylabel("Events")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    for ax in axes:
        ax.set_axisbelow(True)
        for tick in ax.get_xticklabels() + ax.get_yticklabels():
            tick.set_color("black")

    plt.tight_layout()
    save_figure(fig, "fig_dataset_summary.png", "fig_dataset_summary.pdf")


def plot_model_performance(results):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    results.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
        kind="bar",
        ax=ax,
        color=[COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["purple"], COLORS["teal"]],
        width=0.72,
    )
    ax.set_title("Leakage-Controlled Model Performance")
    ax.set_ylabel("Score")
    ax.set_ylim(0.94, 1.01)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_figure(fig, "fig_model_performance.png", "fig_model_performance.pdf")


def plot_detection_method_comparison(results):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.65, 1]})

    ax = axes[0]
    results.set_index("Detection Method")[["F1", "ROC-AUC"]].plot(
        kind="bar",
        ax=ax,
        color=[COLORS["blue"], COLORS["orange"]],
        width=0.72,
    )
    ax.set_title("Detection Method Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_color("black")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")

    for container in ax.containers:
        for bar in container:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.015, f"{height:.2f}", ha="center", va="bottom", fontsize=7, color="black")

    ax2 = axes[1]
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    operation = results[results["Detection Method"] == "Operation-only rule"].iloc[0]
    rf = results[results["Detection Method"] == "AI-based RF"].iloc[0]
    combined = results[results["Detection Method"] == "Combined MZAIR Detection"].iloc[0]
    summary_plot = pd.DataFrame({
        "Metric": metrics,
        "Operation-only": [operation[m] for m in metrics],
        "AI-based RF": [rf[m] for m in metrics],
        "Combined MZAIR": [combined[m] for m in metrics],
    }).set_index("Metric")
    summary_plot.plot(kind="barh", ax=ax2, color=[COLORS["gray"], COLORS["blue"], COLORS["green"]], width=0.72)
    ax2.set_title("Strongest Methods")
    ax2.set_xlabel("Score")
    ax2.set_xlim(0, 1.08)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right")

    fig.text(0.5, -0.02, "Higher score is better. Combined MZAIR Detection uses leakage-controlled AI with honeypot and zone-aware rules.", ha="center", fontsize=9, color="black")
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "fig_detection_method_comparison.png", "fig_detection_method_comparison.pdf")


def plot_honeypot_placement(results, reduction):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.05, 1]})

    ax = axes[0]
    x = np.arange(len(results))
    width = 0.24
    bars1 = ax.bar(x - width, results["T_first (s)"], width, label="$T_{first}$", color=COLORS["blue"])
    bars2 = ax.bar(x, results["T_alert (s)"], width, label="$T_{alert}$", color=COLORS["orange"])
    bars3 = ax.bar(x + width, results["T_contain (s)"], width, label="$T_{contain}$", color=COLORS["green"])

    ax.axvspan(3.55, 4.45, color=COLORS["teal"], alpha=0.45, zorder=0)
    ax.set_title("Honeypot Placement Time Comparison")
    ax.set_ylabel("Time from attack start (seconds)")
    ax.set_xticks(x)
    ax.set_xticklabels(results["Placement"], rotation=20, ha="right")
    ax.set_ylim(0, max(results["T_contain (s)"].max() + 0.8, 6.8))
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, height + 0.07, f"{height:.2f}", ha="center", va="bottom", fontsize=7, color="black")

    ax2 = axes[1]
    metric_labels = ["T_first", "T_alert", "T_contain"]
    values = reduction["Reduction (%)"].values
    y = np.arange(len(metric_labels))
    bars = ax2.barh(y, values, color=[COLORS["blue"], COLORS["orange"], COLORS["green"]])
    ax2.set_yticks(y)
    ax2.set_yticklabels(metric_labels)
    ax2.set_xlabel("Reduction vs. single-zone average (%)")
    ax2.set_title("Multi-zone Improvement")
    ax2.set_xlim(0, max(values) + 18)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax2.set_axisbelow(True)
    for i, bar in enumerate(bars):
        ax2.text(values[i] + 1.5, bar.get_y() + bar.get_height()/2, f"{values[i]:.1f}%", va="center", fontsize=9, color="black")

    fig.text(0.5, -0.02, "Lower time is better. Multi-zone MZAIR can trigger from the first touched protected zone.", ha="center", fontsize=9, color="black")
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "fig_honeypot_placement_time_comparison.png", "fig_honeypot_placement_time_comparison.pdf")


def plot_response_recovery(results):
    set_light_plot_style()

    plot_df = results.copy()

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    x = np.arange(len(plot_df))
    width = 0.35

    # --------------------------------------------------
    # 1. File Loss vs Recovery
    # --------------------------------------------------
    axes[0, 0].bar(x - width / 2, plot_df["Loss (%)"], width, label="Loss", color=COLORS["red"])
    axes[0, 0].bar(x + width / 2, plot_df["Recovery (%)"], width, label="Recovery", color=COLORS["green"])
    axes[0, 0].set_title("File Loss vs Recovery")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 0].set_ylabel("Percentage")
    axes[0, 0].legend()
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    # --------------------------------------------------
    # 2. Detection, Containment, and Recovery Time
    # --------------------------------------------------
    axes[0, 1].bar(x - width, plot_df["T_alert (s)"], width, label="Alert", color=COLORS["orange"])
    axes[0, 1].bar(x, plot_df["T_contain (s)"], width, label="Contain", color=COLORS["blue"])
    axes[0, 1].bar(x + width, plot_df["T_recover (s)"], width, label="Recover", color=COLORS["purple"])
    axes[0, 1].set_title("Alert, Containment, and Recovery Time")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 1].set_ylabel("Seconds")
    axes[0, 1].legend()
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    # --------------------------------------------------
    # 3. Encrypted vs Recovered Files
    # --------------------------------------------------
    axes[0, 2].bar(x - width / 2, plot_df["Files Encrypted"], width, label="Encrypted", color=COLORS["yellow"])
    axes[0, 2].bar(x + width / 2, plot_df["Files Recovered"], width, label="Recovered", color=COLORS["teal"])
    axes[0, 2].set_title("Encrypted vs Recovered Files")
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 2].set_ylabel("Average Number of Files")
    axes[0, 2].legend()
    axes[0, 2].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    # --------------------------------------------------
    # 4. Cross-Zone Containment
    # --------------------------------------------------
    axes[1, 0].bar(x - width / 2, plot_df["Zones Affected"], width, label="Zones Affected", color=COLORS["gray"])
    axes[1, 0].bar(x + width / 2, plot_df["Spread to Higher Zone (%)"], width, label="Spread to Higher Zone (%)", color=COLORS["orange"])
    axes[1, 0].set_title("Cross-Zone Attack Containment")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[1, 0].set_ylabel("Zones / Percentage")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    # --------------------------------------------------
    # 5. Priority Response Level
    # --------------------------------------------------
    axes[1, 1].bar(plot_df["Scenario"], plot_df["Avg Response Level"], color=COLORS["blue"])
    axes[1, 1].set_title("Average Priority Response Level")
    axes[1, 1].set_ylabel("Response Level")
    axes[1, 1].set_ylim(0, max(5, plot_df["Avg Response Level"].max() + 0.5))
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    # --------------------------------------------------
    # 6. Priority-Based Actions and Status Details
    # --------------------------------------------------
    axes[1, 2].axis("off")
    action_text = "Priority-Based Actions by Scenario\
\
"

    for _, row in plot_df.iterrows():
        action_text += f"{row['Scenario']}:\
"
        action_text += f"Actions: {row['Actions']}\
"
        action_text += f"Containment: {row['Containment Status']}\
"
        action_text += f"Recovery Status: {row['Recovery Status']}\
\
"

    axes[1, 2].text(
        0,
        1,
        action_text,
        fontsize=9,
        va="top",
        ha="left",
        color="black",
        wrap=True,
    )

    for ax_row in axes:
        for ax in ax_row:
            ax.set_axisbelow(True)

    fig.suptitle(
        "Scenario-Based Ransomware Detection, Priority Response, Containment, and Recovery",
        fontsize=13,
        color="black",
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "fig_response_recovery_full.png", "fig_response_recovery_full.pdf")


def plot_confusion_and_roc(y_test, pred, prob):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=["Benign", "Ransomware-like"])
    disp.plot(ax=ax, values_format="d", colorbar=False, cmap="Blues")
    ax.set_title("MZAIR RF Confusion Matrix")
    plt.tight_layout()
    save_figure(fig, "fig_confusion_matrix.png", "fig_confusion_matrix.pdf")

    fig, ax = plt.subplots(figsize=(4.8, 4))
    RocCurveDisplay.from_predictions(y_test, prob, ax=ax, color="#4C78A8")
    ax.set_title("MZAIR RF ROC Curve")
    ax.grid(linestyle="--", alpha=0.35, color=COLORS["grid"])
    plt.tight_layout()
    save_figure(fig, "fig_roc_curve.png", "fig_roc_curve.pdf")


# ----------------------------------------------------------------------
# Final package
# ----------------------------------------------------------------------
def write_summary_json(summary_items):
    with open(remember_file("combined_mzair_results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary_items, f, indent=4)


def make_zip_package():
    package_files = []
    for name in GENERATED_FILES:
        if Path(name).exists():
            package_files.append(name)

    script_name = "mutli_zone_ai_detection_honeypot_system.py"
    if Path(script_name).exists() and script_name not in package_files:
        package_files.append(script_name)

    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in package_files:
            z.write(name, arcname=name)
    remember_file(OUTPUT_ZIP)


# ----------------------------------------------------------------------
# Main execution
# ----------------------------------------------------------------------
def main():
    set_light_plot_style()

    df = load_dataset()
    numeric_cols, categorical_cols = get_feature_columns(df)
    X_train, X_test, y_train, y_test = split_dataset(df, numeric_cols, categorical_cols)
    train_index = X_train.index
    test_index = X_test.index

    dataset_sum, zone_counts, operation_counts = dataset_summary(df)

    model_results, fitted = evaluate_detection_models(X_train, X_test, y_train, y_test, numeric_cols, categorical_cols)
    rf_pred = fitted["MZAIR RF"]["pred"]
    rf_prob = fitted["MZAIR RF"]["prob"]

    baseline_results = baseline_and_ablation(df, X_train, X_test, y_train, y_test, numeric_cols, categorical_cols, test_index, train_index)
    detection_method_results, detection_timing = detection_method_comparison(df, y_test, rf_pred, rf_prob, test_index)
    placement_results, placement_reduction = honeypot_placement_comparison(df)
    response_results, priority_results = response_recovery_results(df)

    plot_dataset_summary(zone_counts, operation_counts)
    plot_model_performance(model_results)
    plot_detection_method_comparison(detection_method_results)
    plot_honeypot_placement(placement_results, placement_reduction)
    plot_response_recovery(response_results)
    plot_confusion_and_roc(y_test, rf_pred, rf_prob)

    summary_items = {
        "dataset_records": int(len(df)),
        "dataset_columns": int(df.shape[1]),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_records": int(df.duplicated().sum()),
        "benign_records": int((df["label"] == 0).sum()),
        "ransomware_like_records": int((df["label"] == 1).sum()),
        "best_detection_methods": ["AI-based RF", "Combined MZAIR Detection"],
        "combined_mzair_f1": float(detection_method_results.loc[detection_method_results["Detection Method"] == "Combined MZAIR Detection", "F1"].iloc[0]),
        "multi_zone_first_trigger_seconds": float(placement_results.loc[placement_results["Placement"] == "Multi-zone MZAIR", "T_first (s)"].iloc[0]),
        "priority_protection_score_percent": float(priority_results["Priority Protection Score (%)"].iloc[0]),
    }
    write_summary_json(summary_items)
    make_zip_package()

    print("Combined MZAIR Detection framework completed.")
    print("Generated files:")
    for name in GENERATED_FILES:
        print(f"- {name}")


if __name__ == "__main__":
    main()
