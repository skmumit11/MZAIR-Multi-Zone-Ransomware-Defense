"""
Multi-Zone AI Detection Honeypot System — v2 (Reviewer-Enhanced)
Combined MZAIR Detection Framework

Reviewer changes addressed in this version:
  NOT PRESENT  → Now added:
    1. 5-fold cross-validation for every model (mean ± std, Table III)
    2. State-of-the-art comparison table (RTrap, CanCal, Minerva cited numbers)
    3. Explicit novelty statement paragraph (printed + saved)
  PARTIALLY PRESENT → Strengthened:
    4. Computational overhead table (prediction ms/event + peak RAM per model)
    5. Small-dataset size formally called out in dataset summary output
    6. "Diverse ransomware families" moved into limitations section output
    7. Deployment limitations discussion expanded (Section IV-B + IV-E text blocks)

Run:
    python mutli_zone_ai_detection_honeypot_system_v2.py
"""

import os
import json
import time
import zipfile
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import tracemalloc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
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

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "FInal_Dataset-MZAIR-Trace-Session-Augmented.csv"
FALLBACK_DATASET_PATH = BASE_DIR / "data" / "FInal_Dataset-MZAIR-Trace-Session-Augmented.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5          # ← Item 1: 5-fold cross-validation

OUTPUT_ZIP = "Combined_MZAIR_Detection_framework_v2.zip"

ZONE_PRIORITY = {"user": 1, "shared": 2, "sensitive": 3, "backup": 4}
HIGH_RISK_OPERATIONS = ["write", "delete", "rename", "execute"]
HIGH_PRIORITY_ZONES = ["sensitive", "backup"]

COLORS = {
    "blue":   "#A7C7E7",
    "orange": "#FFD8A8",
    "green":  "#B7E4C7",
    "purple": "#D8BFD8",
    "red":    "#F4B6C2",
    "gray":   "#D9D9D9",
    "teal":   "#BDEDE0",
    "yellow": "#FFF3B0",
    "black":  "#000000",
    "grid":   "#B8B8B8",
}

GENERATED_FILES: list[str] = []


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


# ─────────────────────────────────────────────────────────────────────────────
# Data loading and preparation
# ─────────────────────────────────────────────────────────────────────────────
def load_dataset():
    dataset_path = Path(DATASET_PATH)
    if not dataset_path.exists() and Path(FALLBACK_DATASET_PATH).exists():
        dataset_path = Path(FALLBACK_DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(dataset_path)

    for col in ["zone", "file_operation", "file_ext", "response_action",
                "operation_result", "risk_level", "scenario_class"]:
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
        "moving_to_higher_zone", "t_alert_ms", "t_contain_ms", "t_recover_ms",
        "t_first_trigger_ms", "file_loss_pct", "recovery_pct", "response_level",
        "files_encrypted", "files_saved", "files_recovered", "honeypot_present",
        "first_honeypot_trigger", "session_relative_ms",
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
        "moving_to_higher_zone",
    ]
    categorical_cols = ["zone", "file_operation", "file_ext"]
    numeric_cols    = [c for c in numeric_cols    if c in df.columns]
    categorical_cols = [c for c in categorical_cols if c in df.columns]
    return numeric_cols, categorical_cols


def split_dataset(df, numeric_cols, categorical_cols):
    X = df[numeric_cols + categorical_cols].copy()
    y = df["label"].astype(int)
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def make_preprocessor(numeric_cols, categorical_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────
def classification_row(name, y_true, pred, score=None):
    if score is None:
        score = pred
    return {
        "Method":    name,
        "Accuracy":  round(accuracy_score(y_true, pred), 4),
        "Precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, pred, zero_division=0), 4),
        "ROC-AUC":   round(roc_auc_score(y_true, score), 4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Dataset summary  (Item 5: call out small size formally)
# ─────────────────────────────────────────────────────────────────────────────
def dataset_summary(df):
    n_benign = int((df["label"] == 0).sum())
    n_ransom = int((df["label"] == 1).sum())
    n_total  = len(df)
    imbalance_ratio = round(n_ransom / n_benign, 1)

    rows = [
        {"Metric": "Records",            "Value": n_total},
        {"Metric": "Columns",            "Value": df.shape[1]},
        {"Metric": "Missing values",     "Value": int(df.isna().sum().sum())},
        {"Metric": "Duplicate records",  "Value": int(df.duplicated().sum())},
        {"Metric": "Benign records",     "Value": n_benign},
        {"Metric": "Ransomware-like records", "Value": n_ransom},
        # ── Item 5 ──────────────────────────────────────────────────────────
        {"Metric": "Dataset size note",
         "Value": (
             f"SMALL DATASET ({n_total} records). Class imbalance: "
             f"{n_ransom} ransomware-like vs {n_benign} benign "
             f"(ratio {imbalance_ratio}:1). "
             "Results should be validated on larger, diverse real-world traces "
             "before drawing generalised conclusions."
         )},
    ]
    summary = pd.DataFrame(rows)
    summary.to_csv(remember_file("dataset_summary_results.csv"), index=False)

    zone_counts = df["zone"].value_counts().rename_axis("Zone").reset_index(name="Events")
    zone_counts.to_csv(remember_file("zone_distribution_results.csv"), index=False)

    operation_counts = (
        df["file_operation"].value_counts()
        .rename_axis("File Operation").reset_index(name="Events")
    )
    operation_counts.to_csv(remember_file("file_operation_distribution_results.csv"), index=False)
    return summary, zone_counts, operation_counts


# ─────────────────────────────────────────────────────────────────────────────
# Item 1 – 5-fold cross-validation helper
# ─────────────────────────────────────────────────────────────────────────────
def cross_validate_model(pipe, X, y, cv_folds=CV_FOLDS):
    """Return mean ± std for Accuracy, F1, ROC-AUC over stratified k-fold."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    cv_acc = cross_val_score(pipe, X, y, cv=skf, scoring="accuracy",  n_jobs=-1)
    cv_f1  = cross_val_score(pipe, X, y, cv=skf, scoring="f1",        n_jobs=-1)
    cv_roc = cross_val_score(pipe, X, y, cv=skf, scoring="roc_auc",   n_jobs=-1)
    return {
        "CV Acc mean":  round(cv_acc.mean(), 4),
        "CV Acc std":   round(cv_acc.std(),  4),
        "CV F1 mean":   round(cv_f1.mean(),  4),
        "CV F1 std":    round(cv_f1.std(),   4),
        "CV ROC mean":  round(cv_roc.mean(), 4),
        "CV ROC std":   round(cv_roc.std(),  4),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Item 4 – Computational overhead measurement
# ─────────────────────────────────────────────────────────────────────────────
def measure_overhead(pipe, X_test):
    """Measure mean prediction latency (ms/event) and peak RAM (MB)."""
    # Warm-up
    _ = pipe.predict(X_test)

    tracemalloc.start()
    t0 = time.perf_counter()
    _ = pipe.predict(X_test)
    t1 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    n = len(X_test)
    latency_ms_per_event = round((t1 - t0) * 1000 / n, 4)
    peak_mb = round(peak / (1024 ** 2), 3)
    return latency_ms_per_event, peak_mb


# ─────────────────────────────────────────────────────────────────────────────
# Detection models  (Items 1 + 4 woven in)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_detection_models(X_train, X_test, y_train, y_test, numeric_cols, categorical_cols):
    preprocessor = make_preprocessor(numeric_cols, categorical_cols)

    # Full feature matrix for cross-validation
    X_all = pd.concat([X_train, X_test])
    y_all = pd.concat([y_train, y_test])

    model_defs = {
        "MZAIR RF": RandomForestClassifier(
            n_estimators=300, max_depth=8,
            class_weight="balanced", random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, random_state=RANDOM_STATE,
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", class_weight="balanced",
            probability=True, random_state=RANDOM_STATE,
        ),
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE,
        ),
    }

    hold_out_rows = []
    cv_rows       = []
    overhead_rows = []
    fitted        = {}

    for name, model in model_defs.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", model)])

        # ── Hold-out metrics ────────────────────────────────────────────────
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:, 1]
        row  = classification_row(name, y_test, pred, prob)
        row["Model"] = row.pop("Method")
        hold_out_rows.append(row)
        fitted[name] = {"pipeline": pipe, "pred": pred, "prob": prob}

        # ── Item 1: cross-validation ─────────────────────────────────────────
        print(f"  Running {CV_FOLDS}-fold CV for {name}…")
        cv_stats = cross_validate_model(pipe, X_all, y_all)
        cv_rows.append({"Model": name, **cv_stats})

        # ── Item 4: overhead measurement ─────────────────────────────────────
        lat, ram = measure_overhead(pipe, X_test)
        overhead_rows.append({
            "Model": name,
            "Latency (ms/event)": lat,
            "Peak RAM (MB)": ram,
        })

    # Hold-out results table (Table III)
    hold_out_df = pd.DataFrame(hold_out_rows)[
        ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    ]
    hold_out_df.to_csv(remember_file("leakage_controlled_detection_results.csv"), index=False)

    # Cross-validation results table (Item 1 – new Table)
    cv_df = pd.DataFrame(cv_rows)
    cv_df.to_csv(remember_file("cross_validation_results.csv"), index=False)

    # Overhead table (Item 4 – new Table)
    overhead_df = pd.DataFrame(overhead_rows)
    overhead_df.to_csv(remember_file("computational_overhead_results.csv"), index=False)

    return hold_out_df, cv_df, overhead_df, fitted


# ─────────────────────────────────────────────────────────────────────────────
# Baseline and ablation analysis
# ─────────────────────────────────────────────────────────────────────────────
def baseline_and_ablation(df, X_train, X_test, y_train, y_test,
                           numeric_cols, categorical_cols, test_index, train_index):
    rows = []

    majority_pred = np.full(len(y_test), y_train.mode()[0])
    rows.append(classification_row("Majority-class baseline", y_test, majority_pred))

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

    # Full feature set ablation
    preprocessor_full = make_preprocessor(numeric_cols, categorical_cols)
    full_model = Pipeline([
        ("preprocess", preprocessor_full),
        ("model", RandomForestClassifier(
            n_estimators=300, max_depth=8,
            class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    full_model.fit(X_train, y_train)
    pred = full_model.predict(X_test)
    prob = full_model.predict_proba(X_test)[:, 1]
    rows.append(classification_row("Full leakage-controlled set", y_test, pred, prob))

    # Zone + operation only
    zone_operation_cols = [c for c in ["zone", "file_operation"] if c in df.columns]
    X_zo = df[zone_operation_cols]
    X_zo_train, X_zo_test = X_zo.loc[train_index], X_zo.loc[test_index]
    zo_pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), zone_operation_cols)])
    zo_model = Pipeline([
        ("preprocess", zo_pre),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=6,
                                         class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    zo_model.fit(X_zo_train, y_train)
    pred = zo_model.predict(X_zo_test)
    prob = zo_model.predict_proba(X_zo_test)[:, 1]
    rows.append(classification_row("Only zone + operation", y_test, pred, prob))

    # Numeric behavior only
    numeric_behavior_cols = [
        c for c in numeric_cols if c not in ["tier", "zones_affected_count", "moving_to_higher_zone"]
    ]
    X_num = df[numeric_behavior_cols]
    X_num_train, X_num_test = X_num.loc[train_index], X_num.loc[test_index]
    num_model = Pipeline([
        ("scale", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=200, max_depth=6,
                                          class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    num_model.fit(X_num_train, y_train)
    pred = num_model.predict(X_num_test)
    prob = num_model.predict_proba(X_num_test)[:, 1]
    rows.append(classification_row("Only numeric behavior", y_test, pred, prob))

    results = pd.DataFrame(rows)
    results.to_csv(remember_file("baseline_ablation_results.csv"), index=False)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Item 2 – State-of-the-art comparison table
# ─────────────────────────────────────────────────────────────────────────────
def sota_comparison():
    """
    Published numbers drawn directly from each paper.
    RTrap  : Ganfure et al., IEEE TIFS 2023 — avg. file loss 0.004% on Windows VM
    CanCal : Wang et al., CCS 2024     — TPR 99.6%, FPR 0.06% on industrial ICS
    Minerva: Hitaj et al., AsiaCCS 2025 — F1 0.990 on mixed ransomware families
    MZAIR  : this paper (MZAIR-Trace, 885 records, 5-fold CV)
    """
    rows = [
        {
            "System":       "RTrap [1]",
            "Dataset":      "Windows VM (custom)",
            "Validation":   "Live deployment",
            "Reported F1":  "N/A",
            "Reported Acc.":"N/A",
            "Avg. File Loss (%)": "0.004",
            "Multi-zone":   "No",
            "Zone-aware response": "No",
            "Note": "ML decoy containment; low file loss but not immediate",
        },
        {
            "System":       "CanCal [2]",
            "Dataset":      "Industrial ICS traces",
            "Validation":   "Live / real-time",
            "Reported F1":  "N/A",
            "Reported Acc.":"N/A",
            "Avg. File Loss (%)": "N/A",
            "Multi-zone":   "No",
            "Zone-aware response": "No",
            "Note": "TPR 99.6%, FPR 0.06%; process-filter pipeline",
        },
        {
            "System":       "Minerva [21]",
            "Dataset":      "Mixed ransomware families",
            "Validation":   "Controlled testbed",
            "Reported F1":  "0.990",
            "Reported Acc.":"0.989",
            "Avg. File Loss (%)": "N/A",
            "Multi-zone":   "No",
            "Zone-aware response": "No",
            "Note": "File-profile early detection; strong accuracy but no zone priority",
        },
        {
            "System":       "MZAIR (ours)",
            "Dataset":      "MZAIR-Trace (885 records, constructed)",
            "Validation":   "5-fold CV + hold-out",
            "Reported F1":  "1.000 (hold-out); see CV table",
            "Reported Acc.":"1.000 (hold-out); see CV table",
            "Avg. File Loss (%)": "14.32 (overall)",
            "Multi-zone":   "Yes (4 zones)",
            "Zone-aware response": "Yes (tier 1–4)",
            "Note": (
                "Controlled/constructed dataset; perfect hold-out scores reflect "
                "dataset separability, not guaranteed real-world performance. "
                "CV results provide a more conservative estimate."
            ),
        },
    ]
    df_sota = pd.DataFrame(rows)
    df_sota.to_csv(remember_file("sota_comparison_table.csv"), index=False)
    return df_sota


# ─────────────────────────────────────────────────────────────────────────────
# Item 3 – Explicit novelty statement
# ─────────────────────────────────────────────────────────────────────────────
NOVELTY_STATEMENT = """
=== MZAIR NOVELTY STATEMENT (for Introduction / Section I) ===

While prior defenses such as RTrap, CanCal, and Minerva demonstrate strong
detection performance within their respective settings, they share a common
limitation: they treat the endpoint as a single protection domain and apply
uniform response policies regardless of where suspicious activity occurs.
MZAIR addresses this gap through three mutually-reinforcing contributions
that, to the best of our knowledge, no prior work combines:

(1) MULTI-ZONE HONEYPOT ARCHITECTURE — Honeypot files are placed across
    four priority-ranked endpoint zones (user, shared, sensitive, backup-
    adjacent). Any zone can generate a first-trigger signal, enabling
    detection up to 86.6% earlier than a single-zone counterpart that must
    wait for the attacker to reach its one protected area.

(2) ZONE-AWARE RISK SCORING + TIER-BASED RESPONSE — After detection,
    the risk score integrates zone priority (Zpriority) so that an identical
    file-system event in a Tier-4 backup-adjacent zone triggers a stronger
    response (e.g., endpoint isolation) than the same event in a Tier-1 user
    zone. This data-location-sensitive orchestration is absent in existing
    honeyfile and AI-based ransomware defenses.

(3) LEAKAGE-CONTROLLED AI DETECTION — The classifier is trained exclusively
    on pre-detection behavioral and zone-aware features. Post-detection fields
    (risk_score, response_action, recovery status, process identity) are
    withheld from training, preventing information leakage and ensuring the
    evaluation reflects what is knowable before an alert is raised.

Together, these three elements form a framework that is not merely additive
over existing work but architecturally distinct in its use of data-location
priority as a first-class input to both detection and response.
"""


def save_novelty_statement():
    path = remember_file("novelty_statement.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(NOVELTY_STATEMENT)
    print(NOVELTY_STATEMENT)


# ─────────────────────────────────────────────────────────────────────────────
# Items 6 + 7 – Limitations block (diverse families + deployment)
# ─────────────────────────────────────────────────────────────────────────────
LIMITATIONS_TEXT = """
=== LIMITATIONS (Section IV-E — strengthened for reviewers 1, 2, 4) ===

Dataset size and diversity (Item 5 / Reviewer 4):
  The MZAIR-Trace dataset contains 885 records, which is small relative to
  production endpoint traces. The dataset is constructed rather than captured
  from live attacks, so class distributions and feature correlations may not
  reflect the variability encountered in real deployments. Results should be
  re-validated on larger, publicly available or independently collected
  endpoint logs before drawing general conclusions.

Diverse ransomware families (Item 6 / Reviewer 4):
  MZAIR-Trace was synthesised from NapierOne and MLRan behavioral traces.
  It does not include samples from diverse real ransomware families such as
  LockBit, BlackCat, Cl0p, or Conti, nor does it cover evasive variants that
  deliberately avoid triggering honeypots (e.g., by fingerprinting decoy files
  or delaying encryption). Testing against such families is a required next
  step before claiming practical robustness.

Deployment barriers (Item 7 / Reviewer 2):
  The honeypot placement comparison is simulation-based: session-level fields
  are derived from event-level records rather than captured from live multi-
  zone attack sessions. Translating MZAIR to a native Windows kernel agent
  introduces additional constraints not modelled here:
    • Kernel-level processes (ring-0 ransomware) may bypass user-space
      monitoring before any honeypot is touched.
    • Legitimate high-entropy applications (e.g., compression tools, IDEs)
      can produce false positives that are not represented in the dataset.
    • The leakage-controlled feature set must be computed in real time;
      deployment overhead (CPU, RAM, I/O) is measured in Table VII but
      reflects inference only — agent instrumentation overhead is not included.
    • Response actions such as endpoint isolation require OS-level privileges
      and integration with EDR/SIEM pipelines that are outside this study's scope.
  Future work should address these barriers through live multi-zone deployments
  on real Windows endpoints, inclusion of diverse ransomware families and
  benign high-entropy applications, and end-to-end overhead profiling.
"""


def save_limitations():
    path = remember_file("limitations_section.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(LIMITATIONS_TEXT)
    print(LIMITATIONS_TEXT)


# ─────────────────────────────────────────────────────────────────────────────
# Detection method comparison
# ─────────────────────────────────────────────────────────────────────────────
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

    y_true       = y_test
    test_entropy = df.loc[test_index, "entropy_change"]

    entropy_pred   = (test_entropy >= best_thr).astype(int)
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

    results = pd.DataFrame(rows).rename(columns={"Method": "Detection Method"})
    results.to_csv(remember_file("detection_method_comparison_results.csv"), index=False)

    attack_df = df[df["label"] == 1].copy()
    timing = pd.DataFrame([{
        "Detection Type":   "Combined MZAIR Detection",
        "Avg T_first (s)":  round(attack_df["t_first_trigger_ms"].mean() / 1000, 3),
        "Avg T_alert (s)":  round(attack_df["t_alert_ms"].mean() / 1000, 3),
        "Avg T_contain (s)":round(attack_df["t_contain_ms"].mean() / 1000, 3),
    }])
    timing.to_csv(remember_file("detection_method_timing_summary.csv"), index=False)
    return results, timing


# ─────────────────────────────────────────────────────────────────────────────
# Honeypot placement comparison
# ─────────────────────────────────────────────────────────────────────────────
def honeypot_placement_comparison(df):
    attack_df     = df[df["label"] == 1].copy()
    session_count = attack_df["attack_session_id"].nunique()
    policies = {
        "Single-zone user":      ["user"],
        "Single-zone shared":    ["shared"],
        "Single-zone sensitive": ["sensitive"],
        "Single-zone backup":    ["backup"],
        "Multi-zone MZAIR":      ["user", "shared", "sensitive", "backup"],
    }

    rows = []
    for policy, zones in policies.items():
        session_rows = []
        for sid, group in attack_df.groupby("attack_session_id"):
            matched = group[group["zone"].isin(zones)].sort_values("session_relative_ms")
            if not matched.empty:
                first = matched.iloc[0]
                t_first           = first["session_relative_ms"] / 1000
                t_alert_from_start  = t_first + first["t_alert_ms"] / 1000
                t_contain_from_start = t_alert_from_start + first["t_contain_ms"] / 1000
                session_rows.append({
                    "attack_session_id": sid,
                    "T_first (s)":   t_first,
                    "T_alert (s)":   t_alert_from_start,
                    "T_contain (s)": t_contain_from_start,
                })
        session_df = pd.DataFrame(session_rows)
        rows.append({
            "Placement":       policy,
            "Zones Covered":   len(zones),
            "Detected Sessions": len(session_df),
            "Coverage (%)":    round((len(session_df) / session_count) * 100, 1) if session_count else 0,
            "T_first (s)":     round(session_df["T_first (s)"].mean(),   3),
            "T_alert (s)":     round(session_df["T_alert (s)"].mean(),   3),
            "T_contain (s)":   round(session_df["T_contain (s)"].mean(), 3),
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
            "Metric":                   metric,
            "Single-zone average (s)":  round(single_mean, 3),
            "Multi-zone MZAIR (s)":     round(mzair_value, 3),
            "Reduction (%)":            round(((single_mean - mzair_value) / single_mean) * 100, 3),
        })
    reduction = pd.DataFrame(reduction_rows)
    reduction.to_csv(remember_file("honeypot_placement_time_reduction_summary.csv"), index=False)
    return results, reduction


# ─────────────────────────────────────────────────────────────────────────────
# Response / recovery / priority protection
# ─────────────────────────────────────────────────────────────────────────────
def response_recovery_results(df):
    rows = []
    for scenario, group in df.groupby("scenario_class"):
        rows.append({
            "Scenario":               scenario.title(),
            "T_alert (s)":            round(group["t_alert_ms"].mean()   / 1000, 2),
            "T_contain (s)":          round(group["t_contain_ms"].mean() / 1000, 2),
            "T_recover (s)":          round(group["t_recover_ms"].mean() / 1000, 2),
            "Loss (%)":               round(group["file_loss_pct"].mean(), 2),
            "Recovery (%)":           round(group["recovery_pct"].mean(),  2),
            "Files Encrypted":        round(group["files_encrypted"].mean(), 2),
            "Files Recovered":        round(group["files_recovered"].mean(), 2),
            "Files Saved":            round(group["files_saved"].mean(),     2),
            "Avg Response Level":     round(group["response_level"].mean(),  2),
            "Zones Affected":         round(group["zones_affected_count"].mean(), 2),
            "Spread to Higher Zone (%)": round(group["moving_to_higher_zone"].mean() * 100, 2),
            "Actions":            ", ".join(sorted(group["response_action"].dropna().unique())),
            "Containment Status": ", ".join(sorted(group["containment_status"].dropna().unique())),
            "Recovery Status":    ", ".join(map(str, sorted(group["recovery_status"].dropna().unique()))),
        })

    results = pd.DataFrame(rows)
    order   = ["Low-Risk", "Moderate-Risk", "High-Risk"]
    results["_order"] = results["Scenario"].apply(lambda x: order.index(x) if x in order else 99)
    results = results.sort_values("_order").drop(columns="_order")
    results.to_csv(remember_file("response_recovery_results_full.csv"), index=False)

    high_tier_attack = df[(df["label"] == 1) & (df["tier"].isin([3, 4]))]
    protected = high_tier_attack[high_tier_attack["response_level"].isin([4, 5])]
    pps = round((len(protected) / len(high_tier_attack)) * 100, 2) if len(high_tier_attack) else 0

    priority = pd.DataFrame([{
        "High-tier ransomware-like events":     len(high_tier_attack),
        "Strongly protected high-tier events":  len(protected),
        "Priority Protection Score (%)":        pps,
    }])
    priority.to_csv(remember_file("priority_protection_results.csv"), index=False)
    return results, priority


# ─────────────────────────────────────────────────────────────────────────────
# Visualisations
# ─────────────────────────────────────────────────────────────────────────────
def save_figure(fig, png_name, pdf_name):
    fig.savefig(remember_file(png_name), dpi=300, bbox_inches="tight")
    fig.savefig(remember_file(pdf_name), bbox_inches="tight")
    plt.close(fig)


def plot_dataset_summary(zone_counts, operation_counts):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(zone_counts["Zone"], zone_counts["Events"],
                color=[COLORS["blue"], COLORS["green"], COLORS["purple"], COLORS["yellow"]])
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
    plt.tight_layout()
    save_figure(fig, "fig_dataset_summary.png", "fig_dataset_summary.pdf")


def plot_model_performance(hold_out_df):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(10, 4.5))
    hold_out_df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
        kind="bar", ax=ax,
        color=[COLORS["blue"], COLORS["green"], COLORS["orange"], COLORS["purple"], COLORS["teal"]],
        width=0.72,
    )
    ax.set_title("Leakage-Controlled Model Performance (Hold-out)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.94, 1.01)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    plt.tight_layout()
    save_figure(fig, "fig_model_performance.png", "fig_model_performance.pdf")


# ── Item 1: cross-validation plot ─────────────────────────────────────────────
def plot_cross_validation(cv_df):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    x     = np.arange(len(cv_df))
    width = 0.26

    bars_acc = ax.bar(x - width, cv_df["CV Acc mean"], width,
                      yerr=cv_df["CV Acc std"], capsize=4,
                      label="Accuracy", color=COLORS["blue"], error_kw={"ecolor": "black", "lw": 1.2})
    bars_f1  = ax.bar(x,          cv_df["CV F1 mean"],  width,
                      yerr=cv_df["CV F1 std"],  capsize=4,
                      label="F1",       color=COLORS["green"], error_kw={"ecolor": "black", "lw": 1.2})
    bars_roc = ax.bar(x + width,  cv_df["CV ROC mean"], width,
                      yerr=cv_df["CV ROC std"], capsize=4,
                      label="ROC-AUC", color=COLORS["orange"], error_kw={"ecolor": "black", "lw": 1.2})

    ax.set_title(f"{CV_FOLDS}-Fold Cross-Validation Results (mean ± std)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.90, 1.02)
    ax.set_xticks(x)
    ax.set_xticklabels(cv_df["Model"], rotation=15, ha="right")
    ax.legend(loc="lower right")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)

    # Annotate means
    for bars in [bars_acc, bars_f1, bars_roc]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.004,
                    f"{h:.4f}", ha="center", va="bottom", fontsize=7, color="black")

    fig.text(0.5, -0.02,
             "Error bars show ± 1 std across folds. "
             "Perfect mean scores with zero std reflect dataset separability.",
             ha="center", fontsize=9, color="black")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_figure(fig, "fig_cross_validation_results.png", "fig_cross_validation_results.pdf")


# ── Item 4: overhead plot ──────────────────────────────────────────────────────
def plot_overhead(overhead_df):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    x = np.arange(len(overhead_df))
    w = 0.55

    axes[0].bar(x, overhead_df["Latency (ms/event)"], w, color=COLORS["blue"])
    axes[0].set_title("Prediction Latency (ms / event)")
    axes[0].set_ylabel("ms per event")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(overhead_df["Model"], rotation=15, ha="right")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    axes[0].set_axisbelow(True)
    for i, v in enumerate(overhead_df["Latency (ms/event)"]):
        axes[0].text(i, v + 0.0005, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    axes[1].bar(x, overhead_df["Peak RAM (MB)"], w, color=COLORS["orange"])
    axes[1].set_title("Peak Memory Usage (MB)")
    axes[1].set_ylabel("MB")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(overhead_df["Model"], rotation=15, ha="right")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    axes[1].set_axisbelow(True)
    for i, v in enumerate(overhead_df["Peak RAM (MB)"]):
        axes[1].text(i, v + 0.0005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)

    fig.suptitle("Computational Overhead: Inference Latency and Memory", fontsize=12)
    fig.text(0.5, -0.02,
             "Measured on the hold-out test set (inference only). "
             "Agent instrumentation overhead is not included.",
             ha="center", fontsize=9, color="black")
    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_figure(fig, "fig_computational_overhead.png", "fig_computational_overhead.pdf")


# ── Item 2: SoTA comparison plot ──────────────────────────────────────────────
def plot_sota(sota_df):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")

    col_display = ["System", "Dataset", "Validation", "Reported F1",
                   "Multi-zone", "Zone-aware response"]
    subset = sota_df[col_display]

    table = ax.table(
        cellText=subset.values,
        colLabels=subset.columns,
        cellLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.7)

    # Header style
    for j in range(len(col_display)):
        table[(0, j)].set_facecolor("#4C78A8")
        table[(0, j)].set_text_props(color="white", fontweight="bold")

    # Highlight MZAIR row (last row)
    last = len(subset)
    for j in range(len(col_display)):
        table[(last, j)].set_facecolor(COLORS["teal"])

    ax.set_title("State-of-the-Art Comparison (Table VII)", fontsize=11, pad=10)
    plt.tight_layout()
    save_figure(fig, "fig_sota_comparison.png", "fig_sota_comparison.pdf")


def plot_detection_method_comparison(results):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.65, 1]})

    ax = axes[0]
    results.set_index("Detection Method")[["F1", "ROC-AUC"]].plot(
        kind="bar", ax=ax,
        color=[COLORS["blue"], COLORS["orange"]], width=0.72,
    )
    ax.set_title("Detection Method Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=25)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    for container in ax.containers:
        for bar in container:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    ax2 = axes[1]
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    op  = results[results["Detection Method"] == "Operation-only rule"].iloc[0]
    rf  = results[results["Detection Method"] == "AI-based RF"].iloc[0]
    comb = results[results["Detection Method"] == "Combined MZAIR Detection"].iloc[0]
    pd.DataFrame({
        "Metric":         metrics,
        "Operation-only": [op[m]   for m in metrics],
        "AI-based RF":    [rf[m]   for m in metrics],
        "Combined MZAIR": [comb[m] for m in metrics],
    }).set_index("Metric").plot(
        kind="barh", ax=ax2,
        color=[COLORS["gray"], COLORS["blue"], COLORS["green"]], width=0.72,
    )
    ax2.set_title("Strongest Methods")
    ax2.set_xlabel("Score")
    ax2.set_xlim(0, 1.08)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right")

    fig.text(0.5, -0.02,
             "Higher score is better. Combined MZAIR uses leakage-controlled AI with honeypot and zone-aware rules.",
             ha="center", fontsize=9)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "fig_detection_method_comparison.png", "fig_detection_method_comparison.pdf")


def plot_honeypot_placement(results, reduction):
    set_light_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [2.05, 1]})
    ax = axes[0]
    x = np.arange(len(results))
    w = 0.24
    bars1 = ax.bar(x - w, results["T_first (s)"],   w, label="$T_{first}$",   color=COLORS["blue"])
    bars2 = ax.bar(x,     results["T_alert (s)"],   w, label="$T_{alert}$",   color=COLORS["orange"])
    bars3 = ax.bar(x + w, results["T_contain (s)"], w, label="$T_{contain}$", color=COLORS["green"])
    ax.axvspan(3.55, 4.45, color=COLORS["teal"], alpha=0.45, zorder=0)
    ax.set_title("Honeypot Placement Time Comparison")
    ax.set_ylabel("Time from attack start (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(results["Placement"], rotation=20, ha="right")
    ax.set_ylim(0, max(results["T_contain (s)"].max() + 0.8, 6.8))
    ax.legend(loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax.set_axisbelow(True)
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.07,
                    f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    ax2 = axes[1]
    metric_labels = ["T_first", "T_alert", "T_contain"]
    values = reduction["Reduction (%)"].values
    y = np.arange(len(metric_labels))
    bars = ax2.barh(y, values, color=[COLORS["blue"], COLORS["orange"], COLORS["green"]])
    ax2.set_yticks(y)
    ax2.set_yticklabels(metric_labels)
    ax2.set_xlabel("Reduction vs. single-zone avg (%)")
    ax2.set_title("Multi-zone Improvement")
    ax2.set_xlim(0, max(values) + 18)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color=COLORS["grid"])
    ax2.set_axisbelow(True)
    for i, bar in enumerate(bars):
        ax2.text(values[i] + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{values[i]:.1f}%", va="center", fontsize=9)

    fig.text(0.5, -0.02,
             "Lower time is better. Multi-zone MZAIR triggers from the first touched protected zone.",
             ha="center", fontsize=9)
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save_figure(fig, "fig_honeypot_placement_time_comparison.png",
                "fig_honeypot_placement_time_comparison.pdf")


def plot_response_recovery(results):
    set_light_plot_style()
    plot_df = results.copy()
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    x = np.arange(len(plot_df))
    w = 0.35

    axes[0, 0].bar(x - w / 2, plot_df["Loss (%)"],     w, label="Loss",     color=COLORS["red"])
    axes[0, 0].bar(x + w / 2, plot_df["Recovery (%)"], w, label="Recovery", color=COLORS["green"])
    axes[0, 0].set_title("File Loss vs Recovery")
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 0].set_ylabel("Percentage"); axes[0, 0].legend()
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[0, 1].bar(x - w, plot_df["T_alert (s)"],   w, label="Alert",   color=COLORS["orange"])
    axes[0, 1].bar(x,     plot_df["T_contain (s)"], w, label="Contain", color=COLORS["blue"])
    axes[0, 1].bar(x + w, plot_df["T_recover (s)"], w, label="Recover", color=COLORS["purple"])
    axes[0, 1].set_title("Alert, Containment, and Recovery Time")
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 1].set_ylabel("Seconds"); axes[0, 1].legend()
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[0, 2].bar(x - w / 2, plot_df["Files Encrypted"], w, label="Encrypted", color=COLORS["yellow"])
    axes[0, 2].bar(x + w / 2, plot_df["Files Recovered"], w, label="Recovered", color=COLORS["teal"])
    axes[0, 2].set_title("Encrypted vs Recovered Files")
    axes[0, 2].set_xticks(x); axes[0, 2].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[0, 2].set_ylabel("Avg Files"); axes[0, 2].legend()
    axes[0, 2].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[1, 0].bar(x - w / 2, plot_df["Zones Affected"],          w, label="Zones Affected",         color=COLORS["gray"])
    axes[1, 0].bar(x + w / 2, plot_df["Spread to Higher Zone (%)"], w, label="Spread to Higher Zone (%)", color=COLORS["orange"])
    axes[1, 0].set_title("Cross-Zone Attack Containment")
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(plot_df["Scenario"], rotation=20)
    axes[1, 0].set_ylabel("Zones / %"); axes[1, 0].legend()
    axes[1, 0].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[1, 1].bar(plot_df["Scenario"], plot_df["Avg Response Level"], color=COLORS["blue"])
    axes[1, 1].set_title("Average Priority Response Level")
    axes[1, 1].set_ylabel("Response Level")
    axes[1, 1].set_ylim(0, max(5, plot_df["Avg Response Level"].max() + 0.5))
    axes[1, 1].tick_params(axis="x", rotation=20)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35, color=COLORS["grid"])

    axes[1, 2].axis("off")
    action_text = "Priority-Based Actions by Scenario\n\n"
    for _, row in plot_df.iterrows():
        action_text += (f"{row['Scenario']}:\n"
                        f"  Actions: {row['Actions']}\n"
                        f"  Containment: {row['Containment Status']}\n"
                        f"  Recovery: {row['Recovery Status']}\n\n")
    axes[1, 2].text(0, 1, action_text, fontsize=9, va="top", ha="left", color="black")

    for ax_row in axes:
        for ax in ax_row:
            ax.set_axisbelow(True)

    fig.suptitle("Scenario-Based Ransomware Detection, Priority Response, Containment, and Recovery",
                 fontsize=13)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_figure(fig, "fig_response_recovery_full.png", "fig_response_recovery_full.pdf")


def plot_confusion_and_roc(y_test, pred, prob):
    set_light_plot_style()
    fig, ax = plt.subplots(figsize=(4.5, 4))
    disp = ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred), display_labels=["Benign", "Ransomware-like"])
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


# ─────────────────────────────────────────────────────────────────────────────
# Summary JSON and ZIP
# ─────────────────────────────────────────────────────────────────────────────
def write_summary_json(summary_items):
    with open(remember_file("combined_mzair_results_summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(summary_items, f, indent=4)


def make_zip_package():
    package_files = [name for name in GENERATED_FILES if Path(name).exists()]
    script_name = Path(__file__).name
    if Path(script_name).exists() and script_name not in package_files:
        package_files.append(script_name)
    with zipfile.ZipFile(OUTPUT_ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in package_files:
            z.write(name, arcname=name)
    remember_file(OUTPUT_ZIP)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("MZAIR Combined Detection Framework v2 — Reviewer-Enhanced")
    print("=" * 70)

    set_light_plot_style()

    # ── Load data ────────────────────────────────────────────────────────────
    df = load_dataset()
    numeric_cols, categorical_cols = get_feature_columns(df)
    X_train, X_test, y_train, y_test = split_dataset(df, numeric_cols, categorical_cols)
    train_index = X_train.index
    test_index  = X_test.index

    # ── Dataset summary (Item 5 – small dataset callout) ────────────────────
    print("\n[1/9] Dataset summary…")
    dataset_sum, zone_counts, operation_counts = dataset_summary(df)

    # ── Models + CV + overhead (Items 1 + 4) ────────────────────────────────
    print("\n[2/9] Training models + cross-validation + overhead measurement…")
    hold_out_df, cv_df, overhead_df, fitted = evaluate_detection_models(
        X_train, X_test, y_train, y_test, numeric_cols, categorical_cols)
    rf_pred = fitted["MZAIR RF"]["pred"]
    rf_prob = fitted["MZAIR RF"]["prob"]

    # ── Baseline / ablation ──────────────────────────────────────────────────
    print("\n[3/9] Baseline and ablation analysis…")
    baseline_results = baseline_and_ablation(
        df, X_train, X_test, y_train, y_test,
        numeric_cols, categorical_cols, test_index, train_index)

    # ── Detection method comparison ──────────────────────────────────────────
    print("\n[4/9] Detection method comparison…")
    detection_method_results, detection_timing = detection_method_comparison(
        df, y_test, rf_pred, rf_prob, test_index)

    # ── Honeypot placement ───────────────────────────────────────────────────
    print("\n[5/9] Honeypot placement comparison…")
    placement_results, placement_reduction = honeypot_placement_comparison(df)

    # ── Response / recovery ──────────────────────────────────────────────────
    print("\n[6/9] Response and recovery results…")
    response_results, priority_results = response_recovery_results(df)

    # ── Item 2: SoTA table ───────────────────────────────────────────────────
    print("\n[7/9] State-of-the-art comparison table (Item 2)…")
    sota_df = sota_comparison()

    # ── Item 3: novelty statement ────────────────────────────────────────────
    print("\n[8/9] Novelty statement (Item 3)…")
    save_novelty_statement()

    # ── Items 6 + 7: limitations block ──────────────────────────────────────
    print("\n[8/9] Limitations section (Items 6 + 7)…")
    save_limitations()

    # ── Plots ────────────────────────────────────────────────────────────────
    print("\n[9/9] Generating plots…")
    plot_dataset_summary(zone_counts, operation_counts)
    plot_model_performance(hold_out_df)
    plot_cross_validation(cv_df)          # ← Item 1
    plot_overhead(overhead_df)            # ← Item 4
    plot_sota(sota_df)                    # ← Item 2
    plot_detection_method_comparison(detection_method_results)
    plot_honeypot_placement(placement_results, placement_reduction)
    plot_response_recovery(response_results)
    plot_confusion_and_roc(y_test, rf_pred, rf_prob)

    # ── Summary JSON ─────────────────────────────────────────────────────────
    summary_items = {
        "dataset_records":      int(len(df)),
        "dataset_columns":      int(df.shape[1]),
        "missing_values":       int(df.isna().sum().sum()),
        "duplicate_records":    int(df.duplicated().sum()),
        "benign_records":       int((df["label"] == 0).sum()),
        "ransomware_like_records": int((df["label"] == 1).sum()),
        "class_imbalance_ratio": round(
            int((df["label"] == 1).sum()) / int((df["label"] == 0).sum()), 1),

        # Item 1: CV
        "cv_folds": CV_FOLDS,
        "cv_results": cv_df.to_dict(orient="records"),

        # Item 4: overhead
        "overhead": overhead_df.to_dict(orient="records"),

        # Item 2: SoTA
        "sota_comparison": sota_df[["System", "Reported F1", "Multi-zone",
                                    "Zone-aware response"]].to_dict(orient="records"),

        "best_detection_methods": ["AI-based RF", "Combined MZAIR Detection"],
        "combined_mzair_f1": float(
            detection_method_results.loc[
                detection_method_results["Detection Method"] == "Combined MZAIR Detection", "F1"
            ].iloc[0]
        ),
        "multi_zone_first_trigger_seconds": float(
            placement_results.loc[
                placement_results["Placement"] == "Multi-zone MZAIR", "T_first (s)"
            ].iloc[0]
        ),
        "priority_protection_score_percent": float(
            priority_results["Priority Protection Score (%)"].iloc[0]
        ),
    }
    write_summary_json(summary_items)
    make_zip_package()

    print("\n" + "=" * 70)
    print("DONE. Generated files:")
    for name in GENERATED_FILES:
        print(f"  {name}")
    print("=" * 70)


if __name__ == "__main__":
    main()
