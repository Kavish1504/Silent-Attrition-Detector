"""
Pipeline Runner — Silent Attrition Detector
Orchestrates the full pipeline end to end:
  1. Generate synthetic data
  2. Compute employee baselines
  3. Build feature matrix
  4. Train LSTM drift scorer
  5. Build collaboration graphs
  6. Score all employees
  7. Apply disengagement flags
  8. Generate manager reports

Run this once to produce all artifacts needed by the dashboard.
"""

import os
import sys
import json
import argparse
import pandas as pd

# Add pipeline dir to path
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.synthetic_data_generator import generate_all_data
from pipeline.baseline_engine import BaselineEngine, build_feature_matrix
from pipeline.drift_scoring_engine import ClusterDriftScorer, DisengagementFlagEngine
from pipeline.collaboration_graph import CollaborationGraphEngine
from pipeline.report_generator import generate_all_reports, format_report_text

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")


def run_pipeline(
    epochs: int = 25,
    retrain: bool = True,
    verbose: bool = True,
) -> dict:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    # ── Step 1: Synthetic Data ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 1 — Generating Synthetic Data")
    print("="*60)
    data = generate_all_data(output_dir=DATA_DIR)
    profiles_df = data["profiles"]
    signals_df = data["signals"]
    hr_events_df = data["hr_events"]

    # ── Step 2: Baseline Engine ──────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 2 — Computing Employee Baselines")
    print("="*60)
    baseline = BaselineEngine()
    baseline.fit(signals_df, profiles_df)
    baseline.save(os.path.join(MODEL_DIR, "baseline.joblib"))

    # ── Step 3: Feature Matrix ───────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 3 — Building Z-Score Feature Matrix")
    print("="*60)
    feature_matrix = build_feature_matrix(signals_df, baseline)
    feature_matrix.to_csv(os.path.join(DATA_DIR, "feature_matrix.csv"), index=False)
    print(f"Feature matrix: {feature_matrix.shape}")

    # ── Step 4: LSTM Drift Scorer ────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 4 — Training LSTM Autoencoders (per cluster)")
    print("="*60)
    drift_scorer = ClusterDriftScorer()
    scorer_path = os.path.join(MODEL_DIR, "drift_scorer")

    if retrain or not os.path.exists(scorer_path):
        drift_scorer.fit(feature_matrix, profiles_df, epochs=epochs)
        drift_scorer.save(scorer_path)
    else:
        print("Loading existing drift scorer...")
        drift_scorer.load(scorer_path)

    # ── Step 5: Collaboration Graphs ─────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 5 — Building Collaboration Graphs (NetworkX)")
    print("="*60)
    graph_engine = CollaborationGraphEngine(profiles_df)
    graph_engine.build_all_graphs(signals_df)
    graph_metrics_df = graph_engine.compute_metrics(signals_df)
    graph_metrics_df.to_csv(os.path.join(DATA_DIR, "graph_metrics.csv"), index=False)
    print(f"Graph metrics: {graph_metrics_df.shape}")

    # ── Step 6: Score All Employees ──────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 6 — Scoring All Employees")
    print("="*60)
    all_scores = []
    employee_ids = baseline.get_all_employee_ids()
    for emp_id in employee_ids:
        sc = drift_scorer.score(emp_id, feature_matrix)
        if not sc.empty:
            all_scores.append(sc)

    scores_df = pd.concat(all_scores, ignore_index=True)
    scores_df.to_csv(os.path.join(DATA_DIR, "drift_scores.csv"), index=False)
    print(f"Scored {len(employee_ids)} employees | Total rows: {len(scores_df)}")

    # ── Step 7: Apply Flags ──────────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 7 — Applying Disengagement Flags + HR Suppression")
    print("="*60)
    flag_engine = DisengagementFlagEngine(hr_events_df=hr_events_df)
    flagged_df = flag_engine.apply_flags(scores_df)
    flagged_df.to_csv(os.path.join(DATA_DIR, "flagged_scores.csv"), index=False)

    n_flagged = flagged_df[flagged_df.get("flagged", pd.Series(False, index=flagged_df.index))]["employee_id"].nunique()
    n_suppressed = flagged_df[flagged_df.get("suppressed", pd.Series(False, index=flagged_df.index))]["employee_id"].nunique()
    print(f"Employees flagged  : {n_flagged}")
    print(f"Employees suppressed by HR events: {n_suppressed}")

    # ── Step 8: Generate Reports ─────────────────────────────────────────────
    print("\n" + "="*60)
    print("STEP 8 — Generating Manager Reports")
    print("="*60)
    reports = generate_all_reports(
        profiles_df, flagged_df, graph_metrics_df, hr_events_df, only_flagged=False
    )

    with open(os.path.join(REPORTS_DIR, "all_reports.json"), "w") as f:
        json.dump(reports, f, indent=2, default=str)
    print(f"Reports saved: {REPORTS_DIR}/all_reports.json")

    if verbose:
        print("\n" + "="*60)
        print("TOP 3 FLAGGED EMPLOYEES")
        print("="*60)
        flagged_reports = [r for r in reports if r.get("severity") in ("high", "medium")]
        for r in flagged_reports[:3]:
            print(format_report_text(r))
            print()

    print("\n✅ Pipeline complete. Launch dashboard with: python dashboard/app.py")
    return {
        "profiles": profiles_df,
        "signals": signals_df,
        "feature_matrix": feature_matrix,
        "scores": scores_df,
        "flagged": flagged_df,
        "graph_metrics": graph_metrics_df,
        "reports": reports,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Silent Attrition Detector Pipeline")
    parser.add_argument("--epochs", type=int, default=25, help="LSTM training epochs")
    parser.add_argument("--no-retrain", action="store_true", help="Load existing model if available")
    parser.add_argument("--quiet", action="store_true", help="Suppress report printing")
    args = parser.parse_args()

    run_pipeline(
        epochs=args.epochs,
        retrain=not args.no_retrain,
        verbose=not args.quiet,
    )
