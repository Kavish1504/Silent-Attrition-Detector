"""
Airflow DAG — Silent Attrition Detector
Runs the full scoring pipeline every Monday morning (weekly batch).
Sends alerts to manager queue for newly flagged employees.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
import os

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

default_args = {
    "owner": "attrition_detector",
    "depends_on_past": False,
    "start_date": datetime(2024, 1, 8),
    "email_on_failure": True,
    "email_on_retry": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

dag = DAG(
    "silent_attrition_weekly_pipeline",
    default_args=default_args,
    description="Weekly employee disengagement scoring pipeline",
    schedule_interval="0 6 * * MON",  # Every Monday at 6am
    catchup=False,
    tags=["hr", "attrition", "ml"],
)


def task_generate_data(**kwargs):
    """Refresh synthetic data (replace with real data ingestion in production)."""
    import sys
    sys.path.insert(0, BASE_DIR)
    from data.synthetic_data_generator import generate_all_data
    data = generate_all_data(output_dir=os.path.join(BASE_DIR, "data"))
    print(f"Data generated: {len(data['signals'])} signal rows")


def task_compute_baselines(**kwargs):
    import sys, pandas as pd
    sys.path.insert(0, BASE_DIR)
    from pipeline.baseline_engine import BaselineEngine
    profiles = pd.read_csv(os.path.join(BASE_DIR, "data", "employee_profiles.csv"))
    signals = pd.read_csv(os.path.join(BASE_DIR, "data", "weekly_signals.csv"))
    engine = BaselineEngine()
    engine.fit(signals, profiles)
    engine.save(os.path.join(BASE_DIR, "models", "baseline.joblib"))
    print("Baselines computed and saved.")


def task_score_employees(**kwargs):
    import sys, pandas as pd
    sys.path.insert(0, BASE_DIR)
    from pipeline.baseline_engine import BaselineEngine, build_feature_matrix
    from pipeline.drift_scoring_engine import ClusterDriftScorer, DisengagementFlagEngine

    profiles = pd.read_csv(os.path.join(BASE_DIR, "data", "employee_profiles.csv"))
    signals = pd.read_csv(os.path.join(BASE_DIR, "data", "weekly_signals.csv"))
    hr_events = pd.read_csv(os.path.join(BASE_DIR, "data", "hr_events.csv"))

    baseline = BaselineEngine()
    baseline.load(os.path.join(BASE_DIR, "models", "baseline.joblib"))

    fm = build_feature_matrix(signals, baseline)

    scorer = ClusterDriftScorer()
    scorer.load(os.path.join(BASE_DIR, "models", "drift_scorer"))

    all_scores = []
    for emp_id in baseline.get_all_employee_ids():
        sc = scorer.score(emp_id, fm)
        if not sc.empty:
            all_scores.append(sc)

    import pandas as pd as _pd
    scores_df = _pd.concat(all_scores, ignore_index=True)

    flag_engine = DisengagementFlagEngine(hr_events_df=hr_events)
    flagged_df = flag_engine.apply_flags(scores_df)

    scores_df.to_csv(os.path.join(BASE_DIR, "data", "drift_scores.csv"), index=False)
    flagged_df.to_csv(os.path.join(BASE_DIR, "data", "flagged_scores.csv"), index=False)
    print(f"Scoring complete. {len(scores_df)} rows scored.")


def task_generate_reports(**kwargs):
    import sys, json, pandas as pd
    sys.path.insert(0, BASE_DIR)
    from pipeline.report_generator import generate_all_reports

    profiles = pd.read_csv(os.path.join(BASE_DIR, "data", "employee_profiles.csv"))
    flagged = pd.read_csv(os.path.join(BASE_DIR, "data", "flagged_scores.csv"))
    graph = pd.read_csv(os.path.join(BASE_DIR, "data", "graph_metrics.csv")) \
        if os.path.exists(os.path.join(BASE_DIR, "data", "graph_metrics.csv")) else None
    hr = pd.read_csv(os.path.join(BASE_DIR, "data", "hr_events.csv"))

    reports = generate_all_reports(profiles, flagged, graph, hr, only_flagged=False)
    os.makedirs(os.path.join(BASE_DIR, "reports"), exist_ok=True)
    with open(os.path.join(BASE_DIR, "reports", "all_reports.json"), "w") as f:
        json.dump(reports, f, indent=2, default=str)

    print(f"Generated {len(reports)} reports.")


def task_send_alerts(**kwargs):
    """
    In production: send email/Slack alerts to managers for newly flagged employees.
    Here we log to stdout.
    """
    import json
    reports_path = os.path.join(BASE_DIR, "reports", "all_reports.json")
    with open(reports_path) as f:
        reports = json.load(f)

    high_risk = [r for r in reports if r.get("severity") == "high"]
    print(f"HIGH RISK ALERTS: {len(high_risk)} employees")
    for r in high_risk:
        print(f"  → {r['name']} ({r['employee_id']}) | Dept: {r['department']} | Score: {r['latest_composite_score']:.2f}")


# ── Task Definitions ──────────────────────────────────────────────────────────

t1 = PythonOperator(task_id="generate_data", python_callable=task_generate_data, dag=dag)
t2 = PythonOperator(task_id="compute_baselines", python_callable=task_compute_baselines, dag=dag)
t3 = PythonOperator(task_id="score_employees", python_callable=task_score_employees, dag=dag)
t4 = PythonOperator(task_id="generate_reports", python_callable=task_generate_reports, dag=dag)
t5 = PythonOperator(task_id="send_alerts", python_callable=task_send_alerts, dag=dag)

t1 >> t2 >> t3 >> t4 >> t5
