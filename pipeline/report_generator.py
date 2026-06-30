"""
Report Generator — Silent Attrition Detector
Translates raw drift scores into plain-language manager intervention reports.
Produces: 90-day engagement trajectory, cluster breakdown, trigger window, recommended actions.
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime
from typing import Optional


CLUSTER_LABELS = {
    "communication": "Communication Behaviour",
    "meeting": "Meeting Behaviour",
    "collaboration": "Collaboration & Network",
    "work_output": "Work Output & Code",
    "work_pattern": "Work Pattern & Attendance",
}

CLUSTER_SIGNALS = {
    "communication": [
        "Response time increasing week over week",
        "Initiating fewer conversations",
        "Reply length getting progressively shorter",
        "After-hours communication dropped significantly",
        "No longer engaging with company-wide announcements",
    ],
    "meeting": [
        "Camera usage declining over past 8 weeks",
        "Speaking time in meetings dropped sharply",
        "Consistently joining meetings late",
        "Leaving meetings early more frequently",
        "Skipping optional meetings they previously attended",
    ],
    "collaboration": [
        "Collaborating with fewer unique colleagues",
        "Cross-team interactions dropped",
        "Stopped seeking help or helping others",
        "Tagging teammates far less frequently",
        "Voluntary contributions to others' work declining",
    ],
    "work_output": [
        "Commit frequency declining",
        "Contributions shifting to smaller, safer changes only",
        "Not volunteering to own new features",
        "Code review participation dropped",
        "Documentation and wiki contributions stopped",
    ],
    "work_pattern": [
        "Coming in later and leaving earlier progressively",
        "Idle time between activities increasing",
        "Using fewer internal tools than usual",
        "Increase in sick days, especially Mondays and Fridays",
        "Work pattern becoming significantly narrower",
    ],
}

RECOMMENDED_ACTIONS = {
    "low": [
        "Schedule an informal 1:1 check-in within the next 2 weeks",
        "Ask open-ended questions about workload and team satisfaction",
        "Monitor for further drift over the next 3 weeks before escalating",
    ],
    "medium": [
        "Schedule a dedicated career conversation within 1 week",
        "Review recent project assignments for engagement and ownership",
        "Explore whether compensation, recognition, or growth path is a factor",
        "Consider involving HR as a neutral third party if needed",
    ],
    "high": [
        "Prioritise a candid 1:1 conversation this week",
        "Involve HR immediately for structured retention support",
        "Review whether a role change, team transfer, or project reallocation could re-engage",
        "Do not wait — disengagement at this level typically precedes resignation within 4–6 weeks",
        "Document the conversation and agreed follow-up steps",
    ],
}


def _severity_label(composite_score: float) -> str:
    if composite_score >= 0.70:
        return "high"
    elif composite_score >= 0.45:
        return "medium"
    else:
        return "low"


def _plain_trajectory(scores: list[float]) -> str:
    if len(scores) < 3: #need atleast three week scores to describe a trend
        return "Insufficient data for trend analysis."
    recent = scores[-4:] # Last 4 week scores
    older = scores[-8:-4] if len(scores) >= 8 else scores[:4]
    delta = np.mean(recent) - np.mean(older)
    if delta > 0.10:
        return "Engagement has been declining steadily over the past 4 weeks and shows no sign of recovery."
    elif delta > 0.05:
        return "Engagement is showing a mild but consistent downward trend over the past month."
    elif delta < -0.05:
        return "Engagement appears to be recovering slightly — continue monitoring closely."
    else:
        return "Engagement has been flat at a below-baseline level for several weeks."


def generate_employee_report(
    emp_id: str,
    profiles_df: pd.DataFrame,
    flagged_scores_df: pd.DataFrame,
    graph_metrics_df: Optional[pd.DataFrame] = None,
    hr_events_df: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Generate a complete manager report for one employee.
    Returns a structured dict ready for dashboard rendering.
    """
    profile = profiles_df[profiles_df["employee_id"] == emp_id].iloc[0]
    emp_scores = flagged_scores_df[flagged_scores_df["employee_id"] == emp_id].sort_values("week")

    if emp_scores.empty:
        return {"employee_id": emp_id, "error": "No scoring data available."}

    latest = emp_scores.iloc[-1]
    composite_scores = emp_scores["composite_score"].tolist()
    latest_composite = float(latest["composite_score"])
    severity = _severity_label(latest_composite)

    # Trigger window: first week where flagging occurred
    flagged_rows = emp_scores[emp_scores.get("flagged", pd.Series(False, index=emp_scores.index))]
    trigger_window_week = int(flagged_rows["week"].min()) if not flagged_rows.empty else None

    # Which clusters are currently drifting
    drifting_clusters = []
    drift_scores_by_cluster = {}
    for cluster in CLUSTER_LABELS:
        col = f"drift_{cluster}"
        drift_col = f"drifted_{cluster}"
        if col in latest:
            score = float(latest[col])
            drift_scores_by_cluster[cluster] = round(score, 3)
            if drift_col in latest and latest[drift_col]:
                drifting_clusters.append(cluster)

    # HR events for this employee
    hr_notes = []
    if hr_events_df is not None and not hr_events_df.empty:
        emp_hr = hr_events_df[hr_events_df["employee_id"] == emp_id]
        for _, ev in emp_hr.iterrows():
            hr_notes.append(f"{ev['event_type'].replace('_', ' ').title()} — Week {ev['event_week']}")

    # Build plain-language cluster breakdown
    cluster_breakdown = []
    for cluster in drifting_clusters:
        signals = CLUSTER_SIGNALS.get(cluster, [])
        cluster_breakdown.append({
            "cluster": CLUSTER_LABELS[cluster],
            "drift_score": drift_scores_by_cluster.get(cluster, 0),
            "signals_observed": signals[:3],  # Top 3 most relevant signals
        })

    # 90-day trajectory (last 13 weeks ≈ 3 months)
    trajectory_data = emp_scores[["week", "week_date", "composite_score"]].tail(13).to_dict("records")

    # Network drift (if available)
    network_summary = None
    if graph_metrics_df is not None:
        emp_graph = graph_metrics_df[graph_metrics_df["employee_id"] == emp_id].sort_values("week")
        if not emp_graph.empty:
            baseline_net = emp_graph[emp_graph["week"] <= 4]["graph_network_size"].mean()
            latest_net = emp_graph.iloc[-1]["graph_network_size"]
            change_pct = round(((latest_net - baseline_net) / max(baseline_net, 1)) * 100, 1)
            network_summary = {
                "baseline_network_size": round(baseline_net, 1),
                "current_network_size": int(latest_net),
                "change_pct": change_pct,
                "centrality_score": round(emp_graph.iloc[-1]["graph_degree_centrality"], 3),
            }

    report = {
        "employee_id": emp_id,
        "name": profile["name"],
        "department": profile["department"],
        "role": profile["role"],
        "tenure_months": int(profile["tenure_months"]),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        # Scores
        "latest_composite_score": round(latest_composite, 3),
        "severity": severity,
        "num_drifting_clusters": int(latest["num_drifting_clusters"]),
        "drift_scores_by_cluster": drift_scores_by_cluster,
        # Narrative
        "trajectory_summary": _plain_trajectory(composite_scores),
        "trigger_window_week": trigger_window_week,
        "drifting_clusters": [CLUSTER_LABELS[c] for c in drifting_clusters],
        "cluster_breakdown": cluster_breakdown,
        # Context
        "hr_events": hr_notes,
        "network_summary": network_summary,
        # Actions
        "recommended_actions": RECOMMENDED_ACTIONS[severity],
        # Raw data for charts
        "trajectory_data": trajectory_data,
        "full_score_history": emp_scores[["week", "week_date", "composite_score",
                                          "num_drifting_clusters"]].to_dict("records"),
    }

    return report


def generate_all_reports(
    profiles_df: pd.DataFrame,
    flagged_scores_df: pd.DataFrame,
    graph_metrics_df: Optional[pd.DataFrame] = None,
    hr_events_df: Optional[pd.DataFrame] = None,
    only_flagged: bool = True,
) -> list[dict]:
    """Generate reports for all employees (or only flagged ones)."""
    if only_flagged and "flagged" in flagged_scores_df.columns:
        flagged_emp_ids = flagged_scores_df[flagged_scores_df["flagged"]]["employee_id"].unique()
    else:
        flagged_emp_ids = flagged_scores_df["employee_id"].unique()

    reports = []
    for emp_id in flagged_emp_ids:
        r = generate_employee_report(
            emp_id, profiles_df, flagged_scores_df, graph_metrics_df, hr_events_df
        )
        reports.append(r)

    reports.sort(key=lambda r: r.get("latest_composite_score", 0), reverse=True)
    print(f"Generated {len(reports)} manager reports.")
    return reports


def format_report_text(report: dict) -> str:
    """Format a report as a readable plain-text string."""
    lines = [
        f"╔══ SILENT ATTRITION ALERT ══╗",
        f"Employee    : {report['name']} ({report['employee_id']})",
        f"Department  : {report['department']} | Role: {report['role']}",
        f"Tenure      : {report['tenure_months']} months",
        f"Generated   : {report['generated_at']}",
        f"",
        f"── RISK ASSESSMENT ──────────────────────────────────────",
        f"Severity    : {report['severity'].upper()}",
        f"Score       : {report['latest_composite_score']} / 1.0",
        f"Clusters    : {report['num_drifting_clusters']} / 5 drifting",
        f"",
        f"── TRAJECTORY ───────────────────────────────────────────",
        f"{report['trajectory_summary']}",
    ]

    if report.get("trigger_window_week"):
        lines.append(f"Shift began : Week {report['trigger_window_week']}")

    lines += ["", "── DRIFTING SIGNAL CLUSTERS ─────────────────────────────"]
    for cb in report.get("cluster_breakdown", []):
        lines.append(f"\n  [{cb['cluster']}] — Score: {cb['drift_score']}")
        for sig in cb["signals_observed"]:
            lines.append(f"    • {sig}")

    if report.get("network_summary"):
        ns = report["network_summary"]
        lines += [
            "",
            "── NETWORK SUMMARY ──────────────────────────────────────",
            f"Baseline network size : {ns['baseline_network_size']}",
            f"Current network size  : {ns['current_network_size']}",
            f"Change                : {ns['change_pct']}%",
        ]

    if report.get("hr_events"):
        lines += ["", "── HR EVENTS (Suppression Applied) ──────────────────────"]
        for ev in report["hr_events"]:
            lines.append(f"  • {ev}")

    lines += ["", "── RECOMMENDED MANAGER ACTIONS ──────────────────────────"]
    for action in report.get("recommended_actions", []):
        lines.append(f"  → {action}")

    lines += ["", "═" * 57]
    return "\n".join(lines)


if __name__ == "__main__":
    import sys, json
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
    os.makedirs(REPORTS_DIR, exist_ok=True)

    profiles_df = pd.read_csv(os.path.join(DATA_DIR, "employee_profiles.csv"))
    flagged_df = pd.read_csv(os.path.join(DATA_DIR, "flagged_scores.csv"))
    graph_df = pd.read_csv(os.path.join(DATA_DIR, "graph_metrics.csv")) if os.path.exists(
        os.path.join(DATA_DIR, "graph_metrics.csv")) else None
    hr_df = pd.read_csv(os.path.join(DATA_DIR, "hr_events.csv"))

    reports = generate_all_reports(profiles_df, flagged_df, graph_df, hr_df, only_flagged=False)

    for r in reports[:3]:
        print(format_report_text(r))
        print()

    with open(os.path.join(REPORTS_DIR, "all_reports.json"), "w") as f:
        json.dump(reports, f, indent=2)
    print(f"Reports saved to {REPORTS_DIR}/all_reports.json")
