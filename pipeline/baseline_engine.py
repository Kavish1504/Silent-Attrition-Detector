"""
Baseline Engine — Silent Attrition Detector
Computes each employee's personal behavioural baseline from their first 4 weeks.
Baseline is frozen once computed and never updated mid-scoring.
"""

import numpy as np
import pandas as pd
import joblib
import os

# Features used per cluster
CLUSTER_FEATURES = {
    "communication": [
        "response_latency_min",
        "msg_initiation_rate",
        "reply_length_words",
        "after_hours_msgs",
        "broadcast_engagement",
    ],
    "meeting": [
        "camera_on_pct",
        "speaking_time_min",
        "join_latency_min",
        "early_dropoff_rate",
        "optional_meeting_attendance",
    ],
    "collaboration": [
        "network_size",
        "cross_team_interactions",
        "help_seeking_rate",
        "tag_mention_freq",
        "voluntary_contributions",
    ],
    "work_output": [
        "commits_per_week",
        "avg_commit_size_lines",
        "new_feature_ownership",
        "pr_reviews_per_week",
        "doc_contributions",
    ],
    "work_pattern": [
        "login_hour",
        "logout_hour",
        "idle_time_pct",
        "tool_usage_breadth",
        "absence_days",
    ],
}

ALL_FEATURES = [f for feats in CLUSTER_FEATURES.values() for f in feats]
BASELINE_WEEKS = 4   # First 4 weeks used to compute baseline
EXCLUSION_WEEKS = 8  # New employees excluded for first 8 weeks


class BaselineEngine:
    """
    Computes and stores each employee's personal behavioural baseline.
    Only employees with >= BASELINE_WEEKS weeks of data receive a baseline.
    """

    def __init__(self):
        self.baselines: dict[str, dict] = {}   # emp_id -> {feature: {mean, std}}
        self.cluster_baselines: dict[str, dict] = {}  # emp_id -> {cluster: {mean, std per feature}}

    def fit(self, signals_df: pd.DataFrame, profiles_df: pd.DataFrame) -> None:
        """
        Compute baselines for all eligible employees.
        Excludes employees with tenure < EXCLUSION_WEEKS at simulation start.
        """
        eligible = profiles_df[profiles_df["tenure_months"] >= 2]["employee_id"].tolist()

        for emp_id in eligible:
            emp_signals = signals_df[
                (signals_df["employee_id"] == emp_id) &
                (signals_df["week"] <= BASELINE_WEEKS)
            ]

            if len(emp_signals) < BASELINE_WEEKS:
                continue  # Not enough data

            self.baselines[emp_id] = {}
            self.cluster_baselines[emp_id] = {}

            for cluster, features in CLUSTER_FEATURES.items():
                self.cluster_baselines[emp_id][cluster] = {}
                for feat in features:
                    vals = emp_signals[feat].values
                    mean = float(np.mean(vals))
                    std = float(np.std(vals)) if np.std(vals) > 0 else 1e-6
                    self.baselines[emp_id][feat] = {"mean": mean, "std": std}
                    self.cluster_baselines[emp_id][cluster][feat] = {"mean": mean, "std": std}

        print(f"Baselines computed for {len(self.baselines)} employees.")

    def get_baseline(self, emp_id: str) -> dict | None:
        return self.baselines.get(emp_id)

    def get_cluster_baseline(self, emp_id: str, cluster: str) -> dict | None:
        return self.cluster_baselines.get(emp_id, {}).get(cluster)

    def z_score(self, emp_id: str, feature: str, value: float) -> float:
        """Compute z-score of a value relative to the employee's personal baseline."""
        baseline = self.baselines.get(emp_id)
        if baseline is None or feature not in baseline:
            return 0.0
        mean = baseline[feature]["mean"]
        std = baseline[feature]["std"]
        return (value - mean) / std

    def cluster_z_scores(self, emp_id: str, week_row: pd.Series, cluster: str) -> list[float]:
        """Return list of z-scores for all features in a cluster for a given week."""
        features = CLUSTER_FEATURES[cluster]
        return [self.z_score(emp_id, f, week_row[f]) for f in features]

    def save(self, path: str) -> None:
        joblib.dump({"baselines": self.baselines, "cluster_baselines": self.cluster_baselines}, path)
        print(f"Baseline saved to {path}")

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self.baselines = data["baselines"]
        self.cluster_baselines = data["cluster_baselines"]
        print(f"Baseline loaded from {path}")

    def get_all_employee_ids(self) -> list[str]:
        return list(self.baselines.keys())


def build_feature_matrix(
    signals_df: pd.DataFrame,
    baseline_engine: BaselineEngine,
    rolling_window: int = 10,
) -> pd.DataFrame:
    """
    Build a z-score normalized feature matrix for the drift scoring engine.
    Uses rolling 10-week window. Post-baseline weeks only.
    """
    records = []
    for emp_id in baseline_engine.get_all_employee_ids():
        emp_signals = signals_df[
            (signals_df["employee_id"] == emp_id) &
            (signals_df["week"] > BASELINE_WEEKS)
        ].sort_values("week")

        for i, (_, row) in enumerate(emp_signals.iterrows()):
            week = row["week"]
            # Rolling window: last 10 weeks ending at current week
            window_start = max(BASELINE_WEEKS + 1, week - rolling_window + 1)
            window = emp_signals[
                (emp_signals["week"] >= window_start) &
                (emp_signals["week"] <= week)
            ]

            z_scores = {}
            for cluster, features in CLUSTER_FEATURES.items():
                for feat in features:
                    z = baseline_engine.z_score(emp_id, feat, window[feat].mean())
                    z_scores[f"z_{feat}"] = round(z, 4)

            records.append({
                "employee_id": emp_id,
                "week": week,
                "week_date": row["week_date"],
                "is_disengaged": row["is_disengaged"],
                "trigger_week": row["trigger_week"],
                **z_scores,
            })

    return pd.DataFrame(records)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from data.synthetic_data_generator import generate_all_data

    data = generate_all_data(output_dir=os.path.join(os.path.dirname(__file__), "..", "data"))

    engine = BaselineEngine()
    engine.fit(data["signals"], data["profiles"])

    feature_matrix = build_feature_matrix(data["signals"], engine)
    print(feature_matrix.head())
    print(f"Feature matrix shape: {feature_matrix.shape}")

    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "models"), exist_ok=True)
    engine.save(os.path.join(os.path.dirname(__file__), "..", "models", "baseline.joblib"))
