"""
Tests — Silent Attrition Detector
Covers: data generator, baseline engine, drift scorer, collaboration graph, report generator.
Run with: pytest tests/test_pipeline.py -v
"""

import pytest
import numpy as np
import pandas as pd
import os
import sys
import json
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.synthetic_data_generator import (
    generate_employee_profiles,
    assign_disengagement,
    simulate_weekly_signals,
    generate_hr_events,
    generate_all_data,
    NUM_EMPLOYEES,
    NUM_DISENGAGED,
    SIM_WEEKS,
)
from pipeline.baseline_engine import BaselineEngine, build_feature_matrix, CLUSTER_FEATURES
from pipeline.collaboration_graph import CollaborationGraphEngine
from pipeline.report_generator import (
    generate_employee_report,
    generate_all_reports,
    format_report_text,
    _severity_label,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_data(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("data"))
    return generate_all_data(output_dir=tmp)


@pytest.fixture(scope="module")
def baseline_engine(synthetic_data):
    engine = BaselineEngine()
    engine.fit(synthetic_data["signals"], synthetic_data["profiles"])
    return engine


@pytest.fixture(scope="module")
def feature_matrix(synthetic_data, baseline_engine):
    return build_feature_matrix(synthetic_data["signals"], baseline_engine)


# ── Data Generator Tests ──────────────────────────────────────────────────────

class TestDataGenerator:

    def test_profile_count(self, synthetic_data):
        assert len(synthetic_data["profiles"]) == NUM_EMPLOYEES

    def test_disengaged_count(self, synthetic_data):
        n_dis = synthetic_data["profiles"]["is_disengaged"].sum()
        assert n_dis == NUM_DISENGAGED

    def test_signals_shape(self, synthetic_data):
        expected_rows = NUM_EMPLOYEES * SIM_WEEKS
        assert len(synthetic_data["signals"]) == expected_rows

    def test_signals_columns_present(self, synthetic_data):
        required = [
            "employee_id", "week", "response_latency_min", "camera_on_pct",
            "commits_per_week", "network_size", "login_hour",
        ]
        for col in required:
            assert col in synthetic_data["signals"].columns, f"Missing column: {col}"

    def test_drift_factor_decreases_for_disengaged(self, synthetic_data):
        """Disengaged employees should have lower drift_factor after trigger week."""
        disengaged = synthetic_data["profiles"][synthetic_data["profiles"]["is_disengaged"]]
        for _, emp in disengaged.head(3).iterrows():
            emp_signals = synthetic_data["signals"][
                synthetic_data["signals"]["employee_id"] == emp["employee_id"]
            ].sort_values("week")
            pre = emp_signals[emp_signals["week"] < emp["trigger_week"]]["drift_factor"].mean()
            post = emp_signals[emp_signals["week"] > emp["trigger_week"] + 3]["drift_factor"].mean()
            assert post < pre, f"{emp['employee_id']}: post-trigger drift should be lower"

    def test_no_negative_counts(self, synthetic_data):
        non_neg_cols = ["commits_per_week", "network_size", "absence_days", "camera_on_pct"]
        for col in non_neg_cols:
            assert (synthetic_data["signals"][col] >= 0).all(), f"{col} has negative values"

    def test_hr_events_generated(self, synthetic_data):
        assert len(synthetic_data["hr_events"]) > 0
        assert "employee_id" in synthetic_data["hr_events"].columns
        assert "event_week" in synthetic_data["hr_events"].columns


# ── Baseline Engine Tests ─────────────────────────────────────────────────────

class TestBaselineEngine:

    def test_baselines_computed(self, baseline_engine):
        assert len(baseline_engine.baselines) > 0

    def test_all_features_present(self, baseline_engine):
        emp_id = list(baseline_engine.baselines.keys())[0]
        baseline = baseline_engine.get_baseline(emp_id)
        for cluster, features in CLUSTER_FEATURES.items():
            for feat in features:
                assert feat in baseline, f"Missing feature {feat} in baseline"

    def test_z_score_zero_at_baseline(self, synthetic_data, baseline_engine):
        """Z-score should be near zero for a value at the baseline mean."""
        emp_id = list(baseline_engine.baselines.keys())[0]
        feat = "response_latency_min"
        mean = baseline_engine.baselines[emp_id][feat]["mean"]
        z = baseline_engine.z_score(emp_id, feat, mean)
        assert abs(z) < 1e-6

    def test_save_and_load(self, baseline_engine, tmp_path):
        path = str(tmp_path / "baseline_test.joblib")
        baseline_engine.save(path)
        new_engine = BaselineEngine()
        new_engine.load(path)
        assert set(new_engine.baselines.keys()) == set(baseline_engine.baselines.keys())

    def test_feature_matrix_shape(self, feature_matrix, baseline_engine):
        n_employees = len(baseline_engine.get_all_employee_ids())
        assert len(feature_matrix) > 0
        assert "z_response_latency_min" in feature_matrix.columns

    def test_feature_matrix_no_nan(self, feature_matrix):
        z_cols = [c for c in feature_matrix.columns if c.startswith("z_")]
        assert not feature_matrix[z_cols].isnull().any().any(), "NaN values in feature matrix"


# ── Collaboration Graph Tests ─────────────────────────────────────────────────

class TestCollaborationGraph:

    def test_graph_builds(self, synthetic_data):
        engine = CollaborationGraphEngine(synthetic_data["profiles"])
        engine.build_all_graphs(synthetic_data["signals"])
        assert len(engine.weekly_graphs) == SIM_WEEKS

    def test_metrics_shape(self, synthetic_data):
        engine = CollaborationGraphEngine(synthetic_data["profiles"])
        engine.build_all_graphs(synthetic_data["signals"])
        metrics = engine.compute_metrics(synthetic_data["signals"])
        assert len(metrics) > 0
        assert "graph_network_size" in metrics.columns
        assert "graph_degree_centrality" in metrics.columns

    def test_network_drift_returns_dataframe(self, synthetic_data):
        engine = CollaborationGraphEngine(synthetic_data["profiles"])
        engine.build_all_graphs(synthetic_data["signals"])
        engine.compute_metrics(synthetic_data["signals"])
        emp_id = synthetic_data["profiles"]["employee_id"].iloc[0]
        drift = engine.get_network_drift(emp_id)
        assert isinstance(drift, pd.DataFrame)
        assert "network_drift_z" in drift.columns

    def test_graph_snapshot_keys(self, synthetic_data):
        engine = CollaborationGraphEngine(synthetic_data["profiles"])
        engine.build_all_graphs(synthetic_data["signals"])
        snapshot = engine.export_graph_snapshot(week=5)
        assert "nodes" in snapshot
        assert "edges" in snapshot


# ── Report Generator Tests ────────────────────────────────────────────────────

class TestReportGenerator:

    def test_severity_labels(self):
        assert _severity_label(0.75) == "high"
        assert _severity_label(0.50) == "medium"
        assert _severity_label(0.20) == "low"

    def test_generate_reports_returns_list(self, synthetic_data, feature_matrix, baseline_engine):
        # Build minimal flagged_df for testing
        from pipeline.drift_scoring_engine import ClusterDriftScorer, DisengagementFlagEngine
        scorer = ClusterDriftScorer()
        scorer.fit(feature_matrix, synthetic_data["profiles"], epochs=5)

        all_scores = []
        for emp_id in baseline_engine.get_all_employee_ids()[:5]:
            sc = scorer.score(emp_id, feature_matrix)
            if not sc.empty:
                all_scores.append(sc)

        scores_df = pd.concat(all_scores, ignore_index=True)
        flag_engine = DisengagementFlagEngine(hr_events_df=synthetic_data["hr_events"])
        flagged_df = flag_engine.apply_flags(scores_df)

        reports = generate_all_reports(
            synthetic_data["profiles"], flagged_df, None,
            synthetic_data["hr_events"], only_flagged=False
        )
        assert isinstance(reports, list)
        assert len(reports) > 0

    def test_report_keys_present(self, synthetic_data, feature_matrix, baseline_engine):
        from pipeline.drift_scoring_engine import ClusterDriftScorer, DisengagementFlagEngine
        scorer = ClusterDriftScorer()
        scorer.fit(feature_matrix, synthetic_data["profiles"], epochs=5)

        emp_id = baseline_engine.get_all_employee_ids()[0]
        sc = scorer.score(emp_id, feature_matrix)
        flag_engine = DisengagementFlagEngine()
        flagged_df = flag_engine.apply_flags(sc)

        report = generate_employee_report(
            emp_id, synthetic_data["profiles"], flagged_df
        )
        required_keys = [
            "employee_id", "name", "department", "severity",
            "latest_composite_score", "trajectory_summary",
            "recommended_actions", "trajectory_data",
        ]
        for k in required_keys:
            assert k in report, f"Missing key in report: {k}"

    def test_format_report_text(self, synthetic_data, feature_matrix, baseline_engine):
        from pipeline.drift_scoring_engine import ClusterDriftScorer, DisengagementFlagEngine
        scorer = ClusterDriftScorer()
        scorer.fit(feature_matrix, synthetic_data["profiles"], epochs=5)
        emp_id = baseline_engine.get_all_employee_ids()[0]
        sc = scorer.score(emp_id, feature_matrix)
        flag_engine = DisengagementFlagEngine()
        flagged_df = flag_engine.apply_flags(sc)
        report = generate_employee_report(emp_id, synthetic_data["profiles"], flagged_df)
        text = format_report_text(report)
        assert "SILENT ATTRITION ALERT" in text
        assert emp_id in text


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
