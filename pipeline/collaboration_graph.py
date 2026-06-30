"""
Collaboration Graph Layer — Silent Attrition Detector
Uses NetworkX to track employee network size and cross-team interaction drift week-over-week.
"""

import numpy as np
import pandas as pd
import networkx as nx
import os
from typing import Optional


class CollaborationGraphEngine:
    """
    Builds a weekly collaboration graph for all employees.
    Tracks: network size, cross-team interactions, centrality, and contribution rates.
    """

    def __init__(self, profiles_df: pd.DataFrame):
        self.profiles = profiles_df.set_index("employee_id")
        self.weekly_graphs: dict[int, nx.Graph] = {}
        self.metrics_df: Optional[pd.DataFrame] = None

    def _build_weekly_graph(self, signals_week: pd.DataFrame, week: int) -> nx.Graph:
        """
        Build a weighted undirected collaboration graph for a single week.
        Edge weight = combined collaboration intensity from signals.
        """
        G = nx.Graph()

        # Add all employees as nodes with department attribute
        for emp_id, row in self.profiles.iterrows():
            G.add_node(emp_id, department=row["department"], role=row["role"])

        employees = signals_week["employee_id"].tolist()

        # Generate edges based on collaboration signals
        # In a real system, this comes from actual Jira/Slack/GitHub data.
        # Here, we simulate plausible interactions based on cross_team_interactions + network_size.
        for i, row in signals_week.iterrows():
            emp_id = row["employee_id"]
            n_collaborators = min(row["network_size"], len(employees) - 1)
            n_cross_team = row["cross_team_interactions"]

            same_dept = [
                e for e in employees
                if e != emp_id and
                self.profiles.loc[e, "department"] == self.profiles.loc[emp_id, "department"]
            ]
            other_dept = [
                e for e in employees
                if e != emp_id and
                self.profiles.loc[e, "department"] != self.profiles.loc[emp_id, "department"]
            ]

            # Within-team connections
            within_n = max(0, int(n_collaborators - n_cross_team))
            if same_dept and within_n > 0:
                selected = np.random.choice(
                    same_dept, size=min(within_n, len(same_dept)), replace=False
                )
                for target in selected:
                    weight = row["voluntary_contributions"] + row["tag_mention_freq"] * 0.1
                    if G.has_edge(emp_id, target):
                        G[emp_id][target]["weight"] += weight
                    else:
                        G.add_edge(emp_id, target, weight=max(0.1, weight))

            # Cross-team connections
            if other_dept and n_cross_team > 0:
                selected = np.random.choice(
                    other_dept, size=min(int(n_cross_team), len(other_dept)), replace=False
                )
                for target in selected:
                    weight = row["help_seeking_rate"] + row["voluntary_contributions"] * 0.5
                    if G.has_edge(emp_id, target):
                        G[emp_id][target]["weight"] += weight
                    else:
                        G.add_edge(emp_id, target, weight=max(0.1, weight))

        return G

    def build_all_graphs(self, signals_df: pd.DataFrame) -> None:
        """Build collaboration graphs for all weeks."""
        print("Building weekly collaboration graphs...")
        for week in sorted(signals_df["week"].unique()):
            week_signals = signals_df[signals_df["week"] == week]
            self.weekly_graphs[week] = self._build_weekly_graph(week_signals, week)
        print(f"Built graphs for {len(self.weekly_graphs)} weeks.")

    def compute_metrics(self, signals_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract per-employee graph metrics for every week.
        Returns DataFrame with network-derived features.
        """
        records = []

        for week, G in self.weekly_graphs.items():
            week_date = signals_df[signals_df["week"] == week]["week_date"].iloc[0]

            # Precompute centrality measures for the week
            degree_centrality = nx.degree_centrality(G) # how connected is the employee compare to everyone else
            betweenness = nx.betweenness_centrality(G, weight="weight", normalized=True) # how well employee forms a bridge b/w two employees
            try:
                eigenvector = nx.eigenvector_centrality(G, weight="weight", max_iter=300) # how well connected are the connections
            except nx.PowerIterationFailedConvergence:
                eigenvector = {n: 0.0 for n in G.nodes()}

            for emp_id in G.nodes():
                neighbors = list(G.neighbors(emp_id))
                neighbor_depts = [
                    self.profiles.loc[n, "department"]
                    for n in neighbors
                    if n in self.profiles.index
                ]
                my_dept = self.profiles.loc[emp_id, "department"] if emp_id in self.profiles.index else "Unknown"

                cross_dept_neighbors = sum(1 for d in neighbor_depts if d != my_dept)
                avg_edge_weight = (
                    np.mean([G[emp_id][n]["weight"] for n in neighbors])
                    if neighbors else 0.0
                )

                records.append({
                    "employee_id": emp_id,
                    "week": week,
                    "week_date": week_date,
                    "graph_network_size": len(neighbors),
                    "graph_cross_dept_neighbors": cross_dept_neighbors,
                    "graph_degree_centrality": round(degree_centrality.get(emp_id, 0), 4),
                    "graph_betweenness_centrality": round(betweenness.get(emp_id, 0), 4),
                    "graph_eigenvector_centrality": round(eigenvector.get(emp_id, 0), 4),
                    "graph_avg_edge_weight": round(avg_edge_weight, 4),
                    "graph_is_isolated": len(neighbors) == 0,
                })

        self.metrics_df = pd.DataFrame(records)
        return self.metrics_df

    def get_network_drift(self, emp_id: str, baseline_weeks: int = 4) -> pd.DataFrame:
        """
        Compute week-over-week network size drift for a single employee.
        Drift = (current_network_size - baseline_avg) / baseline_std
        """
        if self.metrics_df is None:
            raise RuntimeError("Call compute_metrics() first.")

        emp_metrics = self.metrics_df[self.metrics_df["employee_id"] == emp_id].sort_values("week")
        baseline = emp_metrics[emp_metrics["week"] <= baseline_weeks]["graph_network_size"]

        if baseline.empty:
            return emp_metrics

        baseline_mean = baseline.mean()
        baseline_std = baseline.std() if baseline.std() > 0 else 1.0

        emp_metrics = emp_metrics.copy()
        emp_metrics["network_drift_z"] = (
            (emp_metrics["graph_network_size"] - baseline_mean) / baseline_std
        ).round(4)

        return emp_metrics

    # returns employees whose network size has dropped of by more than 50% compared to their baseline
    def get_isolation_risk_employees(self, current_week: int) -> list[str]:
        """Return employees whose network size has dropped >50% from their baseline."""
        if self.metrics_df is None:
            return []

        at_risk = []
        for emp_id in self.metrics_df["employee_id"].unique():
            emp = self.metrics_df[self.metrics_df["employee_id"] == emp_id].sort_values("week")
            baseline = emp[emp["week"] <= 4]["graph_network_size"].mean()
            current = emp[emp["week"] == current_week]["graph_network_size"].values
            if len(current) > 0 and baseline > 0:
                if current[0] < 0.5 * baseline:
                    at_risk.append(emp_id)
        return at_risk

    def export_graph_snapshot(self, week: int) -> dict:
        """Export a graph snapshot for dashboard visualization."""
        G = self.weekly_graphs.get(week)
        if G is None:
            return {}

        nodes = [
            {
                "id": n,
                "department": self.profiles.loc[n, "department"] if n in self.profiles.index else "Unknown",
                "degree": G.degree(n),
            }
            for n in G.nodes()
        ]
        edges = [
            {"source": u, "target": v, "weight": round(d["weight"], 2)}
            for u, v, d in G.edges(data=True)
        ]
        return {"week": week, "nodes": nodes, "edges": edges}


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from data.synthetic_data_generator import generate_all_data

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    data = generate_all_data(output_dir=DATA_DIR)

    graph_engine = CollaborationGraphEngine(data["profiles"])
    graph_engine.build_all_graphs(data["signals"])
    metrics = graph_engine.compute_metrics(data["signals"])

    print(metrics.head(10))
    print(f"Metrics shape: {metrics.shape}")

    metrics.to_csv(os.path.join(DATA_DIR, "graph_metrics.csv"), index=False)
    print("Graph metrics saved.")
