"""
Drift Scoring Engine — Silent Attrition Detector
LSTM Autoencoder for temporal behavioural anomaly detection.
Produces per-cluster drift scores and a composite disengagement score.

Key rules:
- Uses rolling 10-week window
- Minimum 3 clusters must drift simultaneously to trigger a flag
- Drift must persist for 3+ consecutive weeks
- HR event suppression applied before flagging
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import joblib
import os
from typing import Optional

from pipeline.baseline_engine import CLUSTER_FEATURES, BaselineEngine

SEQUENCE_LEN = 8          # Look-back window for LSTM
DRIFT_THRESHOLD = 1.8     # Z-score magnitude to consider a feature drifted
MIN_DRIFTING_CLUSTERS = 3 # Minimum simultaneous cluster drifts to flag
CONSEC_WEEKS_REQUIRED = 3 # Must drift for this many consecutive weeks


#LSTM Autoencoder

class LSTMAutoencoder(nn.Module):
    """
    Encoder-decoder LSTM. Trained on ENGAGED employee sequences.
    High reconstruction error = anomalous (disengaged) behaviour.
    """

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )

        # Bottleneck
        self.bottleneck = nn.Linear(hidden_size, hidden_size // 2)

        # Decoder
        self.decoder = nn.LSTM(
            input_size=hidden_size // 2,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )

        self.output_layer = nn.Linear(hidden_size, input_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        enc_out, (h, c) = self.encoder(x)
        bottleneck = torch.relu(self.bottleneck(enc_out))
        dec_out, _ = self.decoder(bottleneck)
        return self.output_layer(dec_out)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Mean squared reconstruction error per sample."""
        recon = self.forward(x)
        return torch.mean((x - recon) ** 2, dim=(1, 2))


#Per-Cluster Drift Scorer 

class ClusterDriftScorer:
    """
    One LSTM Autoencoder per cluster.
    Trained on baseline-period sequences of non-disengaged employees.
    """

    def __init__(self, sequence_len: int = SEQUENCE_LEN):
        self.sequence_len = sequence_len
        self.models: dict[str, LSTMAutoencoder] = {}
        self.scalers: dict[str, MinMaxScaler] = {}
        self.thresholds: dict[str, float] = {}  # 95th percentile of training errors

    def _prepare_sequences(
        self,
        feature_matrix: pd.DataFrame,
        cluster: str,
        emp_ids: list[str],
    ) -> np.ndarray:
        """Extract sliding-window sequences for a cluster from given employees."""
        z_cols = [f"z_{f}" for f in CLUSTER_FEATURES[cluster]]
        sequences = []

        for emp_id in emp_ids:
            emp_data = feature_matrix[feature_matrix["employee_id"] == emp_id].sort_values("week")
            vals = emp_data[z_cols].values

            for i in range(len(vals) - self.sequence_len + 1):
                sequences.append(vals[i: i + self.sequence_len])

        return np.array(sequences, dtype=np.float32) if sequences else np.empty((0, self.sequence_len, len(z_cols)))#returns sequence of shape (525,8,5)

    def fit(
        self,
        feature_matrix: pd.DataFrame,
        profiles_df: pd.DataFrame,
        epochs: int = 30,
        batch_size: int = 32,
        lr: float = 1e-3,
    ) -> None:
        """Train one autoencoder per cluster on engaged employee data."""
        engaged_ids = profiles_df[~profiles_df["is_disengaged"]]["employee_id"].tolist()

        for cluster, features in CLUSTER_FEATURES.items():
            print(f"Training LSTM Autoencoder for cluster: {cluster}")
            z_cols = [f"z_{f}" for f in features]
            input_size = len(features)

            seqs = self._prepare_sequences(feature_matrix, cluster, engaged_ids)
            if len(seqs) == 0:
                print(f"  No sequences for {cluster}, skipping.")
                continue

            # Scale sequences
            flat = seqs.reshape(-1, input_size) #(525,8,5)->(4200,5)
            scaler = MinMaxScaler()
            flat_scaled = scaler.fit_transform(flat)
            seqs_scaled = flat_scaled.reshape(seqs.shape)

            self.scalers[cluster] = scaler

            # Train
            tensor = torch.FloatTensor(seqs_scaled) #converts numpy array to pytorch tensor
            dataset = TensorDataset(tensor, tensor)
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

            model = LSTMAutoencoder(input_size=input_size)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            criterion = nn.MSELoss()

            model.train()
            for epoch in range(epochs):
                epoch_loss = 0
                for xb, yb in loader:
                    optimizer.zero_grad()
                    recon = model(xb)
                    loss = criterion(recon, yb)
                    loss.backward() #Backpropagation
                    optimizer.step() #adjusts weight in a direction that reduces error
                    epoch_loss += loss.item()
                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/len(loader):.4f}")

            # Compute training reconstruction errors → set 95th percentile threshold
            model.eval()
            with torch.no_grad():
                errors = model.reconstruction_error(tensor).numpy()
            self.thresholds[cluster] = float(np.percentile(errors, 95))
            self.models[cluster] = model

            print(f"  Threshold (95th pct): {self.thresholds[cluster]:.4f}")

    def score(
        self,
        emp_id: str,
        feature_matrix: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Score an employee across all clusters for every eligible week.
        Returns DataFrame: week, cluster_drift_scores, composite_score, flagged.
        """
        emp_data = feature_matrix[feature_matrix["employee_id"] == emp_id].sort_values("week")
        results = []

        for i in range(self.sequence_len - 1, len(emp_data)):
            row = emp_data.iloc[i]
            week = row["week"]
            cluster_scores = {}
            cluster_drifted = {}

            for cluster, features in CLUSTER_FEATURES.items():
                if cluster not in self.models:
                    cluster_scores[cluster] = 0.0
                    cluster_drifted[cluster] = False
                    continue

                z_cols = [f"z_{f}" for f in features]
                seq = emp_data.iloc[i - self.sequence_len + 1: i + 1][z_cols].values.astype(np.float32)

                # Scale
                scaler = self.scalers[cluster]
                seq_scaled = scaler.transform(seq)
                tensor = torch.FloatTensor(seq_scaled).unsqueeze(0)  # (1, seq_len, features)

                self.models[cluster].eval()
                with torch.no_grad():
                    error = self.models[cluster].reconstruction_error(tensor).item()

                # Normalize: score 0-1 relative to threshold
                norm_score = min(1.0, error / max(self.thresholds[cluster], 1e-8))
                cluster_scores[cluster] = round(norm_score, 4)
                cluster_drifted[cluster] = error > self.thresholds[cluster]

            num_drifting = sum(cluster_drifted.values())
            composite = round(np.mean(list(cluster_scores.values())), 4)

            results.append({
                "employee_id": emp_id,
                "week": week,
                "week_date": row["week_date"],
                **{f"drift_{k}": v for k, v in cluster_scores.items()},
                **{f"drifted_{k}": v for k, v in cluster_drifted.items()},
                "num_drifting_clusters": num_drifting,
                "composite_score": composite,
            })

        return pd.DataFrame(results)

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        for cluster, model in self.models.items():
            torch.save(model.state_dict(), os.path.join(path, f"lstm_{cluster}.pt"))
        joblib.dump(
            {"scalers": self.scalers, "thresholds": self.thresholds},
            os.path.join(path, "cluster_meta.joblib"),
        )
        print(f"Drift scorer saved to {path}")

    def load(self, path: str) -> None:
        meta = joblib.load(os.path.join(path, "cluster_meta.joblib"))
        self.scalers = meta["scalers"]
        self.thresholds = meta["thresholds"]
        for cluster, features in CLUSTER_FEATURES.items():
            model_path = os.path.join(path, f"lstm_{cluster}.pt")
            if os.path.exists(model_path):
                model = LSTMAutoencoder(input_size=len(features))
                model.load_state_dict(torch.load(model_path, map_location="cpu"))
                model.eval()
                self.models[cluster] = model
        print(f"Drift scorer loaded from {path}")


# Disengagement Flag Engine

class DisengagementFlagEngine:
    """
    Applies threshold rules and HR event suppression to produce final flags.
    Rule: 3+ clusters drifting simultaneously for 3+ consecutive weeks.
    """

    def __init__(self, hr_events_df: Optional[pd.DataFrame] = None):
        self.hr_events = hr_events_df  # columns: employee_id, event_week
        self.suppression_weeks = 3

    def _is_suppressed(self, emp_id: str, week: int) -> bool:
        """Return True if this week is within suppression window of an HR event."""
        if self.hr_events is None or self.hr_events.empty:
            return False
        emp_events = self.hr_events[self.hr_events["employee_id"] == emp_id]
        for _, ev in emp_events.iterrows():
            if ev["event_week"] <= week <= ev["event_week"] + self.suppression_weeks:
                return True
        return False

    def apply_flags(self, scores_df: pd.DataFrame) -> pd.DataFrame:
        """
        For each employee, apply consecutive-week rule and HR suppression.
        Returns scores_df with added columns: suppressed, flagged, alert_week.
        """
        result_rows = []

        for emp_id in scores_df["employee_id"].unique():
            emp = scores_df[scores_df["employee_id"] == emp_id].sort_values("week").copy()
            emp["suppressed"] = emp["week"].apply(lambda w: self._is_suppressed(emp_id, w))

            # Rolling consecutive drift check
            consec = 0
            flagged_week = None
            emp["flagged"] = False

            for idx, row in emp.iterrows():
                if row["suppressed"]:
                    consec = 0
                    continue
                if row["num_drifting_clusters"] >= MIN_DRIFTING_CLUSTERS:
                    consec += 1
                    if consec >= CONSEC_WEEKS_REQUIRED and flagged_week is None:
                        flagged_week = row["week"]
                        emp.at[idx, "flagged"] = True
                else:
                    consec = 0

            result_rows.append(emp)

        return pd.concat(result_rows, ignore_index=True)


if __name__ == "__main__":
    import sys
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from data.synthetic_data_generator import generate_all_data
    from baseline_engine import BaselineEngine, build_feature_matrix

    DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
    MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

    data = generate_all_data(output_dir=DATA_DIR)

    baseline = BaselineEngine()
    baseline.fit(data["signals"], data["profiles"])
    baseline.save(os.path.join(MODEL_DIR, "baseline.joblib"))

    fm = build_feature_matrix(data["signals"], baseline)

    scorer = ClusterDriftScorer()
    scorer.fit(fm, data["profiles"], epochs=20)
    scorer.save(os.path.join(MODEL_DIR, "drift_scorer"))

    flag_engine = DisengagementFlagEngine(hr_events_df=data["hr_events"])

    all_scores = []
    for emp_id in baseline.get_all_employee_ids():
        sc = scorer.score(emp_id, fm)
        if not sc.empty:
            all_scores.append(sc)

    scores_df = pd.concat(all_scores, ignore_index=True)
    flagged_df = flag_engine.apply_flags(scores_df)

    print("\nFlagged employees:")
    print(flagged_df[flagged_df["flagged"]][["employee_id", "week", "composite_score"]].head(20))

    scores_df.to_csv(os.path.join(DATA_DIR, "drift_scores.csv"), index=False)
    flagged_df.to_csv(os.path.join(DATA_DIR, "flagged_scores.csv"), index=False)
    print("Scores saved.")
