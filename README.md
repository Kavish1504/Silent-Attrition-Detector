# 🔍 Silent Attrition Detector

**Detecting employee disengagement 4–6 weeks before resignation — using behavioural metadata, not message content.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20Autoencoder-ee4c2c)](https://pytorch.org/)
[![Dash](https://img.shields.io/badge/Plotly-Dash-3f4f75)](https://dash.plotly.com/)
[![License](https://img.shields.io/badge/Cost-100%25%20Free-success)]()

---

## The Problem

Every company knows the moment an employee resigns. Almost none of them know when that employee *mentally checked out* — weeks or months earlier, while still showing up and completing tasks.

Replacing an employee costs **50–200% of their annual salary** in rehiring and retraining. This project gives managers a **4–6 week intervention window** before the resignation even forms in the employee's mind, by fusing five behavioural signal clusters into a single anomaly-detection pipeline.

> **Important:** No message content, emotional data, or private communications are ever read. Every signal is metadata the company's existing tools already generate — timestamps, frequencies, counts. Nothing here requires reading what anyone actually said.

---

## How It Works

```
Raw weekly signals (25 features × 26 weeks × 50 employees)
        ↓
Personal baseline (each employee's own first 4 weeks, frozen forever)
        ↓
Z-score feature matrix (deviation from personal normal — never company average)
        ↓
LSTM Autoencoder × 5 (one per signal cluster, trained only on engaged employees)
        ↓
Drift scores (0–1 per cluster, based on reconstruction error vs. 95th-percentile threshold)
        ↓
Flagging rules (≥3 clusters drifting for ≥3 consecutive weeks, with HR-event suppression)
        ↓
Manager report (plain English + recommended actions)
        ↓
Plotly Dash dashboard (risk table, heatmap, individual employee report)
```

### The 5 Signal Clusters

| Cluster | Source (real-world) | Example Signals |
|---|---|---|
| **Communication** | Slack / Teams / Email metadata | Response latency, message initiation rate, reply length |
| **Meetings** | Zoom / Google Meet logs | Camera usage, speaking time, join punctuality, early drop-off |
| **Collaboration** | Jira / GitHub / NetworkX graph | Network size, cross-team interactions, PR reviews |
| **Work Output** | GitHub / GitLab commit history | Commit frequency, commit ambition, feature ownership |
| **Work Patterns** | Login / VPN / productivity logs | Login drift, idle time, tool usage breadth, absences |

### Why an LSTM Autoencoder (not a classifier)?

There's no labeled ground truth for "this employee will resign in 6 weeks." Instead, the model is trained **only on engaged employees** — it learns what normal week-to-week behaviour looks like. When fed a disengaging employee's sequence, it can't reconstruct it accurately, producing a high reconstruction error. That error, normalized against a 95th-percentile threshold, becomes the drift score.

### Why personal baselines instead of a company average?

A developer who commits 3 times a week is not behaving abnormally just because a teammate commits 30 times. Every employee's first 4 weeks become their own frozen baseline — all later weeks are measured only against *themselves*.

### Why require 3 clusters + 3 consecutive weeks?

A single cluster dipping for one week could just be a focused deep-work sprint or a vacation. Requiring simultaneous drift across ≥3 of 5 clusters, sustained for ≥3 consecutive weeks, filters out noise while still catching genuine disengagement early. HR events (promotions, role changes, transfers) suppress scoring for 3 weeks afterward, so legitimate life changes are never mistaken for disengagement.

---

## Demo

| Overview | Cluster Heatmap | Individual Report |
|---|---|---|
| Risk-sorted employee table | Drift intensity across top 20 at-risk employees | 90-day trajectory, cluster radar, network graph, recommended actions |

The employee report page shows:
- A **90-day engagement trajectory** with risk thresholds and a marker for when the shift began
- A **cluster drift radar** showing exactly which of the 5 behavioural areas are drifting
- A **collaboration network chart** tracking how isolated the employee is becoming
- **Plain-language recommended actions**, calibrated to severity (low / medium / high)

---

## Tech Stack

| Component | Technology |
|---|---|
| Anomaly Detection | LSTM Autoencoder (PyTorch) |
| Collaboration Graph | NetworkX (weighted, weekly snapshots) |
| Dashboard | Plotly Dash + Dash Bootstrap Components |
| Pipeline Scheduling | Apache Airflow (weekly batch DAG) |
| Data | Synthetic — 50 employees × 26 weeks, 15 planted disengagement cases |
| Cost | **$0 — fully open source** |

---

## Project Structure

```
silent_attrition_detector/
├── data/
│   └── synthetic_data_generator.py    # Simulates 50 employees × 26 weeks
├── pipeline/
│   ├── baseline_engine.py             # Personal 4-week baseline + z-score matrix
│   ├── drift_scoring_engine.py        # LSTM Autoencoder + flagging engine
│   ├── collaboration_graph.py         # NetworkX weekly collaboration graphs
│   ├── report_generator.py            # Plain-language manager reports
│   └── airflow_dag.py                 # Weekly scheduling DAG
├── dashboard/
│   └── app.py                         # Plotly Dash dashboard (3 pages)
├── tests/
│   └── test_pipeline.py               # Pytest suite
├── run_pipeline.py                    # Single entry point — run this first
└── requirements.txt
```

---

## Quick Start

```bash
git clone https://github.com/<your-username>/silent-attrition-detector.git
cd silent-attrition-detector
pip install -r requirements.txt
```

> Requires Python 3.10+ (64-bit). On Linux/macOS append `--break-system-packages` to pip if needed.

**Run the full pipeline** (generates data, trains 5 LSTMs, scores all employees, builds reports — ~3–8 minutes):

```bash
python run_pipeline.py
```

**Launch the dashboard:**

```bash
python dashboard/app.py
```

Open **http://localhost:8050**

**Run tests:**

```bash
pytest tests/test_pipeline.py -v
```

---

## Flagging Logic

```python
flagged = (
    num_drifting_clusters >= 3          # at least 3 of 5 clusters
    and consecutive_weeks  >= 3          # sustained for 3+ weeks
    and not suppressed_by_hr_event       # no promotion/transfer/role change in last 3 weeks
)
```

New employees (tenure < 2 months) are excluded from scoring for their first 8 weeks.

---

## From Synthetic to Production

This project uses synthetic data because real employee behavioural data is private and inaccessible for a portfolio project — every signal cluster maps directly to a real API:

| Cluster | Production Data Source |
|---|---|
| Communication | Slack API / Microsoft Graph API |
| Meetings | Zoom API / Google Calendar API |
| Work Output | GitHub API / GitLab API |
| Collaboration | Jira API / Linear API |
| Work Patterns | Okta / Active Directory login logs |

The Airflow DAG (`pipeline/airflow_dag.py`) is structured to run this exact pipeline weekly in production — only the data source changes; baseline computation, LSTM scoring, flagging, and reporting stay identical.

---

## License

MIT — free to use, modify, and build on.