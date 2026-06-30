"""
Synthetic Data Generator — Silent Attrition Detector
Simulates 50 employees over 6 months with 15 planted disengagement cases.
Each employee has realistic behavioural signals across 5 clusters.
"""

import numpy as np
import pandas as pd
from faker import Faker #used to generate realistic data
from datetime import datetime, timedelta
import json
import os
import random

fake=Faker()
np.random.seed(42)
random.seed(42)

NUM_EMPLOYEES = 50
NUM_DISENGAGED = 15
SIM_WEEKS = 26  #6months
START_DATE = datetime(2024, 1, 1)

# Disengagement types
TRIGGER_TYPES=[
    "missed_promotion",
    "team_restructure",
    "new_manager",
    "peer_left",
    "compensation_dispute",
]

#generate realistic profiles for people
def generate_employee_profiles(n: int) -> pd.DataFrame:
    profiles = []
    for i in range(n):
        profile = {
            "employee_id": f"EMP_{i+1:03d}",
            "name": fake.name(),
            "department": random.choice(["Engineering", "Product", "Design", "Marketing", "Sales", "HR"]),
            "role": random.choice(["Senior", "Mid", "Junior", "Lead"]),
            "tenure_months": random.randint(3, 60),
            "join_date": (START_DATE - timedelta(days=random.randint(90, 1800))).strftime("%Y-%m-%d"),
            # Personal behaviour
            "base_response_latency_min": random.uniform(5, 30),#reply time
            "base_msg_initiation_rate": random.uniform(0.3, 0.7),#start convo
            "base_reply_length_words": random.randint(15, 80),#how long is their reply
            "base_camera_on_pct": random.uniform(0.4, 0.95),#how freq they have their camera on in meetings
            "base_speaking_time_min": random.uniform(2, 12),#how many min they speak in meetings
            "base_meeting_punctuality_min": random.uniform(-2, 5),#tone in meetings
            "base_commits_per_week": random.randint(5, 25),#how freq they commit code
            "base_network_size": random.randint(8, 30),#how many unique people they interact with
            "base_login_hour": random.uniform(8.0, 9.5),#at what time they login
            "base_logout_hour": random.uniform(17.0, 19.5),#at what time they logout
            "base_pr_reviews_per_week": random.randint(1, 8),#how many pull request they review
        }
        profiles.append(profile)
    df = pd.DataFrame(profiles)
    return df

#disengage random employees
def assign_disengagement(profiles_df: pd.DataFrame, n_disengaged: int) -> pd.DataFrame:
    df=profiles_df.copy()
    df["is_disengaged"] = False
    df["trigger_type"] = None
    df["trigger_week"] = None
    df["disengagement_intensity"] = None

    disengaged_ids=random.sample(list(df["employee_id"]), n_disengaged)

    for emp_id in disengaged_ids:
        idx = df[df["employee_id"] == emp_id].index[0]
        trigger_week = random.randint(6, 18)  #trigger happens between week 6-18
        df.at[idx, "is_disengaged"]=True
        df.at[idx, "trigger_type"]=random.choice(TRIGGER_TYPES)
        df.at[idx, "trigger_week"]=trigger_week
        df.at[idx, "disengagement_intensity"]=random.uniform(0.5, 1.0)  # 0=mild, 1=severe

    return df


def _drift_factor(week: int, trigger_week: int, intensity: float) -> float:
    """
    Returns a multiplicative drift factor [0, 1].
    Drift begins GRADUALLY after trigger_week and worsens over time.
    """
    if week < trigger_week:
        return 1.0
    weeks_since_trigger = week - trigger_week
    # Sigmoid-shaped slow drift — realistic gradual disengagement
    drift = 1.0 - intensity * (1 / (1 + np.exp(-0.4 * (weeks_since_trigger - 5))))
    return max(0.05, drift)


def _add_noise(value: float, noise_pct: float = 0.08) -> float:
    """Add realistic weekly variation noise."""
    return value * (1 + np.random.normal(0, noise_pct))



def simulate_weekly_signals(profiles_df: pd.DataFrame) -> pd.DataFrame:
    """
    Simulate weekly signals for all 50 employees across 26 weeks.
    Returns a long-format DataFrame: one row per (employee, week).
    """
    records = []

    for _, emp in profiles_df.iterrows():
        eid = emp["employee_id"]
        is_dis = emp["is_disengaged"]
        trigger_week = emp["trigger_week"] if is_dis else None
        intensity = emp["disengagement_intensity"] if is_dis else 0.0

        for week in range(1, SIM_WEEKS + 1):
            week_date = START_DATE + timedelta(weeks=week - 1)

            # Drift factor: 1.0 = fully engaged, lower = disengaged
            df_val = _drift_factor(week, trigger_week, intensity) if is_dis else 1.0

            # Cluster 1: Communication Behaviour
            response_latency = _add_noise(emp["base_response_latency_min"] / df_val)  # latency increases
            msg_initiation_rate = _add_noise(emp["base_msg_initiation_rate"] * df_val)
            reply_length = _add_noise(emp["base_reply_length_words"] * df_val)
            after_hours_msgs = _add_noise(max(0, random.randint(0, 10) * df_val))
            broadcast_engagement = _add_noise(random.uniform(0.5, 1.0) * df_val)

            # Cluster 2: Meeting Behaviour 
            camera_on_pct = min(1.0, _add_noise(emp["base_camera_on_pct"] * df_val))
            speaking_time = max(0, _add_noise(emp["base_speaking_time_min"] * df_val))
            join_latency = _add_noise(emp["base_meeting_punctuality_min"] / max(df_val, 0.1))
            early_dropoff_rate = max(0, _add_noise((1 - df_val) * 0.6))
            optional_meeting_attendance = min(1.0, _add_noise(df_val * 0.9))

            # Cluster 3: Collaboration Graph 
            network_size = max(1, int(_add_noise(emp["base_network_size"] * df_val)))
            cross_team_interactions = max(0, int(_add_noise(network_size * 0.3 * df_val)))
            help_seeking_rate = max(0, _add_noise(0.5 * df_val))
            tag_mention_freq = max(0, _add_noise(random.randint(2, 15) * df_val))
            voluntary_contributions = max(0, int(_add_noise(random.randint(1, 5) * df_val)))

            # Cluster 4: Work Output Texture 
            commits_per_week = max(0, int(_add_noise(emp["base_commits_per_week"] * df_val)))
            avg_commit_size_lines = max(1, int(_add_noise(random.randint(20, 200) * df_val)))
            new_feature_ownership = max(0, _add_noise(df_val * 0.7))
            pr_reviews_per_week = max(0, int(_add_noise(emp["base_pr_reviews_per_week"] * df_val)))
            doc_contributions = max(0, int(_add_noise(random.randint(0, 4) * df_val)))

            # Cluster 5: Work Pattern Anomalies
            login_hour = _add_noise(emp["base_login_hour"] / max(df_val, 0.5))
            logout_hour = _add_noise(emp["base_logout_hour"] * min(df_val + 0.2, 1.0))
            idle_time_pct = max(0, min(1, _add_noise((1 - df_val) * 0.5)))
            tool_usage_breadth = max(1, int(_add_noise(random.randint(4, 12) * df_val)))
            absence_days = max(0, _add_noise((1 - df_val) * 2.5))

            records.append({
                "employee_id": eid,
                "week": week,
                "week_date": week_date.strftime("%Y-%m-%d"),
                "is_disengaged": is_dis,
                "trigger_week": trigger_week,
                "trigger_type": emp["trigger_type"] if is_dis else None,
                "drift_factor": round(df_val, 4),
                # Cluster 1
                "response_latency_min": round(response_latency, 2),
                "msg_initiation_rate": round(msg_initiation_rate, 4),
                "reply_length_words": round(reply_length, 1),
                "after_hours_msgs": max(0, round(after_hours_msgs, 1)),
                "broadcast_engagement": round(broadcast_engagement, 4),
                # Cluster 2
                "camera_on_pct": round(camera_on_pct, 4),
                "speaking_time_min": round(speaking_time, 2),
                "join_latency_min": round(join_latency, 2),
                "early_dropoff_rate": round(early_dropoff_rate, 4),
                "optional_meeting_attendance": round(optional_meeting_attendance, 4),
                # Cluster 3
                "network_size": network_size,
                "cross_team_interactions": cross_team_interactions,
                "help_seeking_rate": round(help_seeking_rate, 4),
                "tag_mention_freq": round(tag_mention_freq, 1),
                "voluntary_contributions": voluntary_contributions,
                # Cluster 4
                "commits_per_week": commits_per_week,
                "avg_commit_size_lines": avg_commit_size_lines,
                "new_feature_ownership": round(new_feature_ownership, 4),
                "pr_reviews_per_week": pr_reviews_per_week,
                "doc_contributions": doc_contributions,
                # Cluster 5
                "login_hour": round(login_hour, 2),
                "logout_hour": round(logout_hour, 2),
                "idle_time_pct": round(idle_time_pct, 4),
                "tool_usage_breadth": tool_usage_breadth,
                "absence_days": round(absence_days, 2),
            })

    return pd.DataFrame(records)


# HR Events

def generate_hr_events(profiles_df: pd.DataFrame) -> pd.DataFrame:
    events = []
    for _, emp in profiles_df.iterrows():
        # ~30% of employees have an HR event during the period
        if random.random() < 0.30:
            events.append({
                "employee_id": emp["employee_id"],
                "event_type": random.choice(["promotion", "role_change", "team_transfer"]),
                "event_week": random.randint(3, 22),
            })
    return pd.DataFrame(events)


# Main Entry

def generate_all_data(output_dir: str = ".") -> dict:
    os.makedirs(output_dir, exist_ok=True)

    print("Generating employee profiles...")
    profiles = generate_employee_profiles(NUM_EMPLOYEES)
    profiles = assign_disengagement(profiles, NUM_DISENGAGED)

    print("Simulating 26 weeks of behavioural signals...")
    signals = simulate_weekly_signals(profiles)

    print("Generating HR events...")
    hr_events = generate_hr_events(profiles)

    # Save
    profiles_path = os.path.join(output_dir, "employee_profiles.csv")
    signals_path = os.path.join(output_dir, "weekly_signals.csv")
    hr_path = os.path.join(output_dir, "hr_events.csv")

    profiles.to_csv(profiles_path, index=False)
    signals.to_csv(signals_path, index=False)
    hr_events.to_csv(hr_path, index=False)

    print(f"Saved: {profiles_path}")
    print(f"Saved: {signals_path}")
    print(f"Saved: {hr_path}")
    print(f"\nTotal employees: {NUM_EMPLOYEES}")
    print(f"Disengaged employees: {NUM_DISENGAGED}")
    print(f"Total signal rows: {len(signals)}")

    return {
        "profiles": profiles,
        "signals": signals,
        "hr_events": hr_events,
    }


if __name__ == "__main__":
    data = generate_all_data(output_dir=os.path.dirname(__file__))
