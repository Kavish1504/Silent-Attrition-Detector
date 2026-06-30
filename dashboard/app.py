"""
Manager Dashboard — Silent Attrition Detector
Fixed: Employee ID passed via URL so View Report opens correct employee directly.
"""

import os
import json
import pandas as pd
import plotly.graph_objects as go
import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc

BASE_DIR = r"E:\silent_attrition_detector"
DATA_DIR = r"E:\silent_attrition_detector\data"
REPORTS_DIR = r"E:\silent_attrition_detector\reports"

def load_data():
    profiles = pd.read_csv(os.path.join(DATA_DIR, "employee_profiles.csv"))
    flagged = pd.read_csv(os.path.join(DATA_DIR, "flagged_scores.csv"))
    graph_metrics = pd.read_csv(os.path.join(DATA_DIR, "graph_metrics.csv"))
    with open(os.path.join(REPORTS_DIR, "all_reports.json")) as f:
        reports = json.load(f)
    return profiles, flagged, graph_metrics, reports

try:
    profiles_df, flagged_df, graph_metrics_df, all_reports = load_data()
    DATA_LOADED = True
except FileNotFoundError:
    DATA_LOADED = False
    profiles_df = pd.DataFrame()
    flagged_df = pd.DataFrame()
    graph_metrics_df = pd.DataFrame()
    all_reports = []

COLOURS = {
    "bg": "#0f1117",
    "card": "#1a1d27",
    "accent": "#6c63ff",
    "high": "#ff4c4c",
    "medium": "#ffaa00",
    "low": "#00c9a7",
    "text": "#e0e0e0",
    "subtext": "#888899",
    "border": "#2a2d3e",
}
SEVERITY_COLOR = {"high": "#ff4c4c", "medium": "#ffaa00", "low": "#00c9a7"}

app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.CYBORG],
    suppress_callback_exceptions=True,
    title="Silent Attrition Detector",
)
server = app.server


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_report(emp_id):
    for r in all_reports:
        if r.get("employee_id") == emp_id:
            return r
    return {}

def make_risk_badge(severity):
    colors = {"high": "#ff4c4c", "medium": "#ffaa00", "low": "#00c9a7"}
    return html.Span(severity.upper(), style={
        "background": colors.get(severity, "#444"), "color": "#fff",
        "padding": "3px 10px", "borderRadius": "12px",
        "fontSize": "11px", "fontWeight": "bold",
    })

def _stat_card(label, value, color):
    return dbc.Col(dbc.Card([dbc.CardBody([
        html.H2(value, style={"color": color, "fontWeight": "bold", "margin": 0}),
        html.P(label, style={"color": COLOURS["subtext"], "margin": 0, "fontSize": "13px"}),
    ])], style={"background": COLOURS["card"], "border": f"1px solid {color}33", "borderRadius": "12px"}), width=3)


# ── Chart builders ────────────────────────────────────────────────────────────

def build_trajectory_chart(emp_id):
    report = get_report(emp_id)
    trajectory = report.get("trajectory_data", [])
    if not trajectory:
        return go.Figure()
    weeks = [t["week"] for t in trajectory]
    scores = [t["composite_score"] for t in trajectory]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weeks, y=scores, mode="lines+markers",
        line=dict(color=COLOURS["accent"], width=2.5), marker=dict(size=6),
        hovertemplate="Week %{x}<br>Score: %{y:.3f}<extra></extra>"))
    fig.add_hline(y=0.45, line_dash="dot", line_color=COLOURS["medium"], opacity=0.6,
                  annotation_text="Medium Risk Threshold", annotation_font_color=COLOURS["medium"])
    fig.add_hline(y=0.70, line_dash="dot", line_color=COLOURS["high"], opacity=0.6,
                  annotation_text="High Risk Threshold", annotation_font_color=COLOURS["high"])
    if report.get("trigger_window_week"):
        fig.add_vline(x=report["trigger_window_week"], line_dash="dash",
                      line_color="#ffaa00", opacity=0.7,
                      annotation_text=f"Shift began Week {report['trigger_window_week']}",
                      annotation_font_color="#ffaa00")
    fig.update_layout(
        paper_bgcolor=COLOURS["card"], plot_bgcolor=COLOURS["card"], font_color=COLOURS["text"],
        xaxis_title="Week", yaxis_title="Composite Disengagement Score",
        yaxis=dict(range=[0, 1.05], gridcolor=COLOURS["border"]),
        xaxis=dict(gridcolor=COLOURS["border"]),
        margin=dict(l=40, r=20, t=20, b=40), showlegend=False,
    )
    return fig

def build_cluster_radar(emp_id):
    report = get_report(emp_id)
    cluster_scores = report.get("drift_scores_by_cluster", {})
    labels = {"communication": "Communication", "meeting": "Meetings",
              "collaboration": "Collaboration", "work_output": "Work Output", "work_pattern": "Work Pattern"}
    cats = list(labels.values())
    vals = [cluster_scores.get(k, 0) for k in labels.keys()]
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor="rgba(108, 99, 255, 0.25)",
        line=dict(color=COLOURS["accent"], width=2),
    ))
    fig.update_layout(
        polar=dict(bgcolor=COLOURS["card"],
            radialaxis=dict(visible=True, range=[0, 1], gridcolor=COLOURS["border"],
                            tickfont=dict(color=COLOURS["subtext"], size=9)),
            angularaxis=dict(gridcolor=COLOURS["border"], tickfont=dict(color=COLOURS["text"]))),
        paper_bgcolor=COLOURS["card"], font_color=COLOURS["text"],
        margin=dict(l=40, r=40, t=20, b=20), showlegend=False,
    )
    return fig

def build_network_chart(emp_id):
    if not DATA_LOADED:
        return go.Figure()
    emp_graph = graph_metrics_df[graph_metrics_df["employee_id"] == emp_id].sort_values("week")
    if emp_graph.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=emp_graph["week"], y=emp_graph["graph_network_size"],
        mode="lines+markers", line=dict(color=COLOURS["low"], width=2), name="Network Size",
        hovertemplate="Week %{x}<br>Collaborators: %{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=emp_graph["week"], y=emp_graph["graph_cross_dept_neighbors"],
        mode="lines", line=dict(color=COLOURS["medium"], width=1.5, dash="dot"), name="Cross-team",
        hovertemplate="Week %{x}<br>Cross-dept: %{y}<extra></extra>"))
    fig.update_layout(
        paper_bgcolor=COLOURS["card"], plot_bgcolor=COLOURS["card"], font_color=COLOURS["text"],
        xaxis_title="Week", yaxis_title="Number of Collaborators",
        xaxis=dict(gridcolor=COLOURS["border"]), yaxis=dict(gridcolor=COLOURS["border"]),
        legend=dict(bgcolor=COLOURS["card"], font_color=COLOURS["subtext"]),
        margin=dict(l=40, r=20, t=10, b=40),
    )
    return fig

def build_heatmap():
    if not DATA_LOADED or flagged_df.empty:
        return go.Figure()
    latest = flagged_df.sort_values("week").groupby("employee_id").last().reset_index()
    cluster_cols = ["drift_communication", "drift_meeting", "drift_collaboration",
                    "drift_work_output", "drift_work_pattern"]
    available = [c for c in cluster_cols if c in latest.columns]
    if not available:
        return go.Figure()
    top = latest.nlargest(20, "composite_score") if "composite_score" in latest.columns else latest.head(20)
    labels = [c.replace("drift_", "").replace("_", " ").title() for c in available]
    fig = go.Figure(data=go.Heatmap(
        z=top[available].values, x=labels, y=top["employee_id"].tolist(),
        colorscale=[[0, "#1a1d27"], [0.5, "#6c63ff"], [1, "#ff4c4c"]],
        zmin=0, zmax=1,
        hovertemplate="Employee: %{y}<br>Cluster: %{x}<br>Drift: %{z:.2f}<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor=COLOURS["bg"], plot_bgcolor=COLOURS["bg"], font_color=COLOURS["text"],
        xaxis=dict(side="top"), margin=dict(l=100, r=20, t=40, b=10), height=500,
    )
    return fig


# ── Layout ────────────────────────────────────────────────────────────────────

SIDEBAR = html.Div([
    html.Div([
        html.H5("🔍 Attrition Detector", style={"color": COLOURS["accent"], "fontWeight": "bold"}),
        html.P("Silent Attrition Detector", style={"color": COLOURS["subtext"], "fontSize": "11px"}),
    ], style={"padding": "20px 16px 10px"}),
    html.Hr(style={"borderColor": COLOURS["border"]}),
    dbc.Nav([
        dbc.NavLink("📊 Overview", href="/", active="exact"),
        dbc.NavLink("🗺️ Heat Map", href="/heatmap", active="exact"),
        dbc.NavLink("👤 Employee Report", href="/report", active="exact"),
    ], vertical=True, pills=True, style={"padding": "0 8px", "gap": "4px"}),
], style={
    "width": "200px", "minHeight": "100vh", "background": COLOURS["card"],
    "borderRight": f"1px solid {COLOURS['border']}",
    "position": "fixed", "top": 0, "left": 0,
})

TOPBAR = html.Div([
    html.H4("Manager Dashboard", style={"margin": 0, "fontWeight": "600"}),
    html.Span("● Live", style={"color": COLOURS["low"], "fontSize": "12px"}),
], style={
    "display": "flex", "justifyContent": "space-between", "alignItems": "center",
    "background": COLOURS["card"], "padding": "14px 24px",
    "borderBottom": f"1px solid {COLOURS['border']}",
    "position": "sticky", "top": 0, "zIndex": 100,
})

app.layout = html.Div([
    dcc.Location(id="url"),
    SIDEBAR,
    html.Div([
        TOPBAR,
        html.Div(id="page-content", style={"padding": "24px"}),
    ], style={"marginLeft": "200px", "minHeight": "100vh", "background": COLOURS["bg"]}),
], style={"fontFamily": "'Inter', sans-serif", "color": COLOURS["text"]})


# ── Page builders ─────────────────────────────────────────────────────────────

def overview_page():
    if not DATA_LOADED:
        return html.Div("Run run_pipeline.py first.", style={"color": COLOURS["high"]})

    total = profiles_df["employee_id"].nunique()
    high = sum(1 for r in all_reports if r.get("severity") == "high")
    medium = sum(1 for r in all_reports if r.get("severity") == "medium")
    low_risk = total - high - medium

    rows = []
    for r in sorted(all_reports, key=lambda x: x.get("latest_composite_score", 0), reverse=True):
        emp_id = r.get("employee_id")
        rows.append(html.Tr([
            html.Td(emp_id, style={"color": COLOURS["subtext"], "fontSize": "12px"}),
            html.Td(r.get("name", ""), style={"fontWeight": "500"}),
            html.Td(r.get("department", "")),
            html.Td(make_risk_badge(r.get("severity", "low"))),
            html.Td(f"{r.get('latest_composite_score', 0):.2f}"),
            html.Td(f"{r.get('num_drifting_clusters', 0)} / 5"),
            html.Td(
                # KEY FIX: Use a link that puts employee ID in the URL
                html.A("View Report", href=f"/report/{emp_id}", style={
                    "background": COLOURS["accent"], "color": "#fff",
                    "padding": "4px 12px", "borderRadius": "8px",
                    "fontSize": "12px", "textDecoration": "none",
                    "cursor": "pointer",
                })
            ),
        ], style={"borderBottom": f"1px solid {COLOURS['border']}"}))

    table = dbc.Table(
        [html.Thead(html.Tr(
            [html.Th(h) for h in ["ID", "Name", "Department", "Risk", "Score", "Clusters", "Action"]],
            style={"color": COLOURS["subtext"], "fontSize": "12px"}
        )), html.Tbody(rows)],
        style={"color": COLOURS["text"]}, hover=True, borderless=True, responsive=True,
    )

    return html.Div([
        dbc.Row([
            _stat_card("Total Employees", str(total), "#6c63ff"),
            _stat_card("High Risk", str(high), COLOURS["high"]),
            _stat_card("Medium Risk", str(medium), COLOURS["medium"]),
            _stat_card("Engaged", str(low_risk), COLOURS["low"]),
        ], className="mb-4"),
        dbc.Card([
            dbc.CardHeader(html.H6("Employee Risk Overview", style={"margin": 0, "color": COLOURS["text"]}),
                           style={"background": COLOURS["card"], "border": f"1px solid {COLOURS['border']}"}),
            dbc.CardBody([table],
                         style={"background": COLOURS["card"], "maxHeight": "450px", "overflowY": "auto"}),
        ], style={"border": f"1px solid {COLOURS['border']}", "borderRadius": "12px"}),
    ])


def heatmap_page():
    return html.Div([dbc.Card([
        dbc.CardHeader(html.H6("Cluster Drift Heat Map — Top 20 At-Risk Employees",
                               style={"margin": 0, "color": COLOURS["text"]}),
                       style={"background": COLOURS["card"], "border": f"1px solid {COLOURS['border']}"}),
        dbc.CardBody([dcc.Graph(figure=build_heatmap(), config={"displayModeBar": False})],
                     style={"background": COLOURS["card"]}),
    ], style={"border": f"1px solid {COLOURS['border']}", "borderRadius": "12px"})])


def report_page(emp_id=None):
    # Default to first employee if none given
    if not emp_id and all_reports:
        emp_id = all_reports[0]["employee_id"]

    report = get_report(emp_id) if emp_id else {}

    options = [{"label": f"{r['name']} ({r['employee_id']})", "value": r["employee_id"]}
               for r in all_reports]

    if not report:
        return html.Div([
            dcc.Dropdown(id="emp-dropdown", options=options, value=emp_id,
                         clearable=False, style={"width": "320px", "color": "#000"}),
            html.P("No report found.", style={"marginTop": "20px"}),
        ])

    # Info strip
    info_strip = dbc.Row([
        dbc.Col(html.Div([
            html.P("Name", style={"color": COLOURS["subtext"], "fontSize": "11px", "margin": 0}),
            html.P(report.get("name"), style={"fontWeight": "600", "margin": 0}),
        ])),
        dbc.Col(html.Div([
            html.P("Department", style={"color": COLOURS["subtext"], "fontSize": "11px", "margin": 0}),
            html.P(report.get("department"), style={"fontWeight": "600", "margin": 0}),
        ])),
        dbc.Col(html.Div([
            html.P("Role", style={"color": COLOURS["subtext"], "fontSize": "11px", "margin": 0}),
            html.P(report.get("role"), style={"fontWeight": "600", "margin": 0}),
        ])),
        dbc.Col(html.Div([
            html.P("Tenure", style={"color": COLOURS["subtext"], "fontSize": "11px", "margin": 0}),
            html.P(f"{report.get('tenure_months')} months", style={"fontWeight": "600", "margin": 0}),
        ])),
        dbc.Col(html.Div([
            html.P("Risk Score", style={"color": COLOURS["subtext"], "fontSize": "11px", "margin": 0}),
            html.P(f"{report.get('latest_composite_score', 0):.2f} / 1.0",
                   style={"fontWeight": "700", "margin": 0,
                          "color": SEVERITY_COLOR.get(report.get("severity", "low"))}),
        ])),
    ], style={"background": COLOURS["card"], "padding": "14px", "borderRadius": "10px",
              "border": f"1px solid {COLOURS['border']}"})

    # Summary
    summary_card = dbc.Card([dbc.CardBody([
        html.H6("90-Day Trajectory", style={"color": COLOURS["subtext"], "fontSize": "12px"}),
        html.P(report.get("trajectory_summary", ""), style={"margin": 0}),
        html.Small(
            f"Shift began: Week {report.get('trigger_window_week')}"
            if report.get("trigger_window_week") else "",
            style={"color": COLOURS["medium"]},
        ),
    ])], style={"background": COLOURS["card"], "border": f"1px solid {COLOURS['border']}",
                "borderRadius": "10px"})

    # Cluster breakdown
    breakdown_items = []
    for cb in report.get("cluster_breakdown", []):
        breakdown_items.append(dbc.Card([dbc.CardBody([
            html.Div([
                html.Span(cb["cluster"], style={"fontWeight": "600", "fontSize": "13px"}),
                html.Span(f"Score: {cb['drift_score']:.2f}",
                          style={"color": COLOURS["high"] if cb["drift_score"] > 0.6 else COLOURS["medium"],
                                 "fontSize": "12px", "fontWeight": "700"}),
            ], style={"display": "flex", "justifyContent": "space-between"}),
            html.Ul([html.Li(s, style={"fontSize": "12px", "color": COLOURS["subtext"]})
                     for s in cb["signals_observed"]],
                    style={"marginTop": "6px", "paddingLeft": "16px"}),
        ])], style={"background": COLOURS["card"], "border": f"1px solid {COLOURS['border']}",
                    "borderRadius": "10px", "marginBottom": "8px"}))

    # Actions
    actions_card = dbc.Card([dbc.CardBody([
        html.H6("Recommended Manager Actions", style={"color": COLOURS["text"], "marginBottom": "10px"}),
        html.Ul([html.Li(a, style={"fontSize": "13px", "marginBottom": "6px"})
                 for a in report.get("recommended_actions", [])],
                style={"paddingLeft": "16px"}),
    ])], style={"background": "#1e2235", "border": f"1px solid {COLOURS['accent']}55",
                "borderRadius": "10px", "marginTop": "8px"})

    return html.Div([
        # Header
        html.Div([
            dcc.Dropdown(id="emp-dropdown", options=options, value=emp_id,
                         clearable=False, style={"width": "320px", "color": "#000"}),
            make_risk_badge(report.get("severity", "low")),
        ], style={"display": "flex", "gap": "16px", "alignItems": "center", "marginBottom": "20px"}),

        info_strip,
        html.Div(style={"marginBottom": "16px"}),
        summary_card,
        html.Div(style={"marginBottom": "16px"}),

        # Charts
        dbc.Row([
            dbc.Col([
                html.P("Engagement Score — 90 Days",
                       style={"color": COLOURS["subtext"], "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(figure=build_trajectory_chart(emp_id),
                          config={"displayModeBar": False}, style={"height": "260px"}),
            ], width=7),
            dbc.Col([
                html.P("Cluster Drift Radar",
                       style={"color": COLOURS["subtext"], "fontSize": "12px", "marginBottom": "4px"}),
                dcc.Graph(figure=build_cluster_radar(emp_id),
                          config={"displayModeBar": False}, style={"height": "260px"}),
            ], width=5),
        ], className="mb-3"),

        dbc.Row([dbc.Col([
            html.P("Collaboration Network — Weekly",
                   style={"color": COLOURS["subtext"], "fontSize": "12px", "marginBottom": "4px"}),
            dcc.Graph(figure=build_network_chart(emp_id),
                      config={"displayModeBar": False}, style={"height": "200px"}),
        ])], className="mb-3"),

        html.H6("Drifting Signal Clusters", style={"marginBottom": "10px"}),
        html.Div(breakdown_items),
        actions_card,
    ])


# ── Master routing callback ───────────────────────────────────────────────────

@app.callback(Output("page-content", "children"), Input("url", "pathname"))
def route(pathname):
    if pathname == "/heatmap":
        return heatmap_page()
    elif pathname and pathname.startswith("/report"):
        # Extract employee ID from URL: /report/EMP_008
        parts = pathname.split("/")
        emp_id = parts[2] if len(parts) > 2 and parts[2] else None
        return report_page(emp_id)
    return overview_page()


# Dropdown change on report page → reload the report page with new employee in URL
@app.callback(
    Output("url", "pathname"),
    Input("emp-dropdown", "value"),
    prevent_initial_call=True,
)
def dropdown_changed(emp_id):
    if emp_id:
        return f"/report/{emp_id}"
    return dash.no_update


if __name__ == "__main__":
    if not DATA_LOADED:
        print("⚠️  Data not found. Run `python run_pipeline.py` first.")
    app.run(debug=True, port=8050)