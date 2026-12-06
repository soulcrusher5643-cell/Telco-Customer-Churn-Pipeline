"""Enterprise FastAPI web dashboard for Telecom Churn & Revenue Protection."""

from __future__ import annotations

import argparse
import html
import io
import json
import logging
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from config.settings import PipelineConfig
from src.decision import (
    ACTION_PRIORITY_OUTREACH,
    ACTION_PROACTIVE_ENGAGEMENT,
    ACTION_STANDARD_MONITORING,
    ACTION_TARGETED_DISCOUNT,
)
from src.inference import ensure_trained_bundle, predict_single_customer, score_dataframe
from src.logging_utils import configure_logging

logger = logging.getLogger("telco_churn.web_app")

_ACTION_ORDER = (
    ACTION_PRIORITY_OUTREACH,
    ACTION_TARGETED_DISCOUNT,
    ACTION_PROACTIVE_ENGAGEMENT,
    ACTION_STANDARD_MONITORING,
)

_ACTION_PLAYBOOKS: dict[str, str] = {
    ACTION_PRIORITY_OUTREACH: (
        "Assign a retention specialist within 24 hours; offer a 12-month loyalty credit "
        "or personalized rate-lock plan to protect high monthly recurring revenue."
    ),
    ACTION_TARGETED_DISCOUNT: (
        "Trigger an automated plan-optimization check and targeted term-migration incentive "
        "to stabilize tenure without unnecessary margin erosion."
    ),
    ACTION_PROACTIVE_ENGAGEMENT: (
        "Enroll in auto-pay incentives and recommend security or support add-on bundles "
        "to increase product stickiness."
    ),
    ACTION_STANDARD_MONITORING: (
        "Maintain standard lifecycle communications and monitor billing or usage signals; "
        "no costly discount intervention required."
    ),
}

_DRIVER_LABELS: dict[str, str] = {
    "tenure": "Account Tenure (Months)",
    "MonthlyCharges": "Monthly Recurring Charge",
    "TotalCharges": "Cumulative Billed Spend",
    "avg billed monthly": "Average Realized Monthly Spend",
    "addon count": "Active Add-On Bundle Count",
    "SeniorCitizen": "Senior Citizen Status",
}


class CustomerInput(BaseModel):
    """Validated customer record submitted from the interactive web form or JSON API."""

    customerID: str = Field(default="ACCT-1001", min_length=1)
    gender: Literal["Female", "Male"] = "Female"
    SeniorCitizen: int = Field(default=0, ge=0, le=1)
    Partner: Literal["Yes", "No"] = "No"
    Dependents: Literal["Yes", "No"] = "No"
    tenure: int = Field(default=3, ge=0, le=120)
    PhoneService: Literal["Yes", "No"] = "Yes"
    MultipleLines: Literal["Yes", "No", "No phone service"] = "No"
    InternetService: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = "No"
    OnlineBackup: Literal["Yes", "No", "No internet service"] = "No"
    DeviceProtection: Literal["Yes", "No", "No internet service"] = "No"
    TechSupport: Literal["Yes", "No", "No internet service"] = "No"
    StreamingTV: Literal["Yes", "No", "No internet service"] = "Yes"
    StreamingMovies: Literal["Yes", "No", "No internet service"] = "Yes"
    Contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    PaperlessBilling: Literal["Yes", "No"] = "Yes"
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = "Electronic check"
    MonthlyCharges: float = Field(default=89.5, ge=0.0, le=500.0)
    TotalCharges: str | float | None = Field(default="")


def _format_driver_label(raw_feature: str) -> str:
    if raw_feature in _DRIVER_LABELS:
        return _DRIVER_LABELS[raw_feature]
    prefixes = (
        ("Contract ", "Contract Term: "),
        ("InternetService ", "Internet Service: "),
        ("PaymentMethod ", "Payment Method: "),
        ("tenure bucket ", "Tenure Cohort: "),
        ("PaperlessBilling ", "Paperless Billing: "),
        ("OnlineSecurity ", "Online Security: "),
        ("TechSupport ", "Tech Support: "),
        ("OnlineBackup ", "Online Backup: "),
        ("DeviceProtection ", "Device Protection: "),
        ("StreamingTV ", "Streaming TV: "),
        ("StreamingMovies ", "Streaming Movies: "),
        ("MultipleLines ", "Multiple Lines: "),
        ("PhoneService ", "Phone Service: "),
        ("Partner ", "Partner Status: "),
        ("Dependents ", "Dependents: "),
        ("gender ", "Gender: "),
    )
    for prefix, label in prefixes:
        if raw_feature.startswith(prefix):
            return label + raw_feature[len(prefix) :]
    return raw_feature


def _load_portfolio_snapshot(config: PipelineConfig) -> pd.DataFrame:
    """Load the latest scored retention targets CSV if available."""
    targets_path = Path(config.retention_targets_path)
    if targets_path.exists():
        return pd.read_csv(targets_path)
    return pd.DataFrame(
        columns=[
            config.id_col,
            "tenure",
            "Contract",
            "InternetService",
            "PaymentMethod",
            "MonthlyCharges",
            "churn_probability",
            "monthly_revenue_at_risk",
            "risk_tier",
            "value_tier",
            "retention_action",
        ]
    )


def _badge_for_risk(risk_tier: str) -> str:
    if risk_tier == "High":
        return "badge-high"
    if risk_tier == "Medium":
        return "badge-medium"
    return "badge-low"


def _badge_for_action(action: str) -> str:
    if action == ACTION_PRIORITY_OUTREACH:
        return "badge-high"
    if action == ACTION_TARGETED_DISCOUNT:
        return "badge-target"
    if action == ACTION_PROACTIVE_ENGAGEMENT:
        return "badge-medium"
    return "badge-low"


def _render_web_ui(
    best_model_name: str,
    metrics: dict[str, dict[str, Any]],
    portfolio_df: pd.DataFrame,
    config: PipelineConfig,
) -> str:
    """Build the dark slate/blue enterprise retention intelligence web UI."""
    total_portfolio = len(portfolio_df)
    total_monthly_risk = (
        float(portfolio_df["monthly_revenue_at_risk"].sum()) if total_portfolio else 0.0
    )
    annualized_risk = total_monthly_risk * 12.0
    priority_count = (
        int((portfolio_df["retention_action"] == ACTION_PRIORITY_OUTREACH).sum())
        if total_portfolio
        else 0
    )
    priority_rev = (
        float(
            portfolio_df.loc[
                portfolio_df["retention_action"] == ACTION_PRIORITY_OUTREACH,
                "monthly_revenue_at_risk",
            ].sum()
        )
        if total_portfolio
        else 0.0
    )
    best_m = metrics[best_model_name]

    # Portfolio tier breakdown rows & exposure bars
    tier_rows: list[str] = []
    exposure_bars: list[str] = []
    for action in _ACTION_ORDER:
        sub = (
            portfolio_df[portfolio_df["retention_action"] == action]
            if total_portfolio
            else portfolio_df
        )
        cnt = len(sub)
        share = (100.0 * cnt / total_portfolio) if total_portfolio else 0.0
        rev = float(sub["monthly_revenue_at_risk"].sum()) if cnt else 0.0
        rev_share = (100.0 * rev / total_monthly_risk) if total_monthly_risk else 0.0
        avg_p = float(sub["churn_probability"].mean()) if cnt else 0.0
        tier_rows.append(
            f"""
            <tr>
              <td><span class="badge {_badge_for_action(action)}">{html.escape(action)}</span></td>
              <td class="num">{cnt:,}</td>
              <td class="num">{share:.1f}%</td>
              <td class="num">{100.0 * avg_p:.1f}%</td>
              <td class="num">${rev:,.2f}</td>
            </tr>
            """
        )
        exposure_bars.append(
            f"""
            <div class="exposure-row">
              <div class="exposure-head">
                <span>{html.escape(action)}</span>
                <span class="mono">${rev:,.2f}/mo ({rev_share:.1f}%)</span>
              </div>
              <div class="bar-track"><div class="bar-fill" style="width: {rev_share:.1f}%"></div></div>
            </div>
            """
        )

    # Prioritized portfolio queue rows (top 100)
    queue_rows: list[str] = []
    for idx, row in portfolio_df.head(100).iterrows():
        cid = html.escape(str(row.get(config.id_col, "")))
        contract = html.escape(str(row.get("Contract", "N/A")))
        internet = html.escape(str(row.get("InternetService", "N/A")))
        payment = html.escape(str(row.get("PaymentMethod", "N/A")))
        tenure_v = row.get("tenure", "N/A")
        monthly_v = float(row.get("MonthlyCharges", 0.0))
        prob_v = float(row.get("churn_probability", 0.0))
        rev_v = float(row.get("monthly_revenue_at_risk", 0.0))
        risk_t = str(row.get("risk_tier", "Low"))
        act = str(row.get("retention_action", ACTION_STANDARD_MONITORING))
        search_blob = html.escape(
            f"{cid} {contract} {internet} {payment} {risk_t} {act}".lower()
        )
        queue_rows.append(
            f"""
            <tr data-search="{search_blob}" data-action="{html.escape(act)}" data-risk="{html.escape(risk_t)}">
              <td class="num muted">{int(idx) + 1}</td>
              <td class="mono">{cid}</td>
              <td>{tenure_v}m</td>
              <td>{contract}</td>
              <td>{internet}</td>
              <td class="num">${monthly_v:,.2f}</td>
              <td class="num"><strong>{100.0 * prob_v:.1f}%</strong></td>
              <td class="num">${rev_v:,.2f}</td>
              <td><span class="badge {_badge_for_risk(risk_t)}">{html.escape(risk_t)}</span></td>
              <td><span class="badge {_badge_for_action(act)}">{html.escape(act)}</span></td>
            </tr>
            """
        )

    # Model governance rows
    model_rows: list[str] = []
    for name, m in metrics.items():
        cm = m["confusion_matrix"]
        is_champ = name == best_model_name
        pill = (
            '<span class="badge badge-blue">Champion</span>'
            if is_champ
            else '<span class="badge badge-slate">Challenger</span>'
        )
        model_rows.append(
            f"""
            <tr class="{'row-highlight' if is_champ else ''}">
              <td><strong>{html.escape(name)}</strong> {pill}</td>
              <td class="num">{m['roc_auc']:.4f}</td>
              <td class="num">{m['pr_auc']:.4f}</td>
              <td class="num">{m['f1']:.4f}</td>
              <td class="num">{m['precision']:.4f}</td>
              <td class="num">{m['recall']:.4f}</td>
              <td class="num">{m['accuracy']:.4f}</td>
              <td class="num">{m['cv_roc_auc_mean']:.4f} &plusmn; {m['cv_roc_auc_std']:.4f}</td>
              <td class="mono">TP:{cm['tp']} FP:{cm['fp']} FN:{cm['fn']} TN:{cm['tn']}</td>
            </tr>
            """
        )

    action_options = "\n".join(
        f'<option value="{html.escape(a)}">{html.escape(a)}</option>'
        for a in _ACTION_ORDER
    )
    playbooks_json = json.dumps(_ACTION_PLAYBOOKS)
    portfolio_csv_json = json.dumps(portfolio_df.to_csv(index=False))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Telco Retention Intelligence Suite</title>
  <style>
    :root {{
      --bg-page: #0a101d;
      --bg-surface: #11192c;
      --bg-elevated: #172238;
      --bg-hover: #1e2d4a;
      --border: #263656;
      --text-primary: #e8eef8;
      --text-secondary: #9fb0ca;
      --text-muted: #7083a1;
      --accent-blue: #3b82f6;
      --accent-blue-hover: #2563eb;
      --accent-blue-soft: rgba(59, 130, 246, 0.16);
      --risk-high-bg: rgba(190, 68, 84, 0.18);
      --risk-high-fg: #e5939e;
      --risk-med-bg: rgba(194, 138, 46, 0.18);
      --risk-med-fg: #e2b870;
      --risk-low-bg: rgba(71, 132, 114, 0.18);
      --risk-low-fg: #87c3ad;
      --target-bg: rgba(74, 122, 184, 0.20);
      --target-fg: #8eb8eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 22px 22px 48px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background: var(--bg-page);
      color: var(--text-primary);
      line-height: 1.5;
    }}
    .container {{ max-width: 1360px; margin: 0 auto; }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 16px;
      padding-bottom: 18px;
      margin-bottom: 18px;
      border-bottom: 1px solid var(--border);
    }}
    .brand-eyebrow {{
      font-size: 0.72rem;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      color: #7caef9;
      font-weight: 600;
      margin-bottom: 3px;
    }}
    h1 {{ margin: 0 0 4px; font-size: 1.55rem; font-weight: 600; letter-spacing: -0.01em; }}
    .subtitle {{ margin: 0; color: var(--text-secondary); font-size: 0.89rem; }}
    .header-meta {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .meta-pill {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      padding: 6px 12px;
      border-radius: 6px;
      font-size: 0.8rem;
    }}
    .status-dot {{
      display: inline-block;
      width: 7px;
      height: 7px;
      border-radius: 50%;
      background: #4e9a81;
      margin-right: 6px;
    }}
    .kpi-strip {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(225px, 1fr));
      gap: 14px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 15px 18px;
    }}
    .kpi-label {{
      font-size: 0.73rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 5px;
      font-weight: 600;
    }}
    .kpi-value {{ font-size: 1.52rem; font-weight: 600; color: var(--text-primary); }}
    .kpi-foot {{ font-size: 0.8rem; color: var(--text-secondary); margin-top: 3px; }}
    .nav-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }}
    .tab-btn {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      padding: 9px 16px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 0.87rem;
      font-weight: 500;
    }}
    .tab-btn:hover {{ background: var(--bg-elevated); color: var(--text-primary); }}
    .tab-btn.active {{
      background: var(--accent-blue);
      border-color: var(--accent-blue);
      color: #ffffff;
    }}
    .tab-panel {{ display: none; }}
    .tab-panel.active {{ display: block; }}
    .split-grid {{
      display: grid;
      grid-template-columns: 1.28fr 1fr;
      gap: 20px;
      align-items: start;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: 1.15fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }}
    @media (max-width: 1020px) {{
      .split-grid, .two-col {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      margin-bottom: 20px;
    }}
    h2 {{ margin: 0 0 12px; font-size: 1.05rem; font-weight: 600; }}
    .section-divider {{
      font-size: 0.74rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: #84aef2;
      margin: 14px 0 10px;
      padding-bottom: 5px;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
    }}
    .preset-bar {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 12px;
    }}
    .btn {{
      background: var(--accent-blue);
      color: #ffffff;
      border: 1px solid var(--accent-blue);
      padding: 9px 16px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 0.87rem;
      font-weight: 500;
    }}
    .btn:hover {{ background: var(--accent-blue-hover); }}
    .btn-secondary {{
      background: var(--bg-elevated);
      color: var(--text-primary);
      border: 1px solid var(--border);
      padding: 7px 12px;
      border-radius: 7px;
      cursor: pointer;
      font-size: 0.81rem;
    }}
    .btn-secondary:hover {{ background: var(--bg-hover); }}
    .form-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 11px;
    }}
    .field {{ display: flex; flex-direction: column; gap: 4px; }}
    .field label {{ font-size: 0.77rem; color: var(--text-secondary); font-weight: 500; }}
    .field input, .field select {{
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      color: var(--text-primary);
      padding: 7px 10px;
      border-radius: 6px;
      font-size: 0.84rem;
      outline: none;
    }}
    .field input:focus, .field select:focus {{ border-color: var(--accent-blue); }}
    .submit-row {{ margin-top: 16px; display: flex; align-items: center; gap: 12px; }}
    .kpi-mini-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 11px;
      margin-bottom: 12px;
    }}
    .kpi-box {{
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }}
    .kpi-val {{ font-size: 1.32rem; font-weight: 600; }}
    .gauge-track {{
      width: 100%;
      height: 9px;
      background: #0c1424;
      border: 1px solid var(--border);
      border-radius: 6px;
      overflow: hidden;
      margin: 6px 0 14px;
    }}
    .gauge-fill {{ height: 100%; background: var(--accent-blue); transition: width 0.25s ease; }}
    .action-banner {{
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      border-left: 4px solid var(--accent-blue);
      border-radius: 8px;
      padding: 13px 14px;
      margin-bottom: 12px;
    }}
    .playbook-note {{
      margin: 6px 0 0;
      font-size: 0.83rem;
      color: var(--text-secondary);
    }}
    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 500;
    }}
    .badge-blue {{
      background: var(--accent-blue-soft);
      color: #8cb8f8;
      border: 1px solid rgba(59, 130, 246, 0.35);
    }}
    .badge-slate {{
      background: rgba(100, 116, 139, 0.18);
      color: #b4c2d4;
      border: 1px solid rgba(100, 116, 139, 0.35);
    }}
    .badge-high {{
      background: var(--risk-high-bg);
      color: var(--risk-high-fg);
      border: 1px solid rgba(190, 68, 84, 0.35);
    }}
    .badge-target {{
      background: var(--target-bg);
      color: var(--target-fg);
      border: 1px solid rgba(74, 122, 184, 0.35);
    }}
    .badge-medium {{
      background: var(--risk-med-bg);
      color: var(--risk-med-fg);
      border: 1px solid rgba(194, 138, 46, 0.35);
    }}
    .badge-low {{
      background: var(--risk-low-bg);
      color: var(--risk-low-fg);
      border: 1px solid rgba(71, 132, 114, 0.35);
    }}
    .driver-list {{ list-style: none; padding: 0; margin: 0; }}
    .driver-list li {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      padding: 8px 0;
      border-bottom: 1px solid var(--border);
      font-size: 0.83rem;
    }}
    .driver-list li:last-child {{ border-bottom: none; }}
    .exposure-row {{ margin-bottom: 14px; }}
    .exposure-row:last-child {{ margin-bottom: 0; }}
    .exposure-head {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.83rem;
      margin-bottom: 5px;
    }}
    .bar-track {{
      width: 100%;
      height: 8px;
      background: #0c1424;
      border: 1px solid var(--border);
      border-radius: 5px;
      overflow: hidden;
    }}
    .bar-fill {{ height: 100%; background: var(--accent-blue); border-radius: 5px; }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 12px;
    }}
    .controls input, .controls select {{
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      color: var(--text-primary);
      padding: 8px 11px;
      border-radius: 6px;
      font-size: 0.85rem;
      outline: none;
    }}
    .controls input {{ min-width: 240px; flex: 1; }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
    th, td {{
      padding: 9px 11px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      background: var(--bg-elevated);
      color: var(--text-secondary);
      font-size: 0.75rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }}
    tbody tr:hover {{ background: var(--bg-hover); }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.8rem; }}
    .row-highlight {{ background: rgba(59, 130, 246, 0.08); }}
    .muted {{ color: var(--text-secondary); font-size: 0.83rem; }}
    .error-msg {{
      color: var(--risk-high-fg);
      background: var(--risk-high-bg);
      border: 1px solid rgba(190, 68, 84, 0.35);
      border-radius: 6px;
      padding: 8px 12px;
      font-size: 0.84rem;
      display: none;
      margin-top: 10px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <div class="brand-eyebrow">Revenue Protection &amp; Retention Intelligence</div>
        <h1>Telco Retention Decision Suite</h1>
        <p class="subtitle">Customer churn scoring, commercial offer targeting, and portfolio revenue exposure</p>
      </div>
      <div class="header-meta">
        <span class="meta-pill"><span class="status-dot"></span>Model Ready: <strong>{html.escape(best_model_name)}</strong></span>
        <span class="meta-pill">ROC-AUC: <strong>{best_m['roc_auc']:.4f}</strong></span>
      </div>
    </header>

    <section class="kpi-strip">
      <div class="kpi-card">
        <div class="kpi-label">Evaluated Portfolio</div>
        <div class="kpi-value">{total_portfolio:,}</div>
        <div class="kpi-foot">Out-of-sample scored accounts</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Monthly Revenue at Risk</div>
        <div class="kpi-value">${total_monthly_risk:,.2f}</div>
        <div class="kpi-foot">Annualized exposure: ${annualized_risk:,.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Priority Outreach Accounts</div>
        <div class="kpi-value">{priority_count:,}</div>
        <div class="kpi-foot">${priority_rev:,.2f}/mo protected in top tier</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Churn Capture Rate (Recall)</div>
        <div class="kpi-value">{100.0 * best_m['recall']:.1f}%</div>
        <div class="kpi-foot">PR-AUC: {best_m['pr_auc']:.4f} &middot; F1: {best_m['f1']:.4f}</div>
      </div>
    </section>

    <nav class="nav-bar">
      <button class="tab-btn active" onclick="switchTab('single', this)">Account Risk Calculator</button>
      <button class="tab-btn" onclick="switchTab('portfolio', this)">Executive Portfolio &amp; Queue</button>
      <button class="tab-btn" onclick="switchTab('batch', this)">Batch Portfolio Upload</button>
      <button class="tab-btn" onclick="switchTab('governance', this)">Model Governance &amp; Policy</button>
    </nav>

    <!-- TAB 1: ACCOUNT RISK CALCULATOR -->
    <section id="panel-single" class="tab-panel active">
      <div class="split-grid">
        <div class="card">
          <h2>Account Risk Assessment Input</h2>
          <div class="preset-bar">
            <span class="muted">Quick scenarios:</span>
            <button type="button" class="btn-secondary" onclick="applyPreset('high')">At-Risk Fiber Subscriber</button>
            <button type="button" class="btn-secondary" onclick="applyPreset('medium')">Mid-Tenure DSL Account</button>
            <button type="button" class="btn-secondary" onclick="applyPreset('low')">Long-Term Loyal Subscriber</button>
          </div>

          <form id="customerForm">
            <div class="section-divider">1. Account Profile</div>
            <div class="form-grid">
              <div class="field">
                <label for="customerID">Account ID</label>
                <input id="customerID" name="customerID" type="text" value="ACCT-1001" required />
              </div>
              <div class="field">
                <label for="gender">Gender</label>
                <select id="gender" name="gender">
                  <option value="Female">Female</option>
                  <option value="Male">Male</option>
                </select>
              </div>
              <div class="field">
                <label for="SeniorCitizen">Senior Citizen</label>
                <select id="SeniorCitizen" name="SeniorCitizen">
                  <option value="0">No</option>
                  <option value="1">Yes</option>
                </select>
              </div>
              <div class="field">
                <label for="Partner">Partner</label>
                <select id="Partner" name="Partner">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
              <div class="field">
                <label for="Dependents">Dependents</label>
                <select id="Dependents" name="Dependents">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                </select>
              </div>
              <div class="field">
                <label for="tenure">Tenure (Months)</label>
                <input id="tenure" name="tenure" type="number" min="0" max="120" value="3" required />
              </div>
            </div>

            <div class="section-divider">2. Subscribed Services</div>
            <div class="form-grid">
              <div class="field">
                <label for="PhoneService">Phone Service</label>
                <select id="PhoneService" name="PhoneService">
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>
              <div class="field">
                <label for="MultipleLines">Multiple Lines</label>
                <select id="MultipleLines" name="MultipleLines">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No phone service">No phone service</option>
                </select>
              </div>
              <div class="field">
                <label for="InternetService">Internet Service</label>
                <select id="InternetService" name="InternetService">
                  <option value="Fiber optic">Fiber optic</option>
                  <option value="DSL">DSL</option>
                  <option value="No">No</option>
                </select>
              </div>
              <div class="field">
                <label for="OnlineSecurity">Online Security</label>
                <select id="OnlineSecurity" name="OnlineSecurity">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
              <div class="field">
                <label for="OnlineBackup">Online Backup</label>
                <select id="OnlineBackup" name="OnlineBackup">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
              <div class="field">
                <label for="DeviceProtection">Device Protection</label>
                <select id="DeviceProtection" name="DeviceProtection">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
              <div class="field">
                <label for="TechSupport">Tech Support</label>
                <select id="TechSupport" name="TechSupport">
                  <option value="No">No</option>
                  <option value="Yes">Yes</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
              <div class="field">
                <label for="StreamingTV">Streaming TV</label>
                <select id="StreamingTV" name="StreamingTV">
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
              <div class="field">
                <label for="StreamingMovies">Streaming Movies</label>
                <select id="StreamingMovies" name="StreamingMovies">
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                  <option value="No internet service">No internet service</option>
                </select>
              </div>
            </div>

            <div class="section-divider">3. Contract &amp; Billing Terms</div>
            <div class="form-grid">
              <div class="field">
                <label for="Contract">Contract Type</label>
                <select id="Contract" name="Contract">
                  <option value="Month-to-month">Month-to-month</option>
                  <option value="One year">One year</option>
                  <option value="Two year">Two year</option>
                </select>
              </div>
              <div class="field">
                <label for="PaperlessBilling">Paperless Billing</label>
                <select id="PaperlessBilling" name="PaperlessBilling">
                  <option value="Yes">Yes</option>
                  <option value="No">No</option>
                </select>
              </div>
              <div class="field">
                <label for="PaymentMethod">Payment Method</label>
                <select id="PaymentMethod" name="PaymentMethod">
                  <option value="Electronic check">Electronic check</option>
                  <option value="Mailed check">Mailed check</option>
                  <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                  <option value="Credit card (automatic)">Credit card (automatic)</option>
                </select>
              </div>
              <div class="field">
                <label for="MonthlyCharges">Monthly Charge ($)</label>
                <input id="MonthlyCharges" name="MonthlyCharges" type="number" step="0.01" min="0" value="89.50" required />
              </div>
              <div class="field">
                <label for="TotalCharges">Cumulative Spend ($)</label>
                <input id="TotalCharges" name="TotalCharges" type="text" placeholder="Auto-calculated if blank" value="" />
              </div>
            </div>

            <div class="submit-row">
              <button type="submit" class="btn">Calculate Retention Decision</button>
              <span id="formStatus" class="muted"></span>
            </div>
            <div id="singleError" class="error-msg"></div>
          </form>
        </div>

        <div class="card">
          <h2>Retention Decision Brief</h2>
          <div class="kpi-mini-grid">
            <div class="kpi-box">
              <div class="kpi-label">Churn Risk Score</div>
              <div class="kpi-val" id="outProb">--</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Segment Classification</div>
              <div class="kpi-val" id="outTier" style="font-size: 1.02rem;">--</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Monthly Exposure</div>
              <div class="kpi-val" id="outMonthlyRisk">--</div>
            </div>
            <div class="kpi-box">
              <div class="kpi-label">Annual Exposure</div>
              <div class="kpi-val" id="outAnnualRisk">--</div>
            </div>
          </div>

          <div class="gauge-track"><div id="probGauge" class="gauge-fill" style="width: 0%;"></div></div>

          <div class="action-banner">
            <div class="kpi-label">Recommended Commercial Action</div>
            <div id="outAction" style="font-weight: 600; font-size: 1rem;">Calculating...</div>
            <p id="outPlaybook" class="playbook-note"></p>
          </div>

          <div class="kpi-box" style="margin-bottom: 14px;">
            <div class="kpi-label">Account Commercial Snapshot</div>
            <div id="outEngineered" class="muted">Waiting for calculation...</div>
          </div>

          <div>
            <div class="kpi-label">Primary Risk &amp; Retention Drivers</div>
            <ul id="outDrivers" class="driver-list">
              <li class="muted">Submit the assessment to view drivers.</li>
            </ul>
          </div>
        </div>
      </div>
    </section>

    <!-- TAB 2: EXECUTIVE PORTFOLIO & QUEUE -->
    <section id="panel-portfolio" class="tab-panel">
      <div class="two-col">
        <div class="card" style="margin-bottom: 0;">
          <h2>Monthly Revenue Exposure by Retention Tier</h2>
          {''.join(exposure_bars)}
        </div>
        <div class="card" style="margin-bottom: 0;">
          <h2>Portfolio Segmentation Summary</h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Action Tier</th>
                  <th class="num">Accounts</th>
                  <th class="num">Share</th>
                  <th class="num">Avg Risk</th>
                  <th class="num">Rev / Mo</th>
                </tr>
              </thead>
              <tbody>
                {''.join(tier_rows)}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div class="card">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px;">
          <h2 style="margin: 0;">Prioritized Retention Queue (Top {min(100, total_portfolio):,} Accounts)</h2>
          <button type="button" class="btn-secondary" onclick="downloadPortfolioCsv()">Export Full Queue (CSV)</button>
        </div>
        <div class="controls">
          <input id="queueSearch" type="search" placeholder="Search account ID, contract, internet service, payment method..." />
          <select id="queueActionFilter">
            <option value="">All Retention Actions</option>
            {action_options}
          </select>
          <select id="queueRiskFilter">
            <option value="">All Risk Tiers</option>
            <option value="High">High Risk</option>
            <option value="Medium">Medium Risk</option>
            <option value="Low">Low Risk</option>
          </select>
          <span id="queueCount" class="muted">Showing {min(100, total_portfolio):,} accounts</span>
        </div>
        <div class="table-wrap">
          <table id="queueTable">
            <thead>
              <tr>
                <th class="num">#</th>
                <th>Account ID</th>
                <th>Tenure</th>
                <th>Contract</th>
                <th>Internet</th>
                <th class="num">Monthly ($)</th>
                <th class="num">Churn Risk</th>
                <th class="num">Rev at Risk</th>
                <th>Risk Tier</th>
                <th>Recommended Action</th>
              </tr>
            </thead>
            <tbody>
              {''.join(queue_rows)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: BATCH PORTFOLIO UPLOAD -->
    <section id="panel-batch" class="tab-panel">
      <div class="card">
        <h2>Batch Portfolio Scoring</h2>
        <p class="muted" style="margin-top: 0;">Upload any customer CSV matching the telecom billing schema (labeled or unlabeled). The system scores every account, calculates financial exposure, and ranks priority outreach targets.</p>
        <form id="csvForm" style="display: flex; flex-wrap: wrap; gap: 12px; align-items: center;">
          <input id="csvFile" type="file" accept=".csv" required style="color: var(--text-primary);" />
          <button type="submit" class="btn">Run Portfolio Scoring</button>
          <button type="button" id="downloadCsvBtn" class="btn-secondary" style="display: none;">Download Scored Playbook (CSV)</button>
        </form>
        <div id="batchError" class="error-msg"></div>
      </div>

      <div id="batchResultsCard" class="card" style="display: none;">
        <div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 12px;">
          <h2 style="margin: 0;">Scored Portfolio Results</h2>
          <div id="batchSummary" class="muted"></div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Account ID</th>
                <th>Tenure</th>
                <th>Contract</th>
                <th class="num">Monthly ($)</th>
                <th class="num">Churn Risk</th>
                <th class="num">Rev at Risk ($)</th>
                <th>Risk Tier</th>
                <th>Recommended Action</th>
              </tr>
            </thead>
            <tbody id="batchTableBody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: MODEL GOVERNANCE & POLICY -->
    <section id="panel-governance" class="tab-panel">
      <div class="card">
        <h2>Model Validation &amp; Champion Selection</h2>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Candidate Model</th>
                <th class="num">ROC-AUC</th>
                <th class="num">PR-AUC</th>
                <th class="num">F1</th>
                <th class="num">Precision</th>
                <th class="num">Recall</th>
                <th class="num">Accuracy</th>
                <th class="num">5-Fold CV ROC-AUC</th>
                <th>Confusion Matrix</th>
              </tr>
            </thead>
            <tbody>
              {''.join(model_rows)}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <h2>Commercial Decision Policy &amp; Thresholds</h2>
        <p class="muted" style="margin-top: 0;">
          Accounts are prioritized using a two-dimensional Risk &times; Revenue matrix configured in <code>config/settings.py</code>:
        </p>
        <ul class="driver-list">
          <li><span><strong>High Risk Threshold</strong></span><span class="badge badge-high">&ge; {100.0 * config.high_risk_threshold:.0f}% predicted churn probability</span></li>
          <li><span><strong>Medium Risk Threshold</strong></span><span class="badge badge-medium">{100.0 * config.medium_risk_threshold:.0f}% &ndash; {100.0 * config.high_risk_threshold:.0f}% predicted churn probability</span></li>
          <li><span><strong>High-Value Account Threshold</strong></span><span class="badge badge-blue">MonthlyCharges &ge; ${config.high_value_monthly_charge:.2f}/mo</span></li>
          <li><span><strong>Expected Revenue Exposure</strong></span><span class="mono">churn_probability &times; MonthlyCharges</span></li>
        </ul>
      </div>
    </section>
  </div>

  <script>
    const PLAYBOOKS = {playbooks_json};
    const PORTFOLIO_CSV = {portfolio_csv_json};

    const PRESETS = {{
      high: {{
        customerID: "ACCT-HIGH-01",
        gender: "Female",
        SeniorCitizen: "1",
        Partner: "No",
        Dependents: "No",
        tenure: 2,
        Contract: "Month-to-month",
        PhoneService: "Yes",
        MultipleLines: "Yes",
        InternetService: "Fiber optic",
        OnlineSecurity: "No",
        OnlineBackup: "No",
        DeviceProtection: "No",
        TechSupport: "No",
        StreamingTV: "Yes",
        StreamingMovies: "Yes",
        PaperlessBilling: "Yes",
        PaymentMethod: "Electronic check",
        MonthlyCharges: 96.40,
        TotalCharges: ""
      }},
      medium: {{
        customerID: "ACCT-MED-02",
        gender: "Male",
        SeniorCitizen: "0",
        Partner: "Yes",
        Dependents: "No",
        tenure: 16,
        Contract: "Month-to-month",
        PhoneService: "Yes",
        MultipleLines: "No",
        InternetService: "DSL",
        OnlineSecurity: "Yes",
        OnlineBackup: "No",
        DeviceProtection: "No",
        TechSupport: "No",
        StreamingTV: "No",
        StreamingMovies: "No",
        PaperlessBilling: "Yes",
        PaymentMethod: "Mailed check",
        MonthlyCharges: 54.25,
        TotalCharges: "868.00"
      }},
      low: {{
        customerID: "ACCT-LOYAL-03",
        gender: "Female",
        SeniorCitizen: "0",
        Partner: "Yes",
        Dependents: "Yes",
        tenure: 64,
        Contract: "Two year",
        PhoneService: "Yes",
        MultipleLines: "Yes",
        InternetService: "DSL",
        OnlineSecurity: "Yes",
        OnlineBackup: "Yes",
        DeviceProtection: "Yes",
        TechSupport: "Yes",
        StreamingTV: "Yes",
        StreamingMovies: "Yes",
        PaperlessBilling: "No",
        PaymentMethod: "Credit card (automatic)",
        MonthlyCharges: 82.10,
        TotalCharges: "5254.40"
      }}
    }};

    let lastBatchCsv = "";

    function switchTab(name, btn) {{
      document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      document.getElementById("panel-" + name).classList.add("active");
      btn.classList.add("active");
    }}

    function applyPreset(key) {{
      const preset = PRESETS[key];
      for (const [k, v] of Object.entries(preset)) {{
        const el = document.getElementById(k);
        if (el) el.value = v;
      }}
      submitCustomerForm();
    }}

    function riskBadge(tier) {{
      if (tier === "High") return '<span class="badge badge-high">High Risk</span>';
      if (tier === "Medium") return '<span class="badge badge-medium">Medium Risk</span>';
      return '<span class="badge badge-low">Low Risk</span>';
    }}

    function downloadCsvText(csvText, filename) {{
      const blob = new Blob([csvText], {{ type: "text/csv;charset=utf-8;" }});
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.click();
      URL.revokeObjectURL(url);
    }}

    function downloadPortfolioCsv() {{
      if (PORTFOLIO_CSV) downloadCsvText(PORTFOLIO_CSV, "retention_targets_portfolio.csv");
    }}

    async function submitCustomerForm() {{
      const errBox = document.getElementById("singleError");
      const status = document.getElementById("formStatus");
      errBox.style.display = "none";
      status.textContent = "Scoring account...";

      const form = document.getElementById("customerForm");
      const data = Object.fromEntries(new FormData(form).entries());
      data.SeniorCitizen = Number(data.SeniorCitizen);
      data.tenure = Number(data.tenure);
      data.MonthlyCharges = Number(data.MonthlyCharges);

      try {{
        const resp = await fetch("/api/predict", {{
          method: "POST",
          headers: {{ "Content-Type": "application/json" }},
          body: JSON.stringify(data)
        }});
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.detail || "Assessment failed");

        document.getElementById("outProb").textContent = res.churn_probability_pct.toFixed(1) + "%";
        document.getElementById("outTier").innerHTML = riskBadge(res.risk_tier) + " &middot; " + res.value_tier;
        document.getElementById("outMonthlyRisk").textContent = "$" + res.monthly_revenue_at_risk.toFixed(2);
        document.getElementById("outAnnualRisk").textContent = "$" + res.annualized_revenue_at_risk.toFixed(2);
        document.getElementById("probGauge").style.width = Math.min(Math.max(res.churn_probability_pct, 0), 100) + "%";
        document.getElementById("outAction").textContent = res.retention_action;
        document.getElementById("outPlaybook").textContent = PLAYBOOKS[res.retention_action] || "";

        const ef = res.engineered_features;
        document.getElementById("outEngineered").textContent =
          `Tenure Cohort: ${{ef.tenure_bucket}} | Avg Realized Spend: $${{ef.avg_billed_monthly.toFixed(2)}}/mo | Active Add-Ons: ${{ef.addon_count}} | Cumulative Spend: $${{res.total_charges.toFixed(2)}}`;

        const driversEl = document.getElementById("outDrivers");
        if (res.top_drivers && res.top_drivers.length > 0) {{
          driversEl.innerHTML = res.top_drivers.map(d => {{
            const cls = d.contribution > 0 ? "badge-high" : "badge-low";
            const label = d.display_label || d.feature;
            return `<li><span>${{label}}</span><span class="badge ${{cls}}">${{d.direction}}</span></li>`;
          }}).join("");
        }} else {{
          driversEl.innerHTML = '<li class="muted">Driver breakdown is available when a linear model is champion.</li>';
        }}
        status.textContent = "Assessment updated";
      }} catch (err) {{
        errBox.textContent = err.message;
        errBox.style.display = "block";
        status.textContent = "";
      }}
    }}

    document.getElementById("customerForm").addEventListener("submit", function (e) {{
      e.preventDefault();
      submitCustomerForm();
    }});

    // Portfolio queue live filtering
    (function () {{
      const qInput = document.getElementById("queueSearch");
      const aFilter = document.getElementById("queueActionFilter");
      const rFilter = document.getElementById("queueRiskFilter");
      const qCount = document.getElementById("queueCount");
      const rows = Array.from(document.querySelectorAll("#queueTable tbody tr"));

      function filterQueue() {{
        const q = qInput.value.trim().toLowerCase();
        const act = aFilter.value;
        const risk = rFilter.value;
        let shown = 0;
        for (const row of rows) {{
          const okSearch = !q || (row.dataset.search || "").includes(q);
          const okAct = !act || row.dataset.action === act;
          const okRisk = !risk || row.dataset.risk === risk;
          if (okSearch && okAct && okRisk) {{
            row.style.display = "";
            shown += 1;
          }} else {{
            row.style.display = "none";
          }}
        }}
        qCount.textContent = `Showing ${{shown.toLocaleString()}} of ${{rows.length.toLocaleString()}} accounts`;
      }}

      qInput.addEventListener("input", filterQueue);
      aFilter.addEventListener("change", filterQueue);
      rFilter.addEventListener("change", filterQueue);
    }})();

    document.getElementById("csvForm").addEventListener("submit", async function (e) {{
      e.preventDefault();
      const errBox = document.getElementById("batchError");
      errBox.style.display = "none";
      const fileInput = document.getElementById("csvFile");
      if (!fileInput.files.length) return;

      const formData = new FormData();
      formData.append("file", fileInput.files[0]);

      try {{
        const resp = await fetch("/api/predict-csv", {{ method: "POST", body: formData }});
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.detail || "CSV scoring failed");

        lastBatchCsv = res.csv_content;
        document.getElementById("downloadCsvBtn").style.display = "inline-block";
        document.getElementById("batchSummary").textContent =
          `${{res.total_customers}} accounts scored | Total Monthly Revenue Exposure: $${{res.total_monthly_revenue_at_risk.toFixed(2)}}`;

        const tbody = document.getElementById("batchTableBody");
        tbody.innerHTML = res.preview_rows.map(r => `
          <tr>
            <td class="mono">${{r.customerID}}</td>
            <td>${{r.tenure}}m</td>
            <td>${{r.Contract}}</td>
            <td class="num">$${{Number(r.MonthlyCharges).toFixed(2)}}</td>
            <td class="num"><strong>${{(Number(r.churn_probability) * 100).toFixed(1)}}%</strong></td>
            <td class="num">$${{Number(r.monthly_revenue_at_risk).toFixed(2)}}</td>
            <td>${{riskBadge(r.risk_tier)}}</td>
            <td>${{r.retention_action}}</td>
          </tr>
        `).join("");
        document.getElementById("batchResultsCard").style.display = "block";
      }} catch (err) {{
        errBox.textContent = err.message;
        errBox.style.display = "block";
      }}
    }});

    document.getElementById("downloadCsvBtn").addEventListener("click", function () {{
      if (lastBatchCsv) downloadCsvText(lastBatchCsv, "scored_retention_playbook.csv");
    }});

    submitCustomerForm();
  </script>
</body>
</html>
"""


def create_app(config: PipelineConfig = PipelineConfig()) -> FastAPI:
    """Create and configure the FastAPI application with loaded ML artifacts."""
    configure_logging(log_file=config.log_file_path)
    pipeline, best_model_name, metrics = ensure_trained_bundle(config=config)
    portfolio_df = _load_portfolio_snapshot(config=config)

    app = FastAPI(title="Telco Retention Intelligence Suite")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(_render_web_ui(best_model_name, metrics, portfolio_df, config))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "champion_model": best_model_name}

    @app.post("/api/predict")
    def api_predict(payload: CustomerInput) -> dict[str, Any]:
        try:
            result = predict_single_customer(
                customer_payload=payload.model_dump(),
                pipeline=pipeline,
                config=config,
            )
            for driver in result.get("top_drivers", []):
                driver["display_label"] = _format_driver_label(driver["feature"])
            return result
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/predict-csv")
    async def api_predict_csv(file: UploadFile = File(...)) -> dict[str, Any]:
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        try:
            raw_df = pd.read_csv(io.BytesIO(raw_bytes), dtype={"customerID": "string"})
            prioritized, _ = score_dataframe(raw_df, pipeline=pipeline, config=config)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        preview_records = json.loads(prioritized.head(100).to_json(orient="records"))
        return {
            "total_customers": len(prioritized),
            "total_monthly_revenue_at_risk": round(
                float(prioritized["monthly_revenue_at_risk"].sum()), 2
            ),
            "preview_rows": preview_records,
            "csv_content": prioritized.to_csv(index=False),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the Telco Retention Intelligence Suite web dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
