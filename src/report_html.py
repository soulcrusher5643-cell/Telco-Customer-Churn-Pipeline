"""Self-contained dark slate/blue executive HTML business report generator."""

from __future__ import annotations

import html
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config.settings import PipelineConfig
from src.decision import (
    ACTION_PRIORITY_OUTREACH,
    ACTION_PROACTIVE_ENGAGEMENT,
    ACTION_STANDARD_MONITORING,
    ACTION_TARGETED_DISCOUNT,
)

logger = logging.getLogger("telco_churn.report_html")


_ACTION_ORDER = (
    ACTION_PRIORITY_OUTREACH,
    ACTION_TARGETED_DISCOUNT,
    ACTION_PROACTIVE_ENGAGEMENT,
    ACTION_STANDARD_MONITORING,
)


def _badge_class_for_risk(risk_tier: str) -> str:
    if risk_tier == "High":
        return "badge-high"
    if risk_tier == "Medium":
        return "badge-medium"
    return "badge-low"


def _badge_class_for_action(action: str) -> str:
    if action == ACTION_PRIORITY_OUTREACH:
        return "badge-high"
    if action == ACTION_TARGETED_DISCOUNT:
        return "badge-target"
    if action == ACTION_PROACTIVE_ENGAGEMENT:
        return "badge-medium"
    return "badge-low"


def generate_business_report(
    retention_targets: pd.DataFrame,
    model_metrics: dict[str, dict[str, Any]],
    best_model_name: str,
    output_path: Path | str = PipelineConfig().html_report_path,
    config: PipelineConfig = PipelineConfig(),
    dataset_source_note: str = "Official / Provided CSV",
) -> Path:
    """Render a self-contained HTML retention & model comparison dashboard.

    Args:
        retention_targets: Prioritized customer retention DataFrame from
            :func:`src.decision.assign_retention_actions`.
        model_metrics: Mapping of model name to evaluation metrics dictionary.
        best_model_name: Name of the winning model selected by ROC-AUC.
        output_path: Destination HTML path.
        config: Pipeline configuration.
        dataset_source_note: Human-readable label indicating data provenance.

    Returns:
        Path to the generated HTML report.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    total_customers = len(retention_targets)
    total_monthly_risk = float(retention_targets["monthly_revenue_at_risk"].sum())
    annualized_risk = total_monthly_risk * 12.0
    high_risk_count = int((retention_targets["risk_tier"] == "High").sum())
    priority_count = int(
        (retention_targets["retention_action"] == ACTION_PRIORITY_OUTREACH).sum()
    )
    best_metrics = model_metrics[best_model_name]

    # Build model comparison rows
    model_rows_html: list[str] = []
    for model_name, m in model_metrics.items():
        is_best = model_name == best_model_name
        cm = m["confusion_matrix"]
        champ_pill = (
            '<span class="badge badge-blue">Champion</span>'
            if is_best
            else '<span class="badge badge-slate">Baseline</span>'
        )
        auc_pct = min(max(m["roc_auc"] * 100.0, 0.0), 100.0)
        model_rows_html.append(
            f"""
            <tr class="{'row-highlight' if is_best else ''}">
              <td><strong>{html.escape(model_name)}</strong> {champ_pill}</td>
              <td>
                <div class="bar-cell">
                  <span>{m['roc_auc']:.4f}</span>
                  <div class="bar-track"><div class="bar-fill" style="width: {auc_pct:.1f}%"></div></div>
                </div>
              </td>
              <td>{m['pr_auc']:.4f}</td>
              <td>{m['f1']:.4f}</td>
              <td>{m['precision']:.4f}</td>
              <td>{m['recall']:.4f}</td>
              <td>{m['accuracy']:.4f}</td>
              <td>{m['cv_roc_auc_mean']:.4f} &plusmn; {m['cv_roc_auc_std']:.4f}</td>
              <td class="mono">TP:{cm['tp']} FP:{cm['fp']} FN:{cm['fn']} TN:{cm['tn']}</td>
            </tr>
            """
        )

    # Build retention tier summary rows and visual exposure bars
    tier_rows_html: list[str] = []
    tier_visual_bars_html: list[str] = []
    for action in _ACTION_ORDER:
        subset = retention_targets[retention_targets["retention_action"] == action]
        count = len(subset)
        share = (100.0 * count / total_customers) if total_customers else 0.0
        rev_risk = float(subset["monthly_revenue_at_risk"].sum()) if count else 0.0
        rev_share = (100.0 * rev_risk / total_monthly_risk) if total_monthly_risk else 0.0
        avg_prob = float(subset["churn_probability"].mean()) if count else 0.0
        tier_rows_html.append(
            f"""
            <tr>
              <td><span class="badge {_badge_class_for_action(action)}">{html.escape(action)}</span></td>
              <td class="num">{count:,}</td>
              <td class="num">
                <div class="bar-cell">
                  <span>{share:.1f}%</span>
                  <div class="bar-track"><div class="bar-fill bar-fill-muted" style="width: {share:.1f}%"></div></div>
                </div>
              </td>
              <td class="num">{100.0 * avg_prob:.1f}%</td>
              <td class="num">${rev_risk:,.2f}</td>
            </tr>
            """
        )
        tier_visual_bars_html.append(
            f"""
            <div class="exposure-row">
              <div class="exposure-head">
                <span>{html.escape(action)}</span>
                <span class="mono">${rev_risk:,.2f}/mo ({rev_share:.1f}%)</span>
              </div>
              <div class="bar-track"><div class="bar-fill" style="width: {rev_share:.1f}%"></div></div>
            </div>
            """
        )

    # Build prioritized customer table rows (top N)
    top_df = retention_targets.head(config.report_top_n_customers)
    customer_rows_html: list[str] = []
    for idx, row in top_df.iterrows():
        cid = html.escape(str(row.get(config.id_col, "")))
        contract = html.escape(str(row.get("Contract", "N/A")))
        internet = html.escape(str(row.get("InternetService", "N/A")))
        payment = html.escape(str(row.get("PaymentMethod", "N/A")))
        tenure_val = row.get("tenure", "N/A")
        monthly_val = float(row.get("MonthlyCharges", 0.0))
        prob_val = float(row.get("churn_probability", 0.0))
        rev_risk_val = float(row.get("monthly_revenue_at_risk", 0.0))
        risk_tier = str(row.get("risk_tier", "Low"))
        action = str(row.get("retention_action", ACTION_STANDARD_MONITORING))
        search_blob = html.escape(
            f"{cid} {contract} {internet} {payment} {risk_tier} {action}".lower()
        )

        customer_rows_html.append(
            f"""
            <tr data-search="{search_blob}" data-action="{html.escape(action)}" data-risk="{html.escape(risk_tier)}">
              <td class="num muted">{int(idx) + 1}</td>
              <td class="mono">{cid}</td>
              <td>{tenure_val}m</td>
              <td>{contract}</td>
              <td>{internet}</td>
              <td>{payment}</td>
              <td class="num">${monthly_val:,.2f}</td>
              <td class="num"><strong>{100.0 * prob_val:.1f}%</strong></td>
              <td class="num">${rev_risk_val:,.2f}</td>
              <td><span class="badge {_badge_class_for_risk(risk_tier)}">{html.escape(risk_tier)}</span></td>
              <td><span class="badge {_badge_class_for_action(action)}">{html.escape(action)}</span></td>
            </tr>
            """
        )

    action_options = "\n".join(
        f'<option value="{html.escape(a)}">{html.escape(a)}</option>'
        for a in _ACTION_ORDER
    )
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Telco Customer Churn Retention &amp; Offer Targeting Report</title>
  <style>
    :root {{
      --bg-page: #0b1220;
      --bg-surface: #131d31;
      --bg-elevated: #1a2740;
      --bg-hover: #213252;
      --border: #2a3b5c;
      --text-primary: #e6edf7;
      --text-secondary: #9fb0ca;
      --text-muted: #7386a4;
      --accent-blue: #3b82f6;
      --accent-blue-soft: rgba(59, 130, 246, 0.16);
      --accent-slate: #64748b;
      --risk-high-bg: rgba(190, 68, 84, 0.18);
      --risk-high-fg: #e28a96;
      --risk-med-bg: rgba(194, 138, 46, 0.18);
      --risk-med-fg: #dfb46b;
      --risk-low-bg: rgba(71, 132, 114, 0.18);
      --risk-low-fg: #84bfa9;
      --target-bg: rgba(74, 122, 184, 0.20);
      --target-fg: #8eb8eb;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 24px 48px;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      background-color: var(--bg-page);
      color: var(--text-primary);
      line-height: 1.5;
    }}
    .container {{
      max-width: 1320px;
      margin: 0 auto;
    }}
    header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      padding-bottom: 20px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0 0 6px;
      font-size: 1.65rem;
      font-weight: 600;
      letter-spacing: -0.01em;
    }}
    .subtitle {{
      margin: 0;
      color: var(--text-secondary);
      font-size: 0.92rem;
    }}
    .meta-pills {{
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
    }}
    .meta-pill {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      color: var(--text-secondary);
      padding: 5px 11px;
      border-radius: 6px;
      font-size: 0.8rem;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
      gap: 16px;
      margin-bottom: 24px;
    }}
    .card {{
      background: var(--bg-surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 18px 20px;
      margin-bottom: 20px;
    }}
    .kpi-card {{
      margin-bottom: 0;
    }}
    .kpi-label {{
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 1.65rem;
      font-weight: 600;
      color: var(--text-primary);
      margin-bottom: 4px;
    }}
    .kpi-foot {{
      font-size: 0.82rem;
      color: var(--text-secondary);
    }}
    h2 {{
      margin: 0 0 14px;
      font-size: 1.1rem;
      font-weight: 600;
      color: var(--text-primary);
    }}
    .table-wrap {{
      overflow-x: auto;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.87rem;
    }}
    th, td {{
      padding: 10px 12px;
      text-align: left;
      border-bottom: 1px solid var(--border);
      white-space: nowrap;
    }}
    th {{
      color: var(--text-secondary);
      font-weight: 600;
      font-size: 0.78rem;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      background: var(--bg-elevated);
    }}
    tbody tr:hover {{
      background: var(--bg-hover);
    }}
    .row-highlight {{
      background: rgba(59, 130, 246, 0.08);
    }}
    .num {{
      text-align: right;
      font-variant-numeric: tabular-nums;
    }}
    .mono {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.82rem;
    }}
    .muted {{
      color: var(--text-muted);
    }}
    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 0.76rem;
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
    .bar-cell {{
      display: inline-flex;
      align-items: center;
      gap: 10px;
      min-width: 145px;
    }}
    .bar-track {{
      flex: 1;
      height: 7px;
      background: #0d1526;
      border-radius: 4px;
      overflow: hidden;
      border: 1px solid var(--border);
    }}
    .bar-fill {{
      height: 100%;
      background: #3b82f6;
      border-radius: 4px;
    }}
    .bar-fill-muted {{
      background: #4e78a8;
    }}
    .controls {{
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-bottom: 14px;
    }}
    .controls input, .controls select {{
      background: var(--bg-elevated);
      border: 1px solid var(--border);
      color: var(--text-primary);
      padding: 8px 12px;
      border-radius: 6px;
      font-size: 0.87rem;
      outline: none;
    }}
    .controls input {{
      min-width: 260px;
      flex: 1;
    }}
    .controls input:focus, .controls select:focus {{
      border-color: var(--accent-blue);
    }}
    .count-label {{
      color: var(--text-secondary);
      font-size: 0.84rem;
      margin-left: auto;
    }}
    footer {{
      margin-top: 24px;
      color: var(--text-muted);
      font-size: 0.8rem;
      text-align: center;
    }}
    .exec-grid {{
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 20px;
      margin-bottom: 20px;
    }}
    @media (max-width: 900px) {{
      .exec-grid {{ grid-template-columns: 1fr; }}
    }}
    .exposure-row {{
      margin-bottom: 14px;
    }}
    .exposure-row:last-child {{
      margin-bottom: 0;
    }}
    .exposure-head {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      font-size: 0.84rem;
      margin-bottom: 6px;
      color: var(--text-primary);
    }}
    .playbook-list {{
      list-style: none;
      margin: 0;
      padding: 0;
    }}
    .playbook-list li {{
      padding: 9px 0;
      border-bottom: 1px solid var(--border);
      font-size: 0.85rem;
      color: var(--text-secondary);
    }}
    .playbook-list li:last-child {{
      border-bottom: none;
    }}
    .playbook-list strong {{
      color: var(--text-primary);
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Telco Customer Churn Retention &amp; Offer Targeting</h1>
        <p class="subtitle">Out-of-sample risk scoring, model benchmark comparison, and prioritized retention action plan</p>
      </div>
      <div class="meta-pills">
        <span class="meta-pill">Champion: <strong>{html.escape(best_model_name)}</strong></span>
        <span class="meta-pill">Data: {html.escape(dataset_source_note)}</span>
        <span class="meta-pill">Generated: {html.escape(generated_at)}</span>
      </div>
    </header>

    <section class="kpi-grid">
      <div class="card kpi-card">
        <div class="kpi-label">Evaluated Customers</div>
        <div class="kpi-value">{total_customers:,}</div>
        <div class="kpi-foot">Held-out stratified test cohort ({100.0 * config.test_size:.0f}% split)</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">Monthly Revenue at Risk</div>
        <div class="kpi-value">${total_monthly_risk:,.2f}</div>
        <div class="kpi-foot">Annualized run-rate: ${annualized_risk:,.2f}</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">High-Risk Customers (&ge; {100.0 * config.high_risk_threshold:.0f}%)</div>
        <div class="kpi-value">{high_risk_count:,}</div>
        <div class="kpi-foot">{priority_count:,} qualify for Priority Account Outreach (&ge; ${config.high_value_monthly_charge:.0f}/mo)</div>
      </div>
      <div class="card kpi-card">
        <div class="kpi-label">Champion ROC-AUC</div>
        <div class="kpi-value">{best_metrics['roc_auc']:.4f}</div>
        <div class="kpi-foot">PR-AUC: {best_metrics['pr_auc']:.4f} &middot; Recall: {best_metrics['recall']:.4f}</div>
      </div>
    </section>

    <section class="exec-grid">
      <div class="card" style="margin-bottom: 0;">
        <h2>Revenue Exposure by Retention Action Tier</h2>
        {''.join(tier_visual_bars_html)}
      </div>
      <div class="card" style="margin-bottom: 0;">
        <h2>Commercial Retention Playbook</h2>
        <ul class="playbook-list">
          <li><strong>Priority Account Outreach:</strong> High-risk (&ge;{100.0 * config.high_risk_threshold:.0f}%) &amp; high-ARPU (&ge;${config.high_value_monthly_charge:.0f}/mo) accounts &mdash; assign specialist outreach &amp; custom contract credit.</li>
          <li><strong>Targeted Retention Discount:</strong> High-risk standard-value accounts &mdash; deploy automated plan optimization &amp; term-upgrade offer.</li>
          <li><strong>Proactive Engagement:</strong> Medium-risk ({100.0 * config.medium_risk_threshold:.0f}%&ndash;{100.0 * config.high_risk_threshold:.0f}%) accounts &mdash; trigger auto-pay enrollment &amp; security/support bundle nudge.</li>
          <li><strong>Standard Monitoring:</strong> Low-risk (&lt;{100.0 * config.medium_risk_threshold:.0f}%) accounts &mdash; preserve margin with regular lifecycle communication.</li>
        </ul>
      </div>
    </section>

    <section class="card">
      <h2>Model Comparison (Stratified Held-Out Test Set)</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th>ROC-AUC</th>
              <th>PR-AUC</th>
              <th>F1</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>Accuracy</th>
              <th>5-Fold CV ROC-AUC</th>
              <th>Confusion Matrix</th>
            </tr>
          </thead>
          <tbody>
            {''.join(model_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Retention Action Tier Breakdown</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Retention Action Tier</th>
              <th class="num">Customer Count</th>
              <th class="num">Cohort Share</th>
              <th class="num">Avg Churn Prob</th>
              <th class="num">Monthly Revenue at Risk</th>
            </tr>
          </thead>
          <tbody>
            {''.join(tier_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <h2>Prioritized Retention Targets (Top {len(top_df):,} by Churn Probability)</h2>
      <div class="controls">
        <input id="searchInput" type="search" placeholder="Search customer ID, contract, internet service, payment method..." />
        <select id="actionFilter">
          <option value="">All Retention Actions</option>
          {action_options}
        </select>
        <select id="riskFilter">
          <option value="">All Risk Tiers</option>
          <option value="High">High Risk</option>
          <option value="Medium">Medium Risk</option>
          <option value="Low">Low Risk</option>
        </select>
        <span id="visibleCount" class="count-label">Showing {len(top_df):,} of {len(top_df):,} customers</span>
      </div>
      <div class="table-wrap">
        <table id="targetsTable">
          <thead>
            <tr>
              <th class="num">#</th>
              <th>Customer ID</th>
              <th>Tenure</th>
              <th>Contract</th>
              <th>Internet</th>
              <th>Payment Method</th>
              <th class="num">Monthly Charges</th>
              <th class="num">Churn Prob</th>
              <th class="num">Rev at Risk / Mo</th>
              <th>Risk Tier</th>
              <th>Retention Action</th>
            </tr>
          </thead>
          <tbody>
            {''.join(customer_rows_html)}
          </tbody>
        </table>
      </div>
    </section>

    <footer>
      Risk thresholds: High &ge; {100.0 * config.high_risk_threshold:.0f}%, Medium &ge; {100.0 * config.medium_risk_threshold:.0f}% &middot;
      High-value threshold: MonthlyCharges &ge; ${config.high_value_monthly_charge:.2f}
    </footer>
  </div>

  <script>
    (function () {{
      const searchInput = document.getElementById("searchInput");
      const actionFilter = document.getElementById("actionFilter");
      const riskFilter = document.getElementById("riskFilter");
      const visibleCount = document.getElementById("visibleCount");
      const rows = Array.from(document.querySelectorAll("#targetsTable tbody tr"));
      const totalRows = rows.length;

      function applyFilters() {{
        const q = searchInput.value.trim().toLowerCase();
        const selectedAction = actionFilter.value;
        const selectedRisk = riskFilter.value;
        let shown = 0;

        for (const row of rows) {{
          const hay = row.dataset.search || "";
          const action = row.dataset.action || "";
          const risk = row.dataset.risk || "";

          const matchesSearch = !q || hay.includes(q);
          const matchesAction = !selectedAction || action === selectedAction;
          const matchesRisk = !selectedRisk || risk === selectedRisk;

          if (matchesSearch && matchesAction && matchesRisk) {{
            row.style.display = "";
            shown += 1;
          }} else {{
            row.style.display = "none";
          }}
        }}
        visibleCount.textContent = `Showing ${{shown.toLocaleString()}} of ${{totalRows.toLocaleString()}} customers`;
      }}

      searchInput.addEventListener("input", applyFilters);
      actionFilter.addEventListener("change", applyFilters);
      riskFilter.addEventListener("change", applyFilters);
    }})();
  </script>
</body>
</html>
"""

    dest.write_text(html_content, encoding="utf-8")
    logger.info("Generated HTML business report at %s", dest)
    return dest
