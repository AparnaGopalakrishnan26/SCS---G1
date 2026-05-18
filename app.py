import os
from functools import reduce

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="TFC Supply Chain Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Constants: flat-root deployment. Keep CSV files beside app.py on GitHub.
# -----------------------------------------------------------------------------
CSV_FILES = {
    "customer": "TFC_0_2.xlsx - Customer.csv",
    "product": "TFC_0_2.xlsx - Product.csv",
    "supplier": "TFC_0_2.xlsx - Supplier.csv",
    "bottling": "TFC_0_2.xlsx - Bottling line.csv",
    "warehouse": "TFC_0_2.xlsx - Warehouse, Salesarea.csv",
}

# Optional fallback if you keep the original workbook in the same root directory.
XLSX_FILE = "TFC_0_2.xlsx"
XLSX_SHEETS = {
    "customer": "Customer",
    "product": "Product",
    "supplier": "Supplier",
    "bottling": "Bottling line",
    "warehouse": "Warehouse, Salesarea",
}

ROUND_LABELS = {0: "Round 0 · Baseline", 1: "Round 1", 2: "Round 2"}
STRATEGY_COLORS = {
    "Cost Leadership": "#22c55e",
    "Responsive": "#38bdf8",
}
PLOTLY_TEMPLATE = "plotly_white"

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .main .block-container {padding-top: 1.4rem; padding-bottom: 2.4rem;}
    .hero-card {
        padding: 1.4rem 1.6rem;
        border-radius: 22px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #334155 100%);
        color: white;
        box-shadow: 0 18px 48px rgba(15, 23, 42, 0.22);
        margin-bottom: 1rem;
    }
    .hero-card h1 {margin-bottom: .25rem; font-size: 2.25rem;}
    .hero-card p {color: #cbd5e1; margin-bottom: 0; font-size: 1rem;}
    .section-card {
        padding: 1rem 1.15rem;
        border: 1px solid #e2e8f0;
        border-radius: 18px;
        background: #ffffff;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.06);
        margin-bottom: .85rem;
    }
    .function-card {
        min-height: 245px;
        padding: 1rem;
        border-radius: 18px;
        border: 1px solid #e5e7eb;
        background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
    }
    .badge-green, .badge-red, .badge-amber {
        color: white;
        padding: .20rem .55rem;
        border-radius: 999px;
        font-size: .78rem;
        font-weight: 700;
        white-space: nowrap;
    }
    .badge-green {background:#16a34a;}
    .badge-red {background:#dc2626;}
    .badge-amber {background:#d97706;}
    [data-testid="stMetricValue"] {font-size: 1.75rem;}
    [data-testid="stMetricDelta"] {font-size: .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize user-exported column names without changing their meaning."""
    df = df.copy()
    df.columns = [" ".join(str(c).strip().split()) for c in df.columns]
    return df


def numeric_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Convert numeric-looking columns while preserving text dimensions.

    pandas 3.x removed `errors="ignore"` from `pd.to_numeric`, so this
    uses `errors="coerce"` and only replaces a column when most non-null
    values successfully convert to numbers. This keeps Customer/Product
    labels intact and prevents Streamlit Cloud traceback errors.
    """
    df = df.copy()
    for col in df.columns:
        if col == "Round":
            continue
        original = df[col]
        converted = pd.to_numeric(original, errors="coerce")
        non_null_count = int(original.notna().sum())
        numeric_count = int(converted.notna().sum())
        if non_null_count > 0 and numeric_count / non_null_count >= 0.80:
            df[col] = converted
    return df


def read_csv_or_excel(key: str) -> pd.DataFrame:
    csv_path = CSV_FILES[key]
    if os.path.exists(csv_path):
        return clean_columns(pd.read_csv(csv_path))
    if os.path.exists(XLSX_FILE):
        return clean_columns(pd.read_excel(XLSX_FILE, sheet_name=XLSX_SHEETS[key]))
    return pd.DataFrame()


@st.cache_data(show_spinner="Loading TFC simulation data...")
def load_data() -> dict:
    data = {key: numeric_cols(read_csv_or_excel(key)) for key in CSV_FILES}
    for key, df in data.items():
        if not df.empty and "Round" in df.columns:
            data[key]["Round"] = pd.to_numeric(data[key]["Round"], errors="coerce").fillna(0).astype(int)
    return data


def safe_sum(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns:
        return 0.0
    return float(pd.to_numeric(df[col], errors="coerce").fillna(0).sum())


def safe_mean(df: pd.DataFrame, col: str) -> float:
    if df.empty or col not in df.columns:
        return 0.0
    return float(pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().mean() or 0)


def fmt_currency(x: float) -> str:
    return f"€{x:,.0f}"


def fmt_pct_decimal(x: float) -> str:
    return f"{x * 100:,.1f}%"


def previous_delta(summary: pd.DataFrame, selected_round: int, value_col: str) -> str:
    if summary.empty or selected_round not in summary["Round"].values:
        return "0.0% vs previous"
    current = float(summary.loc[summary["Round"] == selected_round, value_col].iloc[0])
    prev_rounds = sorted([r for r in summary["Round"].unique() if r < selected_round])
    if not prev_rounds:
        return "Baseline"
    previous = float(summary.loc[summary["Round"] == prev_rounds[-1], value_col].iloc[0])
    if previous == 0:
        return "n/a vs previous"
    return f"{((current - previous) / abs(previous)) * 100:+.1f}% vs R{prev_rounds[-1]}"


def round_filter(df: pd.DataFrame, rounds: list[int]) -> pd.DataFrame:
    if df.empty or "Round" not in df.columns:
        return df
    return df[df["Round"].isin(rounds)].copy()


def aggregate_by_round(data: dict, warehouse_hourly_cost: float) -> pd.DataFrame:
    customer = data["customer"]
    supplier = data["supplier"]
    product = data["product"]
    warehouse = data["warehouse"]

    rounds = sorted(set().union(*[set(df["Round"].dropna().astype(int).tolist()) for df in data.values() if not df.empty and "Round" in df.columns]))
    rows = []
    for r in rounds:
        c = customer[customer["Round"] == r] if not customer.empty else pd.DataFrame()
        s = supplier[supplier["Round"] == r] if not supplier.empty else pd.DataFrame()
        p = product[product["Round"] == r] if not product.empty else pd.DataFrame()
        w = warehouse[warehouse["Round"] == r] if not warehouse.empty else pd.DataFrame()

        revenue = safe_sum(c, "Revenue per week")
        gross_margin = safe_sum(c, "Gross margin per week")
        distribution = safe_sum(c, "Distribution costs")
        transport = safe_sum(s, "Transport costs previous round")
        obsoletes = safe_sum(p, "Obsoletes per week (value)")
        production_loss = safe_sum(p, "Start up productivity loss (value)")
        warehouse_proxy = safe_sum(w, "Hours per week") * warehouse_hourly_cost
        total_sc_cost = distribution + transport + obsoletes + production_loss + warehouse_proxy
        net_profit = gross_margin - total_sc_cost
        net_margin = net_profit / revenue if revenue else 0

        rows.append(
            {
                "Round": r,
                "Revenue": revenue,
                "Gross Margin": gross_margin,
                "Distribution Costs": distribution,
                "Transport Costs": transport,
                "Obsolete Costs": obsoletes,
                "Production Loss": production_loss,
                "Warehouse Cost Proxy": warehouse_proxy,
                "Total Supply Chain Costs": total_sc_cost,
                "Net Profitability": net_profit,
                "Net Margin %": net_margin,
                "Service Level": safe_mean(c, "Service level (pieces)"),
                "Shelf Life": safe_mean(c, "Attained shelf life (%)"),
                "Supplier Reliability": safe_mean(s, "Delivery reliability (%)"),
                "Supplier Rejection": safe_mean(s, "Rejection (%)"),
                "Plan Adherence": safe_mean(p, "Production plan adherence (%)"),
                "Obsoletes %": safe_mean(p, "Obsoletes (%)"),
                "Stock Weeks": safe_mean(p, "Stock (weeks)"),
                "Cube Utilization": safe_mean(w, "Cube utilization (%)"),
            }
        )
    return pd.DataFrame(rows).sort_values("Round")


def filter_data(data: dict, selected_rounds: list[int], selected_customers: list[str], selected_products: list[str]) -> dict:
    out = {k: round_filter(v, selected_rounds) for k, v in data.items()}
    if selected_customers and "Customer" in out["customer"].columns:
        out["customer"] = out["customer"][out["customer"]["Customer"].isin(selected_customers)]
    if selected_products and "Product" in out["product"].columns:
        out["product"] = out["product"][out["product"]["Product"].isin(selected_products)]
    return out


def build_status_table(summary: pd.DataFrame) -> pd.DataFrame:
    if summary.empty:
        return pd.DataFrame()
    targets = [
        ("Service Level", "Service Level", 0.95, ">="),
        ("Supplier Reliability", "Supplier Reliability", 0.95, ">="),
        ("Production Plan Adherence", "Plan Adherence", 0.90, ">="),
        ("Warehouse Cube Utilization", "Cube Utilization", 0.85, "<="),
        ("Obsoletes", "Obsoletes %", 0.05, "<="),
        ("Supplier Rejection", "Supplier Rejection", 0.03, "<="),
    ]
    rows = []
    for _, row in summary.iterrows():
        for label, col, target, direction in targets:
            actual = float(row.get(col, 0) or 0)
            achieved = actual >= target if direction == ">=" else actual <= target
            rows.append(
                {
                    "Round": f"R{int(row['Round'])}",
                    "KPI": label,
                    "Target": f"{direction} {target:.0%}",
                    "Actual": f"{actual:.1%}",
                    "Status": "Achieved" if achieved else "Missed",
                }
            )
    return pd.DataFrame(rows)


def render_badge_table(status_df: pd.DataFrame):
    if status_df.empty:
        st.info("No KPI status data available for the selected filters.")
        return
    html = status_df.copy()
    html["Status"] = html["Status"].map(
        lambda x: f"<span class='badge-green'>Achieved</span>" if x == "Achieved" else f"<span class='badge-red'>Missed</span>"
    )
    st.markdown(html.to_html(escape=False, index=False), unsafe_allow_html=True)


def kpi_line(title: str, value: str, helper: str = ""):
    st.markdown(f"**{title}:** {value}" + (f"  \n<small>{helper}</small>" if helper else ""), unsafe_allow_html=True)


def metric_card(label: str, value: str, delta: str, inverse: bool = False):
    # Streamlit colors deltas automatically. inverse=True makes cost increases red.
    st.metric(label=label, value=value, delta=delta, delta_color="inverse" if inverse else "normal")


# -----------------------------------------------------------------------------
# Load and validate data
# -----------------------------------------------------------------------------
data_raw = load_data()
missing = [name for key, name in CSV_FILES.items() if data_raw[key].empty]

st.markdown(
    """
    <div class="hero-card">
      <h1>📦 The Fresh Connection · Supply Chain Simulation Dashboard</h1>
      <p>Executive-level performance view for Round 0 baseline, Round 1, and Round 2 — combining financial ROI diagnostics with SBR strategic reflection.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if missing:
    st.warning(
        "Some expected flat-root CSV files were not found or could not be loaded. "
        "The app can also fall back to `TFC_0_2.xlsx` if that workbook is in the root directory. Missing: "
        + ", ".join(missing)
    )

# -----------------------------------------------------------------------------
# Sidebar controls
# -----------------------------------------------------------------------------
all_rounds = sorted(
    set().union(*[set(df["Round"].dropna().astype(int).tolist()) for df in data_raw.values() if not df.empty and "Round" in df.columns])
)
if not all_rounds:
    st.error("No usable Round column was detected. Please check the source CSV files in the repository root.")
    st.stop()

with st.sidebar:
    st.header("🗺️ Control Panel")
    selected_rounds = st.multiselect(
        "Rounds to compare",
        options=all_rounds,
        default=all_rounds,
        format_func=lambda r: ROUND_LABELS.get(r, f"Round {r}"),
    )
    if not selected_rounds:
        selected_rounds = all_rounds

    latest_selected_round = max(selected_rounds)

    customers = sorted(data_raw["customer"].get("Customer", pd.Series(dtype=str)).dropna().unique().tolist())
    products = sorted(data_raw["product"].get("Product", pd.Series(dtype=str)).dropna().unique().tolist())

    selected_customers = st.multiselect("Customer filter", customers, default=customers)
    selected_products = st.multiselect("Product filter", products, default=products)

    st.divider()
    strategy_toggle = st.toggle("Responsive strategy focus", value=True)
    strategy = "Responsive" if strategy_toggle else "Cost Leadership"
    strategy_selector = st.radio(
        "Primary strategy narrative",
        ["Cost Leadership", "Responsive"],
        index=1 if strategy == "Responsive" else 0,
        horizontal=True,
    )
    strategy = strategy_selector

    warehouse_hourly_cost = st.number_input(
        "Warehouse hourly cost assumption (€)",
        min_value=0.0,
        max_value=250.0,
        value=25.0,
        step=5.0,
        help="The warehouse export contains hours and utilization but no direct cost column. This converts hours into a transparent cost proxy.",
    )

    st.caption("Tip: Keep the five CSV exports in the repository root beside `app.py` for Streamlit Cloud deployment.")

filtered = filter_data(data_raw, selected_rounds, selected_customers, selected_products)
summary = aggregate_by_round(filtered, warehouse_hourly_cost)
summary_all = aggregate_by_round(data_raw, warehouse_hourly_cost)

if summary.empty:
    st.error("No data remains after filtering. Adjust the sidebar selections.")
    st.stop()

# Strategy banner
st.markdown(
    f"""
    <div class="section-card">
      <b>Active strategic lens:</b>
      <span style="background:{STRATEGY_COLORS[strategy]}; color:white; padding:.25rem .7rem; border-radius:999px; font-weight:700; margin-left:.4rem;">{strategy}</span>
      <span style="color:#64748b; margin-left:.5rem;">Filters are applied across the executive views where the selected entity dimension exists.</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Tabs
# -----------------------------------------------------------------------------
tab1, tab2 = st.tabs(["📈 Financial Performance & ROI Analysis", "🎯 SBR Strategic Evaluation & Reflection Grid"])

# -----------------------------------------------------------------------------
# TAB 1: Financial Performance
# -----------------------------------------------------------------------------
with tab1:
    st.subheader("Executive Metric Cards")
    top_round = latest_selected_round
    current_row = summary[summary["Round"] == top_round].tail(1)
    if current_row.empty:
        current_row = summary.tail(1)
        top_round = int(current_row["Round"].iloc[0])
    current = current_row.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card(
            "Total Weekly Revenue",
            fmt_currency(current["Revenue"]),
            previous_delta(summary, top_round, "Revenue"),
        )
    with c2:
        metric_card(
            "Total Gross Margin",
            fmt_currency(current["Gross Margin"]),
            previous_delta(summary, top_round, "Gross Margin"),
        )
    with c3:
        metric_card(
            "Total Supply Chain Costs",
            fmt_currency(current["Total Supply Chain Costs"]),
            previous_delta(summary, top_round, "Total Supply Chain Costs"),
            inverse=True,
        )
    with c4:
        metric_card(
            "Net Profitability / Margin",
            f"{fmt_currency(current['Net Profitability'])} · {fmt_pct_decimal(current['Net Margin %'])}",
            previous_delta(summary, top_round, "Net Profitability"),
        )

    st.caption(
        "Supply chain cost = transport + distribution + obsolete cost + start-up productivity loss + a transparent warehouse-hours cost proxy. "
        "Adjust the warehouse cost assumption in the sidebar if your team has a different internal rate."
    )

    st.markdown("### Financial Trend: Revenue vs. Gross Margin vs. Supply Chain Costs")
    trend = summary.melt(
        id_vars="Round",
        value_vars=["Revenue", "Gross Margin", "Total Supply Chain Costs", "Net Profitability"],
        var_name="Metric",
        value_name="EUR per week",
    )
    fig_trend = px.line(
        trend,
        x="Round",
        y="EUR per week",
        color="Metric",
        markers=True,
        template=PLOTLY_TEMPLATE,
        title="Financial trajectory across simulation rounds",
    )
    fig_trend.update_layout(legend_title_text="", xaxis=dict(tickmode="array", tickvals=selected_rounds), hovermode="x unified")
    fig_trend.update_traces(line=dict(width=3), marker=dict(size=9))
    st.plotly_chart(fig_trend, use_container_width=True)

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("### Supply Chain Cost Breakdown")
        cost_cols = ["Distribution Costs", "Transport Costs", "Obsolete Costs", "Production Loss", "Warehouse Cost Proxy"]
        cost_long = summary.melt(id_vars="Round", value_vars=cost_cols, var_name="Cost Bucket", value_name="EUR per week")
        fig_cost = px.bar(
            cost_long,
            x="Round",
            y="EUR per week",
            color="Cost Bucket",
            template=PLOTLY_TEMPLATE,
            title="Where the money leaks: stacked cost view",
            text_auto=".2s",
        )
        fig_cost.update_layout(barmode="stack", legend_title_text="", xaxis=dict(tickmode="array", tickvals=selected_rounds))
        fig_cost.update_traces(textposition="inside", cliponaxis=False)
        st.plotly_chart(fig_cost, use_container_width=True)

    with right:
        st.markdown("### Cost Heatmap")
        heat = cost_long.pivot_table(index="Cost Bucket", columns="Round", values="EUR per week", aggfunc="sum").fillna(0)
        fig_heat = px.imshow(
            heat,
            text_auto=".2s",
            aspect="auto",
            template=PLOTLY_TEMPLATE,
            title="Cost intensity by round and cost bucket",
            labels=dict(color="EUR/week"),
        )
        fig_heat.update_layout(margin=dict(l=20, r=20, t=55, b=20))
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("### Profitability Margin Analysis Matrix")
    product_df = filtered["product"].copy()
    needed = {"Product", "Round", "Demand per week (units)", "Gross margin per piece", "Gross margin per week", "Obsoletes per week (value)"}
    if not product_df.empty and needed.issubset(product_df.columns):
        fig_scatter = px.scatter(
            product_df,
            x="Demand per week (units)",
            y="Gross margin per piece",
            size="Gross margin per week",
            color="Round",
            hover_name="Product",
            hover_data={"Obsoletes per week (value)": ":,.0f", "Demand per week (units)": ":,.0f", "Gross margin per piece": ":.3f"},
            template=PLOTLY_TEMPLATE,
            title="Demand versus gross margin per piece by product",
        )
        fig_scatter.update_layout(xaxis_title="Demand per week (units)", yaxis_title="Gross margin per piece (€)")
        fig_scatter.update_traces(marker=dict(opacity=0.78, line=dict(width=1, color="white")))
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("The product dataset does not contain all fields required for the profitability matrix after filtering.")

# -----------------------------------------------------------------------------
# TAB 2: SBR Strategic Evaluation
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("Section 1 · Supply Chain Strategy")
    col_a, col_b = st.columns([0.9, 1.1])
    with col_a:
        selected_strategy = st.selectbox("Strategy to document", ["Cost Leadership", "Responsive"], index=1 if strategy == "Responsive" else 0)
        if selected_strategy == "Cost Leadership":
            default_strategy_text = (
                "Our cost leadership position prioritizes lower total landed cost, stable production cadence, reduced obsolete inventory, "
                "and disciplined supplier/warehouse cost control while maintaining a minimum acceptable service level."
            )
        else:
            default_strategy_text = (
                "Our responsive position prioritizes high service reliability, shelf-life performance, production flexibility, and supplier dependability "
                "to protect revenue growth and customer satisfaction, even when selected costs increase."
            )
        st.text_area("Team rationale placeholder", value=default_strategy_text, height=160)
    with col_b:
        st.markdown(
            f"""
            <div class="section-card">
            <h4 style="margin-top:0;">Strategic interpretation</h4>
            <p>The dashboard currently evaluates Round {top_round} through a <b>{selected_strategy}</b> lens. Use this space to connect simulation decisions with measurable outcomes:</p>
            <ul>
              <li><b>Revenue protection:</b> Service level and shelf-life outcomes reveal whether customer promises were met.</li>
              <li><b>Cost discipline:</b> Transport, distribution, obsoletes, and productivity losses indicate financial leakage.</li>
              <li><b>Operating resilience:</b> Reliability, rejection, breakdown time, and overtime reveal whether execution can scale.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("Section 2 · Functional Head Decision Alignment Matrix")

    c_sales, c_scm = st.columns(2)
    c_ops, c_purchase = st.columns(2)

    customer_kpis = filtered["customer"]
    product_kpis = filtered["product"]
    bottling_kpis = filtered["bottling"]
    warehouse_kpis = filtered["warehouse"]
    supplier_kpis = filtered["supplier"]

    with c_sales:
        st.markdown("<div class='function-card'>", unsafe_allow_html=True)
        st.markdown("#### 🛒 Sales")
        kpi_line("Avg service level", fmt_pct_decimal(safe_mean(customer_kpis, "Service level (pieces)")))
        kpi_line("Avg attained shelf life", fmt_pct_decimal(safe_mean(customer_kpis, "Attained shelf life (%)")))
        kpi_line("Avg OSA", fmt_pct_decimal(safe_mean(customer_kpis, "OSA")))
        with st.expander("Reflect on Decisions & Strategy Alignment"):
            st.write(
                "Sales decisions should explain how customer contract targets, shelf-life commitments, promotional demand, and service promises support the macro strategy. "
                "For a responsive strategy, emphasize availability and customer experience. For cost leadership, justify where service was balanced against cost-to-serve."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with c_scm:
        st.markdown("<div class='function-card'>", unsafe_allow_html=True)
        st.markdown("#### 🧭 SCM")
        kpi_line("Avg stock cover", f"{safe_mean(product_kpis, 'Stock (weeks)'):.2f} weeks")
        kpi_line("Obsolete value", fmt_currency(safe_sum(product_kpis, "Obsoletes per week (value)")))
        kpi_line("Plan adherence", fmt_pct_decimal(safe_mean(product_kpis, "Production plan adherence (%)")))
        with st.expander("Reflect on Decisions & Strategy Alignment"):
            st.write(
                "SCM should connect forecasting, inventory cover, obsolete exposure, and production-plan stability. "
                "A responsive strategy may justify higher buffers if they convert into service gains; cost leadership requires tight stock weeks and obsolete reduction."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with c_ops:
        st.markdown("<div class='function-card'>", unsafe_allow_html=True)
        st.markdown("#### 🏭 Operations")
        kpi_line("Cube utilization", fmt_pct_decimal(safe_mean(warehouse_kpis, "Cube utilization (%)")))
        kpi_line("Overtime", f"{safe_sum(bottling_kpis, 'Overtime per week (hours)'):.1f} hrs/week")
        kpi_line("Breakdown time", fmt_pct_decimal(safe_mean(bottling_kpis, "Breakdown time (%)")))
        with st.expander("Reflect on Decisions & Strategy Alignment"):
            st.write(
                "Operations should explain capacity, overtime, changeover, and breakdown trade-offs. "
                "If responsiveness is the goal, capacity flexibility must support service. If cost leadership is the goal, downtime, overtime, and utilization inefficiency must be minimized."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with c_purchase:
        st.markdown("<div class='function-card'>", unsafe_allow_html=True)
        st.markdown("#### 🤝 Purchase")
        kpi_line("Supplier reliability", fmt_pct_decimal(safe_mean(supplier_kpis, "Delivery reliability (%)")))
        kpi_line("Supplier rejection", fmt_pct_decimal(safe_mean(supplier_kpis, "Rejection (%)")))
        kpi_line("Transport costs", fmt_currency(safe_sum(supplier_kpis, "Transport costs previous round")))
        with st.expander("Reflect on Decisions & Strategy Alignment"):
            st.write(
                "Purchase should link supplier selection and contract choices with reliability, rejection rate, and inbound transport spend. "
                "Responsive strategy favors dependable supply and lower quality risk; cost leadership favors efficient purchasing without creating downstream disruption."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Section 3 · Operational KPI Achievement Tracker")

    target_rows = []
    for _, row in summary.iterrows():
        r = int(row["Round"])
        target_rows.extend(
            [
                {"Round": r, "KPI": "Service Level", "Type": "Actual", "Value": row["Service Level"]},
                {"Round": r, "KPI": "Service Level", "Type": "Target", "Value": 0.95},
                {"Round": r, "KPI": "Supplier Reliability", "Type": "Actual", "Value": row["Supplier Reliability"]},
                {"Round": r, "KPI": "Supplier Reliability", "Type": "Target", "Value": 0.95},
                {"Round": r, "KPI": "Plan Adherence", "Type": "Actual", "Value": row["Plan Adherence"]},
                {"Round": r, "KPI": "Plan Adherence", "Type": "Target", "Value": 0.90},
            ]
        )
    target_df = pd.DataFrame(target_rows)
    fig_targets = px.bar(
        target_df,
        x="KPI",
        y="Value",
        color="Type",
        facet_col="Round",
        barmode="group",
        template=PLOTLY_TEMPLATE,
        title="Targets vs. actuals for strategic operational KPIs",
        text_auto=".0%",
    )
    fig_targets.update_yaxes(tickformat=".0%", range=[0, max(1.05, target_df["Value"].max() * 1.12)])
    fig_targets.update_layout(legend_title_text="", bargap=.25)
    fig_targets.for_each_annotation(lambda a: a.update(text=a.text.replace("Round=", "R")))
    st.plotly_chart(fig_targets, use_container_width=True)

    st.markdown("#### Status Badge Table")
    render_badge_table(build_status_table(summary))

    st.markdown("---")
    st.subheader("Section 4 · Next Round Forward-Looking Strategy")

    worst_cost = cost_long.sort_values("EUR per week", ascending=False).head(1)
    biggest_leak = worst_cost["Cost Bucket"].iloc[0] if not worst_cost.empty else "supply chain cost"
    latest_summary = summary[summary["Round"] == top_round].iloc[0]
    risk_notes = []
    if latest_summary["Service Level"] < 0.95:
        risk_notes.append("recover customer service level above 95%")
    if latest_summary["Supplier Reliability"] < 0.95:
        risk_notes.append("stabilize supplier reliability through contract and order-size review")
    if latest_summary["Obsoletes %"] > 0.05:
        risk_notes.append("reduce obsolete inventory through tighter forecast and shelf-life controls")
    if latest_summary["Cube Utilization"] > 0.85:
        risk_notes.append("release warehouse pressure before overflow or handling cost escalates")
    if not risk_notes:
        risk_notes.append("protect the current KPI position while improving margin quality")

    roadmap = [
        ("1 · Diagnose", f"Prioritize {biggest_leak.lower()} and confirm whether it is structural or a one-round execution issue."),
        ("2 · Rebalance", "Tune service, inventory, and supplier settings so the chosen strategy is visible in both financial and operating KPIs."),
        ("3 · Execute", "; ".join(risk_notes).capitalize() + "."),
        ("4 · Monitor", "Track weekly revenue conversion, net margin, service recovery, and obsolete exposure before the next decision lock."),
    ]

    rcols = st.columns(4)
    for col, (title, body) in zip(rcols, roadmap):
        with col:
            st.markdown(
                f"""
                <div class="section-card" style="min-height:175px;">
                <h4 style="margin-top:0; color:#0f172a;">{title}</h4>
                <p style="color:#475569;">{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("#### Executive next-round action bullets")
    st.markdown(
        f"""
        - **ROI focus:** Improve net profitability by attacking the largest visible cost bucket: **{biggest_leak}**.
        - **Commercial focus:** Protect high-margin products with strong service performance and targeted inventory availability.
        - **Operational focus:** Reduce breakdown/overtime exposure and use plan adherence as an early-warning metric for instability.
        - **Purchasing focus:** Treat supplier reliability and rejection rate as strategic levers, not only purchasing metrics.
        - **SBR reflection focus:** Explicitly link every functional decision back to the selected **{selected_strategy}** strategy.
        """
    )

with st.expander("Data quality and deployment notes"):
    st.write(
        "This app normalizes column names, coerces numeric fields where possible, fills missing values in aggregates, and avoids crashing when optional columns are absent. "
        "For Streamlit Cloud, keep `app.py`, `requirements.txt`, and all CSV exports in the repository root. No subfolders are required."
    )
    st.write("Loaded records by table:")
    st.dataframe(pd.DataFrame({"Table": list(data_raw.keys()), "Rows": [len(v) for v in data_raw.values()]}), use_container_width=True)
