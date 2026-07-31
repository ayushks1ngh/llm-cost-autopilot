import logging
from datetime import UTC, datetime

import pandas as pd
import plotly.express as px
import streamlit as st

from costautopilot.core.registry import ModelRegistry
from costautopilot.db.repository import RequestRepository

logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="LLM Cost Autopilot",
    page_icon="\U0001f4b0",
    layout="wide",
)

st.title("\U0001f4b0 LLM Cost Autopilot — Cost Dashboard")
st.markdown("Real-time cost savings, routing distribution, and quality metrics.")


@st.cache_resource
def get_repo() -> RequestRepository:
    return RequestRepository()


@st.cache_resource
def get_registry() -> ModelRegistry:
    return ModelRegistry()


repo = get_repo()
registry = get_registry()

day_range = st.sidebar.selectbox("Time Range", [1, 7, 30, 90], index=1)
auto_refresh = st.sidebar.checkbox("Auto-refresh every 30s", value=False)

if auto_refresh:
    st.rerun()

summary = repo.cost_summary(days=day_range)
routing_dist = repo.routing_distribution(days=day_range)
quality_dist = repo.quality_distribution(days=day_range)
escalation_rate = repo.escalation_rate(days=day_range)

total_cost = summary["total_cost"]
total_tokens = summary["total_tokens"]
total_requests = summary["total_requests"]

gpt4o = registry.get("openai", "gpt-4o")
estimated_gpt4o_cost = 0.0
if gpt4o and total_cost > 0 and total_tokens > 0:
    avg_input_ratio = 0.6
    avg_output_ratio = 0.4
    estimated_gpt4o_cost = (total_tokens * avg_input_ratio / 1000) * gpt4o.input_price_per_1k + (
        total_tokens * avg_output_ratio / 1000
    ) * gpt4o.output_price_per_1k

savings = max(0, estimated_gpt4o_cost - total_cost)
reduction_pct = round((savings / estimated_gpt4o_cost * 100) if estimated_gpt4o_cost > 0 else 0, 1)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Cost", f"${total_cost:.4f}")
with col2:
    st.metric("Requests", total_requests)
with col3:
    st.metric("Avg Latency", f"{summary['avg_latency_ms']:.0f}ms")
with col4:
    st.metric(
        "Avg Quality", f"{summary['avg_quality']:.2f}/1.0" if summary["avg_quality"] else "N/A"
    )

st.markdown("---")

money_col1, money_col2, money_col3 = st.columns(3)
with money_col1:
    st.metric(
        "\U0001f4b0 You Saved vs GPT-4o",
        f"${savings:.4f}",
        delta=f"{reduction_pct}% reduction",
        delta_color="normal",
    )
with money_col2:
    st.metric("Cost Reduction", f"{reduction_pct}%")
with money_col3:
    st.metric("Escalation Rate", f"{escalation_rate:.1%}")

st.markdown("---")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Routing Distribution")
    if routing_dist:
        df = pd.DataFrame(routing_dist)
        fig = px.pie(
            df,
            values="count",
            names="model",
            title="Requests by Model",
            color_discrete_sequence=px.colors.qualifier.Pastel,
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No routing data yet. Send some requests first!")

with chart_col2:
    st.subheader("Quality Score Distribution")
    if quality_dist:
        df = pd.DataFrame(quality_dist)
        fig = px.bar(
            df,
            x="score",
            y="count",
            title="Quality Scores (0.0-1.0)",
            labels={"score": "Quality Score", "count": "Count"},
            color="count",
            color_continuous_scale="Viridis",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No quality data yet. Verification runs asynchronously.")

st.subheader("Cost Breakdown by Model")
if routing_dist:
    df_cost = pd.DataFrame(routing_dist)
    fig_cost = px.bar(
        df_cost,
        x="model",
        y="total_cost",
        title="Total Cost per Model",
        labels={"total_cost": "Cost ($)", "model": "Model"},
        color="total_cost",
        color_continuous_scale="RdYlGn_r",
    )
    st.plotly_chart(fig_cost, use_container_width=True)
else:
    st.info("No cost data yet.")

st.subheader("Estimated vs Actual Cost")
if total_cost > 0 and estimated_gpt4o_cost > 0:
    df_compare = pd.DataFrame(
        {
            "Scenario": ["GPT-4o (all requests)", "Autopilot (routed)"],
            "Cost": [estimated_gpt4o_cost, total_cost],
        }
    )
    fig_compare = px.bar(
        df_compare,
        x="Scenario",
        y="Cost",
        title=f"You saved ${savings:.4f} ({reduction_pct}%)",
        labels={"Cost": "Cost ($)", "Scenario": ""},
        color="Scenario",
        color_discrete_map={
            "GPT-4o (all requests)": "#ff6b6b",
            "Autopilot (routed)": "#51cf66",
        },
    )
    st.plotly_chart(fig_compare, use_container_width=True)

st.markdown("---")
st.caption(f"Last updated: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}")
