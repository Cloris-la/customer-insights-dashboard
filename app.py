"""Customer Insights dashboard for CS and Product (demo on synthetic data).

Run:  python generate_data.py && python pipeline.py && streamlit run app.py
"""

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).parent / "data"
st.set_page_config(page_title="Customer Insights · CS & Product", page_icon="📊", layout="wide")

RISK_COLORS = alt.Scale(domain=["High risk", "Watch", "Healthy"], range=["#d9534f", "#f0ad4e", "#5cb85c"])
SENT_COLORS = alt.Scale(domain=["negative", "neutral", "positive"], range=["#d9534f", "#b0b0b0", "#5cb85c"])


@st.cache_data
def load():
    conv = pd.read_csv(DATA / "conversations_enriched.csv", parse_dates=["date"])
    health = pd.read_csv(DATA / "account_health.csv")
    usage = pd.read_csv(DATA / "usage_weekly.csv", parse_dates=["week_start"])
    accounts = pd.read_csv(DATA / "accounts.csv")
    conv = conv.merge(accounts[["account_id", "account_name", "industry", "plan"]], on="account_id")
    conv["week"] = conv["date"].dt.to_period("W").dt.start_time
    return conv, health, usage


conv, health, usage = load()

st.title("Customer Insights for CS & Product")
st.caption("Demo built on **synthetic data**: fictional accounts, usage and conversations. "
           "Shows how conversation and usage data could be turned into weekly insights.")

# ------------------------------------------------------------------ filters
with st.sidebar:
    st.header("Filters")
    weeks_back = st.slider("Conversations from the last N weeks", 4, 26, 12)
    industries = st.multiselect("Industry", sorted(conv.industry.unique()))
    channels = st.multiselect("Channel", sorted(conv.channel.unique()))
    st.divider()
    st.caption("Pipeline: anonymise → embed → classify topics → sentiment → account health score.")

cutoff = conv.date.max() - pd.Timedelta(weeks=weeks_back)
c = conv[conv.date > cutoff]
if industries:
    c = c[c.industry.isin(industries)]
if channels:
    c = c[c.channel.isin(channels)]
h = health if not industries else health[health.industry.isin(industries)]

# ------------------------------------------------------------------ KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Conversations", f"{len(c):,}")
k2.metric("Negative share", f"{(c.sentiment == 'negative').mean():.0%}")
at_risk = h[h.risk_band == "High risk"]
k3.metric("Accounts at high risk", f"{len(at_risk)} / {len(h)}")
k4.metric("ARR at high risk", f"€{at_risk.arr_eur.sum():,.0f}")

tab_topics, tab_risk, tab_account, tab_method = st.tabs(
    ["What customers ask", "Churn risk", "Account deep-dive", "Method"])

# ------------------------------------------------------------------ topics
with tab_topics:
    left, right = st.columns([3, 2])
    topic_stats = (c.groupby("topic")
                   .agg(conversations=("conversation_id", "count"), accounts=("account_id", "nunique"),
                        negative=("sentiment", lambda s: (s == "negative").mean()))
                   .reset_index().sort_values("conversations", ascending=False))
    with left:
        st.subheader("Top topics")
        bars = (alt.Chart(c).mark_bar()
                .encode(y=alt.Y("topic:N", sort=topic_stats.topic.tolist(), title=None,
                                axis=alt.Axis(labelLimit=220)),
                        x=alt.X("count():Q", title="Conversations"),
                        color=alt.Color("sentiment:N", scale=SENT_COLORS, legend=alt.Legend(orient="bottom")),
                        tooltip=["topic", "sentiment", "count()"])
                .properties(height=360))
        st.altair_chart(bars, use_container_width=True)
    with right:
        st.subheader("Biggest movers")
        recent = c[c.date > c.date.max() - pd.Timedelta(weeks=4)].topic.value_counts(normalize=True)
        earlier = c[c.date <= c.date.max() - pd.Timedelta(weeks=4)].topic.value_counts(normalize=True)
        movers = (recent.sub(earlier, fill_value=0).sort_values(ascending=False) * 100).round(1)
        st.caption("Change in share of conversations: last 4 weeks vs before (percentage points)")
        mv = movers.rename("delta").rename_axis("topic").reset_index()
        mv["direction"] = mv["delta"].map(lambda d: "rising" if d > 0 else "falling")
        st.altair_chart(
            alt.Chart(mv).mark_bar()
            .encode(y=alt.Y("topic:N", sort=mv.topic.tolist(), title=None, axis=alt.Axis(labelLimit=220)),
                    x=alt.X("delta:Q", title="Δ share (pp)"),
                    color=alt.Color("direction:N", legend=None,
                                    scale=alt.Scale(domain=["rising", "falling"], range=["#d9534f", "#5b8def"])),
                    tooltip=["topic", alt.Tooltip("delta:Q", format="+.1f", title="Δ pp")])
            .properties(height=320), use_container_width=True)

    st.subheader("Weekly trend")
    picked = st.multiselect("Topics", topic_stats.topic.tolist(), default=topic_stats.topic.tolist()[:4])
    trend = (alt.Chart(c[c.topic.isin(picked)]).mark_line(point=True)
             .encode(x=alt.X("week:T", title=None), y=alt.Y("count():Q", title="Conversations"),
                     color=alt.Color("topic:N", legend=alt.Legend(orient="bottom")),
                     tooltip=["topic", "week:T", "count()"])
             .properties(height=280))
    st.altair_chart(trend, use_container_width=True)

    st.subheader("What customers actually say")
    t = st.selectbox("Topic", topic_stats.topic.tolist())
    sample = c[c.topic == t].sort_values("date", ascending=False)
    st.dataframe(sample[["date", "account_name", "channel", "sentiment", "text_anonymised"]].head(15),
                 use_container_width=True, hide_index=True,
                 column_config={"date": st.column_config.DateColumn("Date"),
                                "text_anonymised": st.column_config.TextColumn("Message (anonymised)", width="large")})

# ------------------------------------------------------------------ churn risk
with tab_risk:
    st.subheader("Account health")
    st.caption("Health score 0–100 combines usage trend, seat utilisation, CRM sync errors, "
               "negative conversations and renewal signals. Below 60 = high risk.")
    scatter = (alt.Chart(h).mark_circle(opacity=.85)
               .encode(x=alt.X("usage_trend:Q", title="Active users, last 4 wks vs previous 8", axis=alt.Axis(format="%")),
                       y=alt.Y("negative_share_8w:Q", title="Negative conversations (8 wks)", axis=alt.Axis(format="%")),
                       size=alt.Size("arr_eur:Q", title="ARR (€)", scale=alt.Scale(range=[60, 900])),
                       color=alt.Color("risk_band:N", scale=RISK_COLORS, title="Risk"),
                       tooltip=["account_name", "health_score", "risk_band", "reasons",
                                alt.Tooltip("arr_eur:Q", format=",.0f", title="ARR (€)")])
               .properties(height=380))
    st.altair_chart(scatter, use_container_width=True)
    st.dataframe(
        h[["account_name", "health_score", "risk_band", "reasons", "arr_eur", "renewal_date", "plan", "industry"]],
        use_container_width=True, hide_index=True,
        column_config={
            "account_name": "Account",
            "health_score": st.column_config.ProgressColumn("Health", min_value=0, max_value=100, format="%d"),
            "risk_band": "Risk", "reasons": st.column_config.TextColumn("Why", width="large"),
            "arr_eur": st.column_config.NumberColumn("ARR (€)", format="%d"),
            "renewal_date": "Renewal", "plan": "Plan", "industry": "Industry"})

# ------------------------------------------------------------------ account deep-dive
with tab_account:
    name = st.selectbox("Account", h.account_name.tolist())
    a = h[h.account_name == name].iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Health score · {a.risk_band}", int(a.health_score))
    m2.metric("Seat utilisation", f"{a.seat_utilisation:.0%}")
    m3.metric("CRM sync error rate", f"{a.sync_error_rate:.0%}")
    m4.metric("Renewal", pd.Timestamp(a.renewal_date).strftime("%b %Y"))
    st.info(f"**Why:** {a.reasons}")
    u = usage[usage.account_id == a.account_id]
    base = alt.Chart(u).encode(x=alt.X("week_start:T", title=None))
    st.altair_chart(
        alt.layer(base.mark_area(opacity=.3).encode(y=alt.Y("active_users:Q", title="Active users")),
                  base.mark_line().encode(y="active_users:Q")).properties(height=220),
        use_container_width=True)
    st.altair_chart(
        base.mark_bar(color="#d9534f").encode(y=alt.Y("crm_sync_errors:Q", title="CRM sync errors"))
        .properties(height=160), use_container_width=True)
    ac = conv[conv.account_id == a.account_id].sort_values("date", ascending=False)
    st.dataframe(ac[["date", "channel", "topic", "sentiment", "text_anonymised"]], hide_index=True,
                 use_container_width=True,
                 column_config={"date": st.column_config.DateColumn("Date"),
                                "text_anonymised": st.column_config.TextColumn("Message (anonymised)", width="large")})

# ------------------------------------------------------------------ method
with tab_method:
    st.markdown("""
**Data (synthetic):** 30 fictional B2B accounts, 26 weeks of product usage, ~650 support tickets,
CS call notes and in-app chats. Generated by `generate_data.py`; some accounts are given hidden
"stories" (declining usage, CRM sync friction, new onboarding) so real-looking patterns appear.

**Pipeline (`pipeline.py`):**
1. **Anonymisation:** names, emails and phone numbers are masked before any analysis
   (Microsoft Presidio when installed, regex rules otherwise).
2. **Topics:** messages are embedded with `sentence-transformers` and matched to a CS/Product
   taxonomy (zero-shot, no labelled data). K-means clusters are kept alongside to spot themes
   the taxonomy does not cover yet.
3. **Sentiment:** lightweight lexicon rules (would be swapped for an LLM or fine-tuned model on real data).
4. **Account health:** an explainable weighted score, so every flag comes with a reason a CSM can act on.

**Checked against the synthetic ground truth:** topic accuracy ≈ 90%, sentiment ≈ 85%,
churn flag recall 100% / precision 100% on this dataset.

**With real data**, the same pipeline would read from the CRM, call/visit notes, the support tool
(Intercom/Zendesk) and product events, and refresh weekly.
""")
