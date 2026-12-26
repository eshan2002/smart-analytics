import html
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Smart Analytics", layout="wide", page_icon="🧠",
                   initial_sidebar_state="expanded")

COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb7185",
          "#22d3ee", "#818cf8", "#a3e635", "#fb923c", "#e879f9", "#2dd4bf"]

CSS = """
<style>
.stApp { background: linear-gradient(-45deg,#070b17,#111a36,#0a2233,#160f30);
         background-size: 400% 400%; animation: bg 18s ease infinite; }
@keyframes bg { 0%,100% {background-position:0% 50%} 50% {background-position:100% 50%} }
header[data-testid="stHeader"] { background: transparent; }
.hero { position:relative; overflow:hidden; padding:26px 30px; border-radius:22px;
        border:1px solid rgba(148,163,184,.18); background:rgba(17,26,54,.65);
        animation: up .7s ease both; }
.hero h1 { margin:0; padding:0; font-size:2.2rem; font-weight:800;
           background:linear-gradient(90deg,#fff,#38bdf8,#a78bfa,#fff); background-size:250% auto;
           -webkit-background-clip:text; -webkit-text-fill-color:transparent;
           animation: shine 5s linear infinite; }
@keyframes shine { to { background-position:250% center } }
.hero p { margin:8px 0 0; color:#94a3b8; }
.orb { position:absolute; border-radius:50%; filter:blur(34px); opacity:.45; animation: float 9s ease-in-out infinite; }
.o1 { width:150px; height:150px; background:#2563eb; right:6%; top:-60px; }
.o2 { width:110px; height:110px; background:#9333ea; right:24%; bottom:-55px; animation-delay:-4s; }
@keyframes float { 50% { transform: translate(-40px,22px) scale(1.2) } }
.dot { display:inline-block; width:9px; height:9px; margin-right:8px; border-radius:50%;
       background:#34d399; animation: pulse 1.6s infinite; }
@keyframes pulse { 0% {box-shadow:0 0 0 0 rgba(52,211,153,.7)} 100% {box-shadow:0 0 0 11px rgba(52,211,153,0)} }
.grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:14px; margin:6px 0; }
.card { padding:18px 20px; border-radius:18px; background:rgba(30,41,69,.7);
        border:1px solid rgba(148,163,184,.16); border-top:3px solid var(--c);
        animation: up .7s cubic-bezier(.16,1,.3,1) both; transition: transform .25s, box-shadow .25s; }
.card:hover { transform: translateY(-6px); box-shadow:0 14px 34px rgba(56,189,248,.22); }
.label { color:#94a3b8; font-size:.82rem; }
.value { color:#f8fafc; font-size:1.65rem; font-weight:800; overflow-wrap:anywhere; }
.sub { font-size:.82rem; color:#94a3b8; }
.good { color:#34d399; } .bad { color:#fb7185; }
.insight { padding:12px 16px; margin:7px 0; border-radius:12px; color:#e2e8f0;
           background:rgba(30,41,69,.55); border-left:4px solid var(--c);
           animation: slide .6s ease both; }
@keyframes up { from {opacity:0; transform:translateY(22px)} to {opacity:1; transform:none} }
@keyframes slide { from {opacity:0; transform:translateX(-30px)} to {opacity:1; transform:none} }
@keyframes reveal { from {clip-path: inset(0 100% 0 0)} to {clip-path: inset(0 0 0 0)} }
div[data-testid="stPlotlyChart"] { animation: reveal 1.3s ease both; }
div[data-testid="stDataFrame"] { animation: up .8s ease both; }
.stDownloadButton button { transition: transform .2s, box-shadow .2s; }
.stDownloadButton button:hover { transform: translateY(-3px); box-shadow:0 8px 22px rgba(56,189,248,.35); }
@media (prefers-reduced-motion: reduce) { * { animation:none !important; transition:none !important } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def clean_numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype(str).str.strip()
    s = s.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def try_parse_dates(series):
    s = series.astype(str).str.strip()
    if s.str.match(r"^\d{4}\.\d{1,2}$").mean() > 0.6:
        return pd.to_datetime(s.str.replace(".", "-", regex=False), format="%Y-%m", errors="coerce")
    if s.str.match(r"^\d{4}-\d{1,2}$").mean() > 0.6:
        return pd.to_datetime(s, format="%Y-%m", errors="coerce")
    if s.str.match(r"^\d{6}$").mean() > 0.6:
        return pd.to_datetime(s, format="%Y%m", errors="coerce")
    if s.str.match(r"^\d{4}$").mean() > 0.8:
        return pd.to_datetime(s + "-01-01", format="%Y-%m-%d", errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def detect_date_column(df):
    name_hints = ["period", "date", "time", "month", "year", "quarter", "day", "dt", "timestamp"]
    for hint in name_hints:
        for c in df.columns:
            if hint in c.lower():
                parsed = try_parse_dates(df[c])
                if parsed.notna().mean() > 0.5:
                    return c, parsed
    for c in df.columns:
        if df[c].dtype == "object" or pd.api.types.is_numeric_dtype(df[c]):
            parsed = try_parse_dates(df[c])
            if parsed.notna().mean() > 0.7:
                return c, parsed
    return None, None


def find_col(cols, candidates):
    low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    for cand in candidates:
        for k, v in low.items():
            if cand.lower() in k:
                return v
    return None


def short(x):
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= size:
            return f"{x / size:,.2f}{unit}"
    return f"{x:,.0f}"


def card(label, value, sub="", color="#38bdf8", delay=0.0, tone=""):
    return (f'<div class="card" style="--c:{color};animation-delay:{delay}s">'
            f'<div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>'
            f'<div class="sub {tone}">{html.escape(sub) or "&nbsp;"}</div></div>')


def style(fig, height=380):
    fig.update_layout(template="plotly_dark", height=height, colorway=COLORS,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, title=None))
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None)


def hero(subtitle):
    st.html('<div class="hero"><div class="orb o1"></div><div class="orb o2"></div>'
            '<h1>Smart Analytics</h1>'
            f'<p><span class="dot"></span>{html.escape(subtitle)}</p></div>')


# ---------------- Load ----------------
st.sidebar.markdown("## 📥 Data")
file = st.sidebar.file_uploader("Upload CSV", type="csv")
if file is None:
    hero("Upload your dataset in the sidebar to begin.")
    st.stop()

df = pd.read_csv(file)

auto_date_col, parsed_dates = detect_date_column(df)
if auto_date_col:
    df["_date"] = parsed_dates
    df["_year"] = df["_date"].dt.year

value_col = find_col(df.columns, ["values", "value", "amount", "total", "count", "sum"])
if not value_col:
    nums = df.select_dtypes(include=np.number).columns.tolist()
    value_col = nums[0] if nums else None
if not value_col:
    st.error("No numeric metric column found.")
    st.stop()
df[value_col] = clean_numeric(df[value_col])

sector_col = find_col(df.columns, ["inst_sector", "sector", "industry", "category", "region", "type", "group", "source"])

st.sidebar.markdown("### Manual overrides")
date_options = ["(auto)"] + list(df.columns)
manual_date = st.sidebar.selectbox("Date column", date_options, index=0)
if manual_date != "(auto)":
    parsed = try_parse_dates(df[manual_date])
    if parsed.notna().any():
        df["_date"] = parsed
        df["_year"] = df["_date"].dt.year
        auto_date_col = manual_date
    else:
        st.sidebar.warning(f"Could not parse '{manual_date}' as dates.")
        auto_date_col = None

if sector_col is None:
    cat_candidates = [c for c in df.columns if df[c].dtype == "object" and df[c].nunique() <= 60]
    if cat_candidates:
        sector_col = cat_candidates[0]
manual_sector = st.sidebar.selectbox("Sector column", ["(auto)"] + [c for c in df.columns if c != value_col],
                                     index=0)
if manual_sector != "(auto)":
    sector_col = manual_sector

st.sidebar.success(f"{len(df):,} rows loaded")

# ---------------- Filters ----------------
st.sidebar.markdown("## 🎛️ Filters")
filtered = df.copy()

if auto_date_col and filtered["_date"].notna().any():
    dmin, dmax = filtered["_date"].min().date(), filtered["_date"].max().date()
    rng = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    if len(rng) == 2:
        filtered = filtered[filtered["_date"].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]

if sector_col:
    filtered[sector_col] = filtered[sector_col].fillna("(blank)").astype(str)
    ranked = filtered.groupby(sector_col)[value_col].sum().abs().sort_values(ascending=False).index.tolist()
    if len(ranked) > 1:
        limit = min(30, len(ranked))
        top_n = st.sidebar.slider("Top N sectors", 1, limit, min(10, limit))
        chosen_s = st.sidebar.multiselect(sector_col, ranked[:top_n], default=ranked[:top_n])
        filtered = filtered[filtered[sector_col].isin(chosen_s)]

granularity = st.sidebar.radio("Granularity", ["Yearly", "Quarterly", "Monthly"])
apply_ma = st.sidebar.checkbox("Add 3-period moving average", value=True)
cumulative = st.sidebar.checkbox("Cumulative sum", value=False)

if filtered.empty:
    hero("No rows match these filters.")
    st.stop()

# ---------------- Calculations ----------------
total = filtered[value_col].sum()
trend = sectors = movers = None
compare_note = ""

if auto_date_col:
    freq = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}[granularity]
    filtered["_p"] = filtered["_date"].dt.to_period(freq).astype(str)
    dated = filtered[filtered["_date"].notna()]
    trend = dated.groupby("_p")[value_col].sum().reset_index().sort_values("_p")
    trend["change_%"] = trend[value_col].diff() / trend[value_col].shift().abs().replace(0, np.nan) * 100
    latest = dated["_date"].max()
    if pd.notna(latest):
        year, month = latest.year, latest.month
        same = dated[dated["_date"].dt.month <= month]
        cur_rows = same[same["_date"].dt.year == year]
        prev_rows = same[same["_date"].dt.year == year - 1]
        compare_note = f"{year} vs {year - 1}, months up to {latest:%b}"

if sector_col:
    sectors = (filtered.groupby(sector_col)[value_col].sum()
               .sort_values(ascending=False).head(12).reset_index())

# ---------------- Header + KPIs ----------------
hero(f"{file.name} | {len(filtered):,} of {len(df):,} rows | metric: {value_col}")

cards = [card(f"Total {value_col}", short(total), f"{total:,.0f}", COLORS[0], .05),
         card("Rows", f"{len(filtered):,}", "after filters", COLORS[1], .15)]
if auto_date_col and trend is not None and len(trend):
    cards.append(card("Latest period", str(latest)[:7], f"{len(trend)} {granularity.lower()} points", COLORS[2], .25))
if sector_col and sectors is not None and len(sectors):
    cards.append(card("Leading sector", str(sectors.iloc[0][sector_col]),
                      short(sectors.iloc[0][value_col]), COLORS[4], .35))
st.html('<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_javascript=True)

# ---------------- Tabs ----------------
overview, sector_tab, race, data_tab = st.tabs(
    ["📈 Overview", "🏆 Sectors", "🎬 Animated race", "🗂️ Data"])

with overview:
    if trend is None or trend.empty:
        st.info("No readable date column, so time charts are hidden. Pick a Date column in the sidebar.")
    else:
        st.subheader(f"{value_col} over time")
        y = trend[value_col].cumsum() if cumulative else trend[value_col]
        fig = go.Figure(go.Scatter(x=trend["_p"], y=y, name=value_col, mode="lines+markers",
                                   fill="tozeroy", fillcolor="rgba(56,189,248,.14)",
                                   line=dict(color=COLORS[0], width=3, shape="spline", smoothing=.5)))
        if apply_ma and len(trend) >= 3:
            fig.add_scatter(x=trend["_p"], y=y.rolling(3).mean(), name="3-period average",
                            line=dict(color=COLORS[9], width=2, dash="dot"))
        fig.update_xaxes(type="category")
        show(style(fig, 400))
        st.dataframe(trend.tail(12).style.format({value_col: "{:,.0f}", "change_%": "{:+.1f}%"}, na_rep="-"),
                     width="stretch", hide_index=True)

with sector_tab:
    if sectors is None or sectors.empty:
        st.info("No sector column found. Pick a Sector column in the sidebar.")
    else:
        left, right = st.columns([3, 2])
        with left:
            fig = px.bar(sectors, x=value_col, y=sector_col, orientation="h",
                         color=sector_col, color_discrete_sequence=COLORS)
            fig.update_yaxes(autorange="reversed", title=None)
            show(style(fig, 430).update_layout(showlegend=False))
        with right:
            if (sectors[value_col] >= 0).all() and sectors[value_col].sum() > 0:
                fig = px.pie(sectors, names=sector_col, values=value_col, hole=.62,
                             color_discrete_sequence=COLORS)
                fig.update_traces(textinfo="percent", textposition="inside")
                show(style(fig, 430).update_layout(showlegend=False))

with race:
    if sectors is None or trend is None or len(trend) < 2:
        st.info("The race needs a sector column and at least two periods.")
    else:
        names = sectors[sector_col].tolist()
        grid = (filtered[filtered["_date"].notna()]
                .pivot_table(index="_p", columns=sector_col, values=value_col, aggfunc="sum")
                .reindex(columns=names).fillna(0).sort_index())
        if cumulative:
            grid = grid.cumsum()
        long = grid.reset_index().melt(id_vars="_p", var_name=sector_col, value_name=value_col)
        low, high = min(0, long[value_col].min()), max(0, long[value_col].max())
        fig = px.bar(long, x=value_col, y=sector_col, color=sector_col, orientation="h",
                     animation_frame="_p", animation_group=sector_col, range_x=[low * 1.1, high * 1.1 or 1],
                     color_discrete_sequence=COLORS, category_orders={sector_col: names},
                     labels={"_p": "Period"})
        fig.update_yaxes(title=None)
        st.caption("Press play to watch sectors change over time.")
        show(style(fig, 540).update_layout(showlegend=False))

with data_tab:
    view = filtered.drop(columns=["_p", "_date"], errors="ignore")
    st.dataframe(view.head(500), width="stretch", hide_index=True)
    st.download_button("⬇️ Download filtered CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="filtered.csv", mime="text/csv")
