import html
import io
import re
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Smart Analytics", layout="wide", page_icon="\U0001F9E0",
                   initial_sidebar_state="expanded")

COLORS = ["#38bdf8", "#a78bfa", "#34d399", "#fbbf24", "#f472b6", "#fb7185",
          "#22d3ee", "#818cf8", "#a3e635", "#fb923c", "#e879f9", "#2dd4bf"]

# ---------------- Style + animations ----------------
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


# ---------------- Helpers ----------------
def clean_numeric(series):
    if pd.api.types.is_numeric_dtype(series):
        return series
    s = series.astype(str).str.strip()
    s = s.str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


def parse_period(series):
    s = series.astype(str).str.strip()
    if s.str.match(r"^\d{4}\.\d{1,2}$").mean() > 0.6:
        return pd.to_datetime(s.str.replace(".", "-", regex=False), format="%Y-%m", errors="coerce")
    if s.str.match(r"^\d{4}-\d{1,2}$").mean() > 0.6:
        return pd.to_datetime(s, format="%Y-%m", errors="coerce")
    if s.str.match(r"^\d{6}$").mean() > 0.6:
        return pd.to_datetime(s, format="%Y%m", errors="coerce")
    return pd.to_datetime(s, errors="coerce", format="mixed")


def words(name):
    return set(re.split(r"[^a-z0-9]+", str(name).lower())) - {""}


def pick(cols, names):
    """Exact name first, then a whole word in the name. Never a loose substring."""
    low = {str(c).lower(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    for n in names:
        for c in cols:
            if n in words(c) and not words(c) & {"n", "num", "number", "id", "count", "index"}:
                return c
    return None


def read_dates(series):
    text = series.dropna().astype(str).str.strip()
    if text.empty:
        return None
    sample = text.head(300)
    # Plain numbers are only dates when they look like 2024, 202403 or 2024.03
    if pd.to_numeric(sample, errors="coerce").notna().mean() > 0.6:
        if sample.str.match(r"^(19|20)\d{2}([.]?(0[1-9]|1[0-2]))?$").mean() < 0.9:
            return None
    try:
        parsed = parse_period(series.where(series.notna(), ""))
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed", utc=True)
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_localize(None)
    except (ValueError, TypeError, OverflowError):
        return None
    return parsed if parsed.notna().sum() > 0.6 * len(text) else None


@st.cache_data(show_spinner="Reading your file...")
def load(data):
    # Read everything as text first, so 2020.10 is not turned into 2020.1
    raw = pd.read_csv(io.BytesIO(data), dtype=str)
    numbers = {}
    for c in raw.columns:
        filled = raw[c].notna().sum()
        converted = clean_numeric(raw[c])
        if filled and converted.notna().sum() >= 0.9 * filled:
            numbers[c] = converted
    dates = [c for c in raw.columns if read_dates(raw[c].dropna().head(500)) is not None]
    return raw, numbers, dates


def short(x):
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= size:
            return f"{x / size:,.2f}{unit}"
    return f"{x:,.0f}"


def num(x):
    if pd.isna(x):
        return "-"
    return f"{x:,.2f}" if abs(x) < 1000 and x != int(x) else short(x)


def card(label, value, sub="", color="#38bdf8", delay=0.0, tone=""):
    return (f'<div class="card" style="--c:{color};animation-delay:{delay}s">'
            f'<div class="label">{html.escape(label)}</div>'
            f'<div class="value">{html.escape(value)}</div>'
            f'<div class="sub {tone}">{html.escape(sub) or "&nbsp;"}</div></div>')


COUNT_UP = """
<script>
(() => {
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  document.querySelectorAll('.card .value').forEach(el => {
    const finalText = el.textContent;
    const m = finalText.match(/^([+-]?)([\\d,]+(\\.\\d+)?)([KMBT%]?)$/);
    if (!m) return;
    const target = parseFloat(m[2].replace(/,/g, ''));
    const places = m[3] ? m[3].length - 1 : 0;
    const start = performance.now();
    const step = now => {
      const p = Math.min((now - start) / 1400, 1);
      const v = target * (1 - Math.pow(1 - p, 3));
      el.textContent = p < 1
        ? m[1] + v.toLocaleString('en-US', {minimumFractionDigits: places, maximumFractionDigits: places}) + m[4]
        : finalText;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
})();
</script>
"""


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
st.sidebar.markdown("## \U0001F4E5 Data")
file = st.sidebar.file_uploader("Upload CSV", type="csv")
if file is None:
    hero("Upload your dataset in the sidebar to begin.")
    st.stop()

try:
    raw, numbers, dates = load(file.getvalue())
except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as err:
    st.error(f"Could not read this CSV: {err}")
    st.stop()

df = raw.copy()
for c, converted in numbers.items():
    df[c] = converted
cols = list(df.columns)
st.sidebar.success(f"{len(df):,} rows loaded")

# ---------------- Column choices ----------------
st.sidebar.markdown("## \U0001F9E9 Columns")
ROWS, NONE = "(count rows)", "(none)"

useful = [c for c in numbers if not words(c) & {"id", "index", "unnamed", "code", "year", "month"}]
guess_value = pick(useful, ["values", "value", "amount", "total", "sales", "revenue", "balance", "price"])
if guess_value is None:
    counters = {"n", "num", "number", "count"}
    guess_value = next((c for c in useful if not words(c) & counters), ROWS)
value_options = [ROWS] + list(numbers)
value_col = st.sidebar.selectbox("Number to analyse", value_options, index=value_options.index(guess_value))

guess_date = NONE
for name in ["period", "date", "datetime", "timestamp", "time", "month", "year"]:
    found = pick(cols, [name])
    if found in dates:
        guess_date = found
        break
date_options = [NONE] + dates
date_choice = st.sidebar.selectbox("Date column", date_options, index=date_options.index(guess_date))

categories = [c for c in cols if 2 <= raw[c].nunique() <= 200]
guess_cat = pick(categories, ["inst_sector", "sector", "industry", "category", "type", "status", "job", "region"])
if guess_cat is None:
    guess_cat = next((c for c in categories if c not in numbers and raw[c].nunique() <= 50), NONE)
cat_options = [NONE] + categories
cat_choice = st.sidebar.selectbox("Group by", cat_options, index=cat_options.index(guess_cat))

if value_col == ROWS:
    value_col, how = "Row count", "Sum"
    df[value_col] = 1
else:
    how = st.sidebar.radio("Summarise by", ["Sum", "Average", "Median"], horizontal=True)
agg = {"Sum": "sum", "Average": "mean", "Median": "median"}[how]

period_col = None if date_choice == NONE else date_choice
if period_col:
    parsed = read_dates(raw[period_col])
    if parsed is None:
        st.sidebar.warning(f"'{period_col}' could not be read as dates.")
        period_col = None
    else:
        df["_date"] = parsed
sector_col = None if cat_choice in (NONE, value_col) else cat_choice

# ---------------- Filters ----------------
st.sidebar.markdown("## \U0001F39B\uFE0F Filters")
filtered = df.copy()

trans_col = pick(cols, ["sna08trans", "trans"])
if trans_col and trans_col not in (sector_col, value_col, period_col):
    chosen_t = st.sidebar.multiselect(f"{trans_col} (empty = all)", sorted(raw[trans_col].dropna().unique()))
    if chosen_t:
        filtered = filtered[raw.loc[filtered.index, trans_col].isin(chosen_t)]

if period_col:
    dmin, dmax = df["_date"].min().date(), df["_date"].max().date()
    rng = st.sidebar.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax)
    if len(rng) == 2 and tuple(rng) != (dmin, dmax):
        end = pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
        filtered = filtered[(filtered["_date"] >= pd.Timestamp(rng[0])) & (filtered["_date"] < end)]

if sector_col:
    filtered[sector_col] = raw.loc[filtered.index, sector_col].fillna("(blank)")
    chosen_s = st.sidebar.multiselect(f"{sector_col} (empty = all)",
                                      filtered[sector_col].value_counts().index.tolist())
    if chosen_s:
        filtered = filtered[filtered[sector_col].isin(chosen_s)]

granularity, apply_ma, cumulative = "Yearly", False, False
if period_col:
    granularity = st.sidebar.radio("Granularity", ["Yearly", "Quarterly", "Monthly"])
    apply_ma = st.sidebar.checkbox("Add 3-period moving average", value=True)
    cumulative = how == "Sum" and st.sidebar.checkbox("Cumulative sum", value=False)

if filtered.empty:
    hero("No rows match these filters. Widen the date range or clear a filter.")
    st.stop()

# ---------------- Calculations ----------------
total = filtered[value_col].agg(agg)
trend = sectors = movers = None
compare_note = ""

if period_col:
    freq = {"Yearly": "Y", "Quarterly": "Q", "Monthly": "M"}[granularity]
    filtered["_p"] = filtered["_date"].dt.to_period(freq).astype(str)
    dated = filtered[filtered["_date"].notna()]
    trend = dated.groupby("_p")[value_col].agg(agg).reset_index().sort_values("_p")
    trend["change_%"] = trend[value_col].diff() / trend[value_col].shift().abs().replace(0, np.nan) * 100

    # Fair year-on-year: compare the same months of both years
    latest = dated["_date"].max()
    year, month = latest.year, latest.month
    same = dated[dated["_date"].dt.month <= month]
    cur_rows = same[same["_date"].dt.year == year]
    prev_rows = same[same["_date"].dt.year == year - 1]
    compare_note = f"{year} vs {year - 1}, months up to {latest:%b}"

if sector_col:
    sectors = (filtered.groupby(sector_col)[value_col].agg(agg)
               .sort_values(ascending=False).head(12).reset_index())
    if period_col:
        movers = pd.DataFrame({"previous": prev_rows.groupby(sector_col)[value_col].agg(agg),
                               "current": cur_rows.groupby(sector_col)[value_col].agg(agg)}).dropna()
        movers["change"] = movers["current"] - movers["previous"]
        movers["change_%"] = movers["change"] / movers["previous"].abs().replace(0, np.nan) * 100
        movers = movers.dropna().sort_values("change_%", ascending=False)

# ---------------- Header + KPIs ----------------
hero(f"{file.name} | {len(filtered):,} of {len(df):,} rows | metric: {value_col}")

label = {"Sum": "Total", "Average": "Average", "Median": "Median"}[how]
cards = [card(f"{label} {value_col}", num(total), f"{total:,.2f}", COLORS[0], .05),
         card("Rows", f"{len(filtered):,}", "after filters", COLORS[1], .15)]
if period_col and trend is not None and len(trend):
    cards.append(card("Latest period", str(latest)[:7], f"{len(trend)} {granularity.lower()} points", COLORS[2], .25))
    cur_sum, prev_sum = cur_rows[value_col].agg(agg), prev_rows[value_col].agg(agg)
    if prev_sum != 0:
        pct = (cur_sum - prev_sum) / abs(prev_sum) * 100
        cards.append(card("Year on year", f"{pct:+.1f}%", compare_note, COLORS[3], .35,
                          "good" if pct >= 0 else "bad"))
if sectors is not None and len(sectors):
    cards.append(card("Top group", str(sectors.iloc[0][sector_col]),
                      num(sectors.iloc[0][value_col]), COLORS[4], .45))
st.html('<div class="grid">' + "".join(cards) + "</div>" + COUNT_UP, unsafe_allow_javascript=True)

# ---------------- Smart insights ----------------
insights = []
unusual = pd.DataFrame()
if trend is not None and len(trend) > 1:
    peak = trend.loc[trend[value_col].idxmax()]
    insights.append(f"Highest period: {peak['_p']} at {num(peak[value_col])}.")
    points = dated.groupby("_p")["_date"].nunique().sort_index()
    partial = points.iloc[-1] < points.iloc[-2]
    move = trend["change_%"].iloc[:-1 if partial else None].dropna()
    if partial:
        insights.append(f"{trend['_p'].iloc[-1]} is incomplete, so it is not compared with earlier periods.")
    elif len(move):
        word = "rose" if move.iloc[-1] >= 0 else "fell"
        insights.append(f"The latest period {word} {abs(move.iloc[-1]):.1f}% from the one before.")
    if len(move) >= 6:
        mad = (move - move.median()).abs().median()
        if mad > 0:
            unusual = trend.loc[move[(0.6745 * (move - move.median()) / mad).abs() > 3.5].index]
            if len(unusual):
                insights.append("Unusual jumps or drops: " + ", ".join(unusual["_p"].tail(5)) + ".")
if how == "Sum" and sectors is not None and len(sectors) and total > 0 and (filtered[value_col].dropna() >= 0).all():
    insights.append(f"{sectors.iloc[0][sector_col]} holds {sectors.iloc[0][value_col] / total:.1%} of the total.")
if movers is not None and len(movers):
    for row, name in ((movers.iloc[0], "Strongest"), (movers.iloc[-1], "Weakest")):
        insights.append(f"{name} group year on year: {row.name} ({row['change_%']:+.1f}%).")
        if len(movers) == 1:
            break

values = filtered[value_col].dropna()
numeric_cols = [c for c in numbers if c in filtered and filtered[c].nunique() > 1]
if value_col != "Row count" and len(values):
    insights.append(f"Typical {value_col} is {num(values.median())} (median), "
                    f"ranging from {num(values.min())} to {num(values.max())}.")
    missing = filtered[value_col].isna().mean()
    if missing > 0:
        insights.append(f"{missing:.1%} of rows have no {value_col}.")
related = pd.Series(dtype=float)
if value_col in numeric_cols and len(numeric_cols) > 1:
    related = filtered[numeric_cols].corr()[value_col].drop(value_col).dropna()
    if len(related) and related.abs().max() >= 0.3:
        top_name = related.abs().idxmax()
        insights.append(f"Most closely linked column: {top_name} (correlation {related[top_name]:+.2f}).")
if how != "Sum" and sectors is not None and len(sectors) and period_col is None:
    insights.append(f"Highest group: {sectors.iloc[0][sector_col]} at {num(sectors.iloc[0][value_col])}.")

# ---------------- Tabs ----------------
overview, sector_tab, race, data_tab = st.tabs(
    ["\U0001F4C8 Overview", "\U0001F3C6 Groups", "\U0001F3AC Animated race", "\U0001F5C2\uFE0F Data"])

with overview:
    if insights:
        st.subheader("Smart insights")
        st.html("".join(f'<div class="insight" style="--c:{COLORS[i % 12]};animation-delay:{i * .18}s">'
                        f'{html.escape(t)}</div>' for i, t in enumerate(insights)))
    if trend is not None and not trend.empty:
        st.subheader(f"{value_col} over time")
        y = trend[value_col].cumsum() if cumulative else trend[value_col]
        fig = go.Figure(go.Scatter(x=trend["_p"], y=y, name=value_col, mode="lines+markers",
                                   fill="tozeroy", fillcolor="rgba(56,189,248,.14)",
                                   line=dict(color=COLORS[0], width=3, shape="spline", smoothing=.5)))
        if apply_ma and len(trend) >= 3:
            fig.add_scatter(x=trend["_p"], y=y.rolling(3).mean(), name="3-period average",
                            line=dict(color=COLORS[9], width=2, dash="dot"))
        if len(unusual) and not cumulative:
            fig.add_scatter(x=unusual["_p"], y=unusual[value_col], name="Unusual", mode="markers",
                            marker=dict(size=14, color=COLORS[5], symbol="diamond"))
        fig.update_xaxes(type="category")
        show(style(fig, 400))
        st.dataframe(trend.tail(12).style.format({value_col: "{:,.0f}", "change_%": "{:+.1f}%"}, na_rep="-"),
                     width="stretch", hide_index=True)

    if value_col != "Row count" and len(values):
        st.subheader(f"How {value_col} is spread")
        show(style(px.histogram(filtered, x=value_col, nbins=40, color_discrete_sequence=COLORS), 340))
    if len(related):
        st.subheader(f"What moves with {value_col}")
        best = related.reindex(related.abs().sort_values(ascending=False).head(12).index)
        fig = px.bar(x=best.values, y=best.index.astype(str), orientation="h",
                     color=best.values, color_continuous_scale="RdBu", range_color=[-1, 1],
                     labels={"x": "Correlation", "y": ""})
        fig.update_yaxes(autorange="reversed")
        show(style(fig, 380).update_layout(coloraxis_showscale=False))
    if period_col is None:
        if sectors is not None and len(sectors):
            st.subheader(f"{how} of {value_col} by {sector_col}")
            fig = px.bar(sectors, x=sector_col, y=value_col, color=sector_col,
                         color_discrete_sequence=COLORS)
            fig.update_xaxes(type="category")
            show(style(fig, 360).update_layout(showlegend=False))
        st.info("No date column selected, so time charts are hidden. If your file has one, "
                "pick it under 'Date column' in the sidebar.")

with sector_tab:
    if sectors is None or sectors.empty:
        st.info("Pick a column under 'Group by' in the sidebar.")
    else:
        left, right = st.columns([3, 2])
        with left:
            fig = px.bar(sectors, x=value_col, y=sector_col, orientation="h",
                         color=sector_col, color_discrete_sequence=COLORS)
            fig.update_yaxes(autorange="reversed", title=None)
            show(style(fig, 430).update_layout(showlegend=False))
        with right:
            if how == "Sum" and (sectors[value_col] >= 0).all() and sectors[value_col].sum() > 0:
                fig = px.pie(sectors, names=sector_col, values=value_col, hole=.62,
                             color_discrete_sequence=COLORS)
                fig.update_traces(textinfo="percent", textposition="inside")
                show(style(fig, 430).update_layout(showlegend=False))
            else:
                st.info("The share chart needs a Sum with no negative totals.")
        if period_col:
            st.subheader(f"{sector_col} by period")
            pivot = filtered[filtered["_date"].notna()].pivot_table(
                index=sector_col, columns="_p", values=value_col, aggfunc=agg)
            pivot = pivot.reindex(sectors[sector_col])
            fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Viridis")
            fig.update_xaxes(type="category", title=None)
            fig.update_yaxes(title=None)
            show(style(fig, 430))
        if movers is not None and len(movers):
            st.subheader("Biggest movers")
            st.caption(compare_note)
            st.dataframe(movers.style.format({"previous": "{:,.0f}", "current": "{:,.0f}",
                                              "change": "{:+,.0f}", "change_%": "{:+.1f}%"}), width="stretch")

with race:
    if sectors is None or len(sectors) < 2:
        st.info("The race needs a 'Group by' column with at least two groups.")
    else:
        names = sectors[sector_col].tolist()
        if trend is not None and len(trend) >= 2:
            label = "Period"
            grid = (filtered[filtered["_date"].notna()]
                    .pivot_table(index="_p", columns=sector_col, values=value_col, aggfunc=agg)
                    .reindex(columns=names).fillna(0).sort_index())
            if cumulative:
                grid = grid.cumsum()
            st.caption("Press play to watch the groups change over time.")
        else:
            # No dates: build the result up in equal batches, in file order
            label = "Rows read"
            steps = min(20, len(filtered))
            ends = [round(len(filtered) * (i + 1) / steps) for i in range(steps)]
            grid = pd.DataFrame([filtered.iloc[:end].groupby(sector_col)[value_col].agg(agg)
                                 for end in ends], index=[f"{end:,}" for end in ends])
            grid = grid.reindex(columns=names).fillna(0)
            st.caption(f"Press play to watch the {how.lower()} build up row by row, in file order. "
                       "This is not a time series.")
        grid.index.name = "_step"
        long = grid.reset_index().melt(id_vars="_step", var_name=sector_col, value_name=value_col)
        low, high = min(0, long[value_col].min()), max(0, long[value_col].max())
        fig = px.bar(long, x=value_col, y=sector_col, color=sector_col, orientation="h",
                     animation_frame="_step", animation_group=sector_col,
                     range_x=[low * 1.1, high * 1.1 or 1], color_discrete_sequence=COLORS,
                     category_orders={sector_col: names}, labels={"_step": label})
        fig.update_yaxes(title=None, type="category")
        if fig.layout.updatemenus:
            play = fig.layout.updatemenus[0].buttons[0]
            play.args[1]["frame"]["duration"] = 700
            play.args[1]["transition"]["duration"] = 500
        show(style(fig, 540).update_layout(showlegend=False))

with data_tab:
    view = filtered.drop(columns=["_p", "_date"], errors="ignore")
    st.caption("Showing the first 500 rows. The download has all filtered rows.")
    st.dataframe(view.head(500), width="stretch", hide_index=True)
    st.download_button("\u2B07\uFE0F Download filtered CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="filtered.csv", mime="text/csv")