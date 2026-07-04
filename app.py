import re
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st


# ----------------------------
# Configuration
# ----------------------------
st.set_page_config(page_title="App Review Intelligence Agent", layout="wide")
st.title("📱 App Review Intelligence Agent")
st.caption("Transform app reviews into release-level engineering insights (no API key required).")


# ----------------------------
# Helpers
# ----------------------------
def normalize_text(x: str) -> str:
    if pd.isna(x):
        return ""
    return str(x).strip()


def parse_date(x):
    if pd.isna(x) or str(x).strip() == "":
        return pd.NaT
    try:
        return pd.to_datetime(x, errors="coerce")
    except Exception:
        return pd.NaT


def parse_version(v):
    """
    Parse semantic-ish versions into tuples for sorting/comparison.
    e.g. '2.14.1' -> (2,14,1)
    """
    if pd.isna(v):
        return tuple()
    s = str(v)
    nums = re.findall(r"\d+", s)
    return tuple(int(n) for n in nums) if nums else tuple()


def version_distance_weight(review_version, latest_version):
    """
    Weight recent versions higher.
    Latest = 1.0, previous ~0.8, older ~0.6 floor.
    """
    rv = parse_version(review_version)
    lv = parse_version(latest_version)
    if not rv or not lv:
        return 0.7
    # simple distance by lexicographic order using string ranks from sorted unique versions
    return None  # handled externally by rank map


def classify_sentiment(text, rating):
    text_l = text.lower()
    pos_kw = {
        "love", "great", "awesome", "excellent", "smooth", "fast", "good",
        "helpful", "amazing", "perfect", "nice", "improved"
    }
    neg_kw = {
        "bad", "terrible", "awful", "hate", "bug", "broken", "crash", "slow",
        "lag", "freeze", "issue", "problem", "worse", "drain", "stuck", "error", "fails"
    }

    score = 0
    for w in pos_kw:
        if w in text_l:
            score += 1
    for w in neg_kw:
        if w in text_l:
            score -= 1

    if pd.notna(rating):
        try:
            r = float(rating)
            if r >= 4:
                score += 1
            elif r <= 2:
                score -= 1
        except Exception:
            pass

    if score > 0:
        return "Positive"
    if score < 0:
        return "Negative"
    return "Neutral"


def classify_type(text):
    """
    Distinguish feature request vs bug.
    """
    t = text.lower()
    feature_patterns = [
        r"\bplease add\b", r"\badd\b", r"\bwould like\b", r"\bi wish\b",
        r"\bfeature request\b", r"\bcan you add\b", r"\bneed (a|an)\b",
        r"\bsupport for\b", r"\boption to\b", r"\bwould be nice\b"
    ]
    bug_patterns = [
        r"\bbug\b", r"\bbroken\b", r"\bdoesn'?t work\b", r"\bnot working\b",
        r"\bcrash\b", r"\bfreeze\b", r"\blag\b", r"\bslow\b", r"\berror\b",
        r"\bfailed\b", r"\bissue\b", r"\bproblem\b", r"\bstuck\b", r"\bhang\b"
    ]

    if any(re.search(p, t) for p in bug_patterns):
        return "Bug"
    if any(re.search(p, t) for p in feature_patterns):
        return "Feature Request"
    return "Other"


def detect_themes(text):
    """
    Rule-based multi-label theme tagging.
    """
    t = text.lower()
    theme_rules = {
        "Crash / Stability": [r"\bcrash", r"\bcrashes", r"\bforce close", r"\bkeeps closing", r"\bfreeze", r"\bhang"],
        "Performance / Speed": [r"\bslow", r"\blag", r"\bsluggish", r"\bperformance", r"\btakes forever", r"\bloading"],
        "Login / Authentication": [r"\blogin", r"\bsign in", r"\bpassword", r"\botp", r"\bauth", r"\b2fa"],
        "Payments / Subscription": [r"\bpayment", r"\bcharged", r"\bbilling", r"\bsubscription", r"\brefund", r"\bpurchase"],
        "UI / UX": [r"\bui\b", r"\bux\b", r"\blayout", r"\bdesign", r"\bnavigation", r"\bconfusing", r"\bbutton"],
        "Notifications": [r"\bnotification", r"\balert", r"\bpush\b", r"\breminder"],
        "Sync / Data Loss": [r"\bsync", r"\bdata loss", r"\blost data", r"\bmissing", r"\bnot saved", r"\bdisappeared"],
        "Battery / Resource": [r"\bbattery", r"\bdrain", r"\boverheat", r"\bhot\b", r"\bmemory\b", r"\bcpu\b"],
        "Ads / Monetization": [r"\bads?\b", r"\badvert", r"\btoo many ads", r"\bpaywall"],
        "Feature Gap / Request": [r"\bplease add\b", r"\bfeature request\b", r"\bwould like\b", r"\bi wish\b", r"\boption to\b"]
    }

    matched = []
    for theme, patterns in theme_rules.items():
        if any(re.search(p, t) for p in patterns):
            matched.append(theme)

    if not matched:
        matched = ["General Feedback"]
    return matched


def sentiment_score(sentiment):
    return {"Positive": 1, "Neutral": 0, "Negative": -1}.get(sentiment, 0)


def pick_example_quote(group_df):
    # pick a concise negative quote first, else first available
    neg = group_df[group_df["sentiment"] == "Negative"]
    src = neg if len(neg) else group_df
    txt = src.iloc[0]["review_text"] if len(src) else ""
    txt = str(txt)
    return (txt[:140] + "...") if len(txt) > 140 else txt


def impact_label(theme, bug_mentions, total_mentions, crash_perf_repeated):
    # crash/perf repeated => High
    if crash_perf_repeated and theme in ("Crash / Stability", "Performance / Speed"):
        return "High"
    ratio = bug_mentions / max(total_mentions, 1)
    if ratio >= 0.55 or total_mentions >= 15:
        return "High"
    if ratio >= 0.3 or total_mentions >= 7:
        return "Medium"
    return "Low"


def safe_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ----------------------------
# Sidebar / Input
# ----------------------------
st.sidebar.header("Input Reviews")
st.sidebar.write("Upload CSV with columns like review text, rating, version, and date.")
uploaded = st.sidebar.file_uploader("Upload CSV", type=["csv"])

st.sidebar.markdown("### Optional: Sample Data")
use_sample = st.sidebar.checkbox("Use built-in sample dataset", value=not bool(uploaded))


def load_sample():
    rows = [
        ["App crashes every time I open settings.", 1, "3.4.0", "2026-06-28"],
        ["Please add dark mode and tablet layout.", 4, "3.4.0", "2026-06-27"],
        ["Login OTP never arrives. Can't sign in.", 1, "3.4.0", "2026-06-29"],
        ["Much faster now, good update.", 5, "3.3.2", "2026-06-18"],
        ["Battery drain is terrible after latest version.", 2, "3.4.0", "2026-06-30"],
        ["Subscription charged twice, support not responding.", 1, "3.4.0", "2026-06-26"],
        ["The app is slow on startup.", 2, "3.4.0", "2026-06-25"],
        ["Love the UI refresh.", 5, "3.3.2", "2026-06-20"],
        ["Sync is broken, my notes disappeared.", 1, "3.4.0", "2026-07-01"],
        ["Need export to PDF feature.", 4, "3.3.2", "2026-06-15"],
        ["Keeps freezing while uploading files.", 2, "3.4.0", "2026-07-02"],
        ["Notifications stopped working.", 2, "3.4.0", "2026-07-03"],
        ["Great app overall.", 5, "3.3.2", "2026-06-12"],
        ["Performance got worse than before.", 2, "3.4.0", "2026-07-03"],
    ]
    return pd.DataFrame(rows, columns=["review_text", "rating", "version", "date"])


if uploaded:
    df_raw = pd.read_csv(uploaded)
elif use_sample:
    df_raw = load_sample()
else:
    st.info("Upload a CSV or enable sample data.")
    st.stop()

# ----------------------------
# Column Mapping
# ----------------------------
st.subheader("1) Column Mapping")

text_col = safe_col(df_raw, ["review_text", "review", "text", "content", "comment", "body"])
rating_col = safe_col(df_raw, ["rating", "stars", "score"])
version_col = safe_col(df_raw, ["version", "app_version", "build_version", "release"])
date_col = safe_col(df_raw, ["date", "created_at", "timestamp", "review_date"])

c1, c2, c3, c4 = st.columns(4)
with c1:
    text_col = st.selectbox("Review text column", options=df_raw.columns, index=list(df_raw.columns).index(text_col) if text_col else 0)
with c2:
    rating_options = ["(none)"] + list(df_raw.columns)
    default_rating_idx = rating_options.index(rating_col) if rating_col in rating_options else 0
    rating_sel = st.selectbox("Rating column", options=rating_options, index=default_rating_idx)
    rating_col = None if rating_sel == "(none)" else rating_sel
with c3:
    version_options = ["(none)"] + list(df_raw.columns)
    default_version_idx = version_options.index(version_col) if version_col in version_options else 0
    version_sel = st.selectbox("Version column", options=version_options, index=default_version_idx)
    version_col = None if version_sel == "(none)" else version_sel
with c4:
    date_options = ["(none)"] + list(df_raw.columns)
    default_date_idx = date_options.index(date_col) if date_col in date_options else 0
    date_sel = st.selectbox("Date column", options=date_options, index=default_date_idx)
    date_col = None if date_sel == "(none)" else date_sel


# ----------------------------
# Preprocess
# ----------------------------
df = pd.DataFrame()
df["review_text"] = df_raw[text_col].apply(normalize_text)
df = df[df["review_text"].str.len() > 0].copy()

df["rating"] = pd.to_numeric(df_raw[rating_col], errors="coerce") if rating_col else np.nan
df["version"] = df_raw[version_col].astype(str) if version_col else "unknown"
df["date"] = df_raw[date_col].apply(parse_date) if date_col else pd.NaT

# fill missing dates with "today" for ordering fallback
today = pd.Timestamp(datetime.utcnow().date())
df["date"] = df["date"].fillna(today)

# find version recency rank
unique_versions = sorted(df["version"].dropna().unique(), key=lambda x: parse_version(x))
version_rank = {v: i for i, v in enumerate(unique_versions)}
latest_version = unique_versions[-1] if unique_versions else "unknown"

max_rank = max(version_rank.values()) if version_rank else 1
def recency_weight(v):
    # map oldest..latest to 0.6..1.0
    r = version_rank.get(v, max_rank // 2)
    if max_rank == 0:
        return 1.0
    return 0.6 + 0.4 * (r / max_rank)

df["version_weight"] = df["version"].apply(recency_weight)

# classify
df["type"] = df["review_text"].apply(classify_type)
df["sentiment"] = [classify_sentiment(t, r) for t, r in zip(df["review_text"], df["rating"])]

# explode themes
df["themes"] = df["review_text"].apply(detect_themes)
exploded = df.explode("themes").rename(columns={"themes": "theme"})

# weighted mention (recent versions higher)
exploded["weighted_mention"] = exploded["version_weight"]


# ----------------------------
# Analytics
# ----------------------------
st.subheader("2) Insights")

# Theme aggregation
theme_rows = []
for theme, g in exploded.groupby("theme"):
    mentions = len(g)
    weighted_mentions = g["weighted_mention"].sum()
    bug_mentions = (g["type"] == "Bug").sum()
    affected_version = g["version"].value_counts().idxmax() if len(g) else "unknown"
    crash_perf_repeated = mentions >= 3
    impact = impact_label(theme, bug_mentions, mentions, crash_perf_repeated)
    quote = pick_example_quote(g)

    theme_rows.append({
        "Theme": theme,
        "Impact": impact,
        "Mentions": mentions,
        "Weighted Mentions": round(weighted_mentions, 2),
        "Affected Version": affected_version,
        "Example Quote": quote,
        "Bug Mentions": int(bug_mentions),
        "Feature Requests": int((g["type"] == "Feature Request").sum())
    })

theme_df = pd.DataFrame(theme_rows)
if len(theme_df):
    theme_df = theme_df.sort_values(by=["Weighted Mentions", "Mentions"], ascending=False)

# Version-specific regressions
regressions = []
if "unknown" not in df["version"].unique() or len(df["version"].unique()) > 1:
    version_order = sorted(df["version"].unique(), key=lambda x: parse_version(x))
    for i in range(1, len(version_order)):
        prev_v, curr_v = version_order[i - 1], version_order[i]
        prev = df[df["version"] == prev_v]
        curr = df[df["version"] == curr_v]
        if len(prev) < 2 or len(curr) < 2:
            continue

        prev_neg = (prev["sentiment"] == "Negative").mean()
        curr_neg = (curr["sentiment"] == "Negative").mean()

        # per-theme spike
        prev_theme = exploded[exploded["version"] == prev_v]["theme"].value_counts(normalize=True)
        curr_theme = exploded[exploded["version"] == curr_v]["theme"].value_counts(normalize=True)

        for th in set(prev_theme.index).union(set(curr_theme.index)):
            p = prev_theme.get(th, 0)
            c = curr_theme.get(th, 0)
            if c - p >= 0.2 and c >= 0.25:  # meaningful spike
                regressions.append(f"{th} complaints spiked in {curr_v} vs {prev_v} ({c:.0%} vs {p:.0%} of themed mentions).")

        if curr_neg - prev_neg >= 0.15:
            regressions.append(
                f"Overall negative sentiment increased in {curr_v} vs {prev_v} ({curr_neg:.0%} vs {prev_neg:.0%})."
            )

# Sentiment trend shift
sentiment_shift = "No strong shift detected."
if len(df):
    # Compare last 30% (recent by date) vs first 30%
    dfx = df.sort_values("date")
    n = len(dfx)
    k = max(1, int(0.3 * n))
    early = dfx.head(k)
    recent = dfx.tail(k)

    early_score = early["sentiment"].map(sentiment_score).mean()
    recent_score = recent["sentiment"].map(sentiment_score).mean()
    delta = recent_score - early_score

    if delta <= -0.3:
        sentiment_shift = f"Sentiment shifted negative (score {early_score:.2f} → {recent_score:.2f})."
    elif delta >= 0.3:
        sentiment_shift = f"Sentiment shifted positive (score {early_score:.2f} → {recent_score:.2f})."
    else:
        sentiment_shift = f"Sentiment relatively stable (score {early_score:.2f} → {recent_score:.2f})."

# Priority recommendations
priority_items = []

def add_priority(label, condition, rationale, bucket):
    if condition:
        priority_items.append({"Priority": bucket, "Item": label, "Rationale": rationale})

theme_lookup = theme_df.set_index("Theme") if len(theme_df) else pd.DataFrame()

def theme_mentions(theme):
    if len(theme_lookup) and theme in theme_lookup.index:
        return int(theme_lookup.loc[theme, "Mentions"])
    return 0

def theme_impact(theme):
    if len(theme_lookup) and theme in theme_lookup.index:
        return str(theme_lookup.loc[theme, "Impact"])
    return "Low"

# P0: repeated crash/performance complaints
add_priority(
    "Stability hotfix: investigate top crash paths and freeze reports",
    theme_mentions("Crash / Stability") >= 2,
    "Repeated crash/freeze complaints are high-severity and release-blocking.",
    "P0",
)
add_priority(
    "Performance remediation: startup latency and lag profiling",
    theme_mentions("Performance / Speed") >= 3,
    "Repeated performance issues directly degrade retention.",
    "P0",
)

# P1
add_priority(
    "Fix login/auth reliability (OTP/sign-in failures)",
    theme_mentions("Login / Authentication") >= 2,
    "Users unable to log in cannot use the product.",
    "P1",
)
add_priority(
    "Repair sync/data integrity path and add recovery guardrails",
    theme_mentions("Sync / Data Loss") >= 1,
    "Data loss complaints damage trust and can trigger churn.",
    "P1",
)
add_priority(
    "Resolve billing/subscription errors and improve charge transparency",
    theme_mentions("Payments / Subscription") >= 1,
    "Payment complaints create support/legal risk and refund burden.",
    "P1",
)

# P2 feature asks
add_priority(
    "Evaluate high-frequency feature requests for roadmap (e.g., dark mode/export)",
    int((df["type"] == "Feature Request").sum()) >= 2,
    "Requested features should be prioritized after reliability blockers.",
    "P2",
)

# ensure top 5
if len(priority_items) < 5 and len(theme_df):
    for _, r in theme_df.head(10).iterrows():
        t = r["Theme"]
        if any(t.lower() in p["Item"].lower() for p in priority_items):
            continue
        p = "P2"
        if r["Impact"] == "High":
            p = "P1"
        priority_items.append({
            "Priority": p,
            "Item": f"Address {t} pain points",
            "Rationale": f"{int(r['Mentions'])} mentions, impact={r['Impact']}."
        })
        if len(priority_items) >= 5:
            break

priority_items = priority_items[:5]
priority_order = {"P0": 0, "P1": 1, "P2": 2}
priority_items = sorted(priority_items, key=lambda x: priority_order.get(x["Priority"], 9))


# ----------------------------
# Output
# ----------------------------
st.markdown("## Executive Summary (max 5 bullets)")
exec_bullets = []

if len(theme_df):
    top_theme = theme_df.iloc[0]
    exec_bullets.append(
        f"Top feedback theme: **{top_theme['Theme']}** ({int(top_theme['Mentions'])} mentions, impact **{top_theme['Impact']}**)."
    )

exec_bullets.append(f"Most affected version in recent weighted analysis: **{latest_version}**.")
exec_bullets.append(f"Sentiment trend: **{sentiment_shift}**")

bug_count = int((df["type"] == "Bug").sum())
fr_count = int((df["type"] == "Feature Request").sum())
exec_bullets.append(f"Feedback mix: **{bug_count} bugs** vs **{fr_count} feature requests**.")

if regressions:
    exec_bullets.append(f"Detected **{len(regressions)}** regression alert(s) across versions.")
else:
    exec_bullets.append("No strong version regression spikes detected with current sample size.")

for b in exec_bullets[:5]:
    st.markdown(f"- {b}")

st.markdown("## Theme Table")
if len(theme_df):
    show_cols = ["Theme", "Impact", "Mentions", "Affected Version", "Example Quote"]
    st.dataframe(theme_df[show_cols], use_container_width=True)
else:
    st.write("No themes detected.")

st.markdown("## Regression Alerts")
if regressions:
    for r in regressions:
        st.markdown(f"- 🚨 {r}")
else:
    st.write("No critical regression alerts detected.")

st.markdown("## Recommended Fixes by Priority (P0/P1/P2)")
if priority_items:
    for item in priority_items:
        st.markdown(f"- **{item['Priority']}** — {item['Item']}  \n  _{item['Rationale']}_")
else:
    st.write("Insufficient data to generate priorities.")

with st.expander("Preview processed data"):
    st.dataframe(df.head(50), use_container_width=True)

st.caption(
    "Rules applied: recent versions weighted higher, bug vs feature request distinction, "
    "and repeated crash/performance complaints prioritized."
)