"""
Exploratory Data Analysis (EDA) Dashboard
=========================================
An interactive Streamlit application that analyses any CSV / Excel dataset
(or a built-in sample dataset) and uncovers patterns, trends, relationships
and key influencing factors using statistical summaries and visualisations.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import math
import re
import warnings
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # non-interactive backend, required for Streamlit
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from pandas.api import types as ptypes

# --------------------------------------------------------------------------- #
# Page configuration & global style
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="EDA Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PRIMARY = "#1E63D6"
DARK_BLUE = "#0B3D91"
MID_BLUE = "#4C8DF6"
LIGHT_BLUE = "#8FB8FA"
ACCENT = "#E4572E"
GREEN = "#2A9D8F"

sns.set_theme(
    style="whitegrid",
    palette=[PRIMARY, MID_BLUE, LIGHT_BLUE, DARK_BLUE, GREEN, ACCENT],
    rc={
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.edgecolor": "#C9D6EE",
        "grid.color": "#E6EDF9",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    },
)

CUSTOM_CSS = """
<style>
.stApp { background-color: #F5F8FF; }
section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #DCE6F8; }
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #DCE6F8; border-left: 5px solid #1E63D6;
    padding: 14px 16px; border-radius: 12px; box-shadow: 0 2px 8px rgba(30, 99, 214, 0.08);
}
div[data-testid="stMetricLabel"] p { color: #4A5A78; font-weight: 600; }
div[data-testid="stMetricValue"] { color: #0B3D91; }
.hero {
    background: linear-gradient(120deg, #0B3D91 0%, #1E63D6 60%, #4C8DF6 100%);
    padding: 22px 28px; border-radius: 14px; margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(30, 99, 214, 0.25);
}
.hero-title { color: #FFFFFF; font-size: 1.9rem; font-weight: 700; line-height: 1.25; }
.hero-sub { color: #DCE9FF; font-size: 1rem; margin-top: 4px; }
.side-title { color: #0B3D91; font-size: 1.35rem; font-weight: 800; margin-bottom: 2px; }
.side-sub { color: #6B7A99; font-size: 0.85rem; margin-bottom: 10px; }
.card {
    background: #FFFFFF; border: 1px solid #DCE6F8; border-radius: 12px;
    padding: 16px 18px; height: 100%; box-shadow: 0 2px 8px rgba(30, 99, 214, 0.06);
}
.card h4 { color: #0B3D91; margin: 0 0 6px 0; }
.card p { color: #4A5A78; margin: 0; font-size: 0.93rem; }
h2, h3 { color: #0B3D91; }
button[kind="primary"] { background-color: #1E63D6; }
</style>
"""

PAGES = {
    "📋 Overview": "overview",
    "🧹 Data Cleaning": "cleaning",
    "📈 EDA & Visualizations": "eda",
    "🔗 Correlation": "correlation",
    "💡 Automated Insights": "insights",
    "📄 Export Report": "report",
}

TYPE_OPTIONS = ["Numeric (float)", "Integer", "Text", "Category", "Datetime", "Boolean"]
MISSING_STRATEGIES = [
    "Drop rows with missing values",
    "Fill with mean (numeric only)",
    "Fill with median (numeric only)",
    "Fill with mode (most frequent)",
    "Fill with a constant value",
]
BOOL_MAP = {
    "true": True, "false": False, "yes": True, "no": False, "y": True, "n": False,
    "t": True, "f": False, "1": True, "0": False, "1.0": True, "0.0": False,
}


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def fmt_bytes(num: float) -> str:
    """Human-readable size."""
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:,.0f} {unit}" if unit == "B" else f"{num:,.2f} {unit}"
        num /= 1024
    return f"{num:,.2f} GB"


def to_float(s: pd.Series) -> pd.Series:
    """Safely convert a series to float64 (NaN for non-numeric / inf)."""
    out = pd.to_numeric(s, errors="coerce").astype("float64")
    return out.replace([np.inf, -np.inf], np.nan)


def column_groups(df: pd.DataFrame):
    """Return (numeric, categorical, datetime) column lists."""
    numeric, categorical, datetimes = [], [], []
    for c in df.columns:
        s = df[c]
        if ptypes.is_bool_dtype(s):
            categorical.append(c)
        elif ptypes.is_numeric_dtype(s):
            numeric.append(c)
        elif ptypes.is_datetime64_any_dtype(s):
            datetimes.append(c)
        else:
            categorical.append(c)
    return numeric, categorical, datetimes


def kind_lookup(df: pd.DataFrame) -> dict:
    numeric, categorical, datetimes = column_groups(df)
    kinds = {c: "Numeric" for c in numeric}
    kinds.update({c: "Categorical" for c in categorical})
    kinds.update({c: "Datetime" for c in datetimes})
    return kinds


def show_fig(fig) -> None:
    """Render a Matplotlib figure and free memory."""
    try:
        fig.tight_layout()
    except Exception:  # pragma: no cover - layout is cosmetic only
        pass
    st.pyplot(fig)
    plt.close(fig)


def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(
        f'<div class="hero"><div class="hero-title">{title}</div>'
        f'<div class="hero-sub">{subtitle}</div></div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def init_state() -> None:
    defaults = {
        "raw_df": None,
        "df": None,
        "dataset_name": None,
        "log": [],
        "ver": 0,
        "last_upload_id": None,
        "flash": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def set_dataset(df: pd.DataFrame, name: str) -> None:
    st.session_state.raw_df = df.copy()
    st.session_state.df = df.copy()
    st.session_state.dataset_name = name
    st.session_state.log = []
    st.session_state.ver += 1
    st.session_state.flash = ("success", f"Loaded **{name}** — {df.shape[0]:,} rows × {df.shape[1]} columns.")


def flash(message: str, kind: str = "success") -> None:
    st.session_state.flash = (kind, message)


def show_flash() -> None:
    item = st.session_state.get("flash")
    if item:
        kind, message = item
        getattr(st, kind, st.info)(message)
        st.session_state.flash = None


def commit(new_df: pd.DataFrame, message: str, kind: str = "success") -> None:
    """Store a modified dataframe, log the step and refresh the app."""
    st.session_state.df = new_df.reset_index(drop=True)
    st.session_state.log.append(f"{datetime.now():%H:%M:%S} — {message}")
    st.session_state.ver += 1
    flash(message, kind)
    st.rerun()


# --------------------------------------------------------------------------- #
# Data loading
# --------------------------------------------------------------------------- #
def _tidy_loaded_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and blank strings after reading a file."""
    new_cols, seen = [], {}
    for c in df.columns:
        name = str(c).strip() or "column"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        new_cols.append(name)
    df.columns = new_cols
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    for c in df.columns:
        if not ptypes.is_numeric_dtype(df[c]) and not ptypes.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].replace(r"^\s*$", np.nan, regex=True)
    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Reading file…")
def read_file(file_bytes: bytes, filename: str, sheet: str | None = None) -> pd.DataFrame:
    """Read a CSV or Excel upload into a DataFrame."""
    lower = filename.lower()
    if lower.endswith(".csv"):
        try:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1")
        if df.shape[1] == 1:  # maybe a ; or tab separated file
            try:
                alt = pd.read_csv(io.BytesIO(file_bytes), encoding="latin-1", sep=None, engine="python")
                if alt.shape[1] > 1:
                    df = alt
            except Exception:
                pass
    elif lower.endswith((".xlsx", ".xlsm")):
        df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet if sheet else 0, engine="openpyxl")
    else:
        raise ValueError("Unsupported file type. Please upload a .csv or .xlsx file.")
    return _tidy_loaded_frame(df)


def make_sample_dataset(seed: int = 42, n: int = 1000) -> pd.DataFrame:
    """Synthetic retail-sales data with realistic quirks (missing values,
    duplicates, outliers and genuine relationships) for instant testing."""
    rng = np.random.default_rng(seed)
    order_date = pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, n), unit="D")
    region = rng.choice(["North", "South", "East", "West", "Central"], n, p=[0.25, 0.2, 0.2, 0.2, 0.15])
    category = rng.choice(
        ["Electronics", "Furniture", "Clothing", "Grocery", "Sports"], n, p=[0.25, 0.15, 0.25, 0.2, 0.15]
    )
    segment = rng.choice(["Consumer", "Corporate", "Small Business"], n, p=[0.55, 0.3, 0.15])
    base_price = {"Electronics": 320, "Furniture": 210, "Clothing": 45, "Grocery": 12, "Sports": 75}
    unit_price = np.array([base_price[c] for c in category]) * rng.normal(1, 0.08, n)
    marketing = rng.gamma(2.0, 500.0, n)
    units = np.maximum(rng.poisson(6 + marketing / 110), 1).astype(int)
    spike = rng.choice(n, 6, replace=False)  # inject a few extreme orders
    units[spike] = units[spike] * 8
    discount = rng.choice([0, 0.05, 0.10, 0.15, 0.20, 0.25], n, p=[0.3, 0.2, 0.2, 0.15, 0.1, 0.05])
    delivery_days = rng.integers(1, 11, n)
    revenue = units * unit_price * (1 - discount)
    profit = revenue * (0.28 - 0.6 * discount + rng.normal(0, 0.03, n))
    rating = np.clip(4.7 - 0.18 * delivery_days + rng.normal(0, 0.35, n), 1, 5).round(1)

    df = pd.DataFrame(
        {
            "Order_ID": [f"ORD-{i + 1:05d}" for i in range(n)],
            "Order_Date": order_date,
            "Region": region,
            "Category": category,
            "Customer_Segment": segment,
            "Units_Sold": units,
            "Unit_Price": unit_price.round(2),
            "Discount": discount,
            "Marketing_Spend": marketing.round(2),
            "Delivery_Days": delivery_days,
            "Revenue": revenue.round(2),
            "Profit": profit.round(2),
            "Customer_Rating": rating,
        }
    )
    # Inject missing values
    df.loc[rng.choice(n, int(0.08 * n), replace=False), "Customer_Rating"] = np.nan
    df.loc[rng.choice(n, int(0.03 * n), replace=False), "Discount"] = np.nan
    df.loc[rng.choice(n, int(0.02 * n), replace=False), "Region"] = np.nan
    # Inject duplicate rows
    df = pd.concat([df, df.sample(15, random_state=seed)], ignore_index=True)
    return df


# --------------------------------------------------------------------------- #
# Data-type detection & conversion
# --------------------------------------------------------------------------- #
def _numeric_text(s: pd.Series) -> pd.Series:
    """Strip currency symbols / separators from text so it can be parsed."""
    if ptypes.is_numeric_dtype(s) and not ptypes.is_bool_dtype(s):
        return s
    mask = s.isna()
    out = s.astype(str).str.replace(r"[,\$€£₹%\s]", "", regex=True)
    return out.where(~mask, np.nan)


def detect_type_issues(df: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    """Find text columns that really contain numbers or dates."""
    issues = []
    for c in df.columns:
        s = df[c]
        if ptypes.is_numeric_dtype(s) or ptypes.is_datetime64_any_dtype(s) or ptypes.is_bool_dtype(s):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        sample = non_null.astype(str).str.strip()
        if len(sample) > 2000:
            sample = sample.sample(2000, random_state=0)
        numeric = pd.to_numeric(sample.str.replace(r"[,\$€£₹%\s]", "", regex=True), errors="coerce")
        if numeric.notna().mean() >= 0.9:
            issues.append((c, str(s.dtype), "Numeric", f"{numeric.notna().mean():.0%} of values look numeric"))
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
            except Exception:
                continue
        if parsed.notna().mean() >= 0.9:
            issues.append((c, str(s.dtype), "Datetime", f"{parsed.notna().mean():.0%} of values look like dates"))
    return issues


def convert_series(s: pd.Series, target: str) -> pd.Series:
    """Convert a column to the requested type (invalid values become NaN)."""
    if target == "Numeric (float)":
        if ptypes.is_bool_dtype(s):
            return s.astype("float64")
        return to_float(_numeric_text(s))
    if target == "Integer":
        num = to_float(_numeric_text(s)).round()
        return num.astype("int64") if num.notna().all() else num.astype("Int64")
    if target == "Text":
        mask = s.isna()
        return s.astype(str).where(~mask, np.nan)
    if target == "Category":
        return s.astype("category")
    if target == "Datetime":
        if ptypes.is_numeric_dtype(s):
            return pd.to_datetime(s, errors="coerce")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return pd.to_datetime(s, errors="coerce", format="mixed")
    if target == "Boolean":
        mapped = s.astype(str).str.strip().str.lower().map(BOOL_MAP)
        return mapped.astype("boolean")
    raise ValueError(f"Unknown target type: {target}")


def auto_fix_types(df: pd.DataFrame, issues) -> tuple[pd.DataFrame, list[str]]:
    out, notes = df.copy(), []
    for col, _, suggestion, _ in issues:
        if suggestion == "Numeric":
            conv = convert_series(out[col], "Numeric (float)")
            if conv.notna().any() and conv.notna().all() and ((conv % 1) == 0).all():
                conv = conv.astype("int64")
        else:
            conv = convert_series(out[col], "Datetime")
        out[col] = conv
        notes.append(f"{col} → {conv.dtype}")
    return out, notes


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    miss = df.isna().sum()
    out = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Missing": miss.values,
            "Missing %": (miss.values / max(len(df), 1) * 100).round(2),
            "Unique": df.nunique(dropna=True).values,
        }
    )
    return out.sort_values("Missing", ascending=False).reset_index(drop=True)


def iqr_outlier_summary(df: pd.DataFrame, cols: list[str], k: float = 1.5) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = to_float(df[c]).dropna()
        if s.empty:
            continue
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        n_low, n_high = int((s < lower).sum()), int((s > upper).sum())
        total = n_low + n_high
        rows.append(
            {
                "Column": c,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Lower Bound": lower,
                "Upper Bound": upper,
                "Low Outliers": n_low,
                "High Outliers": n_high,
                "Total Outliers": total,
                "Outlier %": round(total / len(s) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def skew_label(value: float) -> str:
    if pd.isna(value):
        return "n/a"
    a = abs(value)
    if a < 0.5:
        return "Approximately symmetric"
    side = "right" if value > 0 else "left"
    return f"{'Moderately' if a < 1 else 'Highly'} {side}-skewed"


def summary_statistics(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = to_float(df[c]).dropna()
        if s.empty:
            continue
        mode = s.mode()
        skew = float(s.skew()) if len(s) > 2 else np.nan
        kurt = float(s.kurt()) if len(s) > 3 else np.nan
        rows.append(
            {
                "Column": c,
                "Count": int(s.count()),
                "Mean": s.mean(),
                "Median": s.median(),
                "Mode": mode.iloc[0] if not mode.empty else np.nan,
                "Std Dev": s.std(),
                "Min": s.min(),
                "25%": s.quantile(0.25),
                "50%": s.quantile(0.50),
                "75%": s.quantile(0.75),
                "Max": s.max(),
                "Skewness": skew,
                "Kurtosis": kurt,
                "Distribution": skew_label(skew),
            }
        )
    return pd.DataFrame(rows)


def categorical_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        if s.empty:
            continue
        counts = s.astype(str).value_counts()
        rows.append(
            {
                "Column": c,
                "Unique": int(s.nunique()),
                "Most Frequent": counts.index[0],
                "Frequency": int(counts.iloc[0]),
                "Share %": round(counts.iloc[0] / len(s) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_corr(df: pd.DataFrame, cols: list[str], method: str = "pearson") -> pd.DataFrame:
    if len(cols) < 2:
        return pd.DataFrame()
    data = df[cols].apply(to_float)
    data = data.loc[:, data.nunique(dropna=True) > 1]
    if data.shape[1] < 2:
        return pd.DataFrame()
    if method == "kendall" and len(data) > 5000:
        data = data.sample(5000, random_state=0)
    return data.corr(method=method)


def strength_label(r: float) -> str:
    a = abs(r)
    if a >= 0.9:
        return "Very strong"
    if a >= 0.7:
        return "Strong"
    if a >= 0.5:
        return "Moderate"
    if a >= 0.3:
        return "Weak"
    return "Very weak"


def strong_pairs(corr: pd.DataFrame, threshold: float) -> pd.DataFrame:
    cols = ["Feature A", "Feature B", "Correlation", "Strength", "Direction"]
    rows = []
    names = list(corr.columns)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            v = corr.iloc[i, j]
            if pd.notna(v) and abs(v) >= threshold:
                rows.append(
                    {
                        "Feature A": names[i],
                        "Feature B": names[j],
                        "Correlation": float(v),
                        "Strength": strength_label(v),
                        "Direction": "🔺 Positive" if v > 0 else "🔻 Negative",
                    }
                )
    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out = out.reindex(out["Correlation"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out


def correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    """Eta: association between a categorical and a numeric variable (0–1)."""
    d = pd.DataFrame({"c": categories, "v": values}).dropna()
    if d.empty or d["c"].nunique() < 2:
        return np.nan
    overall = d["v"].mean()
    g = d.groupby("c", observed=True)["v"].agg(["count", "mean"])
    ss_between = float((g["count"] * (g["mean"] - overall) ** 2).sum())
    ss_total = float(((d["v"] - overall) ** 2).sum())
    return float(np.sqrt(ss_between / ss_total)) if ss_total > 0 else np.nan


def quality_score(df: pd.DataFrame) -> int:
    """Simple heuristic 0-100 data-quality score."""
    if df.empty or df.shape[1] == 0:
        return 0
    miss_pct = df.isna().sum().sum() / (df.shape[0] * df.shape[1]) * 100
    dup_pct = df.duplicated().sum() / len(df) * 100
    issues = len(detect_type_issues(df))
    numeric, _, _ = column_groups(df)
    summ = iqr_outlier_summary(df, numeric)
    out_cols = int((summ["Outlier %"] > 5).sum()) if not summ.empty else 0
    score = 100 - min(35, miss_pct * 2) - min(20, dup_pct * 2) - min(15, issues * 5) - min(15, out_cols * 3)
    return int(max(0, round(score)))


# --------------------------------------------------------------------------- #
# Automated insights & report
# --------------------------------------------------------------------------- #
def generate_insights(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """Return a list of (section, level, message). level: success/info/warning/error."""
    out: list[tuple[str, str, str]] = []
    n_rows, n_cols = df.shape
    if n_rows == 0 or n_cols == 0:
        return [("Dataset", "error", "The dataset is empty — load or restore data to continue.")]

    numeric, categorical, datetimes = column_groups(df)
    out.append(
        (
            "Dataset",
            "info",
            f"The dataset contains **{n_rows:,} rows** and **{n_cols} columns** "
            f"({len(numeric)} numeric, {len(categorical)} categorical, {len(datetimes)} date/time).",
        )
    )
    if n_rows < 100:
        out.append(("Dataset", "warning", "The dataset is small (< 100 rows); statistical patterns may be unreliable."))
    for c in datetimes:
        s = df[c].dropna()
        if not s.empty:
            out.append(
                ("Dataset", "info", f"Date column `{c}` spans **{s.min():%Y-%m-%d}** to **{s.max():%Y-%m-%d}** ({(s.max() - s.min()).days:,} days).")
            )
            break

    # ---- data quality
    total_missing = int(df.isna().sum().sum())
    miss_pct_total = total_missing / (n_rows * n_cols) * 100
    if total_missing == 0:
        out.append(("Data Quality", "success", "No missing values were found — the dataset is complete."))
    else:
        pct = df.isna().mean() * 100
        severe = pct[pct >= 30].sort_values(ascending=False)
        moderate = pct[(pct >= 5) & (pct < 30)].sort_values(ascending=False)
        out.append(("Data Quality", "info", f"**{total_missing:,}** cells are missing ({miss_pct_total:.2f}% of all cells)."))
        if not severe.empty:
            txt = ", ".join(f"`{c}` ({v:.1f}%)" for c, v in severe.head(5).items())
            out.append(("Data Quality", "error", f"High missing-value alert (≥ 30%): {txt}. Consider dropping these columns."))
        if not moderate.empty:
            txt = ", ".join(f"`{c}` ({v:.1f}%)" for c, v in moderate.head(5).items())
            out.append(("Data Quality", "warning", f"Moderate missing values (5–30%): {txt}. Imputation is recommended."))
        if severe.empty and moderate.empty:
            out.append(("Data Quality", "success", "Missing values are low (< 5% per column) and easy to handle."))

    dups = int(df.duplicated().sum())
    if dups:
        out.append(("Data Quality", "warning", f"**{dups:,}** duplicate rows detected ({dups / n_rows * 100:.2f}%). Remove them to avoid biased statistics."))
    else:
        out.append(("Data Quality", "success", "No duplicate rows were found."))

    for col, dtype, suggestion, detail in detect_type_issues(df)[:5]:
        out.append(("Data Quality", "warning", f"Column `{col}` is stored as `{dtype}` but looks **{suggestion.lower()}** ({detail}). Convert its data type."))

    constant = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant:
        out.append(("Data Quality", "warning", "Constant columns carry no information: " + ", ".join(f"`{c}`" for c in constant[:6]) + "."))
    id_like = [c for c in categorical if n_rows > 20 and df[c].nunique(dropna=True) == n_rows]
    if id_like:
        out.append(("Data Quality", "info", "Likely identifier columns (all values unique): " + ", ".join(f"`{c}`" for c in id_like[:6]) + ". Exclude them from modelling."))

    # ---- distributions & outliers
    summ = iqr_outlier_summary(df, numeric)
    if not summ.empty:
        flagged = summ[summ["Outlier %"] >= 5].sort_values("Outlier %", ascending=False)
        any_out = summ[summ["Total Outliers"] > 0].sort_values("Total Outliers", ascending=False)
        if not flagged.empty:
            txt = ", ".join(f"`{r['Column']}` ({r['Outlier %']:.1f}%)" for _, r in flagged.head(5).iterrows())
            out.append(("Distributions & Outliers", "warning", f"Columns with many IQR outliers (≥ 5%): {txt}."))
        elif not any_out.empty:
            txt = ", ".join(f"`{r['Column']}` ({int(r['Total Outliers'])})" for _, r in any_out.head(4).iterrows())
            out.append(("Distributions & Outliers", "info", f"A few outliers were detected (IQR rule): {txt}. Review whether they are errors or genuine extremes."))
        else:
            out.append(("Distributions & Outliers", "success", "No outliers were detected using the IQR rule."))

    stats = summary_statistics(df, numeric)
    if not stats.empty:
        skewed = stats[stats["Skewness"].abs() > 1].sort_values("Skewness", key=lambda s: s.abs(), ascending=False)
        if not skewed.empty:
            txt = ", ".join(f"`{r['Column']}` ({r['Skewness']:+.2f})" for _, r in skewed.head(5).iterrows())
            out.append(("Distributions & Outliers", "info", f"Highly skewed distributions: {txt}. A log / square-root transform may help."))
        else:
            out.append(("Distributions & Outliers", "success", "Numeric distributions are reasonably symmetric (|skewness| ≤ 1)."))

    # ---- categorical balance
    for c in categorical:
        n_unique = df[c].nunique(dropna=True)
        if 2 <= n_unique <= 30:
            share = df[c].astype(str).value_counts(normalize=True).iloc[0]
            if share >= 0.8:
                top = df[c].astype(str).value_counts().index[0]
                out.append(("Categorical Features", "info", f"`{c}` is imbalanced: **{top}** makes up {share:.0%} of records."))
    if categorical and not any(s == "Categorical Features" for s, _, _ in out):
        out.append(("Categorical Features", "success", "No heavily imbalanced categorical columns were found."))

    # ---- relationships
    corr = compute_corr(df, numeric)
    if corr.empty:
        out.append(("Relationships", "info", "At least two non-constant numeric columns are needed for correlation analysis."))
    else:
        pairs = strong_pairs(corr, 0.7)
        if pairs.empty:
            out.append(("Relationships", "info", "No strong linear relationships (|r| ≥ 0.7) were found between numeric features."))
        else:
            for _, r in pairs.head(5).iterrows():
                direction = "increase together" if r["Correlation"] > 0 else "move in opposite directions"
                level = "warning" if abs(r["Correlation"]) >= 0.9 else "success"
                extra = " This suggests possible multicollinearity." if level == "warning" else ""
                out.append(("Relationships", level, f"`{r['Feature A']}` and `{r['Feature B']}` {direction} (r = {r['Correlation']:+.2f}, {r['Strength'].lower()}).{extra}"))
        avg_abs = (corr.abs().sum() - 1) / max(len(corr) - 1, 1)
        top = avg_abs.sort_values(ascending=False).index[0]
        out.append(("Relationships", "info", f"`{top}` has the strongest overall linear connection with other numeric features (average |r| = {avg_abs[top]:.2f})."))
    return out


def generate_recommendations(df: pd.DataFrame) -> list[str]:
    recs = []
    if df.empty:
        return ["Load a dataset to receive recommendations."]
    numeric, _, _ = column_groups(df)
    if df.isna().sum().sum() > 0:
        recs.append("Treat missing values (median/mode imputation, or drop sparse rows/columns) before modelling.")
    if df.duplicated().sum() > 0:
        recs.append("Remove duplicate records to avoid double counting.")
    if detect_type_issues(df):
        recs.append("Convert mis-typed columns (numbers or dates stored as text).")
    summ = iqr_outlier_summary(df, numeric)
    if not summ.empty and (summ["Total Outliers"] > 0).any():
        recs.append("Investigate outliers; cap or remove them only if they are data errors.")
    stats = summary_statistics(df, numeric)
    if not stats.empty and (stats["Skewness"].abs() > 1).any():
        recs.append("Apply log or square-root transforms to highly skewed variables.")
    recs.append("Use the strongest correlations as starting hypotheses, remembering that correlation does not imply causation.")
    return recs


def md_table(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "_No data available._\n"
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for row in frame.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else f"{v:,.3f}")
            elif v is pd.NA or v is None:
                cells.append("")
            else:
                cells.append(str(v).replace("|", "\\|"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_report(raw_df: pd.DataFrame, df: pd.DataFrame, log: list[str], name: str) -> str:
    numeric, categorical, datetimes = column_groups(df)
    kinds = kind_lookup(df)
    lines = [
        "# Exploratory Data Analysis Report",
        "",
        f"- **Dataset:** {name}",
        f"- **Generated:** {datetime.now():%Y-%m-%d %H:%M}",
        f"- **Data quality score:** {quality_score(df)}/100",
        "",
        "## 1. Dataset Overview",
        "",
    ]
    overview = pd.DataFrame(
        {
            "Metric": ["Rows", "Columns", "Missing cells", "Duplicate rows", "Memory usage"],
            "Original": [
                f"{raw_df.shape[0]:,}", f"{raw_df.shape[1]}", f"{int(raw_df.isna().sum().sum()):,}",
                f"{int(raw_df.duplicated().sum()):,}", fmt_bytes(raw_df.memory_usage(deep=True).sum()),
            ],
            "After cleaning": [
                f"{df.shape[0]:,}", f"{df.shape[1]}", f"{int(df.isna().sum().sum()):,}",
                f"{int(df.duplicated().sum()):,}", fmt_bytes(df.memory_usage(deep=True).sum()),
            ],
        }
    )
    lines += [md_table(overview), f"Column types: {len(numeric)} numeric, {len(categorical)} categorical, {len(datetimes)} date/time.", "", "### Column profile", ""]
    profile = pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Kind": [kinds[c] for c in df.columns],
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Unique": df.nunique(dropna=True).values,
        }
    )
    lines += [md_table(profile), "## 2. Data Cleaning Steps", ""]
    if log:
        lines += [f"{i}. {entry}" for i, entry in enumerate(log, 1)]
    else:
        lines.append("No cleaning operations were applied; the analysis uses the original data.")
    lines += ["", "## 3. Statistical Summary (numeric columns)", ""]
    stats = summary_statistics(df, numeric)
    if stats.empty:
        lines.append("_No numeric columns available._")
    else:
        keep = ["Column", "Count", "Mean", "Median", "Mode", "Std Dev", "Min", "25%", "75%", "Max", "Skewness", "Distribution"]
        lines.append(md_table(stats[keep]))
    lines += ["", "## 4. Outlier Summary (IQR method)", ""]
    summ = iqr_outlier_summary(df, numeric)
    if summ.empty:
        lines.append("_No numeric columns available._")
    else:
        lines.append(md_table(summ[["Column", "Lower Bound", "Upper Bound", "Total Outliers", "Outlier %"]]))
    lines += ["", "## 5. Correlation Analysis", ""]
    corr = compute_corr(df, numeric)
    if corr.empty:
        lines.append("_Not enough numeric columns for correlation analysis._")
    else:
        pairs = strong_pairs(corr, 0.6)
        if pairs.empty:
            lines.append("No feature pairs reached |r| ≥ 0.6.")
        else:
            lines.append("Feature pairs with |r| ≥ 0.6 (Pearson):\n")
            lines.append(md_table(pairs.drop(columns=["Direction"])))
    lines += ["", "## 6. Key Findings", ""]
    current = None
    icons = {"success": "✅", "info": "ℹ️", "warning": "⚠️", "error": "🚨"}
    for section, level, text in generate_insights(df):
        if section != current:
            lines += [f"### {section}", ""]
            current = section
        lines.append(f"- {icons.get(level, '')} {text}")
    lines += ["", "## 7. Conclusions & Recommendations", ""]
    lines += [f"- {r}" for r in generate_recommendations(df)]
    lines += ["", "---", "_Report generated automatically by the EDA Dashboard._", ""]
    return "\n".join(lines)


def markdown_to_text(md: str) -> str:
    out = []
    for line in md.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line)
        if m:
            title = m.group(2)
            out += ["", title.upper() if len(m.group(1)) <= 2 else title, "=" * len(title) if len(m.group(1)) <= 2 else "-" * len(title)]
            continue
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"\*\*|`|_(?=\S)|(?<=\S)_(?=\s|$)", "", text)


# --------------------------------------------------------------------------- #
# Cleaning operations
# --------------------------------------------------------------------------- #
def apply_missing_strategy(df: pd.DataFrame, cols: list[str], strategy: str, constant: str = ""):
    """Return (new_df, message, changed, kind)."""
    out = df.copy()
    if strategy == MISSING_STRATEGIES[0]:
        before = len(out)
        out = out.dropna(subset=cols)
        removed = before - len(out)
        return out, f"Dropped {removed:,} row(s) with missing values in {len(cols)} column(s).", removed > 0, "success"

    filled, skipped, touched = 0, [], 0
    for c in cols:
        s = out[c]
        n_missing = int(s.isna().sum())
        if n_missing == 0:
            continue
        if isinstance(s.dtype, pd.CategoricalDtype):
            s = s.astype(object)
        is_num = ptypes.is_numeric_dtype(s) and not ptypes.is_bool_dtype(s)
        try:
            if strategy in (MISSING_STRATEGIES[1], MISSING_STRATEGIES[2]):
                if not is_num:
                    skipped.append(c)
                    continue
                value = to_float(s).mean() if strategy == MISSING_STRATEGIES[1] else to_float(s).median()
                if pd.isna(value):
                    skipped.append(c)
                    continue
                if ptypes.is_integer_dtype(s):
                    value = int(round(value))
                s = s.fillna(value)
            elif strategy == MISSING_STRATEGIES[3]:
                mode = s.mode(dropna=True)
                if mode.empty:
                    skipped.append(c)
                    continue
                s = s.fillna(mode.iloc[0])
            else:
                if is_num:
                    value = float(constant)
                    if ptypes.is_integer_dtype(s):
                        value = int(round(value))
                elif ptypes.is_datetime64_any_dtype(s):
                    value = pd.Timestamp(constant)
                else:
                    value = constant
                s = s.fillna(value)
        except Exception:
            skipped.append(c)
            continue
        out[c] = s
        filled += n_missing
        touched += 1

    msg = f"Filled {filled:,} missing value(s) in {touched} column(s) — {strategy.lower()}."
    kind = "success"
    if skipped:
        msg += " Skipped (not applicable): " + ", ".join(f"`{c}`" for c in skipped) + "."
        kind = "warning"
    return out, msg, filled > 0, kind


# --------------------------------------------------------------------------- #
# Sidebar & landing page
# --------------------------------------------------------------------------- #
def sidebar() -> str:
    with st.sidebar:
        st.markdown('<div class="side-title">📊 EDA Dashboard</div><div class="side-sub">Explore • Clean • Understand</div>', unsafe_allow_html=True)
        st.markdown("#### 📁 Data Source")
        uploaded = st.file_uploader("Upload a CSV or Excel file", type=["csv", "xlsx"])

        to_load, load_error = None, None
        if uploaded is not None:
            data = uploaded.getvalue()
            sheet = None
            if uploaded.name.lower().endswith(".xlsx"):
                try:
                    sheets = pd.ExcelFile(io.BytesIO(data), engine="openpyxl").sheet_names
                    sheet = st.selectbox("Worksheet", sheets) if len(sheets) > 1 else sheets[0]
                except Exception as exc:
                    load_error = f"Could not open the Excel file: {exc}"
            upload_id = f"{uploaded.name}|{len(data)}|{sheet}"
            if load_error is None and upload_id != st.session_state.last_upload_id:
                try:
                    frame = read_file(data, uploaded.name, sheet)
                    if frame.empty:
                        raise ValueError("The file contains no data rows.")
                    to_load = (frame, uploaded.name, upload_id)
                except Exception as exc:
                    load_error = f"Could not read the file: {exc}"
        if load_error:
            st.error(load_error)

        if st.button("🧪 Load Sample Dataset"):
            set_dataset(make_sample_dataset(), "Sample Sales Dataset")
            st.rerun()
        if to_load is not None:
            frame, name, upload_id = to_load
            st.session_state.last_upload_id = upload_id
            set_dataset(frame, name)
            st.rerun()

        st.markdown("---")
        st.markdown("#### 🧭 Navigation")
        page_label = st.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")

        if st.session_state.df is not None:
            st.markdown("---")
            df = st.session_state.df
            st.caption(f"**Dataset:** {st.session_state.dataset_name}")
            st.caption(f"**Current shape:** {df.shape[0]:,} rows × {df.shape[1]} cols")
            if st.button("↩️ Reset to original data"):
                st.session_state.df = st.session_state.raw_df.copy()
                st.session_state.log = []
                st.session_state.ver += 1
                flash("Data restored to its original state.", "info")
                st.rerun()
    return PAGES[page_label]


def landing_page() -> None:
    page_header("Exploratory Data Analysis Dashboard", "Upload a CSV / Excel file — or try the built-in sample — to uncover patterns, trends and key drivers.")
    cards = [
        ("🧹 Clean", "Detect missing values, duplicates, wrong data types and IQR outliers, then fix them interactively."),
        ("📈 Explore", "Summary statistics, skewness, histograms, box plots, bar / line charts and scatter plots."),
        ("🔗 Correlate", "Correlation heatmap, strong-relationship finder and key influencing factors for any target."),
        ("💡 Report", "Automated plain-English insights and a downloadable Markdown / text report."),
    ]
    cols = st.columns(4)
    for col, (title, text) in zip(cols, cards):
        col.markdown(f'<div class="card"><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)
    st.write("")
    st.info("👈 Upload a file in the sidebar, or click the button below to start instantly.")
    if st.button("🧪 Load Sample Dataset", key="landing_sample", type="primary"):
        set_dataset(make_sample_dataset(), "Sample Sales Dataset")
        st.rerun()


# --------------------------------------------------------------------------- #
# Page: Overview
# --------------------------------------------------------------------------- #
def dtype_converter(df: pd.DataFrame) -> None:
    ver = st.session_state.ver
    with st.expander("🔧 Modify column data types"):
        c1, c2 = st.columns(2)
        col = c1.selectbox("Column", list(df.columns), key=f"dt_col_{ver}")
        target = c2.selectbox("Convert to", TYPE_OPTIONS, key=f"dt_target_{ver}")
        st.caption(f"Current type of `{col}`: **{df[col].dtype}**. Values that cannot be converted become missing.")
        if st.button("Apply conversion", key=f"dt_apply_{ver}"):
            try:
                before_na = int(df[col].isna().sum())
                new_col = convert_series(df[col], target)
                coerced = int(new_col.isna().sum()) - before_na
                new_df = df.copy()
                new_df[col] = new_col
                msg = f"Converted `{col}` from {df[col].dtype} to {new_col.dtype}."
                if coerced > 0:
                    msg += f" {coerced:,} value(s) could not be converted and became missing."
                commit(new_df, msg, "warning" if coerced > 0 else "success")
            except Exception as exc:
                st.error(f"Could not convert `{col}` to {target}: {exc}")


def page_overview(df: pd.DataFrame) -> None:
    page_header("📋 Dataset Overview", "A first look at the structure, size and completeness of your data.")
    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    cells = max(rows * cols, 1)
    dups = int(df.duplicated().sum()) if rows else 0
    mem = df.memory_usage(deep=True).sum()

    m = st.columns(5)
    m[0].metric("Total Rows", f"{rows:,}")
    m[1].metric("Total Columns", f"{cols}")
    m[2].metric("Memory Usage", fmt_bytes(mem))
    m[3].metric("Missing Values", f"{missing:,}", f"{missing / cells * 100:.2f}% of cells", delta_color="off")
    m[4].metric("Duplicate Rows", f"{dups:,}")

    if rows == 0:
        st.warning("The dataset currently has no rows. Use **Reset to original data** in the sidebar.")
        return

    st.subheader("Dataset Preview")
    c1, c2 = st.columns([1, 3])
    mode = c1.radio("Show", ["First rows", "Last rows", "Random sample"], key=f"prev_mode_{st.session_state.ver}")
    n = c2.slider("Number of rows", 5, min(100, max(rows, 6)), min(10, rows), key=f"prev_n_{st.session_state.ver}") if rows > 5 else rows
    if mode == "First rows":
        preview = df.head(n)
    elif mode == "Last rows":
        preview = df.tail(n)
    else:
        preview = df.sample(min(n, rows), random_state=None)
    st.dataframe(preview)

    st.subheader("Columns & Data Types")
    kinds = kind_lookup(df)
    info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Kind": [kinds[c] for c in df.columns],
            "Non-Null": df.notna().sum().values,
            "Missing": df.isna().sum().values,
            "Missing %": (df.isna().mean() * 100).round(2).values,
            "Unique": df.nunique(dropna=True).values,
        }
    )
    st.dataframe(info, hide_index=True)
    dtype_converter(df)

    if missing > 0:
        with st.expander("📉 Missing values by column", expanded=True):
            miss = missing_summary(df)
            miss = miss[miss["Missing"] > 0].head(25)
            fig, ax = plt.subplots(figsize=(9, max(2.5, 0.38 * len(miss) + 1)))
            sns.barplot(x=miss["Missing %"].tolist(), y=miss["Column"].tolist(), orient="h", color=PRIMARY, ax=ax)
            for container in ax.containers:
                ax.bar_label(container, labels=[f"{v:.1f}%  ({int(c):,})" for v, c in zip(miss["Missing %"], miss["Missing"])], padding=3, fontsize=9)
            ax.set(title="Missing values by column", xlabel="% of rows missing", ylabel="")
            ax.set_xlim(0, max(miss["Missing %"].max() * 1.25, 1))
            show_fig(fig)


# --------------------------------------------------------------------------- #
# Page: Data cleaning
# --------------------------------------------------------------------------- #
def page_cleaning(df: pd.DataFrame) -> None:
    page_header("🧹 Data Cleaning", "Identify problems automatically, then fix them with a click. Every step is logged for the final report.")
    ver = st.session_state.ver
    if df.empty:
        st.warning("The dataset has no rows. Use **Reset to original data** in the sidebar.")
        return
    numeric, _, _ = column_groups(df)
    tabs = st.tabs(["Missing Values", "Duplicates", "Data Types", "Outliers (IQR)", "Cleaning Log"])

    # ---- Missing values
    with tabs[0]:
        summary = missing_summary(df)
        with_missing = summary[summary["Missing"] > 0]
        if with_missing.empty:
            st.success("✅ No missing values found.")
        else:
            st.warning(f"{int(with_missing['Missing'].sum()):,} missing cells across {len(with_missing)} column(s).")
            st.dataframe(with_missing, hide_index=True)
            st.markdown("##### Handle missing values")
            cols_missing = with_missing["Column"].tolist()
            sel = st.multiselect("Columns to treat", cols_missing, default=cols_missing, key=f"mv_cols_{ver}")
            strategy = st.selectbox("Strategy", MISSING_STRATEGIES, key=f"mv_strategy_{ver}")
            constant = ""
            if strategy == MISSING_STRATEGIES[4]:
                constant = st.text_input("Constant value", key=f"mv_const_{ver}")
            if st.button("Apply strategy", key=f"mv_apply_{ver}", type="primary"):
                if not sel:
                    st.error("Select at least one column.")
                elif strategy == MISSING_STRATEGIES[4] and constant.strip() == "":
                    st.error("Enter a constant value.")
                else:
                    new_df, msg, changed, kind = apply_missing_strategy(df, sel, strategy, constant)
                    if changed:
                        commit(new_df, msg, kind)
                    else:
                        st.warning(msg if "Skipped" in msg else "Nothing changed with these settings.")

            st.markdown("##### Drop sparse columns")
            thr = st.slider("Drop columns with more than this % missing", 10, 100, 50, 5, key=f"mv_thr_{ver}")
            sparse = summary[summary["Missing %"] > thr]["Column"].tolist()
            st.caption(f"Columns above threshold: {', '.join(f'`{c}`' for c in sparse) if sparse else 'none'}")
            if sparse and st.button("Drop these columns", key=f"mv_drop_{ver}"):
                commit(df.drop(columns=sparse), f"Dropped {len(sparse)} column(s) with > {thr}% missing: {', '.join(sparse)}.")

    # ---- Duplicates
    with tabs[1]:
        n_dup = int(df.duplicated().sum())
        if n_dup == 0:
            st.success("✅ No duplicate rows found.")
        else:
            st.warning(f"{n_dup:,} duplicate row(s) found ({n_dup / len(df) * 100:.2f}% of the data).")
            with st.expander("Preview duplicated rows"):
                st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns)[0]).head(100))
            if st.button("Remove duplicates (keep first)", key=f"dup_apply_{ver}", type="primary"):
                commit(df.drop_duplicates(keep="first"), f"Removed {n_dup:,} duplicate row(s).")

    # ---- Data types
    with tabs[2]:
        issues = detect_type_issues(df)
        if not issues:
            st.success("✅ No incorrect data types detected.")
        else:
            st.warning(f"{len(issues)} column(s) appear to have the wrong data type.")
            st.dataframe(pd.DataFrame(issues, columns=["Column", "Current Type", "Suggested Type", "Evidence"]), hide_index=True)
            if st.button("Auto-fix all suggested types", key=f"type_fix_{ver}", type="primary"):
                new_df, notes = auto_fix_types(df, issues)
                commit(new_df, "Converted data types: " + "; ".join(notes) + ".")
        st.caption("Tip: convert any single column manually from the **Overview** page.")

    # ---- Outliers
    with tabs[3]:
        if not numeric:
            st.info("No numeric columns available.")
        else:
            k = st.slider("IQR multiplier (1.5 = standard, 3 = extreme only)", 1.0, 3.0, 1.5, 0.5, key=f"out_k_{ver}")
            summ = iqr_outlier_summary(df, numeric, k)
            if summ.empty:
                st.info("No numeric data to analyse.")
            else:
                st.dataframe(summ.round(3), hide_index=True)
                with_out = summ[summ["Total Outliers"] > 0]
                if with_out.empty:
                    st.success("✅ No outliers detected with this multiplier.")
                else:
                    fig, ax = plt.subplots(figsize=(9, max(2.5, 0.4 * len(with_out) + 1)))
                    ordered = with_out.sort_values("Outlier %", ascending=False)
                    sns.barplot(x=ordered["Outlier %"].tolist(), y=ordered["Column"].tolist(), orient="h", color=MID_BLUE, ax=ax)
                    ax.set(title="Share of outliers by column", xlabel="% of values flagged", ylabel="")
                    show_fig(fig)

                    st.markdown("##### Handle outliers")
                    sel = st.multiselect("Columns to treat", with_out["Column"].tolist(), default=with_out["Column"].tolist(), key=f"out_cols_{ver}")
                    method = st.radio("Method", ["Cap values at the IQR bounds (winsorize)", "Remove rows containing outliers"], key=f"out_method_{ver}")
                    if st.button("Apply outlier treatment", key=f"out_apply_{ver}", type="primary"):
                        if not sel:
                            st.error("Select at least one column.")
                        else:
                            bounds = summ.set_index("Column")[["Lower Bound", "Upper Bound"]]
                            out = df.copy()
                            if method.startswith("Remove"):
                                mask = pd.Series(False, index=out.index)
                                for c in sel:
                                    f = to_float(out[c])
                                    mask |= (f < bounds.loc[c, "Lower Bound"]) | (f > bounds.loc[c, "Upper Bound"])
                                msg = f"Removed {int(mask.sum()):,} row(s) containing IQR outliers in {len(sel)} column(s)."
                                out = out[~mask]
                            else:
                                for c in sel:
                                    out[c] = to_float(out[c]).clip(bounds.loc[c, "Lower Bound"], bounds.loc[c, "Upper Bound"])
                                msg = f"Capped outliers at the IQR bounds (k = {k}) in {len(sel)} column(s)."
                            commit(out, msg)

    # ---- Log
    with tabs[4]:
        log = st.session_state.log
        if not log:
            st.info("No cleaning steps have been applied yet.")
        else:
            for i, entry in enumerate(log, 1):
                st.markdown(f"**{i}.** {entry}")


# --------------------------------------------------------------------------- #
# Page: EDA & visualisations
# --------------------------------------------------------------------------- #
def tab_statistics(df, numeric, categorical, datetimes) -> None:
    st.subheader("Numerical Summary")
    stats = summary_statistics(df, numeric)
    if stats.empty:
        st.info("No numeric columns available.")
    else:
        st.dataframe(stats.round(3), hide_index=True)
        st.markdown("##### Distribution overview (skewness)")
        valid = stats.dropna(subset=["Skewness"])
        if not valid.empty:
            fig, ax = plt.subplots(figsize=(9, max(2.5, 0.4 * len(valid) + 1)))
            colors = [ACCENT if abs(v) > 1 else PRIMARY for v in valid["Skewness"]]
            ax.barh(valid["Column"], valid["Skewness"], color=colors)
            ax.axvline(0, color="#444", lw=0.8)
            for x in (-1, 1):
                ax.axvline(x, color="#999", lw=0.8, ls="--")
            ax.set(title="Skewness by column (|skew| > 1 highlighted)", xlabel="Skewness", ylabel="")
            ax.invert_yaxis()
            show_fig(fig)
    if categorical:
        st.subheader("Categorical Summary")
        cat = categorical_summary(df, categorical)
        if not cat.empty:
            st.dataframe(cat, hide_index=True)
    if datetimes:
        st.subheader("Date / Time Columns")
        rows = []
        for c in datetimes:
            s = df[c].dropna()
            if not s.empty:
                rows.append({"Column": c, "Earliest": s.min(), "Latest": s.max(), "Span (days)": (s.max() - s.min()).days})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True)


def tab_distributions(df, numeric, categorical) -> None:
    if not numeric:
        st.info("No numeric columns available.")
        return
    ver = st.session_state.ver
    c1, c2, c3 = st.columns([2, 1, 1])
    col = c1.selectbox("Numeric column", numeric, key=f"dist_col_{ver}")
    bins = c2.slider("Bins", 5, 100, 30, key=f"dist_bins_{ver}")
    kde = c3.checkbox("Show density curve (KDE)", value=True, key=f"dist_kde_{ver}")
    s = to_float(df[col]).dropna()
    if s.empty:
        st.warning("This column has no numeric values.")
        return

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4.4))
        sns.histplot(s, bins=bins, kde=bool(kde and s.nunique() > 1), color=PRIMARY, edgecolor="white", ax=ax)
        ax.axvline(s.mean(), color=ACCENT, ls="--", lw=1.8, label=f"Mean = {s.mean():,.2f}")
        ax.axvline(s.median(), color=GREEN, ls="-.", lw=1.8, label=f"Median = {s.median():,.2f}")
        ax.set(title=f"Histogram of {col}", xlabel=col, ylabel="Frequency")
        ax.legend()
        show_fig(fig)
    with right:
        groups = ["None"] + [c for c in categorical if 2 <= df[c].nunique(dropna=True) <= 200]
        group = st.selectbox("Group box plot by (optional)", groups, key=f"dist_group_{ver}")
        fig, ax = plt.subplots(figsize=(7, 4.4))
        if group == "None":
            sns.boxplot(x=s, color=LIGHT_BLUE, fliersize=4, ax=ax)
            ax.set(title=f"Box plot of {col}", xlabel=col)
        else:
            tmp = pd.DataFrame({"v": to_float(df[col]), "g": df[group]}).dropna()
            tmp["g"] = tmp["g"].astype(str)
            order = tmp["g"].value_counts().head(12).index.tolist()
            tmp = tmp[tmp["g"].isin(order)]
            sns.boxplot(data=tmp, x="v", y="g", order=order, color=LIGHT_BLUE, fliersize=3, ax=ax)
            ax.set(title=f"{col} by {group}" + (" (top 12 groups)" if tmp["g"].nunique() >= 12 else ""), xlabel=col, ylabel=group)
        show_fig(fig)

    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    k = st.columns(4)
    k[0].metric("Mean", f"{s.mean():,.2f}")
    k[1].metric("Median", f"{s.median():,.2f}")
    k[2].metric("Skewness", f"{s.skew():.2f}" if len(s) > 2 else "n/a", skew_label(s.skew() if len(s) > 2 else np.nan), delta_color="off")
    k[3].metric("IQR outliers", f"{n_out:,}")

    with st.expander("🔍 All numeric distributions at a glance"):
        cols_ = [c for c in numeric if to_float(df[c]).notna().any()][:12]
        if cols_:
            ncols = 3
            nrows = math.ceil(len(cols_) / ncols)
            fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3.2 * nrows))
            axes = np.array(axes).reshape(-1)
            for ax, c in zip(axes, cols_):
                sns.histplot(to_float(df[c]).dropna(), bins=25, color=PRIMARY, edgecolor="white", ax=ax)
                ax.set_title(c, fontsize=11)
                ax.set_xlabel("")
                ax.set_ylabel("")
            for ax in axes[len(cols_):]:
                ax.axis("off")
            show_fig(fig)
            if len(numeric) > 12:
                st.caption("Showing the first 12 numeric columns.")


def tab_bar(df, numeric, categorical) -> None:
    ver = st.session_state.ver
    pool = categorical + [c for c in numeric if df[c].nunique(dropna=True) <= 15]
    # Prefer readable groupings: skip ID-like columns, list low-cardinality columns first
    candidates = sorted((c for c in pool if 1 < df[c].nunique(dropna=True) <= 100), key=lambda c: df[c].nunique(dropna=True))
    if not candidates:
        candidates = [c for c in categorical if df[c].nunique(dropna=True) >= 1]
    if not candidates:
        st.info("No categorical (or low-cardinality) columns available for bar charts.")
        return
    c1, c2, c3 = st.columns(3)
    cat = c1.selectbox("Category column", candidates, key=f"bar_cat_{ver}")
    aggs = ["Count"] + (["Mean", "Sum", "Median", "Min", "Max"] if numeric else [])
    agg = c2.selectbox("Aggregation", aggs, key=f"bar_agg_{ver}")
    top_n = c3.slider("Top N categories", 3, 30, 10, key=f"bar_top_{ver}")
    val = None
    if agg != "Count":
        val_options = [c for c in numeric if c != cat]
        if not val_options:
            st.info("No other numeric column available.")
            return
        val = st.selectbox("Value column", val_options, key=f"bar_val_{ver}")
    o1, o2 = st.columns(2)
    orient = o1.radio("Orientation", ["Horizontal", "Vertical"], horizontal=True, key=f"bar_orient_{ver}")
    order = o2.radio("Order", ["Highest first", "Lowest first", "Alphabetical"], horizontal=True, key=f"bar_order_{ver}")

    if agg == "Count":
        data = df[cat].dropna().astype(str).value_counts()
    else:
        tmp = pd.DataFrame({"v": to_float(df[val]), "k": df[cat].astype(object)}).dropna()
        tmp["k"] = tmp["k"].astype(str)
        data = tmp.groupby("k")["v"].agg(agg.lower())
    data = data.sort_values(ascending=False).head(top_n)
    if order == "Lowest first":
        data = data.sort_values(ascending=True)
    elif order == "Alphabetical":
        data = data.sort_index()
    if data.empty:
        st.warning("No data to display.")
        return

    labels = [f"{int(v):,}" if agg == "Count" else f"{v:,.2f}" for v in data.values]
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.42 * len(data) + 1.5)) if orient == "Horizontal" else (10, 5))
    if orient == "Horizontal":
        sns.barplot(x=data.values.tolist(), y=data.index.tolist(), orient="h", color=PRIMARY, ax=ax)
        ax.set(xlabel="Count" if agg == "Count" else f"{agg} of {val}", ylabel=cat)
    else:
        sns.barplot(x=data.index.tolist(), y=data.values.tolist(), color=PRIMARY, ax=ax)
        ax.set(ylabel="Count" if agg == "Count" else f"{agg} of {val}", xlabel=cat)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    if ax.containers:
        ax.bar_label(ax.containers[0], labels=labels, padding=3, fontsize=9)
    ax.set_title(f"{'Count of records' if agg == 'Count' else f'{agg} of {val}'} by {cat}")
    show_fig(fig)


def tab_line(df, numeric, datetimes) -> None:
    ver = st.session_state.ver
    if not numeric:
        st.info("No numeric columns available.")
        return
    x_options = datetimes + numeric + ["Row index"]
    c1, c2 = st.columns([1, 2])
    x = c1.selectbox("X axis", x_options, key=f"line_x_{ver}")
    y_options = [c for c in numeric if c != x]
    if not y_options:
        st.info("Need at least one other numeric column for the Y axis.")
        return
    ys = c2.multiselect("Y axis (up to 5)", y_options, default=y_options[:1], max_selections=5, key=f"line_y_{ver}")
    if not ys:
        st.info("Select at least one Y column.")
        return
    o1, o2, o3 = st.columns(3)
    smooth = o3.slider("Rolling average window", 1, 30, 1, key=f"line_smooth_{ver}")
    scale = o2.checkbox("Scale series to 0–1 for comparison", value=False, key=f"line_scale_{ver}")

    tmp = pd.DataFrame({y: to_float(df[y]) for y in ys})
    if x in datetimes:
        freq_label = o1.selectbox("Group time by", ["Daily", "Weekly", "Monthly", "Quarterly", "Yearly"], index=2, key=f"line_freq_{ver}")
        agg = st.selectbox("Aggregation", ["Mean", "Sum", "Median", "Max", "Min", "Count"], key=f"line_agg_{ver}")
        freq = {"Daily": "D", "Weekly": "W", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}[freq_label]
        tmp[x] = df[x]
        tmp = tmp.dropna(subset=[x])
        if tmp.empty:
            st.warning("No valid dates to plot.")
            return
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            period = tmp[x].dt.to_period(freq)
        data = tmp.groupby(period)[ys].agg(agg.lower())
        data.index = data.index.to_timestamp()
        title_x = f"{x} ({freq_label.lower()})"
    elif x == "Row index":
        data = tmp.copy()
        title_x = "Row index"
    else:
        tmp[x] = to_float(df[x])
        data = tmp.dropna(subset=[x]).groupby(x)[ys].mean().sort_index()
        title_x = x
    if data.empty:
        st.warning("No data to plot.")
        return
    if smooth > 1:
        data = data.rolling(smooth, min_periods=1).mean()
    if scale:
        rng = (data.max() - data.min()).replace(0, np.nan)
        data = (data - data.min()) / rng

    fig, ax = plt.subplots(figsize=(11, 4.8))
    palette = [PRIMARY, ACCENT, GREEN, DARK_BLUE, "#8E6BBE"]
    for i, y in enumerate(ys):
        ax.plot(data.index, data[y], color=palette[i % len(palette)], lw=2, marker="o" if len(data) <= 60 else None, ms=4, label=y)
    ax.set(title="Trend: " + ", ".join(ys), xlabel=title_x, ylabel="Scaled value (0–1)" if scale else "Value")
    if len(ys) > 1:
        ax.legend()
    if x in datetimes:
        fig.autofmt_xdate()
    show_fig(fig)


def tab_scatter(df, numeric, categorical) -> None:
    ver = st.session_state.ver
    if len(numeric) < 2:
        st.info("Scatter plots need at least two numeric columns.")
        return
    c1, c2, c3 = st.columns(3)
    xc = c1.selectbox("X axis", numeric, index=0, key=f"sc_x_{ver}")
    yc = c2.selectbox("Y axis", numeric, index=1, key=f"sc_y_{ver}")
    hue_opts = ["None"] + [c for c in categorical if 2 <= df[c].nunique(dropna=True) <= 12]
    hue = c3.selectbox("Colour by (optional)", hue_opts, key=f"sc_hue_{ver}")
    o1, o2, o3 = st.columns(3)
    alpha = o1.slider("Point opacity", 0.1, 1.0, 0.6, 0.1, key=f"sc_alpha_{ver}")
    size = o2.slider("Point size", 10, 120, 35, 5, key=f"sc_size_{ver}")
    trend = o3.checkbox("Show trend line", value=True, key=f"sc_trend_{ver}")

    data = pd.DataFrame({"x": to_float(df[xc]), "y": to_float(df[yc])})
    if hue != "None":
        data["hue"] = df[hue].astype(str)
    data = data.dropna()
    if len(data) < 2:
        st.warning("Not enough valid points to plot.")
        return
    plotted = data
    if len(data) > 5000:
        plotted = data.sample(5000, random_state=0)
        st.caption("Plotting a random sample of 5,000 points for speed (statistics use all rows).")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    if hue == "None":
        sns.scatterplot(data=plotted, x="x", y="y", color=PRIMARY, alpha=alpha, s=size, edgecolor="white", linewidth=0.4, ax=ax)
    else:
        sns.scatterplot(data=plotted, x="x", y="y", hue="hue", alpha=alpha, s=size, palette="tab10", edgecolor="white", linewidth=0.4, ax=ax)
        ax.legend(title=hue, bbox_to_anchor=(1.01, 1), loc="upper left")
    if trend and data["x"].std() > 0:
        slope, intercept = np.polyfit(data["x"], data["y"], 1)
        xs = np.linspace(data["x"].min(), data["x"].max(), 100)
        ax.plot(xs, slope * xs + intercept, color=ACCENT, lw=2, ls="--", label=f"y = {slope:.3g}x + {intercept:.3g}")
        if hue == "None":
            ax.legend()
    ax.set(title=f"{yc} vs {xc}", xlabel=xc, ylabel=yc)
    show_fig(fig)

    if data["x"].std() > 0 and data["y"].std() > 0:
        r = data["x"].corr(data["y"])
        rho = data["x"].corr(data["y"], method="spearman")
        m = st.columns(3)
        m[0].metric("Pearson r", f"{r:+.3f}", strength_label(r), delta_color="off")
        m[1].metric("Spearman ρ", f"{rho:+.3f}")
        m[2].metric("R² (linear)", f"{r ** 2:.3f}")
    else:
        st.info("One of the selected columns is constant, so no correlation can be computed.")


def page_eda(df: pd.DataFrame) -> None:
    page_header("📈 EDA & Visualizations", "Statistical summaries and interactive charts to explore distributions, categories, trends and relationships.")
    numeric, categorical, datetimes = column_groups(df)
    tabs = st.tabs(["📊 Statistics", "📉 Distributions", "📊 Bar Charts", "📈 Line Charts", "🔵 Scatter Plots"])
    with tabs[0]:
        tab_statistics(df, numeric, categorical, datetimes)
    with tabs[1]:
        tab_distributions(df, numeric, categorical)
    with tabs[2]:
        tab_bar(df, numeric, categorical)
    with tabs[3]:
        tab_line(df, numeric, datetimes)
    with tabs[4]:
        tab_scatter(df, numeric, categorical)


# --------------------------------------------------------------------------- #
# Page: Correlation
# --------------------------------------------------------------------------- #
def page_correlation(df: pd.DataFrame) -> None:
    page_header("🔗 Correlation Analysis", "Discover which numeric features move together and what influences your target.")
    ver = st.session_state.ver
    numeric, categorical, _ = column_groups(df)
    if len(numeric) < 2:
        st.info("At least two numeric columns are required for correlation analysis.")
        return
    c1, c2 = st.columns(2)
    method = c1.selectbox("Correlation method", ["pearson", "spearman", "kendall"], key=f"corr_method_{ver}",
                          help="Pearson = linear; Spearman/Kendall = rank-based (robust to outliers).")
    threshold = c2.slider("Strong-correlation threshold (|r|)", 0.3, 0.95, 0.6, 0.05, key=f"corr_thr_{ver}")
    corr = compute_corr(df, numeric, method)
    if corr.empty:
        st.warning("Not enough non-constant numeric columns to compute correlations.")
        return

    tabs = st.tabs(["🔥 Heatmap", "🔢 Matrix", "⭐ Strong Relationships", "🎯 Key Influencing Factors"])

    with tabs[0]:
        o1, o2 = st.columns(2)
        annot = o1.checkbox("Show values", value=len(corr) <= 14, key=f"corr_annot_{ver}")
        tri = o2.checkbox("Show lower triangle only", value=True, key=f"corr_tri_{ver}")
        n = len(corr)
        side = min(max(6, 0.75 * n + 2), 15)
        fig, ax = plt.subplots(figsize=(side, side * 0.82))
        mask = np.triu(np.ones(corr.shape, dtype=bool), k=1) if tri else None
        sns.heatmap(corr, mask=mask, cmap="RdBu_r", vmin=-1, vmax=1, center=0, annot=annot, fmt=".2f",
                    annot_kws={"size": 8}, linewidths=0.6, linecolor="white", cbar_kws={"shrink": 0.8, "label": f"{method.title()} r"}, ax=ax)
        ax.set_title(f"Correlation heatmap ({method.title()})")
        plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
        show_fig(fig)

    with tabs[1]:
        st.dataframe(corr.style.background_gradient(cmap="RdBu_r", vmin=-1, vmax=1).format("{:.2f}"))

    with tabs[2]:
        pairs = strong_pairs(corr, threshold)
        if pairs.empty:
            st.info(f"No feature pairs with |r| ≥ {threshold:.2f}. Try lowering the threshold.")
        else:
            pos = int((pairs["Correlation"] > 0).sum())
            m = st.columns(3)
            m[0].metric("Strong pairs", len(pairs))
            m[1].metric("Positive", pos)
            m[2].metric("Negative", len(pairs) - pos)
            st.dataframe(
                pairs.style.background_gradient(subset=["Correlation"], cmap="RdBu_r", vmin=-1, vmax=1).format({"Correlation": "{:+.3f}"}),
                hide_index=True,
            )
            top = pairs.iloc[0]
            st.success(f"Strongest relationship: **{top['Feature A']}** ↔ **{top['Feature B']}** (r = {top['Correlation']:+.3f}, {top['Strength'].lower()}).")

    with tabs[3]:
        target = st.selectbox("Target variable", numeric, index=len(numeric) - 1, key=f"corr_target_{ver}")
        if target not in corr.columns:
            st.warning("The selected target is constant, so correlations cannot be computed.")
        else:
            series = corr[target].drop(target).dropna().sort_values()
            st.markdown(f"##### Numeric features vs `{target}`")
            fig, ax = plt.subplots(figsize=(9, max(3, 0.4 * len(series) + 1.2)))
            ax.barh(series.index, series.values, color=[PRIMARY if v >= 0 else ACCENT for v in series.values])
            ax.axvline(0, color="#444", lw=0.8)
            for i, v in enumerate(series.values):
                ax.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=9)
            ax.set(title=f"Correlation with {target} ({method.title()})", xlabel="Correlation", ylabel="", xlim=(-1.15, 1.15))
            show_fig(fig)
            if not series.empty:
                best = series.abs().sort_values(ascending=False).index[0]
                st.info(f"The numeric feature most strongly linked to **{target}** is **{best}** (r = {series[best]:+.2f}, {strength_label(series[best]).lower()}).")

            cat_rows = []
            for c in categorical:
                if 2 <= df[c].nunique(dropna=True) <= 50:
                    eta = correlation_ratio(df[c], to_float(df[target]))
                    if pd.notna(eta):
                        cat_rows.append({"Categorical feature": c, "Association (η)": eta, "Strength": strength_label(eta)})
            if cat_rows:
                st.markdown(f"##### Categorical features vs `{target}` (correlation ratio η, 0–1)")
                cat_df = pd.DataFrame(cat_rows).sort_values("Association (η)", ascending=False)
                st.dataframe(cat_df.style.format({"Association (η)": "{:.3f}"}), hide_index=True)
                st.caption("η measures how much of the variation in the target is explained by the category groups.")


# --------------------------------------------------------------------------- #
# Page: Automated insights
# --------------------------------------------------------------------------- #
def page_insights(df: pd.DataFrame) -> None:
    page_header("💡 Automated Insights", "Plain-English findings generated directly from your data.")
    score = quality_score(df)
    numeric, categorical, datetimes = column_groups(df)
    m = st.columns(4)
    m[0].metric("Data Quality Score", f"{score}/100", "Good" if score >= 85 else "Needs cleaning" if score >= 60 else "Poor", delta_color="off")
    m[1].metric("Numeric Columns", len(numeric))
    m[2].metric("Categorical Columns", len(categorical))
    m[3].metric("Date Columns", len(datetimes))
    st.caption("The quality score is a simple heuristic that penalises missing values, duplicates, wrong data types and outliers.")

    insights = generate_insights(df)
    current = None
    for section, level, text in insights:
        if section != current:
            st.subheader(section)
            current = section
        getattr(st, level, st.info)(text)

    st.subheader("Recommended Next Steps")
    for rec in generate_recommendations(df):
        st.markdown(f"- {rec}")


# --------------------------------------------------------------------------- #
# Page: Report
# --------------------------------------------------------------------------- #
def page_report(df: pd.DataFrame) -> None:
    page_header("📄 Export Report", "A structured summary of dataset statistics, cleaning steps and key findings.")
    raw = st.session_state.raw_df
    name = st.session_state.dataset_name or "Dataset"
    report_md = build_report(raw, df, st.session_state.log, name)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", name.rsplit(".", 1)[0]) or "dataset"

    d = st.columns(3)
    d[0].download_button("⬇️ Download report (.md)", report_md, file_name=f"eda_report_{base}_{stamp}.md", mime="text/markdown")
    d[1].download_button("⬇️ Download report (.txt)", markdown_to_text(report_md), file_name=f"eda_report_{base}_{stamp}.txt", mime="text/plain")
    d[2].download_button("⬇️ Download cleaned data (.csv)", df.to_csv(index=False).encode("utf-8"), file_name=f"cleaned_{base}_{stamp}.csv", mime="text/csv")

    tab_preview, tab_raw = st.tabs(["Preview", "Raw Markdown"])
    with tab_preview:
        st.markdown(report_md)
    with tab_raw:
        st.code(report_md, language="markdown")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    page = sidebar()
    df = st.session_state.df
    if df is None:
        landing_page()
        return
    show_flash()
    if df.empty and page not in ("overview", "cleaning"):
        st.warning("The dataset is empty. Use **Reset to original data** in the sidebar.")
        return
    {
        "overview": page_overview,
        "cleaning": page_cleaning,
        "eda": page_eda,
        "correlation": page_correlation,
        "insights": page_insights,
        "report": page_report,
    }[page](df)


main()
