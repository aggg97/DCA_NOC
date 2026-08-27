from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import curve_fit

APP_TITLE = "Modified Exponential DCA"

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title(APP_TITLE)
st.caption(
    "Decline-curve analysis using a modified exponential decline-rate model."
)

# -----------------------------
# CSV / DATA INPUT
# -----------------------------

@st.cache_data(show_spinner=False)
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    """Read an uploaded CSV, trying to detect the separator."""
    try:
        return pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
    except Exception:
        return pd.read_csv(BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def load_csv_text(csv_text: str) -> pd.DataFrame:
    """Read CSV data pasted into Streamlit."""
    try:
        return pd.read_csv(StringIO(csv_text), sep=None, engine="python")
    except Exception:
        return pd.read_csv(StringIO(csv_text))


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and remove completely empty rows/columns."""
    df = df.copy()
    df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_column(columns, candidates):
    """Find a likely column automatically from common names."""
    normalized = {str(c).strip().lower(): c for c in columns}

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    for c in columns:
        cl = str(c).strip().lower()
        if any(candidate.lower() in cl for candidate in candidates):
            return c

    return None


def parse_dates(series: pd.Series, column_name: str) -> pd.Series:
    """Parse normal dates or Excel-style serial dates."""
    numeric = pd.to_numeric(series, errors="coerce")

    # If the selected date column is numeric, treat it as Excel/serial days.
    if numeric.notna().mean() > 0.8:
        # Excel origin is generally appropriate for production exports.
        return pd.Timestamp("1899-12-30") + pd.to_timedelta(numeric, unit="D")

    return pd.to_datetime(series, errors="coerce", dayfirst=False)


def prepare_series(
    df: pd.DataFrame,
    well: str,
    well_col: str,
    rate_col: str,
    date_col: str,
) -> pd.DataFrame:
    """Prepare one well's historical production series."""
    work = df.copy()

    work[well_col] = work[well_col].astype(str).str.strip()
    work = work[work[well_col] == str(well).strip()].copy()

    if work.empty:
        raise ValueError(f"No rows found for well '{well}'.")

    work["DateParsed"] = parse_dates(work[date_col], date_col)
    work["Rate"] = pd.to_numeric(work[rate_col], errors="coerce")

    work = work.dropna(subset=["DateParsed", "Rate"])
    work = work[work["Rate"] > 0].sort_values("DateParsed").copy()

    if len(work) < 4:
        raise ValueError(
            "At least 4 positive historical rate points are required for the fit."
        )

    # If there are duplicate dates, average the rate for that date.
    work = (
        work.groupby("DateParsed", as_index=False)["Rate"]
        .mean()
        .sort_values("DateParsed")
    )

    if len(work) < 4:
        raise ValueError(
            "At least 4 unique historical dates are required after cleaning."
        )

    work["t_days"] = (
        work["DateParsed"] - work["DateParsed"].iloc[0]
    ).dt.total_seconds() / 86400.0

    work["t_years"] = work["t_days"] / 365.25

    return work


# -----------------------------
# DCA MODEL
# -----------------------------

def modified_exponential_rate(
    t_years: np.ndarray,
    qi: float,
    di: float,
    dmin: float,
    alpha: float,
) -> np.ndarray:
    t = np.asarray(t_years, dtype=float)

    alpha = max(float(alpha), 1e-8)
    dmin = max(float(dmin), 0.0)
    di = max(float(di), dmin)

    decline = (
        dmin * t
        + ((di - dmin) / alpha) * (1.0 - np.exp(-alpha * t))
    )

    return qi * np.exp(-decline)


def fit_modified_exponential(
    t_years: np.ndarray,
    rates: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:

    t = np.asarray(t_years, dtype=float)
    q = np.asarray(rates, dtype=float)

    qi0 = float(q[0])

    if len(q) > 3:
        dt = np.diff(t)
        dq = np.diff(np.log(np.clip(q, 1e-12, None)))

        valid = dt > 0
        local_decline = -dq[valid] / dt[valid]
        local_decline = local_decline[np.isfinite(local_decline)]

        if local_decline.size:
            di0 = float(
                np.clip(
                    np.nanmedian(local_decline[: min(len(local_decline), 5)]),
                    1e-4,
                    5.0,
                )
            )
        else:
            di0 = 0.5
    else:
        di0 = 0.5

    p0 = [qi0, di0, min(0.05, di0), 1.0]

    bounds = (
        [1e-9, 1e-6, 0.0, 1e-4],
        [np.inf, 20.0, 20.0, 50.0],
    )

    params, cov = curve_fit(
        modified_exponential_rate,
        t,
        q,
        p0=p0,
        bounds=bounds,
        maxfev=50000,
    )

    return params, cov


def cumulative_from_rate(
    t_years: np.ndarray,
    rates: np.ndarray,
) -> np.ndarray:

    t = np.asarray(t_years, dtype=float)
    q = np.asarray(rates, dtype=float)

    cum = np.zeros_like(q)

    for i in range(1, len(q)):
        cum[i] = (
            cum[i - 1]
            + 0.5 * (q[i] + q[i - 1]) * (t[i] - t[i - 1])
        )

    return cum


# -----------------------------
# SIDEBAR - DATA SOURCE
# -----------------------------

with st.sidebar:
    st.header("1. Historical data")

    input_mode = st.radio(
        "Data source",
        [
            "Upload CSV",
            "Paste CSV",
        ],
        index=0,
    )

    source_df = None

    if input_mode == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload historical production CSV",
            type=["csv"],
            help="CSV can contain multiple wells and historical dates.",
        )

        if uploaded is not None:
            try:
                source_df = load_csv_bytes(uploaded.getvalue())
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")

    else:
        csv_text = st.text_area(
            "Paste CSV data here",
            height=220,
            placeholder=(
                "Well,Date,OilRate_Sales\n"
                "WELL-01,2020-01-01,1200\n"
                "WELL-01,2020-02-01,1150\n"
                "WELL-01,2020-03-01,1090\n"
                "WELL-02,2020-01-01,800"
            ),
        )

        if csv_text.strip():
            try:
                source_df = load_csv_text(csv_text)
            except Exception as exc:
                st.error(f"Could not read pasted CSV: {exc}")

    if source_df is None:
        st.info(
            "Upload a CSV or paste historical production data to start."
        )
        st.stop()

    source_df = clean_columns(source_df)

    if source_df.empty:
        st.error("The dataset is empty.")
        st.stop()

    st.success(
        f"Loaded {len(source_df):,} rows × {len(source_df.columns)} columns."
    )

    st.caption("Detected columns:")
    st.write(list(source_df.columns))

    # -----------------------------
    # COLUMN MAPPING
    # -----------------------------

    st.header("2. Column mapping")

    well_candidates = [
        "Well",
        "WellName",
        "Well Name",
        "well",
        "well_name",
        "UWI",
    ]

    date_candidates = [
        "Date",
        "DateNum",
        "ProductionDate",
        "ProdDate",
        "date",
    ]

    rate_candidates = [
        "OilRate_Sales",
        "OilRate",
        "Oil Rate",
        "Oil",
        "OilRateSales",
        "Qoil",
    ]

    auto_well = find_column(source_df.columns, well_candidates)
    auto_date = find_column(source_df.columns, date_candidates)
    auto_rate = find_column(source_df.columns, rate_candidates)

    columns = list(source_df.columns)

    well_index = columns.index(auto_well) if auto_well in columns else 0
    date_index = columns.index(auto_date) if auto_date in columns else 0
    rate_index = columns.index(auto_rate) if auto_rate in columns else 0

    well_col = st.selectbox(
        "Well column",
        columns,
        index=well_index,
    )

    date_col = st.selectbox(
        "Date column",
        columns,
        index=date_index,
    )

    rate_col = st.selectbox(
        "Rate column",
        columns,
        index=rate_index,
    )

    # -----------------------------
    # WELL / FORECAST SETTINGS
    # -----------------------------

    st.header("3. Analysis")

    wells = (
        source_df[well_col]
        .dropna()
        .astype(str)
        .str.strip()
    )

    wells = sorted(wells[wells != ""].unique().tolist())

    if not wells:
        st.error("No wells found in the selected well column.")
        st.stop()

    well_choice = st.selectbox(
        "Well",
        wells,
        index=0,
    )

    forecast_years = st.slider(
        "Forecast horizon (years)",
        min_value=1,
        max_value=20,
        value=10,
    )

    cutoff_rate = st.number_input(
        "Economic cutoff rate",
        min_value=0.0,
        value=50.0,
        step=10.0,
    )

    forecast_points = st.slider(
        "Forecast points",
        min_value=50,
        max_value=400,
        value=200,
    )


# -----------------------------
# PREPARE HISTORY
# -----------------------------

try:
    history = prepare_series(
        source_df,
        well_choice,
        well_col,
        rate_col,
        date_col,
    )
except Exception as exc:
    st.error(str(exc))
    st.stop()


# -----------------------------
# FIT
# -----------------------------

try:
    fit_params, fit_cov = fit_modified_exponential(
        history["t_years"].to_numpy(),
        history["Rate"].to_numpy(),
    )
except Exception as exc:
    st.error(
        f"The DCA fit could not be calculated for this well: {exc}"
    )
    st.stop()

qi, di, dmin, alpha = [float(x) for x in fit_params]

hist_t = history["t_years"].to_numpy()
hist_q = history["Rate"].to_numpy()

hist_fit = modified_exponential_rate(
    hist_t,
    qi,
    di,
    dmin,
    alpha,
)

end_t = float(max(hist_t[-1], 1e-6))

future_t = np.linspace(
    0.0,
    end_t + forecast_years,
    forecast_points,
)

future_q = modified_exponential_rate(
    future_t,
    qi,
    di,
    dmin,
    alpha,
)

future_dates = (
    history["DateParsed"].iloc[0]
    + pd.to_timedelta(future_t * 365.25, unit="D")
)

future_cum = cumulative_from_rate(
    future_t,
    future_q,
)

history_cum = cumulative_from_rate(
    hist_t,
    hist_fit,
)

forecast_total = future_cum[-1]
current_rate = hist_q[-1]
current_cum = history_cum[-1]

rate_drop_pct = 100.0 * (
    1.0 - hist_fit[-1] / hist_fit[0]
)

rmse = float(
    np.sqrt(
        np.mean((hist_q - hist_fit) ** 2)
    )
)

if len(hist_q) > 1:
    ss_res = float(
        np.sum((hist_q - hist_fit) ** 2)
    )

    ss_tot = float(
        np.sum((hist_q - np.mean(hist_q)) ** 2)
    )

    r2 = (
        1.0 - ss_res / ss_tot
        if ss_tot > 0
        else np.nan
    )
else:
    r2 = np.nan

if cutoff_rate > 0:
    below = np.where(
        future_q <= cutoff_rate
    )[0]

    cutoff_date = (
        future_dates[below[0]]
        if below.size
        else pd.NaT
    )
else:
    cutoff_date = pd.NaT


# -----------------------------
# RESULTS
# -----------------------------

st.markdown(
    f"""
    **Well:** `{well_choice}`  
    **Rate:** `{rate_col}`  
    **History:** `{history["DateParsed"].min():%Y-%m-%d}` → `{history["DateParsed"].max():%Y-%m-%d}`  
    **Historical points:** `{len(history):,}`
    """
)

m1, m2, m3, m4 = st.columns(4)

with m1:
    st.metric(
        "Current rate",
        f"{current_rate:,.2f}",
    )

with m2:
    st.metric(
        "Historical fitted cum.",
        f"{current_cum:,.2f}",
    )

with m3:
    st.metric(
        f"Forecast cum. ({forecast_years} yr)",
        f"{forecast_total:,.2f}",
    )

with m4:
    st.metric(
        "R²",
        f"{r2:.3f}" if np.isfinite(r2) else "n/a",
    )


# -----------------------------
# RATE PLOT
# -----------------------------

left, right = st.columns([1.25, 1.0])

with left:
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["DateParsed"],
            y=hist_q,
            mode="markers+lines",
            name="Historical",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_q,
            mode="lines",
            name="Modified exponential fit / forecast",
            line=dict(width=3),
        )
    )

    fig.add_hline(
        y=cutoff_rate,
        line_dash="dash",
        annotation_text="Cutoff",
    )

    fig.update_layout(
        title="Historical rate and forecast",
        xaxis_title="Date",
        yaxis_title=rate_col,
        template="plotly_white",
        legend_orientation="h",
        legend_y=-0.2,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20,
        ),
        height=520,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )


# -----------------------------
# CUMULATIVE PLOT
# -----------------------------

with right:
    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=history["DateParsed"],
            y=history_cum,
            mode="lines+markers",
            name="Fitted cumulative",
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=future_dates,
            y=future_cum,
            mode="lines",
            name="Forecast cumulative",
            line=dict(width=3),
        )
    )

    fig2.update_layout(
        title="Cumulative production",
        xaxis_title="Date",
        yaxis_title=f"Cumulative {rate_col}",
        template="plotly_white",
        legend_orientation="h",
        legend_y=-0.2,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20,
        ),
        height=520,
    )

    st.plotly_chart(
        fig2,
        use_container_width=True,
    )


# -----------------------------
# FIT PARAMETERS
# -----------------------------

st.subheader("Fit parameters")

param_df = pd.DataFrame(
    {
        "Parameter": [
            "qi",
            "Di",
            "Dmin",
            "alpha",
            "RMSE",
            "R²",
        ],
        "Value": [
            qi,
            di,
            dmin,
            alpha,
            rmse,
            r2,
        ],
        "Units": [
            rate_col,
            "1/year",
            "1/year",
            "1/year",
            rate_col,
            "-",
        ],
    }
)

st.dataframe(
    param_df,
    use_container_width=True,
    hide_index=True,
)


# -----------------------------
# MODEL
# -----------------------------

st.markdown(
    r"""
    **Model**

    $$
    q(t) = q_i \exp\left[
    -D_{min}t
    -\frac{D_i-D_{min}}{\alpha}
    \left(1-e^{-\alpha t}\right)
    \right]
    $$

    The model starts with an initial decline close to $D_i$ and
    transitions toward the terminal decline $D_{min}$.
    """
)


# -----------------------------
# CUTOFF
# -----------------------------

if pd.notna(cutoff_date):
    st.info(
        f"Forecast reaches the cutoff rate around "
        f"{cutoff_date:%Y-%m-%d}."
    )
else:
    st.info(
        "Forecast does not reach the cutoff rate "
        "within the selected horizon."
    )


# -----------------------------
# DATA PREVIEW + DOWNLOAD
# -----------------------------

with st.expander("Historical data preview"):
    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True,
    )

st.download_button(
    "Download fit table",
    data=param_df.to_csv(index=False).encode("utf-8"),
    file_name=(
        f"dca_modified_exponential_"
        f"{well_choice}_{rate_col}.csv"
    ).replace(" ", "_"),
    mime="text/csv",
)
