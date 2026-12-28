"""
GeoPulse Quake–Weather Analytics
Standalone interactive Streamlit dashboard over the USGS Earthquake +
Open-Meteo Weather Star Schema (SQLite locally, Databricks Lakehouse in prod).
Automatically builds data/quake.db from src/load_raw.py and src/transform_star.py
if the database does not yet exist.

Author: Pranay Oberoi (Roll No: 2410998563 | Section: 5B | CSE - AIFT)
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
DB_PATH = ROOT / "data" / "quake.db"
LANDING_DIR = ROOT / "landing_zone"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

st.set_page_config(
    page_title="GeoPulse Quake–Weather Analytics",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    :root {
        --bg: #f8fafc;
        --surface: #ffffff;
        --ink: #0f172a;
        --muted: #64748b;
        --border: #e2e8f0;
        --accent: #d97706;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    }
    .stApp {
        background: var(--bg) !important;
        color: var(--ink) !important;
    }
    [data-testid="stHeader"] {
        background: var(--bg) !important;
    }
    [data-testid="stToolbar"] * {
        color: var(--muted) !important;
    }
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2.5rem !important;
        max-width: 1340px;
    }
    h1, h2, h3 {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
        letter-spacing: -0.02em;
    }

    /* Force crisp dark text on light main canvas even when Streamlit runs in Dark Mode */
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] h5,
    [data-testid="stMain"] p,
    [data-testid="stMain"] label,
    [data-testid="stMain"] li,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"] li {
        color: #0f172a;
    }
    [data-testid="stMain"] [data-testid="stCaptionContainer"],
    [data-testid="stMain"] [data-testid="stCaptionContainer"] p {
        color: #475569 !important;
    }
    /* Keep white text inside dark hero banner & pills */
    .geo-hero h1, .geo-hero p, .geo-hero b, .geo-hero .pill {
        color: #f8fafc !important;
    }
    .geo-hero p {
        color: #e2e8f0 !important;
    }
    /* White cards & readable inputs/buttons on light canvas */
    [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border-color: #e2e8f0 !important;
        border-radius: 12px !important;
    }
    [data-testid="stMain"] [data-baseweb="input"],
    [data-testid="stMain"] [data-baseweb="base-input"],
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border-color: #cbd5e1 !important;
        color: #0f172a !important;
    }
    [data-testid="stMain"] [data-baseweb="input"] input,
    [data-testid="stMain"] [data-baseweb="select"] span,
    [data-testid="stMain"] [data-baseweb="select"] div {
        color: #0f172a !important;
    }
    [data-testid="stMain"] div.stButton > button,
    [data-testid="stMain"] .stDownloadButton > button {
        background-color: #0b1220 !important;
        color: #ffffff !important;
        border: 1px solid #0b1220 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stMain"] div.stButton > button *,
    [data-testid="stMain"] .stDownloadButton > button * {
        color: #ffffff !important;
    }
    [data-testid="stMain"] div.stButton > button:hover,
    [data-testid="stMain"] .stDownloadButton > button:hover {
        background-color: #d97706 !important;
        border-color: #d97706 !important;
    }
    /* Sidebar select box stays dark & readable */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #172033 !important;
        border-color: #26334d !important;
    }
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
    [data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {
        color: #94a3b8 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: #0b1220;
        border-right: 1px solid #1e293b;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1e293b !important;
    }
    [data-testid="stSidebar"] code {
        background: #1e293b !important;
        color: #fbbf24 !important;
        border-radius: 4px;
        padding: 1px 6px;
    }
    .sb-brand {
        padding: 0.2rem 0 0.65rem 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 0.9rem;
    }
    .sb-brand-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.15rem;
        font-weight: 800;
        color: #ffffff !important;
        margin: 0;
    }
    .sb-brand-sub {
        font-size: 0.78rem;
        color: #94a3b8 !important;
        margin: 0.15rem 0 0 0;
    }
    .tbl-chip {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: #172033;
        border: 1px solid #26334d;
        border-radius: 8px;
        padding: 0.42rem 0.7rem;
        margin-bottom: 0.38rem;
        font-size: 0.78rem;
    }
    .tbl-chip-name {
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        color: #cbd5e1 !important;
    }
    .tbl-chip-cnt {
        font-weight: 700;
        color: #fbbf24 !important;
    }

    /* Hero Banner */
    .geo-hero {
        background: linear-gradient(125deg, #0b1220 0%, #1e293b 52%, #9a3412 100%);
        padding: 1.7rem 2.05rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 30px -12px rgba(11, 18, 32, 0.38);
        border: 1px solid rgba(255, 255, 255, 0.08);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
    }
    .geo-hero h1 {
        margin: 0;
        font-size: 1.92rem;
        font-weight: 800;
        color: #ffffff;
        line-height: 1.15;
    }
    .geo-hero p {
        margin: 0.4rem 0 0 0;
        color: #e2e8f0;
        font-size: 0.93rem;
    }
    .hero-pills {
        display: flex;
        gap: 0.5rem;
        flex-wrap: wrap;
        align-items: center;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.34rem 0.82rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #f8fafc;
    }
    .pill-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #fbbf24;
        display: inline-block;
    }

    /* KPI Cards */
    .kpi-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-top: 3px solid var(--card-accent, #d97706);
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.85rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--muted);
    }
    .kpi-value {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--ink);
        line-height: 1.2;
        margin-top: 0.2rem;
    }
    .kpi-sub {
        font-size: 0.76rem;
        color: var(--muted);
        margin-top: 0.15rem;
    }

    /* Tabs */
    [data-baseweb="tab-list"] {
        gap: 6px;
        background: #ffffff;
        padding: 6px;
        border-radius: 12px;
        border: 1px solid var(--border);
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 0.55rem 1.1rem !important;
        font-weight: 600 !important;
        color: var(--muted) !important;
        background: transparent !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #0b1220 !important;
        color: #ffffff !important;
    }
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {
        display: none !important;
    }

    /* Footer */
    .app-footer {
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid var(--border);
        font-size: 0.8rem;
        color: var(--muted);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_plot(fig, height: int = 350, showlegend: bool = True):
    fig.update_layout(
        height=height,
        showlegend=showlegend,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, sans-serif", color="#0f172a", size=12),
        title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
        legend=dict(font=dict(color="#334155")),
        xaxis=dict(color="#334155", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a"), gridcolor="#e2e8f0"),
        yaxis=dict(color="#334155", tickfont=dict(color="#334155"), title_font=dict(color="#0f172a"), gridcolor="#e2e8f0"),
    )
    return fig


def kpi_html(label: str, value: str, sub: str, accent: str) -> str:
    return (
        f'<div class="kpi-card" style="--card-accent:{accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def ensure_database() -> None:
    """Build SQLite Star Schema automatically from landing_zone if missing."""
    if DB_PATH.exists():
        return
    import load_raw
    import transform_star

    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    load_raw.load_all(str(DB_PATH), str(LANDING_DIR))
    transform_star.build_star(str(DB_PATH))


@st.cache_data(ttl=300)
def load_star_data() -> tuple[pd.DataFrame, dict[str, int]]:
    ensure_database()
    query = """
        SELECT
            f.event_id,
            d.full_date,
            t.hour AS utc_hour,
            t.day_part,
            r.region_name,
            mc.class_name AS magnitude_class,
            wc.description AS weather_condition,
            wc.category AS weather_category,
            f.magnitude,
            f.depth_km,
            f.significance,
            f.tsunami_flag,
            f.felt_reports,
            f.latitude,
            f.longitude,
            f.temperature_c,
            f.relative_humidity_pct,
            f.precipitation_mm,
            f.wind_speed_kmh,
            f.elevation_m
        FROM fact_earthquake f
        JOIN dim_date d ON f.date_key = d.date_key
        JOIN dim_time_of_day t ON f.time_key = t.time_key
        JOIN dim_region r ON f.region_key = r.region_key
        JOIN dim_magnitude_class mc ON f.mag_class_key = mc.mag_class_key
        JOIN dim_weather_condition wc ON f.weather_condition_key = wc.weather_condition_key
        ORDER BY d.full_date DESC, f.magnitude DESC
    """
    with sqlite3.connect(DB_PATH) as conn:
        df = pd.read_sql_query(query, conn)
        counts = {
            tbl: conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            for tbl in (
                "fact_earthquake",
                "dim_date",
                "dim_region",
                "dim_weather_condition",
                "dim_magnitude_class",
                "dim_time_of_day",
            )
        }
    return df, counts


def main():
    df, counts = load_star_data()

    # --- Sidebar Filters & Star Schema Summary ---
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <p class="sb-brand-title">🌍 GeoPulse</p>
                <p class="sb-brand-sub">Seismic &amp; Weather Observatory</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Slice &amp; Filter**")
        mag_min = float(df["magnitude"].dropna().min()) if df["magnitude"].notna().any() else 0.0
        mag_max = float(df["magnitude"].dropna().max()) if df["magnitude"].notna().any() else 8.0
        mag_range = st.slider(
            "Magnitude Range",
            round(mag_min, 1),
            round(mag_max, 1),
            (round(mag_min, 1), round(mag_max, 1)),
        )

        regions = ["All Regions"] + sorted(df["region_name"].dropna().unique().tolist())
        selected_region = st.selectbox("Region", regions)

        weather_cats = ["All Conditions"] + sorted(df["weather_category"].dropna().unique().tolist())
        selected_weather = st.selectbox("Weather Category", weather_cats)

        st.divider()
        st.markdown("**Star Schema Tables**")
        for tbl, n in counts.items():
            st.markdown(
                f'<div class="tbl-chip"><span class="tbl-chip-name">{tbl}</span>'
                f'<span class="tbl-chip-cnt">{n:,}</span></div>',
                unsafe_allow_html=True,
            )
        st.divider()
        st.caption("Pranay Oberoi • 2410998563 • Sec 5B • CSE–AIFT")

    # Apply filters
    filtered = df[df["magnitude"].fillna(-999).between(mag_range[0], mag_range[1])].copy()
    if selected_region != "All Regions":
        filtered = filtered[filtered["region_name"] == selected_region]
    if selected_weather != "All Conditions":
        filtered = filtered[filtered["weather_category"] == selected_weather]

    weather_rows = filtered.dropna(subset=["temperature_c"])

    # --- Hero Header ---
    st.markdown(
        f"""
        <div class="geo-hero">
            <div>
                <h1>🌍 GeoPulse Quake–Weather Analytics</h1>
                <p>Medallion Star Schema unifying USGS Earthquake feeds &amp; Open-Meteo telemetry • <b>Pranay Oberoi</b> (Roll No: 2410998563 | Sec 5B | CSE–AIFT)</p>
            </div>
            <div class="hero-pills">
                <span class="pill"><span class="pill-dot"></span>Star Schema Ready</span>
                <span class="pill">{len(counts)} Tables Verified</span>
                <span class="pill">{counts.get('fact_earthquake', 0):,} Facts</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --- Executive KPI Strip ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(kpi_html("Earthquake Events", f"{len(filtered):,}", "Matching active filters", "#ea580c"), unsafe_allow_html=True)
    k2.markdown(kpi_html("Max Magnitude", f"{filtered['magnitude'].max():.2f}" if len(filtered) else "—", "Richter / Moment scale", "#dc2626"), unsafe_allow_html=True)
    k3.markdown(kpi_html("Avg Depth", f"{filtered['depth_km'].mean():.1f} km" if len(filtered) else "—", "Mean hypocenter depth", "#2563eb"), unsafe_allow_html=True)
    k4.markdown(kpi_html("Weather Enriched", f"{len(weather_rows):,}", f"{(len(weather_rows) / len(filtered) * 100):.0f}% coverage" if len(filtered) else "—", "#059669"), unsafe_allow_html=True)
    k5.markdown(kpi_html("Avg Epicenter Temp", f"{weather_rows['temperature_c'].mean():.1f} °C" if len(weather_rows) else "—", "Open-Meteo observation", "#d97706"), unsafe_allow_html=True)

    # --- Tabs ---
    tab_overview, tab_weather, tab_map, tab_table = st.tabs(
        ["📊 Magnitude & Regions", "🌦️ Weather at Epicenter", "🗺️ Interactive Map", "📋 Star Schema Explorer"]
    )

    # ── TAB 1: OVERVIEW ───────────────────────────────────────────────────────
    with tab_overview:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            with st.container(border=True):
                fig_mag = px.histogram(
                    filtered.dropna(subset=["magnitude"]),
                    x="magnitude",
                    nbins=20,
                    color="magnitude_class",
                    title="Magnitude Distribution by Severity Class",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                style_plot(fig_mag, height=350)
                fig_mag.update_layout(legend_title_text="Class")
                st.plotly_chart(fig_mag, use_container_width=True)
        with c2:
            with st.container(border=True):
                top_reg = (
                    filtered.groupby("region_name")
                    .size()
                    .reset_index(name="events")
                    .sort_values("events", ascending=True)
                    .tail(10)
                )
                fig_reg = px.bar(
                    top_reg, x="events", y="region_name", orientation="h",
                    title="Top 10 Seismically Active Regions", color="events",
                    color_continuous_scale="YlOrRd",
                    text_auto=True,
                )
                style_plot(fig_reg, height=350, showlegend=False)
                fig_reg.update_layout(coloraxis_showscale=False)
                st.plotly_chart(fig_reg, use_container_width=True)

        c3, c4 = st.columns([1.4, 1.0], gap="large")
        with c3:
            with st.container(border=True):
                fig_day = px.bar(
                    filtered.groupby("day_part").size().reset_index(name="events"),
                    x="day_part", y="events", color="day_part",
                    title="Seismic Activity by Time of Day (UTC)",
                    text_auto=True,
                    color_discrete_sequence=["#0b1220", "#ea580c", "#f59e0b", "#2563eb"],
                )
                style_plot(fig_day, height=310, showlegend=False)
                st.plotly_chart(fig_day, use_container_width=True)
        with c4:
            with st.container(border=True):
                fig_cls = px.pie(
                    filtered, names="magnitude_class",
                    title="Share by Magnitude Class",
                    hole=0.52,
                    color_discrete_sequence=["#fbbf24", "#f97316", "#ea580c", "#dc2626", "#7c2d12"],
                )
                fig_cls.update_layout(
                    height=310, paper_bgcolor="#ffffff",
                    font=dict(family="Inter, sans-serif", color="#0f172a"),
                    title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
                    legend=dict(font=dict(color="#334155")),
                )
                st.plotly_chart(fig_cls, use_container_width=True)

    # ── TAB 2: WEATHER AT EPICENTER ───────────────────────────────────────────
    with tab_weather:
        if weather_rows.empty:
            st.info("No weather observations match the current filter selection.")
        else:
            w1, w2, w3 = st.columns(3)
            w1.markdown(kpi_html("Avg Relative Humidity", f"{weather_rows['relative_humidity_pct'].mean():.1f}%", "Surface level", "#0284c7"), unsafe_allow_html=True)
            w2.markdown(kpi_html("Avg Wind Speed", f"{weather_rows['wind_speed_kmh'].mean():.1f} km/h", "Epicenter gusts", "#0d9488"), unsafe_allow_html=True)
            w3.markdown(kpi_html("Avg Precipitation", f"{weather_rows['precipitation_mm'].mean():.2f} mm", "Hourly rainfall", "#4f46e5"), unsafe_allow_html=True)

            wc1, wc2 = st.columns(2, gap="large")
            with wc1:
                with st.container(border=True):
                    fig_wcat = px.pie(
                        weather_rows, names="weather_category",
                        title="Weather Conditions at Epicenter", hole=0.48,
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig_wcat.update_layout(
                        height=350, paper_bgcolor="#ffffff",
                        font=dict(family="Inter, sans-serif", color="#0f172a"),
                        title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
                        legend=dict(font=dict(color="#334155")),
                    )
                    st.plotly_chart(fig_wcat, use_container_width=True)
            with wc2:
                with st.container(border=True):
                    fig_scatter = px.scatter(
                        weather_rows, x="temperature_c", y="magnitude",
                        color="weather_category", size="wind_speed_kmh",
                        hover_data=["region_name", "depth_km", "weather_condition"],
                        title="Magnitude vs. Temperature at Epicenter",
                    )
                    style_plot(fig_scatter, height=350)
                    st.plotly_chart(fig_scatter, use_container_width=True)

            with st.container(border=True):
                fig_hum = px.scatter(
                    weather_rows, x="relative_humidity_pct", y="wind_speed_kmh",
                    color="temperature_c", size="magnitude",
                    hover_data=["region_name", "weather_condition"],
                    color_continuous_scale="Turbo",
                    title="Humidity vs. Wind Speed (Colored by Temperature °C)",
                )
                style_plot(fig_hum, height=300)
                st.plotly_chart(fig_hum, use_container_width=True)

    # ── TAB 3: INTERACTIVE MAP ────────────────────────────────────────────────
    with tab_map:
        map_df = filtered.dropna(subset=["latitude", "longitude", "magnitude"]).copy()
        if map_df.empty:
            st.info("No geolocated events match the current filter selection.")
        else:
            with st.container(border=True):
                map_df["marker_size"] = map_df["magnitude"].clip(lower=0.5)
                fig_map = px.scatter_geo(
                    map_df,
                    lat="latitude",
                    lon="longitude",
                    color="magnitude",
                    size="marker_size",
                    hover_name="region_name",
                    hover_data=["full_date", "magnitude", "depth_km", "weather_condition", "temperature_c"],
                    color_continuous_scale="YlOrRd",
                    projection="natural earth",
                    title="Global Earthquake Epicenters & Magnitude Intensity",
                )
                fig_map.update_geos(
                    showland=True, landcolor="#f1f5f9",
                    showocean=True, oceancolor="#e0f2fe",
                    showcountries=True, countrycolor="#94a3b8",
                    showcoastlines=True, coastlinecolor="#64748b",
                )
                fig_map.update_layout(
                    height=490, margin=dict(l=0, r=0, t=42, b=0),
                    paper_bgcolor="#ffffff",
                    font=dict(family="Inter, sans-serif", color="#0f172a"),
                    title_font=dict(family="Plus Jakarta Sans, sans-serif", color="#0f172a", size=15),
                )
                st.plotly_chart(fig_map, use_container_width=True)

            st.markdown("##### Top 5 Strongest Events in Current View")
            top5 = map_df.sort_values("magnitude", ascending=False).head(5)[
                ["full_date", "region_name", "magnitude", "depth_km", "magnitude_class", "weather_condition", "temperature_c"]
            ]
            st.dataframe(top5, use_container_width=True, hide_index=True)

    # ── TAB 4: STAR SCHEMA EXPLORER ───────────────────────────────────────────
    with tab_table:
        st.markdown("##### Joined Star Schema Explorer")
        search_txt = st.text_input("Search by region, event ID, or weather condition", placeholder="e.g. California, Alaska, Clear sky")
        view_df = filtered.copy()
        if search_txt.strip():
            needle = search_txt.strip().lower()
            mask = (
                view_df["region_name"].fillna("").str.lower().str.contains(needle)
                | view_df["event_id"].fillna("").str.lower().str.contains(needle)
                | view_df["weather_condition"].fillna("").str.lower().str.contains(needle)
            )
            view_df = view_df[mask]

        st.dataframe(
            view_df,
            use_container_width=True,
            height=430,
            column_config={
                "magnitude": st.column_config.ProgressColumn(
                    "Magnitude",
                    format="%.2f",
                    min_value=0.0,
                    max_value=8.0,
                ),
            },
        )
        st.download_button(
            "⬇️ Download Filtered Star Schema CSV",
            data=view_df.to_csv(index=False).encode("utf-8"),
            file_name="geopulse_quake_weather_filtered.csv",
            mime="text/csv",
            type="primary",
        )

    st.markdown(
        """
        <div class="app-footer">
            <span><b>GeoPulse Quake–Weather Analytics</b> • Project Based Learning - I (24CFT0202)</span>
            <span>Pranay Oberoi • Roll No: 2410998563 • Section: 5B • CSE–AIFT</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
