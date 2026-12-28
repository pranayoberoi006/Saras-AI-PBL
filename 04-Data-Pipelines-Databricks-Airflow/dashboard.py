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
    .geo-hero {
        background: linear-gradient(135deg, #0b1220 0%, #1e293b 55%, #b45309 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #f8fafc;
        margin-bottom: 1.15rem;
    }
    .geo-hero h1 { margin: 0; font-size: 1.95rem; color: #ffffff; }
    .geo-hero p { margin: 0.35rem 0 0 0; color: #e2e8f0; font-size: 0.95rem; }
    </style>
    """,
    unsafe_allow_html=True,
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

    st.markdown(
        """
        <div class="geo-hero">
            <h1>🌍 GeoPulse Quake–Weather Analytics</h1>
            <p>End-to-end USGS Earthquake &amp; Open-Meteo Weather Star Schema Dashboard • Built by <b>Pranay Oberoi</b> (Roll No: 2410998563 | Sec 5B | CSE–AIFT)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Filters")
        mag_min = float(df["magnitude"].dropna().min()) if df["magnitude"].notna().any() else 0.0
        mag_max = float(df["magnitude"].dropna().max()) if df["magnitude"].notna().any() else 8.0
        mag_range = st.slider("Magnitude Range", round(mag_min, 1), round(mag_max, 1), (round(mag_min, 1), round(mag_max, 1)))

        regions = ["All Regions"] + sorted(df["region_name"].dropna().unique().tolist())
        selected_region = st.selectbox("Region", regions)

        weather_cats = ["All Conditions"] + sorted(df["weather_category"].dropna().unique().tolist())
        selected_weather = st.selectbox("Weather Category", weather_cats)

        st.divider()
        st.subheader("Star Schema Tables")
        for tbl, n in counts.items():
            st.caption(f"`{tbl}`: **{n:,}** rows")

    filtered = df.copy()
    filtered = filtered[
        filtered["magnitude"].fillna(-999).between(mag_range[0], mag_range[1])
    ]
    if selected_region != "All Regions":
        filtered = filtered[filtered["region_name"] == selected_region]
    if selected_weather != "All Conditions":
        filtered = filtered[filtered["weather_category"] == selected_weather]

    # KPI Row
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Earthquake Events", f"{len(filtered):,}")
    k2.metric("Max Magnitude", f"{filtered['magnitude'].max():.2f}" if len(filtered) else "—")
    k3.metric("Avg Depth (km)", f"{filtered['depth_km'].mean():.1f}" if len(filtered) else "—")
    weather_rows = filtered.dropna(subset=["temperature_c"])
    k4.metric("Events w/ Weather", f"{len(weather_rows):,}")
    k5.metric("Avg Temp at Epicenter", f"{weather_rows['temperature_c'].mean():.1f} °C" if len(weather_rows) else "—")

    tab_overview, tab_weather, tab_map, tab_table = st.tabs(
        ["📊 Magnitude & Regions", "🌦️ Weather at Epicenter", "🗺️ Interactive Map", "📋 Star Schema Explorer"]
    )

    with tab_overview:
        c1, c2 = st.columns(2)
        with c1:
            fig_mag = px.histogram(
                filtered.dropna(subset=["magnitude"]),
                x="magnitude",
                nbins=20,
                color="magnitude_class",
                title="Magnitude Distribution",
            )
            fig_mag.update_layout(height=360)
            st.plotly_chart(fig_mag, use_container_width=True)
        with c2:
            top_reg = (
                filtered.groupby("region_name")
                .size()
                .reset_index(name="events")
                .sort_values("events", ascending=True)
                .tail(10)
            )
            fig_reg = px.bar(
                top_reg, x="events", y="region_name", orientation="h",
                title="Top 10 Active Regions", color="events",
                color_continuous_scale="Oranges",
            )
            fig_reg.update_layout(height=360, coloraxis_showscale=False)
            st.plotly_chart(fig_reg, use_container_width=True)

        fig_day = px.bar(
            filtered.groupby("day_part").size().reset_index(name="events"),
            x="day_part", y="events", color="day_part",
            title="Seismic Activity by Time of Day (UTC)",
        )
        fig_day.update_layout(showlegend=False, height=300)
        st.plotly_chart(fig_day, use_container_width=True)

    with tab_weather:
        if weather_rows.empty:
            st.info("No weather observations match the current filter selection.")
        else:
            w1, w2, w3 = st.columns(3)
            w1.metric("Avg Humidity", f"{weather_rows['relative_humidity_pct'].mean():.1f}%")
            w2.metric("Avg Wind Speed", f"{weather_rows['wind_speed_kmh'].mean():.1f} km/h")
            w3.metric("Avg Precipitation", f"{weather_rows['precipitation_mm'].mean():.2f} mm")

            wc1, wc2 = st.columns(2)
            with wc1:
                fig_wcat = px.pie(
                    weather_rows, names="weather_category",
                    title="Weather Conditions at Epicenter", hole=0.45,
                )
                fig_wcat.update_layout(height=350)
                st.plotly_chart(fig_wcat, use_container_width=True)
            with wc2:
                fig_scatter = px.scatter(
                    weather_rows, x="temperature_c", y="magnitude",
                    color="weather_category", size="wind_speed_kmh",
                    hover_data=["region_name", "depth_km", "weather_condition"],
                    title="Magnitude vs. Temperature at Epicenter",
                )
                fig_scatter.update_layout(height=350)
                st.plotly_chart(fig_scatter, use_container_width=True)

    with tab_map:
        map_df = filtered.dropna(subset=["latitude", "longitude", "magnitude"]).copy()
        if map_df.empty:
            st.info("No geolocated events match the current filter selection.")
        else:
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
                title="Global Earthquake Epicenters",
            )
            fig_map.update_layout(height=500, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_map, use_container_width=True)

    with tab_table:
        st.subheader("Joined Star Schema Events")
        st.dataframe(filtered, use_container_width=True, height=420)
        st.download_button(
            "⬇️ Download Filtered Events CSV",
            data=filtered.to_csv(index=False).encode("utf-8"),
            file_name="geopulse_quake_weather_filtered.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
