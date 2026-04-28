import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Config & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MedSat Health Intelligence",
    page_icon=":hospital:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Hide sidebar collapse button since we don't use it
st.markdown(
    """<style>
    [data-testid="collapsedControl"] {display: none;}
    section[data-testid="stSidebar"] {display: none;}
    .block-container {padding-top: 1.5rem;}
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #f8f9fc 0%, #e8ecf4 100%);
        border: 1px solid #e0e4ed;
        border-radius: 10px;
        padding: 12px 16px;
    }
    /* Heading colors */
    h1 {color: #1B4F72 !important;}
    h2, h3 {color: #2874A6 !important;}
    /* Align nav dropdown vertically with title */
    div[data-testid="column"]:last-child {
        display: flex;
        align-items: flex-end;
        padding-bottom: 6px;
    }
    </style>""",
    unsafe_allow_html=True,
)

DASHBOARD_DIR = Path(__file__).resolve().parent
IMG_FEAT_DIR = DASHBOARD_DIR / "image_features"

OUTCOME_COLS = {
    "o_diabetes_quantity_per_capita": "Diabetes",
    "o_opioids_quantity_per_capita": "Opioids",
    "o_OME_per_capita": "Otitis Media (OME)",
    "o_total_quantity_per_capita": "Total Prescriptions",
    "o_asthma_quantity_per_capita": "Asthma",
    "o_hypertension_quantity_per_capita": "Hypertension",
    "o_depression_quantity_per_capita": "Depression",
    "o_anxiety_quantity_per_capita": "Anxiety",
}

# Exclude total for most visualizations
OUTCOME_COLS_NO_TOTAL = {
    k: v for k, v in OUTCOME_COLS.items() if k != "o_total_quantity_per_capita"
}

ENV_COLS_DISPLAY = {
    "e_NO2": "NO2 Concentration",
    "e_ozone": "Ozone",
    "e_ndvi": "NDVI (Vegetation Index)",
    "e_temperature_2m": "Temperature (2m)",
    "e_dewpoint_temperature_2m": "Dewpoint Temperature",
    "e_particulate_matter_d_less_than_25_um_surface": "PM2.5",
    "e_total_precipitation_sum": "Precipitation",
    "e_surface_pressure": "Surface Pressure",
    "e_water": "Land Cover: Water",
    "e_trees": "Land Cover: Trees",
    "e_grass": "Land Cover: Grass",
    "e_built": "Land Cover: Built-up",
    "e_crops": "Land Cover: Crops",
}

SOCIO_COLS_DISPLAY = {
    "c_net annual income": "Net Annual Income (GBP)",
    "c_pop_density": "Population Density",
    "c_percent unemployed": "% Unemployed",
    "c_percent very good health": "% Very Good Health",
    "c_percent bad health": "% Bad Health",
    "c_percent very bad health": "% Very Bad Health",
    "c_percent households not deprived in any dimension": "% Not Deprived",
    "c_percent households deprived in one dimension": "% Deprived (1 dim)",
    "c_percent households deprived in two dimensions": "% Deprived (2 dims)",
    "c_percent households deprived in three dimensions": "% Deprived (3 dims)",
    "c_percent asian": "% Asian",
    "c_percent black": "% Black",
    "c_percent white": "% White",
    "c_percent mixed": "% Mixed Ethnicity",
    "c_total population": "Total Population",
    "c_percent male": "% Male",
}

REGION_COLORS = {
    "London": "#636EFA",
    "South East": "#EF553B",
    "East of England": "#00CC96",
    "East Midlands": "#AB63FA",
    "West Midlands": "#FFA15A",
    "Yorkshire and The Humber": "#19D3F3",
    "North West": "#FF6692",
    "North East": "#B6E880",
    "South West": "#FF97FF",
}


# ---------------------------------------------------------------------------
# Data Loading (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading spatial data...")
def load_spatial_data(year: int) -> pd.DataFrame:
    return pd.read_parquet(DASHBOARD_DIR / f"{year}_spatial.parquet")


@st.cache_data(show_spinner="Loading region mappings...")
def load_regions() -> pd.DataFrame:
    return pd.read_csv(DASHBOARD_DIR / "regions_mapping.csv")


@st.cache_data(show_spinner="Preparing dashboard data...")
def prepare_data(year: int):
    df = load_spatial_data(year)
    regions = load_regions()
    df = df.merge(
        regions[["LSOA21CD", "RGN22NM"]],
        left_on="geography code",
        right_on="LSOA21CD",
        how="left",
    )
    df = df.rename(columns={"RGN22NM": "Region"})
    df = df.drop(columns=["LSOA21CD"], errors="ignore")
    return df


@st.cache_data(show_spinner="Loading satellite features...")
def load_image_features(season_folder: str) -> pd.DataFrame:
    path = IMG_FEAT_DIR / f"{season_folder}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Header + Navigation
# ---------------------------------------------------------------------------
# Title row with navigation dropdown
title_col, nav_col = st.columns([3, 1])
with title_col:
    st.markdown(
        "<h1 style='margin-bottom:0;'>MedSat Health Intelligence</h1>",
        unsafe_allow_html=True,
    )
with nav_col:
    page = st.selectbox(
        "Navigate",
        [
            "Overview",
            "Regional Health Map",
            "Environmental Correlations",
            "2019 vs 2020 (COVID Impact)",
            "Sociodemographic Analysis",
            "Satellite Features",
        ],
        label_visibility="collapsed",
    )

# Introduction (shown on all pages)
st.markdown(
    "An interactive exploration of public health across **33,755 small regions (LSOAs)** "
    "in England, linking **prescription outcomes** with **environmental conditions**, "
    "**satellite imagery**, and **sociodemographic factors**. "
    "Data from the [NeurIPS 2023 MedSat Dataset](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2023/hash/57c1b39e06766d87e0eff074e8909e67-Abstract-Datasets_and_Benchmarks_Track.html)."
)
st.divider()


# ---------------------------------------------------------------------------
# PAGE: Overview
# ---------------------------------------------------------------------------
if page == "Overview":
    df = prepare_data(2019)

    # --- Dataset at a Glance ---
    st.subheader("Dataset at a Glance")
    g1, g2, g3, g4 = st.columns(4)
    g1.markdown(
        "**:blue[111] Census Features**  \n"
        "Demographics, ethnicity, employment, "
        "deprivation, income, housing, health"
    )
    g2.markdown(
        "**:green[44] Environmental Features**  \n"
        "NO2, PM2.5, ozone, temperature, NDVI, "
        "precipitation, land cover"
    )
    g3.markdown(
        "**:orange[55] Satellite Features**  \n"
        "Sentinel-2 multispectral imagery "
        "(11 bands, 5 statistics per band)"
    )
    g4.markdown(
        "**:red[8] Health Outcomes**  \n"
        "Per-capita prescriptions: diabetes, depression, "
        "anxiety, asthma, hypertension, opioids, OME"
    )

    st.divider()

    # --- Key Metrics ---
    st.subheader("Key Metrics (2019)")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Regions (LSOAs)", f"{len(df):,}")
    col2.metric("Avg Population", f"{df['c_total population'].mean():,.0f}")
    col3.metric("Avg Depression Rx/capita", f"{df['o_depression_quantity_per_capita'].mean():.2f}")
    col4.metric("Avg Diabetes Rx/capita", f"{df['o_diabetes_quantity_per_capita'].mean():.2f}")
    col5.metric("Avg Income", f"\u00a3{df['c_net annual income'].mean():,.0f}")

    st.divider()

    # --- Regional Radar Chart + Bar Chart ---
    left, right = st.columns(2)

    with left:
        st.subheader("Regional Health Profile (Radar)")
        # Normalize outcomes to 0-1 for radar comparability
        radar_data = df.groupby("Region")[list(OUTCOME_COLS_NO_TOTAL.keys())].mean()
        radar_norm = (radar_data - radar_data.min()) / (radar_data.max() - radar_data.min())
        radar_norm.columns = [OUTCOME_COLS_NO_TOTAL[c] for c in radar_norm.columns]

        selected_regions = st.multiselect(
            "Compare regions",
            list(REGION_COLORS.keys()),
            default=["London", "North East", "South West"],
            key="radar_regions",
        )
        fig_radar = go.Figure()
        categories = list(radar_norm.columns) + [radar_norm.columns[0]]
        for region in selected_regions:
            if region in radar_norm.index:
                values = radar_norm.loc[region].tolist()
                values.append(values[0])
                fig_radar.add_trace(go.Scatterpolar(
                    r=values,
                    theta=categories,
                    fill="toself",
                    name=region,
                    line=dict(color=REGION_COLORS.get(region)),
                    opacity=0.7,
                ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1], showticklabels=False)),
            height=420,
            margin=dict(l=40, r=40, t=30, b=30),
            legend=dict(orientation="h", yanchor="bottom", y=-0.15),
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with right:
        st.subheader("Prescription Rates by Region")
        outcome_choice = st.selectbox(
            "Select condition",
            list(OUTCOME_COLS_NO_TOTAL.keys()),
            format_func=lambda x: OUTCOME_COLS[x],
            key="overview_outcome",
        )
        region_avg = (
            df.groupby("Region")[outcome_choice]
            .mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        region_avg.columns = ["Region", "Mean Per Capita"]
        fig = px.bar(
            region_avg,
            x="Mean Per Capita",
            y="Region",
            orientation="h",
            color="Region",
            color_discrete_map=REGION_COLORS,
        )
        fig.update_layout(height=420, showlegend=False, margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --- Distribution Box Plots ---
    st.subheader("Distribution of Health Outcomes by Region")
    box_outcome = st.selectbox(
        "Select condition",
        list(OUTCOME_COLS_NO_TOTAL.keys()),
        format_func=lambda x: OUTCOME_COLS[x],
        key="box_outcome",
    )
    df_box = df.dropna(subset=[box_outcome])
    # Clip outliers for cleaner visual (99th percentile)
    upper = df_box[box_outcome].quantile(0.99)
    df_box_clipped = df_box[df_box[box_outcome] <= upper]

    fig_box = px.box(
        df_box_clipped,
        x="Region",
        y=box_outcome,
        color="Region",
        color_discrete_map=REGION_COLORS,
        labels={box_outcome: OUTCOME_COLS[box_outcome]},
    )
    fig_box.update_layout(
        height=450, showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
        xaxis_tickangle=-30,
    )
    st.plotly_chart(fig_box, use_container_width=True)

    st.divider()

    # --- Correlation Heatmap ---
    st.subheader("Environment vs Health Outcomes -- Correlation Matrix")
    st.caption("Pearson correlation between environmental indicators and prescription rates across all 33,755 regions.")
    env_subset = [c for c in ENV_COLS_DISPLAY if c in df.columns]
    outcome_subset = [c for c in OUTCOME_COLS if c in df.columns]
    corr = df[env_subset + outcome_subset].corr().loc[env_subset, outcome_subset]
    corr.index = [ENV_COLS_DISPLAY[c] for c in corr.index]
    corr.columns = [OUTCOME_COLS[c] for c in corr.columns]

    fig3 = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-0.5,
        zmax=0.5,
        aspect="auto",
    )
    fig3.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: Regional Health Map
# ---------------------------------------------------------------------------
elif page == "Regional Health Map":
    year = st.radio("Year", [2019, 2020], horizontal=True)
    df = prepare_data(year)

    c1, c2 = st.columns([2, 1])
    with c1:
        outcome = st.selectbox(
            "Health outcome",
            list(OUTCOME_COLS.keys()),
            format_func=lambda x: OUTCOME_COLS[x],
            key="map_outcome",
        )
    with c2:
        sample_size = st.slider(
            "Points (adjust for performance)", 3000, 33000, 10000, step=1000
        )

    df_sample = df.dropna(subset=[outcome]).sample(
        n=min(sample_size, len(df)), random_state=42
    )

    fig = px.scatter_mapbox(
        df_sample,
        lat="lat",
        lon="lon",
        color=outcome,
        color_continuous_scale="YlOrRd",
        hover_name="LSOA21NM",
        hover_data={"Region": True, outcome: ":.3f", "lat": False, "lon": False},
        zoom=5.5,
        center={"lat": 52.5, "lon": -1.5},
        mapbox_style="carto-positron",
        opacity=0.6,
    )
    fig.update_traces(marker=dict(size=4))
    fig.update_layout(
        height=650,
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(title=OUTCOME_COLS[outcome]),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Regional stats + violin plot side by side
    left, right = st.columns(2)

    with left:
        st.subheader("Regional Statistics")
        stats = (
            df.groupby("Region")[outcome]
            .agg(["mean", "median", "std", "count"])
            .round(3)
            .sort_values("mean", ascending=False)
        )
        stats.columns = ["Mean", "Median", "Std Dev", "Count"]
        st.dataframe(stats, use_container_width=True)

    with right:
        st.subheader("Distribution by Region (Violin)")
        df_viol = df.dropna(subset=[outcome])
        upper = df_viol[outcome].quantile(0.99)
        df_viol = df_viol[df_viol[outcome] <= upper]
        fig_v = px.violin(
            df_viol,
            x="Region",
            y=outcome,
            color="Region",
            color_discrete_map=REGION_COLORS,
            box=True,
            labels={outcome: OUTCOME_COLS[outcome]},
        )
        fig_v.update_layout(
            height=400, showlegend=False, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_v, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: Environmental Correlations
# ---------------------------------------------------------------------------
elif page == "Environmental Correlations":
    df = prepare_data(2019)

    col_l, col_r = st.columns(2)
    with col_l:
        env_var = st.selectbox(
            "Environmental variable (X-axis)",
            [c for c in ENV_COLS_DISPLAY if c in df.columns],
            format_func=lambda x: ENV_COLS_DISPLAY[x],
        )
    with col_r:
        health_var = st.selectbox(
            "Health outcome (Y-axis)",
            list(OUTCOME_COLS_NO_TOTAL.keys()),
            format_func=lambda x: OUTCOME_COLS[x],
        )

    df_clean = df.dropna(subset=[env_var, health_var])

    # --- Scatter Plot ---
    df_plot = df_clean.sample(n=min(8000, len(df_clean)), random_state=42)
    fig = px.scatter(
        df_plot,
        x=env_var,
        y=health_var,
        color="Region",
        color_discrete_map=REGION_COLORS,
        opacity=0.35,
        labels={env_var: ENV_COLS_DISPLAY[env_var], health_var: OUTCOME_COLS[health_var]},
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=500, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    # --- Correlation + Ranking Side by Side ---
    left, right = st.columns(2)

    with left:
        corr_val = df_clean[env_var].corr(df_clean[health_var])
        st.metric(
            f"Pearson r: {ENV_COLS_DISPLAY[env_var]} vs {OUTCOME_COLS[health_var]}",
            f"{corr_val:.4f}",
        )

        st.caption("**Interpretation:** Values near +1 or -1 indicate strong linear association. "
                    "Values near 0 suggest weak or no linear relationship.")

    with right:
        # Per-region correlation
        st.markdown("**Correlation by Region**")
        reg_corrs = []
        for region in sorted(df_clean["Region"].dropna().unique()):
            rdf = df_clean[df_clean["Region"] == region]
            r = rdf[env_var].corr(rdf[health_var])
            reg_corrs.append({"Region": region, "r": round(r, 4)})
        reg_corr_df = pd.DataFrame(reg_corrs).sort_values("r", key=abs, ascending=False)
        st.dataframe(reg_corr_df, use_container_width=True, hide_index=True, height=250)

    st.divider()

    # --- All Environmental Correlations Ranked (Lollipop Chart) ---
    st.subheader(f"All Environmental Correlations with {OUTCOME_COLS[health_var]}")
    corrs = []
    for e in ENV_COLS_DISPLAY:
        if e in df.columns:
            r = df[e].corr(df[health_var])
            corrs.append({"Variable": ENV_COLS_DISPLAY[e], "Correlation": round(r, 4), "col": e})
    corr_df = pd.DataFrame(corrs).sort_values("Correlation")

    fig_lollipop = go.Figure()
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in corr_df["Correlation"]]
    fig_lollipop.add_trace(go.Bar(
        x=corr_df["Correlation"],
        y=corr_df["Variable"],
        orientation="h",
        marker_color=colors,
        text=corr_df["Correlation"].apply(lambda x: f"{x:+.3f}"),
        textposition="outside",
    ))
    fig_lollipop.add_vline(x=0, line_dash="dash", line_color="gray")
    fig_lollipop.update_layout(
        height=450, margin=dict(l=0, r=80, t=10, b=0),
        xaxis_title="Pearson Correlation",
    )
    st.plotly_chart(fig_lollipop, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: 2019 vs 2020 (COVID Impact)
# ---------------------------------------------------------------------------
elif page == "2019 vs 2020 (COVID Impact)":
    df19 = prepare_data(2019)
    df20 = prepare_data(2020)

    outcome = st.selectbox(
        "Health outcome",
        list(OUTCOME_COLS_NO_TOTAL.keys()),
        format_func=lambda x: OUTCOME_COLS[x],
        key="covid_outcome",
    )

    # --- National summary metrics ---
    m19_nat = df19[outcome].mean()
    m20_nat = df20[outcome].mean()
    pct_nat = (m20_nat - m19_nat) / m19_nat * 100

    c1, c2, c3 = st.columns(3)
    c1.metric("2019 National Avg", f"{m19_nat:.3f}")
    c2.metric("2020 National Avg", f"{m20_nat:.3f}")
    c3.metric("Change", f"{pct_nat:+.1f}%", delta=f"{pct_nat:+.1f}%",
              delta_color="inverse")

    st.divider()

    # --- Dumbbell Chart (2019 vs 2020 by Region) ---
    st.subheader(f"{OUTCOME_COLS[outcome]}: Regional Comparison")
    reg19 = df19.groupby("Region")[outcome].mean().reset_index()
    reg19.columns = ["Region", "2019"]
    reg20 = df20.groupby("Region")[outcome].mean().reset_index()
    reg20.columns = ["Region", "2020"]
    merged = reg19.merge(reg20, on="Region")
    merged["Change (%)"] = ((merged["2020"] - merged["2019"]) / merged["2019"] * 100).round(2)
    merged = merged.sort_values("2019")

    fig_db = go.Figure()
    for _, row in merged.iterrows():
        fig_db.add_trace(go.Scatter(
            x=[row["2019"], row["2020"]],
            y=[row["Region"], row["Region"]],
            mode="lines",
            line=dict(color="#bbb", width=3),
            showlegend=False,
        ))
    fig_db.add_trace(go.Scatter(
        x=merged["2019"], y=merged["Region"],
        mode="markers", name="2019",
        marker=dict(size=12, color="#636EFA"),
    ))
    fig_db.add_trace(go.Scatter(
        x=merged["2020"], y=merged["Region"],
        mode="markers", name="2020",
        marker=dict(size=12, color="#EF553B", symbol="diamond"),
    ))
    fig_db.update_layout(
        height=420, margin=dict(l=0, r=20, t=10, b=0),
        xaxis_title=f"Mean {OUTCOME_COLS[outcome]} Per Capita",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_db, use_container_width=True)

    st.divider()

    # --- All Conditions National Change (Waterfall-style) ---
    st.subheader("All Conditions -- National Average Change")
    changes = []
    for col, name in OUTCOME_COLS_NO_TOTAL.items():
        m19 = df19[col].mean()
        m20 = df20[col].mean()
        pct = (m20 - m19) / m19 * 100
        changes.append({
            "Condition": name, "2019 Mean": round(m19, 3),
            "2020 Mean": round(m20, 3), "Change (%)": round(pct, 2),
        })
    change_df = pd.DataFrame(changes).sort_values("Change (%)")

    fig_change = go.Figure()
    colors = ["#2ecc71" if v < 0 else "#e74c3c" for v in change_df["Change (%)"]]
    fig_change.add_trace(go.Bar(
        x=change_df["Change (%)"],
        y=change_df["Condition"],
        orientation="h",
        marker_color=colors,
        text=change_df["Change (%)"].apply(lambda x: f"{x:+.1f}%"),
        textposition="outside",
    ))
    fig_change.add_vline(x=0, line_dash="dash", line_color="gray")
    fig_change.update_layout(
        height=350, margin=dict(l=0, r=80, t=10, b=0),
        xaxis_title="Change (%)",
    )
    st.plotly_chart(fig_change, use_container_width=True)

    # Change summary table
    st.dataframe(
        change_df.style.format({"2019 Mean": "{:.3f}", "2020 Mean": "{:.3f}", "Change (%)": "{:+.2f}%"}),
        use_container_width=True, hide_index=True,
    )


# ---------------------------------------------------------------------------
# PAGE: Sociodemographic Analysis
# ---------------------------------------------------------------------------
elif page == "Sociodemographic Analysis":
    df = prepare_data(2019)

    col_l, col_r = st.columns(2)
    with col_l:
        socio_var = st.selectbox(
            "Sociodemographic variable",
            [c for c in SOCIO_COLS_DISPLAY if c in df.columns],
            format_func=lambda x: SOCIO_COLS_DISPLAY[x],
        )
    with col_r:
        health_var = st.selectbox(
            "Health outcome",
            list(OUTCOME_COLS_NO_TOTAL.keys()),
            format_func=lambda x: OUTCOME_COLS[x],
            key="socio_health",
        )

    df_clean = df.dropna(subset=[socio_var, health_var])
    df_plot = df_clean.sample(n=min(8000, len(df_clean)), random_state=42)

    fig = px.scatter(
        df_plot,
        x=socio_var,
        y=health_var,
        color="Region",
        color_discrete_map=REGION_COLORS,
        opacity=0.35,
        labels={socio_var: SOCIO_COLS_DISPLAY[socio_var], health_var: OUTCOME_COLS[health_var]},
    )
    fig.update_traces(marker=dict(size=3))
    fig.update_layout(height=500, margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    corr_val = df_clean[socio_var].corr(df_clean[health_var])
    st.metric("Pearson Correlation", f"{corr_val:.4f}")

    st.divider()

    # --- Treemap: Population by Region ---
    st.subheader("Population Distribution by Region")
    if "c_total population" in df.columns:
        region_pop = df.groupby("Region").agg(
            total_pop=("c_total population", "sum"),
            avg_outcome=(health_var, "mean"),
            lsoa_count=("geography code", "count"),
        ).reset_index()
        fig_tree = px.treemap(
            region_pop,
            path=["Region"],
            values="total_pop",
            color="avg_outcome",
            color_continuous_scale="YlOrRd",
            labels={"avg_outcome": f"Avg {OUTCOME_COLS[health_var]}"},
            hover_data={"total_pop": ":,.0f", "lsoa_count": True},
        )
        fig_tree.update_layout(
            height=400, margin=dict(l=0, r=0, t=30, b=0),
            coloraxis_colorbar=dict(title=OUTCOME_COLS[health_var]),
        )
        st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()

    # --- Income vs All Health Outcomes ---
    st.subheader("Income vs All Health Outcomes")
    if "c_net annual income" in df.columns:
        income_corrs = []
        for col, name in OUTCOME_COLS_NO_TOTAL.items():
            if col in df.columns:
                r = df["c_net annual income"].corr(df[col])
                income_corrs.append({"Condition": name, "Correlation": round(r, 4)})
        income_df = pd.DataFrame(income_corrs).sort_values("Correlation")

        fig2 = px.bar(
            income_df,
            x="Correlation",
            y="Condition",
            orientation="h",
            color="Correlation",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
        )
        fig2.add_vline(x=0, line_dash="dash", line_color="gray")
        fig2.update_layout(
            height=350, margin=dict(l=0, r=20, t=10, b=0),
            coloraxis_showscale=False, xaxis_title="Pearson Correlation with Income",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # --- Deprivation Heatmap ---
    st.subheader("Deprivation Dimensions vs Health Outcomes")
    st.caption(
        "How do varying levels of household deprivation correlate with prescription rates? "
        "Positive values (red) indicate higher prescriptions in more deprived areas."
    )
    dep_cols = [
        "c_percent households not deprived in any dimension",
        "c_percent households deprived in one dimension",
        "c_percent households deprived in two dimensions",
        "c_percent households deprived in three dimensions",
    ]
    dep_names = ["Not Deprived", "1 Dimension", "2 Dimensions", "3 Dimensions"]
    dep_cols_present = [c for c in dep_cols if c in df.columns]
    dep_names_present = [dep_names[i] for i, c in enumerate(dep_cols) if c in df.columns]

    if dep_cols_present:
        dep_corrs = []
        for dc, dn in zip(dep_cols_present, dep_names_present):
            for oc, on in OUTCOME_COLS_NO_TOTAL.items():
                if oc in df.columns:
                    r = df[dc].corr(df[oc])
                    dep_corrs.append({"Deprivation": dn, "Condition": on, "Correlation": round(r, 4)})
        dep_df = pd.DataFrame(dep_corrs)
        dep_pivot = dep_df.pivot(index="Deprivation", columns="Condition", values="Correlation")
        dep_pivot = dep_pivot.reindex(dep_names_present)

        fig3 = px.imshow(
            dep_pivot,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-0.5,
            zmax=0.5,
            aspect="auto",
        )
        fig3.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig3, use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: Satellite Features
# ---------------------------------------------------------------------------
elif page == "Satellite Features":
    df = prepare_data(2019)

    season_folders = sorted([
        f.stem for f in IMG_FEAT_DIR.iterdir() if f.suffix == ".parquet"
    ]) if IMG_FEAT_DIR.exists() else []

    if not season_folders:
        st.warning("No satellite feature data found.")
        st.stop()

    season = st.selectbox("Select season", season_folders)
    img_df = load_image_features(season)

    if img_df.empty:
        st.warning(f"No data found for {season}.")
        st.stop()

    st.caption(
        f"**{len(img_df):,}** LSOAs with Sentinel-2 multispectral statistics for **{season}**. "
        "Each LSOA has mean, std, min, max, and median reflectance for 11 spectral bands."
    )

    regions = load_regions()
    img_merged = img_df.merge(
        regions[["LSOA21CD", "RGN22NM"]],
        left_on="geography code",
        right_on="LSOA21CD",
        how="left",
    )

    bands = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
    band_names = {
        "B02": "Blue", "B03": "Green", "B04": "Red",
        "B05": "Veg RE 1", "B06": "Veg RE 2", "B07": "Veg RE 3",
        "B08": "NIR", "B8A": "Narrow NIR", "B11": "SWIR 1", "B12": "SWIR 2",
    }

    # --- Spectral Signature by Region ---
    st.subheader("Spectral Signature by Region")
    st.caption(
        "Average reflectance across spectral bands for each region. "
        "Different land cover types produce distinct spectral signatures -- "
        "e.g. vegetation peaks in NIR, built-up areas have flatter profiles."
    )
    mean_cols = [f"mean_{b}" for b in bands if f"mean_{b}" in img_merged.columns]
    bands_present = [b for b in bands if f"mean_{b}" in img_merged.columns]

    if mean_cols:
        spectral = img_merged.groupby("RGN22NM")[mean_cols].mean()
        spectral.columns = [band_names.get(b, b) for b in bands_present]

        selected_spec = st.multiselect(
            "Select regions to compare",
            list(spectral.index),
            default=list(spectral.index)[:4],
            key="spectral_regions",
        )

        fig_spec = go.Figure()
        for region in selected_spec:
            if region in spectral.index:
                fig_spec.add_trace(go.Scatter(
                    x=list(spectral.columns),
                    y=spectral.loc[region].values,
                    mode="lines+markers",
                    name=region,
                    line=dict(color=REGION_COLORS.get(region), width=2),
                    marker=dict(size=6),
                ))
        fig_spec.update_layout(
            height=420, margin=dict(l=0, r=0, t=10, b=0),
            xaxis_title="Spectral Band",
            yaxis_title="Mean Reflectance",
            legend=dict(orientation="h", yanchor="bottom", y=-0.25),
        )
        st.plotly_chart(fig_spec, use_container_width=True)

    st.divider()

    # --- Band Reflectance by Region ---
    st.subheader("Band Reflectance by Region")
    band_choice = st.selectbox(
        "Select band",
        bands_present,
        format_func=lambda x: f"{x} -- {band_names.get(x, x)}",
    )

    mean_col = f"mean_{band_choice}"
    if mean_col in img_merged.columns:
        region_band = (
            img_merged.groupby("RGN22NM")[mean_col]
            .mean()
            .sort_values(ascending=True)
            .reset_index()
        )
        region_band.columns = ["Region", f"Mean {band_choice}"]
        fig = px.bar(
            region_band,
            x=f"Mean {band_choice}",
            y="Region",
            orientation="h",
            color="Region",
            color_discrete_map=REGION_COLORS,
        )
        fig.update_layout(height=400, showlegend=False, margin=dict(l=0, r=20, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --- Satellite vs Health Outcome ---
    st.subheader("Satellite Features vs Health Outcomes")
    sat_col = st.selectbox(
        "Satellite feature",
        [c for c in img_df.columns if c != "geography code"],
        index=0,
    )
    health_out = st.selectbox(
        "Health outcome",
        list(OUTCOME_COLS_NO_TOTAL.keys()),
        format_func=lambda x: OUTCOME_COLS[x],
        key="sat_health",
    )

    sat_health = img_df.merge(
        df[["geography code", health_out, "Region"]],
        on="geography code",
        how="inner",
    )
    sat_health = sat_health.dropna(subset=[sat_col, health_out])
    sat_sample = sat_health.sample(n=min(6000, len(sat_health)), random_state=42)

    fig2 = px.scatter(
        sat_sample,
        x=sat_col,
        y=health_out,
        color="Region",
        color_discrete_map=REGION_COLORS,
        opacity=0.3,
        labels={health_out: OUTCOME_COLS[health_out]},
    )
    fig2.update_traces(marker=dict(size=3))
    fig2.update_layout(height=450, margin=dict(t=20))
    st.plotly_chart(fig2, use_container_width=True)

    corr_val = sat_health[sat_col].corr(sat_health[health_out])
    st.metric("Pearson Correlation", f"{corr_val:.4f}")


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.divider()
st.markdown(
    "<div style='text-align:center; padding:10px 0; color:#999; font-size:0.85em;'>"
    "Built by <strong>Mahesh Sadupalli</strong> &nbsp;|&nbsp; "
    "Data: <a href='https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2023/hash/"
    "57c1b39e06766d87e0eff074e8909e67-Abstract-Datasets_and_Benchmarks_Track.html' "
    "style='color:#999;'>NeurIPS 2023 MedSat Dataset</a> &nbsp;|&nbsp; "
    "33,755 regions across England"
    "</div>",
    unsafe_allow_html=True,
)
