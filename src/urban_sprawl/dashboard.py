from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
import streamlit as st

try:
    import pydeck as pdk
except ImportError:
    pdk = None

try:
    from .data_catalog import DATASET_SOURCES, INDIAN_CITIES, get_city
    from .pipeline import run_demo_pipeline, run_india_city_comparison
    from .real_data import available_real_data_cities
except ImportError:
    _project_root = str(Path(__file__).resolve().parents[2])
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)
    from src.urban_sprawl.data_catalog import DATASET_SOURCES, INDIAN_CITIES, get_city
    from src.urban_sprawl.pipeline import run_demo_pipeline, run_india_city_comparison
    from src.urban_sprawl.real_data import available_real_data_cities


RAW_EXPORT_DIR = Path("data/raw/gee_exports")
OBSERVED_YEARS = (2016, 2019, 2022, 2025)
CLASS_COLORS = {
    0: (0, 0, 0, 0),
    1: (220, 55, 45, 205),
    2: (46, 125, 50, 180),
    3: (30, 105, 210, 190),
    4: (194, 154, 91, 175),
}
CLASS_LABELS = {
    "Urban / built-up": "#dc372d",
    "Vegetation": "#2e7d32",
    "Water": "#1e69d2",
    "Barren / exposed land": "#c29a5b",
}
RISK_LABELS = {
    "High future expansion": "#df3b2f",
    "Moderate future expansion": "#f0a43a",
    "Low or stable expansion": "#2a9d8f",
}


def city_frame(real_cities: set[str]) -> pd.DataFrame:
    rows = []
    for city in INDIAN_CITIES:
        rows.append(
            {
                "city": city.name,
                "state_or_region": city.state_or_region,
                "lat": city.center_lat,
                "lon": city.center_lon,
                "buffer_km": city.buffer_km,
                "data_status": "Real Sentinel-2 exports" if city.name in real_cities else "Default calibrated baseline",
                "growth_context": city.growth_context,
            }
        )
    return pd.DataFrame(rows)


def plot_array(title: str, array: np.ndarray, cmap: str, vmin: float | None = None, vmax: float | None = None) -> None:
    st.caption(title)
    fig, ax = plt.subplots(figsize=(4.2, 4.2))
    ax.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.axis("off")
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def legend(labels: dict[str, str], title: str) -> None:
    chips = " ".join(
        f"<span style='display:inline-flex;align-items:center;gap:6px;margin-right:14px;'>"
        f"<span style='width:12px;height:12px;background:{color};border-radius:2px;display:inline-block;'></span>"
        f"{label}</span>"
        for label, color in labels.items()
    )
    st.markdown(f"**{title}**<br>{chips}", unsafe_allow_html=True)


def class_overlay(mask: np.ndarray) -> np.ndarray:
    rgba = np.zeros((*mask.shape, 4), dtype=np.uint8)
    for class_id, color in CLASS_COLORS.items():
        rgba[mask == class_id] = color
    return rgba


def blend_overlay(base_image: np.ndarray, overlay: np.ndarray) -> np.ndarray:
    base_rgb = (np.clip(base_image[..., :3], 0, 1) * 255).astype(np.float32)
    overlay_rgb = overlay[..., :3].astype(np.float32)
    alpha = (overlay[..., 3:4].astype(np.float32) / 255).clip(0, 1)
    return (base_rgb * (1 - alpha) + overlay_rgb * alpha).astype(np.uint8)


def risk_overlay(risk: np.ndarray, density: np.ndarray, prediction_year: int) -> np.ndarray:
    year_weight = 1 + max(0, prediction_year - 2030) / 20
    expansion_pressure = np.clip((risk - density * 0.72) * year_weight, 0, 1)
    rgba = np.zeros((*risk.shape, 4), dtype=np.uint8)
    rgba[expansion_pressure >= 0.55] = (223, 59, 47, 210)
    rgba[(expansion_pressure >= 0.25) & (expansion_pressure < 0.55)] = (240, 164, 58, 185)
    rgba[(expansion_pressure >= 0.08) & (expansion_pressure < 0.25)] = (42, 157, 143, 140)
    return rgba


def bitmap_map(
    city,
    base_image: np.ndarray,
    overlay: np.ndarray,
    bounds: tuple[float, float, float, float],
    tooltip: str,
) -> None:
    st.image(blend_overlay(base_image, overlay), caption=tooltip, width="stretch")
    left, bottom, right, top = bounds
    st.caption(
        f"Real Sentinel-2 crop centered on {city.name}: "
        f"{bottom:.4f} to {top:.4f} latitude, {left:.4f} to {right:.4f} longitude."
    )


def sprawl_points(city, risk: np.ndarray, density: np.ndarray, prediction_year: int) -> pd.DataFrame:
    step = max(4, risk.shape[0] // 28)
    rows = []
    horizon_scale = 1 + max(0, prediction_year - 2030) / 25
    lat_km = 110.574
    lon_km = 111.320 * max(np.cos(np.radians(city.center_lat)), 0.2)
    for row in range(0, risk.shape[0], step):
        for col in range(0, risk.shape[1], step):
            pressure = float(np.clip(risk[row, col] * horizon_scale, 0, 1))
            current = float(np.clip(density[row, col], 0, 1))
            change = pressure - current
            if pressure < 0.28 and change < 0.08:
                continue
            offset_y_km = ((0.5 - row / max(risk.shape[0] - 1, 1)) * 2) * city.buffer_km
            offset_x_km = ((col / max(risk.shape[1] - 1, 1) - 0.5) * 2) * city.buffer_km
            if change >= 0.16:
                color = [235, 74, 54, 185]
                trend = "Increasing"
            elif change >= 0.04:
                color = [245, 166, 35, 165]
                trend = "Moderate"
            else:
                color = [42, 157, 143, 145]
                trend = "Stable"
            rows.append(
                {
                    "lat": city.center_lat + offset_y_km / lat_km,
                    "lon": city.center_lon + offset_x_km / lon_km,
                    "pressure": round(pressure, 3),
                    "change": round(change, 3),
                    "trend": trend,
                    "color": color,
                    "radius": 120 + pressure * 760,
                }
            )
    return pd.DataFrame(rows)


def city_map(
    city,
    risk: np.ndarray | None = None,
    density: np.ndarray | None = None,
    prediction_year: int = 2035,
    base_image: np.ndarray | None = None,
    map_bounds: tuple[float, float, float, float] | None = None,
) -> None:
    if base_image is not None and map_bounds is not None and risk is not None and density is not None:
        bitmap_map(
            city,
            base_image,
            risk_overlay(risk, density, prediction_year),
            map_bounds,
            f"{prediction_year} expansion risk",
        )
        return

    if risk is None or density is None:
        st.info(f"{city.name} map data is not available yet.")
        return

    density_base = np.dstack([np.clip(density, 0, 1)] * 3)
    st.image(
        blend_overlay(density_base, risk_overlay(risk, density, prediction_year)),
        caption=f"{city.name} {prediction_year} expansion risk",
        width="stretch",
    )


def observed_real_city_map(city_name: str, timeline_year: int, prediction_year: int) -> None:
    result = run_demo_pipeline(city_name=city_name, prediction_year=prediction_year)
    output_dir = Path(result["output_dir"])
    image_stack = np.load(output_dir / "image_stack.npy")
    segmentation = np.load(output_dir / "segmentation_stack.npy")
    year_to_index = {year: index for index, year in enumerate(result.get("years") or OBSERVED_YEARS)}
    selected_index = year_to_index.get(timeline_year, len(image_stack) - 1)
    bitmap_map(
        get_city(city_name),
        image_stack[selected_index],
        class_overlay(segmentation[selected_index]),
        tuple(result["map_bounds"]),
        f"{city_name} observed land use, {timeline_year}",
    )


st.set_page_config(page_title="India Urban Sprawl GeoAI", layout="wide")

real_cities = available_real_data_cities(RAW_EXPORT_DIR)
cities = city_frame(real_cities)
city_names = cities["city"].tolist()

st.title("India Urban Sprawl GeoAI")
st.header("Analyze urban expansion")
st.write("Choose a city and projection year to compare observed land cover with modeled expansion risk.")
with st.form("analysis"):
    area_name = st.selectbox("City", city_names, index=city_names.index("Pune") if "Pune" in city_names else 0)
    prediction_year = st.selectbox("Projection year", list(range(2030, 2051, 5)), index=1)
    show_all = st.checkbox("Compare all cities instead")
    if st.form_submit_button("Run analysis", type="primary"):
        st.session_state.completed_analysis = (area_name, prediction_year, show_all)

if "completed_analysis" not in st.session_state:
    st.info("Run an analysis to see maps and change metrics. Without local GeoTIFFs, the app uses a synthetic demo.")
    st.stop()

area_name, prediction_year, show_all = st.session_state.completed_analysis
selected_city = next(city for city in INDIAN_CITIES if city.name == area_name)
if not show_all:
    try:
        with st.spinner("Analyzing land cover and expansion risk…"):
            result = run_demo_pipeline(city_name=area_name, prediction_year=prediction_year)
    except (OSError, ValueError) as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()
    st.header(f"{area_name} · {prediction_year} projection")
    source = "Sentinel-2 / Dynamic World exports" if result["map_bounds"] else "Synthetic demo (not satellite observations)"
    st.caption(f"Source: {source}. Projection is a trend extrapolation, not a measured outcome.")
    metrics = result["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Initial urban pixels", metrics["initial_urban_pixels"])
    c2.metric("Final urban pixels", metrics["final_urban_pixels"])
    c3.metric("New urban pixels", metrics["newly_urban_pixels"])
    c4.metric("Growth", f"{metrics['growth_percent']}%")
    c5.metric("Severity", f"{metrics['severity_score']}/100")

    output_dir = Path(result["output_dir"])
    segmentation = np.load(output_dir / "segmentation_stack.npy")
    risk = np.load(output_dir / "risk_map.npy")
    density = np.load(output_dir / "density_heatmap.npy")
    expansion = np.load(output_dir / "edge_expansion_score.npy")
    image_stack = np.load(output_dir / "image_stack.npy")
    map_bounds = tuple(result["map_bounds"]) if result.get("map_bounds") else None

    st.subheader(f"{area_name} projected expansion map")
    city_map(selected_city, risk, density, prediction_year, image_stack[-1] if map_bounds else None, map_bounds)
    legend(RISK_LABELS, "Projected expansion colors")

    year_to_index = {year: index for index, year in enumerate(result.get("years") or OBSERVED_YEARS)}
    timeline_year = st.radio("Input year", options=list(year_to_index), index=len(year_to_index) - 1, horizontal=True)
    selected_index = year_to_index[timeline_year]

    if map_bounds:
        st.subheader(f"{area_name} observed real map")
        bitmap_map(
            selected_city,
            image_stack[selected_index],
            class_overlay(segmentation[selected_index]),
            map_bounds,
            f"{area_name} observed land use, {timeline_year}",
        )
        legend(CLASS_LABELS, "Observed land-use colors")

    left, middle, right, fourth = st.columns(4)
    with left:
        plot_array(f"Land-use mask {timeline_year}", segmentation[selected_index], ListedColormap(["#00000000", "#dc372d", "#2e7d32", "#1e69d2", "#c29a5b"]), 0, 4)
    with middle:
        plot_array("Urban density", density, "inferno")
    with right:
        plot_array(f"{prediction_year} expansion risk", risk, "magma", 0, 1)
    with fourth:
        plot_array("Recent expansion edge", expansion, "hot", 0, 1)

    factor_data = pd.DataFrame(
        [
            {"factor": "Growth pressure", "score": metrics["growth_pressure"]},
            {"factor": "Fragmented edge growth", "score": metrics["fragmentation_proxy"]},
            {"factor": "Population pressure proxy", "score": metrics["population_pressure_proxy"]},
            {"factor": "Heat island proxy", "score": metrics["heat_island_proxy"]},
        ]
    )
    st.dataframe(factor_data, width="stretch", hide_index=True)

    real_observed_cities = [city_name for city_name in ("Pune", "Surat") if city_name in real_cities]
    if len(real_observed_cities) == 2:
        st.subheader(f"Observed real maps for Pune and Surat in {timeline_year}")
        legend(CLASS_LABELS, "Observed land-use colors")
        pune_col, surat_col = st.columns(2)
        with pune_col:
            st.caption("Pune")
            observed_real_city_map("Pune", timeline_year, prediction_year)
        with surat_col:
            st.caption("Surat")
            observed_real_city_map("Surat", timeline_year, prediction_year)

if show_all:
    st.caption("Cities without local GeoTIFFs use synthetic data; do not interpret this as a measured ranking.")
    try:
        with st.spinner("Comparing cities…"):
            comparison = run_india_city_comparison(city_names, prediction_year=prediction_year)
    except (OSError, ValueError) as exc:
        st.error(f"Comparison failed: {exc}")
        st.stop()
    ranking = pd.DataFrame(comparison["ranking"])
    st.subheader("Cross-city ranking")
    st.dataframe(ranking, width="stretch", hide_index=True)
    st.bar_chart(ranking.set_index("city")[["growth_percent", "severity_score"]])

with st.expander("Dataset sources", expanded=False):
    st.dataframe(pd.DataFrame([source.__dict__ for source in DATASET_SOURCES]), width="stretch", hide_index=True)
