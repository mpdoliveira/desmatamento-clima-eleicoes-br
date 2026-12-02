from __future__ import annotations

import sys
from pathlib import Path
from dashboard.components.ml_tab import render_ml_tab, load_ml_predictions

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from dashboard.components import (
    render_climate_tab,
    render_combined_tab,
    render_deforestation_tab,
    render_elections_tab,
)
from dashboard.data_loader import (
    load_climate_data,
    load_deforestation_data,
    load_elections_data,
    load_simplified_geojson,
    load_unified_panel,
)

st.set_page_config(
    page_title="Clima, Urnas e Desmatamento — Brasil",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_global_filters(
    df: pd.DataFrame,
    year_range: tuple[int, int],
    ufs: list[str],
    biomes: list[str],
    munis: list[str],
    station_ids: set[str] | None = None,
) -> pd.DataFrame:
    if df is None or df.empty:
        return df

    mask = pd.Series(True, index=df.index)

    year_col = next((c for c in ("year", "election_year") if c in df.columns), None)
    if year_col:
        y_vals = pd.to_numeric(df[year_col], errors="coerce")
        mask &= (y_vals >= year_range[0]) & (y_vals <= year_range[1])

    uf_col = next((c for c in ("uf", "UF") if c in df.columns), None)
    if uf_col and ufs:
        mask &= df[uf_col].astype(str).isin(ufs)

    biome_col = next((c for c in ("biomes", "biome") if c in df.columns), None)
    if biome_col and biomes:
        mask &= df[biome_col].astype(str).isin(biomes)

    muni_col = "municipality_name" if "municipality_name" in df.columns else None
    if muni_col and munis:
        mask &= df[muni_col].astype(str).isin(munis)

    if station_ids is not None and "station_id" in df.columns and "municipality_name" not in df.columns:
        mask &= df["station_id"].astype(str).isin(station_ids)

    return df.loc[mask]


def main() -> None:
    st.title("Clima, Urnas e Desmatamento — Painel Analítico")
    st.caption("Integração espaço-temporal: INPE (Desmatamento), INMET (Clima) e TSE (Eleições)")

    panel_df = load_unified_panel()
    geojson = load_simplified_geojson()

    if not panel_df.empty and "year" in panel_df.columns:
        min_year = int(panel_df["year"].dropna().min())
        max_year = int(panel_df["year"].dropna().max())
    else:
        min_year, max_year = 2016, 2026

    avail_ufs = (
        sorted(panel_df["uf"].astype(str).dropna().unique().tolist())
        if not panel_df.empty and "uf" in panel_df.columns
        else []
    )
    avail_biomes = (
        sorted(panel_df["biomes"].astype(str).dropna().unique().tolist())
        if not panel_df.empty and "biomes" in panel_df.columns
        else []
    )
    avail_munis = (
        sorted(panel_df["municipality_name"].astype(str).dropna().unique().tolist())
        if not panel_df.empty and "municipality_name" in panel_df.columns
        else []
    )

    st.sidebar.header("Filtros Globais")
    with st.sidebar.form("global_filters_form"):
        pol_scope = st.radio(
            "Esfera Política:",
            options=["Prefeito (Municipal)", "Presidente (Federal)"],
            index=0,
        )
        year_range = st.slider(
            "Intervalo de Anos:",
            min_value=min_year,
            max_value=max_year,
            value=(min_year, max_year),
        )
        sel_ufs = st.multiselect(
            "Unidade Federativa (UF):",
            options=avail_ufs,
            default=[],
            placeholder="Todas as UFs",
        )
        sel_biomes = st.multiselect(
            "Bioma:",
            options=avail_biomes,
            default=[],
            placeholder="Todos os Biomas",
        )
        sel_munis = st.multiselect(
            "Município:",
            options=avail_munis,
            default=[],
            placeholder="Todos os Municípios",
        )
        st.form_submit_button("Aplicar Filtros", width="stretch")

    filtered_panel = _apply_global_filters(panel_df, year_range, sel_ufs, sel_biomes, sel_munis)

    scoped_station_ids: set[str] | None = None
    if (sel_biomes or sel_munis) and "station_id" in filtered_panel.columns:
        scoped_station_ids = set(filtered_panel["station_id"].astype(str).dropna().unique())

    tab_integrated, tab_inpe, tab_inmet, tab_tse, tab_ml = st.tabs(
        [
            "🔗 Análise Integrada",
            "🌳 Desmatamento (INPE)",
            "🌦️ Meteorologia (INMET)",
            "🗳️ Eleições (TSE)",
            "🤖 Modelo (ML)",
        ]
    )

    with tab_integrated:
        render_combined_tab(filtered_panel, geojson, pol_scope)

    with tab_inpe:
        inpe_df = load_deforestation_data()
        filtered_inpe = _apply_global_filters(inpe_df, year_range, sel_ufs, sel_biomes, sel_munis)
        render_deforestation_tab(filtered_inpe)

    with tab_inmet:
        inmet_df = load_climate_data()
        filtered_inmet = _apply_global_filters(
            inmet_df,
            year_range,
            sel_ufs,
            sel_biomes,
            sel_munis,
            station_ids=scoped_station_ids,
        )
        render_climate_tab(filtered_inmet)

    with tab_tse:
        tse_df = load_elections_data()
        filtered_tse = _apply_global_filters(tse_df, year_range, sel_ufs, sel_biomes, sel_munis)
        render_elections_tab(filtered_tse, filtered_panel, pol_scope)

    with tab_ml:
        pred_df = load_ml_predictions()
        filtered_pred = _apply_global_filters(pred_df, year_range, sel_ufs, sel_biomes, sel_munis)
        render_ml_tab(filtered_pred)


if __name__ == "__main__":
    main()
