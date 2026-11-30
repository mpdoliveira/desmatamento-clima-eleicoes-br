from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map


def render_deforestation_tab(df: pd.DataFrame) -> None:
    st.subheader("Monitoramento de Desmatamento (INPE — DETER / PRODES)")

    if df is None or df.empty:
        st.warning("Nenhum dado de desmatamento disponível para os filtros globais.")
        return

    work = df.copy()
    if "deforestation_area_km2" not in work.columns:
        st.warning("Coluna de área desmatada (`deforestation_area_km2`) não encontrada.")
        return

    f1, f2 = st.columns([2, 2])
    with f1:
        only_positive = st.checkbox(
            "Considerar apenas registros com desmatamento (> 0 km²)",
            value=False,
            key="inpe_only_pos",
        )
    with f2:
        top_n_uf = st.slider("Top Municípios no ranking:", 5, 25, 12, key="inpe_top_n")

    if only_positive:
        work = work[work["deforestation_area_km2"] > 0]

    if work.empty:
        st.info("Nenhum registro encontrado com os filtros aplicados.")
        return

    total_km2 = float(work["deforestation_area_km2"].sum())
    alerts_total = int(work["alert_count"].sum()) if "alert_count" in work.columns else len(work)
    burn_km2 = float(work["burn_scar_area_km2"].sum()) if "burn_scar_area_km2" in work.columns else 0.0
    degrad_km2 = float(work["degradation_area_km2"].sum()) if "degradation_area_km2" in work.columns else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Área Desmatada Total", f"{total_km2:,.1f} km²")
    k2.metric("Alertas / Ocorrências", f"{alerts_total:,}".replace(",", "."))
    k3.metric("Cicatrizes de Queimada", f"{burn_km2:,.1f} km²")
    k4.metric("Área de Degradação", f"{degrad_km2:,.1f} km²")

    st.divider()

    col_left, col_right = st.columns([3, 2])

    with col_left:
        if "year" in work.columns:
            group_cols = ["year", "biomes"] if "biomes" in work.columns else ["year"]
            ts = work.groupby(group_cols, as_index=False, observed=True).agg(
                total_km2=("deforestation_area_km2", "sum")
            )
            fig_ts = px.bar(
                ts,
                x="year",
                y="total_km2",
                color="biomes" if "biomes" in ts.columns else None,
                labels={"year": "Ano", "total_km2": "Área Desmatada (km²)", "biomes": "Bioma"},
                title="Evolução Anual do Desmatamento por Bioma",
            )
            fig_ts.update_layout(height=420)
            st.plotly_chart(fig_ts, use_container_width=True)

        if "municipality_name" in work.columns:
            muni_top = (
                work.groupby(["municipality_name", "uf"], as_index=False, observed=True)
                .agg(total_km2=("deforestation_area_km2", "sum"))
                .sort_values("total_km2", ascending=False)
                .head(top_n_uf)
            )
            muni_top["label"] = (
                muni_top["municipality_name"].astype(str) + " (" + muni_top["uf"].astype(str) + ")"
            )
            fig_muni = px.bar(
                muni_top.sort_values("total_km2", ascending=True),
                x="total_km2",
                y="label",
                orientation="h",
                labels={"total_km2": "Área Acumulada (km²)", "label": "Município"},
                title=f"Top {top_n_uf} Municípios com Maior Desmatamento Acumulado",
            )
            fig_muni.update_traces(marker_color="#b71c1c")
            fig_muni.update_layout(height=420)
            st.plotly_chart(fig_muni, use_container_width=True)

    with col_right:
        st.markdown("#### Mapa Estático de Concentração (INPE)")
        lat_col = next(
            (c for c in ["centroid_lat", "latitude", "LATITUDE", "lat"] if c in work.columns),
            None,
        )
        lon_col = next(
            (c for c in ["centroid_lon", "longitude", "LONGITUDE", "lon"] if c in work.columns),
            None,
        )
        if lat_col and lon_col:
            map_pts = (
                work.groupby([lat_col, lon_col], as_index=False, observed=True)
                .agg(total_km2=("deforestation_area_km2", "sum"))
            )
            map_pts = map_pts[map_pts["total_km2"] > 0]
            png_bytes = render_static_br_map(
                map_pts,
                lat_col=lat_col,
                lon_col=lon_col,
                val_col="total_km2",
                cmap="YlOrRd",
                title="Distribuição Espacial do Desmatamento (km²)",
                cbar_label="Área Desmatada (km²)",
            )
            st.image(png_bytes, use_container_width=True)
        else:
            st.info(
                "Coordenadas municipais não encontradas; a distribuição territorial completa "
                "está disponível no mapa dinâmico da aba **Análise Integrada**."
            )

    with st.expander("Ver tabela resumida e exportar CSV"):
        st.dataframe(work.head(500), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados INPE filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name="desmatamento_inpe_filtrado.csv",
            mime="text/csv",
        )