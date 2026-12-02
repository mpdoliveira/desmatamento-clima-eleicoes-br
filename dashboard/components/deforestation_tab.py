from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map, render_static_choropleth_map
from dashboard.models import MONTH_NAMES


def render_deforestation_tab(df: pd.DataFrame) -> None:
    st.subheader("Monitoramento de Desmatamento (INPE — DETER)")

    if df is None or df.empty:
        st.warning("Nenhum dado de desmatamento disponível para os filtros globais.")
        return

    work = df.copy()
    if "deforestation_area_km2" not in work.columns:
        st.warning("Coluna de área desmatada (`deforestation_area_km2`) não encontrada.")
        return

    f1, f2, f3, f4 = st.columns([2.2, 1.4, 1.4, 1.4])
    with f1:
        avail_classes = (
            sorted(work["alert_class"].astype(str).dropna().unique().tolist())
            if "alert_class" in work.columns
            else []
        )
        default_classes = ["DESMATAMENTO_CR"] if "DESMATAMENTO_CR" in avail_classes else avail_classes
        sel_classes = st.multiselect(
            "Classe de Alerta (INPE):",
            options=avail_classes,
            default=default_classes,
            key="inpe_alert_classes",
        )
    with f2:
        map_metric = st.selectbox(
            "Indicador no Mapa:",
            options=["Área Acumulada (km²)", "Taxa Territorial (% área mun.)"],
            index=0,
            key="inpe_map_metric",
        )
    with f3:
        top_n = st.slider("Top Municípios/UFs:", 5, 25, 12, key="inpe_top_n")
    with f4:
        only_positive = st.checkbox(
            "Apenas registros > 0 km²",
            value=True,
            key="inpe_only_pos",
        )

    if sel_classes and "alert_class" in work.columns:
        work = work[work["alert_class"].astype(str).isin(sel_classes)]
    if only_positive:
        work = work[work["deforestation_area_km2"] > 0]

    if work.empty:
        st.info("Nenhum registro encontrado com os filtros aplicados.")
        return

    total_km2 = float(work["deforestation_area_km2"].sum())
    alerts_total = int(work["alert_count"].sum()) if "alert_count" in work.columns else len(work)
    mean_alert_km2 = total_km2 / alerts_total if alerts_total > 0 else 0.0
    n_munis = int(work["ibge_municipality_code"].nunique()) if "ibge_municipality_code" in work.columns else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Área Acumulada no Recorte", f"{total_km2:,.1f} km²")
    k2.metric("Alertas DETER", f"{alerts_total:,}".replace(",", "."))
    k3.metric("Tamanho Médio por Alerta", f"{mean_alert_km2:.3f} km²")
    k4.metric("Municípios com Ocorrências", f"{n_munis:,}".replace(",", "."))

    st.divider()

    col_left, col_right = st.columns([3, 2])

    with col_left:
        if "year" in work.columns:
            biome_col = "biome" if "biome" in work.columns else ("biomes" if "biomes" in work.columns else None)
            grp_cols = ["year", biome_col] if biome_col else ["year"]
            ts = (
                work.groupby(grp_cols, as_index=False, observed=True)
                .agg(
                    total_km2=("deforestation_area_km2", "sum"),
                    total_alerts=("alert_count", "sum") if "alert_count" in work.columns else ("deforestation_area_km2", "count"),
                )
                .sort_values("year")
            )
            fig_ts = px.bar(
                ts,
                x="year",
                y="total_km2",
                color=biome_col,
                hover_data={"total_alerts": ":,"},
                labels={
                    "year": "Ano",
                    "total_km2": "Área Acumulada (km²)",
                    "total_alerts": "Alertas",
                    biome_col or "year": "Bioma",
                },
                title="Evolução Anual por Bioma (Área Acumulada)",
            )
            fig_ts.update_xaxes(dtick=1)
            fig_ts.update_layout(height=380)
            st.plotly_chart(fig_ts, width="stretch")

        if "month" in work.columns:
            seas = (
                work.groupby("month", as_index=False, observed=True)
                .agg(
                    total_km2=("deforestation_area_km2", "sum"),
                    total_alerts=("alert_count", "sum") if "alert_count" in work.columns else ("deforestation_area_km2", "count"),
                )
                .sort_values("month")
            )
            seas["month_name"] = seas["month"].astype(int).map(MONTH_NAMES)
            fig_seas = px.bar(
                seas,
                x="month_name",
                y="total_km2",
                hover_data={"total_alerts": ":,"},
                category_orders={"month_name": [MONTH_NAMES[m] for m in range(1, 13)]},
                labels={"month_name": "Mês", "total_km2": "Área Acumulada (km²)", "total_alerts": "Alertas"},
                title="Sazonalidade Mensal dos Alertas (Estação Seca vs. Chuvosa)",
            )
            fig_seas.update_traces(marker_color="#d97706")
            fig_seas.update_layout(height=360)
            st.plotly_chart(fig_seas, width="stretch")

    with col_right:
        st.markdown("#### Mapa Estático Municipal (INPE)")
        if "ibge_municipality_code" in work.columns:
            muni_cols = ["ibge_municipality_code"]
            if "area_mun_km2" in work.columns:
                muni_cols.append("area_mun_km2")
            muni_map = work.groupby(muni_cols, as_index=False, observed=True).agg(
                total_km2=("deforestation_area_km2", "sum")
            )
            if map_metric.startswith("Taxa") and "area_mun_km2" in muni_map.columns:
                safe_area = muni_map["area_mun_km2"].where(muni_map["area_mun_km2"] >= 5.0)
                muni_map["plot_val"] = ((muni_map["total_km2"] / safe_area) * 100.0).clip(0.0, 100.0).fillna(0.0)
                cbar_lbl = "% Área Municipal (escala log)"
            else:
                muni_map["plot_val"] = muni_map["total_km2"]
                cbar_lbl = "Área Acumulada (km², escala log)"

            png_bytes = render_static_choropleth_map(
                muni_map[["ibge_municipality_code", "plot_val"]],
                val_col="plot_val",
                cmap="YlOrRd",
                use_log_norm=True,
                title=f"Concentração Espacial — {map_metric}",
                cbar_label=cbar_lbl,
            )
            st.image(png_bytes, width="stretch")
        elif {"centroid_lat", "centroid_lon"}.issubset(work.columns):
            map_pts = work.groupby(["centroid_lat", "centroid_lon"], as_index=False, observed=True).agg(
                total_km2=("deforestation_area_km2", "sum")
            )
            png_bytes = render_static_br_map(
                map_pts,
                lat_col="centroid_lat",
                lon_col="centroid_lon",
                val_col="total_km2",
                cmap="YlOrRd",
                title="Distribuição Espacial do Desmatamento (km²)",
                cbar_label="Área (km²)",
            )
            st.image(png_bytes, width="stretch")

        if "alert_class" in work.columns:
            cls_df = (
                work.groupby("alert_class", as_index=False, observed=True)
                .agg(total_km2=("deforestation_area_km2", "sum"))
                .sort_values("total_km2", ascending=True)
            )
            fig_cls = px.bar(
                cls_df,
                x="total_km2",
                y="alert_class",
                orientation="h",
                labels={"total_km2": "Área Acumulada (km²)", "alert_class": "Classe"},
                title="Distribuição por Classe de Alerta",
            )
            fig_cls.update_traces(marker_color="#b91c1c")
            fig_cls.update_layout(height=300)
            st.plotly_chart(fig_cls, width="stretch")

    c_muni, c_uf = st.columns(2)
    with c_muni:
        if "municipality_name" in work.columns:
            muni_top = (
                work.groupby(["municipality_name", "uf"], as_index=False, observed=True)
                .agg(total_km2=("deforestation_area_km2", "sum"))
                .sort_values("total_km2", ascending=False)
                .head(top_n)
            )
            muni_top["label"] = muni_top["municipality_name"].astype(str) + " (" + muni_top["uf"].astype(str) + ")"
            fig_muni = px.bar(
                muni_top.sort_values("total_km2", ascending=True),
                x="total_km2",
                y="label",
                orientation="h",
                labels={"total_km2": "Área Acumulada (km²)", "label": "Município"},
                title=f"Top {top_n} Municípios por Área Desmatada",
            )
            fig_muni.update_traces(marker_color="#991b1b")
            fig_muni.update_layout(height=400)
            st.plotly_chart(fig_muni, width="stretch")

    with c_uf:
        if "uf" in work.columns:
            uf_top = (
                work.groupby("uf", as_index=False, observed=True)
                .agg(
                    total_km2=("deforestation_area_km2", "sum"),
                    total_alerts=("alert_count", "sum") if "alert_count" in work.columns else ("deforestation_area_km2", "count"),
                )
                .sort_values("total_km2", ascending=False)
                .head(top_n)
            )
            fig_uf = px.bar(
                uf_top.sort_values("total_km2", ascending=True),
                x="total_km2",
                y="uf",
                orientation="h",
                hover_data={"total_alerts": ":,"},
                labels={"total_km2": "Área Acumulada (km²)", "uf": "UF", "total_alerts": "Alertas"},
                title=f"Top {top_n} Estados (UF) por Área Desmatada",
            )
            fig_uf.update_traces(marker_color="#dc2626")
            fig_uf.update_layout(height=400)
            st.plotly_chart(fig_uf, width="stretch")

    with st.expander("Ver registros de desmatamento e exportar CSV"):
        st.dataframe(work.head(500), width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados INPE filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name="desmatamento_inpe_filtrado.csv",
            mime="text/csv",
        )
