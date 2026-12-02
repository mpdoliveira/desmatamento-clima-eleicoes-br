from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map
from dashboard.models import CLIMATE_METRIC_MAP, MONTH_NAMES


def render_climate_tab(df: pd.DataFrame) -> None:
    st.subheader("Rede Meteorológica e Perfil Climático (INMET)")

    if df is None or df.empty:
        st.warning("Nenhum dado meteorológico disponível em `inmet.parquet` para os filtros globais.")
        return

    work = df.copy()
    avail_vars = [col for col in CLIMATE_METRIC_MAP if col in work.columns]
    if not avail_vars:
        st.warning("Nenhuma variável climática esperada encontrada no dataset.")
        return

    f1, f2, f3 = st.columns([2, 2, 1.6])
    with f1:
        sel_var = st.selectbox(
            "Variável Meteorológica:",
            options=avail_vars,
            format_func=lambda k: CLIMATE_METRIC_MAP[k].label,
            key="inmet_var_select",
        )
    with f2:
        stations = (
            sorted(work["station_name"].astype(str).dropna().unique().tolist())
            if "station_name" in work.columns
            else []
        )
        sel_stations = st.multiselect(
            "Estações Específicas (opcional):",
            options=stations,
            default=[],
            key="inmet_station_filter",
        )
    with f3:
        spec = CLIMATE_METRIC_MAP[sel_var]
        is_cumulative = spec.default_agg == "sum"
        if is_cumulative:
            cum_mode = st.radio(
                "Agregação no Mapa/Anual:",
                options=["Média Anual (Soma/ano)", "Acumulado Total no Período"],
                index=0,
                key="inmet_cum_mode",
            )
        else:
            cum_mode = "Média"

    if sel_stations:
        work = work[work["station_name"].astype(str).isin(sel_stations)]

    if work.empty:
        st.info("Nenhum dado encontrado para as estações selecionadas.")
        return

    # Para precipitação e radiação, cada linha já é soma mensal -> calcula soma anual por estação primeiro
    station_id_col = "station_id" if "station_id" in work.columns else "station_name"
    precip_ann_mean = np.nan
    rad_ann_mean = np.nan
    if {"year", station_id_col}.issubset(work.columns):
        if "precip_mm" in work.columns:
            precip_ann_mean = float(
                work.groupby([station_id_col, "year"], observed=True)["precip_mm"].sum().mean()
            )
        if "radiation_kj_m2" in work.columns:
            rad_ann_mean = float(
                work.groupby([station_id_col, "year"], observed=True)["radiation_kj_m2"].sum().mean()
            )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estações Ativas", f"{work[station_id_col].nunique():,}".replace(",", "."))
    k2.metric("Temperatura Média", f"{work['temp_c'].mean():.1f} °C" if "temp_c" in work.columns else "N/A")
    k3.metric("Umidade Média", f"{work['humidity_pct'].mean():.1f} %" if "humidity_pct" in work.columns else "N/A")
    k4.metric(
        "Precipitação Anual Média/Estação",
        f"{precip_ann_mean:,.0f} mm/ano".replace(",", ".") if pd.notna(precip_ann_mean) else "N/A",
        help="Calculada somando os meses de cada estação por ano e obtendo a média entre estações.",
    )

    st.divider()

    if "year" in work.columns:
        if is_cumulative:
            st_yr = work.groupby([station_id_col, "year"], as_index=False, observed=True).agg(
                val=(sel_var, "sum")
            )
            annual = st_yr.groupby("year", as_index=False).agg(val=("val", "mean")).sort_values("year")
            y_title = f"Acumulado Anual Médio ({spec.unit}/ano)"
        else:
            annual = work.groupby("year", as_index=False).agg(val=(sel_var, "mean")).sort_values("year")
            y_title = spec.label

        fig_annual = px.line(
            annual,
            x="year",
            y="val",
            markers=True,
            labels={"year": "Ano", "val": y_title},
            title=f"Evolução Anual — {y_title}",
        )
        fig_annual.update_xaxes(dtick=1)
        fig_annual.update_layout(height=360, hovermode="x unified")
        st.plotly_chart(fig_annual, width="stretch")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        if {"year", "month"}.issubset(work.columns):
            monthly = (
                work.groupby(["year", "month"], as_index=False, observed=True)
                .agg(val=(sel_var, "mean"))
                .sort_values(["year", "month"])
            )
            monthly["month_name"] = monthly["month"].astype(int).map(MONTH_NAMES)
            seas_label = (
                f"Soma Mensal Média ({spec.unit}/mês)" if is_cumulative else spec.label
            )
            fig_monthly = px.line(
                monthly,
                x="month_name",
                y="val",
                color="year",
                markers=True,
                category_orders={"month_name": [MONTH_NAMES[m] for m in range(1, 13)]},
                labels={"month_name": "Mês", "val": seas_label, "year": "Ano"},
                title=f"Perfil Sazonal Mensal por Ano — {seas_label}",
            )
            fig_monthly.update_layout(height=390, hovermode="x unified")
            st.plotly_chart(fig_monthly, width="stretch")

        corr_vars = [v for v in CLIMATE_METRIC_MAP if v in work.columns]
        if len(corr_vars) >= 2:
            corr_mat = work[corr_vars].corr(method="spearman")
            labels = [CLIMATE_METRIC_MAP[v].short_label for v in corr_vars]
            fig_corr = px.imshow(
                corr_mat.to_numpy(),
                x=labels,
                y=labels,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Matriz de Correlação Climática (Spearman)",
            )
            fig_corr.update_layout(height=360)
            st.plotly_chart(fig_corr, width="stretch")

    with col_right:
        st.markdown("#### Mapa Estático das Estações INMET")
        if {"latitude", "longitude"}.issubset(work.columns):
            if is_cumulative:
                if cum_mode.startswith("Acumulado"):
                    station_agg = work.groupby(
                        ["station_name", "latitude", "longitude"], as_index=False, observed=True
                    ).agg(val=(sel_var, "sum"))
                    map_title = f"Estações INMET — Acumulado no Período ({spec.unit})"
                    cbar_lbl = f"Total Acumulado ({spec.unit})"
                else:
                    st_yr_geo = work.groupby(
                        ["station_name", "latitude", "longitude", "year"], as_index=False, observed=True
                    ).agg(yr_sum=(sel_var, "sum"))
                    station_agg = st_yr_geo.groupby(
                        ["station_name", "latitude", "longitude"], as_index=False, observed=True
                    ).agg(val=("yr_sum", "mean"))
                    map_title = f"Estações INMET — Acumulado Anual Médio ({spec.unit}/ano)"
                    cbar_lbl = f"{spec.short_label} ({spec.unit}/ano)"
            else:
                station_agg = work.groupby(
                    ["station_name", "latitude", "longitude"], as_index=False, observed=True
                ).agg(val=(sel_var, "mean"))
                map_title = f"Estações INMET — {spec.label}"
                cbar_lbl = spec.label

            png_bytes = render_static_br_map(
                station_agg,
                lat_col="latitude",
                lon_col="longitude",
                val_col="val",
                cmap=spec.colorscale,
                clip_quantiles=True,
                title=map_title,
                cbar_label=cbar_lbl,
            )
            st.image(png_bytes, width="stretch")
        else:
            st.info("Coordenadas das estações indisponíveis para gerar o mapa estático.")

        if "uf" in work.columns and work["uf"].nunique() > 1:
            top_ufs = work["uf"].value_counts().head(12).index.tolist()
            box_df = work[work["uf"].isin(top_ufs)].dropna(subset=[sel_var])
            if not box_df.empty:
                fig_box = px.box(
                    box_df,
                    x="uf",
                    y=sel_var,
                    labels={"uf": "UF", sel_var: spec.label},
                    title=f"Distribuição por UF — {spec.short_label}",
                )
                fig_box.update_layout(height=340)
                st.plotly_chart(fig_box, width="stretch")

    with st.expander("Ver registros meteorológicos e exportar CSV"):
        st.dataframe(work.head(500), width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados INMET filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name="meteorologia_inmet_filtrado.csv",
            mime="text/csv",
        )
