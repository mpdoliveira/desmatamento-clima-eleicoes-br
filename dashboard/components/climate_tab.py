from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map

CLIMATE_LABELS = {
    "temp_c": ("Temperatura Média (°C)", "RdYlBu_r"),
    "humidity_pct": ("Umidade Relativa Média (%)", "YlGnBu"),
    "precip_mm": ("Precipitação Acumulada (mm)", "Blues"),
    "radiation_kj_m2": ("Radiação Global (kJ/m²)", "OrRd"),
}


def render_climate_tab(df: pd.DataFrame) -> None:
    st.subheader("Rede Meteorológica e Perfil Climático (INMET)")

    if df is None or df.empty:
        st.warning("Nenhum dado meteorológico disponível em `inmet.parquet` para os filtros globais.")
        return

    work = df.copy()

    f1, f2 = st.columns([2, 2])
    with f1:
        avail_vars = [v for v in CLIMATE_LABELS if v in work.columns]
        sel_var = st.selectbox(
            "Variável Meteorológica Principal:",
            options=avail_vars,
            format_func=lambda k: CLIMATE_LABELS[k][0],
            key="inmet_var_select",
        )
    with f2:
        stations = (
            sorted(work["station_name"].dropna().unique().tolist())
            if "station_name" in work.columns
            else []
        )
        sel_stations = st.multiselect(
            "Filtrar Estações Específicas (opcional):",
            options=stations,
            default=[],
            key="inmet_station_filter",
        )

    if sel_stations:
        work = work[work["station_name"].isin(sel_stations)]

    if work.empty:
        st.info("Nenhum dado encontrado para as estações selecionadas.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Estações Ativas", f"{work['station_name'].nunique():,}".replace(",", "."))
    k2.metric("Temp. Média", f"{work['temp_c'].mean():.1f} °C" if "temp_c" in work.columns else "N/A")
    k3.metric("Umidade Média", f"{work['humidity_pct'].mean():.1f} %" if "humidity_pct" in work.columns else "N/A")
    k4.metric("Precipitação Média/Mês", f"{work['precip_mm'].mean():.1f} mm" if "precip_mm" in work.columns else "N/A")

    st.divider()

    if "year" in work.columns and sel_var:
        annual = (
            work.groupby("year", as_index=False)
            .agg(val=(sel_var, "mean"))
            .sort_values("year")
        )

        fig_annual = px.line(
            annual,
            x="year",
            y="val",
            markers=True,
            text="val",
            labels={
                "year": "Ano",
                "val": CLIMATE_LABELS[sel_var][0],
            },
            title=f"Evolução Anual — {CLIMATE_LABELS[sel_var][0]}",
        )

        fig_annual.update_traces(
            texttemplate="%{text:.2f}",
            textposition="top center",
        )

        fig_annual.update_xaxes(
            tickmode="linear",
            dtick=1,
        )

        fig_annual.update_layout(
            height=400,
            xaxis_title="Ano",
            yaxis_title=CLIMATE_LABELS[sel_var][0],
            hovermode="x unified",
        )

        st.plotly_chart(fig_annual, use_container_width=True)

    col_left, col_right = st.columns([3, 2])

    with col_left:
        if "month" in work.columns and sel_var:
            seasonal = (
                work.groupby("month", as_index=False)
                .agg(val=(sel_var, "mean"))
                .sort_values("month")
            )
            fig_season = px.line(
                seasonal,
                x="month",
                y="val",
                markers=True,
                labels={"month": "Mês", "val": CLIMATE_LABELS[sel_var][0]},
                title=f"Perfil Sazonal Mensal — {CLIMATE_LABELS[sel_var][0]}",
            )
            fig_season.update_xaxes(dtick=1)
            fig_season.update_layout(height=380)
            st.plotly_chart(fig_season, use_container_width=True)

        corr_vars = [v for v in CLIMATE_LABELS if v in work.columns]
        if len(corr_vars) >= 2:
            corr_mat = work[corr_vars].corr()
            labels = [CLIMATE_LABELS[v][0] for v in corr_vars]
            fig_corr = px.imshow(
                corr_mat,
                x=labels,
                y=labels,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Matriz de Correlação entre Variáveis Meteorológicas",
            )
            fig_corr.update_layout(height=360)
            st.plotly_chart(fig_corr, use_container_width=True)

    with col_right:
        st.markdown("#### Mapa Estático das Estações INMET")
        if {"latitude", "longitude"}.issubset(work.columns) and sel_var:
            station_agg = (
                work.groupby(["station_name", "latitude", "longitude"], as_index=False)
                .agg(val=(sel_var, "mean"))
            )
            png_bytes = render_static_br_map(
                station_agg,
                lat_col="latitude",
                lon_col="longitude",
                val_col="val",
                cmap=CLIMATE_LABELS[sel_var][1],
                title=f"Estações INMET — {CLIMATE_LABELS[sel_var][0]}",
                cbar_label=CLIMATE_LABELS[sel_var][0],
            )
            st.image(png_bytes, use_container_width=True)
        else:
            st.info("Coordenadas das estações indisponíveis para gerar o mapa estático.")

        # Comparação mensal entre os anos selecionados
    if {"year", "month"}.issubset(work.columns) and sel_var:
        monthly = (
            work.groupby(["year", "month"], as_index=False)
            .agg(val=(sel_var, "mean"))
            .sort_values(["year", "month"])
        )

        fig_monthly = px.line(
            monthly,
            x="month",
            y="val",
            color="year",
            markers=True,
            labels={
                "month": "Mês",
                "val": CLIMATE_LABELS[sel_var][0],
                "year": "Ano",
            },
            title=f"Comparação Mensal entre Anos — {CLIMATE_LABELS[sel_var][0]}",
        )

        fig_monthly.update_xaxes(
            tickmode="array",
            tickvals=list(range(1, 13)),
            ticktext=[
                "Jan", "Fev", "Mar", "Abr", "Mai", "Jun",
                "Jul", "Ago", "Set", "Out", "Nov", "Dez",
            ],
        )

        fig_monthly.update_layout(
            height=450,
            xaxis_title="Mês",
            yaxis_title=CLIMATE_LABELS[sel_var][0],
            hovermode="x unified",
            legend_title="Ano",
        )

        st.plotly_chart(fig_monthly, use_container_width=True)
    
    with st.expander("Ver registros meteorológicos e exportar CSV"):
        st.dataframe(work.head(500), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados INMET filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name="meteorologia_inmet_filtrado.csv",
            mime="text/csv",
        )