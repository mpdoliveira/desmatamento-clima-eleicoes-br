from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ALIGNMENT_LABELS = {
    "far_left": "Extrema-Esquerda",
    "left": "Esquerda",
    "center_left": "Centro-Esquerda",
    "center": "Centro",
    "center_right": "Centro-Direita",
    "right": "Direita",
    "far_right": "Extrema-Direita",
    "other": "Outros / Não Classificado",
}

ALIGNMENT_ORDER = [
    "Extrema-Esquerda",
    "Esquerda",
    "Centro-Esquerda",
    "Centro",
    "Centro-Direita",
    "Direita",
    "Extrema-Direita",
    "Outros / Não Classificado",
]

ALIGNMENT_COLORS = {
    "Extrema-Esquerda": "#7f0000",
    "Esquerda": "#d73027",
    "Centro-Esquerda": "#fc8d59",
    "Centro": "#fee08b",
    "Centro-Direita": "#91bfdb",
    "Direita": "#4575b4",
    "Extrema-Direita": "#313695",
    "Outros / Não Classificado": "#9e9e9e",
}

MONTH_NAMES = {
    1: "Jan", 2: "Fev", 3: "Mar", 4: "Abr",
    5: "Mai", 6: "Jun", 7: "Jul", 8: "Ago",
    9: "Set", 10: "Out", 11: "Nov", 12: "Dez",
}

CLIMATE_VARS = {
    "temp_c": ("Temperatura (°C)", "Anomalia Térmica (Z-score σ)"),
    "precip_mm": ("Precipitação (mm)", "Anomalia Pluviométrica (Z-score σ)"),
    "humidity_pct": ("Umidade Relativa (%)", "Anomalia de Umidade (Z-score σ)"),
    "radiation_kj_m2": ("Radiação Global (kJ/m²)", "Anomalia de Radiação (Z-score σ)"),
}

PRESIDENTIAL_ELECTION_YEARS = {2002, 2006, 2010, 2014, 2018, 2022}


@st.cache_data(show_spinner=False)
def _prepare_combined_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Pre-computa painel anual (foco principal) e metricas mensais (ciclo eleitoral)
    monthly = df.copy()
    monthly["mayor_align_label"] = (
        monthly["mayor_alignment"].astype(str).fillna("other").map(ALIGNMENT_LABELS).fillna("Outros / Não Classificado")
    )
    monthly["pres_align_label"] = (
        monthly["president_alignment"].astype(str).fillna("other").map(ALIGNMENT_LABELS).fillna("Outros / Não Classificado")
    )

    if "president_mandate_year" not in monthly.columns and "year" in monthly.columns:
        monthly["president_mandate_year"] = ((monthly["year"].astype(int) - 2003) % 4) + 1

    # Anomalias climaticas mensais (Z-score padronizado vs. climatologia local do municipio/mes)
    clim_group_keys = ["ibge_municipality_code", "month"] if "month" in monthly.columns else ["ibge_municipality_code"]
    for col in CLIMATE_VARS:
        if col in monthly.columns:
            grp = monthly.groupby(clim_group_keys)[col]
            m_mean = grp.transform("mean")
            m_std = grp.transform("std").replace(0, np.nan)
            monthly[f"{col}_zscore"] = ((monthly[col] - m_mean) / m_std).fillna(0.0)

    # Agregacao Anual Acumulada por Municipio (foco principal)
    group_cols = [
        c
        for c in [
            "ibge_municipality_code",
            "municipality_name",
            "uf",
            "biomes",
            "area_mun_km2",
            "year",
            "mayor_election_year",
            "mayor_party_acronym",
            "mayor_align_label",
            "mayor_alignment_score",
            "mayor_mandate_year",
            "president_name",
            "president_party_acronym",
            "pres_align_label",
            "president_alignment_score",
            "president_mandate_year",
        ]
        if c in monthly.columns
    ]

    agg_dict: dict[str, tuple[str, str]] = {
        "deforestation_area_km2": ("deforestation_area_km2", "sum"),
    }
    if "alert_count" in monthly.columns:
        agg_dict["alert_count"] = ("alert_count", "sum")
    if "temp_c" in monthly.columns:
        agg_dict["temp_c"] = ("temp_c", "mean")
    if "humidity_pct" in monthly.columns:
        agg_dict["humidity_pct"] = ("humidity_pct", "mean")
    if "precip_mm" in monthly.columns:
        agg_dict["precip_mm"] = ("precip_mm", "sum")
    if "radiation_kj_m2" in monthly.columns:
        agg_dict["radiation_kj_m2"] = ("radiation_kj_m2", "sum")
    if "station_distance_km" in monthly.columns:
        agg_dict["station_distance_km"] = ("station_distance_km", "mean")

    annual = monthly.groupby(group_cols, as_index=False, dropna=False, observed=True).agg(**agg_dict)

    if "area_mun_km2" in annual.columns:
        safe_area = annual["area_mun_km2"].replace(0, np.nan)
        annual["deforestation_pct"] = (
            ((annual["deforestation_area_km2"] / safe_area) * 100.0)
            .clip(lower=0.0, upper=100.0)
            .fillna(0.0)
        )
    elif "deforestation_pct" not in annual.columns:
        annual["deforestation_pct"] = annual["deforestation_area_km2"]

    mun_hist = annual.groupby("ibge_municipality_code")["deforestation_area_km2"].transform("mean")
    annual["deforestation_rel_hist"] = (
        annual["deforestation_area_km2"] / mun_hist.replace(0, np.nan)
    ).fillna(0.0)

    # Anomalias climaticas anuais padronizadas (Z-score vs. historico municipal)
    for col in CLIMATE_VARS:
        if col in annual.columns:
            grp = annual.groupby("ibge_municipality_code")[col]
            a_mean = grp.transform("mean")
            a_std = grp.transform("std").replace(0, np.nan)
            annual[f"{col}_zscore"] = ((annual[col] - a_mean) / a_std).fillna(0.0)

    return annual, monthly


def render_combined_tab(df: pd.DataFrame, geojson: dict, pol_scope: str) -> None:
    is_mayor = pol_scope.startswith("Prefeito")
    entity_noun = "Prefeito" if is_mayor else "Presidente"
    align_col = "mayor_align_label" if is_mayor else "pres_align_label"
    score_col = "mayor_alignment_score" if is_mayor else "president_alignment_score"
    party_col = "mayor_party_acronym" if is_mayor else "president_party_acronym"
    mandate_col = "mayor_mandate_year" if is_mayor else "president_mandate_year"

    st.subheader(f"Análise Integrada ({entity_noun}): Clima, Urnas e Desmatamento")

    if df is None or df.empty:
        st.warning("Nenhum dado disponível para os filtros globais selecionados.")
        return

    annual_df, monthly_df = _prepare_combined_tables(df)

    # Filtros locais rapidos (especificos da analise integrada)
    c1, c2, c3 = st.columns([3, 2, 2])
    with c1:
        spec_opts = [a for a in ALIGNMENT_ORDER if a in set(annual_df[align_col])]
        sel_spec = st.multiselect(
            f"Espectro Ideológico ({entity_noun})",
            spec_opts,
            default=spec_opts,
            key=f"comb_spec_{entity_noun}",
        )
    with c2:
        mandate_opts = (
            sorted(annual_df[mandate_col].dropna().unique().astype(int).tolist())
            if mandate_col in annual_df.columns
            else []
        )
        sel_mandate = st.multiselect(
            f"Ano do Mandato — {entity_noun} (1º ao 4º)",
            mandate_opts,
            default=mandate_opts,
            key=f"comb_mandate_{entity_noun}",
        )
    with c3:
        max_dist = (
            float(annual_df["station_distance_km"].max())
            if "station_distance_km" in annual_df.columns and annual_df["station_distance_km"].notna().any()
            else 500.0
        )
        dist_limit = st.slider(
            "Distância máx. estação INMET (km)",
            min_value=10.0,
            max_value=max(50.0, round(max_dist, 0)),
            value=max(50.0, round(max_dist, 0)),
            key="comb_dist",
        )

    if sel_spec:
        annual_df = annual_df[annual_df[align_col].isin(sel_spec)]
        monthly_df = monthly_df[monthly_df[align_col].isin(sel_spec)]
    if sel_mandate and mandate_col in annual_df.columns:
        annual_df = annual_df[annual_df[mandate_col].isin(sel_mandate)]
        monthly_df = monthly_df[monthly_df[mandate_col].isin(sel_mandate)]
    if "station_distance_km" in annual_df.columns:
        annual_df = annual_df[
            annual_df["station_distance_km"].isna() | (annual_df["station_distance_km"] <= dist_limit)
        ]
        monthly_df = monthly_df[
            monthly_df["station_distance_km"].isna() | (monthly_df["station_distance_km"] <= dist_limit)
        ]

    if annual_df.empty:
        st.info("Nenhum registro corresponde aos filtros aplicados.")
        return

    # KPIs principais (Foco Anual)
    dominant_align = annual_df[align_col].mode().iloc[0] if not annual_df[align_col].empty else "N/A"
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Desmatamento Acumulado", f"{annual_df['deforestation_area_km2'].sum():,.1f} km²")
    k2.metric("Taxa Anual Média", f"{annual_df['deforestation_pct'].mean():.4f} %")
    k3.metric("Anomalia Temp. Média", f"{annual_df.get('temp_c_zscore', pd.Series([0.0])).mean():+.2f} σ")
    k4.metric("Anomalia Chuva Média", f"{annual_df.get('precip_mm_zscore', pd.Series([0.0])).mean():+.2f} σ")
    k5.metric(f"Espectro Predominante ({entity_noun})", dominant_align)

    st.divider()

    # 1. Mapa Dinamico Municipal Integrado
    st.markdown(f"### 1. Mapa Dinâmico Municipal ({entity_noun}, Clima e Desmatamento)")
    map_c1, map_c2 = st.columns([3, 1])
    with map_c1:
        layer_choice = st.radio(
            "Indicador exibido no mapa:",
            options=[
                "Taxa de Desmatamento (% área municipal)",
                "Área Desmatada Acumulada (km²)",
                "Anomalia Térmica (Z-score σ)",
                "Anomalia Pluviométrica (Z-score σ)",
                f"Alinhamento Ideológico — {entity_noun}",
            ],
            horizontal=True,
            key="comb_map_layer",
        )
    with map_c2:
        only_deforested = st.checkbox(
            "Ocultar municípios sem desmatamento",
            value=False,
            key="comb_only_defor",
        )

    agg_spec: dict[str, tuple[str, str]] = {
        "deforestation_area_km2": ("deforestation_area_km2", "sum"),
        "temp_c_zscore": ("temp_c_zscore", "mean"),
        "precip_mm_zscore": ("precip_mm_zscore", "mean"),
        "active_score": (score_col, "mean"),
        "active_align": (align_col, lambda s: s.mode().iloc[0] if not s.empty else "Outros"),
        "active_party": (party_col, lambda s: s.astype(str).mode().iloc[0] if not s.empty else "N/A"),
    }
    group_map_cols = ["ibge_municipality_code", "municipality_name", "uf", "biomes"]
    if "area_mun_km2" in annual_df.columns:
        group_map_cols.append("area_mun_km2")

    muni_agg = annual_df.groupby(group_map_cols, as_index=False, observed=True).agg(**agg_spec)
    if "area_mun_km2" in muni_agg.columns:
        muni_agg["deforestation_pct_period"] = (
            ((muni_agg["deforestation_area_km2"] / muni_agg["area_mun_km2"].replace(0, np.nan)) * 100.0)
            .clip(lower=0.0, upper=100.0)
            .fillna(0.0)
        )
    else:
        muni_agg["deforestation_pct_period"] = muni_agg["deforestation_area_km2"]

    if only_deforested:
        muni_agg = muni_agg[muni_agg["deforestation_area_km2"] > 0].copy()

    muni_agg["deforestation_pct_log"] = np.log1p(muni_agg["deforestation_pct_period"] * 100.0)
    muni_agg["deforestation_area_log"] = np.log1p(muni_agg["deforestation_area_km2"])

    layer_cfg = {
        "Taxa de Desmatamento (% área municipal)": ("deforestation_pct_log", "YlOrRd", "Escala Log (%)", "log_p98"),
        "Área Desmatada Acumulada (km²)": ("deforestation_area_log", "YlOrRd", "Escala Log (km²)", "log_p98"),
        "Anomalia Térmica (Z-score σ)": ("temp_c_zscore", "RdBu_r", "Z-score Temp (σ)", "symmetric"),
        "Anomalia Pluviométrica (Z-score σ)": ("precip_mm_zscore", "BrBG", "Z-score Chuva (σ)", "symmetric"),
        f"Alinhamento Ideológico — {entity_noun}": ("active_score", "RdBu_r", "Score (0–10)", "none"),
    }
    col_z, scale_z, label_z, scale_mode = layer_cfg[layer_choice]

    range_color = None
    if not muni_agg.empty:
        if scale_mode == "log_p98":
            nz = muni_agg.loc[muni_agg[col_z] > 0, col_z]
            if not nz.empty:
                range_color = [0.0, float(np.percentile(nz, 98))]
        elif scale_mode == "symmetric":
            bound = max(float(np.nanpercentile(np.abs(muni_agg[col_z]), 95)), 0.5)
            range_color = [-bound, bound]

    if geojson.get("features") and not muni_agg.empty:
        fig_map = px.choropleth_map(
            muni_agg,
            geojson=geojson,
            locations="ibge_municipality_code",
            featureidkey="properties.ibge_municipality_code",
            color=col_z,
            color_continuous_scale=scale_z,
            range_color=range_color,
            map_style="carto-positron",
            zoom=3.6,
            center={"lat": -12.5, "lon": -53.0},
            opacity=0.80,
            hover_name="municipality_name",
            hover_data={
                "uf": True,
                "biomes": True,
                "deforestation_area_km2": ":.2f",
                "deforestation_pct_period": ":.4f",
                "temp_c_zscore": ":+.2f",
                "precip_mm_zscore": ":+.2f",
                "active_party": True,
                "active_align": True,
                "ibge_municipality_code": False,
                "deforestation_pct_log": False,
                "deforestation_area_log": False,
            },
            labels={
                col_z: label_z,
                "deforestation_area_km2": "Área Desmatada (km²)",
                "deforestation_pct_period": "% Área Municipal",
                "temp_c_zscore": "Anomalia Temp (σ)",
                "precip_mm_zscore": "Anomalia Chuva (σ)",
                "active_party": f"Partido ({entity_noun})",
                "active_align": f"Espectro ({entity_noun})",
            },
        )
        fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=480)
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Sem geometria municipal ou dados disponíveis para renderizar o mapa dinâmico.")

    st.divider()

    # 2. Regua Climatica vs. Desmatamento (Literatura: Z-score Padronizado OMM/IPCC)
    st.markdown(f"### 2. Régua Climática vs. Desmatamento por Espectro ({entity_noun})")
    st.caption(
        "Metodologia: Anomalia Climática Padronizada (Z-score σ em relação à normal histórica local, padrão OMM/IPCC). "
        "O clima atua como régua ambiental para comparar o desmatamento sob condições climáticas equivalentes."
    )

    avail_clim = [k for k in CLIMATE_VARS if f"{k}_zscore" in annual_df.columns]
    if avail_clim:
        r_col1, r_col2 = st.columns([2, 2])
        with r_col1:
            sel_clim = st.selectbox(
                "Variável da Régua Climática:",
                options=avail_clim,
                format_func=lambda k: CLIMATE_VARS[k][0],
                key="comb_ruler_var",
            )
        with r_col2:
            defor_metric_choice = st.radio(
                "Indicador de Desmatamento:",
                options=["Taxa Territorial (% área mun.)", "Índice Relativo Histórico (1.0 = média local)"],
                horizontal=True,
                key="comb_ruler_defor_metric",
            )

        y_defor_col = "deforestation_pct" if defor_metric_choice.startswith("Taxa") else "deforestation_rel_hist"
        y_defor_label = "Taxa Anual (% área mun.)" if y_defor_col == "deforestation_pct" else "Índice Relativo (1.0 = normal)"

        z_col = f"{sel_clim}_zscore"
        ruler_df = annual_df.dropna(subset=[z_col, y_defor_col]).copy()

        ruler_df["regime_climatico"] = pd.cut(
            ruler_df[z_col],
            bins=[-np.inf, -0.75, 0.75, np.inf],
            labels=[
                "Abaixo da Normal (< -0.75 σ)",
                "Normal Climatológico (-0.75 a +0.75 σ)",
                "Acima da Normal (> +0.75 σ)",
            ],
        )

        col_ruler_left, col_ruler_right = st.columns(2)

        with col_ruler_left:
            regime_summary = (
                ruler_df.groupby(["regime_climatico", align_col], as_index=False, observed=True)
                .agg(
                    mean_defor=(y_defor_col, "mean"),
                    obs=("ibge_municipality_code", "count"),
                )
            )
            fig_regime = px.bar(
                regime_summary,
                x="regime_climatico",
                y="mean_defor",
                color=align_col,
                barmode="group",
                color_discrete_map=ALIGNMENT_COLORS,
                category_orders={align_col: ALIGNMENT_ORDER},
                hover_data={"obs": True},
                labels={
                    "regime_climatico": f"Regime na Régua ({CLIMATE_VARS[sel_clim][0]})",
                    "mean_defor": y_defor_label,
                    align_col: entity_noun,
                    "obs": "Municípios-Ano",
                },
                title="Desmatamento por Espectro dentro de cada Regime Climático",
            )
            fig_regime.update_layout(height=420, legend_title_text=entity_noun)
            st.plotly_chart(fig_regime, use_container_width=True)

        with col_ruler_right:
            ruler_df["z_bin"] = (ruler_df[z_col].clip(-2.5, 2.5) * 2).round() / 2
            curve_df = (
                ruler_df.groupby(["z_bin", align_col], as_index=False, observed=True)
                .agg(mean_defor=(y_defor_col, "mean"), n=("ibge_municipality_code", "count"))
            )
            curve_df = curve_df[curve_df["n"] >= 5]
            fig_curve = px.line(
                curve_df,
                x="z_bin",
                y="mean_defor",
                color=align_col,
                markers=True,
                color_discrete_map=ALIGNMENT_COLORS,
                category_orders={align_col: ALIGNMENT_ORDER},
                labels={
                    "z_bin": f"Régua Climática: {CLIMATE_VARS[sel_clim][1]}",
                    "mean_defor": y_defor_label,
                    align_col: entity_noun,
                },
                title="Resposta do Desmatamento ao Longo da Régua Climática (σ)",
            )
            fig_curve.add_vline(x=0, line_dash="dash", line_color="gray", annotation_text="Normal (0σ)")
            fig_curve.update_layout(height=420, legend_title_text=entity_noun)
            st.plotly_chart(fig_curve, use_container_width=True)

    st.divider()

    # 3. Ciclo Eleitoral Anual + Sazonalidade Intra-anual em Anos de Eleicao
    st.markdown(f"### 3. Ciclo do Mandato e Dinâmica Pré/Pós-Eleição ({entity_noun})")
    cyc_left, cyc_right = st.columns(2)

    with cyc_left:
        if mandate_col in annual_df.columns:
            by_mandate = (
                annual_df.dropna(subset=[mandate_col])
                .groupby([mandate_col, align_col], as_index=False, observed=True)
                .agg(mean_pct=("deforestation_pct", "mean"))
            )
            by_mandate["mandate_str"] = by_mandate[mandate_col].astype(int).astype(str) + "º Ano"
            fig_mandate = px.line(
                by_mandate,
                x="mandate_str",
                y="mean_pct",
                color=align_col,
                markers=True,
                color_discrete_map=ALIGNMENT_COLORS,
                category_orders={align_col: ALIGNMENT_ORDER},
                labels={
                    "mandate_str": f"Ano do Mandato ({entity_noun})",
                    "mean_pct": "Taxa Anual (% área mun.)",
                    align_col: entity_noun,
                },
                title=f"Ciclo de 4 Anos do Mandato ({entity_noun})",
            )
            fig_mandate.update_layout(height=420)
            st.plotly_chart(fig_mandate, use_container_width=True)

    with cyc_right:
        if "month" in monthly_df.columns and "year" in monthly_df.columns:
            if is_mayor:
                elec_years = set(
                    monthly_df["mayor_election_year"].dropna().astype(int).unique()
                ) if "mayor_election_year" in monthly_df.columns else {2004, 2008, 2012, 2016, 2020, 2024}
            else:
                elec_years = PRESIDENTIAL_ELECTION_YEARS

            elec_months = monthly_df[monthly_df["year"].astype(int).isin(elec_years)].copy()

            if not elec_months.empty:
                m_agg = (
                    elec_months.groupby(["month", align_col], as_index=False, observed=True)
                    .agg(mean_km2=("deforestation_area_km2", "mean"))
                    .sort_values("month")
                )
                m_agg["month_name"] = m_agg["month"].astype(int).map(MONTH_NAMES)

                fig_elec_season = px.line(
                    m_agg,
                    x="month_name",
                    y="mean_km2",
                    color=align_col,
                    markers=True,
                    color_discrete_map=ALIGNMENT_COLORS,
                    category_orders={
                        align_col: ALIGNMENT_ORDER,
                        "month_name": [MONTH_NAMES[m] for m in range(1, 13)],
                    },
                    labels={
                        "month_name": "Mês do Ano Eleitoral",
                        "mean_km2": "Desmatamento Médio Mensal (km²)",
                        align_col: entity_noun,
                    },
                    title=f"Sazonalidade em Anos de Eleição ({entity_noun}): Pré vs. Pós-Urnas",
                )
                fig_elec_season.add_vrect(
                    x0="Ago", x1="Set", fillcolor="#fff3cd", opacity=0.35, line_width=0,
                    annotation_text="Pré-Eleição", annotation_position="top left",
                )
                fig_elec_season.add_vrect(
                    x0="Out", x1="Dez", fillcolor="#f8d7da", opacity=0.30, line_width=0,
                    annotation_text="Eleição / Pós", annotation_position="top right",
                )
                fig_elec_season.update_layout(height=420)
                st.plotly_chart(fig_elec_season, use_container_width=True)
            else:
                st.info("O intervalo de anos selecionado não contém anos eleitorais para esta esfera.")

    with st.expander("Consultar dados agregados e exportar CSV"):
        preview = annual_df.head(500)
        st.dataframe(preview, use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Baixar painel anual filtrado (CSV)",
            data=annual_df.to_csv(index=False).encode("utf-8"),
            file_name=f"analise_integrada_{entity_noun.lower()}.csv",
            mime="text/csv",
        )
