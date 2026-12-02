from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.combined_analytics import (
    ALIGN_STATUS_COLORS,
    ELECTION_TYPE_COLORS,
    ELECTION_TYPE_ORDER,
    compute_q1_election_analysis,
    compute_q2_presidential_analysis,
    compute_q3_alignment_analysis,
    prepare_combined_tables,
)
from dashboard.models import ALIGNMENT_COLORS, ALIGNMENT_ORDER, MONTH_NAMES, THERMO_HYDRIC_ORDER

METRIC_OPTIONS: dict[str, tuple[str, str]] = {
    "Área Desmatada Média (km²/mun-mês)": ("deforestation_area_km2", "km²"),
    "Taxa Territorial (% área mun.)": ("deforestation_pct_clean", "%"),
    "Alertas DETER (alertas/mun-mês)": ("alert_count", "alertas"),
}

CORR_LABELS: dict[str, str] = {
    "deforestation_area_km2": "Área Desmatada (km²)",
    "deforestation_pct_clean": "Taxa Territorial (%)",
    "alert_count": "Nº de Alertas",
    "temp_c": "Temperatura (°C)",
    "humidity_pct": "Umidade Relativa (%)",
    "precip_mm": "Precipitação (mm)",
    "radiation_kj_m2": "Radiação Global (kJ/m²)",
    "temp_c_zscore": "Anomalia Temp (σ)",
    "humidity_pct_zscore": "Anomalia Umidade (σ)",
    "mayor_alignment_score": "Score Prefeito",
    "president_alignment_score": "Score Presidente",
}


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

    annual_df, monthly_df = prepare_combined_tables(df)

    c1, c2, c3, c4 = st.columns([2.2, 1.8, 1.8, 1.8])
    with c1:
        spec_opts = [a for a in ALIGNMENT_ORDER if a in set(annual_df[align_col].astype(str))]
        sel_spec = st.multiselect(
            f"Espectro Ideológico ({entity_noun}):",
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
            f"Ano do Mandato ({entity_noun}):",
            mandate_opts,
            default=mandate_opts,
            key=f"comb_mandate_{entity_noun}",
        )
    with c3:
        max_dist = (
            float(annual_df["station_distance_km"].max())
            if "station_distance_km" in annual_df.columns and annual_df["station_distance_km"].notna().any()
            else 400.0
        )
        dist_limit = st.slider(
            "Raio máx. estação INMET (km):",
            min_value=10.0,
            max_value=max(50.0, round(max_dist, 0)),
            value=max(50.0, round(max_dist, 0)),
            key="comb_dist",
        )
    with c4:
        sel_metric_label = st.selectbox(
            "Métrica de Desmatamento (Análises Q1–Q3):",
            options=list(METRIC_OPTIONS.keys()),
            index=0,
            key="comb_q_metric",
        )

    complete_only = st.checkbox(
        "Restringir a anos completos com cobertura simultânea Amazônia + Cerrado (2018–2025)",
        value=False,
        key="comb_complete_years",
        help="2016–2017 não possuem cobertura DETER completa do Cerrado e 2026 vai até novembro.",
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
    if complete_only and "year" in annual_df.columns:
        annual_df = annual_df[(annual_df["year"] >= 2018) & (annual_df["year"] <= 2025)]
        monthly_df = monthly_df[(monthly_df["year"] >= 2018) & (monthly_df["year"] <= 2025)]

    if annual_df.empty or monthly_df.empty:
        st.info("Nenhum registro corresponde aos filtros aplicados.")
        return

    metric_col, metric_unit = METRIC_OPTIONS[sel_metric_label]

    total_km2 = float(annual_df["deforestation_area_km2"].sum())
    total_alerts = int(annual_df["alert_count"].sum()) if "alert_count" in annual_df.columns else 0
    valid_mun = annual_df[annual_df["area_mun_km2"] >= 5.0] if "area_mun_km2" in annual_df.columns else annual_df
    weighted_pct = (
        float(valid_mun["deforestation_area_km2"].sum() / valid_mun["area_mun_km2"].sum() * 100.0)
        if not valid_mun.empty and valid_mun["area_mun_km2"].sum() > 0
        else 0.0
    )
    temp_mean = float(monthly_df["temp_c"].mean()) if "temp_c" in monthly_df.columns else np.nan
    hum_mean = float(monthly_df["humidity_pct"].mean()) if "humidity_pct" in monthly_df.columns else np.nan
    bloc_align_pct = float((monthly_df["align_bloc_status"] == "Alinhado").mean() * 100.0)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Desmatamento Acumulado", f"{total_km2:,.1f} km²")
    k2.metric("Alertas DETER", f"{total_alerts:,}".replace(",", "."))
    k3.metric("Taxa Territorial Ponderada", f"{weighted_pct:.3f} %")
    k4.metric(
        "Clima Médio (Temp / Umidade)",
        f"{temp_mean:.1f}°C | {hum_mean:.0f}%" if pd.notna(temp_mean) and pd.notna(hum_mean) else "N/A",
    )
    k5.metric("Alinhamento Bloco (Pref. × Pres.)", f"{bloc_align_pct:.1f}%")

    st.divider()
    _render_interactive_map(annual_df, geojson, entity_noun, align_col, score_col, party_col)

    st.divider()
    _render_question_1(monthly_df, metric_col, sel_metric_label, metric_unit)

    st.divider()
    _render_question_2(monthly_df, metric_col, sel_metric_label, metric_unit)

    st.divider()
    _render_question_3(monthly_df, metric_col, sel_metric_label, metric_unit)

    st.divider()
    _render_correlation_matrix(annual_df)

    with st.expander("Consultar dados anuais agregados e exportar CSV"):
        st.dataframe(annual_df.head(500), width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Baixar painel anual filtrado (CSV)",
            data=annual_df.to_csv(index=False).encode("utf-8"),
            file_name=f"analise_integrada_{entity_noun.lower()}.csv",
            mime="text/csv",
        )


def _render_interactive_map(
    annual_df: pd.DataFrame,
    geojson: dict,
    entity_noun: str,
    align_col: str,
    score_col: str,
    party_col: str,
) -> None:
    st.markdown(f"### 1. Mapa Dinâmico Municipal ({entity_noun}, Clima e Desmatamento)")
    m1, m2 = st.columns([3, 1])
    with m1:
        layer_choice = st.radio(
            "Camada exibida:",
            options=[
                "Área Desmatada Acumulada (km²)",
                "Taxa Territorial (% área municipal)",
                "Anomalia de Temperatura (Z-score σ)",
                "Anomalia de Umidade Relativa (Z-score σ)",
                f"Alinhamento Ideológico — {entity_noun}",
            ],
            horizontal=True,
            key="comb_map_layer",
        )
    with m2:
        only_deforested = st.checkbox(
            "Ocultar municípios sem desmatamento",
            value=False,
            key="comb_only_defor",
        )

    agg_spec: dict[str, tuple[str, object]] = {
        "deforestation_area_km2": ("deforestation_area_km2", "sum"),
        "alert_count": ("alert_count", "sum"),
        "temp_c_zscore": ("temp_c_zscore", "mean"),
        "humidity_pct_zscore": ("humidity_pct_zscore", "mean"),
        "active_score": (score_col, "mean"),
        "active_align": (align_col, lambda s: s.mode().iloc[0] if not s.empty else "Outros"),
        "active_party": (party_col, lambda s: s.astype(str).mode().iloc[0] if not s.empty else "N/A"),
    }
    group_cols = ["ibge_municipality_code", "municipality_name", "uf", "biomes"]
    if "area_mun_km2" in annual_df.columns:
        group_cols.append("area_mun_km2")

    muni_agg = annual_df.groupby(group_cols, as_index=False, observed=True).agg(**agg_spec)
    if "area_mun_km2" in muni_agg.columns:
        safe_area = muni_agg["area_mun_km2"].where(muni_agg["area_mun_km2"] >= 5.0)
        muni_agg["deforestation_pct_period"] = (
            ((muni_agg["deforestation_area_km2"] / safe_area) * 100.0)
            .clip(lower=0.0, upper=100.0)
            .fillna(0.0)
        )
    else:
        muni_agg["deforestation_pct_period"] = muni_agg["deforestation_area_km2"]

    if only_deforested:
        muni_agg = muni_agg[muni_agg["deforestation_area_km2"] > 0].copy()

    if muni_agg.empty or not geojson.get("features"):
        st.info("Sem geometria municipal ou dados disponíveis para renderizar o mapa dinâmico.")
        return

    muni_agg["deforestation_area_log"] = np.log1p(muni_agg["deforestation_area_km2"])
    muni_agg["deforestation_pct_log"] = np.log1p(muni_agg["deforestation_pct_period"] * 100.0)

    is_categorical = layer_choice.startswith("Alinhamento Ideológico")

    hover_data = {
        "uf": True,
        "biomes": True,
        "deforestation_area_km2": ":.2f",
        "deforestation_pct_period": ":.4f",
        "alert_count": True,
        "temp_c_zscore": ":+.2f",
        "humidity_pct_zscore": ":+.2f",
        "active_party": True,
        "active_align": True,
        "ibge_municipality_code": False,
        "deforestation_area_log": False,
        "deforestation_pct_log": False,
    }
    labels = {
        "deforestation_area_km2": "Área Desmatada (km²)",
        "deforestation_pct_period": "% Área Municipal",
        "alert_count": "Alertas DETER",
        "temp_c_zscore": "Anomalia Temp (σ)",
        "humidity_pct_zscore": "Anomalia Umidade (σ)",
        "active_party": f"Partido ({entity_noun})",
        "active_align": f"Espectro ({entity_noun})",
    }

    if is_categorical:
        fig_map = px.choropleth_map(
            muni_agg,
            geojson=geojson,
            locations="ibge_municipality_code",
            featureidkey="properties.ibge_municipality_code",
            color="active_align",
            color_discrete_map=ALIGNMENT_COLORS,
            category_orders={"active_align": ALIGNMENT_ORDER},
            map_style="carto-positron",
            zoom=3.5,
            center={"lat": -12.5, "lon": -53.0},
            opacity=0.80,
            hover_name="municipality_name",
            hover_data=hover_data,
            labels=labels,
        )
    else:
        layer_cfg = {
            "Área Desmatada Acumulada (km²)": ("deforestation_area_log", "YlOrRd", "log(1 + km²)", "log_p98"),
            "Taxa Territorial (% área municipal)": ("deforestation_pct_log", "YlOrRd", "Escala Log (%)", "log_p98"),
            "Anomalia de Temperatura (Z-score σ)": ("temp_c_zscore", "RdBu_r", "ΔTemp (σ)", "symmetric"),
            "Anomalia de Umidade Relativa (Z-score σ)": ("humidity_pct_zscore", "BrBG", "ΔUmidade (σ)", "symmetric"),
        }
        col_z, scale_z, label_z, scale_mode = layer_cfg[layer_choice]
        labels[col_z] = label_z

        range_color = None
        if scale_mode == "log_p98":
            nz = muni_agg.loc[muni_agg[col_z] > 0, col_z]
            if not nz.empty:
                range_color = [0.0, float(np.percentile(nz, 98))]
        elif scale_mode == "symmetric":
            vals = muni_agg[col_z].dropna()
            if not vals.empty:
                bound = max(float(np.percentile(np.abs(vals), 95)), 0.5)
                range_color = [-bound, bound]

        fig_map = px.choropleth_map(
            muni_agg,
            geojson=geojson,
            locations="ibge_municipality_code",
            featureidkey="properties.ibge_municipality_code",
            color=col_z,
            color_continuous_scale=scale_z,
            range_color=range_color,
            map_style="carto-positron",
            zoom=3.5,
            center={"lat": -12.5, "lon": -53.0},
            opacity=0.82,
            hover_name="municipality_name",
            hover_data=hover_data,
            labels=labels,
        )

    fig_map.update_layout(margin=dict(l=0, r=0, t=10, b=0), height=480)
    st.plotly_chart(fig_map, width="stretch")


def _render_question_1(
    monthly_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    metric_unit: str,
) -> None:
    st.markdown("### 2. Pergunta 1 — Anos Eleitorais vs. Não Eleitorais sob Controle Climático")
    st.caption(
        "Compara eleições municipais e gerais contra anos não eleitorais dentro do mesmo regime de anomalia "
        "de temperatura (ΔT) e umidade relativa (ΔUR), além da curva mensal para detectar picos pré/pós-urna. "
        "Significância avaliada via teste não paramétrico de Mann-Whitney U (* p<0,05, ** p<0,01, *** p<0,001)."
    )

    q1 = compute_q1_election_analysis(monthly_df, metric_col)
    strata_df = q1["strata"]
    adjusted_df = q1["adjusted"]
    monthly_prof = q1["monthly"]

    if strata_df.empty:
        st.info("Dados climáticos e eleitorais insuficientes no recorte para estratificação.")
        return

    if not adjusted_df.empty:
        m_cols = st.columns(len(adjusted_df))
        ref_row = adjusted_df[adjusted_df["election_type"] == "Ano Não Eleitoral"]
        ref_adj = float(ref_row["climate_adj_mean"].iloc[0]) if not ref_row.empty else np.nan
        for col_w, (_, row) in zip(m_cols, adjusted_df.iterrows()):
            delta_str = None
            if row["election_type"] != "Ano Não Eleitoral" and pd.notna(ref_adj) and ref_adj > 0:
                diff_p = (row["climate_adj_mean"] - ref_adj) / ref_adj * 100.0
                delta_str = f"{diff_p:+.1f}% ({row['significancia_ajustada']})"
            col_w.metric(
                f"{row['election_type']} (Ajust. Clima)",
                f"{row['climate_adj_mean']:.4f} {metric_unit}",
                delta=delta_str,
                delta_color="inverse",
            )

    left, right = st.columns(2)
    with left:
        fig_q1 = px.bar(
            strata_df,
            x="thermo_hydric_regime",
            y="mean",
            color="election_type",
            error_y="ci95",
            barmode="group",
            color_discrete_map=ELECTION_TYPE_COLORS,
            category_orders={
                "thermo_hydric_regime": THERMO_HYDRIC_ORDER,
                "election_type": ELECTION_TYPE_ORDER,
            },
            custom_data=["n", "significancia", "diff_pct"],
            labels={
                "thermo_hydric_regime": "Regime Climático (Anomalias Temp × Umidade)",
                "mean": f"Média ({metric_unit}) ± IC 95%",
                "election_type": "Tipo de Ano",
            },
            title="Desmatamento por Tipo de Ano dentro do Mesmo Perfil Temp × Umidade",
        )
        fig_q1.update_traces(
            hovertemplate=(
                "<b>%{fullData.name}</b><br>Regime: %{x}<br>"
                "Média: %{y:.4f}<br>n = %{customdata[0]:,}<br>"
                "Testes vs. Não Eleitoral: %{customdata[1]}<extra></extra>"
            )
        )
        fig_q1.update_layout(height=430, legend=dict(orientation="h", y=-0.25), margin=dict(b=110))
        st.plotly_chart(fig_q1, width="stretch")

    with right:
        fig_month = go.Figure()
        for etype in ELECTION_TYPE_ORDER:
            sub = monthly_prof[monthly_prof["election_type"] == etype]
            if sub.empty:
                continue
            fig_month.add_trace(
                go.Scatter(
                    name=etype,
                    x=sub["month_name"],
                    y=sub["mean"],
                    mode="lines+markers",
                    line=dict(color=ELECTION_TYPE_COLORS[etype], width=2.5),
                    error_y=dict(type="data", array=sub["ci95"].tolist(), visible=True),
                    hovertemplate=(
                        f"<b>{etype}</b><br>Mês: %{{x}}<br>"
                        f"Média: %{{y:.4f}} {metric_unit}<extra></extra>"
                    ),
                )
            )
        fig_month.add_vrect(
            x0="Ago",
            x1="Set",
            fillcolor="#fef3c7",
            opacity=0.4,
            line_width=0,
            annotation_text="Pré-Eleição",
            annotation_position="top left",
        )
        fig_month.add_vrect(
            x0="Out",
            x1="Dez",
            fillcolor="#fee2e2",
            opacity=0.35,
            line_width=0,
            annotation_text="Urna / Pós",
            annotation_position="top right",
        )
        fig_month.update_layout(
            title=f"Sazonalidade Mensal em Anos Eleitorais vs. Não Eleitorais ({metric_unit})",
            xaxis=dict(
                title="Mês",
                categoryorder="array",
                categoryarray=[MONTH_NAMES[m] for m in range(1, 13)],
            ),
            yaxis_title=f"Média Mensal ({metric_unit}) ± IC 95%",
            legend=dict(orientation="h", y=-0.25),
            height=430,
            margin=dict(b=110),
        )
        st.plotly_chart(fig_month, width="stretch")

    with st.expander("Tabela de testes estatísticos (Pergunta 1 — por regime Temp × Umidade)"):
        disp = strata_df.copy()
        disp["mean"] = disp["mean"].round(4)
        disp["median"] = disp["median"].round(4)
        disp["diff_pct"] = disp["diff_pct"].round(1)
        st.dataframe(
            disp.rename(
                columns={
                    "thermo_hydric_regime": "Regime Temp × Umidade",
                    "election_type": "Tipo de Ano",
                    "n": "Obs.",
                    "mean": f"Média ({metric_unit})",
                    "median": f"Mediana ({metric_unit})",
                    "diff_pct": "Dif. vs Não Eleitoral (%)",
                    "significancia": "Significância (Mann-Whitney)",
                }
            )[
                [
                    "Regime Temp × Umidade",
                    "Tipo de Ano",
                    "Obs.",
                    f"Média ({metric_unit})",
                    f"Mediana ({metric_unit})",
                    "Dif. vs Não Eleitoral (%)",
                    "Significância (Mann-Whitney)",
                ]
            ],
            width="stretch",
            hide_index=True,
        )


def _render_question_2(
    monthly_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    metric_unit: str,
) -> None:
    st.markdown("### 3. Pergunta 2 — Períodos Presidenciais sob Perfis Semelhantes de Temperatura e Umidade")
    st.caption(
        "Compara mandatos presidenciais dentro dos mesmos quadrantes de anomalia de temperatura e umidade "
        "relativa (pareamento térmico-hídrico) e testa significância por Kruskal-Wallis. "
        "O gráfico à direita aplica padronização direta para equalizar o perfil climático entre presidentes."
    )

    q2 = compute_q2_presidential_analysis(monthly_df, metric_col)
    strata_df = q2["strata"]
    tests_df = q2["tests"]
    summary_df = q2["summary"]

    if strata_df.empty:
        st.info("Dados insuficientes para comparar períodos presidenciais por perfil climático.")
        return

    left, right = st.columns([3, 2])
    with left:
        fig_p_str = px.bar(
            strata_df,
            x="thermo_hydric_regime",
            y="mean",
            color="president_period",
            error_y="ci95",
            barmode="group",
            category_orders={"thermo_hydric_regime": THERMO_HYDRIC_ORDER},
            custom_data=["n"],
            labels={
                "thermo_hydric_regime": "Perfil Climático Equivalente (Temp × Umidade)",
                "mean": f"Média ({metric_unit}) ± IC 95%",
                "president_period": "Período Presidencial",
            },
            title="Comparação entre Mandatos Presidenciais dentro do Mesmo Perfil Climático",
        )
        fig_p_str.update_traces(
            hovertemplate=(
                "<b>%{fullData.name}</b><br>Perfil: %{x}<br>"
                f"Média: %{{y:.4f}} {metric_unit}<br>n = %{{customdata[0]:,}}<extra></extra>"
            )
        )
        fig_p_str.update_layout(height=430, legend=dict(orientation="h", y=-0.28), margin=dict(b=120))
        st.plotly_chart(fig_p_str, width="stretch")

    with right:
        melted = summary_df.melt(
            id_vars=["president_period", "n", "temp_z_mean", "hum_z_mean"],
            value_vars=["raw_mean", "climate_adj_mean"],
            var_name="tipo",
            value_name="valor",
        )
        melted["tipo"] = melted["tipo"].map(
            {
                "raw_mean": "Média Bruta Observada",
                "climate_adj_mean": "Média Padronizada pelo Clima",
            }
        )
        fig_std = px.bar(
            melted,
            x="president_period",
            y="valor",
            color="tipo",
            barmode="group",
            color_discrete_map={
                "Média Bruta Observada": "#94a3b8",
                "Média Padronizada pelo Clima": "#0f766e",
            },
            labels={
                "president_period": "Período Presidencial",
                "valor": f"Taxa Média ({metric_unit})",
                "tipo": "Métrica",
            },
            title="Efeito Bruto vs. Ajustado pelo Clima (Padronização Direta)",
        )
        fig_std.update_layout(height=430, legend=dict(orientation="h", y=-0.28), margin=dict(b=120))
        st.plotly_chart(fig_std, width="stretch")

    if not tests_df.empty:
        st.dataframe(tests_df, width="stretch", hide_index=True)


def _render_question_3(
    monthly_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    metric_unit: str,
) -> None:
    st.markdown("### 4. Pergunta 3 — Municípios Alinhados vs. Oposição ao Governo Federal sob Clima Equivalente")

    c_mode, c_cycle = st.columns([2, 2])
    with c_mode:
        align_mode = st.radio(
            "Critério de alinhamento Prefeitura × Governo Federal:",
            options=[
                "Bloco Ideológico (Esquerda / Centro / Direita)",
                "Espectro Partidário Exato (same_alignment)",
            ],
            index=0,
            horizontal=True,
            key="q3_align_mode",
        )
    with c_cycle:
        cycle_view = st.radio(
            "Trajetória no Ciclo do Mandato Municipal:",
            options=["Ajustado pelo Clima", "Observado Bruto"],
            index=0,
            horizontal=True,
            key="q3_cycle_mode",
        )

    status_col = "align_bloc_status" if align_mode.startswith("Bloco") else "align_exact_status"
    q3 = compute_q3_alignment_analysis(monthly_df, metric_col, status_col, "mayor_mandate_year")
    strata_df = q3["strata"]
    mandate_df = q3["mandate"]

    if strata_df.empty:
        st.info("Dados insuficientes para comparar alinhamento e oposição por regime climático.")
        return

    left, right = st.columns(2)
    with left:
        fig_q3 = px.bar(
            strata_df,
            x="thermo_hydric_regime",
            y="mean",
            color="status",
            error_y="ci95",
            barmode="group",
            color_discrete_map=ALIGN_STATUS_COLORS,
            category_orders={
                "thermo_hydric_regime": THERMO_HYDRIC_ORDER,
                "status": ["Alinhado", "Oposição"],
            },
            custom_data=["n", "significancia"],
            labels={
                "thermo_hydric_regime": "Condição Climática Equivalente (Temp × Umidade)",
                "mean": f"Média ({metric_unit}) ± IC 95%",
                "status": "Relação com Gov. Federal",
            },
            title="Alinhado vs. Oposição dentro do Mesmo Regime Climático",
        )
        fig_q3.update_traces(
            hovertemplate=(
                "<b>%{fullData.name}</b><br>Regime: %{x}<br>"
                f"Média: %{{y:.4f}} {metric_unit}<br>n = %{{customdata[0]:,}}<br>"
                "Teste Mann-Whitney: %{customdata[1]}<extra></extra>"
            )
        )
        fig_q3.update_layout(height=420, legend=dict(orientation="h", y=-0.25), margin=dict(b=110))
        st.plotly_chart(fig_q3, width="stretch")

    with right:
        if not mandate_df.empty:
            y_col = "climate_adj_mean" if cycle_view.startswith("Ajustado") else "mean"
            fig_cyc = px.line(
                mandate_df,
                x="mandate_str",
                y=y_col,
                color="status",
                markers=True,
                error_y="ci95",
                color_discrete_map=ALIGN_STATUS_COLORS,
                category_orders={
                    "mandate_str": ["1º Ano", "2º Ano", "3º Ano", "4º Ano"],
                    "status": ["Alinhado", "Oposição"],
                },
                labels={
                    "mandate_str": "Ano do Mandato Municipal",
                    y_col: f"Média ({metric_unit}) ± IC 95%",
                    "status": "Relação com Gov. Federal",
                },
                title=f"Dinâmica no Ciclo do Mandato (1º–4º Ano) — {cycle_view}",
            )
            fig_cyc.update_layout(height=420, legend=dict(orientation="h", y=-0.25), margin=dict(b=110))
            st.plotly_chart(fig_cyc, width="stretch")

    with st.expander("Tabela comparativa Alinhado vs. Oposição (Mann-Whitney por regime climático)"):
        piv = strata_df.pivot(
            index="thermo_hydric_regime",
            columns="status",
            values=["mean", "n"],
        )
        sig_map = strata_df.drop_duplicates("thermo_hydric_regime").set_index("thermo_hydric_regime")[
            "significancia"
        ]
        summary_tbl = pd.DataFrame(index=piv.index)
        for st_name in ("Alinhado", "Oposição"):
            if ("mean", st_name) in piv.columns:
                summary_tbl[f"Média {st_name} ({metric_unit})"] = piv[("mean", st_name)].round(4)
                summary_tbl[f"Obs. {st_name}"] = piv[("n", st_name)].fillna(0).astype(int)
        summary_tbl["Significância (Mann-Whitney)"] = summary_tbl.index.map(sig_map)
        st.dataframe(summary_tbl.reset_index().rename(columns={"thermo_hydric_regime": "Regime Temp × Umidade"}), width="stretch", hide_index=True)


def _render_correlation_matrix(annual_df: pd.DataFrame) -> None:
    st.markdown("### 5. Matriz de Correlação (Spearman — Clima, Política e Desmatamento)")
    cols = [c for c in CORR_LABELS if c in annual_df.columns]
    if len(cols) < 3:
        return
    corr = annual_df[cols].corr(method="spearman")
    names = [CORR_LABELS[c] for c in cols]
    fig_corr = px.imshow(
        corr.to_numpy(),
        x=names,
        y=names,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        aspect="auto",
    )
    fig_corr.update_layout(height=460, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_corr, width="stretch")
