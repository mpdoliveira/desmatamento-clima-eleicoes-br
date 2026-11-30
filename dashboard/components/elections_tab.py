"""Aba de análise das eleições municipais (TSE — prefeitos eleitos)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.elections_analytics import (
    ALIGNMENT_COLORS,
    ALIGNMENT_LABELS,
    ALIGNMENT_ORDER,
    compute_alignment_by_year,
    compute_alignment_trend,
    compute_shift_between_elections,
    compute_tse_kpis,
    compute_top_parties_by_alignment,
    filter_tse,
)
from dashboard.models import GlobalFilters


def _fmt_pct(value: Any, decimals: int = 1) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.{decimals}f}%"


def _ordered_alignments(df_cols: list[str]) -> list[str]:
    return [a for a in ALIGNMENT_ORDER if a in df_cols]


def _render_tse_kpis(df: pd.DataFrame) -> None:
    kpis = compute_tse_kpis(df)
    cols = st.columns(5)
    cols[0].metric("Prefeitos eleitos", f"{kpis['total_mayors']:,}".replace(",", "."))
    cols[1].metric("Eleições analisadas", kpis["years_count"])
    cols[2].metric("Alinhamento dominante", kpis["top_alignment"])
    cols[3].metric(
        "% alinhamento dominante",
        _fmt_pct(kpis["top_alignment_pct"]),
    )
    cols[4].metric(
        "Partido com mais vitórias",
        f"{kpis['top_party']} ({kpis['top_party_count']})",
    )


def _render_stacked_bar(df: pd.DataFrame) -> None:
    st.subheader("Distribuição do Espectro Político por Eleição")
    st.caption(
        "Proporção de prefeitos eleitos por alinhamento ideológico em cada ano eleitoral. "
        "O alinhamento 'Outros / não mapeado' agrupa partidos sem classificação definida no pré-processamento."
    )

    view = st.radio(
        "Visualizar como",
        ["Percentual (%)", "Número absoluto de eleitos"],
        horizontal=True,
        key="elections_stack_view",
    )
    as_pct = view == "Percentual (%)"

    pivot = compute_alignment_by_year(df, as_pct=as_pct)
    if pivot.empty:
        st.info("Sem dados para o recorte selecionado.")
        return

    ordered_cols = _ordered_alignments([c for c in pivot.columns if c != "election_year"])

    fig = go.Figure()
    for aln in ordered_cols:
        label = ALIGNMENT_LABELS.get(aln, aln)
        color = ALIGNMENT_COLORS.get(aln, "#b0bec5")
        hover_tmpl = (
            f"<b>{label}</b><br>Ano: %{{x}}<br>"
            + ("Percentual: %{y:.1f}%<extra></extra>" if as_pct else "Eleitos: %{y:,.0f}<extra></extra>")
        )
        fig.add_trace(
            go.Bar(
                name=label,
                x=pivot["election_year"],
                y=pivot[aln],
                marker_color=color,
                hovertemplate=hover_tmpl,
            )
        )

    fig.update_layout(
        barmode="stack",
        xaxis=dict(
            title="Ano da Eleição",
            tickmode="array",
            tickvals=pivot["election_year"].tolist(),
            ticktext=[str(y) for y in pivot["election_year"].tolist()],
        ),
        yaxis=dict(title="% de prefeitos eleitos" if as_pct else "Prefeitos eleitos"),
        legend=dict(title="Alinhamento", orientation="h", y=-0.25),
        height=440,
        margin=dict(b=120),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_trend_lines(df: pd.DataFrame) -> None:
    st.subheader("Evolução Temporal por Alinhamento (Tendências)")
    st.caption(
        "Percentual de prefeitos eleitos por alinhamento em cada eleição municipal (a cada 4 anos). "
        "Use as legendas para isolar alinhamentos específicos."
    )

    trend = compute_alignment_trend(df)
    if trend.empty:
        st.info("Sem dados de tendência para o recorte selecionado.")
        return

    fig = go.Figure()
    for aln in ALIGNMENT_ORDER:
        sub = trend[trend["alignment"] == aln]
        if sub.empty:
            continue
        label = ALIGNMENT_LABELS.get(aln, aln)
        color = ALIGNMENT_COLORS.get(aln, "#b0bec5")
        fig.add_trace(
            go.Scatter(
                name=label,
                x=sub["election_year"],
                y=sub["pct"],
                mode="lines+markers",
                line=dict(color=color, width=2.5),
                marker=dict(size=8),
                hovertemplate=(
                    f"<b>{label}</b><br>Ano: %{{x}}<br>"
                    "Percentual: %{y:.1f}%<br>"
                    "Eleitos: %{customdata}<extra></extra>"
                ),
                customdata=sub["count"].tolist(),
            )
        )

    election_years = sorted(trend["election_year"].unique().tolist())
    fig.update_layout(
        xaxis=dict(
            title="Ano da Eleição",
            tickmode="array",
            tickvals=election_years,
            ticktext=[str(y) for y in election_years],
        ),
        yaxis=dict(title="% de prefeitos eleitos", range=[0, None]),
        legend=dict(title="Alinhamento", orientation="h", y=-0.25),
        height=440,
        margin=dict(b=120),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_shift_chart(df: pd.DataFrame) -> None:
    shift = compute_shift_between_elections(df)
    if shift.empty:
        return

    latest = int(shift["latest_year"].iloc[0])
    previous = int(shift["previous_year"].iloc[0])
    st.subheader(f"Variação entre {previous} e {latest}")
    st.caption(
        f"Diferença percentual de prefeitos eleitos por alinhamento entre as eleições de {previous} e {latest}. "
        "Barras positivas indicam crescimento; negativas indicam recuo."
    )

    fig = go.Figure(
        go.Bar(
            x=shift["label"],
            y=shift["delta"],
            marker_color=[
                ALIGNMENT_COLORS.get(a, "#b0bec5") for a in shift["alignment"]
            ],
            text=[f"{d:+.1f}pp" for d in shift["delta"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"{previous}: %{{customdata[0]:.1f}}%<br>"
                f"{latest}: %{{customdata[1]:.1f}}%<br>"
                "Variação: %{y:+.1f} pp<extra></extra>"
            ),
            customdata=list(zip(shift["pct_previous"], shift["pct_latest"])),
        )
    )
    fig.add_hline(y=0, line_color="black", line_width=1)
    fig.update_layout(
        xaxis_title="Alinhamento",
        yaxis_title="Variação (pp)",
        height=380,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_parties_breakdown(df: pd.DataFrame) -> None:
    st.subheader("Top Partidos por Alinhamento")
    st.caption("Partidos com mais prefeitos eleitos dentro de cada grupo ideológico no recorte ativo.")

    top = compute_top_parties_by_alignment(df, top_n=6)
    if top.empty:
        st.info("Sem dados de partidos para o recorte selecionado.")
        return

    ordered_alns = [a for a in ALIGNMENT_ORDER if a in top["alignment"].unique()]
    n_cols = 4
    rows = [ordered_alns[i : i + n_cols] for i in range(0, len(ordered_alns), n_cols)]

    for row in rows:
        cols = st.columns(len(row))
        for col_widget, aln in zip(cols, row):
            with col_widget:
                label = ALIGNMENT_LABELS.get(aln, aln)
                color = ALIGNMENT_COLORS.get(aln, "#b0bec5")
                sub = top[top["alignment"] == aln].sort_values("count", ascending=False)

                fig = go.Figure(
                    go.Bar(
                        x=sub["party_acronym"],
                        y=sub["count"],
                        marker_color=color,
                        hovertemplate="<b>%{x}</b><br>Eleitos: %{y}<extra></extra>",
                    )
                )
                fig.update_layout(
                    title=dict(text=label, font=dict(size=13)),
                    xaxis_title=None,
                    yaxis_title="Eleitos",
                    height=240,
                    margin=dict(l=10, r=10, t=40, b=10),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)


def _render_heatmap(df: pd.DataFrame) -> None:
    with st.expander("Heatmap: alinhamento × ano eleitoral", expanded=False):
        pivot = compute_alignment_by_year(df, as_pct=True)
        if pivot.empty:
            st.info("Sem dados.")
            return
        ordered_cols = _ordered_alignments([c for c in pivot.columns if c != "election_year"])
        labels = [ALIGNMENT_LABELS.get(c, c) for c in ordered_cols]
        z = pivot[ordered_cols].values.T.tolist()
        text = [[f"{v:.1f}%" for v in row] for row in z]

        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=pivot["election_year"].tolist(),
                y=labels,
                text=text,
                texttemplate="%{text}",
                colorscale="RdBu",
                reversescale=True,
                zmin=0,
                hovertemplate="<b>%{y}</b><br>Ano: %{x}<br>%{z:.1f}%<extra></extra>",
            )
        )
        fig.update_layout(
            height=320,
            margin=dict(l=0, r=0, t=10, b=0),
            xaxis=dict(tickmode="array", tickvals=pivot["election_year"].tolist()),
        )
        st.plotly_chart(fig, use_container_width=True)


def render_elections_tab(tse_df: pd.DataFrame, filters: GlobalFilters) -> None:
    """Renderiza a aba completa de eleições municipais (TSE)."""
    if tse_df.empty:
        st.warning("Dados eleitorais do TSE não encontrados em `data/processed/tse/tse.parquet`.")
        return

    # Sidebar: year filter uses election years, not climate years
    tse_election_years = sorted(tse_df["election_year"].dropna().astype(int).unique().tolist())

    st.subheader("Filtros da Aba Eleitoral")
    col_f1, col_f2 = st.columns([2, 2])
    with col_f1:
        selected_tse_years = st.multiselect(
            "Anos eleitorais",
            options=tse_election_years,
            default=tse_election_years,
            key="tse_year_filter",
            help="Eleições municipais ocorrem a cada 4 anos. Selecione os ciclos a comparar.",
        )
    with col_f2:
        available_alns = [a for a in ALIGNMENT_ORDER if a in tse_df["alignment"].unique()]
        selected_alns = st.multiselect(
            "Alinhamentos",
            options=available_alns,
            format_func=lambda a: ALIGNMENT_LABELS.get(a, a),
            default=available_alns,
            key="tse_alignment_filter",
        )

    filtered = filter_tse(tse_df, years=tuple(selected_tse_years))
    if selected_alns:
        filtered = filtered[filtered["alignment"].isin(selected_alns)]

    if filtered.empty:
        st.warning("Nenhum registro corresponde aos filtros selecionados.")
        return

    st.caption(
        "⚠️ **Nota metodológica:** o alinhamento ideológico é uma classificação simplificada "
        "baseada no partido do candidato eleito. Partidos sem mapeamento são agrupados em 'Outros'."
    )
    st.divider()

    _render_tse_kpis(filtered)
    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        _render_stacked_bar(filtered)
    with col_right:
        _render_trend_lines(filtered)

    st.divider()
    _render_shift_chart(filtered)
    st.divider()
    _render_parties_breakdown(filtered)
    _render_heatmap(filtered)
