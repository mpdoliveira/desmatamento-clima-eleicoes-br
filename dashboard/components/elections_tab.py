from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map, render_static_choropleth_map
from dashboard.models import ALIGNMENT_COLORS, ALIGNMENT_LABELS, ALIGNMENT_ORDER, BLOC_MAP


def _prepare_elections_scope(
    tse_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    pol_scope: str,
) -> pd.DataFrame:
    is_mayor = pol_scope.startswith("Prefeito")
    if not is_mayor and panel_df is not None and not panel_df.empty:
        cols = [
            c
            for c in (
                "ibge_municipality_code",
                "municipality_name",
                "uf",
                "biomes",
                "year",
                "president_election_year",
                "president_name",
                "president_party_acronym",
                "president_alignment",
                "centroid_lat",
                "centroid_lon",
            )
            if c in panel_df.columns
        ]
        work = panel_df[cols].drop_duplicates(subset=["president_election_year", "president_party_acronym", "ibge_municipality_code"]).copy()
        work["align_raw"] = work["president_alignment"].astype(str)
        work["party_col"] = work["president_party_acronym"].astype(str)
        work["cycle_col"] = pd.to_numeric(work["president_election_year"], errors="coerce")
        return work

    if tse_df is None or tse_df.empty:
        return pd.DataFrame()

    work = tse_df.copy()
    raw_a = "alignment" if "alignment" in work.columns else "mayor_alignment"
    raw_p = "party_acronym" if "party_acronym" in work.columns else "mayor_party_acronym"
    raw_y = "election_year" if "election_year" in work.columns else "mayor_election_year"

    work["align_raw"] = work[raw_a].astype(str) if raw_a in work.columns else "other"
    work["party_col"] = work[raw_p].astype(str) if raw_p in work.columns else "N/A"
    work["cycle_col"] = pd.to_numeric(work[raw_y], errors="coerce") if raw_y in work.columns else work.get("year")

    dedup_keys = [
        c for c in ("cycle_col", "uf", "municipality_name", "party_col", "align_raw") if c in work.columns
    ]
    if dedup_keys:
        work = work.drop_duplicates(subset=dedup_keys).copy()
    return work


def render_elections_tab(
    tse_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    pol_scope: str,
) -> None:
    is_mayor = pol_scope.startswith("Prefeito")
    entity_noun = "Prefeito" if is_mayor else "Presidente"
    st.subheader(f"Panorama Eleitoral e Alinhamento Partidário — {entity_noun} (TSE)")

    work = _prepare_elections_scope(tse_df, panel_df, pol_scope)
    if work.empty:
        st.warning("Nenhum dado eleitoral disponível para os filtros globais.")
        return

    work["alignment_label"] = (
        work["align_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(ALIGNMENT_LABELS)
        .fillna("Outros / Não Classificado")
    )

    f1, f2, f3 = st.columns([2, 1.3, 1.5])
    with f1:
        cycles = sorted(work["cycle_col"].dropna().unique().astype(int).tolist())
        sel_cycles = st.multiselect(
            "Ciclos Eleitorais:",
            options=cycles,
            default=cycles,
            key=f"tse_cycles_{entity_noun}",
        )
    with f2:
        view_mode = st.radio(
            "Escala:",
            options=["Percentual (%)", "Contagem Absoluta"],
            horizontal=True,
            key=f"tse_view_mode_{entity_noun}",
        )
    with f3:
        top_n = st.slider("Top partidos no ranking:", 5, 25, 12, key=f"tse_top_n_{entity_noun}")

    if sel_cycles:
        work = work[work["cycle_col"].isin(sel_cycles)]

    if work.empty:
        st.info("Nenhum registro eleitoral encontrado para os ciclos selecionados.")
        return

    top_party = work["party_col"].value_counts().idxmax()
    top_align = work["alignment_label"].value_counts().idxmax()

    conv_pct_str = "N/A"
    if panel_df is not None and not panel_df.empty and {"mayor_alignment", "president_alignment"}.issubset(panel_df.columns):
        mb = panel_df["mayor_alignment"].astype(str).str.lower().map(BLOC_MAP).fillna("Outros")
        pb = panel_df["president_alignment"].astype(str).str.lower().map(BLOC_MAP).fillna("Outros")
        conv_pct = float(((mb == pb) & (mb != "Outros")).mean() * 100.0)
        conv_pct_str = f"{conv_pct:.1f}%"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Mandatos / Registros", f"{len(work):,}".replace(",", "."))
    k2.metric("Partido Mais Frequente", top_party)
    k3.metric("Espectro Predominante", top_align)
    k4.metric("Convergência Pref. × Pres. (Bloco)", conv_pct_str)

    st.divider()

    col_left, col_right = st.columns([3, 2])

    with col_left:
        cycle_df = (
            work.groupby(["cycle_col", "alignment_label"], as_index=False, observed=True)
            .size()
            .rename(columns={"size": "count"})
        )
        cycle_df["cycle_str"] = cycle_df["cycle_col"].astype(int).astype(str)
        if view_mode.startswith("Percentual"):
            totals = cycle_df.groupby("cycle_str")["count"].transform("sum")
            cycle_df["value"] = (cycle_df["count"] / totals * 100.0).round(2)
            y_lbl = "% de Eleitos"
        else:
            cycle_df["value"] = cycle_df["count"]
            y_lbl = "Quantidade"

        fig_cycles = px.bar(
            cycle_df,
            x="cycle_str",
            y="value",
            color="alignment_label",
            barmode="stack",
            color_discrete_map=ALIGNMENT_COLORS,
            category_orders={"alignment_label": ALIGNMENT_ORDER},
            labels={"cycle_str": "Ciclo Eleitoral", "value": y_lbl, "alignment_label": "Espectro"},
            title=f"Composição Ideológica por Ciclo ({entity_noun})",
        )
        fig_cycles.update_layout(height=390)
        st.plotly_chart(fig_cycles, width="stretch")

        party_df = (
            work.groupby(["party_col", "alignment_label"], as_index=False, observed=True)
            .size()
            .rename(columns={"size": "wins"})
            .sort_values("wins", ascending=False)
            .head(top_n)
        )
        fig_parties = px.bar(
            party_df.sort_values("wins", ascending=True),
            x="wins",
            y="party_col",
            orientation="h",
            color="alignment_label",
            color_discrete_map=ALIGNMENT_COLORS,
            category_orders={"alignment_label": ALIGNMENT_ORDER},
            labels={"wins": "Mandatos / Ocorrências", "party_col": "Partido", "alignment_label": "Espectro"},
            title=f"Top {top_n} Partidos ({entity_noun})",
        )
        fig_parties.update_layout(height=400)
        st.plotly_chart(fig_parties, width="stretch")

    with col_right:
        st.markdown("#### Mapa Estático de Alinhamento Político")
        if "ibge_municipality_code" in work.columns and work["ibge_municipality_code"].notna().any():
            latest_cycle = int(work["cycle_col"].max())
            map_latest = (
                work[work["cycle_col"] == latest_cycle]
                .dropna(subset=["ibge_municipality_code"])
                .drop_duplicates(subset=["ibge_municipality_code"], keep="last")
            )
            png_bytes = render_static_choropleth_map(
                map_latest[["ibge_municipality_code", "alignment_label"]],
                cat_col="alignment_label",
                color_map=ALIGNMENT_COLORS,
                cat_order=ALIGNMENT_ORDER,
                title=f"Alinhamento ({entity_noun}) — Ciclo {latest_cycle}",
            )
            st.image(png_bytes, width="stretch")
        elif {"centroid_lat", "centroid_lon"}.issubset(work.columns):
            map_work = work.dropna(subset=["centroid_lat", "centroid_lon"]).drop_duplicates(
                subset=["centroid_lat", "centroid_lon"], keep="last"
            )
            png_bytes = render_static_br_map(
                map_work,
                lat_col="centroid_lat",
                lon_col="centroid_lon",
                cat_col="alignment_label",
                color_map=ALIGNMENT_COLORS,
                title=f"Alinhamento Ideológico — {entity_noun}",
            )
            st.image(png_bytes, width="stretch")
        else:
            st.info(
                "Coordenadas municipais não disponíveis no recorte selecionado; "
                "o mapa coroplético completo está disponível na aba **Análise Integrada**."
            )

        if "uf" in work.columns and work["uf"].nunique() > 1:
            uf_conv = (
                work.groupby(["uf", "alignment_label"], as_index=False, observed=True)
                .size()
                .rename(columns={"size": "count"})
            )
            top_ufs = work["uf"].value_counts().head(12).index.tolist()
            uf_conv = uf_conv[uf_conv["uf"].isin(top_ufs)]
            uf_tot = uf_conv.groupby("uf")["count"].transform("sum")
            uf_conv["pct"] = uf_conv["count"] / uf_tot * 100.0
            fig_uf = px.bar(
                uf_conv,
                x="uf",
                y="pct",
                color="alignment_label",
                barmode="stack",
                color_discrete_map=ALIGNMENT_COLORS,
                category_orders={"alignment_label": ALIGNMENT_ORDER},
                labels={"uf": "UF", "pct": "%", "alignment_label": "Espectro"},
                title="Distribuição Ideológica por UF (%)",
            )
            fig_uf.update_layout(height=340, showlegend=False)
            st.plotly_chart(fig_uf, width="stretch")

    with st.expander("Consultar tabela eleitoral e exportar CSV"):
        st.dataframe(work.head(500), width="stretch", hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados TSE filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name=f"eleicoes_tse_{entity_noun.lower()}.csv",
            mime="text/csv",
        )
