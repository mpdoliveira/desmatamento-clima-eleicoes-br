from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components.static_map import render_static_br_map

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


def render_elections_tab(df: pd.DataFrame, pol_scope: str) -> None:
    is_mayor = pol_scope.startswith("Prefeito")
    entity_noun = "Prefeito" if is_mayor else "Presidente"
    st.subheader(f"Panorama Eleitoral e Alinhamento Partidário — {entity_noun} (TSE)")

    if df is None or df.empty:
        st.warning("Nenhum dado eleitoral disponível para os filtros globais.")
        return

    work = df.copy()

    if not is_mayor and "president_alignment" in work.columns:
        work["align_raw"] = work["president_alignment"].astype(str)
        work["party_col"] = work["president_party_acronym"].astype(str)
        if "president_election_year" in work.columns:
            work["cycle_col"] = pd.to_numeric(work["president_election_year"], errors="coerce")
        else:
            work["cycle_col"] = ((work["year"].astype(int) - 1) // 4) * 4 + 2
    else:
        raw_a = "mayor_alignment" if "mayor_alignment" in work.columns else "alignment"
        raw_p = "mayor_party_acronym" if "mayor_party_acronym" in work.columns else "party_acronym"
        raw_y = "mayor_election_year" if "mayor_election_year" in work.columns else "election_year"
        work["align_raw"] = work[raw_a].astype(str) if raw_a in work.columns else "other"
        work["party_col"] = work[raw_p].astype(str) if raw_p in work.columns else "N/A"
        work["cycle_col"] = (
            pd.to_numeric(work[raw_y], errors="coerce") if raw_y in work.columns else work.get("year")
        )

    work["alignment_label"] = (
        work["align_raw"]
        .str.strip()
        .str.lower()
        .map(ALIGNMENT_LABELS)
        .fillna("Outros / Não Classificado")
    )

    dedup_keys = [
        c for c in ["cycle_col", "municipality_name", "party_col", "alignment_label"] if c in work.columns
    ]
    if dedup_keys:
        work = work.drop_duplicates(subset=dedup_keys).copy()

    f1, f2 = st.columns([2, 2])
    with f1:
        cycles = sorted(work["cycle_col"].dropna().unique().astype(int).tolist())
        sel_cycles = st.multiselect(
            "Ciclos Eleitorais:",
            options=cycles,
            default=cycles,
            key=f"tse_cycles_{entity_noun}",
        )
    with f2:
        top_n = st.slider("Top partidos no ranking:", 5, 25, 12, key=f"tse_top_n_{entity_noun}")

    if sel_cycles:
        work = work[work["cycle_col"].isin(sel_cycles)]

    if work.empty:
        st.info("Nenhum registro eleitoral encontrado para os ciclos selecionados.")
        return

    top_party = work["party_col"].value_counts().idxmax()
    top_align = work["alignment_label"].value_counts().idxmax()
    k1, k2, k3 = st.columns(3)
    k1.metric("Registros Eleitorais", f"{len(work):,}".replace(",", "."))
    k2.metric("Partido Mais Frequente", top_party)
    k3.metric("Espectro Predominante", top_align)

    st.divider()

    col_left, col_right = st.columns([3, 2])

    with col_left:
        cycle_df = (
            work.groupby(["cycle_col", "alignment_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        cycle_df["cycle_str"] = cycle_df["cycle_col"].astype(int).astype(str)
        fig_cycles = px.bar(
            cycle_df,
            x="cycle_str",
            y="count",
            color="alignment_label",
            barmode="stack",
            color_discrete_map=ALIGNMENT_COLORS,
            category_orders={"alignment_label": ALIGNMENT_ORDER},
            labels={
                "cycle_str": "Ciclo Eleitoral",
                "count": "Registros",
                "alignment_label": "Espectro",
            },
            title=f"Distribuição Ideológica por Ciclo ({entity_noun})",
        )
        fig_cycles.update_layout(height=390)
        st.plotly_chart(fig_cycles, use_container_width=True)

        party_df = (
            work.groupby(["party_col", "alignment_label"], as_index=False)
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
            labels={
                "wins": "Mandatos / Ocorrências",
                "party_col": "Partido",
                "alignment_label": "Espectro",
            },
            title=f"Top {top_n} Partidos ({entity_noun})",
        )
        fig_parties.update_layout(height=400)
        st.plotly_chart(fig_parties, use_container_width=True)

    with col_right:
        st.markdown("#### Mapa Estático de Alinhamento Político (TSE)")
        lat_col = next(
            (c for c in ["centroid_lat", "latitude", "LATITUDE", "lat"] if c in work.columns),
            None,
        )
        lon_col = next(
            (c for c in ["centroid_lon", "longitude", "LONGITUDE", "lon"] if c in work.columns),
            None,
        )
        if lat_col and lon_col:
            map_work = work.drop_duplicates(subset=[lat_col, lon_col], keep="last")
            png_bytes = render_static_br_map(
                map_work,
                lat_col=lat_col,
                lon_col=lon_col,
                cat_col="alignment_label",
                color_map=ALIGNMENT_COLORS,
                title=f"Alinhamento Ideológico — {entity_noun}",
            )
            st.image(png_bytes, use_container_width=True)
        else:
            st.info(
                "Coordenadas municipais não encontradas; "
                "o mapa coroplético completo está na aba **Análise Integrada**."
            )

    with st.expander("Consultar tabela eleitoral e exportar CSV"):
        st.dataframe(work.head(500), use_container_width=True, hide_index=True)
        st.download_button(
            label="⬇️ Baixar dados TSE filtrados (CSV)",
            data=work.head(50000).to_csv(index=False).encode("utf-8"),
            file_name=f"eleicoes_tse_{entity_noun.lower()}.csv",
            mime="text/csv",
        )