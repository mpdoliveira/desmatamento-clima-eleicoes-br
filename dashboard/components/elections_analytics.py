"""Funções analíticas puras para a aba de eleições (TSE — prefeitos eleitos)."""

from __future__ import annotations

import pandas as pd

from src.paths import PROCESSED_DATA_DIR

TSE_PARQUET_PATH = PROCESSED_DATA_DIR / "tse" / "tse.parquet"

# Ordem ideológica do espectro político (da esquerda para a direita)
ALIGNMENT_ORDER: list[str] = [
    "far_left",
    "left",
    "center_left",
    "center",
    "center_right",
    "right",
    "far_right",
    "other",
]

# Rótulos em português para exibição
ALIGNMENT_LABELS: dict[str, str] = {
    "far_left": "Extrema-esquerda",
    "left": "Esquerda",
    "center_left": "Centro-esquerda",
    "center": "Centro",
    "center_right": "Centro-direita",
    "right": "Direita",
    "far_right": "Extrema-direita",
    "other": "Outros / não mapeado",
}

# Paleta de cores semântica: vermelho (esquerda) → cinza (centro) → azul (direita)
ALIGNMENT_COLORS: dict[str, str] = {
    "far_left": "#7f0000",    # vermelho escuro
    "left": "#d32f2f",         # vermelho
    "center_left": "#ef9a9a",  # vermelho claro
    "center": "#9e9e9e",       # cinza
    "center_right": "#90caf9", # azul claro
    "right": "#1565c0",        # azul
    "far_right": "#0d2a6e",    # azul escuro
    "other": "#b0bec5",
}


def load_tse_data_from_disk(path: object = TSE_PARQUET_PATH) -> pd.DataFrame:
    """Lê o parquet do TSE do disco. Retorna DataFrame vazio com schema correto se ausente."""
    from pathlib import Path as _Path

    p = _Path(str(path))
    if not p.exists():
        return pd.DataFrame(
            columns=[
                "election_year",
                "municipality_name",
                "party_acronym",
                "party_name",
                "election_month",
                "alignment",
            ]
        )
    df = pd.read_parquet(p)
    if "alignment" not in df.columns:
        df["alignment"] = "other"
    df["alignment"] = df["alignment"].fillna("other").astype(str)
    df["election_year"] = pd.to_numeric(df["election_year"], errors="coerce").astype("Int64")
    return df


def filter_tse(
    df: pd.DataFrame,
    years: tuple[int, ...] = (),
    ufs: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Aplica filtros de ano ao DataFrame TSE (sem coluna UF no dado atual)."""
    if df.empty:
        return df.copy()
    result = df.copy()
    if years:
        result = result[result["election_year"].isin(list(years))]
    # UF não disponível neste parquet — filtro ignorado de forma segura
    return result.reset_index(drop=True)


def compute_tse_kpis(df: pd.DataFrame) -> dict:
    """KPIs resumidos da aba eleitoral."""
    if df.empty:
        return {
            "total_mayors": 0,
            "years_count": 0,
            "top_alignment": "—",
            "top_alignment_pct": None,
            "top_party": "—",
            "top_party_count": 0,
            "other_pct": None,
        }
    total = len(df)
    years_count = int(df["election_year"].dropna().nunique())
    aln_counts = df["alignment"].value_counts()
    top_aln_key = aln_counts.index[0] if not aln_counts.empty else "other"
    top_aln_pct = float(aln_counts.iloc[0]) / total * 100 if total else None
    top_party = df["party_acronym"].value_counts().index[0] if "party_acronym" in df.columns and not df.empty else "—"
    top_party_count = int(df["party_acronym"].value_counts().iloc[0]) if "party_acronym" in df.columns and not df.empty else 0
    other_pct = float(aln_counts.get("other", 0)) / total * 100 if total else None
    return {
        "total_mayors": total,
        "years_count": years_count,
        "top_alignment": ALIGNMENT_LABELS.get(top_aln_key, top_aln_key),
        "top_alignment_pct": top_aln_pct,
        "top_party": top_party,
        "top_party_count": top_party_count,
        "other_pct": other_pct,
    }


def compute_alignment_by_year(df: pd.DataFrame, as_pct: bool = True) -> pd.DataFrame:
    """
    Retorna DataFrame com colunas: election_year + uma coluna por alinhamento.
    Se `as_pct=True`, valores são percentuais (0–100); caso contrário, contagens.
    Inclui apenas alinhamentos presentes nos dados, na ordem do espectro.
    """
    if df.empty or "election_year" not in df.columns:
        return pd.DataFrame()

    pivot = (
        df.assign(alignment=df["alignment"].fillna("other"))
        .groupby(["election_year", "alignment"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .pivot(index="election_year", columns="alignment", values="count")
        .fillna(0)
    )

    # Reorder columns by ideological spectrum
    ordered_cols = [c for c in ALIGNMENT_ORDER if c in pivot.columns]
    extra_cols = [c for c in pivot.columns if c not in ordered_cols]
    pivot = pivot[ordered_cols + extra_cols]

    if as_pct:
        row_totals = pivot.sum(axis=1)
        pivot = pivot.div(row_totals, axis=0) * 100

    pivot.index = pivot.index.astype(int)
    return pivot.reset_index()


def compute_alignment_trend(df: pd.DataFrame) -> pd.DataFrame:
    """
    Formato longo para gráficos de linha: colunas election_year, alignment,
    count, pct, label (rótulo em PT), color.
    """
    if df.empty:
        return pd.DataFrame(columns=["election_year", "alignment", "count", "pct", "label", "color"])

    base = (
        df.assign(alignment=df["alignment"].fillna("other"))
        .groupby(["election_year", "alignment"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    year_totals = base.groupby("election_year")["count"].transform("sum")
    base["pct"] = base["count"] / year_totals * 100
    base["label"] = base["alignment"].map(ALIGNMENT_LABELS).fillna(base["alignment"])
    base["color"] = base["alignment"].map(ALIGNMENT_COLORS).fillna("#b0bec5")
    base["election_year"] = base["election_year"].astype(int)

    # Sort by spectrum order
    aln_order_map = {a: i for i, a in enumerate(ALIGNMENT_ORDER)}
    base["_order"] = base["alignment"].map(aln_order_map).fillna(len(ALIGNMENT_ORDER))
    base = base.sort_values(["election_year", "_order"]).drop(columns=["_order"])
    return base.reset_index(drop=True)


def compute_top_parties_by_alignment(
    df: pd.DataFrame, top_n: int = 5
) -> pd.DataFrame:
    """Top N partidos dentro de cada alinhamento, com contagem total."""
    if df.empty or "party_acronym" not in df.columns:
        return pd.DataFrame(columns=["alignment", "party_acronym", "count", "label"])

    agg = (
        df.assign(alignment=df["alignment"].fillna("other"))
        .groupby(["alignment", "party_acronym"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    agg["label"] = agg["alignment"].map(ALIGNMENT_LABELS).fillna(agg["alignment"])

    top = (
        agg.sort_values("count", ascending=False)
        .groupby("alignment")
        .head(top_n)
        .reset_index(drop=True)
    )
    return top


def compute_shift_between_elections(df: pd.DataFrame) -> pd.DataFrame:
    """
    Variação percentual de cada alinhamento entre o eleição mais recente e a anterior.
    Retorna: alignment, label, color, pct_latest, pct_previous, delta.
    """
    trend = compute_alignment_trend(df)
    if trend.empty:
        return pd.DataFrame()

    years_sorted = sorted(trend["election_year"].unique())
    if len(years_sorted) < 2:
        return pd.DataFrame()

    latest, previous = years_sorted[-1], years_sorted[-2]
    latest_df = trend[trend["election_year"] == latest][["alignment", "pct", "label", "color"]].rename(columns={"pct": "pct_latest"})
    prev_df = trend[trend["election_year"] == previous][["alignment", "pct"]].rename(columns={"pct": "pct_previous"})
    merged = latest_df.merge(prev_df, on="alignment", how="outer").fillna(0)
    merged["delta"] = merged["pct_latest"] - merged["pct_previous"]
    merged["latest_year"] = latest
    merged["previous_year"] = previous

    aln_order_map = {a: i for i, a in enumerate(ALIGNMENT_ORDER)}
    merged["_order"] = merged["alignment"].map(aln_order_map).fillna(len(ALIGNMENT_ORDER))
    return merged.sort_values("_order").drop(columns=["_order"]).reset_index(drop=True)
