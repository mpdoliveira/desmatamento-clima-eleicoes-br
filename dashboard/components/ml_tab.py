"""Aba de Machine Learning: o alinhamento político melhora a previsão do desmatamento?"""
 
from __future__ import annotations
 
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score
 
from src.paths import PROCESSED_DATA_DIR
 
ML_DIR = PROCESSED_DATA_DIR / "ml"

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
 
@st.cache_data(show_spinner="Carregando resultados do modelo...")
def load_ml_predictions() -> pd.DataFrame:
    path = ML_DIR / "predictions.parquet"
    return pd.read_parquet(path) if path.exists() else pd.DataFrame()
 
 
@st.cache_data
def load_ml_importance() -> pd.DataFrame:
    path = ML_DIR / "importance.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()
 
 
def render_ml_tab(filtered_pred: pd.DataFrame) -> None:
    st.subheader("Modelo preditivo: clima e política explicam o desmatamento?")
    st.caption(
        "HistGradientBoostingRegressor (scikit-learn), validação GroupKFold por município. "
        "Alvo: desvio do log do desmatamento em relação à média do município. "
        "Associação preditiva, não causalidade."
    )
 
    if filtered_pred.empty:
        st.warning("Sem resultados. Rode `python -m src.ml.train` ou ajuste os filtros.")
        return
 
    df = filtered_pred
    # KPIs recalculados sobre o recorte filtrado
    r2_b = r2_score(df["y_dm"], df["pred_base"])
    r2_c = r2_score(df["y_dm"], df["pred_completo"])
    mae_b = mean_absolute_error(df["y_dm"], df["pred_base"])
    mae_c = mean_absolute_error(df["y_dm"], df["pred_completo"])
 
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R² modelo base (clima)", f"{r2_b:.3f}")
    c2.metric("R² modelo completo (+ política)", f"{r2_c:.3f}", f"{r2_c - r2_b:+.3f}")
    c3.metric("MAE base", f"{mae_b:.3f}")
    c4.metric("MAE completo", f"{mae_c:.3f}", f"{mae_c - mae_b:+.3f}", delta_color="inverse")
 
    # Observado x previsto
    amostra = df.sample(min(len(df), 5000), random_state=0).copy()
    amostra["Alinhamento do prefeito"] = (
        amostra["mayor_alignment"]
        .map(ALIGNMENT_LABELS)
        .fillna("Outros / Não Classificado")
    )
    fig = px.scatter(
        amostra, x="y_dm", y="pred_completo",
        color="Alinhamento do prefeito", opacity=0.5,
        color_discrete_map=ALIGNMENT_COLORS,
        category_orders={"Alinhamento do prefeito": list(ALIGNMENT_COLORS)},
        labels={"y_dm": "Observado (desvio)", "pred_completo": "Previsto (modelo completo)"},
        title="Observado × previsto",
    )
    st.plotly_chart(fig, use_container_width=True)
 
    # Evolução anual
    ano = df.groupby("year", as_index=False)[["y_dm", "pred_base", "pred_completo"]].mean()
    fig2 = px.line(
        ano.melt("year", var_name="série", value_name="desvio médio"),
        x="year", y="desvio médio", color="série", markers=True,
        title="Desvio médio por ano: observado × previsto",
    )
    st.plotly_chart(fig2, use_container_width=True)
 
    # Importância por permutação (global, vem do treino)
    imp = load_ml_importance()
    if not imp.empty:
        fig3 = px.bar(imp.sort_values("importancia"), x="importancia", y="variavel",
                      orientation="h", title="Importância das variáveis (permutação)")
        st.plotly_chart(fig3, use_container_width=True)
 