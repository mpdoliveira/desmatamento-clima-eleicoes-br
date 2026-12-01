"""Treina o modelo da pergunta 3 e salva os resultados para o dashboard.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
 
from src.logger import log
from src.paths import PROCESSED_DATA_DIR
 
log("BEGAN ML TRAINING", begin=True)
 
OUT_DIR = PROCESSED_DATA_DIR / "ml"
OUT_DIR.mkdir(parents=True, exist_ok=True)
 
p = pd.read_parquet(PROCESSED_DATA_DIR / "unified" / "unified_panel.parquet")
 
# 2018+ : o Cerrado só tem alertas a partir de 2018; 2026 está incompleto
p = p[(p["year"] >= 2018) & (p["year"] <= 2025)].copy()
 
# Anomalia = valor - média do município naquele mês do ano
for c in ["temp_c", "humidity_pct", "precip_mm"]:
    clim = p.groupby(["ibge_municipality_code", "month"])[c].transform("mean")
    p["anom_" + c] = p[c] - clim
 
p["mayor_mandate_year"] = p["mayor_mandate_year"].astype(float)
p["score_diff"] = (p["mayor_alignment_score"] - p["president_alignment_score"]).abs()
 
# Alvo: desvio do log do desmatamento em relação à média do próprio município
p["y"] = np.log1p(p["deforestation_area_km2"])
p["y_dm"] = p["y"] - p.groupby("ibge_municipality_code")["y"].transform("mean")
 
TEMPO = ["month", "year"]
CLIMA = ["anom_temp_c", "anom_humidity_pct", "anom_precip_mm",
         "radiation_kj_m2", "station_distance_km"]
POLITICA = ["mayor_alignment_score", "mayor_mandate_year",
            "score_diff", "president_alignment_score"]
 
MODELOS = {
    "base (tempo + clima)": TEMPO + CLIMA,
    "completo (+ política)": TEMPO + CLIMA + POLITICA,
}
 
cv = GroupKFold(n_splits=5)
groups = p["ibge_municipality_code"]
metricas, preds = [], {}
 
for nome, cols in MODELOS.items():
    model = HistGradientBoostingRegressor(max_iter=200, random_state=42)
    # previsões "fora da dobra": cada município é previsto por um modelo que não o viu
    oof = cross_val_predict(model, p[cols], p["y_dm"], groups=groups, cv=cv)
    preds[nome] = oof
    metricas.append({
        "modelo": nome,
        "r2": r2_score(p["y_dm"], oof),
        "mae": mean_absolute_error(p["y_dm"], oof),
    })
    log(f"{nome}: R2={metricas[-1]['r2']:.4f} MAE={metricas[-1]['mae']:.4f}")
 
pd.DataFrame(metricas).to_csv(OUT_DIR / "metrics.csv", index=False)
 
# Importância por permutação do modelo completo (amostra, para ser rápido)
cols = MODELOS["completo (+ política)"]
amostra = p.sample(min(60_000, len(p)), random_state=1)
final = HistGradientBoostingRegressor(max_iter=200, random_state=42)
final.fit(p[cols], p["y_dm"])
imp = permutation_importance(final, amostra[cols], amostra["y_dm"],
                             n_repeats=5, random_state=0, n_jobs=-1)
(pd.DataFrame({"variavel": cols, "importancia": imp.importances_mean})
   .sort_values("importancia", ascending=False)
   .to_csv(OUT_DIR / "importance.csv", index=False))
 
# Previsões por município-ano (pequeno e filtrável pelos filtros globais)
p["pred_base"] = preds["base (tempo + clima)"]
p["pred_completo"] = preds["completo (+ política)"]
saida = (
    p.groupby(["ibge_municipality_code", "municipality_name", "uf", "biomes", "year"],
              as_index=False)
     .agg(y_dm=("y_dm", "mean"), pred_base=("pred_base", "mean"),
          pred_completo=("pred_completo", "mean"),
          mayor_alignment=("mayor_alignment", "first"))
)
saida.to_parquet(OUT_DIR / "predictions.parquet", index=False)
 
log(f"Saved ML outputs to {OUT_DIR}")
log("FINISHED ML TRAINING")
 