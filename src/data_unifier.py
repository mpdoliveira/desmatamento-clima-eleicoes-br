import re
import unicodedata
import numpy as np
import pandas as pd

from src.paths import PROCESSED_DATA_DIR
from src.logger import log

log("BEGAN DATA UNIFICATION", begin=True)

geo_file = PROCESSED_DATA_DIR / "geo" / "municipios.parquet"
inpe_file = PROCESSED_DATA_DIR / "inpe" / "inpe.parquet"
inmet_file = PROCESSED_DATA_DIR / "inmet" / "inmet.parquet"
tse_file = PROCESSED_DATA_DIR / "tse" / "tse.parquet"

output_dir = PROCESSED_DATA_DIR / "unified"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "unified_panel.parquet"

MUNICIPALITY_ALIASES = {
    ("PA", "SANTA IZABEL DO PARA"): "SANTA ISABEL DO PARA",
    ("PA", "ELDORADO DO CARAJAS"): "ELDORADO DOS CARAJAS",
    ("TO", "SAO VALERIO"): "SAO VALERIO DA NATIVIDADE",
    ("MT", "POXOREU"): "POXOREO",
    ("BA", "MUQUEM DO SAO FRANCISCO"): "MUQUEM DE SAO FRANCISCO",
    ("GO", "SAO LUIZ DO NORTE"): "SAO LUIS DO NORTE",
    ("MA", "GOVERNADOR EDISON LOBAO"): "GOVERNADOR EDSON LOBAO",
    ("RO", "ESPIGAO DO OESTE"): "ESPIGAO DOESTE",
    ("RO", "ALVORADA DO OESTE"): "ALVORADA DOESTE",
    ("RO", "MACHADINHO DO OESTE"): "MACHADINHO DOESTE",
    ("RO", "NOVA BRASILANDIA DO OESTE"): "NOVA BRASILANDIA DOESTE",
    ("RO", "SANTA LUZIA DO OESTE"): "SANTA LUZIA DOESTE",
    ("RO", "SAO FELIPE DO OESTE"): "SAO FELIPE DOESTE",
}


def _clean_muni_key(uf: str, name: str) -> str:
    s = str(name).strip()
    if "Ã" in s:
        try:
            s = s.encode("latin1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

    s = "".join(
        c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)
    ).upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s).strip()
    s = re.sub(r"\bD\s+([AEIOU])", r"D\1", s)
    return MUNICIPALITY_ALIASES.get((uf, s), s)


def _get_president_info(year: int, month: int) -> tuple[str, str, str, float, int]:
    ym = year * 100 + month
    if ym <= 200212:
        return ("Fernando Henrique Cardoso", "PSDB", "center_right", 7.11, 1998)
    if ym <= 200612:
        return ("Luiz Inácio Lula da Silva", "PT", "left", 2.97, 2002)
    if ym <= 201012:
        return ("Luiz Inácio Lula da Silva", "PT", "left", 2.97, 2006)
    if ym <= 201412:
        return ("Dilma Rousseff", "PT", "left", 2.97, 2010)
    if ym <= 201608:
        return ("Dilma Rousseff", "PT", "left", 2.97, 2014)
    if ym <= 201812:
        return ("Michel Temer", "MDB", "center", 7.01, 2014)
    if ym <= 202212:
        return ("Jair Bolsonaro", "PSL", "far_right", 8.11, 2018)
    return ("Luiz Inácio Lula da Silva", "PT", "left", 2.97, 2022)


def _assign_nearest_climate(geo_df: pd.DataFrame, inmet_df: pd.DataFrame) -> pd.DataFrame:
    mun_lat = np.radians(geo_df["centroid_lat"].to_numpy())
    mun_lon = np.radians(geo_df["centroid_lon"].to_numpy())
    mun_codes = geo_df["ibge_municipality_code"].to_numpy()

    climate_cols = ["temp_c", "humidity_pct", "precip_mm", "radiation_kj_m2"]
    results = []

    for (year, month), grp in inmet_df.groupby(["year", "month"]):
        valid = grp.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
        if valid.empty:
            continue

        st_lat = np.radians(valid["latitude"].to_numpy())
        st_lon = np.radians(valid["longitude"].to_numpy())

        dlat = mun_lat[:, None] - st_lat[None, :]
        dlon = mun_lon[:, None] - st_lon[None, :]
        a = (
            np.sin(dlat / 2.0) ** 2
            + np.cos(mun_lat[:, None]) * np.cos(st_lat[None, :]) * np.sin(dlon / 2.0) ** 2
        )
        dist_km = 2.0 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))

        nearest_idx = np.argmin(dist_km, axis=1)
        min_dist = dist_km[np.arange(len(mun_codes)), nearest_idx]

        matched = pd.DataFrame(
            {
                "ibge_municipality_code": mun_codes,
                "year": int(year),
                "month": int(month),
                "station_id": valid["station_id"].to_numpy()[nearest_idx],
                "station_distance_km": min_dist.astype("float64"),
            }
        )
        for col in climate_cols:
            matched[col] = valid[col].to_numpy()[nearest_idx]

        results.append(matched)

    if not results:
        return pd.DataFrame(
            columns=[
                "ibge_municipality_code",
                "year",
                "month",
                "station_id",
                "station_distance_km",
                *climate_cols,
            ]
        )

    return pd.concat(results, ignore_index=True)


# 1. Load processed datasets
geo = pd.read_parquet(geo_file)
inpe = pd.read_parquet(inpe_file)
inmet = pd.read_parquet(inmet_file)
tse = pd.read_parquet(tse_file)

# Padroniza chave IBGE (7 dígitos string) para evitar falha silenciosa no filtro/merge
geo["ibge_municipality_code"] = (
    geo["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
)
inpe["ibge_municipality_code"] = (
    inpe["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
)

log(
    f"Loaded datasets -> GEO: {len(geo)} | INPE: {len(inpe)} | INMET: {len(inmet)} | TSE: {len(tse)}"
)

# 2. Aggregate INPE monthly alerts per municipality (filtrando apenas Corte Raso)
valid_codes = set(geo["ibge_municipality_code"])
inpe_valid = inpe[inpe["ibge_municipality_code"].isin(valid_codes)].copy()

inpe_desmat = (
    inpe_valid[inpe_valid["alert_class"] == "DESMATAMENTO_CR"]
    .groupby(["ibge_municipality_code", "year", "month"], as_index=False)
    .agg(
        deforestation_area_km2=("area_km2", "sum"),
        alert_count=("alert_count", "sum"),
    )
)

# Opcional: métricas auxiliares separadas (sem contaminar o corte raso)
inpe_aux = (
    inpe_valid[inpe_valid["alert_class"].isin(["DEGRADACAO", "CICATRIZ_DE_QUEIMADA"])]
    .pivot_table(
        index=["ibge_municipality_code", "year", "month"],
        columns="alert_class",
        values="area_km2",
        aggfunc="sum",
        fill_value=0.0,
    )
    .reset_index()
    .rename(
        columns={
            "DEGRADACAO": "degradation_area_km2",
            "CICATRIZ_DE_QUEIMADA": "burn_scar_area_km2",
        }
    )
)

# 3. Build balanced Municipality x Year x Month panel based on INPE period
ym_grid = (
    inpe_valid[["year", "month"]]
    .drop_duplicates()
    .sort_values(["year", "month"])
    .reset_index(drop=True)
)
panel = geo.merge(ym_grid, how="cross")

# 4. Merge INPE (fill months without alerts with 0)
panel = panel.merge(
    inpe_desmat,
    on=["ibge_municipality_code", "year", "month"],
    how="left",
)
if not inpe_aux.empty:
    panel = panel.merge(
        inpe_aux,
        on=["ibge_municipality_code", "year", "month"],
        how="left",
    )

for col in ["deforestation_area_km2", "degradation_area_km2", "burn_scar_area_km2"]:
    if col not in panel.columns:
        panel[col] = 0.0
    panel[col] = panel[col].fillna(0.0).astype("float64")

panel["alert_count"] = panel["alert_count"].fillna(0).astype("int64")

safe_mun_area = panel["area_mun_km2"].replace(0, np.nan)

panel["deforestation_pct"] = (
    (panel["deforestation_area_km2"] / safe_mun_area) * 100.0
).clip(lower=0.0, upper=100.0).fillna(0.0).astype("float64")

mun_mean = panel.groupby("ibge_municipality_code")["deforestation_area_km2"].transform("mean")
mun_std = panel.groupby("ibge_municipality_code")["deforestation_area_km2"].transform("std")

panel["deforestation_rel_hist"] = (
    panel["deforestation_area_km2"] / mun_mean.replace(0, np.nan)
).fillna(0.0).astype("float64")

panel["deforestation_zscore"] = (
    (panel["deforestation_area_km2"] - mun_mean) / mun_std.replace(0, np.nan)
).fillna(0.0).astype("float64")

# 5. Merge TSE elected mayor mandate per (uf, join_name, year)
panel["join_name"] = [
    _clean_muni_key(u, n) for u, n in zip(panel["uf"], panel["municipality_name"])
]

tse_clean = (
    tse.sort_values("election_year")
    .assign(
        join_name=lambda d: [
            _clean_muni_key(u, n)
            for u, n in zip(d["uf"], d["municipality_name"])
        ]
    )
    .drop_duplicates(subset=["uf", "join_name", "year"], keep="last")
    .drop(columns=["municipality_name", "municipality_name_norm"], errors="ignore")
    .rename(
        columns={
            "election_year": "mayor_election_year",
            "election_month": "mayor_election_month",
            "party_acronym": "mayor_party_acronym",
            "party_name": "mayor_party_name",
            "alignment": "mayor_alignment",
            "alignment_score": "mayor_alignment_score",
        }
    )
)

panel = panel.merge(
    tse_clean,
    on=["uf", "join_name", "year"],
    how="left",
).drop(columns=["join_name"])
panel["mayor_alignment"] = panel["mayor_alignment"].fillna("other")
panel["mayor_mandate_year"] = (panel["year"] - panel["mayor_election_year"]).astype("Int64")

# 6. Add Federal President mandate columns and combined "prefeito / presidente" key
pres_lookup = ym_grid.copy()
pres_tuples = [
    _get_president_info(int(y), int(m))
    for y, m in zip(pres_lookup["year"], pres_lookup["month"])
]
pres_lookup[
    [
        "president_name",
        "president_party_acronym",
        "president_alignment",
        "president_alignment_score",
        "president_election_year",
    ]
] = pd.DataFrame(pres_tuples, index=pres_lookup.index)
pres_lookup["president_alignment_score"] = pres_lookup["president_alignment_score"].astype("float64")
pres_lookup["president_election_year"] = pres_lookup["president_election_year"].astype("int64")
pres_lookup["president_mandate_year"] = (
    pres_lookup["year"] - pres_lookup["president_election_year"]
).astype("int64")

panel = panel.merge(pres_lookup, on=["year", "month"], how="left")

panel["mayor_president_alignment"] = (
    panel["mayor_alignment"] + " / " + panel["president_alignment"]
)
panel["same_alignment"] = panel["mayor_alignment"] == panel["president_alignment"]

# 7. Spatial join with nearest active INMET weather station per (year, month)
climate_panel = _assign_nearest_climate(geo, inmet)
panel = panel.merge(
    climate_panel,
    on=["ibge_municipality_code", "year", "month"],
    how="left",
)

# 8. Save unified panel
panel.to_parquet(output_file, index=False)
log(
    f"Saved unified panel with {len(panel)} rows and {len(panel.columns)} columns to {output_file}"
)
log("FINISHED DATA UNIFICATION")