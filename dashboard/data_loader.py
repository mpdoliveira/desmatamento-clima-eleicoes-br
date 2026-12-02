from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import geopandas as gpd
import pandas as pd
import streamlit as st

from src.paths import PROCESSED_DATA_DIR

_MUNICIPALITY_ALIASES = {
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
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).upper()
    s = re.sub(r"[^A-Z0-9]+", " ", s).strip()
    s = re.sub(r"\bD\s+([AEIOU])", r"D\1", s)
    return _MUNICIPALITY_ALIASES.get((uf, s), s)


def _find_first_file(candidates: list[Path]) -> Path | None:
    return next((p for p in candidates if p.exists() and p.is_file()), None)


@st.cache_data(show_spinner=False)
def load_geo_lookup() -> pd.DataFrame:
    geo_path = PROCESSED_DATA_DIR / "geo" / "municipios.parquet"
    if not geo_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(geo_path)
    df["ibge_municipality_code"] = df["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
    for col in ("uf", "biomes"):
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("N/A").astype("category")
    for col in ("area_mun_km2", "centroid_lon", "centroid_lat"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    return df


@st.cache_data(show_spinner=False)
def load_unified_panel() -> pd.DataFrame:
    panel_path = PROCESSED_DATA_DIR / "unified" / "unified_panel.parquet"
    if not panel_path.exists():
        return pd.DataFrame()

    df = pd.read_parquet(panel_path)

    if "ibge_municipality_code" in df.columns:
        df["ibge_municipality_code"] = df["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)

    cat_cols = (
        "uf",
        "biomes",
        "mayor_party_acronym",
        "mayor_alignment",
        "president_name",
        "president_party_acronym",
        "president_alignment",
        "mayor_president_alignment",
        "station_id",
    )
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("N/A").astype("category")

    int_cols = (
        "year",
        "month",
        "mayor_election_year",
        "mayor_election_month",
        "mayor_mandate_year",
        "president_election_year",
        "president_mandate_year",
    )
    for col in int_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")

    if "alert_count" in df.columns:
        df["alert_count"] = pd.to_numeric(df["alert_count"], errors="coerce").fillna(0).astype("int32")

    float_cols = (
        "area_mun_km2",
        "centroid_lon",
        "centroid_lat",
        "deforestation_area_km2",
        "burn_scar_area_km2",
        "degradation_area_km2",
        "deforestation_pct",
        "deforestation_rel_hist",
        "deforestation_zscore",
        "mayor_alignment_score",
        "president_alignment_score",
        "station_distance_km",
        "temp_c",
        "humidity_pct",
        "precip_mm",
        "radiation_kj_m2",
    )
    for col in float_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    return df


@st.cache_data(show_spinner=False)
def load_municipios_geo(tolerance: float = 0.012) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    geo_path = _find_first_file(
        [
            PROCESSED_DATA_DIR / "geo" / "municipios.geojson",
            PROCESSED_DATA_DIR / "municipios.geojson",
        ]
    )
    if geo_path is None:
        empty = gpd.GeoDataFrame(columns=["ibge_municipality_code", "uf", "geometry"], crs="EPSG:4326")
        return empty, empty

    gdf = gpd.read_file(geo_path)
    if "ibge_municipality_code" not in gdf.columns:
        code_col = next(
            (c for c in gdf.columns if "CD_" in c.upper() or "IBGE" in c.upper() or "GEOCOD" in c.upper()),
            None,
        )
        if code_col:
            gdf["ibge_municipality_code"] = gdf[code_col].astype(str).str.strip().str.zfill(7)
    else:
        gdf["ibge_municipality_code"] = gdf["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)

    if "uf" not in gdf.columns:
        gdf["uf"] = ""

    keep_cols = [c for c in ("ibge_municipality_code", "uf", "geometry") if c in gdf.columns]
    mun_gdf = gdf[keep_cols].copy()
    mun_gdf["geometry"] = mun_gdf["geometry"].simplify(tolerance=tolerance, preserve_topology=True)

    uf_gdf = mun_gdf[["uf", "geometry"]].dissolve(by="uf").reset_index()
    return mun_gdf, uf_gdf


@st.cache_data(show_spinner=False)
def load_simplified_geojson(tolerance: float = 0.015) -> dict:
    mun_gdf, _ = load_municipios_geo(tolerance=tolerance)
    if mun_gdf.empty:
        return {"type": "FeatureCollection", "features": []}
    return json.loads(mun_gdf[["ibge_municipality_code", "geometry"]].to_json())


@st.cache_data(show_spinner=False)
def load_deforestation_data() -> pd.DataFrame:
    inpe_path = _find_first_file(
        [
            PROCESSED_DATA_DIR / "inpe" / "inpe.parquet",
            PROCESSED_DATA_DIR / "inpe" / "deter.parquet",
            PROCESSED_DATA_DIR / "inpe.parquet",
        ]
    )
    if inpe_path is None:
        return pd.DataFrame()

    df = pd.read_parquet(inpe_path)
    if "ibge_municipality_code" in df.columns:
        df["ibge_municipality_code"] = df["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)

    if "area_km2" in df.columns:
        df["area_km2"] = pd.to_numeric(df["area_km2"], errors="coerce").fillna(0.0).astype("float32")
    if "deforestation_area_km2" not in df.columns and "area_km2" in df.columns:
        df["deforestation_area_km2"] = df["area_km2"]

    for col in ("year", "month"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")

    if "alert_count" in df.columns:
        df["alert_count"] = pd.to_numeric(df["alert_count"], errors="coerce").fillna(0).astype("int32")

    geo_df = load_geo_lookup()
    if not geo_df.empty and "ibge_municipality_code" in df.columns:
        attach_cols = [
            c
            for c in ("ibge_municipality_code", "area_mun_km2", "centroid_lat", "centroid_lon", "biomes")
            if c in geo_df.columns and (c == "ibge_municipality_code" or c not in df.columns)
        ]
        if len(attach_cols) > 1:
            df = df.merge(
                geo_df[attach_cols].drop_duplicates(subset=["ibge_municipality_code"]),
                on="ibge_municipality_code",
                how="left",
            )

    for col in ("biome", "biomes", "uf", "alert_class"):
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("N/A").astype("category")

    return df


@st.cache_data(show_spinner=False)
def load_climate_data() -> pd.DataFrame:
    inmet_dir = PROCESSED_DATA_DIR / "inmet"
    inmet_path = _find_first_file(
        [
            inmet_dir / "inmet.parquet",
            PROCESSED_DATA_DIR / "inmet.parquet",
        ]
    )
    if inmet_path is None:
        return pd.DataFrame()

    df = pd.read_parquet(inmet_path)
    legacy_map = {
        "ANO": "year",
        "MES": "month",
        "LATITUDE": "latitude",
        "LONGITUDE": "longitude",
    }
    df = df.rename(columns={k: v for k, v in legacy_map.items() if k in df.columns})

    for col in ("year", "month"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")

    for col in ("temp_c", "humidity_pct", "precip_mm", "radiation_kj_m2", "latitude", "longitude"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")

    meta_path = inmet_dir / "metadata.json"
    if meta_path.exists():
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        by_id: dict[str, dict[str, str]] = {}
        by_coord: dict[tuple[float, float], dict[str, str]] = {}
        for stem, meta in raw_meta.items():
            wmo = str(meta.get("CODIGO (WMO)", stem)).strip()
            info = {
                "station_name": str(meta.get("ESTACAO") or meta.get("ESTAÇÃO") or stem).strip(),
                "uf": str(meta.get("UF") or "N/A").strip().upper(),
                "region": str(meta.get("REGIAO") or meta.get("REGIÃO") or "N/A").strip().upper(),
            }
            by_id.setdefault(wmo, info)
            lat = pd.to_numeric(str(meta.get("LATITUDE", "")).replace(",", "."), errors="coerce")
            lon = pd.to_numeric(str(meta.get("LONGITUDE", "")).replace(",", "."), errors="coerce")
            if pd.notna(lat) and pd.notna(lon):
                by_coord.setdefault((round(float(lat), 4), round(float(lon), 4)), info)

        if "station_id" in df.columns:
            st_ids = df["station_id"].astype(str).str.strip()
            meta_df = pd.DataFrame.from_dict(by_id, orient="index").reset_index().rename(columns={"index": "_sid"})
            df = df.assign(_sid=st_ids).merge(meta_df, on="_sid", how="left").drop(columns=["_sid"])

        if ("uf" not in df.columns or df["uf"].isna().any()) and {"latitude", "longitude"}.issubset(df.columns):
            coord_df = pd.DataFrame(
                [
                    {"_lat": k[0], "_lon": k[1], "_sname": v["station_name"], "_uf": v["uf"], "_reg": v["region"]}
                    for k, v in by_coord.items()
                ]
            )
            if not coord_df.empty:
                df = (
                    df.assign(_lat=df["latitude"].round(4), _lon=df["longitude"].round(4))
                    .merge(coord_df, on=["_lat", "_lon"], how="left")
                    .drop(columns=["_lat", "_lon"])
                )
                for dst, src in (("station_name", "_sname"), ("uf", "_uf"), ("region", "_reg")):
                    if dst not in df.columns:
                        df[dst] = df[src]
                    else:
                        df[dst] = df[dst].fillna(df[src])
                df = df.drop(columns=["_sname", "_uf", "_reg"], errors="ignore")

    if "station_name" not in df.columns:
        df["station_name"] = df["station_id"].astype(str) if "station_id" in df.columns else "Estação INMET"
    else:
        fallback_name = df["station_id"].astype(str) if "station_id" in df.columns else "Estação INMET"
        df["station_name"] = df["station_name"].fillna(fallback_name)

    for col in ("station_id", "station_name", "uf", "region"):
        if col not in df.columns:
            df[col] = "N/A"
        df[col] = df[col].astype("string").fillna("N/A").astype("category")

    return df


@st.cache_data(show_spinner=False)
def load_elections_data() -> pd.DataFrame:
    tse_path = _find_first_file(
        [
            PROCESSED_DATA_DIR / "tse" / "tse.parquet",
            PROCESSED_DATA_DIR / "tse.parquet",
        ]
    )
    if tse_path is None:
        return pd.DataFrame()

    df = pd.read_parquet(tse_path)
    if "ANO" in df.columns and "year" not in df.columns:
        df["year"] = df["ANO"]

    for col in ("year", "election_year", "election_month"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int16")

    if "alignment_score" in df.columns:
        df["alignment_score"] = pd.to_numeric(df["alignment_score"], errors="coerce").astype("float32")

    geo_df = load_geo_lookup()
    if not geo_df.empty and {"uf", "municipality_name"}.issubset(df.columns):
        geo_lookup = geo_df.copy()
        geo_lookup["_uf_key"] = geo_lookup["uf"].astype(str).str.strip().str.upper()
        geo_lookup["_muni_key"] = [
            _clean_muni_key(u, n) for u, n in zip(geo_lookup["_uf_key"], geo_lookup["municipality_name"])
        ]
        geo_lookup = geo_lookup.drop_duplicates(subset=["_uf_key", "_muni_key"])[
            ["_uf_key", "_muni_key", "ibge_municipality_code", "biomes", "centroid_lat", "centroid_lon"]
        ]

        df["_uf_key"] = df["uf"].astype(str).str.strip().str.upper()
        df["_muni_key"] = [
            _clean_muni_key(u, n) for u, n in zip(df["_uf_key"], df["municipality_name"])
        ]
        df = df.merge(geo_lookup, on=["_uf_key", "_muni_key"], how="left").drop(columns=["_uf_key", "_muni_key"])

    for col in ("uf", "biomes", "party_acronym", "alignment"):
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("N/A").astype("category")

    return df
