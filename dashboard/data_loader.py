from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.paths import PROCESSED_DATA_DIR

AREA_COL_CANDIDATES = [
    "deforestation_area_km2",
    "area_km2",
    "areamunkm",
    "area",
    "deforestation_km2",
]


def _find_first_parquet(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists() and path.is_file():
            return path
    return None


@st.cache_data(show_spinner=False)
def load_unified_panel() -> pd.DataFrame:
    """Carrega o painel integrado otimizado em memória (tipos compactos)."""
    panel_path = PROCESSED_DATA_DIR / "unified" / "unified_panel.parquet"
    if panel_path is None:
        return pd.DataFrame()

    df = pd.read_parquet(panel_path)

    cat_cols = [
        "uf",
        "biomes",
        "mayor_party_acronym",
        "mayor_alignment",
        "president_name",
        "president_party_acronym",
        "president_alignment",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("string").fillna("N/A").astype("category")

    if "ibge_municipality_code" in df.columns:
        df["ibge_municipality_code"] = (
            df["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
        )

    for int_col in [
        "year",
        "month",
        "mayor_election_year",
        "mayor_mandate_year",
        "president_election_year",
        "president_mandate_year",
    ]:
        if int_col in df.columns:
            df[int_col] = pd.to_numeric(df[int_col], errors="coerce").astype("Int16")

    return df


@st.cache_data(show_spinner=False)
def load_simplified_geojson(tolerance: float = 0.015) -> dict:
    """Carrega e simplifica o GeoJSON municipal para renderização rápida no navegador."""
    geo_candidates = [
        PROCESSED_DATA_DIR / "geo" / "municipios.geojson",
        PROCESSED_DATA_DIR / "municipios.geojson",
    ]
    geo_path = next((p for p in geo_candidates if p.exists()), None)
    if geo_path is None:
        return {"type": "FeatureCollection", "features": []}

    try:
        import geopandas as gpd

        gdf = gpd.read_file(geo_path)
        if "ibge_municipality_code" not in gdf.columns:
            code_col = next(
                (
                    c
                    for c in gdf.columns
                    if "CD_MUN" in c.upper() or "IBGE" in c.upper() or "GEOCOD" in c.upper()
                ),
                None,
            )
            if code_col:
                gdf["ibge_municipality_code"] = (
                    gdf[code_col].astype(str).str.strip().str.zfill(7)
                )
        else:
            gdf["ibge_municipality_code"] = (
                gdf["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
            )

        keep_cols = [c for c in ["ibge_municipality_code", "geometry"] if c in gdf.columns]
        gdf = gdf[keep_cols].copy()
        gdf["geometry"] = gdf["geometry"].simplify(tolerance=tolerance, preserve_topology=True)
        return json.loads(gdf.to_json())
    except Exception:
        return json.loads(geo_path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_deforestation_data() -> pd.DataFrame:
    """Carrega dados de desmatamento do INPE ou usa o painel integrado com coordenadas."""
    inpe_path = _find_first_parquet(
        [
            PROCESSED_DATA_DIR / "inpe" / "inpe.parquet",
            PROCESSED_DATA_DIR / "inpe" / "deter.parquet",
            PROCESSED_DATA_DIR / "inpe" / "prodes.parquet",
            PROCESSED_DATA_DIR / "deforestation.parquet",
        ]
    )
    if inpe_path is not None:
        df = pd.read_parquet(inpe_path)
        if "deforestation_area_km2" not in df.columns:
            found = next((c for c in AREA_COL_CANDIDATES if c in df.columns), None)
            if found:
                df["deforestation_area_km2"] = pd.to_numeric(df[found], errors="coerce")

        if "deforestation_area_km2" in df.columns:
            # Enriquece com UF, bioma e centróides se não existirem no arquivo isolado
            panel = load_unified_panel()
            if not panel.empty and "ibge_municipality_code" in df.columns:
                df["ibge_municipality_code"] = (
                    df["ibge_municipality_code"].astype(str).str.strip().str.zfill(7)
                )
                geo_cols = [
                    c
                    for c in ["ibge_municipality_code", "uf", "biomes", "centroid_lat", "centroid_lon"]
                    if c in panel.columns and (c == "ibge_municipality_code" or c not in df.columns)
                ]
                if len(geo_cols) > 1:
                    lookup = panel[geo_cols].drop_duplicates(subset=["ibge_municipality_code"])
                    df = df.merge(lookup, on="ibge_municipality_code", how="left")
            return df

    return load_unified_panel()


@st.cache_data(show_spinner=False)
def load_climate_data() -> pd.DataFrame:
    """Carrega dados meteorológicos do INMET enriquecidos com metadados das estações."""
    inmet_dir = PROCESSED_DATA_DIR / "inmet"
    inmet_path = _find_first_parquet(
        [
            inmet_dir / "inmet.parquet",
            PROCESSED_DATA_DIR / "inmet.parquet",
        ]
    )
    if inmet_path is None:
        return pd.DataFrame()

    df = pd.read_parquet(inmet_path)

    rename_map = {
        "TEMPERATURA DO AR - BULBO SECO, HORARIA (°C)": "temp_c",
        "UMIDADE RELATIVA DO AR, HORARIA (%)": "humidity_pct",
        "PRECIPITAÇÃO TOTAL, HORÁRIO (mm)": "precip_mm",
        "RADIACAO GLOBAL (Kj/m²)": "radiation_kj_m2",
        "ANO": "year",
        "MES": "month",
        "LATITUDE": "latitude",
        "LONGITUDE": "longitude",
        "ALTITUDE": "altitude",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    for int_col in ["year", "month"]:
        if int_col in df.columns:
            df[int_col] = pd.to_numeric(df[int_col], errors="coerce").astype("Int16")

    meta_path = inmet_dir / "metadata.json"
    if meta_path.exists() and {"latitude", "longitude"}.issubset(df.columns):
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_rows = []
        for stem, meta in raw_meta.items():
            lat = pd.to_numeric(str(meta.get("LATITUDE", "")).replace(",", "."), errors="coerce")
            lon = pd.to_numeric(str(meta.get("LONGITUDE", "")).replace(",", "."), errors="coerce")
            if pd.notna(lat) and pd.notna(lon):
                meta_rows.append(
                    {
                        "lat_key": round(float(lat), 4),
                        "lon_key": round(float(lon), 4),
                        "station_name": meta.get("ESTACAO", stem),
                        "uf": meta.get("UF", "N/A"),
                    }
                )
        if meta_rows:
            lookup = pd.DataFrame(meta_rows).drop_duplicates(subset=["lat_key", "lon_key"])
            df["lat_key"] = df["latitude"].round(4)
            df["lon_key"] = df["longitude"].round(4)
            df = df.merge(lookup, on=["lat_key", "lon_key"], how="left").drop(
                columns=["lat_key", "lon_key"]
            )

    if "station_name" not in df.columns:
        df["station_name"] = df.get("ESTACAO_ARQUIVO", "Estação INMET")
    df["station_name"] = df["station_name"].fillna("Estação INMET")

    if "uf" not in df.columns:
        df["uf"] = "N/A"
    df["uf"] = df["uf"].fillna("N/A")

    return df


@st.cache_data(show_spinner=False)
def load_elections_data() -> pd.DataFrame:
    """Carrega dados eleitorais do TSE enriquecidos com UF, bioma e centróides municipais."""
    tse_path = _find_first_parquet(
        [
            PROCESSED_DATA_DIR / "tse" / "tse.parquet",
            PROCESSED_DATA_DIR / "tse.parquet",
        ]
    )
    if tse_path is None:
        return load_unified_panel()

    df = pd.read_parquet(tse_path)
    if "ANO" in df.columns and "year" not in df.columns:
        df["year"] = pd.to_numeric(df["ANO"], errors="coerce").astype("Int16")

    panel = load_unified_panel()
    if not panel.empty and "municipality_name" in df.columns:
        geo_cols = [
            c
            for c in ["municipality_name", "uf", "biomes", "centroid_lat", "centroid_lon"]
            if c in panel.columns and (c == "municipality_name" or c not in df.columns)
        ]
        if len(geo_cols) > 1:
            lookup = (
                panel[geo_cols]
                .assign(_muni_key=panel["municipality_name"].astype(str).str.strip().str.upper())
                .drop_duplicates(subset=["_muni_key"])
                .drop(columns=["municipality_name"])
            )
            df["_muni_key"] = df["municipality_name"].astype(str).str.strip().str.upper()
            df = df.merge(lookup, on="_muni_key", how="left").drop(columns=["_muni_key"])

    return df