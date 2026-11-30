import unicodedata
import geopandas as gpd
import pandas as pd

from src.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.logger import log

log("BEGAN GEO PREPROCESSING", begin=True)

# Data paths
raw_geo_dir = RAW_DATA_DIR / "geo"
if not raw_geo_dir.exists():
    log("Could not find raw geo directory")

processed_geo_dir = PROCESSED_DATA_DIR / "geo"
if not processed_geo_dir.exists():
    processed_geo_dir.mkdir(parents=True)
    log("Creating processed geo directory")

output_parquet = processed_geo_dir / "municipios.parquet"
output_geojson = processed_geo_dir / "municipios.geojson"

IBGE_UF_PREFIX = {
    "11": "RO", "12": "AC", "13": "AM", "14": "RR", "15": "PA", "16": "AP", "17": "TO",
    "21": "MA", "22": "PI", "23": "CE", "24": "RN", "25": "PB", "26": "PE", "27": "AL",
    "28": "SE", "29": "BA", "31": "MG", "32": "ES", "33": "RJ", "35": "SP", "41": "PR",
    "42": "SC", "43": "RS", "50": "MS", "51": "MT", "52": "GO", "53": "DF",
}

COLUMN_MAP = {
    "GEOCODIGO": "ibge_municipality_code",
    "CD_GEOCMU": "ibge_municipality_code",
    "NOME": "municipality_name",
    "NM_MUNICIP": "municipality_name",
}


def _normalize_text(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", str(text))
    return "".join(c for c in nfkd if not unicodedata.combining(c)).strip().upper()


shp_files = sorted(
    p for p in raw_geo_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".shp"
)

gdfs = []
processed_count = 0

try:
    for input_file in shp_files:
        gdf = gpd.read_file(input_file)

        geom_col = gdf.geometry.name
        new_cols = {
            c: ("geometry" if c == geom_col else str(c).strip().upper())
            for c in gdf.columns
        }
        gdf = gdf.rename(columns=new_cols).set_geometry("geometry")
        gdf = gdf.rename(columns=COLUMN_MAP)

        name_lower = input_file.stem.lower()
        if "cerrado" in name_lower:
            biome = "Cerrado"
        elif "amazon" in name_lower or "amz" in name_lower:
            biome = "Amazônia"
        else:
            biome = "Outro"

        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4674")
        gdf = gdf.to_crs("EPSG:4326")

        gdf["ibge_municipality_code"] = (
            gdf["ibge_municipality_code"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(7)
        )
        gdf["municipality_name"] = gdf["municipality_name"].astype(str).str.strip()
        gdf["municipality_name_norm"] = gdf["municipality_name"].apply(_normalize_text)
        gdf["uf"] = gdf["ibge_municipality_code"].str[:2].map(IBGE_UF_PREFIX).fillna("")
        gdf["biome"] = biome

        gdf = gdf[
            [
                "ibge_municipality_code",
                "municipality_name",
                "municipality_name_norm",
                "uf",
                "biome",
                "geometry",
            ]
        ].copy()

        gdfs.append(gdf)
        processed_count += 1
        log(f"Loaded {input_file.name} ({biome}): {len(gdf)} municipalities")

    if gdfs:
        combined = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True), crs="EPSG:4326")

        biomes_per_mun = (
            combined.groupby("ibge_municipality_code")["biome"]
            .apply(lambda s: " / ".join(sorted(set(s))))
            .reset_index()
            .rename(columns={"biome": "biomes"})
        )

        combined = (
            combined.drop(columns=["biome"])
            .drop_duplicates(subset=["ibge_municipality_code"])
            .merge(biomes_per_mun, on="ibge_municipality_code", how="left")
        )

        projected = combined.to_crs("EPSG:5880")
        combined["area_mun_km2"] = (projected.geometry.area / 1e6).astype("float64")
        centroids = projected.geometry.centroid.to_crs("EPSG:4326")
        combined["centroid_lon"] = centroids.x.astype("float64")
        combined["centroid_lat"] = centroids.y.astype("float64")

        df_tabular = pd.DataFrame(combined.drop(columns=["geometry"]))
        df_tabular.to_parquet(output_parquet, index=False)

        combined["geometry"] = combined["geometry"].simplify(
            tolerance=0.005, preserve_topology=True
        )
        combined.to_file(output_geojson, driver="GeoJSON")

        log(
            f"{processed_count} files compiled -> {len(combined)} unique municipalities saved"
        )
finally:
    log("FINISHED GEO PREPROCESSING")