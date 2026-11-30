import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR
from src.logger import log

log("BEGAN INPE PREPROCESSING", begin=True)

# Data paths
raw_inpe_dir = RAW_DATA_DIR / "inpe"
if not raw_inpe_dir.exists():
    log("Could not find raw data")

processed_inpe_dir = PROCESSED_DATA_DIR / "inpe"
if not processed_inpe_dir.exists():
    processed_inpe_dir.mkdir(parents=True)
    log("Creating processed directory")

output_file = processed_inpe_dir / "inpe.parquet"

# For each raw data (recursive in case extracted into biome subfolders)
shp_files = sorted(
    p for p in raw_inpe_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".shp"
)

# CLEAN AND GROUP DETER ALERTS

writer = None
processed_count = 0

try:
    for input_file in shp_files:

        # Open raw shapefile attribute table (ignores polygon geometries for speed and low RAM)
        df = pd.DataFrame(gpd.read_file(input_file, ignore_geometry=True))

        df.columns = pd.Index([str(c).strip().upper() for c in df.columns])

        COLUMN_MAP = {
            "FID": "fid",
            "CLASSNAME": "alert_class",
            "QUADRANT": "quadrant",
            "PATH_ROW": "path_row",
            "VIEW_DATE": "view_date",
            "SENSOR": "sensor",
            "SATELLITE": "satellite",
            "AREAUCKM": "uc_area_km2",
            "UC": "conservation_unit",
            "AREAMUNKM": "area_km2",
            "MUNICIPALI": "municipality_name",
            "MUNICIPALITY": "municipality_name",
            "GEOCODIBGE": "ibge_municipality_code",
            "UF": "uf",
            "AREATOTKM": "total_alert_area_km2",
            "PUBLISH_MO": "publish_month",
            "PUBLISH_MONTH": "publish_month",
        }

        df = df.rename(columns=COLUMN_MAP)

        # Remove unnecessary columns (never use total_alert_area_km2 / areatotkm for sums)
        df = df.drop(
            columns=[
                c
                for c in df.columns
                if c
                not in [
                    "view_date",
                    "alert_class",
                    "area_km2",
                    "ibge_municipality_code",
                    "municipality_name",
                    "uf",
                ]
            ],
            errors="ignore",
        )

        # Identify biome from filename or parent folder
        path_lower = str(input_file).lower()
        if "cerrado" in path_lower:
            biome = "Cerrado"
        elif "amz" in path_lower or "amazon" in path_lower or "deter_public" in path_lower:
            biome = "Amazônia"
        else:
            biome = "Outro"

        # Parse view_date into month and year
        dt = pd.to_datetime(df["view_date"], format="mixed", errors="coerce")
        df["month"] = dt.dt.month
        df["year"] = dt.dt.year
        df = df.drop(columns=["view_date"])

        df = df.dropna(subset=["month", "year", "ibge_municipality_code"]).copy()

        # Standardize strings and numeric types before grouping
        df["month"] = df["month"].astype("int64")
        df["year"] = df["year"].astype("int64")
        df["ibge_municipality_code"] = (
            df["ibge_municipality_code"]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
            .str.zfill(7)
        )
        df["uf"] = df["uf"].fillna("").astype(str).str.strip().str.upper()
        df["municipality_name"] = df["municipality_name"].fillna("").astype(str).str.strip()
        df["alert_class"] = (
            df["alert_class"].fillna("UNKNOWN").astype(str).str.strip().str.upper()
        )
        df["area_km2"] = (
            pd.to_numeric(df["area_km2"], errors="coerce").fillna(0.0).astype("float64")
        )
        df["biome"] = biome

        # Group by year, month, biome, municipality, and alert class
        df = df.groupby(
            [
                "year",
                "month",
                "biome",
                "uf",
                "ibge_municipality_code",
                "municipality_name",
                "alert_class",
            ],
            as_index=False,
        ).agg(
            area_km2=("area_km2", "sum"),
            alert_count=("area_km2", "count"),
        )

        # Enforce consistent schema types across files
        df["year"] = df["year"].astype("int64")
        df["month"] = df["month"].astype("int64")
        df["area_km2"] = df["area_km2"].astype("float64")
        df["alert_count"] = df["alert_count"].astype("int64")

        table = pa.Table.from_pandas(df, preserve_index=False)

        if writer is None:
            writer = pq.ParquetWriter(output_file, table.schema)
        else:
            table = table.cast(writer.schema)

        writer.write_table(table=table)
        processed_count += 1

        # Free DataFrames from memory right away
        del df, table
finally:
    log(f"{processed_count} files successfully compiled")

    if writer is not None:
        writer.close()

    log("FINISHED INPE PREPROCESSING")