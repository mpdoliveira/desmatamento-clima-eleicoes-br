from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

AggregationMode = Literal["mean", "sum"]


@dataclass(frozen=True)
class MetricSpec:
    column: str
    label: str
    short_label: str
    unit: str
    default_agg: AggregationMode
    colorscale: str


CLIMATE_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec(
        column="temp_c",
        label="Temperatura Média do Ar (°C)",
        short_label="Temperatura",
        unit="°C",
        default_agg="mean",
        colorscale="RdYlBu_r",
    ),
    MetricSpec(
        column="humidity_pct",
        label="Umidade Relativa Média (%)",
        short_label="Umidade Relativa",
        unit="%",
        default_agg="mean",
        colorscale="YlGnBu",
    ),
    MetricSpec(
        column="precip_mm",
        label="Precipitação Acumulada (mm)",
        short_label="Precipitação",
        unit="mm",
        default_agg="sum",
        colorscale="Blues",
    ),
    MetricSpec(
        column="radiation_kj_m2",
        label="Radiação Global Acumulada (kJ/m²)",
        short_label="Radiação Global",
        unit="kJ/m²",
        default_agg="sum",
        colorscale="YlOrRd",
    ),
)

CLIMATE_METRIC_MAP: dict[str, MetricSpec] = {spec.column: spec for spec in CLIMATE_METRICS}

ALIGNMENT_LABELS: dict[str, str] = {
    "far_left": "Extrema-Esquerda",
    "left": "Esquerda",
    "center_left": "Centro-Esquerda",
    "center": "Centro",
    "center_right": "Centro-Direita",
    "right": "Direita",
    "far_right": "Extrema-Direita",
    "other": "Outros / Não Classificado",
}

ALIGNMENT_ORDER: list[str] = [
    "Extrema-Esquerda",
    "Esquerda",
    "Centro-Esquerda",
    "Centro",
    "Centro-Direita",
    "Direita",
    "Extrema-Direita",
    "Outros / Não Classificado",
]

ALIGNMENT_COLORS: dict[str, str] = {
    "Extrema-Esquerda": "#7f0000",
    "Esquerda": "#d32f2f",
    "Centro-Esquerda": "#ef9a9a",
    "Centro": "#9e9e9e",
    "Centro-Direita": "#90caf9",
    "Direita": "#1565c0",
    "Extrema-Direita": "#0d2a6e",
    "Outros / Não Classificado": "#b0bec5",
}

BLOC_MAP: dict[str, str] = {
    "far_left": "Esquerda",
    "left": "Esquerda",
    "center_left": "Esquerda",
    "center": "Centro",
    "center_right": "Direita",
    "right": "Direita",
    "far_right": "Direita",
    "other": "Outros",
}

MONTH_NAMES: dict[int, str] = {
    1: "Jan",
    2: "Fev",
    3: "Mar",
    4: "Abr",
    5: "Mai",
    6: "Jun",
    7: "Jul",
    8: "Ago",
    9: "Set",
    10: "Out",
    11: "Nov",
    12: "Dez",
}

MUNICIPAL_ELECTION_YEARS: frozenset[int] = frozenset({2000, 2004, 2008, 2012, 2016, 2020, 2024})
GENERAL_ELECTION_YEARS: frozenset[int] = frozenset({2002, 2006, 2010, 2014, 2018, 2022, 2026})

THERMO_HYDRIC_ORDER: list[str] = [
    "Quente & Seco (ΔT≥0, ΔUR<0)",
    "Quente & Úmido (ΔT≥0, ΔUR≥0)",
    "Ameno & Seco (ΔT<0, ΔUR<0)",
    "Ameno & Úmido (ΔT<0, ΔUR≥0)",
]
