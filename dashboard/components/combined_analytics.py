from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

from dashboard.models import (
    ALIGNMENT_LABELS,
    BLOC_MAP,
    GENERAL_ELECTION_YEARS,
    MONTH_NAMES,
    MUNICIPAL_ELECTION_YEARS,
    THERMO_HYDRIC_ORDER,
)

ELECTION_TYPE_ORDER: list[str] = [
    "Ano Não Eleitoral",
    "Eleição Municipal",
    "Eleição Geral",
]

ELECTION_TYPE_COLORS: dict[str, str] = {
    "Ano Não Eleitoral": "#64748b",
    "Eleição Municipal": "#d97706",
    "Eleição Geral": "#0f766e",
}

ALIGN_STATUS_COLORS: dict[str, str] = {
    "Alinhado": "#1565c0",
    "Oposição": "#c62828",
}

CLIMATE_ZSCORE_COLS: tuple[str, ...] = (
    "temp_c",
    "humidity_pct",
    "precip_mm",
    "radiation_kj_m2",
)


def _sig_badge(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "N/A"
    if p < 0.001:
        return "p < 0.001 (***)"
    if p < 0.01:
        return f"p = {p:.3f} (**)"
    if p < 0.05:
        return f"p = {p:.3f} (*)"
    return f"p = {p:.3f} (ns)"


def _safe_mannwhitney(a: pd.Series, b: pd.Series) -> float | None:
    va = pd.to_numeric(a, errors="coerce").dropna().to_numpy()
    vb = pd.to_numeric(b, errors="coerce").dropna().to_numpy()
    if len(va) < 10 or len(vb) < 10:
        return None
    if np.all(va == va[0]) and np.all(vb == vb[0]) and va[0] == vb[0]:
        return 1.0
    try:
        _, p = stats.mannwhitneyu(va, vb, alternative="two-sided")
        return float(p)
    except ValueError:
        return None


def _safe_kruskal(groups: list[np.ndarray]) -> tuple[float | None, float | None]:
    valid_groups = [g[~np.isnan(g)] for g in groups if len(g[~np.isnan(g)]) >= 10]
    if len(valid_groups) < 2:
        return None, None
    try:
        h, p = stats.kruskal(*valid_groups)
        return float(h), float(p)
    except ValueError:
        return None, None


def _classify_election_year(year: int) -> str:
    if year in MUNICIPAL_ELECTION_YEARS:
        return "Eleição Municipal"
    if year in GENERAL_ELECTION_YEARS:
        return "Eleição Geral"
    return "Ano Não Eleitoral"


def _assign_thermo_hydric_regime(df: pd.DataFrame) -> pd.Series:
    if not {"temp_c_zscore", "humidity_pct_zscore"}.issubset(df.columns):
        return pd.Series(pd.NA, index=df.index, dtype="object")
    tz = df["temp_c_zscore"]
    hz = df["humidity_pct_zscore"]
    valid = tz.notna() & hz.notna()
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    out.loc[valid & (tz >= 0) & (hz < 0)] = THERMO_HYDRIC_ORDER[0]
    out.loc[valid & (tz >= 0) & (hz >= 0)] = THERMO_HYDRIC_ORDER[1]
    out.loc[valid & (tz < 0) & (hz < 0)] = THERMO_HYDRIC_ORDER[2]
    out.loc[valid & (tz < 0) & (hz >= 0)] = THERMO_HYDRIC_ORDER[3]
    return out


@st.cache_data(show_spinner=False)
def prepare_combined_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    monthly = df.copy()
    monthly["mayor_align_label"] = (
        monthly["mayor_alignment"].astype(str).map(ALIGNMENT_LABELS).fillna("Outros / Não Classificado")
    )
    monthly["pres_align_label"] = (
        monthly["president_alignment"].astype(str).map(ALIGNMENT_LABELS).fillna("Outros / Não Classificado")
    )

    if "area_mun_km2" in monthly.columns:
        # Exclui micro-polígonos de borda (< 5 km²) no cálculo percentual para evitar distorção de 100%
        safe_area = monthly["area_mun_km2"].where(monthly["area_mun_km2"] >= 5.0)
        monthly["deforestation_pct_clean"] = (
            ((monthly["deforestation_area_km2"] / safe_area) * 100.0)
            .clip(lower=0.0, upper=100.0)
        )
    else:
        monthly["deforestation_pct_clean"] = monthly.get("deforestation_pct", np.nan)

    if "president_mandate_year" not in monthly.columns and "year" in monthly.columns:
        monthly["president_mandate_year"] = ((monthly["year"].astype(int) - 2003) % 4) + 1

    if "year" in monthly.columns:
        years_int = pd.to_numeric(monthly["year"], errors="coerce")
        monthly["election_type"] = years_int.map(
            lambda y: _classify_election_year(int(y)) if pd.notna(y) else "Ano Não Eleitoral"
        )

    if "president_name" in monthly.columns and "year" in monthly.columns:
        pres_bounds = (
            monthly.groupby("president_name", observed=True)["year"]
            .agg(y_min="min", y_max="max")
            .to_dict("index")
        )
        pres_labels = {
            name: (
                f"{name} ({int(b['y_min'])})"
                if int(b["y_min"]) == int(b["y_max"])
                else f"{name} ({int(b['y_min'])}–{int(b['y_max'])})"
            )
            for name, b in pres_bounds.items()
        }
        monthly["president_period"] = monthly["president_name"].astype(str).map(pres_labels)

    clim_keys = ["ibge_municipality_code", "month"] if "month" in monthly.columns else ["ibge_municipality_code"]
    for col in CLIMATE_ZSCORE_COLS:
        if col in monthly.columns:
            grp = monthly.groupby(clim_keys, observed=True)[col]
            m_mean = grp.transform("mean")
            m_std = grp.transform("std").replace(0, np.nan)
            monthly[f"{col}_zscore"] = ((monthly[col] - m_mean) / m_std).astype("float32")

    monthly["thermo_hydric_regime"] = _assign_thermo_hydric_regime(monthly)

    mayor_bloc = monthly["mayor_alignment"].astype(str).str.lower().map(BLOC_MAP).fillna("Outros")
    pres_bloc = monthly["president_alignment"].astype(str).str.lower().map(BLOC_MAP).fillna("Outros")
    monthly["align_bloc_status"] = np.where(
        (mayor_bloc == pres_bloc) & (mayor_bloc != "Outros"),
        "Alinhado",
        "Oposição",
    )
    monthly["align_exact_status"] = np.where(
        monthly["same_alignment"].fillna(False).astype(bool),
        "Alinhado",
        "Oposição",
    )

    group_cols = [
        c
        for c in (
            "ibge_municipality_code",
            "municipality_name",
            "uf",
            "biomes",
            "area_mun_km2",
            "year",
            "election_type",
            "mayor_election_year",
            "mayor_party_acronym",
            "mayor_align_label",
            "mayor_alignment_score",
            "mayor_mandate_year",
            "president_name",
            "president_period",
            "president_party_acronym",
            "pres_align_label",
            "president_alignment_score",
            "president_mandate_year",
            "align_bloc_status",
            "align_exact_status",
        )
        if c in monthly.columns
    ]

    agg_dict: dict[str, tuple[str, str]] = {
        "deforestation_area_km2": ("deforestation_area_km2", "sum"),
    }
    if "alert_count" in monthly.columns:
        agg_dict["alert_count"] = ("alert_count", "sum")
    if "temp_c" in monthly.columns:
        agg_dict["temp_c"] = ("temp_c", "mean")
    if "humidity_pct" in monthly.columns:
        agg_dict["humidity_pct"] = ("humidity_pct", "mean")
    if "precip_mm" in monthly.columns:
        agg_dict["precip_mm"] = ("precip_mm", "sum")
    if "radiation_kj_m2" in monthly.columns:
        agg_dict["radiation_kj_m2"] = ("radiation_kj_m2", "sum")
    if "station_distance_km" in monthly.columns:
        agg_dict["station_distance_km"] = ("station_distance_km", "mean")

    annual = monthly.groupby(group_cols, as_index=False, dropna=False, observed=True).agg(**agg_dict)

    if "area_mun_km2" in annual.columns:
        safe_area_ann = annual["area_mun_km2"].where(annual["area_mun_km2"] >= 5.0)
        annual["deforestation_pct_clean"] = (
            ((annual["deforestation_area_km2"] / safe_area_ann) * 100.0)
            .clip(lower=0.0, upper=100.0)
        )
    else:
        annual["deforestation_pct_clean"] = annual["deforestation_area_km2"]

    mun_hist = annual.groupby("ibge_municipality_code", observed=True)["deforestation_area_km2"].transform("mean")
    annual["deforestation_rel_hist"] = (
        annual["deforestation_area_km2"] / mun_hist.replace(0, np.nan)
    ).fillna(0.0)

    for col in CLIMATE_ZSCORE_COLS:
        if col in annual.columns:
            grp = annual.groupby("ibge_municipality_code", observed=True)[col]
            a_mean = grp.transform("mean")
            a_std = grp.transform("std").replace(0, np.nan)
            annual[f"{col}_zscore"] = ((annual[col] - a_mean) / a_std).astype("float32")

    annual["thermo_hydric_regime"] = _assign_thermo_hydric_regime(annual)
    return annual, monthly


@st.cache_data(show_spinner=False)
def compute_q1_election_analysis(
    monthly_df: pd.DataFrame,
    metric_col: str,
) -> dict[str, pd.DataFrame]:
    needed = ["election_type", "thermo_hydric_regime", metric_col]
    valid = monthly_df.dropna(subset=[c for c in needed if c in monthly_df.columns]).copy()
    if valid.empty:
        return {"strata": pd.DataFrame(), "adjusted": pd.DataFrame(), "monthly": pd.DataFrame()}

    strata_rows = []
    for reg in THERMO_HYDRIC_ORDER:
        reg_df = valid[valid["thermo_hydric_regime"] == reg]
        if reg_df.empty:
            continue
        non_elec = reg_df[reg_df["election_type"] == "Ano Não Eleitoral"][metric_col]
        for etype in ELECTION_TYPE_ORDER:
            sub = reg_df[reg_df["election_type"] == etype][metric_col].dropna()
            if sub.empty:
                continue
            mean_val = float(sub.mean())
            ci95 = float(1.96 * sub.std(ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else 0.0
            p_val = None if etype == "Ano Não Eleitoral" else _safe_mannwhitney(sub, non_elec)
            base_mean = float(non_elec.mean()) if not non_elec.empty else np.nan
            diff_pct = (
                ((mean_val - base_mean) / base_mean) * 100.0
                if pd.notna(base_mean) and base_mean > 0
                else np.nan
            )
            strata_rows.append(
                {
                    "thermo_hydric_regime": reg,
                    "election_type": etype,
                    "n": len(sub),
                    "mean": mean_val,
                    "ci95": ci95,
                    "median": float(sub.median()),
                    "p_value": p_val,
                    "significancia": "Referência" if etype == "Ano Não Eleitoral" else _sig_badge(p_val),
                    "diff_pct": diff_pct,
                }
            )
    strata_df = pd.DataFrame(strata_rows)

    # Padronização direta pelos pesos globais dos regimes de temperatura e umidade
    regime_weights = valid["thermo_hydric_regime"].value_counts(normalize=True).to_dict()
    valid["_reg_mean"] = valid.groupby("thermo_hydric_regime")[metric_col].transform("mean")
    valid["metric_climate_residual"] = valid[metric_col] - valid["_reg_mean"]

    adj_rows = []
    non_elec_res = valid[valid["election_type"] == "Ano Não Eleitoral"]["metric_climate_residual"]
    for etype in ELECTION_TYPE_ORDER:
        sub_all = valid[valid["election_type"] == etype]
        if sub_all.empty:
            continue
        raw_mean = float(sub_all[metric_col].mean())
        sub_strata = strata_df[strata_df["election_type"] == etype]
        weights = sub_strata["thermo_hydric_regime"].map(regime_weights).fillna(0.0)
        w_sum = float(weights.sum())
        adj_mean = float((sub_strata["mean"] * weights).sum() / w_sum) if w_sum > 0 else raw_mean
        p_adj = (
            None
            if etype == "Ano Não Eleitoral"
            else _safe_mannwhitney(sub_all["metric_climate_residual"], non_elec_res)
        )
        adj_rows.append(
            {
                "election_type": etype,
                "n": len(sub_all),
                "raw_mean": raw_mean,
                "climate_adj_mean": adj_mean,
                "residual_mean": float(sub_all["metric_climate_residual"].mean()),
                "significancia_ajustada": "Referência" if etype == "Ano Não Eleitoral" else _sig_badge(p_adj),
            }
        )
    adjusted_df = pd.DataFrame(adj_rows)

    monthly_profile = (
        valid.groupby(["month", "election_type"], as_index=False, observed=True)
        .agg(
            mean=(metric_col, "mean"),
            std=(metric_col, "std"),
            n=(metric_col, "count"),
        )
        .sort_values("month")
    )
    monthly_profile["ci95"] = np.where(
        monthly_profile["n"] > 1,
        1.96 * monthly_profile["std"].fillna(0.0) / np.sqrt(monthly_profile["n"]),
        0.0,
    )
    monthly_profile["month_name"] = monthly_profile["month"].astype(int).map(MONTH_NAMES)

    return {"strata": strata_df, "adjusted": adjusted_df, "monthly": monthly_profile}


@st.cache_data(show_spinner=False)
def compute_q2_presidential_analysis(
    monthly_df: pd.DataFrame,
    metric_col: str,
    min_obs_period: int = 2000,
) -> dict[str, pd.DataFrame]:
    needed = ["president_period", "thermo_hydric_regime", metric_col]
    valid = monthly_df.dropna(subset=[c for c in needed if c in monthly_df.columns]).copy()
    if valid.empty:
        return {"strata": pd.DataFrame(), "tests": pd.DataFrame(), "summary": pd.DataFrame()}

    counts = valid["president_period"].value_counts()
    keep_periods = counts[counts >= min_obs_period].index.tolist()
    if not keep_periods:
        keep_periods = counts.index.tolist()
    valid = valid[valid["president_period"].isin(keep_periods)].copy()

    period_order = (
        valid.groupby("president_period")["year"]
        .min()
        .sort_values()
        .index.tolist()
    )

    strata_rows = []
    test_rows = []
    for reg in THERMO_HYDRIC_ORDER:
        reg_df = valid[valid["thermo_hydric_regime"] == reg]
        if reg_df.empty:
            continue

        groups = [
            reg_df[reg_df["president_period"] == p][metric_col].to_numpy()
            for p in period_order
        ]
        h_stat, p_kw = _safe_kruskal(groups)

        period_means: dict[str, float] = {}
        for p in period_order:
            sub = reg_df[reg_df["president_period"] == p][metric_col].dropna()
            if sub.empty:
                continue
            m_val = float(sub.mean())
            ci95 = float(1.96 * sub.std(ddof=1) / np.sqrt(len(sub))) if len(sub) > 1 else 0.0
            period_means[p] = m_val
            strata_rows.append(
                {
                    "thermo_hydric_regime": reg,
                    "president_period": p,
                    "n": len(sub),
                    "mean": m_val,
                    "ci95": ci95,
                    "median": float(sub.median()),
                    "p_kruskal": p_kw,
                }
            )

        if period_means:
            max_p = max(period_means, key=period_means.get)
            min_p = min(period_means, key=period_means.get)
            test_rows.append(
                {
                    "Perfil Climático (Temp × Umidade)": reg,
                    "Obs. Totais": len(reg_df),
                    "Kruskal-Wallis H": round(h_stat, 2) if h_stat is not None else np.nan,
                    "Significância": _sig_badge(p_kw),
                    "Maior Taxa no Perfil": f"{max_p} ({period_means[max_p]:.3f})",
                    "Menor Taxa no Perfil": f"{min_p} ({period_means[min_p]:.3f})",
                }
            )

    strata_df = pd.DataFrame(strata_rows)
    tests_df = pd.DataFrame(test_rows)

    regime_weights = valid["thermo_hydric_regime"].value_counts(normalize=True).to_dict()
    summary_rows = []
    for p in period_order:
        sub_p = valid[valid["president_period"] == p]
        raw_mean = float(sub_p[metric_col].mean())
        sub_st = strata_df[strata_df["president_period"] == p]
        weights = sub_st["thermo_hydric_regime"].map(regime_weights).fillna(0.0)
        w_sum = float(weights.sum())
        adj_mean = float((sub_st["mean"] * weights).sum() / w_sum) if w_sum > 0 else raw_mean
        summary_rows.append(
            {
                "president_period": p,
                "n": len(sub_p),
                "raw_mean": raw_mean,
                "climate_adj_mean": adj_mean,
                "temp_z_mean": float(sub_p["temp_c_zscore"].mean()),
                "hum_z_mean": float(sub_p["humidity_pct_zscore"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    return {"strata": strata_df, "tests": tests_df, "summary": summary_df}


@st.cache_data(show_spinner=False)
def compute_q3_alignment_analysis(
    monthly_df: pd.DataFrame,
    metric_col: str,
    status_col: str,
    mandate_col: str,
) -> dict[str, pd.DataFrame]:
    needed = [status_col, "thermo_hydric_regime", metric_col]
    valid = monthly_df.dropna(subset=[c for c in needed if c in monthly_df.columns]).copy()
    if valid.empty:
        return {"strata": pd.DataFrame(), "mandate": pd.DataFrame()}

    strata_rows = []
    for reg in THERMO_HYDRIC_ORDER:
        reg_df = valid[valid["thermo_hydric_regime"] == reg]
        if reg_df.empty:
            continue
        al_vals = reg_df[reg_df[status_col] == "Alinhado"][metric_col].dropna()
        op_vals = reg_df[reg_df[status_col] == "Oposição"][metric_col].dropna()
        p_val = _safe_mannwhitney(al_vals, op_vals)

        for status, vals in (("Alinhado", al_vals), ("Oposição", op_vals)):
            if vals.empty:
                continue
            ci95 = float(1.96 * vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            strata_rows.append(
                {
                    "thermo_hydric_regime": reg,
                    "status": status,
                    "n": len(vals),
                    "mean": float(vals.mean()),
                    "ci95": ci95,
                    "median": float(vals.median()),
                    "p_value": p_val,
                    "significancia": _sig_badge(p_val),
                }
            )
    strata_df = pd.DataFrame(strata_rows)

    mandate_df = pd.DataFrame()
    if mandate_col in valid.columns:
        m_valid = valid.dropna(subset=[mandate_col]).copy()
        m_valid["mandate_year_int"] = pd.to_numeric(m_valid[mandate_col], errors="coerce").astype("Int64")
        m_valid = m_valid[m_valid["mandate_year_int"].isin([1, 2, 3, 4])].copy()
        if not m_valid.empty:
            reg_mean = m_valid.groupby("thermo_hydric_regime")[metric_col].transform("mean")
            overall_mean = float(m_valid[metric_col].mean())
            m_valid["climate_adj_val"] = m_valid[metric_col] - reg_mean + overall_mean
            mandate_df = (
                m_valid.groupby(["mandate_year_int", status_col], as_index=False, observed=True)
                .agg(
                    mean=(metric_col, "mean"),
                    climate_adj_mean=("climate_adj_val", "mean"),
                    std=(metric_col, "std"),
                    n=(metric_col, "count"),
                )
                .rename(columns={status_col: "status"})
                .sort_values("mandate_year_int")
            )
            mandate_df["mandate_str"] = mandate_df["mandate_year_int"].astype(int).astype(str) + "º Ano"
            mandate_df["ci95"] = np.where(
                mandate_df["n"] > 1,
                1.96 * mandate_df["std"].fillna(0.0) / np.sqrt(mandate_df["n"]),
                0.0,
            )

    return {"strata": strata_df, "mandate": mandate_df}
