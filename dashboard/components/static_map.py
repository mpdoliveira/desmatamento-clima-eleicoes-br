from __future__ import annotations

import io

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from dashboard.data_loader import load_municipios_geo


def _fig_to_png_bytes(fig: plt.Figure) -> bytes:
    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def render_static_choropleth_map(
    df: pd.DataFrame,
    val_col: str | None = None,
    cat_col: str | None = None,
    color_map: dict[str, str] | None = None,
    cat_order: list[str] | None = None,
    cmap: str = "YlOrRd",
    use_log_norm: bool = True,
    title: str = "",
    cbar_label: str = "",
) -> bytes:
    mun_gdf, uf_gdf = load_municipios_geo()
    fig, ax = plt.subplots(figsize=(7.5, 6.4), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f8fafc")

    if not uf_gdf.empty:
        uf_gdf.plot(ax=ax, facecolor="#eef2f6", edgecolor="#94a3b8", linewidth=0.6, zorder=1)

    if mun_gdf.empty or df.empty or "ibge_municipality_code" not in df.columns:
        ax.text(
            0.5,
            0.5,
            "Sem geometria ou dados disponíveis para exibição",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="#475569",
        )
        ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0f172a")
        ax.set_axis_off()
        return _fig_to_png_bytes(fig)

    merged = mun_gdf.merge(df, on="ibge_municipality_code", how="inner")
    if merged.empty:
        ax.text(
            0.5,
            0.5,
            "Nenhum município correspondente aos filtros selecionados",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10,
            color="#475569",
        )
    elif cat_col and cat_col in merged.columns:
        categories = [c for c in (cat_order or []) if c in set(merged[cat_col].astype(str))]
        extra = [c for c in sorted(merged[cat_col].astype(str).unique()) if c not in categories]
        categories = categories + extra

        merged["_plot_color"] = merged[cat_col].astype(str).map(color_map or {}).fillna("#b0bec5")
        merged.plot(
            ax=ax,
            color=merged["_plot_color"],
            edgecolor="none",
            linewidth=0.05,
            zorder=2,
        )
        if not uf_gdf.empty:
            uf_gdf.boundary.plot(ax=ax, edgecolor="#334155", linewidth=0.55, zorder=3)

        handles = [
            mpatches.Patch(color=(color_map or {}).get(cat, "#b0bec5"), label=cat)
            for cat in categories
        ]
        if handles:
            ax.legend(
                handles=handles,
                loc="lower left",
                frameon=True,
                facecolor="white",
                framealpha=0.92,
                fontsize=7.2,
                ncol=1,
            )
    elif val_col and val_col in merged.columns:
        vals = pd.to_numeric(merged[val_col], errors="coerce").fillna(0.0)
        pos_vals = vals[vals > 0]

        if pos_vals.empty:
            merged.plot(ax=ax, facecolor="#e2e8f0", edgecolor="none", zorder=2)
        else:
            vmin = float(pos_vals.quantile(0.02))
            vmax = float(pos_vals.quantile(0.98))
            if vmax <= vmin:
                vmax = float(pos_vals.max())
                vmin = max(float(pos_vals.min()), 1e-6)

            if use_log_norm and vmin > 0 and vmax > vmin * 1.5:
                norm: mcolors.Normalize = mcolors.LogNorm(vmin=max(vmin, 1e-4), vmax=vmax, clip=True)
            else:
                norm = mcolors.Normalize(vmin=float(vals.min()), vmax=vmax, clip=True)

            zero_mask = vals <= 0
            if zero_mask.any():
                merged.loc[zero_mask].plot(ax=ax, facecolor="#f1f5f9", edgecolor="none", zorder=2)
            pos_merged = merged.loc[~zero_mask].copy()
            pos_merged["_plot_val"] = vals.loc[~zero_mask]
            pos_merged.plot(
                ax=ax,
                column="_plot_val",
                cmap=cmap,
                norm=norm,
                edgecolor="none",
                zorder=2,
            )

            sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, ax=ax, shrink=0.72, pad=0.02)
            cbar.set_label(cbar_label or val_col, fontsize=8.5)
            cbar.ax.tick_params(labelsize=8)

        if not uf_gdf.empty:
            uf_gdf.boundary.plot(ax=ax, edgecolor="#334155", linewidth=0.55, zorder=3)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0f172a")
    ax.set_axis_off()
    return _fig_to_png_bytes(fig)


@st.cache_data(show_spinner=False)
def render_static_br_map(
    points_df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    val_col: str | None = None,
    cat_col: str | None = None,
    color_map: dict[str, str] | None = None,
    cmap: str = "YlOrRd",
    clip_quantiles: bool = True,
    title: str = "",
    cbar_label: str = "",
) -> bytes:
    _, uf_gdf = load_municipios_geo()
    fig, ax = plt.subplots(figsize=(7.5, 6.4), dpi=140)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f6f8")

    if not uf_gdf.empty:
        uf_gdf.plot(ax=ax, facecolor="#eef2f6", edgecolor="#64748b", linewidth=0.65, zorder=1)

    ax.set_xlim(-74.5, -34.0)
    ax.set_ylim(-34.0, 5.8)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.45, color="#cbd5e1", zorder=0)

    clean = points_df.dropna(subset=[lat_col, lon_col]).copy()
    if clean.empty:
        ax.text(
            0.5,
            0.5,
            "Sem coordenadas disponíveis para exibição",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=10.5,
            color="#475569",
        )
    elif cat_col and cat_col in clean.columns:
        for cat_val, grp in clean.groupby(cat_col, observed=True):
            c = (color_map or {}).get(str(cat_val), "#1565c0")
            ax.scatter(
                grp[lon_col],
                grp[lat_col],
                s=18,
                alpha=0.82,
                color=c,
                label=str(cat_val),
                edgecolors="white",
                linewidths=0.25,
                zorder=3,
            )
        ax.legend(
            loc="lower left",
            frameon=True,
            facecolor="white",
            framealpha=0.92,
            fontsize=7.2,
            markerscale=1.3,
        )
    elif val_col and val_col in clean.columns:
        vals = pd.to_numeric(clean[val_col], errors="coerce")
        valid_mask = vals.notna()
        clean = clean.loc[valid_mask]
        vals = vals.loc[valid_mask]

        if clean.empty:
            ax.text(0.5, 0.5, "Sem medições válidas", ha="center", va="center", transform=ax.transAxes)
        else:
            vmin = float(vals.quantile(0.02)) if clip_quantiles and len(vals) >= 10 else float(vals.min())
            vmax = float(vals.quantile(0.98)) if clip_quantiles and len(vals) >= 10 else float(vals.max())
            if vmax <= vmin:
                vmin, vmax = float(vals.min()), float(vals.max()) + 1e-6
            sc = ax.scatter(
                clean[lon_col],
                clean[lat_col],
                c=vals,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                s=26,
                alpha=0.88,
                edgecolors="#1e293b",
                linewidths=0.25,
                zorder=3,
            )
            cbar = fig.colorbar(sc, ax=ax, shrink=0.72, pad=0.02)
            cbar.set_label(cbar_label or val_col, fontsize=8.5)
            cbar.ax.tick_params(labelsize=8)
    else:
        ax.scatter(clean[lon_col], clean[lat_col], s=16, alpha=0.8, color="#1565c0", zorder=3)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#0f172a")
    ax.set_xlabel("Longitude", fontsize=8.5, color="#475569")
    ax.set_ylabel("Latitude", fontsize=8.5, color="#475569")
    ax.tick_params(labelsize=8)
    return _fig_to_png_bytes(fig)
