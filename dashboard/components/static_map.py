from __future__ import annotations

import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def render_static_br_map(
    points_df: pd.DataFrame,
    lat_col: str,
    lon_col: str,
    val_col: str | None = None,
    cat_col: str | None = None,
    color_map: dict[str, str] | None = None,
    cmap: str = "YlOrRd",
    title: str = "",
    cbar_label: str = "",
) -> bytes:
    # Gera um mapa estatico leve em PNG (em cache) para evitar sobrecarga de JS/Folium
    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=130)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#f4f6f8")

    ax.set_xlim(-74.5, -34.0)
    ax.set_ylim(-34.0, 5.8)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.5, color="#b0bec5")

    clean = points_df.dropna(subset=[lat_col, lon_col]).copy()

    if clean.empty:
        ax.text(
            0.5,
            0.5,
            "Sem coordenadas disponíveis para exibição",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            color="#546e7a",
        )
    elif cat_col and cat_col in clean.columns:
        for cat_val, grp in clean.groupby(cat_col, observed=True):
            c = (color_map or {}).get(str(cat_val), "#1f77b4")
            ax.scatter(
                grp[lon_col],
                grp[lat_col],
                s=14,
                alpha=0.78,
                color=c,
                label=str(cat_val),
                edgecolors="none",
            )
        ax.legend(
            loc="lower left",
            frameon=True,
            facecolor="white",
            framealpha=0.9,
            fontsize=7.5,
            markerscale=1.4,
        )
    elif val_col and val_col in clean.columns:
        sc = ax.scatter(
            clean[lon_col],
            clean[lat_col],
            c=clean[val_col],
            cmap=cmap,
            s=18,
            alpha=0.82,
            edgecolors="none",
        )
        cbar = plt.colorbar(sc, ax=ax, shrink=0.72, pad=0.02)
        cbar.set_label(cbar_label or val_col, fontsize=8.5)
        cbar.ax.tick_params(labelsize=8)
    else:
        ax.scatter(
            clean[lon_col],
            clean[lat_col],
            s=14,
            alpha=0.75,
            color="#1565c0",
            edgecolors="none",
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=10, color="#1a252f")
    ax.set_xlabel("Longitude", fontsize=8.5, color="#455a64")
    ax.set_ylabel("Latitude", fontsize=8.5, color="#455a64")
    ax.tick_params(labelsize=8)

    buf = io.BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()
