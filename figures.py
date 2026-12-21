#!/usr/bin/env python
"""Figures for the paper, from the master table and the result tables.

    pixi run figures

Reads:  data/master/master_table.gpkg, data/raw/gas_districts.gpkg (district
        borders), results/*.csv
Writes: figures/*.png, results/cluster_comparison.csv
"""
import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle
from sklearn.metrics import adjusted_rand_score

from run_models import MASTER, RESULTS, ROOT, STRUCTURE_TYPE

FIGURES = ROOT / "figures"
DISTRICTS = ROOT / "data" / "raw" / "gas_districts.gpkg"

INK, MUTED, GRID, EMPTY = "#191919", "#555555", "#e2e2e2", "#ececec"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = ["#cce3fd", "#9dc8f7", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]
ORANGES = ["#fde0cf", "#fbbf9c", "#f79560", "#e2621f", "#b0470f", "#762d06"]
VIOLETS = ["#e2dcfa", "#c3b8f4", "#9887ef", "#6a4ce2", "#4a31ad", "#2e1c75"]
DIVERGING = ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f5a3a3", "#ec4647", "#a32021"]
GRAYS = ["#f3f3f3", "#a9a9a9", "#3c3c3c"]
TARGETS = {"electricity": "Electricity", "heat": "Heat"}

STYLE = {"font.size": 8, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.labelsize": 8, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": "#999999", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 300}


def table(name, **kwargs) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f"{name}.csv", **kwargs)


def blocks_table(name) -> pd.DataFrame:
    return table(name, dtype={"blknr": str})


def finish(fig, name, note="") -> str:
    if note:
        fig.supxlabel(note, fontsize=7, color=MUTED, x=0.01, ha="left")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    return name


# --- 1. correlation ----------------------------------------------------------
def eta(category, x) -> float:
    """Correlation ratio on ranks, comparable with Spearman."""
    d = pd.DataFrame({"c": category, "x": x}).dropna()
    r = d["x"].rank()
    between = r.groupby(d["c"]).transform("mean")
    return np.sqrt(((between - r.mean()) ** 2).sum() / ((r - r.mean()) ** 2).sum())


def cells(ax, values, cmap, dark, form="{:.2f}", **kwargs):
    image = ax.imshow(np.ma.masked_invalid(values), cmap=cmap, aspect="auto", **kwargs)
    for (i, j), x in np.ndenumerate(values):
        if np.isfinite(x):
            ax.text(j, i, form.format(x).replace("-", "−"), ha="center", va="center",
                    color="white" if abs(x) >= dark else INK)
    ax.set_xticks(np.arange(-.5, values.shape[1]), minor=True)
    ax.set_yticks(np.arange(-.5, values.shape[0]), minor=True)
    ax.grid(which="minor", color="white", lw=1.5)
    ax.tick_params(which="both", length=0, labelcolor=INK)
    ax.spines[:].set_visible(False)
    return image


def correlation() -> str:
    m = gpd.read_file(MASTER, ignore_geometry=True)
    s = m[m["block_status"] == "in scope"]
    numeric = {"electricity_target_mwh": "Electricity", "heat_target_mwh": "Heat",
               "total_floor_area": "Floor area", "ew2023": "Residents", "block_area": "Block area",
               "mean_construction_year": "Mean construction year",
               "mean_hoehe": "Mean building height"}
    category = {"dominant_function": "Function (4)", STRUCTURE_TYPE: "Urban structure type (10)"}
    corr = s[list(numeric)].corr(method="spearman").to_numpy(copy=True)
    corr[np.triu_indices(len(numeric), 1)] = np.nan
    ratio = np.array([[eta(s[c], s[n]) for n in numeric] for c in category])

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.3, 5.6), height_ratios=[7, 2],
                                 layout="constrained")
    a = cells(ax, corr, LinearSegmentedColormap.from_list("d", DIVERGING), 0.6, vmin=-1, vmax=1)
    b = cells(bx, ratio, LinearSegmentedColormap.from_list("g", GRAYS), 0.6, vmin=0, vmax=1)
    ax.set_yticks(range(len(numeric)), numeric.values())
    ax.set_xticks([])
    bx.set_yticks(range(len(category)), category.values())
    bx.set_xticks(range(len(numeric)), [n.replace("construction", "constr.").replace(" ", "\n")
                                         for n in numeric.values()])
    for image, axis, label in [(a, ax, "Spearman ρ"), (b, bx, "η (0–1)")]:
        fig.colorbar(image, ax=axis, fraction=0.04, pad=0.02, label=label).outline.set_visible(False)
    ax.set_title(f"Correlation of energy use and block features, {len(s):,} blocks, 2023")
    aged = s["mean_construction_year"].notna().sum()
    return finish(fig, "correlation", "η: how strongly a category explains a variable (on ranks, "
                  f"no sign). Construction year: {aged:,} blocks with age data.")


# --- 2-3. maps ---------------------------------------------------------------
def map_data() -> tuple:
    m = gpd.read_file(MASTER)[["blknr", "block_area", "geometry"]]
    m["geometry"] = m.geometry.simplify(3)
    m = m.merge(blocks_table("block_predictions"), on="blknr", how="left").merge(
        blocks_table("co2_blocks")[["blknr", "total_predicted_t"]], on="blknr", how="left")
    return m, gpd.read_file(DISTRICTS)


def base_map(ax, m, districts, title, empty=EMPTY) -> None:
    m.plot(ax=ax, color=empty, linewidth=0, rasterized=True)
    districts.boundary.plot(ax=ax, color="#777777", linewidth=0.4)
    west, south, east, north = districts.total_bounds
    ax.set_xlim(west - 500, east + 500)
    ax.set_ylim(south - 7500, north + 500)  # room for the legend
    ax.set_title(title)
    ax.set_axis_off()


def scale_bar(ax, km=5) -> None:
    x0, x1 = ax.get_xlim()
    y0, _ = ax.get_ylim()
    ax.add_patch(Rectangle((x1 - km * 1000 - 1500, y0 + 800), km * 1000, 250, color=INK))
    ax.text(x1 - km * 500 - 1500, y0 + 1300, f"{km} km", ha="center", va="bottom", fontsize=7)


def binned(ax, m, values, edges, colors, title) -> None:
    norm = BoundaryNorm([-np.inf, *edges, np.inf], len(colors))
    m[values.notna()].plot(ax=ax, color=ListedColormap(colors)(norm(values.dropna())),
                           linewidth=0, rasterized=True)
    labels = [f"below {edges[0]:,}", *(f"{a:,}–{b:,}" for a, b in zip(edges, edges[1:])),
              f"{edges[-1]:,} and more"]
    ax.legend(handles=[Patch(color=c, label=t) for c, t in zip(colors, labels)], title=title,
              loc="lower left", bbox_to_anchor=(-0.02, -0.05), frameon=False, fontsize=6.5,
              title_fontsize=6.5, handlelength=1, handleheight=0.9, labelspacing=0.25,
              alignment="left")


def map_predictions() -> str:
    m, districts = map_data()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), layout="constrained")
    hectares = m["block_area"] / 10_000
    panels = [("electricity_predicted_mwh", "a  Predicted electricity", "MWh per ha",
               [50, 100, 250, 500, 1000], BLUES),
              ("heat_predicted_mwh", "b  Predicted heat", "MWh per ha",
               [200, 400, 800, 1600, 2400], ORANGES),
              ("total_predicted_t", "c  Predicted CO₂", "t per ha",
               [50, 100, 250, 500, 750], VIOLETS)]
    for ax, (column, title, unit, edges, colors) in zip(axes.flat, panels):
        base_map(ax, m, districts, title)
        binned(ax, m, m[column] / hectares, edges, colors, unit)
    ax = axes.flat[3]
    base_map(ax, m, districts, "d  Data behind the map")
    known = m["block_status"] == "in scope"
    estimated = m["heat_predicted_mwh"].notna() & ~known
    for rows, color in [(known, BLUE), (estimated, ORANGE)]:
        m[rows].plot(ax=ax, color=color, linewidth=0, rasterized=True)
    ax.legend(handles=[Patch(color=BLUE, label=f"usable energy data ({known.sum():,})"),
                       Patch(color=ORANGE, label=f"prediction only ({estimated.sum():,})"),
                       Patch(color=EMPTY, label=f"no buildings ({(~known & ~estimated).sum():,})")],
              title="Blocks", loc="lower left", bbox_to_anchor=(-0.02, -0.05), frameon=False,
              fontsize=6.5, title_fontsize=6.5, handlelength=1, alignment="left")
    for ax in axes.flat:
        scale_bar(ax)
    return finish(fig, "map_predictions", "Predictions by models that have not seen the district, "
                  "mean of 5 seeds. Per hectare of block area.")


def map_errors() -> str:
    m, districts = map_data()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
    edges = [-50, -20, -10, 10, 20, 50]
    colors = [*DIVERGING[:3], "#d4d4d4", *DIVERGING[4:]]
    labels = ["more than 50 % too low", "20–50 % too low", "10–20 % too low", "within ±10 %",
              "10–20 % too high", "20–50 % too high", "more than 50 % too high"]
    norm = BoundaryNorm([-np.inf, *edges, np.inf], len(colors))
    for ax, (target, name) in zip(axes, TARGETS.items()):
        error = 100 * (m[f"{target}_predicted_mwh"] / m[f"{target}_target_mwh"] - 1)
        base_map(ax, m, districts, name, empty="white")
        m[error.notna()].plot(ax=ax, color=ListedColormap(colors)(norm(error.dropna())),
                              linewidth=0, rasterized=True)
        scale_bar(ax)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(colors, labels)],
               loc="outside upper center", ncols=4, frameon=False, fontsize=7, handlelength=1)
    return finish(fig, "map_errors", "By-district validation, mean of 5 seeds. White: no usable "
                  "energy data or no buildings.")


# --- 4. predicted against target ---------------------------------------------
def scatter() -> str:
    p = table("block_predictions").dropna(subset=["heat_target_mwh"])
    scores = table("district_cv").query("model == 'XGBoost' and blocks_scored == 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), layout="constrained")
    for ax, (target, name), colors in zip(axes, TARGETS.items(), (BLUES, ORANGES)):
        x, y = p[f"{target}_target_mwh"], p[f"{target}_predicted_mwh"]
        limits = (5, 150_000)
        shown = x.between(*limits) & y.between(*limits)
        h = ax.hexbin(x[shown], y[shown], xscale="log", yscale="log", gridsize=55, bins="log",
                      cmap=LinearSegmentedColormap.from_list("s", colors), mincnt=1, linewidths=0.1,
                      extent=(*np.log10(limits), *np.log10(limits)))
        ax.plot(limits, limits, color=INK, lw=0.9)
        for factor in (0.8, 1.2):
            ax.plot(limits, [v * factor for v in limits], color=INK, lw=0.6, ls=(0, (4, 3)))
        ax.set(xlim=limits, ylim=limits, aspect="equal", xlabel="Target (MWh)", title=name)
        r = scores[scores["target"] == target].iloc[0]
        ax.text(0.04, 0.96, f"R² (log) {r['r2_log']:.2f}\nMedian error {r['median_ape']:.0%}\n"
                f"{len(x):,} blocks" + (f" ({(~shown).sum()} outside)" if (~shown).any() else ""),
                transform=ax.transAxes, va="top")
        fig.colorbar(h, ax=ax, fraction=0.045, pad=0.02, label="Blocks").outline.set_visible(False)
    axes[0].set_ylabel("Predicted (MWh)")
    return finish(fig, "predicted_vs_target", "By-district validation, XGBoost, mean of 5 seeds. "
                  "Solid line: perfect prediction. Dashed: ±20 %.")


# --- 5. district check -------------------------------------------------------
def district_check() -> str:
    d = table("district_check").query("district != 'Berlin'").sort_values("official_gwh")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(6.3, 4), layout="constrained")
    ax.barh(y, d["official_gwh"], height=0.62, color="#dcdcdc", label="Official total")
    marks = [("observed_gwh", "Blocks with data: observed", BLUE, "o", BLUE),
             ("predicted_gwh", "Blocks with data: predicted", ORANGE, "D", ORANGE),
             ("predicted_all_blocks_gwh", "All blocks with buildings: predicted", ORANGE, "D", "white")]
    for column, label, edge, marker, face in marks:
        observed = marker == "o"  # smaller and on top, so that it stays visible
        ax.scatter(d[column], y, s=14 if observed else 30, marker=marker, facecolor=face,
                   edgecolor=edge, linewidth=1.2, label=label, zorder=4 if observed else 3)
    ax.set_yticks(y, d["district"], color=INK)
    ax.set_xlabel("Gas and district heating 2023 (GWh)")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="outside upper left", ncols=2, frameon=False)
    return finish(fig, "district_check")


# --- 6. drivers --------------------------------------------------------------
def drivers() -> str:
    s = table("shap_importance").query("blocks_scored == 'all'")
    order = s.groupby("input")["share"].mean().sort_values().index
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.3, 3.6), layout="constrained")
    for shift, (target, name), color in zip((0.2, -0.2), TARGETS.items(), (BLUE, ORANGE)):
        v = 100 * s[s["target"] == target].set_index("input")["share"].loc[order]
        ax.barh(y + shift, v, height=0.36, color=color, label=name)
        for yy, x in zip(y + shift, v):
            ax.text(x + 0.6, yy, f"{x:.0f} %", va="center", fontsize=7)
    ax.set_yticks(y, [o.capitalize() for o in order], color=INK)
    ax.set_xlabel("Share of the SHAP contributions (%)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False)
    return finish(fig, "drivers")


# --- 7. structure types against clusters -------------------------------------
def cluster_names() -> pd.Series:
    """Clusters named by function; residential clusters by building height."""
    p = table("cluster_profiles").set_index("cluster")
    shares = p[["res_share", "com_share", "ind_share", "pub_share"]]
    names = shares.idxmax(axis=1).map({"res_share": "Residential", "com_share": "Commercial",
                                       "ind_share": "Industrial", "pub_share": "Public"})
    homes = names == "Residential"
    names[homes] = [f"Residential, {h:.0f} m" for h in p.loc[homes, "mean_height"]]
    return names


def cluster_comparison() -> str:
    names = cluster_names()
    m = gpd.read_file(MASTER, ignore_geometry=True)[["blknr", STRUCTURE_TYPE]].merge(
        blocks_table("block_clusters"), on="blknr")
    ari = adjusted_rand_score(m[STRUCTURE_TYPE], m["cluster"])
    profile = table("cluster_profiles").set_index("cluster")
    homes = names.str.startswith("Residential")
    columns = [*profile[homes].sort_values("mean_height").index, *profile[~homes].index]
    counts = pd.crosstab(m[STRUCTURE_TYPE], m["cluster"])[columns]
    rows = ["Single-family houses", "Villas / low-rise mixed", "Interwar housing",
            "Post-war housing", "Gründerzeit", "Large estates", "Recent housing",
            "Commercial / mixed", "Public buildings", "Open land / infrastructure"]
    counts = counts.loc[rows]
    counts.rename(columns=names).assign(adjusted_rand_index=ari).to_csv(
        RESULTS / "cluster_comparison.csv", float_format="%.3f")
    share = 100 * counts.div(counts.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(6.3, 4), layout="constrained")
    cells(ax, share.to_numpy(), LinearSegmentedColormap.from_list("b", ["#f7fafe", *BLUES]), 50,
          form="{:.0f}", vmin=0, vmax=100)
    ax.set_yticks(range(len(rows)), [f"{r} ({n:,})" for r, n in counts.sum(axis=1).items()])
    ax.set_xticks(range(len(columns)), [f"{names[c]}\n({n:,})".replace(", ", ",\n", 1)
                                        for c, n in counts.sum().items()])
    ax.set_title("Blocks of each urban structure type per K-means cluster (%)")
    return finish(fig, "structure_types_vs_clusters",
                  f"Adjusted Rand index {ari:.2f} (1 = same groups, 0 = random). "
                  "Number of blocks in brackets.\nResidential clusters are named by mean building height.")


FIGURE_FUNCTIONS = [map_predictions, map_errors, correlation, scatter, district_check, drivers,
                    cluster_comparison]


def draw(function) -> str:
    plt.rcParams.update(STYLE)  # each worker process needs the style
    return function()


def main() -> None:
    for name in Parallel(n_jobs=4)(delayed(draw)(f) for f in FIGURE_FUNCTIONS):
        print(f"  figures/{name}.png")


if __name__ == "__main__":
    main()
