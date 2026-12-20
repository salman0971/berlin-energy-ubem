#!/usr/bin/env python
"""Train and compare the block-level models.

  1. Consumption model: MWh per block
  2. Intensity model: MWh per m2 of floor area
  3. Typology clusters: K-means on block character

    pixi run python run_models.py

Reads:  data/master/master_table.gpkg
Writes: results/model_comparison.csv
        results/intensity_model_comparison.csv
        results/cluster_selection.csv     (k = 2..10: inertia, silhouette)
        results/cluster_profiles.csv      (k = 6)
        results/block_clusters.csv        (blknr -> cluster, for mapping)
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
MASTER = ROOT / "data" / "master" / "master_table.gpkg"
RESULTS = ROOT / "results"
SEED = 42

BUCKETS = ["residential", "commercial", "industrial", "public", "ancillary"]
FA_COLS = [f"{b}_fa" for b in BUCKETS]
CAT_FEATURES = ["dominant_function"]

# 1. consumption: absolute size features are allowed
CONSUMPTION_FEATURES = ["total_floor_area", "building_count", "mean_hoehe", *FA_COLS,
                        "ew2024", "block_area"]
# 2. intensity: size-independent only. total_floor_area and the absolute *_fa
#    columns would rebuild the denominator; ancillary_share is left out because
#    the five shares sum to 1.
INTENSITY_FEATURES = ["residential_share", "commercial_share", "industrial_share",
                      "public_share", "mean_hoehe", "ew_ha_2024", "dominant_share",
                      "block_area", "building_count"]
# 3. clustering: block character only, no consumption and no total size
CLUSTER_FEATURES = [f"{b}_share" for b in BUCKETS] + ["mean_hoehe", "pop_per_floor",
                                                      "bld_density"]
CLUSTER_K = 6          # fixed for interpretability (silhouette peaks at k = 2)
MAX_POP_PER_FLOOR = 2  # residents per m2 floor area; above = missing buildings


# --- shared ------------------------------------------------------------------
def metrics(y_test_log, y_pred_log, y_floor, y_ceil, mae_name) -> dict:
    y_true = np.expm1(y_test_log)
    y_pred = np.clip(np.expm1(y_pred_log), y_floor, y_ceil)
    return {
        "r2_log": r2_score(y_test_log, y_pred_log),
        "rmse_log": np.sqrt(mean_squared_error(y_test_log, y_pred_log)),
        mae_name: mean_absolute_error(y_true, y_pred),
        "mape_med": np.median(np.abs(y_pred - y_true) / y_true) * 100,
    }


def build_models(num_features: list[str]) -> dict:
    pre_scaled = ColumnTransformer([      # linear + MLP
        ("num", StandardScaler(), num_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES)])
    pre_tree = ColumnTransformer([        # RF + XGB, no scaling
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_FEATURES)],
        remainder="passthrough")
    return {
        "Linear": Pipeline([("pre", pre_scaled), ("m", LinearRegression())]),
        "Random Forest": Pipeline([("pre", pre_tree), ("m", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "XGBoost": Pipeline([("pre", pre_tree), ("m", XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=-1))]),
        "Neural Net (MLP)": Pipeline([("pre", pre_scaled), ("m", MLPRegressor(
            hidden_layer_sizes=(64, 32, 16), alpha=1e-3, batch_size=128, max_iter=500,
            early_stopping=True, n_iter_no_change=20, random_state=SEED))]),
    }


def compare(df, num_features, target, mae_name, out_csv, title) -> pd.DataFrame:
    """One 80/20 split, four models, same metrics; writes and prints the table."""
    X = df[num_features + CAT_FEATURES]
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    y_floor, y_ceil = np.expm1(y).min(), np.expm1(y).max()
    rows = []
    for name, pipe in build_models(num_features).items():
        print(f"  training {name}...")
        pipe.fit(X_train, y_train)
        rows.append({"model": name,
                     **metrics(y_test, pipe.predict(X_test), y_floor, y_ceil, mae_name)})
    comp = (pd.DataFrame(rows).sort_values("r2_log", ascending=False).reset_index(drop=True))
    comp.to_csv(RESULTS / out_csv, index=False)
    print(f"\n=== {title} ===")
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4f}"), "\n")
    return comp


# --- 1. consumption model ----------------------------------------------------
def consumption_model(master: pd.DataFrame) -> None:
    df = master[(master["building_count"] > 0) & (master["verbrauch_mwh"] > 0)].copy()
    print(f"[1] consumption model: {len(master)} -> {len(df)} blocks in scope")
    df["log_verbrauch"] = np.log1p(df["verbrauch_mwh"])
    compare(df, CONSUMPTION_FEATURES, "log_verbrauch", "mae_mwh",
            "model_comparison.csv", "CONSUMPTION MODEL (log1p MWh)")


# --- 2. intensity model ------------------------------------------------------
def intensity_model(master: pd.DataFrame) -> None:
    df = master[(master["building_count"] > 0) & (master["verbrauch_mwh"] > 0)
                & (master["total_floor_area"] > 0)].copy()
    for col in FA_COLS:
        df[col.replace("_fa", "_share")] = df[col] / df["total_floor_area"]
    df["intensity_floor"] = df["verbrauch_mwh"] / df["total_floor_area"]
    df["log_intensity"] = np.log1p(df["intensity_floor"])
    df = df.dropna(subset=INTENSITY_FEATURES)
    print(f"[2] intensity model: {len(df)} blocks in scope")
    compare(df, INTENSITY_FEATURES, "log_intensity", "mae_intensity",
            "intensity_model_comparison.csv", "INTENSITY MODEL (log1p MWh/m2 floor area)")


# --- 3. typology clustering --------------------------------------------------
def clustering(master: pd.DataFrame) -> None:
    df = master[(master["building_count"] > 0) & (master["verbrauch_mwh"] > 0)].copy()
    tfa = df[FA_COLS].sum(axis=1).replace(0, np.nan)
    df["intensity_floor"] = df["verbrauch_mwh"] / tfa
    for b in BUCKETS:
        df[f"{b}_share"] = (df[f"{b}_fa"] / tfa).fillna(0)
    df["pop_per_floor"] = (df["ew2024"] / tfa).fillna(0)
    df["bld_density"] = df["building_count"] / df["block_area"]
    df["_tfa"] = tfa

    n0 = len(df)
    df = df[df["pop_per_floor"] <= MAX_POP_PER_FLOOR].dropna(subset=["_tfa"]).copy()
    print(f"[3] clustering: {n0} -> {len(df)} blocks "
          f"(pop_per_floor > {MAX_POP_PER_FLOOR} dropped as data errors)")
    Xs = StandardScaler().fit_transform(df[CLUSTER_FEATURES].values)

    sel = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        labels = km.fit_predict(Xs)
        sel.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(Xs, labels)})
    sel = pd.DataFrame(sel)
    sel.to_csv(RESULTS / "cluster_selection.csv", index=False)
    print(sel.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    df["cluster"] = KMeans(n_clusters=CLUSTER_K, n_init=10, random_state=SEED).fit_predict(Xs)
    profile = df.groupby("cluster").agg(
        n_blocks=("cluster", "size"),
        median_verbrauch=("verbrauch_mwh", "median"),
        mean_verbrauch=("verbrauch_mwh", "mean"),
        median_intensity_floor=("intensity_floor", "median"),
        res_share=("residential_share", "mean"),
        com_share=("commercial_share", "mean"),
        ind_share=("industrial_share", "mean"),
        pub_share=("public_share", "mean"),
        mean_height=("mean_hoehe", "mean"),
    ).round(3)
    profile.to_csv(RESULTS / "cluster_profiles.csv")
    df[["blknr", "cluster"]].to_csv(RESULTS / "block_clusters.csv", index=False)
    print(f"\n=== CLUSTER PROFILES (k = {CLUSTER_K}) ===")
    print(profile.to_string())


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    master = gpd.read_file(MASTER, ignore_geometry=True)
    consumption_model(master)
    intensity_model(master)
    clustering(master)


if __name__ == "__main__":
    main()
