#!/usr/bin/env python
"""Validate the block-level models and group the blocks.

The models are trained on all blocks in scope. The results are reported for all
blocks and for residential blocks (largest floor area share is residential).

  1. Block prediction: random 80/20 split of the blocks, four models, two targets
  2. Spatial cross-validation by district and by urban structure type, and a
     random 12-fold run with the same training size as the district test
  3. Comparison runs: floor area as the only input; trained on residential blocks only
  4. Sensitivity runs: without oil-heated blocks, without fully estimated heat,
     with the blocks excluded for implausible heat or missing buildings
  5. Error tables, district check, comparison with the heat plan
  6. Typology clusters: K-means on block character

    pixi run models                  # everything (about two hours)
    pixi run models --resume         # continue an interrupted run
    pixi run models --evaluate-only  # steps 5 and 6 from saved predictions

Reads:  data/master/master_table.gpkg, data/master/district_totals.csv
Writes: results/*.csv, data/interim/cv/ (predictions per seed, not committed)
"""
import os

# one thread per fit; the folds run in parallel
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import argparse
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from models import (ALL_INPUTS, FLOOR_AREA, MODELS, STRUCTURE_TYPE, TARGETS, add_inputs,
                    cross_validate, random_folds, random_split)

ROOT = Path(__file__).resolve().parent
MASTER = ROOT / "data" / "master" / "master_table.gpkg"
DISTRICT_TOTALS = ROOT / "data" / "master" / "district_totals.csv"
CV = ROOT / "data" / "interim" / "cv"
RESULTS = ROOT / "results"

SEEDS = [1, 2, 3, 4, 5]
WORKERS = max(1, (os.cpu_count() or 2) - 2)
# tied with Random Forest on the log scale, but closer in MWh and in the totals
MAIN_MODEL = "XGBoost"
FULLY_ESTIMATED = 0.999  # heat_estimated_share above this = no metered heat
GRID = ["gas_mwh", "dh_mwh"]
IMPLAUSIBLE = ["buildings missing", "heat implausibly high"]
NON_GRID = ["oil_mwh", "coal_mwh", "wood_mwh", "el_heating_mwh"]

BUCKETS = ["residential", "commercial", "industrial", "public", "ancillary"]
CLUSTER_FEATURES = [f"{b}_share" for b in BUCKETS] + ["mean_hoehe", "pop_per_floor",
                                                      "bld_density"]
CLUSTER_K = 6          # fixed for interpretability
MAX_POP_PER_FLOOR = 2  # residents per m2 floor area; above = missing buildings


# --- data --------------------------------------------------------------------
def load_blocks() -> pd.DataFrame:
    """All blocks with buildings; train marks the blocks in scope."""
    df = gpd.read_file(MASTER, ignore_geometry=True)
    df = add_inputs(df[df["building_count"] > 0].reset_index(drop=True))
    df["train"] = df["block_status"] == "in scope"
    df["residential"] = df["dominant_function"] == "residential"
    return df


# --- 1-4. cross-validation runs ----------------------------------------------
def run(name, model, df, group_col=None, inputs=ALL_INPUTS, pool=None, n_folds=None) -> None:
    """Leave out one group at a time, one of n_folds random folds, or a random 20 %."""
    slug = model.split(" (")[0].lower().replace(" ", "_")
    done = CV / f"{name}__{slug}.pkl"
    if done.exists():
        print(f"  {name}: {model} already done", flush=True)
        return
    start = time.time()
    if group_col:
        predictions, tuning = cross_validate(model, df, group_col, SEEDS, WORKERS, inputs)
    elif n_folds:
        predictions, tuning = random_folds(model, df, SEEDS, WORKERS, inputs, n_folds)
    else:
        predictions, tuning = random_split(model, df, SEEDS, WORKERS, inputs, pool)
    predictions.insert(0, "model", model)
    tuning.insert(0, "run", name)
    tuning.to_pickle(CV / f"{name}__{slug}__tuning.pkl")
    predictions.to_pickle(done)  # written last: marks the run as finished
    print(f"  {name}: {model}, {df['train'].sum()} blocks, {time.time() - start:.0f} s", flush=True)


def load(name, part="") -> pd.DataFrame:
    files = [f for f in sorted(CV.glob(f"{name}__*.pkl")) if f.stem.endswith("__tuning") == bool(part)]
    return pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)


def all_runs(df, resume=False) -> None:
    CV.mkdir(parents=True, exist_ok=True)
    if not resume:
        for old in CV.glob("*.pkl"):
            old.unlink()
    everything = df[df["train"]].reset_index(drop=True)
    scope = everything[everything["residential"]].reset_index(drop=True)
    pool = everything["blknr"]  # test blocks of the 80/20 split are drawn from all blocks
    for model in MODELS:
        run("random_split", model, everything, pool=pool)
    for model in MODELS:
        # also predicts the blocks without a target
        run("district", model, df, "district")
    for model in MODELS:
        run("structure_type", model, everything, STRUCTURE_TYPE)
    # same training size as the district test (11 of 12 parts)
    run("random_12fold", MAIN_MODEL, everything, n_folds=df["district"].nunique())
    for model in ("Linear", MAIN_MODEL):
        run("floor_area_split", model, everything, inputs=FLOOR_AREA, pool=pool)
        run("floor_area_district", model, everything, "district", FLOOR_AREA)
    run("residential_only_split", MAIN_MODEL, scope, pool=pool)
    run("residential_only_district", MAIN_MODEL, scope, "district")
    for name, blocks in sensitivity_scopes(df).items():
        run(name, MAIN_MODEL, blocks, "district")


def sensitivity_scopes(df) -> dict:
    scope = df[df["train"]]
    # the master table has targets for blocks in scope only
    extra = df[df["block_status"].isin(IMPLAUSIBLE)].assign(train=True)
    extra["electricity_target_mwh"] = extra["verbrauch_mwh"] - extra["el_heating_mwh"]
    extra["heat_target_mwh"] = extra[[*GRID, "dh_estimated_mwh", *NON_GRID]].sum(axis=1)
    scopes = {"no_oil": scope[~(scope["oil_mwh"] > 0)],
              "no_fully_estimated": scope[~(scope["heat_estimated_share"] > FULLY_ESTIMATED)],
              "with_implausible": pd.concat([scope, extra])}
    return {name: blocks.reset_index(drop=True) for name, blocks in scopes.items()}


# --- 5. evaluation -----------------------------------------------------------
def metrics(y, p) -> dict:
    """y, p in MWh. nmae, cv_rmse and nmbe are relative to the mean of y;
    nmbe < 0 = predictions too low."""
    log_y, log_p = np.log1p(y), np.log1p(p)
    return {"r2_log": r2_score(log_y, log_p),
            "rmse_log": np.sqrt(np.mean((log_p - log_y) ** 2)),
            "r2_mwh": r2_score(y, p),
            "mae_mwh": np.mean(np.abs(p - y)),
            "nmae": np.mean(np.abs(p - y)) / np.mean(y),
            "cv_rmse": np.sqrt(np.mean((p - y) ** 2)) / np.mean(y),
            "nmbe": (np.sum(p) - np.sum(y)) / np.sum(y),
            "median_ape": np.median(np.abs(p - y) / y)}


def both(predictions, df, residential_only=False) -> pd.DataFrame:
    """Scores for all blocks and for residential blocks."""
    tables = []
    subsets = {"all": df, "residential": df[df["residential"]]}
    if residential_only:  # run that has seen and predicted residential blocks only
        subsets.pop("all")
    for name, blocks in subsets.items():
        part = predictions[predictions["blknr"].isin(blocks["blknr"])]
        table = score(part, blocks)
        table.insert(0, "blocks_scored", name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def score(predictions, df, by=()) -> pd.DataFrame:
    """Mean and standard deviation over the seeds, per model, target and group."""
    by = list(by)
    data = predictions.merge(df[["blknr", *TARGETS.values(), *by]], on="blknr", validate="m:1")
    rows = []
    for keys, part in data.groupby(["model", "seed", *by]):
        for target, column in TARGETS.items():
            rows.append({**dict(zip(["model", "seed", *by], keys)), "target": target,
                         "blocks": len(part), **metrics(part[column], part[target])})
    names = [c for c in rows[0] if c not in ("model", "seed", "target", "blocks", *by)]
    groups = pd.DataFrame(rows).groupby(["target", "model", *by])
    out = groups[names].mean().join(groups[names].std(ddof=1).add_suffix("_sd"))
    out = out[[c for n in names for c in (n, f"{n}_sd")]]
    # in the random split the number of blocks in a group differs between seeds
    out.insert(0, "blocks", groups["blocks"].mean().round().astype(int))
    return out.reset_index()


def save(table, name) -> None:
    table.to_csv(RESULTS / f"{name}.csv", index=False, float_format="%.5g")


def show(table, title) -> None:
    print(f"\n=== {title} ===")
    print(table[[c for c in table if not c.endswith("_sd")]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def errors_by_group(predictions, scope) -> pd.DataFrame:
    groups = {"district": scope["district"],
              "urban structure type": scope[STRUCTURE_TYPE],
              "other heat network": scope["other_network"].map({0: "no", 1: "yes"}),
              "building age missing": scope["age_missing"].map({0: "no", 1: "yes"}),
              "heat fully estimated": (scope["heat_estimated_share"] > FULLY_ESTIMATED)
              .map({False: "no", True: "yes"})}
    tables = []
    for name, values in groups.items():
        table = score(predictions, scope.assign(group=values), by=["group"])
        table.insert(0, "grouping", name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def sensitivity(df, main) -> pd.DataFrame:
    """Each run against the main model on the same blocks."""
    tables = []
    for name, blocks in sensitivity_scopes(df).items():
        for trained_on, predictions in {"main scope": main, "this scope": load(name)}.items():
            table = both(predictions[predictions["blknr"].isin(blocks["blknr"])], blocks)
            table.insert(0, "run", name)
            table.insert(1, "trained_on", trained_on)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def comparisons(scope) -> pd.DataFrame:
    """Main runs against the comparison runs, on the same test blocks."""
    tables = []
    for test, main in {"random 20 %": "random_split", "by district": "district"}.items():
        suffix = "split" if main == "random_split" else "district"
        for name, run_name in {"main": main, "floor area only": f"floor_area_{suffix}",
                               "trained on residential only": f"residential_only_{suffix}"}.items():
            table = both(load(run_name), scope, residential_only=run_name.startswith("residential_only"))
            table.insert(0, "test", test)
            table.insert(1, "run", name)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def block_predictions(predictions, df) -> pd.DataFrame:
    """Mean over the seeds for every block with buildings."""
    mean = predictions.groupby("blknr")[list(TARGETS)].mean().add_suffix("_predicted_mwh")
    sd = predictions.groupby("blknr")[list(TARGETS)].std(ddof=1).add_suffix("_seed_sd_mwh")
    return (df[["blknr", "district", "block_status", "residential", *TARGETS.values()]]
            .merge(mean.join(sd).reset_index(), on="blknr", validate="1:1"))


def district_check(blocks, df, ratio) -> pd.DataFrame:
    """Gas + district heating per district against the official 2023 totals, GWh.

    Predicted heat covers all carriers, so it is multiplied by the part of the
    block that gas and metered district heating make up.

    The models predict log(1 + MWh). Back on the MWh scale this is close to the
    median, so sums are too low. The *_corrected columns multiply the sums by
    the observed / predicted ratio of the inner folds (per district, mean over
    the seeds). Single blocks are not corrected.
    """
    d = blocks.merge(df[["blknr", "train", "heat_plan_missing", *GRID, *NON_GRID,
                         "plan_heat_mwh"]], on="blknr")
    grid = d[GRID].sum(axis=1)
    share = (grid / d["heat_target_mwh"]).where(d["train"])
    # blocks without a target: non-grid part from the heat plan, else the district mean
    plan = (1 - d[NON_GRID].sum(axis=1) / d["plan_heat_mwh"].where(d["plan_heat_mwh"] > 0)).clip(0, 1)
    all_share = share.fillna(plan)
    all_share = all_share.fillna(all_share.groupby(d["district"]).transform("mean"))
    d["observed_gwh"] = grid.where(d["train"], 0) / 1000
    d["predicted_gwh"] = (d["heat_predicted_mwh"] * share).fillna(0) / 1000
    d["predicted_all_blocks_gwh"] = d["heat_predicted_mwh"] * all_share / 1000
    sums = d.groupby("district")[["observed_gwh", "predicted_gwh", "predicted_all_blocks_gwh"]].sum()
    for c in ("predicted_gwh", "predicted_all_blocks_gwh"):
        sums[c.replace("_gwh", "_corrected_gwh")] = sums[c] * ratio
    official = pd.read_csv(DISTRICT_TOTALS).set_index("district")
    out = pd.DataFrame({"official_gwh": official.sum(axis=1)}).join(sums)
    out.loc["Berlin"] = out.sum()
    for c in sums:
        out[c.replace("_gwh", "_share")] = out[c] / out["official_gwh"]
    return out.reset_index()


def training_size_check(random_12fold, district, scope) -> pd.DataFrame:
    """District test against random folds of the same training size."""
    tables = []
    for test, predictions in {"random 12-fold": random_12fold, "by district": district}.items():
        table = both(predictions, scope)
        table.insert(0, "test", test)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def heat_plan_check(blocks, df) -> pd.DataFrame:
    d = blocks.merge(df[["blknr", "train", "plan_heat_mwh"]], on="blknr")
    d = d[d["train"] & (d["plan_heat_mwh"] > 0)]
    return pd.DataFrame([{"heat": name, "blocks": len(d),
                          "spearman": d[c].corr(d["plan_heat_mwh"], method="spearman"),
                          "total_ratio": d[c].sum() / d["plan_heat_mwh"].sum()}
                         for name, c in {"target": "heat_target_mwh",
                                         "predicted": "heat_predicted_mwh"}.items()])


def evaluate(df) -> None:
    everything = df[df["train"]]
    district = load("district")
    main = district[district["model"] == MAIN_MODEL]
    tables = {"random_split": both(load("random_split"), everything),
              "district_cv": both(district, everything),
              "structure_type_cv": both(load("structure_type"), everything),
              "training_size_check": training_size_check(load("random_12fold"), main, everything),
              "comparisons": comparisons(everything),
              "sensitivity": sensitivity(df, main),
              "errors_by_group": errors_by_group(main, everything),
              "errors_by_function": score(main, everything, by=["dominant_function"])}
    blocks = block_predictions(main, df)
    ratio = (load("district", "tuning").query("model == @MAIN_MODEL")
             .groupby("held_out")["total_ratio_heat"].mean())
    tables["district_check"] = district_check(blocks, df, ratio)
    tables["heat_plan_check"] = heat_plan_check(blocks, df)
    print(f"main model: {MAIN_MODEL}")
    for name, table in tables.items():
        save(table, name)
        show(table, name.replace("_", " "))
    save(blocks, "block_predictions")
    names = ["random_split", "district", "structure_type", "random_12fold", "floor_area_split",
             "floor_area_district", "residential_only_split", "residential_only_district",
             *sensitivity_scopes(df)]
    save(pd.concat([load(n, "tuning") for n in names]), "tuning")


# --- 6. typology clustering --------------------------------------------------
def clustering(scope: pd.DataFrame) -> None:
    df = scope.copy()
    df["ancillary_share"] = df["ancillary_fa"] / df["total_floor_area"]
    df["pop_per_floor"] = df["ew2023"] / df["total_floor_area"]
    df["bld_density"] = df["building_count"] / df["block_area"]
    n0 = len(df)
    df = df[df["pop_per_floor"] <= MAX_POP_PER_FLOOR].copy()
    print(f"\nclustering: {n0} -> {len(df)} blocks "
          f"(pop_per_floor > {MAX_POP_PER_FLOOR} dropped as data errors)")
    x = StandardScaler().fit_transform(df[CLUSTER_FEATURES].to_numpy())

    rows = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(x)
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(x, km.labels_)})
        if k == CLUSTER_K:
            df["cluster"] = km.labels_
    save(pd.DataFrame(rows), "cluster_selection")
    profile = df.groupby("cluster").agg(
        n_blocks=("cluster", "size"),
        median_electricity=("electricity_target_mwh", "median"),
        median_heat=("heat_target_mwh", "median"),
        res_share=("residential_share", "mean"),
        com_share=("commercial_share", "mean"),
        ind_share=("industrial_share", "mean"),
        pub_share=("public_share", "mean"),
        mean_height=("mean_hoehe", "mean")).round(3).reset_index()
    save(profile, "cluster_profiles")
    df[["blknr", "cluster"]].to_csv(RESULTS / "block_clusters.csv", index=False)
    show(profile, f"cluster profiles (k = {CLUSTER_K})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--evaluate-only", action="store_true",
                    help="reuse the saved predictions instead of training")
    ap.add_argument("--resume", action="store_true",
                    help="keep finished runs of an interrupted training")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    df = load_blocks()
    print(f"{len(df)} blocks with buildings, {df['train'].sum()} in scope")
    if not args.evaluate_only:
        all_runs(df, args.resume)
    evaluate(df)
    clustering(df[df["train"]])


if __name__ == "__main__":
    main()
