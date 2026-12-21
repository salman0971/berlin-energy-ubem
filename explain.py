#!/usr/bin/env python
"""What drives the predictions: SHAP values of the main model.

Every block is explained by models that have not seen its district (same folds,
seeds and settings as the district validation). SHAP values split each
prediction, on the log scale, into one contribution per input; they add up to
the prediction. On the MWh scale a contribution is a factor: exp(SHAP) = 1.10
means +10 %.

SHAP divides the credit between inputs that carry the same information. The drop
test shows what is lost without an input group: the models are trained again
without it, with the same settings.

    pixi run explain

Reads:  data/master/master_table.gpkg, results/tuning.csv, results/block_predictions.csv
Writes: results/shap_importance.csv, shap_effects.csv, shap_blocks.csv,
        input_drop_test.csv
"""
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed

from models import ALL_INPUTS, MODELS, STRUCTURE_TYPE, TARGETS, log_targets
from run_models import MAIN_MODEL, RESULTS, WORKERS, both, load_blocks, save, show

# inputs that describe the same thing are added up
GROUPS = {
    "floor area": ["total_floor_area"],
    "block area": ["block_area"],
    "building count": ["building_count"],
    "residents": ["ew2023"],
    "building height": ["mean_hoehe"],
    "building function": ["residential_share", "commercial_share", "industrial_share",
                          "public_share"],
    "building age": ["mean_construction_year", "era_to_1920", "era_1921_1950", "era_1951_1980",
                     "era_1981_2000", "era_2001_2015", "age_missing"],
    "house type": ["detached_share", "semi_detached_share", "terraced_share",
                   "other_house_share"],
    "urban structure type": [STRUCTURE_TYPE],
}
ERAS = {"era_to_1920": "to 1920", "era_1921_1950": "1921–1950", "era_1951_1980": "1951–1980",
        "era_1981_2000": "1981–2000", "era_2001_2015": "2001–2015"}
INTEGERS = ["n_estimators", "max_depth", "min_child_weight"]


def configs() -> pd.DataFrame:
    """Tuned settings of the main model per seed and held-out district."""
    tuning = pd.read_csv(RESULTS / "tuning.csv")
    tuning = tuning[(tuning["run"] == "district") & (tuning["model"] == MAIN_MODEL)]
    table = tuning[["seed", "held_out", *MODELS[MAIN_MODEL][1]]]
    return table.astype({c: int for c in INTEGERS})


def input_of(name) -> str:
    """Name of the input behind a column of the fitted model."""
    name = name.split("__", 1)[1]
    return STRUCTURE_TYPE if name.startswith(STRUCTURE_TYPE) else name


def explain_fold(df, seed, district, config) -> pd.DataFrame:
    """SHAP values per input for the blocks of one district, one row per target."""
    held_out = df["district"] == district
    train, test = df[~held_out], df[held_out]
    fitted = MODELS[MAIN_MODEL][0](seed, ALL_INPUTS, **config).fit(train, log_targets(train))
    x = xgb.DMatrix(fitted[0].transform(test))
    # blocks x targets x (inputs + base value)
    values = fitted[-1].get_booster().predict(x, pred_contribs=True)
    names = [input_of(n) for n in fitted[0].get_feature_names_out()] + ["base"]
    tables = []
    for i, target in enumerate(TARGETS):
        table = pd.DataFrame(values[:, i], columns=names).T.groupby(level=0).sum().T
        table.insert(0, "blknr", test["blknr"].to_numpy())
        table.insert(1, "target", target)
        table.insert(2, "seed", seed)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def shap_values(df) -> pd.DataFrame:
    jobs = configs().to_dict("records")
    return pd.concat(Parallel(n_jobs=WORKERS)(
        delayed(explain_fold)(df, job.pop("seed"), job.pop("held_out"), job) for job in jobs),
        ignore_index=True)


def check(shap) -> None:
    """The contributions must add up to the predictions of the district validation."""
    total = np.expm1(shap[[*ALL_INPUTS, "base"]].sum(axis=1)).clip(lower=0)
    mean = total.groupby([shap["target"], shap["blknr"]]).mean()
    saved = pd.read_csv(RESULTS / "block_predictions.csv", dtype={"blknr": str}).set_index("blknr")
    for target in TARGETS:
        difference = (mean[target] / saved.loc[mean[target].index, f"{target}_predicted_mwh"] - 1).abs()
        print(f"  {target}: largest difference to the saved predictions {difference.max():.2%}")
        if difference.max() > 0.01:
            raise SystemExit("SHAP values do not match block_predictions.csv: rerun the models")


def grouped(shap) -> pd.DataFrame:
    out = shap[["blknr", "target", "seed"]].copy()
    for name, inputs in GROUPS.items():
        out[name] = shap[inputs].sum(axis=1)
    return out


def importance(shap, df) -> pd.DataFrame:
    """Mean absolute SHAP value per input group: typical effect and share of the total."""
    residential = set(df.loc[df["residential"], "blknr"])
    rows = []
    for name, part in {"all": shap, "residential": shap[shap["blknr"].isin(residential)]}.items():
        size = part[list(GROUPS)].abs().groupby([part["target"], part["seed"]]).mean()
        share = size.div(size.sum(axis=1), axis=0)
        for target in TARGETS:
            for group in GROUPS:
                rows.append({"blocks_scored": name, "target": target, "input": group,
                             "mean_abs_shap": size.loc[target, group].mean(),
                             "mean_abs_shap_sd": size.loc[target, group].std(ddof=1),
                             "typical_effect": np.expm1(size.loc[target, group].mean()),
                             "share": share.loc[target, group].mean()})
    out = pd.DataFrame(rows)
    return out.sort_values(["blocks_scored", "target", "mean_abs_shap"],
                           ascending=[True, True, False]).reset_index(drop=True)


def effects(blocks, df) -> pd.DataFrame:
    """Median effect of an input group per category, relative to the average
    prediction. The contributions of the other inputs are not included."""
    eras = df[list(ERAS)]
    main_era = eras.fillna(-1).idxmax(axis=1).map(ERAS).where(eras.notna().any(axis=1), "no data")
    height = pd.cut(df["mean_hoehe"], [0, 6, 10, 15, 20, np.inf], right=False,
                    labels=["below 6 m", "6–10 m", "10–15 m", "15–20 m", "20 m and more"])
    categories = {"building age": main_era, "urban structure type": df[STRUCTURE_TYPE],
                  "building function": df["dominant_function"],
                  "building height": height.astype(str)}
    tables = []
    for group, category in categories.items():
        names = pd.Series(category.to_numpy(), index=df["blknr"])
        effect = np.expm1(blocks[group])
        table = effect.groupby([blocks["target"], blocks["blknr"].map(names)]).agg(
            ["size", "median", lambda v: v.quantile(0.25), lambda v: v.quantile(0.75)])
        table.columns = ["blocks", "median_effect", "q25", "q75"]
        table = table.rename_axis(["target", "category"]).reset_index()
        table.insert(1, "input", group)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def predict_fold(df, inputs, seed, district, config) -> pd.DataFrame:
    held_out = df["district"] == district
    train, test = df[~held_out], df[held_out]
    fitted = MODELS[MAIN_MODEL][0](seed, inputs, **config).fit(train, log_targets(train))
    out = pd.DataFrame(np.maximum(np.expm1(fitted.predict(test)), 0), columns=list(TARGETS))
    return out.assign(blknr=test["blknr"].to_numpy(), seed=seed, model=MAIN_MODEL)


def drop_test(df) -> pd.DataFrame:
    """District validation without one input group at a time."""
    dropped = {"none": [], **GROUPS, "age, house type and structure type": [
        *GROUPS["building age"], *GROUPS["house type"], *GROUPS["urban structure type"]]}
    jobs = [(name, job) for name in dropped for job in configs().to_dict("records")]
    results = Parallel(n_jobs=WORKERS)(
        delayed(predict_fold)(df, [c for c in ALL_INPUTS if c not in dropped[name]],
                              job.pop("seed"), job.pop("held_out"), job) for name, job in jobs)
    tables = []
    for name in dropped:
        table = both(pd.concat([r for r, (n, _) in zip(results, jobs) if n == name]), df)
        table.insert(0, "dropped", name)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    df = load_blocks()
    df = df[df["train"]].reset_index(drop=True)
    shap = shap_values(df)
    check(shap)
    shap = grouped(shap)
    blocks = shap.groupby(["blknr", "target"])[list(GROUPS)].mean().reset_index()  # over the seeds
    for name, table in {"shap_importance": importance(shap, df),
                        "shap_effects": effects(blocks, df),
                        "input_drop_test": drop_test(df)}.items():
        save(table, name)
        show(table, name.replace("_", " "))
    blocks.to_csv(RESULTS / "shap_blocks.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
