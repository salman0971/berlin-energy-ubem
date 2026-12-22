"""Model inputs, the four models, the random split and the nested spatial cross-validation.

Used by run_models.py. Every model predicts both targets together (multi-output)
as log1p(MWh).
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold, ParameterSampler, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

TARGETS = {"electricity": "electricity_target_mwh", "heat": "heat_target_mwh"}
SIZE = ["total_floor_area", "block_area", "building_count", "ew2023"]
FUNCTION_SHARES = ["residential_share", "commercial_share", "industrial_share", "public_share"]
AGE = ["mean_construction_year", "era_to_1920", "era_1921_1950", "era_1951_1980",
       "era_1981_2000", "era_2001_2015", "detached_share", "semi_detached_share",
       "terraced_share", "other_house_share", "age_missing"]
NUMERIC = [*SIZE, "mean_hoehe", *FUNCTION_SHARES, *AGE]
STRUCTURE_TYPE = "urban_structure_type"
ALL_INPUTS = [*NUMERIC, STRUCTURE_TYPE]
FLOOR_AREA = ["total_floor_area"]

INNER_FOLDS = 3
N_CONFIGS = 12  # random configurations tried per outer fold
TEST_SHARE = 0.2  # random split


def add_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Function shares. The ancillary share is left out: the five add up to 1."""
    df = df.copy()
    for share in FUNCTION_SHARES:
        df[share] = df[share.replace("_share", "_fa")] / df["total_floor_area"]
    df[STRUCTURE_TYPE] = df[STRUCTURE_TYPE].fillna("unknown")
    return df


def one_hot():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def tree_inputs(inputs):
    """Missing building age stays empty; the tree models handle it themselves."""
    return ColumnTransformer([("num", "passthrough", [c for c in NUMERIC if c in inputs]),
                              ("type", one_hot(), [c for c in [STRUCTURE_TYPE] if c in inputs])])


def scaled_inputs(inputs):
    """Linear and neural network cannot read empty cells: missing building age
    becomes the training median and age_missing marks it."""
    size = [c for c in SIZE if c in inputs]
    rest = [c for c in NUMERIC if c in inputs and c not in SIZE]
    return ColumnTransformer([
        ("size", make_pipeline(FunctionTransformer(np.log1p), StandardScaler()), size),
        ("rest", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), rest),
        ("type", one_hot(), [c for c in [STRUCTURE_TYPE] if c in inputs])])


def linear(seed, inputs, **p):
    return make_pipeline(scaled_inputs(inputs), Ridge(**p))


def random_forest(seed, inputs, **p):
    return make_pipeline(tree_inputs(inputs), RandomForestRegressor(
        n_estimators=200, n_jobs=1, random_state=seed, **p))


def xgboost(seed, inputs, **p):
    return make_pipeline(tree_inputs(inputs), XGBRegressor(
        multi_strategy="multi_output_tree", tree_method="hist", subsample=0.8,
        n_jobs=1, random_state=seed, **p))


def neural_net(seed, inputs, **p):
    return make_pipeline(scaled_inputs(inputs), TransformedTargetRegressor(
        MLPRegressor(early_stopping=True, n_iter_no_change=15, max_iter=300,
                     batch_size=128, random_state=seed, **p), transformer=StandardScaler()))


# model -> (builder, search space)
MODELS = {
    "Linear": (linear, {"alpha": list(np.logspace(-2, 3, 12))}),
    "Random Forest": (random_forest, {
        "min_samples_leaf": [1, 2, 4, 8], "max_features": [0.3, 0.5, 0.8],
        "max_depth": [None, 20]}),
    "XGBoost": (xgboost, {
        "n_estimators": [200, 400, 700], "learning_rate": [0.03, 0.05, 0.1],
        "max_depth": [4, 6, 8], "min_child_weight": [1, 5, 10],
        "colsample_bytree": [0.5, 0.8], "reg_lambda": [1, 5]}),
    "Neural Net (MLP)": (neural_net, {
        "hidden_layer_sizes": [(64,), (64, 32), (128, 64), (64, 32, 16)],
        "alpha": [1e-4, 1e-3, 1e-2, 1e-1], "learning_rate_init": [5e-4, 1e-3, 3e-3]}),
}


def log_targets(df):
    return np.log1p(df[list(TARGETS.values())].to_numpy())


def tune(model, train, seed, inputs, by_district=True):
    """Best configuration of a random search; inner folds are whole districts,
    or random blocks for the random split.

    Also returns observed / predicted MWh per target over the inner folds: the
    back-transformation from the log scale makes totals too low.
    """
    build, space = MODELS[model]
    configs = list(ParameterSampler(space, N_CONFIGS, random_state=seed))
    splitter = GroupKFold if by_district else KFold
    folds = list(splitter(INNER_FOLDS, shuffle=True, random_state=seed)
                 .split(train, groups=train["district"] if by_district else None))
    y = log_targets(train)
    best = (np.inf, None, None)
    for config in configs:
        predicted = np.empty_like(y)
        for fit, check in folds:
            m = build(seed, inputs, **config).fit(train.iloc[fit], y[fit])
            predicted[check] = m.predict(train.iloc[check])
        error = np.mean((predicted - y) ** 2)
        if error < best[0]:
            best = (error, config, np.expm1(y).sum(axis=0) / np.expm1(predicted).sum(axis=0))
    return best[1], best[2]


def fit_fold(model, df, held_out, name, seed, inputs, by_district=True):
    """Tune and fit without the held-out rows, then predict them."""
    train = df[~held_out & df["train"].to_numpy()]
    config, ratio = tune(model, train, seed, inputs, by_district)
    fitted = MODELS[model][0](seed, inputs, **config).fit(train, log_targets(train))
    test = df[held_out]
    mwh = np.maximum(np.expm1(fitted.predict(test)), 0)
    out = pd.DataFrame(mwh, columns=list(TARGETS))
    out.insert(0, "blknr", test["blknr"].to_numpy())
    out.insert(1, "seed", seed)
    return out, {"model": model, "seed": seed, "held_out": name, **config,
                 **{f"total_ratio_{t}": r for t, r in zip(TARGETS, ratio)}}


def cross_validate(model, df, group_col, seeds, workers, inputs):
    """Out-of-fold predictions, leaving out one group at a time, for every seed.

    Only rows with train = True are learned from; all rows get a prediction from
    a model that has not seen their group.
    """
    groups = sorted(df[group_col].unique())
    jobs = [(seed, g) for seed in seeds for g in groups]
    results = Parallel(n_jobs=workers)(
        delayed(fit_fold)(model, df, (df[group_col] == g).to_numpy(), g, seed, inputs)
        for seed, g in jobs)
    return collect(results)


def random_split(model, df, seeds, workers, inputs, pool):
    """Train on 80 % of the blocks, predict the other 20 %; a new split per seed.

    The test blocks are drawn from pool (block numbers), so runs on a subset of
    the blocks are tested on the same blocks.
    """
    pool = np.sort(np.asarray(pool))
    jobs = []
    for seed in seeds:
        _, test = train_test_split(pool, test_size=TEST_SHARE, random_state=seed)
        jobs.append((df["blknr"].isin(test).to_numpy(), seed))
    return collect(Parallel(n_jobs=workers)(
        delayed(fit_fold)(model, df, held_out, "random 20 %", seed, inputs, by_district=False)
        for held_out, seed in jobs))


def random_folds(model, df, seeds, workers, inputs, n_folds):
    """Random k-fold over the blocks; a new fold assignment per seed.

    With n_folds = 12 every model learns from 11/12 of the blocks, as in the
    district test, so the two can be compared at the same training size.
    """
    jobs = []
    for seed in seeds:
        for i, (_, test) in enumerate(KFold(n_folds, shuffle=True, random_state=seed).split(df)):
            held_out = np.zeros(len(df), dtype=bool)
            held_out[test] = True
            jobs.append((held_out, f"random fold {i + 1}", seed))
    return collect(Parallel(n_jobs=workers)(
        delayed(fit_fold)(model, df, held_out, name, seed, inputs, by_district=False)
        for held_out, name, seed in jobs))


def collect(results):
    predictions = pd.concat([r[0] for r in results], ignore_index=True)
    return predictions, pd.DataFrame([r[1] for r in results])
