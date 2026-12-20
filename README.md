# Berlin block-level UBEM

A machine-learning framework that predicts annual energy consumption for Berlin's
building blocks from open municipal data (Umweltatlas / Geoportal Berlin).

The pipeline builds one table with all blocks, including two energy targets per
block: electricity and heat, in MWh for 2023. The models predict both targets
together from block features (floor area, height, building age, use, residents,
urban structure type). The main scope is residential blocks. They are tested on
blocks and on whole districts they have not seen.

## Quick start

Requires [pixi](https://pixi.sh). It installs Python, GDAL (with SpatiaLite)
and all libraries into a local `.pixi/` folder. No system installs are needed.

```bash
pixi run download   # fetch the raw layers from the Berlin WFS -> data/raw/  (~600 MB, resumable)
pixi run clean      # build the master table             -> data/master/
pixi run models     # validate the four models (~1 h)    -> results/
```

`pixi run all` runs all three steps. `pixi run models --resume` continues an
interrupted run, `--evaluate-only` rebuilds the result tables from saved predictions.

## Pipeline

| Script | What it does |
|---|---|
| `download_data.py` | Downloads twelve layers from `gdi.berlin.de` WFS in EPSG:25833, paged and resumable. Writes `data/raw/manifest.json` (URL, date, feature count, SHA-256). |
| `clean_data.py` | 1. Buildings: floor area = footprint × storeys (missing/0 storeys → 1); function bucket from `config/function_buckets.csv`; centroids.<br>2. Population: centroids.<br>3. Assigns centroids to blocks (R-tree prefilter + `ST_Within`) and aggregates per block.<br>4. Block rules and energy targets (`energy_targets.py`, see below).<br>5. Building age, house types and urban structure type (`block_character.py`, see below).<br>6. Master table: all 16,390 blocks, with block area, intensities, population density, dominant function, carriers, status, targets and block character. |
| `run_models.py` | Cross-validation, error tables and checks (`models.py`, see Validation), and typology clusters: K-means (k = 6) on block character without energy use. |

Every run writes `data/master/columns_used.txt`, which lists the exact source
column behind each master-table value and the download date.

## Energy targets

| Target | Contents |
|---|---|
| `electricity_target_mwh` | metered electricity − electric heating |
| `heat_target_mwh` | gas + district heating + electric heating + oil + coal + wood |

Gas and district heating are metered. Electric heating, oil, coal and wood are
estimated from the municipal heat plan (heat use of the block × energy share).
The metered district heating layer covers the main network only and has gaps
there too, so district heating is estimated the same way in blocks where the heat
plan shows it and the metered layer does not (`dh_estimated_mwh`). Metered values
are never changed.
`heat_estimated_share` gives the estimated part per block.

`block_status` says whether a block is used:

| Status | Blocks |
|---|---|
| in scope | 10,833 |
| no buildings | 2,158 |
| no electricity figure | 1,699 |
| gas hidden (privacy) | 1,312 |
| gas unknown | 235 |
| heat implausibly low | 80 |
| buildings missing | 29 |
| heat implausibly high | 24 |
| electric heating above metered electricity | 20 |

In scope, 24 % of the heat target is estimated.

- Missing metered district heating counts as 0.
- "No figure" for gas counts as 0 if the block has metered district heating, or
  if the heat plan shows no gas but another heat source.
- "Heat implausibly low": at least 50 residents, but less than 20 kWh heat per m²
  floor area.
- "Heat implausibly high": more than 500 kWh heat per m² floor area. This is fuel
  of heating plants or industrial processes, or floor area is missing.
- "Buildings missing": at least 50 residents, but less than 15 m² floor area per
  resident.
- These three are plausibility checks only, not targets or model inputs.
- `other_network = 1` marks blocks in areas of heat networks that the metered
  district heating layer does not cover.
- No value is filled from another year.

## Block character

| Column | Contents |
|---|---|
| `mean_construction_year` | mean over the residential buildings, from the decade of each building |
| `era_*` | share of residential buildings per era (to 1920, 1921–1950, 1951–1980, 1981–2000, 2001–2015) |
| `detached_share`, `semi_detached_share`, `terraced_share`, `other_house_share` | share of residential buildings per house type |
| `age_missing` | 1 = no building age data for the block |
| `urban_structure_type` | one of 10 types, the one with the largest area in the block |
| `structure_type_share` | area share of that type in the block |

- The 51 types in the population layer (`typklar`) are grouped into 10 in
  `config/urban_structure_types.csv`.
- Both layers describe sub-blocks. They are matched to blocks by block number, or
  by location where the block numbers differ.
- Building age covers residential buildings up to 2015. In scope, 490 blocks have
  no age data. Their age columns stay empty.
- Counts of 1 to 3 buildings for 2011–2015 are published as a range and counted as 2.

## Validation

Four models (linear, random forest, XGBoost, neural network) predict
`log1p(MWh)` of both targets at once from floor area, block area, building count,
residents, mean height, four function shares, building age, house types and
structure type. Heating systems are not an input.

- **Scope:** residential blocks, where housing has the largest floor area share
  (`dominant_function`): 9,920 of the 10,833 blocks in scope, with 67 % of the
  electricity and 81 % of the heat. Commercial, public and industrial blocks
  depend on what happens inside the buildings, which no input describes. They are
  reported separately.
- **Block prediction:** trained on a random 80 % of the residential blocks, tested
  on the other 20 %. Each seed draws a new split.
- **By district (spatial validation):** each of the 12 districts is predicted by a model
  trained on the other 11.
- **By structure type:** the same with the 10 urban structure types.
- **Comparisons:** XGBoost and the linear model with floor area as the only input;
  XGBoost trained on blocks of all functions. Both are tested on the same
  residential blocks as the main models.
- **Tuning:** 12 random configurations per training set, compared on 3 inner
  folds of whole districts (random blocks for the 80/20 split). The test blocks are
  never used for tuning.
- **Seeds:** everything is repeated with 5 seeds. The tables give mean and standard
  deviation (`_sd`).
- **Sensitivity:** the main model without oil-heated blocks, without blocks whose
  heat is fully estimated, and with the "buildings missing" and "heat implausibly
  high" blocks. Each run is compared with the main model on the same blocks.
- **District check:** gas and district heating per district against the official
  2023 totals. The official totals include all functions, so the other blocks are
  predicted by the model trained on all functions.
- Tree models handle missing building age themselves. For the linear model and the
  neural network it is replaced by the training median and marked by `age_missing`.

## Data

| Layer | WFS typeName | Year | Used for |
|---|---|---|---|
| Building heights | `ua_gebaeudehoehen:gebaeudehoehen` | current | buildings |
| Electricity | `ua_stromverbrauch:a_verbrauchstromblock` | 2023 (`verbrauch_mwh2023`) | block shapes, electricity |
| Gas | `ua_gas:a_sp08_10_3verbrauchgasblock` | 2023 (`verbrauch_mwh`) | heat |
| District heating | `ua_fernwaerme:a_verbrauchfwblock` | 2023 (`verbrauch_mwh`) | heat |
| Population density | `ua_einwohnerdichte_2023:einwohnerdichte2023` | 2023 (`ew2023`, `typklar`) | residents, urban structure type |
| Gas per district | `ua_gas:b_sp08_10_3verbrauchgasbez` | 2023 (`j2023g`) | districts, district check |
| District heating per district | `ua_fernwaerme:b_verbrauchfwbez` | 2023 (`j2023g`) | district check |
| Heat use per hectare | `waermeplanung:ba_waermeverbrauchsdichte` | mean 2021–2023 | estimated carriers |
| Energy shares | `waermeplanung:bc_endenergie_hauptquelle` | mean 2021–2023, chimney sweeps 2024 | estimated carriers, block rules |
| Heat supply areas | `waermeplanung:ae_waermeversorgungsgeb_2025` | 2025 | `other_network` |
| Local heat networks | `waermeplanung:bu_nahwaermenetz` | 2025 | `other_network` |
| Building age | `ua_gebaeudealter:ua_gebaeudealter_baualter` | 2016 | building age, house types |

The gas and district heating layers do not label their current column with a
year. It is 2023: in the district layers of the same services, the column
`aktuellstes_jahr` equals `j2023g` in all 12 districts.

The solar share in the heat plan (`ant_solartherm`) is not used. In the published
layer it repeats the coal share in every block.

Source: Umweltatlas / Geoportal Berlin. Energy layers: Datenlizenz Deutschland –
Zero – 2.0 (`dl-de-zero-2.0`). Heat plan (Wärmeplanung): CC BY 4.0.

`data/raw/` is not committed. `data/master/` and `results/` are committed.

## Results

All results are for residential blocks and the mean of 5 seeds. MAE (%) and
CV(RMSE) are relative to the mean block. NMBE below 0 means the total is
predicted too low.

Block prediction, random 80/20 split, 1,984 test blocks (`results/random_split.csv`):

| Target | Model | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|
| Electricity | **XGBoost** | 0.924 | 0.68 | 112 | 22 % | 89 % | −5 % | 14 % |
| | Random Forest | 0.924 | 0.70 | 110 | 22 % | 86 % | −5 % | 14 % |
| | Neural Net (MLP) | 0.920 | 0.70 | 115 | 23 % | 86 % | −4 % | 15 % |
| | Linear | 0.913 | 0.71 | 116 | 23 % | 85 % | −5 % | 17 % |
| Heat | **XGBoost** | 0.937 | 0.85 | 332 | 18 % | 47 % | −3 % | 12 % |
| | Random Forest | 0.935 | 0.87 | 333 | 18 % | 45 % | −4 % | 13 % |
| | Neural Net (MLP) | 0.933 | 0.86 | 343 | 18 % | 46 % | −3 % | 13 % |
| | Linear | 0.931 | 0.86 | 350 | 19 % | 46 % | −3 % | 13 % |

Leave-one-district-out validation, 9,920 blocks (`results/district_cv.csv`):

| Target | Model | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|
| Electricity | **XGBoost** | 0.923 | 0.71 | 116 | 23 % | 86 % | −6 % | 15 % |
| | Random Forest | 0.923 | 0.71 | 115 | 23 % | 85 % | −6 % | 15 % |
| | Neural Net (MLP) | 0.918 | 0.73 | 119 | 23 % | 83 % | −5 % | 15 % |
| | Linear | 0.912 | 0.72 | 119 | 23 % | 84 % | −6 % | 17 % |
| Heat | **XGBoost** | 0.932 | 0.83 | 357 | 19 % | 52 % | −4 % | 13 % |
| | Random Forest | 0.930 | 0.84 | 358 | 19 % | 50 % | −5 % | 13 % |
| | Neural Net (MLP) | 0.929 | 0.85 | 360 | 19 % | 49 % | −3 % | 13 % |
| | Linear | 0.926 | 0.84 | 373 | 20 % | 51 % | −4 % | 14 % |

XGBoost is the main model. The four models are close to each other.

Comparisons on the same test blocks, random 80/20 split (`results/comparisons.csv`):

| Target | Run | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|
| Electricity | all inputs | 0.924 | 0.68 | 112 | 22 % | 89 % | −5 % | 14 % |
| | floor area only | 0.906 | 0.65 | 126 | 25 % | 93 % | −5 % | 18 % |
| | floor area only, linear | 0.906 | 0.67 | 123 | 25 % | 90 % | −7 % | 18 % |
| | trained on all functions | 0.924 | 0.70 | 112 | 22 % | 86 % | −5 % | 14 % |
| Heat | all inputs | 0.937 | 0.85 | 332 | 18 % | 47 % | −3 % | 12 % |
| | floor area only | 0.914 | 0.82 | 399 | 21 % | 52 % | −4 % | 16 % |
| | floor area only, linear | 0.913 | 0.84 | 398 | 21 % | 49 % | −3 % | 16 % |
| | trained on all functions | 0.936 | 0.87 | 331 | 18 % | 45 % | −4 % | 13 % |

- **Floor area** alone explains most of the differences between blocks. The other
  inputs lower the median error from 18 % to 14 % for electricity and from 16 % to
  12 % for heat.
- **Training on all functions** gives the same results for residential blocks.
- **By structure type:** XGBoost reaches R² (log) 0.919 for electricity and
  0.929 for heat on structure types it has not seen.
- **Skew:** energy use is strongly skewed, so a few very large users dominate
  R² (MWh) and CV(RMSE). Their standard deviation over the 80/20 splits is in the file.
- **Excluded blocks:** with the "buildings missing" and "heat implausibly high"
  blocks, heat falls to R² (MWh) 0.74 and CV(RMSE) 68 %.
- **Estimated heat:** training without oil-heated blocks or without fully estimated
  blocks changes R² (log) by less than 0.01 on the same blocks.

Other functions, XGBoost trained on all functions, by district
(`results/errors_by_function.csv`):

| Function | Blocks | Electricity: median error | Electricity: MAE (%) | Heat: median error | Heat: MAE (%) |
|---|---|---|---|---|---|
| residential | 9,920 | 15 % | 23 % | 13 % | 19 % |
| commercial | 361 | 45 % | 52 % | 26 % | 38 % |
| public | 329 | 35 % | 53 % | 29 % | 39 % |
| industrial | 223 | 49 % | 64 % | 34 % | 49 % |

District check, gas and district heating against the official totals
(`results/district_check.csv`): the blocks in scope hold 74 % of the official use.
The model predicts 70 % for the same blocks and 85 % for all blocks with buildings.

Files in `results/`:

| File | Contents |
|---|---|
| `random_split.csv` | four models, 80/20 split |
| `district_cv.csv` | four models, by district |
| `structure_type_cv.csv` | four models, by structure type |
| `comparisons.csv` | main models against floor area only and against training on all functions |
| `sensitivity.csv` | sensitivity runs |
| `errors_by_group.csv` | errors per district, structure type and data flag |
| `errors_by_function.csv` | errors per function, model trained on all functions |
| `district_check.csv`, `heat_plan_check.csv` | comparison with official totals and the heat plan |
| `block_predictions.csv` | measured and predicted values per block with buildings |
| `tuning.csv` | chosen model settings |
| `cluster_selection.csv`, `cluster_profiles.csv`, `block_clusters.csv` | typology clusters (all blocks in scope) |
