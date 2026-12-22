# Berlin block-level UBEM

A machine-learning framework that predicts annual energy consumption for Berlin's
building blocks from open municipal data (Umweltatlas / Geoportal Berlin).

The pipeline builds one table with all blocks, including two energy targets per
block: electricity and heat, in MWh for 2023. The models predict both targets
together from block features (floor area, height, building age, use, residents,
urban structure type). They are trained on all blocks, tested on blocks and on
whole districts they have not seen, and scored for all blocks and for residential
blocks.

Research questions, related work and limitations: [docs/paper.md](docs/paper.md).

## Quick start

Requires [pixi](https://pixi.sh). It installs Python, GDAL (with SpatiaLite)
and all libraries into a local `.pixi/` folder. No system installs are needed.

```bash
pixi run download   # fetch the raw layers from the Berlin WFS -> data/raw/  (~600 MB, resumable)
pixi run clean      # build the master table             -> data/master/
pixi run models     # validate the four models (~1 h)    -> results/
pixi run co2        # CO2 emissions per block            -> results/co2_*.csv
pixi run explain    # what drives the predictions (SHAP) -> results/shap_*.csv
pixi run figures    # figures for the paper             -> figures/
```

`pixi run all` runs all six steps. `pixi run models --resume` continues an
interrupted run, `--evaluate-only` rebuilds the result tables from saved predictions.

## Pipeline

| Script | What it does |
|---|---|
| `download_data.py` | Downloads twelve layers from `gdi.berlin.de` WFS in EPSG:25833, paged and resumable. Writes `data/raw/manifest.json` (URL, date, feature count, SHA-256). |
| `clean_data.py` | 1. Buildings: floor area = footprint × storeys (missing/0 storeys → 1); function bucket from `config/function_buckets.csv`; centroids.<br>2. Population: centroids.<br>3. Assigns centroids to blocks (R-tree prefilter + `ST_Within`) and aggregates per block.<br>4. Block rules and energy targets (`energy_targets.py`, see below).<br>5. Building age, house types and urban structure type (`block_character.py`, see below).<br>6. Master table: all 16,390 blocks, with block area, intensities, population density, dominant function, carriers, status, targets and block character. |
| `run_models.py` | Cross-validation, error tables and checks (`models.py`, see Validation), and typology clusters: K-means (k = 6) on block character without energy use. |
| `emissions.py` | CO₂ per block from the targets and from the predictions (see CO₂ emissions). |
| `explain.py` | SHAP values and drop test: which inputs drive the predictions (see Explainability). |
| `figures.py` | All figures of the paper, and the comparison of urban structure types with the clusters. |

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

- **Scope:** the models are trained on all 10,833 blocks in scope. Every result is
  given for all blocks and for residential blocks, where housing has the largest
  floor area share (`dominant_function`): 9,920 blocks with 67 % of the electricity
  and 81 % of the heat. Commercial, public and industrial blocks depend on what
  happens inside the buildings, which no input describes.
- **Block prediction:** trained on a random 80 % of the blocks, tested on the other
  20 %. Each seed draws a new split.
- **By district (spatial validation):** each of the 12 districts is predicted by a model
  trained on the other 11.
- **By structure type:** the same with the 10 urban structure types.
- **Training size check:** XGBoost on random 12-fold splits, so every model learns
  from 11/12 of the blocks as in the district test (`results/training_size_check.csv`).
- **Comparisons:** XGBoost and the linear model with floor area as the only input;
  XGBoost trained on residential blocks only. Both are tested on the same blocks as
  the main models.
- **Tuning:** 12 random configurations per training set, compared on 3 inner
  folds of whole districts (random blocks for the 80/20 and 12-fold splits). The test blocks are
  never used for tuning.
- **Seeds:** everything is repeated with 5 seeds. The tables give mean and standard
  deviation (`_sd`).
- **Sensitivity:** the main model without oil-heated blocks, without blocks whose
  heat is fully estimated, and with the "buildings missing" and "heat implausibly
  high" blocks. Each run is compared with the main model on the same blocks.
- **District check:** gas and district heating per district against the official
  2023 totals.
- Tree models handle missing building age themselves. For the linear model and the
  neural network it is replaced by the training median and marked by `age_missing`.

## CO₂ emissions

CO₂ is calculated from the energy values. No extra model is trained.

- Electricity: MWh × factor of the German grid.
- Heat: MWh × heating factor of the block = Σ(energy × factor) ÷ Σ energy over its
  energy carriers. Blocks without a target take the mix from the metered values and
  the heat plan, otherwise the city mean (208 kg/MWh). The city mean is also the
  default for use without data on the carriers.
- Predicted CO₂ uses the by-district predictions, so no block was seen in training.

| kg CO₂/MWh, 2023 | Electricity | District heating | Gas | Oil | Coal | Wood |
|---|---|---|---|---|---|---|
| Factor | 365 | 220 | 182 | 266 | 358 | 0 |

Source: Amt für Statistik Berlin-Brandenburg. `config/emission_factors.csv` has the
factors for 2015–2024 (2024 preliminary). Gas is per MWh gross calorific value, as
billed. Coal is lignite briquettes, the coal used by households in the Berlin energy
balance. Wood counts as CO₂-neutral. Direct CO₂ only, no upstream emissions.

## Explainability

- **SHAP values** split each prediction into one contribution per input. They are
  calculated by XGBoost itself (`pred_contribs`), on the log scale. Every block is
  explained by models that have not seen its district; the contributions add up to
  the predictions of the district validation.
- Inputs that describe the same thing are added up to nine groups.
- **Drop test:** SHAP divides the credit between inputs that carry the same
  information. So the district validation is repeated without each group, with the
  tuned settings kept.
- Both show what the model uses, not cause and effect.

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

Mean of 5 seeds, XGBoost first. MAE (%) and CV(RMSE) are relative to the mean
block. NMBE below 0 means the total is predicted too low.

Block prediction, random 80/20 split (`results/random_split.csv`):

| Target | Blocks | Model | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | all (2,167) | **XGBoost** | 0.907 | 0.53 | 222 | 33 % | 177 % | −10 % | 15 % |
| | | Random Forest | 0.908 | 0.54 | 217 | 32 % | 177 % | −12 % | 15 % |
| | | Neural Net (MLP) | 0.902 | 0.52 | 227 | 34 % | 179 % | −11 % | 16 % |
| | | Linear | 0.894 | 0.52 | 226 | 34 % | 182 % | −13 % | 18 % |
| | residential (1,980) | **XGBoost** | 0.930 | 0.71 | 113 | 22 % | 88 % | −7 % | 14 % |
| | | Random Forest | 0.930 | 0.70 | 112 | 22 % | 89 % | −7 % | 14 % |
| | | Neural Net (MLP) | 0.924 | 0.69 | 119 | 23 % | 91 % | −7 % | 15 % |
| | | Linear | 0.918 | 0.70 | 120 | 23 % | 90 % | −8 % | 17 % |
| Heat | all (2,167) | **XGBoost** | 0.922 | 0.73 | 472 | 22 % | 81 % | −5 % | 13 % |
| | | Random Forest | 0.920 | 0.71 | 477 | 23 % | 84 % | −6 % | 13 % |
| | | Neural Net (MLP) | 0.919 | 0.74 | 477 | 22 % | 79 % | −5 % | 14 % |
| | | Linear | 0.917 | 0.72 | 485 | 23 % | 82 % | −5 % | 14 % |
| | residential (1,980) | **XGBoost** | 0.935 | 0.85 | 335 | 18 % | 47 % | −3 % | 12 % |
| | | Random Forest | 0.932 | 0.85 | 341 | 18 % | 48 % | −4 % | 12 % |
| | | Neural Net (MLP) | 0.930 | 0.84 | 351 | 19 % | 49 % | −4 % | 13 % |
| | | Linear | 0.928 | 0.84 | 353 | 19 % | 49 % | −3 % | 13 % |

Leave-one-district-out validation (`results/district_cv.csv`):

| Target | Blocks | Model | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | all (10,833) | **XGBoost** | 0.903 | 0.48 | 238 | 34 % | 222 % | −13 % | 16 % |
| | | Random Forest | 0.904 | 0.45 | 236 | 34 % | 230 % | −14 % | 16 % |
| | | Neural Net (MLP) | 0.898 | 0.48 | 243 | 35 % | 223 % | −12 % | 17 % |
| | | Linear | 0.891 | 0.43 | 244 | 35 % | 233 % | −15 % | 18 % |
| | residential (9,920) | **XGBoost** | 0.923 | 0.73 | 115 | 23 % | 83 % | −6 % | 15 % |
| | | Random Forest | 0.924 | 0.72 | 114 | 22 % | 84 % | −6 % | 15 % |
| | | Neural Net (MLP) | 0.918 | 0.72 | 118 | 23 % | 84 % | −6 % | 16 % |
| | | Linear | 0.912 | 0.72 | 120 | 24 % | 84 % | −7 % | 17 % |
| Heat | all (10,833) | **XGBoost** | 0.919 | 0.71 | 493 | 23 % | 84 % | −6 % | 14 % |
| | | Random Forest | 0.917 | 0.69 | 500 | 23 % | 88 % | −7 % | 14 % |
| | | Neural Net (MLP) | 0.916 | 0.72 | 499 | 23 % | 83 % | −6 % | 14 % |
| | | Linear | 0.914 | 0.70 | 510 | 24 % | 86 % | −6 % | 15 % |
| | residential (9,920) | **XGBoost** | 0.932 | 0.85 | 353 | 19 % | 49 % | −4 % | 13 % |
| | | Random Forest | 0.930 | 0.85 | 356 | 19 % | 49 % | −4 % | 13 % |
| | | Neural Net (MLP) | 0.928 | 0.85 | 364 | 19 % | 49 % | −4 % | 13 % |
| | | Linear | 0.926 | 0.84 | 371 | 19 % | 50 % | −3 % | 14 % |

XGBoost is the main model. The four models are close to each other.

Comparisons on the same test blocks, random 80/20 split (`results/comparisons.csv`):

| Target | Blocks | Run | R² (log) | R² (MWh) | MAE (MWh) | MAE (%) | CV(RMSE) | NMBE | Median error |
|---|---|---|---|---|---|---|---|---|---|
| Electricity | all | all inputs | 0.907 | 0.53 | 222 | 33 % | 177 % | −10 % | 15 % |
| | | floor area only | 0.882 | 0.48 | 238 | 35 % | 188 % | −13 % | 20 % |
| | | floor area only, linear | 0.877 | 0.43 | 240 | 36 % | 197 % | −17 % | 20 % |
| | residential | all inputs | 0.930 | 0.71 | 113 | 22 % | 88 % | −7 % | 14 % |
| | | floor area only | 0.910 | 0.71 | 129 | 25 % | 89 % | −3 % | 18 % |
| | | floor area only, linear | 0.910 | 0.67 | 129 | 25 % | 95 % | −5 % | 19 % |
| | | trained on residential only | 0.929 | 0.70 | 114 | 22 % | 90 % | −6 % | 14 % |
| Heat | all | all inputs | 0.922 | 0.73 | 472 | 22 % | 81 % | −5 % | 13 % |
| | | floor area only | 0.895 | 0.68 | 559 | 26 % | 89 % | −7 % | 17 % |
| | | floor area only, linear | 0.896 | 0.70 | 555 | 26 % | 85 % | −5 % | 17 % |
| | residential | all inputs | 0.935 | 0.85 | 335 | 18 % | 47 % | −3 % | 12 % |
| | | floor area only | 0.910 | 0.82 | 410 | 22 % | 53 % | −7 % | 16 % |
| | | floor area only, linear | 0.909 | 0.82 | 408 | 22 % | 53 % | −6 % | 16 % |
| | | trained on residential only | 0.935 | 0.84 | 339 | 18 % | 50 % | −3 % | 12 % |

- **Floor area** alone explains most of the differences between blocks. The other
  inputs lower the median error from 20 % to 15 % for electricity and from 17 % to
  13 % for heat (all blocks).
- **Training on residential blocks only** gives the same results for residential
  blocks.
- **By structure type:** XGBoost reaches R² (log) 0.897 for electricity and
  0.915 for heat on structure types it has not seen (all blocks).
- **Training size:** at the same training size as the district test (random
  12-fold), the median error is 15.2 % for electricity and 13.1 % for heat, against
  16.0 % and 13.6 % for unseen districts (all blocks). Unseen districts cost
  0.5–1 percentage point.
- **Skew:** energy use is strongly skewed, so a few very large users dominate
  R² (MWh) and CV(RMSE). Their standard deviation over the 80/20 splits is in the file.
- **Excluded blocks:** with the "buildings missing" and "heat implausibly high"
  blocks, heat falls to R² (MWh) 0.39 and CV(RMSE) 180 % (all blocks).
- **Estimated heat:** training without oil-heated blocks or without fully estimated
  blocks changes R² (log) by less than 0.01 on the same blocks.

By function, XGBoost by district (`results/errors_by_function.csv`):

| Function | Blocks | Electricity: median error | Electricity: MAE (%) | Heat: median error | Heat: MAE (%) |
|---|---|---|---|---|---|
| residential | 9,920 | 15 % | 23 % | 13 % | 19 % |
| commercial | 361 | 45 % | 52 % | 26 % | 38 % |
| public | 329 | 35 % | 53 % | 29 % | 39 % |
| industrial | 223 | 49 % | 64 % | 34 % | 49 % |

District check, gas and district heating against the official totals
(`results/district_check.csv`): the blocks in scope hold 74 % of the official use.
The model predicts 70 % for the same blocks and 85 % for all blocks with buildings.
The models predict log(1 + MWh); back on the MWh scale this is close to the median,
so sums are too low. Multiplied by the observed / predicted ratio of the inner
folds (heat, mean 1.07 per district), the sums reach 75 % (same blocks) and 91 %
(all blocks) (`*_corrected` columns). Single blocks are not corrected.

CO₂ (`results/co2_*.csv`): the blocks in scope emit 7.60 Mt, 76 % of it in residential
blocks. Electricity without heating causes 36 %, gas 30 %, district heating 19 %, oil 14 %,
coal 1 %.

| Blocks | Heating factor | R² (log) | R² (t) | MAE (%) | NMBE | Median error |
|---|---|---|---|---|---|---|
| all | block mix | 0.943 | 0.66 | 23 % | −9 % | 12 % |
| | city mean | 0.938 | 0.66 | 24 % | −9 % | 14 % |
| residential | block mix | 0.956 | 0.87 | 17 % | −5 % | 11 % |
| | city mean | 0.950 | 0.86 | 18 % | −5 % | 13 % |

This is a limitation of the open data: oil and coal are not metered per block, and the
open sources disagree. The heat plan shows more than the official energy balance: 3.96 TWh oil in
the blocks in scope against 3.19 TWh in all of Berlin, and 0.22 against 0.07 TWh coal
(`co2_carriers.csv`). The estimates are not scaled. If the balance is right, observed CO₂
is at least 3 % too high.

Drivers, all blocks (`results/shap_importance.csv`, `input_drop_test.csv`):

| Input | SHAP share: electricity | SHAP share: heat | Median error without it: electricity | Median error without it: heat |
|---|---|---|---|---|
| all inputs | | | 16.0 % | 13.6 % |
| floor area | 64 % | 64 % | 17.4 % | 15.7 % |
| residents | 12 % | 13 % | 17.3 % | 13.7 % |
| building age | 4 % | 6 % | 16.6 % | 14.1 % |
| building height | 3 % | 4 % | 16.0 % | 14.1 % |
| building count | 2 % | 4 % | 16.0 % | 13.7 % |
| building function | 9 % | 3 % | 16.9 % | 13.6 % |
| block area | 3 % | 3 % | 16.1 % | 13.7 % |
| house type | 2 % | 2 % | 16.1 % | 13.6 % |
| urban structure type | 1 % | 1 % | 16.1 % | 13.6 % |
| age, house type and structure type together | | | 16.9 % | 14.7 % |

- **Floor area** makes up about two thirds of the explanation, residents 12–13 %.
- **Building function** matters for electricity: commercial +70 %, industrial +81 %
  (median effect on the prediction, `shap_effects.csv`).
- **Building age** matters more for heat: blocks built mainly 1921–1950 +6 %, mainly
  2001–2015 −16 %.
- **Urban structure type** can be left out without loss. The other inputs already
  carry its information.

**Structure types and clusters:** the K-means clusters, built without the official
types, agree partly with them (adjusted Rand index 0.45, 1 = same groups). The clusters
separate function and building height, but not building period: interwar, post-war,
large estate and recent housing mostly share one cluster.

Files in `figures/`:

| File | Contents |
|---|---|
| `map_predictions.png` | predicted electricity, heat and CO₂ per hectare, and which blocks have data |
| `map_errors.png` | error per block, by-district validation |
| `predicted_vs_target.png` | predicted against target values |
| `district_check.png` | gas and district heating per district against the official totals |
| `drivers.png` | SHAP shares of the inputs |
| `correlation.png` | correlation of energy use and block features |
| `structure_types_vs_clusters.png` | urban structure types against K-means clusters |

Files in `results/` (most tables: `blocks_scored` = all or residential):

| File | Contents |
|---|---|
| `random_split.csv` | four models, 80/20 split |
| `district_cv.csv` | four models, by district |
| `structure_type_cv.csv` | four models, by structure type |
| `comparisons.csv` | main models against floor area only and against training on residential blocks only |
| `sensitivity.csv` | sensitivity runs |
| `errors_by_group.csv` | errors per district, structure type and data flag |
| `errors_by_function.csv` | errors per function |
| `district_check.csv`, `heat_plan_check.csv` | comparison with official totals and the heat plan |
| `block_predictions.csv` | measured and predicted values per block with buildings |
| `co2_blocks.csv`, `co2_districts.csv` | observed and predicted CO₂ per block (t) and district (kt) |
| `co2_carriers.csv` | energy and CO₂ per carrier, with the official energy balance |
| `co2_accuracy.csv` | predicted against observed CO₂ |
| `shap_importance.csv`, `shap_effects.csv` | SHAP values per input group and per category |
| `shap_blocks.csv` | SHAP values per block (log scale, mean of the seeds) |
| `input_drop_test.csv` | district validation without one input group |
| `cluster_comparison.csv` | blocks per urban structure type and cluster, adjusted Rand index |
| `tuning.csv` | chosen model settings |
| `cluster_selection.csv`, `cluster_profiles.csv`, `block_clusters.csv` | typology clusters |

## License

- **Code** (`*.py`, `pixi.toml`, `config/`): MIT, see [LICENSE](LICENSE).
- **Results, figures and docs** (`results/`, `figures/`, `docs/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Input data** comes from the Geoportal Berlin web feature services
  (`download_data.py`) under the providers' own licenses. `data/master/` is
  derived from them.

| Layers | License | Source note |
|---|---|---|
| electricity, gas, district heating, building heights, building age | [dl-de/zero-2-0](https://www.govdata.de/dl-de/zero-2-0) | none required |
| population density 2023 | [CC BY 3.0 DE](https://creativecommons.org/licenses/by/3.0/de/) | Amt für Statistik Berlin-Brandenburg / Einwohnerdichte 2023 (Umweltatlas) |
| heat plan (Wärmeplanung) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | Geoportal / Wärmeplanung |

Licenses as stated in the services' metadata (GetCapabilities), checked December 2026.
