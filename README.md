# Berlin block-level UBEM

A machine-learning framework that predicts annual energy consumption for Berlin's
building blocks from open municipal data (Umweltatlas / Geoportal Berlin).

The pipeline builds one table with all blocks, including two energy targets per
block: electricity and heat, in MWh for 2023. The models still predict metered
electricity only.

## Quick start

Requires [pixi](https://pixi.sh). It installs Python, GDAL (with SpatiaLite)
and all libraries into a local `.pixi/` folder. No system installs are needed.

```bash
pixi run download   # fetch the raw layers from the Berlin WFS -> data/raw/  (~600 MB, resumable)
pixi run clean      # build the master table             -> data/master/
pixi run models     # train and compare the four models   -> results/
```

`pixi run all` runs all three steps.

## Pipeline

| Script | What it does |
|---|---|
| `download_data.py` | Downloads ten layers from `gdi.berlin.de` WFS in EPSG:25833, paged and resumable. Writes `data/raw/manifest.json` (URL, date, feature count, SHA-256). |
| `clean_data.py` | 1. Buildings: floor area = footprint × storeys (missing/0 storeys → 1); function bucket from `config/function_buckets.csv`; centroids.<br>2. Population: centroids.<br>3. Assigns centroids to blocks (R-tree prefilter + `ST_Within`) and aggregates per block.<br>4. Block rules and energy targets (`energy_targets.py`, see below).<br>5. Building age, house types and urban structure type (`block_character.py`, see below).<br>6. Master table: all 16,390 blocks, with block area, intensities, population density, dominant function, carriers, status, targets and block character. |
| `run_models.py` | Scope: blocks with buildings and consumption > 0 (12,533). Three analyses:<br>1. **Consumption model**: target `log1p(MWh)`. Linear, Random Forest, XGBoost and MLP on one 80/20 split (seed 42).<br>2. **Intensity model**: target `log1p(MWh / m² floor area)`, size-independent features only (function shares, height, population density, dominant share, block area, building count). Same four models and split.<br>3. **Typology clustering**: K-means (k = 6) on block character (function shares, height, residents per floor area, building density). Consumption is not used, so it can be compared across clusters afterwards. |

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
| in scope | 10,886 |
| no buildings | 2,158 |
| no electricity figure | 1,699 |
| gas hidden (privacy) | 1,312 |
| gas unknown | 235 |
| heat implausibly low | 80 |
| electric heating above metered electricity | 20 |

In scope, 23 % of the heat target is estimated.

- Missing metered district heating counts as 0.
- "No figure" for gas counts as 0 if the block has metered district heating, or
  if the heat plan shows no gas but another heat source.
- "Heat implausibly low": at least 50 residents, but less than 20 kWh heat per m²
  floor area. This is a plausibility check only, not a target or a model input.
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
| `urban_structure_type` | one of 16 types, the one with the largest area in the block |
| `structure_type_share` | area share of that type in the block |

- The 51 types in the population layer (`typklar`) are grouped into 16 in
  `config/urban_structure_types.csv`.
- Both layers describe sub-blocks. They are matched to blocks by block number, or
  by location where the block numbers differ.
- Building age covers residential buildings up to 2015. In scope, 499 blocks have
  no age data. Their age columns stay empty.
- Counts of 1 to 3 buildings for 2011–2015 are published as a range and counted as 2.

## Data

| Layer | WFS typeName | Year | Used for |
|---|---|---|---|
| Building heights | `ua_gebaeudehoehen:gebaeudehoehen` | current | buildings |
| Electricity | `ua_stromverbrauch:a_verbrauchstromblock` | 2023 (`verbrauch_mwh2023`) | block shapes, electricity |
| Gas | `ua_gas:a_sp08_10_3verbrauchgasblock` | 2023 (`verbrauch_mwh`) | heat |
| District heating | `ua_fernwaerme:a_verbrauchfwblock` | 2023 (`verbrauch_mwh`) | heat |
| Population density | `ua_einwohnerdichte_2023:einwohnerdichte2023` | 2023 (`ew2023`, `typklar`) | residents, urban structure type |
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

Metered electricity, R² on the 20 % test split (log scale, as trained):

| Model | Consumption | Intensity |
|---|---|---|
| XGBoost | 0.891 | 0.577 |
| Random Forest | 0.888 | 0.670 |
| Neural Net (MLP) | 0.881 | 0.224 |
| Linear | 0.677 | 0.093 |

Full results are in `results/`: `model_comparison.csv`,
`intensity_model_comparison.csv`, `cluster_selection.csv`,
`cluster_profiles.csv`, `block_clusters.csv`.
