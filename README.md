# Berlin block-level UBEM

A machine-learning framework that predicts annual energy consumption for Berlin's
building blocks from open municipal data (Umweltatlas / Geoportal Berlin).

This first version is the **baseline**: it predicts annual electricity
consumption per block and groups the blocks into typologies.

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
| `download_data.py` | Downloads six layers from `gdi.berlin.de` WFS in EPSG:25833, paged and resumable. Writes `data/raw/manifest.json` (URL, date, feature count, SHA-256). |
| `clean_data.py` | 1. Buildings: floor area = footprint × storeys (missing/0 storeys → 1); function bucket from `config/function_buckets.csv`; centroids.<br>2. Population: centroids.<br>3. Assigns centroids to blocks (R-tree prefilter + `ST_Within`) and aggregates per block.<br>4. Master table: all 16,390 blocks, with block area, intensities, population density, dominant function. |
| `run_models.py` | Scope: blocks with buildings and consumption > 0 (12,533). Three analyses:<br>1. **Consumption model**: target `log1p(MWh)`. Linear, Random Forest, XGBoost and MLP on one 80/20 split (seed 42).<br>2. **Intensity model**: target `log1p(MWh / m² floor area)`, size-independent features only (function shares, height, population density, dominant share, block area, building count). Same four models and split.<br>3. **Typology clustering**: K-means (k = 6) on block character (function shares, height, residents per floor area, building density). Consumption is not used, so it can be compared across clusters afterwards. |

Every run writes `data/master/columns_used.txt`, which lists the exact source
column behind each master-table value and the download date.

## Data

| Layer | WFS typeName | Used for |
|---|---|---|
| Building heights | `ua_gebaeudehoehen:gebaeudehoehen` | buildings |
| Electricity consumption | `ua_stromverbrauch:a_verbrauchstromblock` | blocks + target (`verbrauch_mwh2023`) |
| Population density 2024 | `ua_einwohnerdichte_2024:ua_einwohnerdichte_2024` | residents (`ew2024`) |
| Gas consumption | `ua_gas:a_sp08_10_3verbrauchgasblock` | downloaded, not used yet |
| District heating | `ua_fernwaerme:a_verbrauchfwblock` | downloaded, not used yet |
| Building age | `ua_gebaeudealter:ua_gebaeudealter_baualter` | downloaded, not used yet |

Source: Senatsverwaltung Berlin, Umweltatlas / Geoportal Berlin, licensed under Datenlizenz Deutschland – Zero – 2.0 (`dl-de-zero-2.0`, as listed in the Berlin data register for the energy layers).

`data/raw/` is not committed. `data/master/` and `results/` are committed.

## Results

R² on the 20 % test split (log scale, as trained):

| Model | Consumption | Intensity |
|---|---|---|
| XGBoost | 0.893 | 0.609 |
| Random Forest | 0.888 | 0.669 |
| Neural Net (MLP) | 0.884 | 0.121 |
| Linear | 0.677 | 0.093 |

Full results are in `results/`: `model_comparison.csv`,
`intensity_model_comparison.csv`, `cluster_selection.csv`,
`cluster_profiles.csv`, `block_clusters.csv`.
