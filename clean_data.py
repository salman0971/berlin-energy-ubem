#!/usr/bin/env python
"""Build the block-level master table from the raw downloads.

Aggregates buildings and residents to Berlin's building blocks and joins them
with electricity, gas, district heating and the heat plan (energy_targets.py)
and with building age and urban structure type (block_character.py).
Needs no internet; run download_data.py first.

    pixi run python clean_data.py

Reads:  data/raw/*.gpkg, config/function_buckets.csv, config/urban_structure_types.csv
Writes: data/interim/work.gpkg              (scratch, not committed)
        data/master/master_table.gpkg       (layer: master_table)
        data/master/columns_used.txt        (which source column feeds what)
"""
import csv
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd
from osgeo import gdal, ogr

from block_character import build_character
from energy_targets import DH_COLUMN, ELECTRICITY_COLUMN, GAS_COLUMN, build_energy, report

gdal.UseExceptions()

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
MASTER = ROOT / "data" / "master"
BUCKETS_CSV = ROOT / "config" / "function_buckets.csv"
STRUCTURE_TYPES_CSV = ROOT / "config" / "urban_structure_types.csv"
WORK = INTERIM / "work.gpkg"
OUT = MASTER / "master_table.gpkg"
OUT_LAYER = "master_table"
COLUMNS_TXT = MASTER / "columns_used.txt"
DISTRICT_TOTALS = MASTER / "district_totals.csv"
EPSG = "EPSG:25833"

POPULATION_COLUMN = "ew2023"


def remove_gpkg(path: Path) -> None:
    for p in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        p.unlink(missing_ok=True)


def translate(dst: Path, src: Path, layer: str, sql: str, append: bool = False) -> None:
    gdal.VectorTranslate(
        str(dst), str(src),
        options=gdal.VectorTranslateOptions(
            format="GPKG", layerName=layer, SQLStatement=sql, SQLDialect="SQLITE",
            dstSRS=EPSG, accessMode="append" if append else None))


# --- 1. function lookup ------------------------------------------------------
def load_buckets() -> dict[str, str]:
    buckets = {}
    with open(BUCKETS_CSV, encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if row:
                name = (",".join(row[:-1]) if len(row) > 2 else row[0]).strip()
                buckets[name] = row[-1].strip()
    return buckets


def check_coverage(buckets: dict[str, str]) -> None:
    ds = gdal.OpenEx(str(RAW / "buildings.gpkg"), gdal.OF_VECTOR)
    res = ds.ExecuteSQL("SELECT DISTINCT TRIM(efunktion_txt) AS f FROM buildings "
                        "WHERE efunktion_txt IS NOT NULL")
    unmapped = sorted(feat.GetField(0) for feat in res if feat.GetField(0) not in buckets)
    ds.ReleaseResultSet(res)
    if unmapped:
        print(f"  WARNING: {len(unmapped)} function value(s) not in the CSV (-> ancillary):")
        for u in unmapped:
            print(f"    [{u}]")
    else:
        print("  all function values are covered by the CSV")


def bucket_case(buckets: dict[str, str]) -> str:
    def esc(s: str) -> str:
        return s.replace("'", "''")
    lines = [f"WHEN TRIM(efunktion_txt) = '{esc(n)}' THEN '{b}'" for n, b in buckets.items()]
    return "CASE " + " ".join(lines) + " ELSE 'ancillary' END"


# --- 2. working database: blocks, building centroids, population centroids --
def build_work_db(buckets: dict[str, str]) -> None:
    remove_gpkg(WORK)
    translate(WORK, RAW / "electricity.gpkg", "blocks",
              f'SELECT geom, blknr, "{ELECTRICITY_COLUMN}" AS verbrauch_mwh FROM electricity')
    print("  blocks written")
    translate(WORK, RAW / "buildings.gpkg", "bld", f"""
        SELECT ST_Centroid(ST_MakeValid(geom)) AS geom,
               hoehe,
               shape_area * COALESCE(NULLIF(CAST(geschosse AS INTEGER), 0), 1) AS total_floor_area,
               {bucket_case(buckets)} AS function_bucket
        FROM buildings WHERE geom IS NOT NULL""", append=True)
    print("  building centroids written")
    translate(WORK, RAW / "population.gpkg", "pop", f"""
        SELECT ST_Centroid(ST_MakeValid(geom)) AS geom, "{POPULATION_COLUMN}" AS ew2023
        FROM population WHERE geom IS NOT NULL""", append=True)
    print("  population centroids written")


# --- 3. centroid-in-block aggregation (rtree prefilter + exact ST_Within) ----
RTREE_JOIN = """
JOIN blocks b ON b.fid IN (
    SELECT id FROM rtree_blocks_geom
    WHERE ST_MinX({a}.geom) <= maxx AND ST_MaxX({a}.geom) >= minx
      AND ST_MinY({a}.geom) <= maxy AND ST_MaxY({a}.geom) >= miny)
AND ST_Within({a}.geom, b.geom)"""

BLD_SUMMARY = f"""
CREATE TABLE bld_summary AS
SELECT b.blknr AS blknr,
       COUNT(*)                AS building_count,
       SUM(c.total_floor_area) AS total_floor_area,
       AVG(c.hoehe)            AS mean_hoehe,
       SUM(CASE WHEN c.function_bucket='residential' THEN c.total_floor_area ELSE 0 END) AS residential_fa,
       SUM(CASE WHEN c.function_bucket='commercial'  THEN c.total_floor_area ELSE 0 END) AS commercial_fa,
       SUM(CASE WHEN c.function_bucket='industrial'  THEN c.total_floor_area ELSE 0 END) AS industrial_fa,
       SUM(CASE WHEN c.function_bucket='public'      THEN c.total_floor_area ELSE 0 END) AS public_fa,
       SUM(CASE WHEN c.function_bucket='ancillary'   THEN c.total_floor_area ELSE 0 END) AS ancillary_fa
FROM bld c {RTREE_JOIN.format(a='c')}
GROUP BY b.blknr"""

POP_SUMMARY = f"""
CREATE TABLE pop_summary AS
SELECT b.blknr AS blknr, SUM(p.ew2023) AS ew2023
FROM pop p {RTREE_JOIN.format(a='p')}
GROUP BY b.blknr"""


def aggregate() -> None:
    ds = gdal.OpenEx(str(WORK), gdal.OF_VECTOR | gdal.OF_UPDATE)
    ds.ExecuteSQL(BLD_SUMMARY)
    print("  building summary done")
    ds.ExecuteSQL(POP_SUMMARY)
    print("  population summary done")
    ds = None


# --- 4. block rules and energy targets ---------------------------------------
def add_energy() -> None:
    with closing(sqlite3.connect(WORK)) as con:
        blocks = pd.read_sql(
            "SELECT s.blknr, s.building_count, s.total_floor_area, p.ew2023 AS residents "
            "FROM bld_summary s LEFT JOIN pop_summary p ON p.blknr = s.blknr", con)
        energy = build_energy(RAW, blocks.set_index("blknr"))
        energy.to_sql("energy", con, index=False)
        con.execute("CREATE INDEX idx_energy_blknr ON energy (blknr)")
        con.commit()
    report(energy)


# --- 5. building age and urban structure type --------------------------------
def add_character() -> None:
    blocks = gpd.read_file(WORK, layer="blocks", columns=["blknr"])
    character = build_character(RAW, blocks, STRUCTURE_TYPES_CSV)
    with closing(sqlite3.connect(WORK)) as con:
        character.to_sql("character", con, index=False)
        con.execute("CREATE INDEX idx_character_blknr ON character (blknr)")
        con.commit()
    print(f"  {character['urban_structure_type'].notna().sum()} blocks with a structure type, "
          f"{(character['age_missing'] == 0).sum()} with building age")


def write_district_totals() -> None:
    """Official gas and district heating use per district in 2023, in GWh."""
    gas = gpd.read_file(RAW / "gas_districts.gpkg", ignore_geometry=True)
    dh = gpd.read_file(RAW / "dh_districts.gpkg", ignore_geometry=True)
    totals = gas[["bezirk", "j2023g"]].merge(dh[["bezirk", "j2023g"]], on="bezirk",
                                             suffixes=("_gas", "_dh"), validate="1:1")
    totals.columns = ["district", "gas_gwh", "dh_gwh"]
    totals.to_csv(DISTRICT_TOTALS, index=False)


# --- 6. final master table (all blocks, LEFT JOIN, derived columns) ----------
S = {k: f"COALESCE(s.{k}_fa,0)" for k in ("residential", "commercial", "industrial", "public")}
NON_ANC = f"({S['residential']} + {S['commercial']} + {S['industrial']} + {S['public']})"

FINAL_SQL = f"""
SELECT
    b.geom AS geom,
    b.blknr AS blknr,
    CAST(b.verbrauch_mwh AS REAL)                   AS verbrauch_mwh,
    CAST(COALESCE(s.building_count, 0) AS INTEGER)  AS building_count,
    CAST(COALESCE(s.total_floor_area, 0) AS REAL)   AS total_floor_area,
    CAST(s.mean_hoehe AS REAL)                      AS mean_hoehe,
    CAST({S['residential']} AS REAL)                AS residential_fa,
    CAST({S['commercial']} AS REAL)                 AS commercial_fa,
    CAST({S['industrial']} AS REAL)                 AS industrial_fa,
    CAST({S['public']} AS REAL)                     AS public_fa,
    CAST(COALESCE(s.ancillary_fa, 0) AS REAL)       AS ancillary_fa,
    CAST(COALESCE(p.ew2023, 0) AS INTEGER)          AS ew2023,
    ST_Area(b.geom)                                 AS block_area,
    CASE WHEN ST_Area(b.geom) > 0
         THEN CAST(b.verbrauch_mwh AS REAL) / ST_Area(b.geom) END                     AS intensity_land,
    CASE WHEN COALESCE(s.total_floor_area,0) > 0
         THEN CAST(b.verbrauch_mwh AS REAL) / CAST(s.total_floor_area AS REAL) END     AS intensity_floor,
    CASE WHEN COALESCE(p.ew2023,0) > 0
         THEN CAST(b.verbrauch_mwh AS REAL) / CAST(p.ew2023 AS REAL) END               AS intensity_capita,
    CASE WHEN ST_Area(b.geom) > 0
         THEN CAST(COALESCE(p.ew2023,0) AS REAL) / (ST_Area(b.geom) / 10000.0) END    AS ew_ha_2023,
    CASE
        WHEN {NON_ANC} = 0 THEN NULL
        WHEN {S['residential']} >= {S['commercial']} AND {S['residential']} >= {S['industrial']}
         AND {S['residential']} >= {S['public']} THEN 'residential'
        WHEN {S['commercial']} >= {S['industrial']} AND {S['commercial']} >= {S['public']} THEN 'commercial'
        WHEN {S['industrial']} >= {S['public']} THEN 'industrial'
        ELSE 'public'
    END                                             AS dominant_function,
    CASE WHEN {NON_ANC} = 0 THEN NULL
         ELSE MAX({S['residential']}, {S['commercial']}, {S['industrial']}, {S['public']}) / {NON_ANC}
    END                                             AS dominant_share,
    e.gas_mwh                                       AS gas_mwh,
    e.gas_source                                    AS gas_source,
    e.dh_mwh                                        AS dh_mwh,
    e.dh_estimated_mwh                              AS dh_estimated_mwh,
    e.el_heating_mwh                                AS el_heating_mwh,
    e.oil_mwh                                       AS oil_mwh,
    e.coal_mwh                                      AS coal_mwh,
    e.wood_mwh                                      AS wood_mwh,
    e.plan_heat_mwh                                 AS plan_heat_mwh,
    e.electricity_target_mwh                        AS electricity_target_mwh,
    e.heat_target_mwh                               AS heat_target_mwh,
    e.heat_estimated_share                          AS heat_estimated_share,
    e.block_status                                  AS block_status,
    e.other_network                                 AS other_network,
    e.heat_plan_missing                             AS heat_plan_missing,
    c.district                                      AS district,
    c.urban_structure_type                          AS urban_structure_type,
    c.structure_type_share                          AS structure_type_share,
    c.age_buildings                                 AS age_buildings,
    c.mean_construction_year                        AS mean_construction_year,
    c.era_to_1920                                   AS era_to_1920,
    c.era_1921_1950                                 AS era_1921_1950,
    c.era_1951_1980                                 AS era_1951_1980,
    c.era_1981_2000                                 AS era_1981_2000,
    c.era_2001_2015                                 AS era_2001_2015,
    c.detached_share                                AS detached_share,
    c.semi_detached_share                           AS semi_detached_share,
    c.terraced_share                                AS terraced_share,
    c.other_house_share                             AS other_house_share,
    c.age_missing                                   AS age_missing
FROM blocks b
LEFT JOIN bld_summary s ON b.blknr = s.blknr
LEFT JOIN pop_summary p ON b.blknr = p.blknr
LEFT JOIN energy e ON b.blknr = e.blknr
LEFT JOIN character c ON b.blknr = c.blknr
"""


# Columns of the energy table are selected without CAST: a CAST hides the column
# type from GDAL, which then stores columns that start with NULL as text.
def build_master() -> int:
    remove_gpkg(OUT)
    translate(OUT, WORK, OUT_LAYER, FINAL_SQL)
    ds = ogr.Open(str(OUT))
    layer = ds.GetLayerByName(OUT_LAYER)
    n = layer.GetFeatureCount()
    text = [f.GetName() for f in layer.schema
            if (f.GetName().endswith(("_mwh", "_share", "_year")) or f.GetName().startswith("era_"))
            and f.GetType() != ogr.OFTReal]
    if text:
        raise RuntimeError(f"not stored as numbers: {text}")
    ds = None
    return n


# --- 7. record which source columns were used --------------------------------
def write_columns_used() -> str:
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    rows = [
        ("verbrauch_mwh", "electricity", ELECTRICITY_COLUMN),
        ("ew2023", "population", POPULATION_COLUMN),
        ("gas_mwh", "gas", GAS_COLUMN),
        ("dh_mwh", "district_heating", DH_COLUMN),
        ("plan_heat_mwh", "heat_density", "wd_mwh_ha"),
        ("el_heating, oil, coal, wood, dh_estimated (_mwh)", "heat_sources", "ant_*"),
        ("other_network", "heat_networks", "betr_wn_2025"),
        ("other_network", "heat_local", "blocknr"),
        ("district", "gas_districts", "bezirk"),
        ("urban_structure_type", "population", "typklar"),
        ("mean_construction_year, era_*", "building_age", "x_bis_1900 ... "),
        ("detached/semi_detached/terraced/other_house_share", "building_age", "house types"),
        ("buildings (hoehe, geschosse, shape_area, efunktion_txt)", "buildings", "-"),
    ]
    lines = [f"Master table built {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
             "", f"{'master column':<58}{'source layer':<18}{'source column':<20}downloaded (UTC)"]
    for col, layer, src in rows:
        m = manifest[layer]
        lines.append(f"{col:<58}{layer:<18}{src:<20}{m['downloaded_utc'][:10]}  ({m['typeName']})")
    text = "\n".join(lines) + "\n"
    COLUMNS_TXT.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    MASTER.mkdir(parents=True, exist_ok=True)
    print("1/7 function lookup")
    buckets = load_buckets()
    print(f"  {len(buckets)} function -> bucket mappings")
    check_coverage(buckets)
    print("2/7 working database (centroids of ~954k buildings)")
    build_work_db(buckets)
    print("3/7 spatial aggregation")
    aggregate()
    print("4/7 block rules and energy targets")
    add_energy()
    print("5/7 building age and urban structure type")
    add_character()
    write_district_totals()
    print("6/7 master table")
    n = build_master()
    print(f"  {n} blocks -> {OUT.relative_to(ROOT)}")
    print("7/7 columns used\n")
    print(write_columns_used())


if __name__ == "__main__":
    main()
