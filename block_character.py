"""District, building age, house types and urban structure type per block.

Used by clean_data.py. Both source layers describe sub-blocks; they are assigned
to blocks by the block number in their key, or by location where the block
numbers of the layers differ.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

# decade column -> year used for the mean construction year
DECADES = {"x_bis_1900": 1890, "x1901_1910": 1905, "x1911_1920": 1915, "x1921_1930": 1925,
           "x1931_1940": 1935, "x1941_1950": 1945, "x1951_1960": 1955, "x1961_1970": 1965,
           "x1971_1980": 1975, "x1981_1990": 1985, "x1991_2000": 1995, "x2001_2010": 2005,
           "x2011_2015": 2013}
ERAS = {"era_to_1920": ["x_bis_1900", "x1901_1910", "x1911_1920"],
        "era_1921_1950": ["x1921_1930", "x1931_1940", "x1941_1950"],
        "era_1951_1980": ["x1951_1960", "x1961_1970", "x1971_1980"],
        "era_1981_2000": ["x1981_1990", "x1991_2000"],
        "era_2001_2015": ["x2001_2010", "x2011_2015"]}
HOUSE_TYPES = {"detached_share": "freistehen", "semi_detached_share": "doppelhaus",
               "terraced_share": "gereihtes", "other_house_share": "anderertyp"}


def read_sub_blocks(path, blocks: gpd.GeoDataFrame) -> pd.DataFrame:
    """Sub-block layer with the block each row belongs to (blknr)."""
    layer = gpd.read_file(path)
    by_key = layer["schluessel"].str[3:9]
    points = gpd.GeoDataFrame(geometry=layer.representative_point(), crs=layer.crs)
    located = gpd.sjoin(points, blocks[["blknr", "geometry"]], how="left", predicate="within")
    by_location = located["blknr"][~located.index.duplicated()]
    layer["blknr"] = by_key.where(by_key.isin(blocks["blknr"]), by_location)
    return pd.DataFrame(layer.drop(columns="geometry")).dropna(subset=["blknr"])


def building_age(raw, blocks) -> pd.DataFrame:
    """Residential buildings by decade and house type, as shares per block."""
    df = read_sub_blocks(raw / "building_age.gpkg", blocks)
    # counts of 1 to 3 are published as a range
    df["x2011_2015"] = pd.to_numeric(df["x2011_2015"].replace("1 - 3", "2"))
    n = df.groupby("blknr")[[*DECADES, *HOUSE_TYPES.values()]].sum()
    buildings = n[list(DECADES)].sum(axis=1)
    n, buildings = n[buildings > 0], buildings[buildings > 0]

    out = pd.DataFrame({"age_buildings": buildings.astype(int)})
    out["mean_construction_year"] = (n[list(DECADES)] * pd.Series(DECADES)).sum(axis=1) / buildings
    for era, columns in ERAS.items():
        out[era] = n[columns].sum(axis=1) / buildings
    houses = n[list(HOUSE_TYPES.values())].sum(axis=1).replace(0, np.nan)
    for share, column in HOUSE_TYPES.items():
        out[share] = n[column] / houses
    return out


def structure_type(raw, blocks, mapping_csv) -> pd.DataFrame:
    """Urban structure type with the largest area in the block."""
    df = read_sub_blocks(raw / "population.gpkg", blocks)
    mapping = pd.read_csv(mapping_csv).set_index("typklar")["urban_structure_type"]
    unmapped = sorted(set(df["typklar"].dropna()) - set(mapping.index))
    if unmapped:
        raise ValueError(f"typklar not in {mapping_csv.name}: {unmapped}")
    df["urban_structure_type"] = df["typklar"].map(mapping)
    area = df.groupby(["blknr", "urban_structure_type"])["flalle"].sum().reset_index()
    total = area.groupby("blknr")["flalle"].sum()
    area = (area.sort_values(["flalle", "urban_structure_type"], ascending=[False, True])
                .drop_duplicates("blknr").set_index("blknr"))
    area["structure_type_share"] = area["flalle"] / total
    return area[["urban_structure_type", "structure_type_share"]]


def district(raw, blocks) -> pd.Series:
    """Name of the district (Bezirk) each block lies in."""
    areas = gpd.read_file(raw / "gas_districts.gpkg")[["bezirk", "geometry"]]
    points = blocks.set_index("blknr").copy()
    points["geometry"] = points.representative_point()
    return gpd.sjoin(points, areas, how="left", predicate="within")["bezirk"].rename("district")


def build_character(raw, blocks: gpd.GeoDataFrame, mapping_csv) -> pd.DataFrame:
    df = blocks[["blknr"]].set_index("blknr")
    df = df.join(district(raw, blocks))
    df = df.join(structure_type(raw, blocks, mapping_csv)).join(building_age(raw, blocks))
    df["age_buildings"] = df["age_buildings"].fillna(0).astype(int)
    df["age_missing"] = (df["age_buildings"] == 0).astype(int)
    return df.reset_index()
