"""Block rules and the two energy targets (electricity, heat) in MWh per block.

Used by clean_data.py. Every block gets a status; only blocks "in scope" get
targets. Metered values are never filled from other years.

    electricity target = metered electricity - electric heating
    heat target        = gas + district heating + electric heating
                         + oil + coal + wood

Gas and district heating are metered. Electric heating, oil, coal and wood are
estimates from the municipal heat plan: heat use of the block x energy share.
District heating is estimated the same way, but only in blocks where the plan
shows it and the metered layer does not.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

# Source column per carrier. Gas and district heating have no column labelled
# 2023: their current column is 2023, as the district layers of the same
# services show (aktuellstes_jahr = j2023g in all 12 districts).
ELECTRICITY_COLUMN = "verbrauch_mwh2023"
GAS_COLUMN = "verbrauch_mwh"
DH_COLUMN = "verbrauch_mwh"

# Networks missing in the metered district heating layer, which covers the
# main network (BEW) only.
OTHER_OPERATORS = "Neukölln|BTB|GETEC|GASAG"

# Heat plan share -> estimated carrier. ant_solartherm is not used: in the
# published layer it repeats ant_kohle in every block.
ESTIMATED = {"el_heating_mwh": "ant_elektr", "oil_mwh": "ant_oel",
             "coal_mwh": "ant_kohle", "wood_mwh": "ant_biomass",
             "dh_estimated_mwh": "ant_fernw"}

IN_SCOPE = "in scope"

# Plausibility checks only, not targets or model inputs.
MIN_RESIDENTS = 50         # blocks with at least this many count as inhabited
MIN_HEAT_KWH_M2 = 20       # inhabited and below: heat missing in the sources
MAX_HEAT_KWH_M2 = 500      # above: fuel of heating plants or industrial processes
MIN_FLOOR_M2_PERSON = 15   # inhabited and below: buildings missing in the building layer


def read(raw, layer, columns=None):
    return gpd.read_file(raw / f"{layer}.gpkg", columns=columns, ignore_geometry=True)


def load_metered(raw) -> pd.DataFrame:
    el = read(raw, "electricity")[["blknr", ELECTRICITY_COLUMN]]
    gas = read(raw, "gas")[["blknr", GAS_COLUMN, "ausgeschlossen"]]
    dh = read(raw, "district_heating")[["blknr", DH_COLUMN]]
    el.columns = ["blknr", "el_mwh"]
    gas.columns = ["blknr", "gas_mwh", "gas_reason"]
    dh.columns = ["blknr", "dh_mwh"]
    return (el.merge(gas, on="blknr", how="left", validate="1:1")
              .merge(dh, on="blknr", how="left", validate="1:1"))


def load_heat_plan(raw) -> pd.DataFrame:
    """Heat use (MWh), energy shares (%) and main source per block."""
    density = gpd.read_file(raw / "heat_density.gpkg")
    density["plan_heat_mwh"] = density["wd_mwh_ha"] * density.area / 10_000
    plan = read(raw, "heat_sources").merge(
        density[["blocknr", "plan_heat_mwh"]], on="blocknr", how="left", validate="1:1")
    return plan.drop(columns="ant_solartherm").rename(columns={"blocknr": "blknr"})


def other_network_blocks(raw) -> set:
    """Blocks supplied by a heat network that is not in the metered layer."""
    areas = read(raw, "heat_networks")
    operator = areas["betr_wn_2025"].fillna("")
    supplied = areas.loc[operator.str.contains(OTHER_OPERATORS), "schl5"].str[3:9]
    return set(supplied) | set(read(raw, "heat_local")["blocknr"])


def build_energy(raw, blocks: pd.DataFrame) -> pd.DataFrame:
    """One row per block: carriers, status, flags and targets.

    blocks: building_count, total_floor_area and residents, indexed by blknr.
    """
    df = load_metered(raw).merge(load_heat_plan(raw), on="blknr", how="left", validate="1:1")
    buildings = df["blknr"].map(blocks["building_count"]).fillna(0)
    floor_area = df["blknr"].map(blocks["total_floor_area"])
    residents = df["blknr"].map(blocks["residents"]).fillna(0)
    df["other_network"] = df["blknr"].isin(other_network_blocks(raw)).astype(int)
    df["heat_plan_missing"] = df["ant_gas"].isna().astype(int)

    for column, share in ESTIMATED.items():
        df[column] = (df["plan_heat_mwh"] * df[share] / 100).fillna(0)

    # no metered district heating = 0; the estimate only fills in where the heat
    # plan shows district heating, so metered values always stay as they are
    df["dh_mwh"] = df["dh_mwh"].fillna(0)
    df.loc[df["dh_mwh"] > 0, "dh_estimated_mwh"] = 0.0
    estimated = df[list(ESTIMATED)].sum(axis=1)

    # gas: hidden for privacy stays unknown; "no figure" means no gas connection
    # if the block has metered district heating, or if the heat plan shows no gas
    # but another heat source
    reason = df["gas_reason"].fillna("")
    hidden = df["gas_mwh"].isna() & reason.str.contains("Datenschutz")
    no_figure = df["gas_mwh"].isna() & reason.str.contains("Keine Angabe")
    dh_heated = no_figure & (df["dh_mwh"] > 0)
    no_gas_in_plan = no_figure & ~dh_heated & (df["ant_gas"] == 0) & (estimated > 0)
    df.loc[dh_heated | no_gas_in_plan, "gas_mwh"] = 0.0
    df["gas_source"] = np.select(
        [dh_heated, no_gas_in_plan, df["gas_mwh"].notna()],
        ["no figure, metered district heating -> 0", "no figure, no gas in heat plan -> 0",
         "metered"],
        default="missing")

    # mainly district-heated, but neither metered nor estimated
    dh_gap = ((df["dh_mwh"] == 0) & (df["hauptenergiequell"] == "Fernwaerme")
              & (df["dh_estimated_mwh"] == 0))
    # the electric heating estimate cannot be right if it exceeds the meter
    el_conflict = df["el_heating_mwh"] >= df["el_mwh"]

    heat = df["gas_mwh"] + df["dh_mwh"] + estimated
    inhabited = residents >= MIN_RESIDENTS
    too_low = inhabited & (heat * 1000 < MIN_HEAT_KWH_M2 * floor_area)
    buildings_missing = inhabited & (floor_area < MIN_FLOOR_M2_PERSON * residents)
    too_high = heat * 1000 > MAX_HEAT_KWH_M2 * floor_area

    df["block_status"] = np.select(
        [buildings == 0, ~(df["el_mwh"] > 0), hidden, df["gas_mwh"].isna(), dh_gap,
         el_conflict, too_low, buildings_missing, too_high],
        ["no buildings", "no electricity figure", "gas hidden (privacy)",
         "gas unknown", "district heating gap",
         "electric heating above metered electricity", "heat implausibly low",
         "buildings missing", "heat implausibly high"],
        default=IN_SCOPE)

    scope = df["block_status"] == IN_SCOPE
    df["electricity_target_mwh"] = (df["el_mwh"] - df["el_heating_mwh"]).where(scope)
    df["heat_target_mwh"] = heat.where(scope)
    df["heat_estimated_share"] = (estimated / df["heat_target_mwh"].replace(0, np.nan)).where(scope)

    return df[["blknr", "gas_mwh", "gas_source", "dh_mwh", *ESTIMATED, "plan_heat_mwh",
               "electricity_target_mwh", "heat_target_mwh", "heat_estimated_share",
               "block_status", "other_network", "heat_plan_missing"]]


def report(energy: pd.DataFrame) -> None:
    print(energy["block_status"].value_counts().to_string())
    s = energy[energy["block_status"] == IN_SCOPE]
    print("\n  in scope, TWh:")
    for c in ["electricity_target_mwh", "heat_target_mwh", "gas_mwh", "dh_mwh", *ESTIMATED]:
        print(f"    {c:<24}{s[c].sum() / 1e6:8.2f}")
    share = s[list(ESTIMATED)].sum().sum() / s["heat_target_mwh"].sum()
    print(f"    estimated part of heat  {share:8.1%}")
