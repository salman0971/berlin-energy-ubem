#!/usr/bin/env python
"""CO2 emissions per block, from the energy targets and from the predictions.

  electricity: MWh x factor of the German grid
  heat:        MWh x heating factor of the block
               heating factor = sum(energy x factor) / sum(energy) over the
               energy carriers of the block

Blocks without a target take their carrier mix from the heat plan, otherwise the
city mean. The city mean is also the default for use outside Berlin.

    pixi run co2

Reads:  data/master/master_table.gpkg, results/block_predictions.csv,
        config/emission_factors.csv, config/energy_balance_2023.csv
Writes: results/co2_*.csv
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from run_models import MASTER, RESULTS, metrics, save, show

ROOT = Path(__file__).resolve().parent
FACTORS = ROOT / "config" / "emission_factors.csv"
BALANCE = ROOT / "config" / "energy_balance_2023.csv"
YEAR = 2023
GAS_HS_PER_HI = 201 / 182  # gross / net calorific value, from the two official gas factors

# heat carriers -> columns of the master table
HEAT = {"gas": ["gas_mwh"], "district_heating": ["dh_mwh", "dh_estimated_mwh"],
        "electricity": ["el_heating_mwh"], "oil": ["oil_mwh"], "coal": ["coal_mwh"],
        "wood": ["wood_mwh"]}


def load_factors(year=YEAR) -> pd.Series:
    table = pd.read_csv(FACTORS)
    return table[table["year"] == year].set_index("carrier")["kg_co2_per_mwh"]


def load_blocks() -> pd.DataFrame:
    master = gpd.read_file(MASTER, ignore_geometry=True)
    predictions = pd.read_csv(RESULTS / "block_predictions.csv", dtype={"blknr": str})
    columns = ["blknr", "residential", "electricity_predicted_mwh", "heat_predicted_mwh"]
    return predictions[columns].merge(master, on="blknr", validate="1:1")


def heat_mix(df) -> pd.DataFrame:
    """MWh per heat carrier. Unknown gas is the rest of the heat in the heat plan."""
    mix = pd.DataFrame({carrier: df[columns].fillna(0).sum(axis=1)
                        for carrier, columns in HEAT.items()})
    rest = (df["plan_heat_mwh"].fillna(0) - mix.drop(columns="gas").sum(axis=1)).clip(lower=0)
    mix["gas"] = df["gas_mwh"].fillna(rest)
    return mix


def add_co2(df, factors) -> tuple[pd.DataFrame, float]:
    """Tonnes CO2 per block and the city mean heating factor (kg/MWh)."""
    df = df.copy()
    scope = df["block_status"] == "in scope"
    mix = heat_mix(df)
    co2_heat = mix.mul(factors[mix.columns]).sum(axis=1) / 1000
    city = 1000 * co2_heat[scope].sum() / df.loc[scope, "heat_target_mwh"].sum()

    total = mix.sum(axis=1)
    # without a target the mix is only known if the heat plan covers the block
    known = scope | ((total > 0) & (df["gas_mwh"].notna() | (df["plan_heat_mwh"] > 0)))
    df["heating_factor"] = (1000 * co2_heat / total.where(total > 0)).where(known).fillna(city)
    df["mix_source"] = np.select([scope, known], ["target", "sources and heat plan"], "city mean")

    grid = factors["electricity"] / 1000
    df["electricity_t"] = df["electricity_target_mwh"] * grid
    df["heat_t"] = co2_heat.where(scope)
    df["total_t"] = df["electricity_t"] + df["heat_t"]
    df["electricity_predicted_t"] = df["electricity_predicted_mwh"] * grid
    df["heat_predicted_t"] = df["heat_predicted_mwh"] * df["heating_factor"] / 1000
    df["total_predicted_t"] = df["electricity_predicted_t"] + df["heat_predicted_t"]
    return df, city


def by_carrier(df, factors) -> pd.DataFrame:
    """Blocks in scope against the official energy balance for all of Berlin."""
    scope = df[df["block_status"] == "in scope"]
    energy = heat_mix(scope).sum()
    rows = [{"carrier": "electricity (without heating)", "energy_gwh":
             scope["electricity_target_mwh"].sum() / 1000, "factor": factors["electricity"]}]
    rows += [{"carrier": "electric heating" if c == "electricity" else c,
              "energy_gwh": energy[c] / 1000, "factor": factors[c]} for c in HEAT]
    out = pd.DataFrame(rows)
    out["co2_kt"] = out["energy_gwh"] * out["factor"] / 1000
    out["co2_share"] = out["co2_kt"] / out["co2_kt"].sum()

    balance = pd.read_csv(BALANCE).set_index("carrier")
    official = balance["final_energy_tj"] / 3.6
    official["gas"] *= GAS_HS_PER_HI
    key = out["carrier"].replace("electricity (without heating)", "electricity")
    out["balance_gwh"] = key.map(official)
    out["balance_co2_kt"] = key.map(balance["co2_kt"])
    total = out[["energy_gwh", "co2_kt", "co2_share", "balance_gwh", "balance_co2_kt"]].sum()
    return pd.concat([out, pd.DataFrame([{"carrier": "total", **total}])], ignore_index=True)


def accuracy(df, city) -> pd.DataFrame:
    """Predicted against observed CO2, with the mix of the block and with the city mean."""
    scope = df[df["block_status"] == "in scope"]
    city_mean = scope["electricity_predicted_t"] + scope["heat_predicted_mwh"] * city / 1000
    rows = []
    for name, part in {"all": scope, "residential": scope[scope["residential"]]}.items():
        for factor, total in {"block mix": scope["total_predicted_t"], "city mean": city_mean}.items():
            m = metrics(part["total_t"], total[part.index])
            rows.append({"blocks_scored": name, "heating_factor": factor, "blocks": len(part),
                         **{k.replace("_mwh", "_t"): v for k, v in m.items()}})
    return pd.DataFrame(rows)


def by_district(df) -> pd.DataFrame:
    """kt CO2 per district: blocks in scope and all blocks with buildings."""
    scope = df[df["block_status"] == "in scope"]
    out = pd.DataFrame({
        "blocks": scope.groupby("district").size(),
        "observed_kt": scope.groupby("district")["total_t"].sum() / 1000,
        "predicted_kt": scope.groupby("district")["total_predicted_t"].sum() / 1000,
        "all_blocks": df.groupby("district").size(),
        "predicted_all_blocks_kt": df.groupby("district")["total_predicted_t"].sum() / 1000})
    out.loc["Berlin"] = out.sum()
    return out.reset_index()


def main() -> None:
    factors = load_factors()
    df, city = add_co2(load_blocks(), factors)
    print(f"city mean heating factor {YEAR}: {city:.1f} kg CO2/MWh")
    print(df["mix_source"].value_counts().to_string())
    for name, table in {"co2_carriers": by_carrier(df, factors), "co2_accuracy": accuracy(df, city),
                        "co2_districts": by_district(df)}.items():
        save(table, name)
        show(table, name.replace("_", " "))
    save(df[["blknr", "district", "block_status", "residential", "mix_source", "heating_factor",
             "electricity_t", "heat_t", "total_t", "electricity_predicted_t",
             "heat_predicted_t", "total_predicted_t"]], "co2_blocks")


if __name__ == "__main__":
    main()
