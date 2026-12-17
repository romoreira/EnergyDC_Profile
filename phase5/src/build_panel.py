from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import UF_CODES, json_dump, load_config, minmax, normalize_uf, output_root, save_table


def read_processed(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return pd.DataFrame()


def merge_sources(processed: Path) -> pd.DataFrame:
    annual_names = ["anatel_annual.csv", "ibge_annual.csv", "epe_annual.csv", "seeg_annual.csv"]
    panel = pd.DataFrame({"UF": UF_CODES})
    # Establish a complete state-year skeleton only from the historical sources.
    years = pd.DataFrame({"year": list(range(2007, 2021))})
    panel["_key"] = 1
    years["_key"] = 1
    panel = panel.merge(years, on="_key").drop(columns="_key")
    provenance: list[dict[str, str]] = []
    for filename in annual_names:
        frame = read_processed(processed / filename)
        if frame.empty or not {"UF", "year"}.issubset(frame.columns):
            continue
        frame["UF"] = frame["UF"].map(normalize_uf)
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
        value_columns = [c for c in frame.columns if c not in {"UF", "year", "source", "broadband_source_files"} and not c.endswith("_source_files")]
        frame = frame[["UF", "year"] + value_columns].drop_duplicates(["UF", "year"])
        panel = panel.merge(frame, on=["UF", "year"], how="left", suffixes=("", "_dup"))
        for col in value_columns:
            provenance.append({"feature": col, "source_file": filename, "temporal_status": "historical"})
    return panel, provenance


def build_current(processed: Path, historical: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    current = pd.DataFrame({"UF": UF_CODES})
    provenance: list[dict[str, str]] = []

    # Latest historical value is used only as latest observed value; current-only
    # snapshots from ANEEL/DNIT are merged separately and retain source_year.
    for column in [
        "population", "gdp_current_brl", "gdp_volume_index", "gva_current_brl",
        "energy_consumption_mwh", "energy_consumers", "broadband_value",
        "emissions_co2e_ar5_total", "emissions_co2e_ar5_energy",
    ]:
        if column in historical.columns:
            latest = historical.dropna(subset=[column]).sort_values("year").groupby("UF", as_index=False).tail(1)[["UF", column, "year"]]
            current = current.merge(latest[["UF", column]], on="UF", how="left")
            for uf in current["UF"]:
                if column in latest.columns:
                    provenance.append({"feature": column, "source_file": "historical panel", "temporal_status": "latest observed"})

    for filename in ["aneel_current.csv", "dnit_current.csv"]:
        frame = read_processed(processed / filename)
        if frame.empty or "UF" not in frame.columns:
            continue
        frame["UF"] = frame["UF"].map(normalize_uf)
        keep = [c for c in frame.columns if c not in {"UF", "source_file"}]
        current = current.merge(frame[["UF"] + keep], on="UF", how="left", suffixes=("", "_dup"))
        for col in keep:
            provenance.append({"feature": col, "source_file": filename, "temporal_status": "current snapshot"})
    current["profile_type"] = "latest-available"
    return current, provenance


def derive_features(panel: pd.DataFrame, current: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    panel = panel.copy()
    current = current.copy()
    for frame in [panel, current]:
        if "energy_consumption_mwh" in frame.columns:
            frame["energy_consumption_mwh"] = pd.to_numeric(frame["energy_consumption_mwh"], errors="coerce")
        if "population" in frame.columns:
            frame["population"] = pd.to_numeric(frame["population"], errors="coerce")
        if "emissions_co2e_ar5_total" in frame.columns and "energy_consumption_mwh" in frame.columns:
            frame["carbon_intensity_co2e_per_mwh"] = frame["emissions_co2e_ar5_total"] / frame["energy_consumption_mwh"].replace(0, np.nan)
        if "broadband_value" in frame.columns and "population" in frame.columns:
            frame["broadband_per_capita_proxy"] = frame["broadband_value"] / frame["population"].replace(0, np.nan)
        if "renewable_capacity_mw" in frame.columns and "energy_consumption_mwh" in frame.columns:
            frame["renewable_mw_per_twh_proxy"] = frame["renewable_capacity_mw"] / (frame["energy_consumption_mwh"] / 1e6).replace(0, np.nan)
    # Scores are deliberately descriptive, not causal probabilities.
    score_specs = {
        "gdp_readiness_score": ("gdp_current_brl", True),
        "connectivity_score": ("broadband_value", True),
        "energy_scale_score": ("energy_consumption_mwh", True),
        "renewable_score": ("renewable_capacity_mw", True),
        "carbon_score": ("carbon_intensity_co2e_per_mwh", False),
        "demographic_score": ("population", True),
        "logistics_score": ("road_paved_km_proxy", True),
    }
    for score, (col, higher) in score_specs.items():
        if col in current:
            current[score] = minmax(current[col], higher_is_better=higher)
    score_cols = [c for c in score_specs if c in current]
    current["readiness_composite_descriptive"] = current[score_cols].mean(axis=1) if score_cols else 0.5
    return panel, current


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    processed = root / "processed"
    panel, provenance = merge_sources(processed)
    current, current_prov = build_current(processed, panel)
    panel, current = derive_features(panel, current)
    save_table(panel, processed / "state_year_panel.csv")
    save_table(current, processed / "state_current_profile.csv")

    dictionary = []
    for col in sorted(set(panel.columns).union(current.columns)):
        dictionary.append({"feature": col, "panel_present": col in panel.columns, "current_present": col in current.columns})
    save_table(pd.DataFrame(dictionary), processed / "data_dictionary.csv")
    missing = pd.DataFrame({"feature": current.columns, "missing_n": [int(current[c].isna().sum()) for c in current.columns], "missing_fraction": [float(current[c].isna().mean()) for c in current.columns]})
    save_table(missing, processed / "missingness_report.csv")
    prov = pd.DataFrame(provenance + current_prov).drop_duplicates()
    save_table(prov, processed / "source_provenance.csv")
    quality = pd.DataFrame([
        {"check": "historical_rows", "value": len(panel)},
        {"check": "historical_states", "value": panel["UF"].nunique()},
        {"check": "historical_year_min", "value": panel["year"].min()},
        {"check": "historical_year_max", "value": panel["year"].max()},
        {"check": "current_states", "value": current["UF"].nunique()},
    ])
    save_table(quality, processed / "merge_quality_report.csv")
    json_dump({"historical_start": int(config["historical_start"]), "historical_end": int(config["historical_end"]), "states": UF_CODES}, root / "logs" / "panel.json")
    print(f"[panel] historical={panel.shape}, current={current.shape}")


if __name__ == "__main__":
    main()
