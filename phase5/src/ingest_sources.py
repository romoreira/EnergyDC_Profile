from __future__ import annotations

import argparse
import re
import warnings
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from common import (
    UF_CODES,
    find_column,
    json_dump,
    load_config,
    normalize_text,
    normalize_uf,
    output_root,
    read_csv,
    save_table,
    to_number,
)

warnings.filterwarnings("ignore", category=UserWarning)


def selected_seeg_gas(value: Any) -> bool:
    """Select one physical unit and one equivalence metric, as declared."""
    key = re.sub(r"[^a-z0-9]", "", normalize_text(value).casefold())
    return key == "co2etgwpar5"


def operating_status(value: Any) -> bool:
    text = unicodedata.normalize("NFKD", normalize_text(value)).encode("ascii", "ignore").decode().casefold()
    return text in {"operacao", "em operacao"}


def read_csv_flexible(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read the common Brazilian CSV variants without silently mixing files."""
    for sep in [";", ",", "\t", "|"]:
        try:
            frame = pd.read_csv(path, sep=sep, encoding="utf-8-sig", low_memory=False, **kwargs)
            if frame.shape[1] > 1:
                return frame
        except Exception:
            pass
    return pd.read_csv(path, sep=None, engine="python", encoding_errors="replace", **kwargs)


def column_like(frame: pd.DataFrame, words: list[str]) -> str | None:
    for col in frame.columns:
        text = str(col).casefold()
        if all(word.casefold() in text for word in words):
            return col
    return None


def year_from_series(series: pd.Series) -> pd.Series:
    text = series.astype("string")
    years = pd.to_numeric(text.str.extract(r"(19\d{2}|20\d{2})", expand=False), errors="coerce")
    return years.astype("Int64")


def state_year_long(frame: pd.DataFrame, value_candidates: list[str], source: str) -> pd.DataFrame:
    uf_col = find_column(frame, ["UF", "uf", "Estado", "estado", "Unidade da Federação", "sigla_uf"])
    year_col = find_column(frame, ["Ano", "ano", "Year", "year", "Data", "data", "Mês", "mes", "mês"])
    value_col = None
    for candidate in value_candidates:
        value_col = find_column(frame, [candidate]) or column_like(frame, candidate.split())
        if value_col:
            break
    if not uf_col:
        return pd.DataFrame(columns=["UF", "year", "source", "value"])
    work = pd.DataFrame({"UF": frame[uf_col].map(normalize_uf)})
    if year_col:
        work["year"] = year_from_series(frame[year_col])
    else:
        work["year"] = pd.NA
    if value_col:
        work["value"] = to_number(frame[value_col])
    else:
        numeric = frame.select_dtypes(include=[np.number]).columns.tolist()
        work["value"] = to_number(frame[numeric[-1]]) if numeric else np.nan
    work["source"] = source
    return work.dropna(subset=["UF", "year", "value"])


def ingest_anatel(data_root: Path, out: Path) -> pd.DataFrame:
    folder = data_root / "ANATEL" / "acessos_banda_larga_fixa"
    candidates = [folder / "Densidade_Banda_Larga_Fixa.csv", folder / "Acessos_Banda_Larga_Fixa_Total.csv"]
    candidates += sorted(folder.glob("Acessos_Banda_Larga_Fixa_20*.csv"))
    candidates = [p for p in candidates if p.exists() and "_Colunas" not in p.name]
    pieces: list[pd.DataFrame] = []
    for path in candidates:
        try:
            frame = read_csv_flexible(path)
        except Exception as exc:
            print(f"[ANATEL] skipped {path.name}: {exc}")
            continue
        # Wide files are melted only when they contain explicit year columns.
        year_cols = [c for c in frame.columns if re.fullmatch(r"20\d{2}", str(c).strip())]
        if year_cols:
            uf_col = find_column(frame, ["UF", "uf", "Estado", "estado"])
            if uf_col:
                melted = frame[[uf_col] + year_cols].melt(id_vars=[uf_col], var_name="year", value_name="value")
                melted["UF"] = melted[uf_col].map(normalize_uf)
                melted["year"] = pd.to_numeric(melted["year"], errors="coerce")
                melted["value"] = to_number(melted["value"])
                pieces.append(melted[["UF", "year", "value"]].assign(source=path.name))
        else:
            value_candidates = [
                "Densidade", "Acessos", "acessos", "Quantidade de acessos", "Número de acessos",
            ]
            long = state_year_long(frame, value_candidates, path.name)
            if not long.empty:
                pieces.append(long[["UF", "year", "value", "source"]])
    if not pieces:
        result = pd.DataFrame(columns=["UF", "year", "broadband_value", "broadband_source_files"])
    else:
        work = pd.concat(pieces, ignore_index=True)
        # The total/density files overlap in years; keep the first preferred source,
        # never add long and wide representations together.
        work["source_rank"] = work["source"].astype(str).str.contains("Densidade|Total", case=False).map({True: 0, False: 1})
        work = work.sort_values(["UF", "year", "source_rank"]).drop_duplicates(["UF", "year"])
        result = work.groupby(["UF", "year"], as_index=False).agg(
            broadband_value=("value", "first"),
            broadband_source_files=("source", lambda x: ";".join(sorted(set(map(str, x))))),
        )
    save_table(result, out / "anatel_annual.csv")
    return result


def matrix_to_state_year(raw: pd.DataFrame, value_name: str, source: str) -> pd.DataFrame:
    """Extract a state-by-year matrix from IBGE tables with decorative headers."""
    raw = raw.dropna(how="all").reset_index(drop=True)
    year_map: dict[int, int] = {}
    for col in raw.columns:
        vals = raw[col].astype("string")
        years = pd.to_numeric(vals.str.extract(r"(19\d{2}|20\d{2})", expand=False), errors="coerce").dropna()
        if not years.empty:
            year = int(years.iloc[0])
            if 1900 < year < 2100:
                year_map[int(col)] = year
    rows: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        uf = None
        for val in row.tolist():
            uf = normalize_uf(val)
            if uf:
                break
        if not uf:
            continue
        for col, year in year_map.items():
            value = pd.to_numeric(pd.Series([row.iloc[col]]), errors="coerce").iloc[0]
            if pd.isna(value):
                value = to_number(pd.Series([row.iloc[col]])).iloc[0]
            if pd.notna(value):
                rows.append({"UF": uf, "year": year, value_name: float(value), "source": source})
    return pd.DataFrame(rows)


def ingest_ibge(data_root: Path, out: Path) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    demog = data_root / "DEMOGRAFIA" / "serie_2001_2020_TCU.xls"
    if demog.exists():
        try:
            raw = pd.read_excel(demog, sheet_name="Plan1", header=None)
            pop = matrix_to_state_year(raw, "population", demog.name)
            if not pop.empty:
                pieces.append(pop)
        except Exception as exc:
            print(f"[IBGE population] {exc}")
    gdp_folder = data_root / "PIB-ESTADUAL" / "Especiais_2002_2023_xls"
    table_map = [("tab01.xls", "gdp_current_brl"), ("tab03.xls", "gdp_volume_index"), ("tab04.xls", "gva_current_brl")]
    for filename, value_name in table_map:
        path = gdp_folder / filename
        if not path.exists():
            continue
        try:
            raw = pd.read_excel(path, header=None)
            table = matrix_to_state_year(raw, value_name, filename)
            if not table.empty:
                pieces.append(table)
        except Exception as exc:
            print(f"[IBGE {filename}] {exc}")
    if not pieces:
        result = pd.DataFrame(columns=["UF", "year"])
    else:
        result = pieces[0][["UF", "year"]].drop_duplicates()
        for piece in pieces:
            result = result.merge(piece.drop(columns="source"), on=["UF", "year"], how="outer")
    save_table(result, out / "ibge_annual.csv")
    return result


def ingest_epe(data_root: Path, out: Path) -> pd.DataFrame:
    path = data_root / "EPE" / "Dados_abertos_Consumo_Mensal.xlsx"
    if not path.exists():
        result = pd.DataFrame(columns=["UF", "year", "energy_consumption_mwh", "energy_consumers"])
        save_table(result, out / "epe_annual.csv")
        return result
    try:
        frame = pd.read_excel(path, sheet_name="CONSUMO E NUMCONS SAM UF")
    except Exception:
        frame = pd.read_excel(path)
    uf_col = find_column(frame, ["UF", "uf"])
    date_col = find_column(frame, ["Data", "data"])
    cons_col = find_column(frame, ["Consumo", "consumo"])
    n_col = find_column(frame, ["Consumidores", "consumidores"])
    if not uf_col or not cons_col:
        result = pd.DataFrame(columns=["UF", "year", "energy_consumption_mwh", "energy_consumers"])
    else:
        work = pd.DataFrame({"UF": frame[uf_col].map(normalize_uf), "consumption": to_number(frame[cons_col])})
        work["year"] = year_from_series(frame[date_col]) if date_col else pd.NA
        work["consumers"] = to_number(frame[n_col]) if n_col else np.nan
        result = work.dropna(subset=["UF", "year"]).groupby(["UF", "year"], as_index=False).agg(
            energy_consumption_mwh=("consumption", "sum"),
            energy_consumers=("consumers", "max"),
        )
    save_table(result, out / "epe_annual.csv")
    return result


def ingest_seeg(data_root: Path, out: Path) -> pd.DataFrame:
    path = data_root / "EMISSOES" / "Dados-nacionais-14.0.xlsx"
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        ws = wb["Dados"]
        rows = ws.iter_rows(values_only=True)
        header = next(rows)
        names = [str(x).strip() if x is not None else "" for x in header]
        idx = {name.casefold(): i for i, name in enumerate(names)}
        def idx_like(options: list[str]) -> int | None:
            for key in options:
                if key.casefold() in idx:
                    return idx[key.casefold()]
            for i, name in enumerate(names):
                if any(key.casefold() in name.casefold() for key in options):
                    return i
            return None
        uf_i = idx_like(["Estado"])
        kind_i = idx_like(["Emissão/Remoção/Bunker"])
        gas_i = idx_like(["Gás"])
        sector_i = idx_like(["Setor de emissão"])
        metric_i = idx_like(["Recorte"])
        if uf_i is None or gas_i is None or kind_i is None:
            raise ValueError("SEEG requires Estado, Gás and Emissão/Remoção/Bunker columns")
        years = [(i, int(name)) for i, name in enumerate(names) if re.fullmatch(r"20\d{2}|19\d{2}", name)]
        records: list[dict[str, Any]] = []
        diagnostics = {"rows_seen": 0, "rows_state": 0, "rows_emission": 0, "rows_co2e": 0,
                       "selected_gas": "CO2e (t) GWP-AR5", "unit": "t CO2e",
                       "gas_labels_seen": {}}
        for row in rows:
            diagnostics["rows_seen"] += 1
            if uf_i is None or uf_i >= len(row):
                continue
            uf = normalize_uf(row[uf_i])
            if not uf:
                continue
            diagnostics["rows_state"] += 1
            kind = normalize_text(row[kind_i]) if kind_i is not None else ""
            metric = normalize_text(row[metric_i]) if metric_i is not None else ""
            gas = normalize_text(row[gas_i]) if gas_i is not None else ""
            sector = normalize_text(row[sector_i]) if sector_i is not None else ""
            diagnostics["gas_labels_seen"][gas] = diagnostics["gas_labels_seen"].get(gas, 0) + 1
            kind_norm = kind.casefold()
            if kind_norm and ("emiss" not in kind_norm or "remo" in kind_norm):
                continue
            diagnostics["rows_emission"] += 1
            if not selected_seeg_gas(gas):
                continue
            diagnostics["rows_co2e"] += 1
            for col, year in years:
                value = pd.to_numeric(pd.Series([row[col]]), errors="coerce").iloc[0]
                if pd.notna(value):
                    records.append({"UF": uf, "year": year, "value": float(value), "sector": sector})
        frame = pd.DataFrame(records)
        if frame.empty:
            raise ValueError("SEEG yielded no records for CO2e (t) GWP-AR5")
        else:
            total = frame.groupby(["UF", "year"], as_index=False)["value"].sum().rename(columns={"value": "emissions_co2e_ar5_total"})
            energy = frame[frame["sector"].str.contains("energia", case=False, na=False)].groupby(["UF", "year"], as_index=False)["value"].sum().rename(columns={"value": "emissions_co2e_ar5_energy"})
            result = total.merge(energy, on=["UF", "year"], how="left")
        wb.close()
        json_dump(diagnostics, out / "seeg_diagnostics.json")
    except Exception as exc:
        raise RuntimeError(f"SEEG ingestion failed; no replacement data written: {exc}") from exc
    save_table(result, out / "seeg_annual.csv")
    return result


def ingest_aneel(data_root: Path, out: Path) -> pd.DataFrame:
    folder = data_root / "GERACAO_RENOVAVEL"
    paths = sorted(folder.glob("siga-empreendimentos-geracao-diario*.csv"))
    path = paths[-1] if paths else folder / "siga-empreendimentos-geracao.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    try:
        frame = read_csv_flexible(path)
        # ANEEL SIGA uses names such as SigUF, DscTipoGeracao and
        # MdaPotenciaFiscalizadaKw rather than a literal column called UF.
        uf_col = (find_column(frame, ["UF", "Estado", "Sigla UF"]) or
                  column_like(frame, ["siguf"]) or column_like(frame, ["uf"]))
        cap_col = (column_like(frame, ["potência", "fiscalizada"]) or
                   column_like(frame, ["potencia", "fiscalizada"]) or
                   column_like(frame, ["capacidade"]))
        type_col = (column_like(frame, ["tipo", "geração"]) or
                    column_like(frame, ["tipo", "geracao"]) or
                    column_like(frame, ["fonte"]))
        status_col = (column_like(frame, ["situação"]) or
                      column_like(frame, ["situacao"]) or
                      column_like(frame, ["fase"]))
        if not uf_col:
            raise ValueError("UF column not found")
        work = pd.DataFrame({"UF": frame[uf_col].map(normalize_uf)})
        if not cap_col:
            raise ValueError("capacity column not found")
        work["capacity"] = to_number(frame[cap_col])
        if "kw" in str(cap_col).casefold() or "kw" in str(cap_col).casefold().replace(" ", ""):
            work["capacity"] = work["capacity"] / 1000.0
        if status_col is None or type_col is None:
            raise ValueError("ANEEL requires operating-status and generation-type columns")
        work = work[frame[status_col].map(operating_status)]
        renewable = frame[type_col].astype("string").str.contains("UHE|PCH|CGH|EOL|UFV|CGU|hidro|eólica|eolica|solar", case=False, na=False)
        work = work[renewable.reindex(work.index).fillna(False)]
        if work.empty:
            raise ValueError("ANEEL yielded no operating renewable plants")
        result = work.dropna(subset=["UF"]).groupby("UF", as_index=False)["capacity"].sum().rename(columns={"capacity": "renewable_capacity_mw"})
        date_col = column_like(frame, ["datgeracaoconjuntodados"])
        if date_col is None:
            raise ValueError("ANEEL snapshot date column not found")
        dates = pd.to_datetime(frame[date_col], errors="raise").dropna().unique()
        if len(dates) != 1:
            raise ValueError("ANEEL input must contain exactly one snapshot date")
        result["aneel_snapshot_date"] = pd.Timestamp(dates[0]).date().isoformat()
        result["aneel_snapshot_year"] = pd.Timestamp(dates[0]).year
        result["source_file"] = path.name
    except Exception as exc:
        raise RuntimeError(f"ANEEL ingestion failed; no replacement data written: {exc}") from exc
    save_table(result, out / "aneel_current.csv")
    return result


def ingest_dnit(data_root: Path, out: Path) -> pd.DataFrame:
    folder = data_root / "DNIT"
    parts: list[pd.DataFrame] = []
    pavement = folder / "levantamentos_pavimentada_2026_09.csv"
    if pavement.exists():
        try:
            frame = read_csv_flexible(pavement)
            uf_col = find_column(frame, ["UF", "Estado"])
            numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
            if uf_col and numeric:
                work = pd.DataFrame({"UF": frame[uf_col].map(normalize_uf), "paved_metric": to_number(frame[numeric[-1]])})
                parts.append(work.groupby("UF", as_index=False)["paved_metric"].sum().rename(columns={"paved_metric": "road_paved_km_proxy"}))
        except Exception as exc:
            print(f"[DNIT pavement] {exc}")
    traffic = folder / "contagem_trafego_vmda2022_snv_202301b.xlsx"
    if traffic.exists():
        try:
            frame = pd.read_excel(traffic)
            uf_col = find_column(frame, ["UF", "Estado"])
            numeric = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
            if uf_col and numeric:
                work = pd.DataFrame({"UF": frame[uf_col].map(normalize_uf), "traffic_metric": to_number(frame[numeric[-1]])})
                parts.append(work.groupby("UF", as_index=False)["traffic_metric"].mean().rename(columns={"traffic_metric": "traffic_volume_proxy"}))
        except Exception as exc:
            print(f"[DNIT traffic] {exc}")
    if parts:
        result = parts[0]
        for piece in parts[1:]:
            result = result.merge(piece, on="UF", how="outer")
    else:
        result = pd.DataFrame(columns=["UF", "road_paved_km_proxy", "traffic_volume_proxy"])
    result["source_year"] = 2026
    save_table(result, out / "dnit_current.csv")
    return result


def ingest_datacenter_pdf(data_root: Path, out: Path) -> None:
    path = data_root / "DATACENTERS" / "Estudo_Completo_DataCenters_jun2023.pdf"
    records: list[dict[str, Any]] = []
    if path.exists():
        try:
            import pdfplumber
            with pdfplumber.open(path) as pdf:
                terms = [str(x).casefold() for x in load_config(Path(__file__).parents[1] / "config.yaml").get("pdf_search_terms", [])]
                for page_no, page in enumerate(pdf.pages, start=1):
                    text = page.extract_text() or ""
                    hits = [term for term in terms if term in text.casefold()]
                    if hits:
                        records.append({"page": page_no, "matched_terms": ";".join(hits), "snippet": text[:1800]})
        except Exception as exc:
            print(f"[PDF] {exc}")
    save_table(pd.DataFrame(records, columns=["page", "matched_terms", "snippet"]), out / "datacenter_pdf_evidence.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    processed = root / "processed"
    data_root = Path(config["data_root"]).expanduser()
    print(f"[ingest] data root: {data_root}")
    ingest_anatel(data_root, processed)
    ingest_ibge(data_root, processed)
    ingest_epe(data_root, processed)
    ingest_seeg(data_root, processed)
    ingest_aneel(data_root, processed)
    ingest_dnit(data_root, processed)
    ingest_datacenter_pdf(data_root, processed)
    json_dump({"status": "ingestion_complete", "data_root": str(data_root)}, root / "logs" / "ingestion.json")


if __name__ == "__main__":
    main()
