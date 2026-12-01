#!/usr/bin/env python3
"""Read-only data audit for the EnergyDC Profile experimental setup.

Run in the existing energy-dc-profile environment. No project-module imports,
network calls, model fitting, or input-file changes are performed. Large CSV
and XLSX tables are streamed. Output is written to ./experimental_audit.

Examples:
  python audit_experimental_data.py --config energy_dc_profile_pipeline/config.yaml
  python audit_experimental_data.py --processed-only --results-root /path/to/results
  python audit_experimental_data.py --metadata acquisition_metadata.csv

Temporal coverage uses stored coordinates, not dates mentioned in a filename.
Per-feature coverage excludes blank values; wide tables require numeric cells.
File modification times are NEVER interpreted as download/reference dates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    raise SystemExit("Activate energy-dc-profile, or install pandas openpyxl xlrd pdfplumber pyyaml.")


STATES = {
    "AC": "Acre", "AL": "Alagoas", "AP": "Amapa", "AM": "Amazonas",
    "BA": "Bahia", "CE": "Ceara", "DF": "Distrito Federal", "ES": "Espirito Santo",
    "GO": "Goias", "MA": "Maranhao", "MT": "Mato Grosso", "MS": "Mato Grosso do Sul",
    "MG": "Minas Gerais", "PA": "Para", "PB": "Paraiba", "PR": "Parana",
    "PE": "Pernambuco", "PI": "Piaui", "RJ": "Rio de Janeiro", "RN": "Rio Grande do Norte",
    "RS": "Rio Grande do Sul", "RO": "Rondonia", "RR": "Roraima", "SC": "Santa Catarina",
    "SP": "Sao Paulo", "SE": "Sergipe", "TO": "Tocantins",
}
SOURCE_NAMES = {
    "ANATEL": "ANATEL fixed broadband", "DEMOGRAFIA": "IBGE population",
    "PIB-ESTADUAL": "IBGE regional accounts", "EPE": "EPE electricity consumption",
    "EMISSOES": "SEEG emissions", "GERACAO_RENOVAVEL": "ANEEL generation",
    "DNIT": "DNIT roads and logistics", "DATACENTERS": "Data-center report",
}
UNITS = {
    "population": "persons",
    "gdp_current_brl": "currency: verify original GDP table multiplier and price basis",
    "gva_current_brl": "currency: verify original GVA table multiplier and price basis",
    "gdp_volume_index": "index: verify reference/base year",
    "energy_consumption_mwh": "MWh (processed column convention)",
    "energy_mwh": "MWh (processed column convention)",
    "consumption_mwh": "MWh (processed column convention)",
    "forecast_energy_mwh": "MWh; annual forecast, not an observation",
    "forecast_low_mwh": "MWh; planning lower bound",
    "forecast_high_mwh": "MWh; planning upper bound",
    "renewable_capacity_mw": "MW (processed column convention); verify plant-status filter",
    "road_paved_km_proxy": "road proxy: verify selected field and original unit",
    "traffic_volume_proxy": "traffic proxy: verify selected field and original unit",
    "broadband_value": "verify density denominator versus access count in selected source",
    "broadband_per_capita_proxy": "derived proxy: verify denominator and source variable",
    "emissions_co2e_ar5_total": "verify source tonnes CO2e and GWP-AR5 filtering",
    "emissions_co2e_ar5_energy": "verify source tonnes CO2e, energy sector, GWP-AR5 filtering",
    "carbon_intensity_co2e_per_mwh": "state emissions/consumption proxy; not a grid emission factor",
    "carbon_intensity": "state emissions/consumption proxy; not a grid emission factor",
}
UF_HEADERS = {"uf", "estado", "siguf", "sigufprincipal", "siglauf", "unidadefederacao",
              "unidadedafederacao", "unidadesdafederacao", "state"}
YEAR_HEADERS = {"ano", "year", "anoreferencia", "anodereferencia"}
MONTH_HEADERS = {"mes", "month"}
OBS_HEADERS = ["period", "periodo", "anomes", "datacompetencia", "competencia", "data", "date", "dataexcel"]
UPDATE_HEADERS = {"datgeracaoconjuntodados", "datageracaoconjuntodados", "dataversao",
                  "dataatualizacao", "datatualizacao", "updatedat"}
EMPTY = {"", "nan", "none", "null", "nat", "<na>"}


def norm(value):
    text = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", text.lower())


def text(value):
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value).strip()


def uf(value):
    s = text(value).upper()
    if s in STATES:
        return s
    key = norm(value)
    for code, name in STATES.items():
        if key == norm(name) or key == norm(name) + code.lower():
            return code
    # IBGE matrix rows sometimes prefix the state name with its numeric code.
    key = re.sub(r"^\d+", "", key)
    for code, name in STATES.items():
        if key == norm(name):
            return code
    return None


def parse_date(value, excel_serial=False):
    if isinstance(value, (datetime, date)):
        return value if isinstance(value, datetime) else datetime.combine(value, datetime.min.time())
    s = re.sub(r"\.0$", "", text(value))
    if not s or s.lower() in EMPTY:
        return None
    if excel_serial and re.fullmatch(r"\d{4,5}(\.\d+)?", s):
        try:
            ts = pd.Timestamp("1899-12-30") + pd.to_timedelta(float(s), unit="D")
            return ts.to_pydatetime() if 1900 <= ts.year <= 2100 else None
        except (ValueError, OverflowError):
            return None
    if re.fullmatch(r"(?:19|20)\d{2}", s):
        return datetime(int(s), 1, 1)
    # strptime accepts variable-width numeric directives: guard compact forms
    # explicitly so 202011 cannot be mistaken for 2020-01-01.
    formats = []
    if re.fullmatch(r"(?:19|20)\d{6}", s):
        formats.append("%Y%m%d")
    if re.fullmatch(r"(?:19|20)\d{4}", s):
        formats.append("%Y%m")
    formats += ["%Y-%m", "%Y/%m", "%d/%m/%Y", "%d-%m-%Y"]
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if 1900 <= dt.year <= 2100 else None
    except ValueError:
        return None


def header_period(value):
    """Only explicit temporal column labels; no arbitrary embedded years."""
    s = text(value)
    if re.fullmatch(r"(?:19|20)\d{2}(?:\.0)?", s):
        return str(int(float(s)))
    s = re.sub(r"^Soma de\s+", "", s, flags=re.I)
    if re.fullmatch(r"(?:19|20)\d{2}", s):
        return s
    if isinstance(value, (datetime, date)) or re.fullmatch(r"(?:19|20)\d{2}[-/]\d{2}(?:[-/]\d{2}(?: .*|T.*)?)?", s):
        dt = parse_date(value)
        if dt:
            return dt.strftime("%Y-%m")
    return None


def guess_header(rows):
    scores = []
    for i, row in enumerate(rows):
        labels = [norm(x) for x in row]
        periods = {p for x in row if (p := header_period(x))}
        score = 4 * len(periods) + 10 * sum(x in UF_HEADERS for x in labels)
        score += 7 * sum(x in YEAR_HEADERS or x in OBS_HEADERS for x in labels)
        score += min(3, sum(bool(text(x)) for x in row))
        scores.append((score, -i, i))
    return max(scores)[2] if scores else 0


def column_names(row):
    counts = Counter()
    names = []
    for i, v in enumerate(row):
        name = text(v) or f"unnamed_{i + 1}"
        counts[name] += 1
        names.append(name if counts[name] == 1 else f"{name}__{counts[name]}")
    return names


def source_name(relative, stage):
    if stage == "raw":
        return SOURCE_NAMES.get(Path(relative).parts[0], "Other raw source")
    name = Path(relative).name.lower()
    for prefix, label in (("anatel", "ANATEL fixed broadband"), ("ibge", "IBGE population/regional accounts"),
                          ("epe", "EPE electricity consumption"), ("seeg", "SEEG emissions"),
                          ("aneel", "ANEEL generation"), ("dnit", "DNIT roads and logistics")):
        if name.startswith(prefix):
            return label
    return "Integrated/derived data"


def empty_mask(series):
    return series.isna() | series.astype(str).str.strip().str.lower().isin(EMPTY)


def frequency(periods):
    if not periods:
        return "not established"
    lengths = {len(p) for p in periods}
    if lengths == {4}:
        return "annual coordinates"
    if lengths == {7}:
        values = sorted(int(p[:4]) * 12 + int(p[5:7]) for p in periods)
        gaps = [b - a for a, b in zip(values, values[1:])]
        if not gaps:
            return "single monthly coordinate"
        if all(g == 1 for g in gaps):
            return "monthly coordinates"
        if all(g == 3 for g in gaps):
            return "quarterly coordinates"
        return "monthly coordinates with gaps/mixed spacing"
    if lengths == {10}:
        return "dated observations; frequency requires review"
    return "mixed temporal coordinates; review"


def gap_count(periods):
    if not periods:
        return ""
    if {len(p) for p in periods} == {7}:
        vals = [int(p[:4]) * 12 + int(p[5:7]) for p in periods]
        return max(vals) - min(vals) + 1 - len(set(vals))
    if {len(p) for p in periods} == {4}:
        vals = list(map(int, periods))
        return max(vals) - min(vals) + 1 - len(set(vals))
    return ""


class TableAudit:
    def __init__(self, relative, sheet, stage, columns, preview, duplicate_limit):
        self.relative, self.sheet, self.stage = relative, sheet, stage
        self.columns = columns
        self.source = source_name(relative, stage)
        self.n = self.blank = self.uf_rows = 0
        self.missing = Counter()
        self.states, self.periods = set(), set()
        self.by_uf = defaultdict(set)
        self.keys = Counter()
        self.aux = defaultdict(set)
        self.features = defaultdict(lambda: {"n": 0, "states": set(), "periods": set()})
        self.flags = []
        self.uf_col = next((c for c in columns if norm(c) in UF_HEADERS), None)
        if not self.uf_col and preview:
            scores = [(sum(uf(r[i]) is not None for r in preview if i < len(r)), i) for i in range(len(columns))]
            count, i = max(scores, default=(0, 0))
            if count >= 2:
                self.uf_col = columns[i]
        self.year_col = next((c for c in columns if norm(c) in YEAR_HEADERS), None)
        self.month_col = next((c for c in columns if norm(c) in MONTH_HEADERS), None)
        self.date_col = next((c for wanted in OBS_HEADERS for c in columns if norm(c) == wanted), None)
        self.wide = {c: p for c in columns if (p := header_period(c))}
        self.aux_cols = {c: ("dataset_update" if norm(c) in UPDATE_HEADERS else "declared_source_reference")
                         for c in columns if norm(c) in UPDATE_HEADERS or norm(c) == "sourceyear"}
        self.event_cols = [c for c in columns if (norm(c).startswith(("dat", "date")))
                           and c != self.date_col and c not in self.aux_cols
                           and norm(c) not in {"dataexcel", "datadictionary"}]
        self.duplicates, self.seen = 0, set()
        self.duplicate_limit = duplicate_limit if stage == "processed" else 0
        self.duplicate_complete = bool(self.duplicate_limit)
        self.temporal_cells = 0
        self.last_progress = time.monotonic()
        self.header_only = set(self.wide.values())
        if stage == "raw" and ("_colunas" in relative.lower() or "total.csv" in relative.lower()):
            self.flags.append("Potential alternative/overlapping representation; do not add to other file counts.")
        if any("sourceyear" == norm(c) for c in columns):
            self.flags.append("source_year is reported separately from observed historical coverage.")

    def periods_in_frame(self, frame):
        if self.year_col:
            years = pd.to_numeric(frame[self.year_col], errors="coerce")
            result = years.map(lambda y: str(int(y)) if pd.notna(y) and 1900 <= y <= 2100 and y == int(y) else None)
            if self.month_col:
                months = pd.to_numeric(frame[self.month_col], errors="coerce")
                result = pd.Series([f"{y}-{int(m):02d}" if y and pd.notna(m) and 1 <= m <= 12 and m == int(m) else None
                                    for y, m in zip(result, months)], index=frame.index)
            return result
        if self.date_col:
            values = frame[self.date_col].map(text)
            parsed = {s: parse_date(s, norm(self.date_col) == "dataexcel") for s in values.unique()}
            def label(s):
                dt = parsed[s]
                if not dt:
                    return None
                if dt.day == 1 and not any((dt.hour, dt.minute, dt.second)):
                    return dt.strftime("%Y-%m")
                return dt.strftime("%Y-%m-%d")
            return values.map({s: label(s) for s in parsed})
        return pd.Series([None] * len(frame), index=frame.index, dtype=object)

    def add(self, frame):
        frame = frame.reindex(columns=self.columns)
        masks = {c: empty_mask(frame[c]) for c in self.columns}
        entirely_blank = pd.DataFrame(masks).all(axis=1)
        self.blank += int(entirely_blank.sum())
        frame = frame.loc[~entirely_blank].copy()
        if frame.empty:
            return
        masks = {c: m.loc[frame.index] for c, m in masks.items()}
        self.n += len(frame)
        for c in self.columns:
            self.missing[c] += int(masks[c].sum())
        if self.uf_col:
            state_text = frame[self.uf_col].map(text)
            state = state_text.map({s: uf(s) for s in state_text.unique()})
        else:
            state = pd.Series(None, index=frame.index, dtype=object)
        self.uf_rows += int(state.notna().sum())
        self.states.update(state.dropna())
        periods = self.periods_in_frame(frame)
        self.periods.update(periods.dropna())
        valid = state.notna() & periods.notna()
        if valid.any():
            self.keys.update(zip(state[valid], periods[valid]))
            for code, group in pd.DataFrame({"UF": state[valid], "period": periods[valid]}).groupby("UF"):
                self.by_uf[code].update(group["period"])
        elif self.uf_col and not self.wide:
            self.keys.update((s, "SNAPSHOT") for s in state.dropna())
        for c, period in self.wide.items():
            # Do not mistake a footnote, dash, or withheld-value marker for an
            # observed year. Zero remains a valid numeric observation.
            numeric_cell = frame[c].map(text).str.fullmatch(
                r"[+-]?(?:\d[\d., ]*|\.\d+)(?:[eE][+-]?\d+)?", na=False)
            keep = ~masks[c] & numeric_cell
            self.temporal_cells += int(keep.sum())
            if keep.any():
                self.periods.add(period)
                for code in set(state[keep].dropna()):
                    self.by_uf[code].add(period)
        for c in [*self.aux_cols, *self.event_cols]:
            role = self.aux_cols.get(c, "event_date_not_snapshot_date")
            for value in frame[c].dropna().map(text).unique():
                if not value:
                    continue
                dt = parse_date(value)
                if dt:
                    self.aux[(c, role)].add(dt.isoformat())
                elif norm(c) == "sourceyear" and re.fullmatch(r"\d{9,12}(?:\.\d+)?", value):
                    flag = "source_year contains epoch-like numeric values; these are not treated as calendar years."
                    if flag not in self.flags:
                        self.flags.append(flag)
        if self.stage == "processed":
            for c in self.columns:
                if c in {self.uf_col, self.year_col, self.month_col, self.date_col} or c in self.aux_cols:
                    continue
                keep = ~masks[c]
                item = self.features[c]
                item["n"] += int(keep.sum())
                item["states"].update(state[keep].dropna())
                item["periods"].update(periods[keep].dropna())
        if self.duplicate_complete:
            if self.n > self.duplicate_limit:
                self.duplicate_complete = False
                self.seen.clear()
            else:
                for h in pd.util.hash_pandas_object(frame.fillna("").astype(str), index=False):
                    h = int(h)
                    self.duplicates += h in self.seen
                    self.seen.add(h)
        if time.monotonic() - self.last_progress >= 10:
            print(f"    scanned {self.n:,} rows: {self.relative} :: {self.sheet or 'CSV'}", flush=True)
            self.last_progress = time.monotonic()

    def result(self):
        known = sorted(self.periods)
        return {
            "source": self.source, "stage": self.stage, "relative_path": self.relative,
            "sheet": self.sheet, "rows_nonempty": self.n, "columns_n": len(self.columns),
            "blank_rows_excluded": self.blank, "uf_column": self.uf_col or "", "uf_n": len(self.states),
            "uf_codes": ";".join(sorted(self.states)), "rows_with_recognized_uf": self.uf_rows,
            "observed_period_start": known[0] if known else "",
            "observed_period_end": known[-1] if known else "", "observed_periods_n": len(known),
            "observed_frequency": frequency(self.periods),
            "temporal_detection": ("wide nonempty cells" if self.wide else
                                   f"{self.year_col or self.date_col or 'none'}"),
            "wide_temporal_cells_numeric": self.temporal_cells if self.wide else "",
            "header_period_start": min(self.header_only, default=""),
            "header_period_end": max(self.header_only, default=""),
            "uf_period_or_snapshot_keys_n": sum(len(p) for p in self.by_uf.values()) if self.wide else len(self.keys),
            "repeated_long_key_rows": sum(max(0, n-1) for n in self.keys.values()),
            "key_note": "Repeated UF-period keys can be legitimate strata; they are not exact duplicate rows.",
            "exact_duplicate_rows": self.duplicates if self.duplicate_complete else "",
            "exact_duplicates_check": "complete_hash_check" if self.duplicate_complete else "not checked/limit exceeded",
            "source_or_event_dates": json.dumps([
                {"column": c, "role": role, "min": min(v), "max": max(v)}
                for (c, role), v in self.aux.items() if v], ensure_ascii=False),
            "flags": " | ".join(self.flags),
        }


def csv_batches(path, chunk_size):
    with path.open("rb") as h:
        sample_bytes = h.read(131072)
    encoding = "utf-8-sig"
    try:
        sample = sample_bytes.decode(encoding)
    except UnicodeDecodeError:
        encoding, sample = "cp1252", sample_bytes.decode("cp1252", errors="replace")
    try:
        sep = csv.Sniffer().sniff(sample, delimiters=";,\t|").delimiter
    except csv.Error:
        sep = ";" if sample.count(";") > sample.count(",") else ","
    # No on_bad_lines='skip': malformed input must be reported, not hidden.
    return pd.read_csv(path, sep=sep, encoding=encoding, dtype=str, keep_default_na=False,
                       chunksize=chunk_size), {"encoding": encoding, "separator": repr(sep)}


def workbook_rows(path):
    if path.suffix.lower() == ".xls":
        import xlrd
        book = xlrd.open_workbook(str(path), on_demand=True)
        try:
            for name in book.sheet_names():
                sheet = book.sheet_by_name(name)
                def rows(sheet=sheet):
                    for i in range(sheet.nrows):
                        row = []
                        for cell in sheet.row(i):
                            value = cell.value
                            if cell.ctype == xlrd.XL_CELL_DATE:
                                try:
                                    value = xlrd.xldate.xldate_as_datetime(value, book.datemode)
                                except (ValueError, OverflowError):
                                    pass
                            row.append(value)
                        yield row
                yield name, rows()
                book.unload_sheet(name)
        finally:
            book.release_resources()
    else:
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet in book.worksheets:
                # Some public workbooks declare A1:A1 despite containing all data.
                sheet.reset_dimensions()
                yield sheet.title, sheet.iter_rows(values_only=True)
        finally:
            book.close()


def scan_table(relative, sheet, stage, rows, chunk_size, duplicate_limit):
    rows = iter(rows)
    first = list(itertools.islice(rows, 80))
    if not first:
        return None
    start = guess_header(first)
    headers = column_names(first[start])
    if not headers:
        return None
    audit = TableAudit(relative, sheet, stage, headers, first[start+1:], duplicate_limit)
    remaining = itertools.chain(first[start+1:], rows)
    while block := list(itertools.islice(remaining, chunk_size)):
        # Width differences are tracked; trailing nonempty cells cannot disappear silently.
        if any(len(row) > len(headers) and any(text(x) for x in row[len(headers):]) for row in block):
            flag = "Data cells beyond selected header width; review header detection."
            if flag not in audit.flags:
                audit.flags.append(flag)
        padded = [list(row[:len(headers)]) + [None] * max(0, len(headers)-len(row)) for row in block]
        audit.add(pd.DataFrame(padded, columns=headers))
    audit.header_row_1based = start + 1
    audit.header_context = [" | ".join(text(v) for v in row if text(v))[:350] for row in first[:start+1]][-8:]
    return audit


def pdf_info(path, max_pages):
    import pdfplumber
    with pdfplumber.open(path) as doc:
        excerpts = []
        for i, page in enumerate(itertools.islice(doc.pages, max_pages), 1):
            txt = page.extract_text() or ""
            for line in txt.splitlines():
                if re.search(r"MWh|GWh|MW\b|GWP|AR5|milh|habit|densidade|atualiza|frequency|frequ[eê]ncia|vers[aã]o|unit|mensal|anual", line, re.I):
                    excerpts.append({"page": i, "text": line[:350]})
        return {"pages_total": len(doc.pages), "pages_text_checked": min(max_pages, len(doc.pages)),
                "metadata": {k: str(v) for k, v in (doc.metadata or {}).items()},
                "dictionary_excerpts": excerpts[:35],
                "note": "PDF dates/metadata are documentary clues, not inferred observation or download dates. No OCR or quantitative table ingestion."}


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row)) or ["note"]
    with path.open("w", newline="", encoding="utf-8-sig") as h:
        writer = csv.DictWriter(h, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def metadata_rows(path):
    if not path:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as h:
        rows = list(csv.DictReader(h))
    return {r["relative_path"].replace("\\", "/"): r for r in rows if r.get("relative_path")}


def processed_files(root):
    found = set((root / "processed").glob("*.csv"))
    for folder in ("phase3", "phase3_improved", "phase4"):
        found.update((root / folder / "processed").glob("*.csv"))
    return sorted(found)


def build_report(out, table_rows, features, ufs, inventory, errors, runtime):
    lines = ["ENERGYDC PROFILE - EXPERIMENTAL DATA AUDIT", f"Generated UTC: {runtime['audit_started_utc']}",
             "", "Read-only audit. Raw counts are structural; overlapping files/sheets are not independent samples.",
             "Temporal table coverage uses recorded coordinates; per-feature coverage excludes blank values.",
             "Wide-table coverage requires numeric cells, including zero; missing markers and notes are excluded.",
             "Observed coordinates, dataset-update dates, event dates, filesystem times, and download dates are separate.",
             "Missing download dates must be supplied manually; mtime and PDF creation dates are not download evidence.",
             "", f"Files: {len(inventory)} | Tables: {len(table_rows)} | Recorded errors: {len(errors)}", "",
             "1. RAW SOURCES"]
    for source in SOURCE_NAMES.values():
        files = [f for f in inventory if f["source"] == source and f["stage"] == "raw"]
        tables = [t for t in table_rows if t["source"] == source and t["stage"] == "raw"]
        periods = [p for t in tables for p in (t["observed_period_start"], t["observed_period_end"]) if p]
        lines += [f"\n{source}: {len(files)} files, {len(tables)} tables; observed union: "
                  f"{min(periods) if periods else 'not established'} to {max(periods) if periods else 'not established'}.",
                  "This union is NOT the common period used by the experiment."]
        for t in tables:
            lines.append(f"  {t['relative_path']} :: {t['sheet'] or '[CSV]'} | rows={t['rows_nonempty']} | "
                         f"UF={t['uf_n']} | {t['observed_period_start'] or '?'}..{t['observed_period_end'] or '?'} | {t['observed_frequency']}")
            if t["source_or_event_dates"] != "[]":
                lines.append(f"    Source/event dates: {t['source_or_event_dates']}")
            if t["flags"]:
                lines.append(f"    Review: {t['flags']}")
    lines += ["", "2. PROCESSED DATA (EFFECTIVE INPUT COVERAGE)"]
    for t in table_rows:
        if t["stage"] == "processed":
            lines.append(f"{t['relative_path']} | rows={t['rows_nonempty']}, columns={t['columns_n']}, "
                         f"UF={t['uf_n']}, period={t['observed_period_start'] or 'snapshot/unspecified'}..{t['observed_period_end'] or 'snapshot/unspecified'}, "
                         f"frequency={t['observed_frequency']}, repeated keys={t['repeated_long_key_rows']}, "
                         f"exact duplicates={t['exact_duplicate_rows'] if t['exact_duplicates_check']=='complete_hash_check' else 'not checked'}")
            if t["flags"]:
                lines.append(f"  Review: {t['flags']}")
    lines += ["", "3. PROCESSED FEATURE COVERAGE"]
    for f in features:
        if f["feature"] in UNITS:
            lines.append(f"{f['relative_path']} | {f['feature']} | nonempty={f['nonempty_n']}/{f['table_rows']} | "
                         f"UF={f['uf_n']} | observed={f['observed_start'] or '?'}..{f['observed_end'] or '?'} | {f['unit_hint']}")
    gaps = [r for r in ufs if r["stage"] == "processed" and isinstance(r["missing_grid_positions"], int) and r["missing_grid_positions"] > 0]
    lines += ["", "4. TEMPORAL CONTINUITY", f"Processed UF/table series with missing grid positions: {len(gaps)}.",
              "Monthly counts refer to a monthly grid even when raw observations are quarterly. See uf_time_coverage.csv."]
    for row in gaps[:35]:
        lines.append(f"  {row['relative_path']} :: {row['UF']} | {row['first_period']}..{row['last_period']} | "
                     f"observed={row['periods_n']}, missing positions={row['missing_grid_positions']}")
    lines += ["", "5. ACQUISITION AND PUBLICATION DETAILS TO CONFIRM",
              f"Files with an explicitly supplied download date: {sum(bool(f.get('downloaded_at')) for f in inventory)}.",
              "Complete acquisition_metadata_template.csv if dates, URLs, versions, and units were recorded elsewhere.",
              "Confirm: GDP multiplier/base year; broadband denominator; SEEG gas/metric/type/sector filters;",
              "ANEEL plant status and kW-to-MW conversion; DNIT road field/unit; source-year alignment.",
              "Processed counts are exported-row counts, not exact raw-to-retained lineage unless the pipeline records that mapping.",
              "Missingness here describes stored fields; it cannot establish whether earlier imputation occurred.",
              "", "6. EXECUTION ENVIRONMENT", json.dumps(runtime['environment'], indent=2, ensure_ascii=False),
              "", "7. READ/DEPENDENCY ERRORS"]
    lines.extend(f"{e['stage']} {e['relative_path']}: {e['error']}" for e in errors)
    if not errors:
        lines.append("None recorded.")
    lines += ["", "SEND BACK: experimental_audit_report.txt + processed_features.csv + table_audit.csv.",
              "For any reading errors or unit questions, also send audit_details.json."]
    (out / "experimental_audit_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--results-root", type=Path)
    p.add_argument("--out", type=Path, default=Path.cwd() / "experimental_audit")
    p.add_argument("--metadata", type=Path, help="Optional completed acquisition_metadata_template.csv")
    p.add_argument("--chunk-size", type=int, default=50000)
    p.add_argument("--pdf-pages", type=int, default=8)
    p.add_argument("--hash", action="store_true", help="Compute full SHA-256; adds a complete file read")
    p.add_argument("--duplicate-limit", type=int, default=100000, help="Hash-check exact duplicate rows only in smaller processed tables")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--processed-only", action="store_true")
    group.add_argument("--raw-only", action="store_true")
    args = p.parse_args()
    if args.chunk_size < 1 or args.pdf_pages < 0 or args.duplicate_limit < 0:
        p.error("chunk-size must be positive; pdf-pages and duplicate-limit must be nonnegative")
    config = {}
    if args.config:
        import yaml
        with args.config.open(encoding="utf-8") as h:
            config = yaml.safe_load(h) or {}
    data = (args.data_root or Path(config.get("data_root", "/mnt/d/SUSTAINABILITY_TRACE_BRAZIL"))).expanduser().resolve()
    results = (args.results_root or Path(config.get("output_root", "/mnt/d/SUSTAINABILITY_TRACE_BRAZIL_RESULTS"))).expanduser().resolve()
    out = args.out.expanduser().resolve()
    if out in {data, results}:
        p.error("Use a dedicated output directory, not an input root.")
    for required in ([data] if args.raw_only else [results] if args.processed_only else [data, results]):
        if not required.is_dir():
            p.error(f"Directory not found: {required}")
    jobs = []
    if not args.processed_only:
        jobs += [(f, data, "raw") for f in sorted(data.rglob("*"))
                 if f.is_file() and f.suffix.lower() in {".csv", ".xls", ".xlsx", ".xlsm", ".pdf"}
                 and not f.name.startswith("~$") and out not in f.parents]
    if not args.raw_only:
        jobs += [(f, results, "processed") for f in processed_files(results) if out not in f.parents]
    supplied = metadata_rows(args.metadata)
    out.mkdir(parents=True, exist_ok=True)
    inventory, table_rows, columns, features, ufs, details, errors = [], [], [], [], [], [], []
    started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
    for i, (path, root, stage) in enumerate(jobs, 1):
        relative = path.relative_to(root).as_posix()
        print(f"[{i}/{len(jobs)}] {stage}: {relative}", flush=True)
        stat = path.stat()
        meta = supplied.get(relative, {}) if stage == "raw" else {}
        record = {"stage": stage, "source": source_name(relative, stage), "relative_path": relative,
                  "bytes": stat.st_size, "filesystem_modified_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                  "downloaded_at": meta.get("downloaded_at", ""), "source_url": meta.get("source_url", ""),
                  "dataset_version": meta.get("dataset_version", ""), "reference_date": meta.get("reference_date", ""),
                  "unit_override": meta.get("unit_override", ""), "used_in_pipeline": meta.get("used_in_pipeline", ""),
                  "notes": meta.get("notes", ""), "sha256": ""}
        if args.hash:
            digest = hashlib.sha256()
            with path.open("rb") as h:
                for block in iter(lambda: h.read(1024 * 1024), b""):
                    digest.update(block)
            record["sha256"] = digest.hexdigest()
        inventory.append(record)
        try:
            audits = []
            if path.suffix.lower() == ".pdf":
                details.append({"relative_path": relative, "stage": stage, "pdf": pdf_info(path, args.pdf_pages)})
            elif path.suffix.lower() == ".csv":
                reader, fmt = csv_batches(path, args.chunk_size)
                audit = None
                for frame in reader:
                    if audit is None:
                        audit = TableAudit(relative, "", stage, list(frame.columns), frame.head(80).values.tolist(), args.duplicate_limit)
                    audit.add(frame)
                if audit is not None:
                    audits.append(audit)
                details.append({"relative_path": relative, "stage": stage, "csv_format": fmt})
            else:
                for name, rows in workbook_rows(path):
                    print(f"  sheet: {name}", flush=True)
                    audit = scan_table(relative, name, stage, rows, args.chunk_size, args.duplicate_limit)
                    if audit is not None:
                        audits.append(audit)
            for audit in audits:
                row = audit.result()
                table_rows.append(row)
                details.append({"relative_path": relative, "stage": stage, "sheet": audit.sheet,
                                "header_row_1based": getattr(audit, "header_row_1based", 1),
                                "header_context": getattr(audit, "header_context", []), "columns": audit.columns})
                for c in audit.columns:
                    columns.append({"stage": stage, "relative_path": relative, "sheet": audit.sheet, "column": c,
                                    "rows": audit.n, "missing_n": audit.missing[c],
                                    "missing_fraction": audit.missing[c] / audit.n if audit.n else ""})
                for code, periods in sorted(audit.by_uf.items()):
                    ufs.append({"stage": stage, "relative_path": relative, "sheet": audit.sheet, "UF": code,
                                "first_period": min(periods), "last_period": max(periods), "periods_n": len(periods),
                                "frequency": frequency(periods), "missing_grid_positions": gap_count(periods)})
                for c, f in audit.features.items():
                    features.append({"relative_path": relative, "feature": c, "table_rows": audit.n,
                                     "nonempty_n": f["n"], "missing_n": audit.n-f["n"], "uf_n": len(f["states"]),
                                     "observed_start": min(f["periods"], default=""), "observed_end": max(f["periods"], default=""),
                                     "unit_hint": UNITS.get(c, "normalized score/index" if "score" in c or "utility" in c else "verify data dictionary")})
        except Exception as exc:
            error = {"stage": stage, "relative_path": relative, "error": f"{type(exc).__name__}: {exc}"}
            errors.append(error)
            print(f"  ERROR: {error['error']}", flush=True)
        # Save bounded structured checkpoints after each input file.
        write_json(out / "audit_progress.json", {"completed_files": i, "total_files": len(jobs), "errors_n": len(errors)})
    environment = {"python": sys.version, "platform": platform.platform(), "processor": platform.processor(),
                   "logical_cpu_count": os.cpu_count(),
                   "scope": "Audit runtime snapshot; confirm it matches the machine and package versions used for the experiment.",
                   "packages": {}}
    for package in ["pandas", "numpy", "openpyxl", "xlrd", "pdfplumber", "pyyaml", "scikit-learn", "scipy", "torch", "pymoo", "matplotlib", "geopandas"]:
        try:
            environment["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            environment["packages"][package] = "not installed"
    runtime = {"audit_started_utc": started, "audit_finished_utc": datetime.now(timezone.utc).isoformat(),
               "elapsed_seconds": round(time.monotonic()-clock, 2), "data_root": str(data), "results_root": str(results),
               "environment": environment, "config_path": str(args.config or ""),
               "supplied_config_parameters": {k: config[k] for k in ["historical_start", "historical_end", "seed", "temporal", "optimization", "phase3", "phase4"] if k in config},
               "config_scope": "Values in the supplied config; command-line overrides and effective past-run settings require the saved run metadata."}
    write_csv(out / "file_inventory.csv", inventory)
    write_csv(out / "table_audit.csv", table_rows)
    write_csv(out / "column_missingness.csv", columns)
    write_csv(out / "processed_features.csv", features)
    write_csv(out / "uf_time_coverage.csv", ufs)
    write_csv(out / "read_errors.csv", errors)
    write_json(out / "audit_details.json", {"runtime": runtime, "files_and_sheets": details, "errors": errors})
    template = out / "acquisition_metadata_template.csv"
    if not template.exists():
        write_csv(template, [{k: row.get(k, "") for k in ["relative_path", "downloaded_at", "source_url", "dataset_version", "reference_date", "unit_override", "used_in_pipeline", "notes"]}
                             for row in inventory if row["stage"] == "raw"])
    # Compact summary: coverage unions are descriptive, not aligned experiment periods.
    sources = []
    for stage, source in sorted({(r["stage"], r["source"]) for r in inventory}):
        files = [r for r in inventory if r["stage"] == stage and r["source"] == source]
        tables = [r for r in table_rows if r["stage"] == stage and r["source"] == source]
        starts = [t["observed_period_start"] for t in tables if t["observed_period_start"]]
        ends = [t["observed_period_end"] for t in tables if t["observed_period_end"]]
        sources.append({"stage": stage, "source": source, "files_n": len(files), "tables_n": len(tables),
                        "observed_union_start": min(starts, default=""), "observed_union_end": max(ends, default=""),
                        "note": "Do not sum raw table counts as independent samples. Use processed per-feature coverage for the experiment."})
    write_csv(out / "source_summary.csv", sources)
    build_report(out, table_rows, features, ufs, inventory, errors, runtime)
    print(f"\nAudit finished in {runtime['elapsed_seconds']:.1f}s. Reading errors: {len(errors)}.")
    print(f"Output: {out}\nSend: experimental_audit_report.txt, processed_features.csv, table_audit.csv")
    if errors:
        print("Some sources were not fully audited. Check read_errors.csv before describing their coverage.")


if __name__ == "__main__":
    main()
