from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

UF_CODES = [
    "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT",
    "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO",
    "RR", "SC", "SP", "SE", "TO",
]

UF_NAMES = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amapá": "AP",
    "amazonas": "AM", "bahia": "BA", "ceara": "CE", "ceará": "CE",
    "distrito federal": "DF", "espirito santo": "ES", "espírito santo": "ES",
    "goias": "GO", "goiás": "GO", "maranhao": "MA", "maranhão": "MA",
    "mato grosso": "MT", "mato grosso do sul": "MS", "minas gerais": "MG",
    "para": "PA", "pará": "PA", "paraiba": "PB", "paraíba": "PB",
    "parana": "PR", "paraná": "PR", "pernambuco": "PE", "piaui": "PI",
    "piauí": "PI", "rio de janeiro": "RJ", "rio grande do norte": "RN",
    "rio grande do sul": "RS", "rondonia": "RO", "rondônia": "RO",
    "roraima": "RR", "santa catarina": "SC", "sao paulo": "SP",
    "são paulo": "SP", "sergipe": "SE", "tocantins": "TO",
}

def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)

def output_root(config: dict[str, Any]) -> Path:
    root = Path(config["output_root"]).expanduser()
    for name in ["processed", "models", "nsga2", "statistics", "tables",
                 "figures", "logs"]:
        (root / name).mkdir(parents=True, exist_ok=True)
    return root

def normalize_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return " ".join(str(value).strip().split())

def normalize_uf(value: Any) -> str | None:
    text = normalize_text(value)
    if not text:
        return None
    upper = text.upper()
    if upper in UF_CODES:
        return upper
    # Normalize accents and punctuation before searching names. Searching the
    # two-letter code first would misclassify ``Paraíba`` as BA because the
    # final letters contain ``ba``.
    key = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
    key = re.sub(r"[^a-z0-9]+", " ", key).strip()
    aliases = {}
    for name, code in UF_NAMES.items():
        normalized_name = unicodedata.normalize("NFKD", name.casefold()).encode("ascii", "ignore").decode("ascii")
        aliases[normalized_name] = code
    if key in aliases:
        return aliases[key]
    # Handle labels such as ``Estado da Paraiba`` or ``Sao Paulo (SP)``.
    for name, code in sorted(aliases.items(), key=lambda item: len(item[0]), reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", key):
            return code
    # Public Brazilian files also use labels such as ``UF: SP`` or ``SP - ...``.
    for code in UF_CODES:
        if re.search(rf"(?<![A-Z]){code}(?![A-Z])", upper):
            return code
    return None

def to_number(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = series.astype("string").str.strip()
    text = text.str.replace("\u00a0", "", regex=False)
    text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")

def read_csv(path: str | Path, **kwargs: Any) -> pd.DataFrame:
    options = {
        "sep": ";",
        "encoding": "utf-8-sig",
        "low_memory": False,
    }
    options.update(kwargs)
    return pd.read_csv(path, **options)

def save_table(frame: pd.DataFrame, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig")
    if target.suffix.lower() == ".csv":
        try:
            frame.to_parquet(target.with_suffix(".parquet"), index=False)
        except Exception:
            pass

def minmax(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    lo, hi = values.min(skipna=True), values.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        result = pd.Series(0.5, index=series.index, dtype=float)
    else:
        result = (values - lo) / (hi - lo)
    if not higher_is_better:
        result = 1.0 - result
    return result.fillna(result.median() if result.notna().any() else 0.5)

def sha256_short(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]

def json_dump(data: Any, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str),
                      encoding="utf-8")

def find_column(frame: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    normalized = {str(column).strip().casefold(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in normalized:
            return normalized[candidate.casefold()]
    return None

def discover_files(config: dict[str, Any]) -> list[dict[str, Any]]:
    root = Path(config["data_root"]).expanduser()
    records = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in {".csv", ".xls", ".xlsx", ".pdf"}:
            records.append({
                "relative_path": str(path.relative_to(root)),
                "size_bytes": path.stat().st_size,
                "sha256_16": sha256_short(path),
            })
    return records

def write_manifest(config: dict[str, Any]) -> None:
    root = output_root(config)
    json_dump(discover_files(config), root / "source_manifest.json")

