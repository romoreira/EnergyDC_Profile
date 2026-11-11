from __future__ import annotations

"""Phase 3: forecast-aware, diversified, multiobjective planning.

This script is intentionally separate from ``validate_nsga2.py``. The earlier
validator remains unchanged and continues to validate the original four-
objective formulation. This phase creates a new result tree under
``<output_root>/phase3`` and addresses the five missing pieces:

1. monthly EPE consumption is used instead of a 14-point annual sequence;
2. an attention-LSTM forecasts the next twelve months and its forecast feeds
   the energy-headroom constraint;
3. every state has a maximum portfolio share and every macro-region receives a
   minimum allocation for geographic redundancy;
4. logistics, demography, forecast energy scale, renewables, connectivity,
   economy, carbon and concentration are explicit objectives;
5. twenty independent NSGA-II seeds are run by default.

The script does not overwrite the original results or ``validate_nsga2.py``.
It writes forecast diagnostics, phase-3 NSGA-II solutions, Pareto fronts,
allocation summaries and clean PDF figures under ``results/phase3``.
"""

import argparse
import copy
import json
import random
import sys
from collections import deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def locate_src() -> Path | None:
    here = Path(__file__).resolve().parent
    candidates = [
        here,
        here / "src",
        here / "energy_dc_profile_pipeline" / "src",
        here.parent / "src",
        here.parent / "energy_dc_profile_pipeline" / "src",
    ]
    for candidate in candidates:
        if (candidate / "common.py").exists():
            return candidate
    return None


_SRC = locate_src()
if _SRC is not None:
    sys.path.insert(0, str(_SRC))
try:
    from common import UF_CODES, load_config, normalize_uf, output_root, save_table, to_number
except ImportError:
    import re
    import unicodedata
    import yaml

    UF_CODES = [
        "AC", "AL", "AP", "AM", "BA", "CE", "DF", "ES", "GO", "MA", "MT",
        "MS", "MG", "PA", "PB", "PR", "PE", "PI", "RJ", "RN", "RS", "RO",
        "RR", "SC", "SP", "SE", "TO",
    ]

    def load_config(path):
        with Path(path).open(encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    def output_root(config):
        root = Path(config["output_root"]).expanduser()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def save_table(frame, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False, encoding="utf-8-sig")

    def to_number(series):
        if pd.api.types.is_numeric_dtype(series):
            return pd.to_numeric(series, errors="coerce")
        text = series.astype("string").str.replace("\u00a0", "", regex=False)
        text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
        return pd.to_numeric(text, errors="coerce")

    def normalize_uf(value):
        if value is None or pd.isna(value):
            return None
        text = str(value).strip().upper()
        return text if text in UF_CODES else None
finally:
    if _SRC is not None:
        try:
            sys.path.remove(str(_SRC))
        except ValueError:
            pass


REGIONS = {
    "AC": "North", "AP": "North", "AM": "North", "PA": "North", "RO": "North", "RR": "North", "TO": "North",
    "AL": "Northeast", "BA": "Northeast", "CE": "Northeast", "MA": "Northeast", "PB": "Northeast",
    "PE": "Northeast", "PI": "Northeast", "RN": "Northeast", "SE": "Northeast",
    "DF": "Central-West", "GO": "Central-West", "MT": "Central-West", "MS": "Central-West",
    "ES": "Southeast", "MG": "Southeast", "RJ": "Southeast", "SP": "Southeast",
    "PR": "South", "RS": "South", "SC": "South",
}
REGION_ORDER = ["North", "Northeast", "Central-West", "Southeast", "South"]


def resolve_config(requested: str) -> Path:
    path = Path(requested).expanduser()
    if path.exists():
        return path
    if requested != "config.yaml":
        raise FileNotFoundError(path)
    here = Path(__file__).resolve().parent
    candidates = [
        Path.cwd() / "config.yaml",
        here / "config.yaml",
        here / "energy_dc_profile_pipeline" / "config.yaml",
        here.parent / "config.yaml",
        here.parent / "energy_dc_profile_pipeline" / "config.yaml",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"config.yaml não encontrado. Tentativas: {candidates}")


def find_col(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {str(col).strip().casefold(): col for col in frame.columns}
    for candidate in candidates:
        if candidate.casefold() in normalized:
            return normalized[candidate.casefold()]
    for col in frame.columns:
        text = str(col).casefold()
        if any(candidate.casefold() in text for candidate in candidates):
            return col
    return None


def parse_month(value) -> pd.Period | pd.NaT:
    if pd.isna(value):
        return pd.NaT
    if isinstance(value, (pd.Timestamp,)):
        return pd.Period(value, freq="M")
    if hasattr(value, "to_pydatetime"):
        try:
            return pd.Period(value.to_pydatetime(), freq="M")
        except Exception:
            pass
    if isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
        numeric_value = float(value)
        # Excel serial dates occasionally survive workbook import as numbers.
        if 20000 <= numeric_value <= 60000:
            serial_date = pd.to_datetime(numeric_value, unit="D", origin="1899-12-30", errors="coerce")
            if pd.notna(serial_date):
                return pd.Period(serial_date, freq="M")
    text = str(value).strip()
    # EPE files have appeared with YYYYMMDD, YYYYMM, MM/YYYY and regular
    # timestamp strings. Handle unambiguous numeric forms first; this avoids
    # pandas' dayfirst warning and prevents 202401 from being misread.
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 8 and 1900 <= int(digits[:4]) <= 2100:
        candidate = digits[:6]
        try:
            return pd.Period(f"{candidate[:4]}-{candidate[4:6]}", freq="M")
        except Exception:
            return pd.NaT
    if len(digits) == 6 and 1900 <= int(digits[:4]) <= 2100:
        candidate = digits
        try:
            return pd.Period(f"{candidate[:4]}-{candidate[4:6]}", freq="M")
        except Exception:
            return pd.NaT
    direct = pd.to_datetime(text, dayfirst=True, errors="coerce")
    if pd.notna(direct):
        return pd.Period(direct, freq="M")
    return pd.NaT


def read_monthly_epe(data_root: Path) -> pd.DataFrame:
    path = data_root / "EPE" / "Dados_abertos_Consumo_Mensal.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"Arquivo mensal da EPE não encontrado: {path}")
    try:
        frame = pd.read_excel(path, sheet_name="CONSUMO E NUMCONS SAM UF")
    except Exception:
        frame = pd.read_excel(path)
    uf_col = find_col(frame, ["UF", "sigla uf", "estado"])
    # Prefer a true date/competence column. A standalone ``Mês`` column must
    # not be mistaken for a complete date because the year is then lost.
    date_col = find_col(
        frame,
        ["data", "competência", "competencia", "ano-mês", "ano_mes", "periodo", "período", "mês/ano", "mes/ano"],
    )
    consumption_col = find_col(frame, ["consumo"])
    if not uf_col or not consumption_col:
        raise ValueError(f"Colunas mensais não identificadas. Colunas: {list(frame.columns)}")
    work = pd.DataFrame({
        "UF": frame[uf_col].map(normalize_uf),
        "consumption_mwh": to_number(frame[consumption_col]),
    })
    if date_col:
        work["period"] = frame[date_col].map(parse_month)
    else:
        year_col = find_col(frame, ["ano", "year"])
        month_col = find_col(frame, ["mês", "mes", "month"])
        if not year_col or not month_col:
            raise ValueError("A planilha não possui Data nem pares Ano/Mês")
        work["period"] = [
            pd.Period(f"{int(year)}-{int(month):02d}", freq="M") if pd.notna(year) and pd.notna(month) else pd.NaT
            for year, month in zip(pd.to_numeric(frame[year_col], errors="coerce"), pd.to_numeric(frame[month_col], errors="coerce"))
        ]
    work = work.dropna(subset=["UF", "period", "consumption_mwh"])
    work = work[work["UF"].isin(UF_CODES)]
    result = work.groupby(["UF", "period"], as_index=False)["consumption_mwh"].sum()
    return result.sort_values(["UF", "period"]).reset_index(drop=True)


def feature_block(values: np.ndarray, periods: list[pd.Period]) -> np.ndarray:
    month = np.asarray([p.month for p in periods], dtype=float)
    return np.column_stack([
        values.astype(float),
        np.sin(2 * np.pi * month / 12.0),
        np.cos(2 * np.pi * month / 12.0),
    ])


def monthly_samples(monthly: pd.DataFrame, window: int = 12) -> list[dict]:
    samples: list[dict] = []
    for uf, group in monthly.groupby("UF"):
        group = group.sort_values("period").reset_index(drop=True)
        periods = group["period"].tolist()
        values = group["consumption_mwh"].to_numpy(float)
        ordinals = np.asarray([p.year * 12 + p.month for p in periods], dtype=int)
        for target_index in range(window, len(group)):
            block_ord = ordinals[target_index - window:target_index + 1]
            if not np.all(np.diff(block_ord) == 1):
                continue
            block_periods = periods[target_index - window:target_index]
            samples.append({
                "UF": uf,
                "origin_period": periods[target_index - 1],
                "target_period": periods[target_index],
                "X": feature_block(values[target_index - window:target_index], block_periods),
                "y": float(values[target_index]),
                "seasonal_y": float(values[target_index - 12]) if target_index >= 12 else float(values[target_index - 1]),
            })
    return samples


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-9)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denom) * 100.0)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "sMAPE_percent": smape(y_true, y_pred),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan,
    }


def train_attention_lstm(samples: list[dict], cutoff: pd.Period, window: int, hidden: int, epochs: int, patience: int, seed: int):
    try:
        import torch
        from torch import nn
    except Exception:
        return None
    train = sorted([s for s in samples if s["target_period"] <= cutoff], key=lambda s: s["target_period"])
    if len(train) < 40:
        return None
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    split = max(24, int(len(train) * 0.8))
    fit = train[:split]
    valid = train[split:] if split < len(train) else train[-max(12, len(train) // 5):]
    x_fit_raw = np.stack([s["X"] for s in fit]).astype(float)
    # Consumption has a large scale gap between states. Training in log-MWh
    # prevents São Paulo from dominating the global model while preserving the
    # original unit after the inverse transform in ``predict_lstm``.
    x_fit_raw[:, :, 0] = np.log1p(np.maximum(x_fit_raw[:, :, 0], 0.0))
    y_fit_raw = np.log1p(np.asarray([s["y"] for s in fit], dtype=float).reshape(-1, 1))
    x_valid_raw = np.stack([s["X"] for s in valid]).astype(float)
    x_valid_raw[:, :, 0] = np.log1p(np.maximum(x_valid_raw[:, :, 0], 0.0))
    y_valid_raw = np.log1p(np.asarray([s["y"] for s in valid], dtype=float).reshape(-1, 1))
    x_mean = x_fit_raw.mean(axis=(0, 1), keepdims=True)
    x_std = x_fit_raw.std(axis=(0, 1), keepdims=True)
    x_std[x_std < 1e-9] = 1.0
    y_mean = y_fit_raw.mean(axis=0, keepdims=True)
    y_std = y_fit_raw.std(axis=0, keepdims=True)
    y_std[y_std < 1e-9] = 1.0
    x_fit = torch.tensor((x_fit_raw - x_mean) / x_std, dtype=torch.float32)
    y_fit = torch.tensor((y_fit_raw - y_mean) / y_std, dtype=torch.float32)
    x_valid = torch.tensor((x_valid_raw - x_mean) / x_std, dtype=torch.float32)
    y_valid = torch.tensor((y_valid_raw - y_mean) / y_std, dtype=torch.float32)

    class AttentionLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=3, hidden_size=hidden, batch_first=True)
            self.score = nn.Linear(hidden, 1)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, x):
            hidden_states, _ = self.lstm(x)
            weights = torch.softmax(self.score(hidden_states).squeeze(-1), dim=1).unsqueeze(-1)
            return self.head((hidden_states * weights).sum(dim=1))

    model = AttentionLSTM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    stale = 0
    history = []
    for epoch in range(1, min(int(epochs), 200) + 1):
        model.train()
        optimizer.zero_grad()
        loss = loss_fn(model(x_fit), y_fit)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_valid), y_valid).item())
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "validation_loss": val_loss})
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return {
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "history": history,
    }


def predict_lstm(bundle: dict, samples: list[dict]) -> np.ndarray:
    import torch

    x_raw = np.stack([s["X"] for s in samples]).astype(float)
    x_raw[:, :, 0] = np.log1p(np.maximum(x_raw[:, :, 0], 0.0))
    x_norm = (x_raw - bundle["x_mean"]) / bundle["x_std"]
    with torch.no_grad():
        pred_norm = bundle["model"](torch.tensor(x_norm, dtype=torch.float32)).numpy().ravel()
    prediction_log = pred_norm * float(bundle["y_std"].ravel()[0]) + float(bundle["y_mean"].ravel()[0])
    return np.maximum(np.expm1(prediction_log), 0.0)


def forecast_next_year(monthly: pd.DataFrame, bundle: dict | None, window: int = 12) -> pd.DataFrame:
    rows = []
    for uf, group in monthly.groupby("UF"):
        group = group.sort_values("period")
        periods = group["period"].tolist()
        observed = group["consumption_mwh"].to_numpy(float)
        if len(observed) < window:
            continue
        last_period = periods[-1]
        history_values = deque(observed[-window:].tolist(), maxlen=window)
        history_periods = deque(periods[-window:], maxlen=window)
        seasonal_values = observed[-window:].copy()
        for step in range(1, 13):
            target_period = last_period + step
            seasonal_pred = float(seasonal_values[(step - 1) % window])
            if bundle is not None:
                block = feature_block(np.asarray(history_values, dtype=float), list(history_periods))
                pred = predict_lstm(bundle, [{"X": block}])[0]
                model_name = "attention_lstm"
            else:
                pred = seasonal_pred
                model_name = "seasonal_persistence"
            pred = float(max(pred, 0.0))
            rows.append({"UF": uf, "forecast_period": str(target_period), "model": model_name, "forecast_mwh": pred})
            history_values.append(pred)
            history_periods.append(target_period)
    return pd.DataFrame(rows)


def monthly_forecast_stage(monthly: pd.DataFrame, phase_root: Path, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    window = int(cfg.get("monthly_window", 12))
    samples = monthly_samples(monthly, window=window)
    if not samples:
        diagnostic = (
            monthly.groupby("UF", as_index=False)
            .agg(
                n_rows=("period", "size"),
                first_period=("period", "min"),
                last_period=("period", "max"),
                n_distinct_periods=("period", "nunique"),
            )
        )
        save_table(diagnostic, phase_root / "processed" / "epe_monthly_diagnostic.csv")
        raise RuntimeError(
            "Não foi possível criar sequências mensais contínuas para o LSTM. "
            "O diagnóstico foi salvo em phase3/processed/epe_monthly_diagnostic.csv. "
            "Verifique se o arquivo mensal contém Data/Ano-Mês e UF reconhecidos."
        )
    periods = sorted({s["target_period"] for s in samples})
    test_periods = periods[-min(12, len(periods)):]
    first_test = test_periods[0]
    train = [s for s in samples if s["target_period"] < first_test]
    test = [s for s in samples if s["target_period"] in test_periods]
    bundle = train_attention_lstm(
        samples,
        cutoff=first_test - 1,
        window=window,
        hidden=int(cfg.get("lstm_hidden", 32)),
        epochs=int(cfg.get("lstm_epochs", 120)),
        patience=int(cfg.get("lstm_patience", 15)),
        seed=int(cfg.get("seed", 42)),
    )
    if bundle is None:
        raise RuntimeError(
            "A fase 3 exige o Attention-LSTM. Instale torch no ambiente e confirme "
            "que a série mensal contém pelo menos 40 sequências contínuas."
        )
    metric_rows = []
    lstm_pred = predict_lstm(bundle, test)
    seasonal_pred = np.asarray([s["seasonal_y"] for s in test], dtype=float)
    y_test = np.asarray([s["y"] for s in test], dtype=float)
    metric_rows.append({"model": "seasonal_persistence", "split": "rolling_holdout", **regression_metrics(y_test, seasonal_pred)})
    metric_rows.append({"model": "attention_lstm", "split": "rolling_holdout", **regression_metrics(y_test, lstm_pred)})
    predictions = pd.DataFrame([
        {"UF": s["UF"], "target_period": str(s["target_period"]), "y_true": s["y"], "y_pred": float(pred), "model": "attention_lstm"}
        for s, pred in zip(test, lstm_pred)
    ] + [
        {"UF": s["UF"], "target_period": str(s["target_period"]), "y_true": s["y"], "y_pred": float(pred), "model": "seasonal_persistence"}
        for s, pred in zip(test, seasonal_pred)
    ])
    history = pd.DataFrame(bundle["history"])
    if not history.empty:
        save_table(history, phase_root / "models" / "monthly_lstm_training_history.csv")
    save_table(predictions, phase_root / "models" / "monthly_forecast_predictions.csv")
    save_table(pd.DataFrame(metric_rows), phase_root / "models" / "monthly_forecast_metrics.csv")
    future = forecast_next_year(monthly, bundle, window=window)
    if future.empty:
        raise RuntimeError("Não foi possível gerar a previsão dos próximos doze meses")
    save_table(future, phase_root / "models" / "monthly_future_forecasts.csv")
    annual = future.groupby(["UF", "model"], as_index=False)["forecast_mwh"].sum().rename(columns={"forecast_mwh": "forecast_energy_mwh"})
    preferred = annual[annual["model"].eq("attention_lstm")].copy()
    return preferred[["UF", "forecast_energy_mwh"]], pd.DataFrame(metric_rows)


def minmax(values: pd.Series, higher: bool = True) -> pd.Series:
    values = pd.to_numeric(values, errors="coerce")
    lo, hi = values.min(skipna=True), values.max(skipna=True)
    if pd.isna(lo) or pd.isna(hi) or hi == lo:
        result = pd.Series(0.5, index=values.index, dtype=float)
    else:
        result = (values - lo) / (hi - lo)
    if not higher:
        result = 1.0 - result
    return result.fillna(0.5)


def load_phase3_profile(root: Path, forecast: pd.DataFrame) -> pd.DataFrame:
    profile_path = root / "processed" / "state_current_profile.csv"
    profile = pd.read_csv(profile_path)
    profile["UF"] = profile["UF"].map(normalize_uf)
    profile = profile.set_index("UF").reindex(UF_CODES).reset_index()
    numeric = [
        "gdp_current_brl", "broadband_value", "renewable_capacity_mw", "energy_consumption_mwh",
        "emissions_co2e_ar5_total", "population", "road_paved_km_proxy",
    ]
    for col in numeric:
        if col not in profile.columns:
            profile[col] = np.nan
        profile[col] = pd.to_numeric(profile[col], errors="coerce")
    profile["energy_mwh"] = profile["energy_consumption_mwh"].fillna(profile["energy_consumption_mwh"].median())
    profile = profile.merge(forecast, on="UF", how="left")
    profile["forecast_energy_mwh"] = profile["forecast_energy_mwh"].fillna(profile["energy_mwh"])
    profile["forecast_growth_ratio"] = profile["forecast_energy_mwh"] / profile["energy_mwh"].replace(0, np.nan)
    profile["gdp_score"] = minmax(profile["gdp_current_brl"], True)
    profile["connectivity_score"] = minmax(profile["broadband_value"], True)
    profile["renewable_score"] = minmax(profile["renewable_capacity_mw"], True)
    profile["demographic_score"] = minmax(profile["population"], True)
    profile["logistics_score"] = minmax(profile["road_paved_km_proxy"], True)
    profile["energy_scale_score"] = minmax(profile["forecast_energy_mwh"], True)
    profile["carbon_intensity"] = (
        profile["emissions_co2e_ar5_total"] / profile["energy_mwh"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)
    profile["carbon_utility"] = minmax(profile["carbon_intensity"], False)
    for col in ["gdp_score", "connectivity_score", "renewable_score", "demographic_score", "logistics_score", "energy_scale_score", "carbon_utility"]:
        profile[col] = profile[col].fillna(0.5)
    profile["region"] = profile["UF"].map(REGIONS)
    return profile


def repair_allocation(weights: np.ndarray, target: float, caps: np.ndarray, regions: np.ndarray, min_region_share: float, max_state_share: float) -> np.ndarray:
    upper = np.minimum(caps, max_state_share * target)
    allocation = np.zeros(len(weights), dtype=float)
    remaining = float(target)
    # Satisfy regional redundancy first, distributing within each region by
    # positive random/score weights and respecting each state upper bound.
    for region in REGION_ORDER:
        indices = np.flatnonzero(regions == region)
        if not len(indices):
            continue
        quota = min(min_region_share * target, float(upper[indices].sum()))
        local_weights = np.maximum(weights[indices], 1e-9)
        local = quota * local_weights / local_weights.sum()
        local = np.minimum(local, upper[indices])
        allocation[indices] += local
        remaining -= float(local.sum())
    if remaining < -1e-8:
        remaining = 0.0
    for _ in range(len(weights) + 3):
        active = allocation < upper - 1e-8
        if remaining <= 1e-8 or not active.any():
            break
        local_weights = np.maximum(weights[active], 1e-9)
        add = remaining * local_weights / local_weights.sum()
        indices = np.flatnonzero(active)
        add = np.minimum(add, upper[indices] - allocation[indices])
        allocation[indices] += add
        used = float(add.sum())
        if used <= 1e-10:
            break
        remaining -= used
    return allocation


def phase3_objectives(profile: pd.DataFrame, x: np.ndarray, target: float) -> np.ndarray:
    share = x / max(target, 1e-9)
    return np.asarray([
        -float(np.dot(share, profile["gdp_score"])),
        -float(np.dot(share, profile["connectivity_score"])),
        -float(np.dot(share, profile["renewable_score"])),
        -float(np.dot(share, profile["demographic_score"])),
        -float(np.dot(share, profile["logistics_score"])),
        -float(np.dot(share, profile["energy_scale_score"])),
        -float(np.dot(share, profile["carbon_utility"])),
        float(np.sum(share ** 2)),
    ])


def phase3_index(profile: pd.DataFrame, x: np.ndarray, target: float) -> float:
    """Equal-weight reporting index fixed before comparing methods.

    The index is not an optimization objective. It is a transparent summary of
    the eight reported utilities: seven readiness dimensions plus a
    diversification utility (1-HHI). The optimizer still returns the full
    Pareto set, so this scalar cannot replace the multiobjective analysis.
    """
    share = np.asarray(x, dtype=float) / max(float(target), 1e-9)
    utilities = [
        float(np.dot(share, profile["gdp_score"])),
        float(np.dot(share, profile["connectivity_score"])),
        float(np.dot(share, profile["renewable_score"])),
        float(np.dot(share, profile["demographic_score"])),
        float(np.dot(share, profile["logistics_score"])),
        float(np.dot(share, profile["energy_scale_score"])),
        float(np.dot(share, profile["carbon_utility"])),
        float(1.0 - np.sum(share ** 2)),
    ]
    return float(np.mean(utilities))


def run_phase3_one(profile: pd.DataFrame, total: float, pue: float, utilization: float, beta: float, seed: int, cfg: dict) -> pd.DataFrame:
    n = len(profile)
    annual_factor = 8760.0 * pue * utilization
    caps = beta * profile["forecast_energy_mwh"].to_numpy(float) / annual_factor
    regions = profile["region"].to_numpy(object)
    max_state_share = float(cfg.get("max_state_share", 0.30))
    min_region_share = float(cfg.get("min_region_share", 0.05))
    max_feasible = float(caps.sum())
    if max_feasible < total:
        raise ValueError(f"{total} MW é inviável: capacidade agregada forecast-aware={max_feasible:.3f} MW")
    upper = np.minimum(caps, max_state_share * total)
    if upper.sum() < total:
        raise ValueError(f"Limite máximo por estado inviabiliza {total} MW: soma dos limites={upper.sum():.3f} MW")
    region_caps = {region: float(upper[regions == region].sum()) for region in REGION_ORDER}
    if min(region_caps.values()) + 1e-8 < min_region_share * total:
        raise ValueError(
            f"Mínimo regional de {min_region_share:.3f} é inviável para {total:.0f} MW; "
            f"capacidades regionais={region_caps}. Reduza phase3.min_region_share."
        )
    effective_min_region_share = min_region_share
    objectives = 8
    try:
        from pymoo.algorithms.moo.nsga2 import NSGA2
        from pymoo.core.problem import ElementwiseProblem
        from pymoo.optimize import minimize

        class Problem(ElementwiseProblem):
            def __init__(self):
                super().__init__(
                    n_var=n,
                    n_obj=objectives,
                    n_ieq_constr=1 + len(REGION_ORDER),
                    xl=np.zeros(n),
                    xu=upper,
                )

            def _evaluate(self, x, out, *args, **kwargs):
                out["F"] = phase3_objectives(profile, np.asarray(x, dtype=float), total)
                region_loads = np.asarray([np.sum(x[regions == region]) for region in REGION_ORDER])
                out["G"] = np.concatenate([
                    [abs(float(np.sum(x)) - total) / max(total, 1.0) - 1e-5],
                    effective_min_region_share * total - region_loads,
                ])

        result = minimize(
            Problem(),
            NSGA2(pop_size=int(cfg.get("population_size", 120))),
            seed=int(seed),
            termination=("n_gen", int(cfg.get("generations", 160))),
            verbose=False,
        )
        if result.X is None or result.F is None:
            raise RuntimeError("pymoo retornou uma população vazia")
        X = np.atleast_2d(np.asarray(result.X, dtype=float))
        F = np.atleast_2d(np.asarray(result.F, dtype=float))
        method = "pymoo_nsga2_phase3"
    except Exception as exc:
        rng = np.random.default_rng(seed)
        X = np.vstack([
            repair_allocation(rng.random(n), total, caps, regions, effective_min_region_share, max_state_share)
            for _ in range(max(100, int(cfg.get("population_size", 120))))
        ])
        F = np.vstack([phase3_objectives(profile, row, total) for row in X])
        method = f"fallback:{type(exc).__name__}"
    rows = []
    alloc_cols = [f"alloc_{uf}_mw" for uf in profile["UF"]]
    for index, allocation in enumerate(X):
        row = {
            "scenario_mw": total,
            "seed": seed,
            "solution_id": index,
            "method": method,
            "pue": pue,
            "utilization": utilization,
            "beta": beta,
            "max_state_share": max_state_share,
            "min_region_share": effective_min_region_share,
            "constraint_status": "feasible_forecast_headroom_and_regional_redundancy",
        }
        row.update(dict(zip(alloc_cols, allocation.astype(float))))
        for j, name in enumerate(["economic", "connectivity", "renewable", "demographic", "logistics", "energy_scale", "carbon", "concentration_hhi"]):
            row[f"objective_{name}"] = float(F[index, j]) if index < len(F) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def run_phase3_baselines(
    profile: pd.DataFrame,
    total: float,
    pue: float,
    utilization: float,
    beta: float,
    cfg: dict,
) -> pd.DataFrame:
    """Construct transparent constrained baselines for the same phase-3 problem."""
    annual_factor = 8760.0 * pue * utilization
    caps = beta * profile["forecast_energy_mwh"].to_numpy(float) / annual_factor
    regions = profile["region"].to_numpy(object)
    max_state_share = float(cfg.get("max_state_share", 0.30))
    min_region_share = float(cfg.get("min_region_share", 0.05))
    upper = np.minimum(caps, max_state_share * total)
    if upper.sum() < total:
        raise ValueError(f"Baseline {total} MW é inviável sob os limites da fase 3")
    region_caps = {region: float(upper[regions == region].sum()) for region in REGION_ORDER}
    if min(region_caps.values()) + 1e-8 < min_region_share * total:
        raise ValueError(
            f"Mínimo regional de {min_region_share:.3f} é inviável para o baseline de {total:.0f} MW"
        )
    effective_min_region_share = min_region_share
    weights = {
        "equal": np.ones(len(profile)),
        "economic": profile["gdp_score"].to_numpy(float),
        "connectivity": profile["connectivity_score"].to_numpy(float),
        "renewable": profile["renewable_score"].to_numpy(float),
        "demographic": profile["demographic_score"].to_numpy(float),
        "logistics": profile["logistics_score"].to_numpy(float),
        "energy_scale": profile["energy_scale_score"].to_numpy(float),
        "carbon": profile["carbon_utility"].to_numpy(float),
    }
    rows = []
    for name, weight in weights.items():
        allocation = repair_allocation(
            weight, total, caps, regions, effective_min_region_share, max_state_share
        )
        row = {
            "scenario_mw": total,
            "method": name,
            "pue": pue,
            "utilization": utilization,
            "beta": beta,
            "max_state_share": max_state_share,
            "min_region_share": effective_min_region_share,
            "constraint_status": "feasible_forecast_headroom_and_regional_redundancy",
            "fixed_index": phase3_index(profile, allocation, total),
        }
        row.update({f"alloc_{uf}_mw": float(value) for uf, value in zip(profile["UF"], allocation)})
        rows.append(row)
    return pd.DataFrame(rows)


def pareto_mask(values: np.ndarray) -> np.ndarray:
    keep = np.ones(len(values), dtype=bool)
    for i in range(len(values)):
        if not keep[i]:
            continue
        dominated = np.all(values <= values[i] + 1e-12, axis=1) & np.any(values < values[i] - 1e-12, axis=1)
        dominated[i] = False
        if dominated.any():
            keep[i] = False
    return keep


def configure_plot(font_size: int) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": font_size,
        "axes.labelsize": font_size, "axes.titlesize": font_size + 1,
        "xtick.labelsize": font_size - 1, "ytick.labelsize": font_size - 1,
        "legend.fontsize": max(font_size - 3, 9),
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "0.85", "grid.linewidth": 0.6,
        "figure.dpi": 300, "savefig.dpi": 300,
    })


def phase3_figures(
    solutions: pd.DataFrame,
    baselines: pd.DataFrame,
    metrics: pd.DataFrame,
    phase_root: Path,
    font_size: int,
) -> None:
    configure_plot(font_size)
    figures = phase_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    if not metrics.empty:
        fig, ax = plt.subplots(figsize=(9, 6))
        q = metrics.set_index("model")["RMSE"].sort_values()
        display_names = {
            "seasonal_persistence": "Seasonal persistence",
            "attention_lstm": "Attention LSTM",
        }
        ax.bar(
            np.arange(len(q)),
            q.values,
            color=["white", "0.25"],
            edgecolor="black",
            hatch=["///", ""],
        )
        ax.set_xticks(np.arange(len(q)), [display_names.get(name, str(name)) for name in q.index])
        ax.set_ylabel("RMSE (MWh)")
        ax.set_title("Monthly forecast validation")
        ax.tick_params(axis="x", rotation=20)
        fig.tight_layout()
        fig.savefig(figures / "fig_phase3_monthly_forecast_validation.pdf", bbox_inches="tight")
        plt.close(fig)

    if not solutions.empty and "fixed_index" in solutions:
        scenario_order = sorted(solutions["scenario_mw"].unique())
        fig, ax = plt.subplots(figsize=(11, 6))
        methods = ["equal", "economic", "connectivity", "renewable", "demographic", "logistics", "energy_scale", "carbon", "NSGA-II"]
        labels = ["Equal", "Economic", "Connectivity", "Renewable", "Demographic", "Logistics", "Energy scale", "Carbon", "NSGA-II"]
        width = 0.085
        x = np.arange(len(scenario_order))
        baseline_hatches = ["", "///", r"\\\\", "xxx", "...", "---", "++", "oo"]
        for j, (method, label) in enumerate(zip(methods, labels)):
            values = []
            for scenario in scenario_order:
                if method == "NSGA-II":
                    values.append(float(solutions.loc[solutions["scenario_mw"].eq(scenario), "fixed_index"].max()))
                else:
                    subset = baselines[(baselines["scenario_mw"].eq(scenario)) & baselines["method"].eq(method)]
                    values.append(float(subset["fixed_index"].iloc[0]) if not subset.empty else np.nan)
            offset = (j - (len(methods) - 1) / 2) * width
            face = "0.18" if method == "NSGA-II" else "white"
            hatch = "" if method == "NSGA-II" else baseline_hatches[j]
            ax.bar(x + offset, values, width=width, color=face, edgecolor="black", hatch=hatch, label=label)
        ax.set_xticks(x, [f"{s:.0f} MW" for s in scenario_order])
        ax.set_ylim(0, 1)
        ax.set_xlabel("Capacity scenario")
        ax.set_ylabel("Eight-component planning index")
        ax.set_title("Forecast-aware NSGA-II versus constrained baselines")
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        fig.savefig(figures / "fig_phase3_index_comparison.pdf", bbox_inches="tight")
        plt.close(fig)

        seed_summary = (
            solutions.groupby(["scenario_mw", "seed"], as_index=False)["fixed_index"]
            .max()
            .sort_values(["scenario_mw", "seed"])
        )
        fig, axes = plt.subplots(1, len(scenario_order), figsize=(5.0 * len(scenario_order), 5), squeeze=False)
        axes = axes[0]
        for ax, scenario in zip(axes, scenario_order):
            subset = seed_summary[seed_summary["scenario_mw"].eq(scenario)]
            ax.plot(subset["seed"], subset["fixed_index"], "o-", color="black", linewidth=1.2)
            ax.set_title(f"{scenario:.0f} MW")
            ax.set_xlabel("Seed")
            ax.set_ylabel("Best fixed index")
            ax.set_ylim(0, 1)
        fig.suptitle("Forecast-aware NSGA-II stability across 20 seeds", y=1.02)
        fig.tight_layout()
        fig.savefig(figures / "fig_phase3_seed_stability.pdf", bbox_inches="tight")
        plt.close(fig)

    if solutions.empty:
        return
    front_parts = []
    objective_cols = [c for c in solutions.columns if c.startswith("objective_")]
    for scenario, group in solutions.groupby("scenario_mw"):
        mask = pareto_mask(group[objective_cols].to_numpy(float))
        part = group.loc[mask].copy()
        part["scenario_pareto"] = scenario
        front_parts.append(part)
    front = pd.concat(front_parts, ignore_index=True) if front_parts else pd.DataFrame()
    scenarios = sorted(solutions["scenario_mw"].unique())
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.5 * len(scenarios), 6), squeeze=False)
    axes = axes[0]
    for ax, scenario in zip(axes, scenarios):
        q = solutions[solutions["scenario_mw"].eq(scenario)]
        f = front[front["scenario_mw"].eq(scenario)]
        ax.scatter(q["objective_concentration_hhi"], q["objective_carbon"], s=12, facecolors="none", edgecolors="0.55", label="Candidates")
        ax.scatter(f["objective_concentration_hhi"], f["objective_carbon"], s=28, color="black", label="Pareto front")
        ax.set_title(f"{scenario:.0f} MW")
        ax.set_xlabel("Concentration HHI (lower is better)")
        ax.set_ylabel("Carbon objective (lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    fig.savefig(figures / "fig_phase3_pareto_concentration_carbon.pdf", bbox_inches="tight")
    plt.close(fig)

    alloc_cols = [c for c in solutions.columns if c.startswith("alloc_") and c.endswith("_mw")]
    mean = solutions.groupby("scenario_mw")[alloc_cols].mean()
    heat = mean.div(mean.index.to_numpy(), axis=0).T
    fig, ax = plt.subplots(figsize=(8, 11))
    image = ax.imshow(heat.to_numpy(), cmap="Greys", aspect="auto")
    ax.set_xticks(np.arange(len(heat.columns)), [f"{x:.0f} MW" for x in heat.columns])
    ax.set_yticks(np.arange(len(heat.index)), [c.replace("alloc_", "").replace("_mw", "") for c in heat.index])
    ax.set_xlabel("Capacity scenario")
    ax.set_ylabel("State (UF)")
    ax.set_title("Forecast-aware NSGA-II mean allocation share")
    fig.colorbar(image, ax=ax, label="Mean allocation share")
    fig.tight_layout()
    fig.savefig(figures / "fig_phase3_allocation_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--seeds", type=int, default=20, help="Number of independent NSGA-II seeds")
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true", help="Use a short optimization for a pipeline smoke test")
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="Regenerate phase-3 PDFs from existing CSV outputs without retraining or rerunning NSGA-II",
    )
    args = parser.parse_args()

    config_path = resolve_config(args.config)
    config = load_config(config_path)
    root = output_root(config)
    phase_root = root / "phase3"
    for folder in ["processed", "models", "nsga2", "figures"]:
        (phase_root / folder).mkdir(parents=True, exist_ok=True)
    if args.figures_only:
        solutions_path = phase_root / "nsga2" / "nsga2_solutions.csv"
        baselines_path = phase_root / "nsga2" / "constrained_baselines.csv"
        metrics_path = phase_root / "models" / "monthly_forecast_metrics.csv"
        missing = [str(path) for path in [solutions_path, baselines_path, metrics_path] if not path.exists()]
        if missing:
            raise FileNotFoundError(f"Arquivos necessários para --figures-only ausentes: {missing}")
        solutions = pd.read_csv(solutions_path)
        baselines = pd.read_csv(baselines_path)
        metrics = pd.read_csv(metrics_path)
        phase3_figures(
            solutions,
            baselines,
            metrics,
            phase_root,
            int(config.get("plot", {}).get("font_size", 16)),
        )
        print(f"[phase3] PDFs regenerated under {phase_root / 'figures'}")
        return
    phase_cfg = dict(config.get("phase3", {}))
    phase_cfg.setdefault("monthly_window", 12)
    phase_cfg.setdefault("lstm_hidden", 32)
    phase_cfg.setdefault("lstm_epochs", 120)
    phase_cfg.setdefault("lstm_patience", 15)
    phase_cfg.setdefault("population_size", 120 if not args.smoke else 40)
    phase_cfg.setdefault("generations", 180 if not args.smoke else 20)
    phase_cfg.setdefault("max_state_share", 0.30)
    phase_cfg.setdefault("min_region_share", 0.05)
    phase_cfg["seed"] = int(config.get("seed", 42))

    data_root = Path(config["data_root"]).expanduser()
    monthly = read_monthly_epe(data_root)
    save_table(monthly, phase_root / "processed" / "epe_monthly_consumption.csv")
    forecast, forecast_metrics = monthly_forecast_stage(monthly, phase_root, phase_cfg)
    profile = load_phase3_profile(root, forecast)
    save_table(profile, phase_root / "processed" / "phase3_profile.csv")

    scenarios = [float(value) for value in phase_cfg.get("scenarios_mw", config["optimization"]["scenarios_mw"])]
    pue = float(phase_cfg.get("base_pue", config["optimization"]["base_pue"]))
    utilization = float(phase_cfg.get("base_utilization", config["optimization"]["base_utilization"]))
    beta = float(phase_cfg.get("base_beta", config["optimization"]["base_beta"]))
    seeds = list(range(int(args.start_seed), int(args.start_seed) + int(args.seeds)))
    solutions = []
    baseline_parts = []
    for scenario in scenarios:
        baseline_parts.append(
            run_phase3_baselines(profile, scenario, pue, utilization, beta, phase_cfg)
        )
        for seed in seeds:
            print(f"[phase3] scenario={scenario:.0f} MW seed={seed}", flush=True)
            solutions.append(run_phase3_one(profile, scenario, pue, utilization, beta, seed, phase_cfg))
    all_solutions = pd.concat(solutions, ignore_index=True)
    alloc_cols = [c for c in all_solutions.columns if c.startswith("alloc_") and c.endswith("_mw")]
    all_solutions["fixed_index"] = [
        phase3_index(
            profile,
            row[alloc_cols].to_numpy(float),
            float(row["scenario_mw"]),
        )
        for _, row in all_solutions.iterrows()
    ]
    baselines = pd.concat(baseline_parts, ignore_index=True)
    save_table(all_solutions, phase_root / "nsga2" / "nsga2_solutions.csv")
    save_table(baselines, phase_root / "nsga2" / "constrained_baselines.csv")

    seed_summary = (
        all_solutions.groupby(["scenario_mw", "seed"], as_index=False)
        .agg(
            best_fixed_index=("fixed_index", "max"),
            mean_fixed_index=("fixed_index", "mean"),
            n_solutions=("fixed_index", "size"),
        )
    )
    seed_summary["best_minus_seed_mean"] = seed_summary["best_fixed_index"] - seed_summary["mean_fixed_index"]
    save_table(seed_summary, phase_root / "nsga2" / "seed_stability.csv")

    comparison_rows = []
    for scenario in scenarios:
        nsga = seed_summary[seed_summary["scenario_mw"].eq(scenario)]
        base = baselines[baselines["scenario_mw"].eq(scenario)]
        for _, baseline in base.iterrows():
            comparison_rows.append({
                "scenario_mw": scenario,
                "baseline": baseline["method"],
                "baseline_index": float(baseline["fixed_index"]),
                "nsga_best_seed_mean": float(nsga["best_fixed_index"].mean()),
                "nsga_best_seed_median": float(nsga["best_fixed_index"].median()),
                "nsga_minus_baseline_mean": float(nsga["best_fixed_index"].mean() - baseline["fixed_index"]),
                "positive_seed_fraction": float((nsga["best_fixed_index"] > baseline["fixed_index"]).mean()),
                "n_seeds": int(len(nsga)),
            })
    save_table(pd.DataFrame(comparison_rows), phase_root / "nsga2" / "comparison_summary.csv")

    objective_cols = [c for c in all_solutions.columns if c.startswith("objective_")]
    pareto_parts = []
    for scenario, group in all_solutions.groupby("scenario_mw"):
        mask = pareto_mask(group[objective_cols].to_numpy(float))
        part = group.loc[mask].copy()
        part["pareto_scenario"] = scenario
        pareto_parts.append(part)
    pareto = pd.concat(pareto_parts, ignore_index=True) if pareto_parts else pd.DataFrame()
    save_table(pareto, phase_root / "nsga2" / "pareto_front.csv")

    summary_rows = []
    for scenario, group in all_solutions.groupby("scenario_mw"):
        for col in alloc_cols:
            summary_rows.append({
                "scenario_mw": scenario,
                "UF": col.replace("alloc_", "").replace("_mw", ""),
                "mean_allocated_mw": float(group[col].mean()),
                "mean_share": float(group[col].mean() / scenario),
                "allocation_frequency": float((group[col] > 0.01 * scenario).mean()),
            })
    save_table(pd.DataFrame(summary_rows), phase_root / "nsga2" / "state_priority_by_scenario.csv")
    region_rows = []
    for scenario, group in all_solutions.groupby("scenario_mw"):
        for _, row in group.iterrows():
            for region in REGION_ORDER:
                cols = [f"alloc_{uf}_mw" for uf in profile.loc[profile["region"].eq(region), "UF"]]
                region_rows.append({"scenario_mw": scenario, "seed": row["seed"], "region": region, "share": float(row[cols].sum() / scenario)})
    save_table(pd.DataFrame(region_rows), phase_root / "nsga2" / "regional_redundancy.csv")

    metadata = {
        "phase": "forecast_aware_diversified_multiobjective_planning",
        "monthly_source": str(data_root / "EPE" / "Dados_abertos_Consumo_Mensal.xlsx"),
        "forecast_model": "global attention-LSTM with twelve monthly lags, seasonal features and log1p consumption scaling",
        "forecast_target": "next twelve months of state electricity consumption",
        "forecast_feeds_optimizer": True,
        "decision_variable": "new AI/data-center IT load by state in MW",
        "objectives": ["economic", "connectivity", "renewable", "demographic", "logistics", "energy_scale", "carbon", "concentration_hhi"],
        "objective_direction": "all objectives are minimized internally; carbon is negative carbon utility and concentration_hhi is lower-is-better",
        "constraints": {
            "forecast_energy_headroom": "x_s * 8760 * PUE * utilization <= beta * forecast_energy_s",
            "sum_capacity": "sum_s x_s = scenario_mw",
            "maximum_state_share": phase_cfg["max_state_share"],
            "minimum_macroregion_share": phase_cfg["min_region_share"],
        },
        "scenarios_mw": scenarios,
        "seeds": seeds,
        "population_size": phase_cfg["population_size"],
        "generations": phase_cfg["generations"],
    }
    (phase_root / "optimization_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    phase3_figures(
        all_solutions,
        baselines,
        forecast_metrics,
        phase_root,
        int(config.get("plot", {}).get("font_size", 16)),
    )
    print(f"[phase3] monthly rows={len(monthly)}; forecast states={forecast['UF'].nunique()}; solutions={len(all_solutions)}; pareto={len(pareto)}")
    print(f"[phase3] outputs={phase_root}")


if __name__ == "__main__":
    main()
