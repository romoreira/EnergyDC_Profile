from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import json_dump, load_config, output_root, save_table


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-9)
    return float(np.mean(2 * np.abs(y_pred - y_true) / denominator) * 100)


def metrics(y_true: list[float], y_pred: list[float]) -> dict[str, float]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    return {"MAE": float(mean_absolute_error(y, p)), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "sMAPE_percent": smape(y, p), "R2": float(r2_score(y, p)) if len(y) > 1 else np.nan}


def build_samples(panel: pd.DataFrame, feature_cols: list[str], target: str, window: int, horizon: int):
    samples = []
    for uf, group in panel.groupby("UF"):
        group = group.sort_values("year").reset_index(drop=True)
        for end in range(window - 1, len(group) - horizon):
            block = group.iloc[end - window + 1:end + 1]
            future = group.iloc[end + horizon]
            if block[feature_cols + [target]].isna().any().any() or pd.isna(future[target]):
                continue
            samples.append({"UF": uf, "origin_year": int(group.iloc[end]["year"]), "target_year": int(future["year"]), "X": block[feature_cols].to_numpy(dtype=float).ravel(), "y": float(future[target])})
    return samples


def train_attention_lstm(samples: list[dict], train_cutoff: int, window: int, n_features: int, hidden: int, epochs: int, seed: int):
    try:
        import torch
        from torch import nn
    except Exception:
        return None
    train = sorted([s for s in samples if s["target_year"] <= train_cutoff], key=lambda s: s["target_year"])
    if len(train) < 8:
        return None
    torch.manual_seed(seed)
    random.seed(seed)
    split = max(4, int(len(train) * 0.8))
    fit = train[:split]
    valid = train[split:] if split < len(train) else train[-max(2, len(train) // 5):]
    x_fit_raw = np.stack([s["X"].reshape(window, n_features) for s in fit]).astype(float)
    y_fit_raw = np.asarray([s["y"] for s in fit], dtype=float).reshape(-1, 1)
    x_mean = x_fit_raw.mean(axis=(0, 1), keepdims=True)
    x_std = x_fit_raw.std(axis=(0, 1), keepdims=True)
    x_std[x_std < 1e-9] = 1.0
    y_mean = y_fit_raw.mean(axis=0, keepdims=True)
    y_std = y_fit_raw.std(axis=0, keepdims=True)
    y_std[y_std < 1e-9] = 1.0
    x_fit = torch.tensor((x_fit_raw - x_mean) / x_std, dtype=torch.float32)
    y_fit = torch.tensor((y_fit_raw - y_mean) / y_std, dtype=torch.float32)
    x_valid_raw = np.stack([s["X"].reshape(window, n_features) for s in valid]).astype(float)
    y_valid_raw = np.asarray([s["y"] for s in valid], dtype=float).reshape(-1, 1)
    x_valid = torch.tensor((x_valid_raw - x_mean) / x_std, dtype=torch.float32)
    y_valid = torch.tensor((y_valid_raw - y_mean) / y_std, dtype=torch.float32)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
            self.score = nn.Linear(hidden, 1)
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        def forward(self, x):
            h, _ = self.lstm(x)
            a = torch.softmax(self.score(h).squeeze(-1), dim=1).unsqueeze(-1)
            return self.head((h * a).sum(dim=1))

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.SmoothL1Loss()
    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_val = float("inf")
    stale = 0
    for epoch in range(1, min(epochs, 120) + 1):
        optimizer.zero_grad()
        loss = loss_fn(model(x_fit), y_fit)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        with torch.no_grad():
            val_loss = loss_fn(model(x_valid), y_valid).item()
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "validation_loss": float(val_loss), "train_cutoff": train_cutoff})
        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= 15:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    root = output_root(config)
    panel_path = root / "processed" / "state_year_panel.csv"
    panel = pd.read_csv(panel_path) if panel_path.exists() else pd.DataFrame()
    target = "energy_consumption_mwh"
    if panel.empty or target not in panel.columns:
        save_table(pd.DataFrame(columns=["model", "horizon", "window", "MAE", "RMSE", "sMAPE_percent", "R2", "n"]), root / "models" / "temporal_metrics.csv")
        print("[temporal] skipped: no energy_consumption_mwh in panel")
        return
    feature_cols = [c for c in [target, "gdp_current_brl", "population", "broadband_value", "emissions_co2e_ar5_total"] if c in panel.columns]
    panel[feature_cols] = panel[feature_cols].apply(pd.to_numeric, errors="coerce")
    results: list[dict] = []
    predictions: list[dict] = []
    history_rows: list[dict] = []
    for window in config["temporal"]["window_sizes"]:
        for horizon in config["temporal"]["horizons"]:
            samples = build_samples(panel, feature_cols, target, int(window), int(horizon))
            if not samples:
                continue
            years = sorted({s["target_year"] for s in samples})
            test_years = years[-min(4, len(years)):]
            for test_year in test_years:
                train = [s for s in samples if s["target_year"] < test_year]
                test = [s for s in samples if s["target_year"] == test_year]
                if len(train) < 8 or not test:
                    continue
                X_train = np.stack([s["X"] for s in train])
                y_train = np.array([s["y"] for s in train])
                X_test = np.stack([s["X"] for s in test])
                y_test = np.array([s["y"] for s in test])
                models = {
                    "persistence": None,
                    "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                    "random_forest": RandomForestRegressor(n_estimators=150, random_state=config["seed"], min_samples_leaf=2),
                }
                for name, model in models.items():
                    if name == "persistence":
                        pred = np.array([s["X"][(window - 1) * len(feature_cols)] for s in test])
                    else:
                        model.fit(X_train, y_train)
                        pred = model.predict(X_test)
                    m = metrics(y_test.tolist(), pred.tolist())
                    results.append({"model": name, "horizon": horizon, "window": window, "test_year": test_year, "n": len(test), **m})
                    predictions.extend({"model": name, "horizon": horizon, "window": window, "test_year": test_year, "UF": s["UF"], "y_true": s["y"], "y_pred": float(p)} for s, p in zip(test, pred))
                lstm = train_attention_lstm(samples, test_year - 1, int(window), len(feature_cols), int(config["temporal"]["lstm_hidden"]), int(config["temporal"]["epochs"]), int(config["seed"]))
                if lstm is not None:
                    import torch
                    x_test_raw = np.stack([s["X"].reshape(window, len(feature_cols)) for s in test]).astype(float)
                    x_test_norm = (x_test_raw - lstm["x_mean"]) / lstm["x_std"]
                    X_tensor = torch.tensor(x_test_norm, dtype=torch.float32)
                    with torch.no_grad():
                        pred_norm = lstm["model"](X_tensor).numpy().ravel()
                    pred = pred_norm * float(lstm["y_std"].ravel()[0]) + float(lstm["y_mean"].ravel()[0])
                    m = metrics(y_test.tolist(), pred.tolist())
                    results.append({"model": "attention_lstm", "horizon": horizon, "window": window, "test_year": test_year, "n": len(test), **m})
                    predictions.extend({"model": "attention_lstm", "horizon": horizon, "window": window, "test_year": test_year, "UF": s["UF"], "y_true": s["y"], "y_pred": float(p)} for s, p in zip(test, pred))
                    history_rows.extend({"model": "attention_lstm", "window": window, "horizon": horizon, "test_year": test_year, **h} for h in lstm["history"])
    metrics_frame = pd.DataFrame(results)
    predictions_frame = pd.DataFrame(predictions)
    save_table(metrics_frame, root / "models" / "temporal_metrics.csv")
    save_table(predictions_frame, root / "models" / "temporal_predictions.csv")
    if not predictions_frame.empty:
        by_uf = []
        for (model, horizon, uf), group in predictions_frame.groupby(["model", "horizon", "UF"]):
            by_uf.append({"model": model, "horizon": horizon, "UF": uf, **metrics(group["y_true"].tolist(), group["y_pred"].tolist())})
        save_table(pd.DataFrame(by_uf), root / "models" / "temporal_errors_by_uf.csv")
    else:
        save_table(pd.DataFrame(), root / "models" / "temporal_errors_by_uf.csv")
    save_table(pd.DataFrame(history_rows), root / "models" / "lstm_training_history.csv")
    json_dump({"target": target, "features": feature_cols, "validation": "rolling-origin; no random split", "imputation": "rows with missing model inputs are excluded; no values are invented"}, root / "models" / "temporal_metadata.json")
    print(f"[temporal] metrics={len(results)}, predictions={len(predictions)}")


if __name__ == "__main__":
    main()
