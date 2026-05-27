import argparse
import glob
import math
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

from models import PatchTST_GTRPlus


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_windows(data, seq_len, pred_len, batch_size, shuffle):
    total = seq_len + pred_len
    samples = np.array([data[i : i + total] for i in range(len(data) - total + 1)])
    x = torch.tensor(samples[:, :seq_len]).float()
    y = torch.tensor(samples[:, seq_len:]).float()
    marks = torch.zeros(x.shape[0], seq_len, 4).float()
    y_marks = torch.zeros(x.shape[0], pred_len, 4).float()
    return DataLoader(TensorDataset(x, y, marks, y_marks), batch_size=batch_size, shuffle=shuffle), x, y, marks, y_marks


def load_solar_al(root, max_rows, max_channels):
    path = os.path.join(root, "solar_AL.txt.gz")
    df = pd.read_csv(path, header=None)
    df = df.iloc[:max_rows, :max_channels]
    df = df.loc[:, df.std(axis=0) > 1e-8]
    data = MinMaxScaler().fit_transform(df.values.astype("float32"))
    return "SolarAL", data


def load_solar_tk_home(root, home_id, max_rows):
    path = os.path.join(root, "processed", f"Home_{home_id}_X_Y.csv")
    df = pd.read_csv(path)
    solar = df[["Solar"]].interpolate().bfill().ffill().iloc[:max_rows]
    data = MinMaxScaler().fit_transform(solar.values.astype("float32"))
    return f"SolarTK_Home{home_id}", data


def split_data(data, train_ratio=0.7, val_ratio=0.1):
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    return data[:train_end], data[train_end:val_end], data[val_end:]


class MovingAvg(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.pad = (kernel_size - 1) // 2
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=self.pad)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        trend = self.avg(x)
        if trend.shape[-1] != x.shape[-1]:
            trend = trend[..., : x.shape[-1]]
        return trend.permute(0, 2, 1)


class DLinear(nn.Module):
    def __init__(self, seq_len, pred_len, n_vars, moving_avg=3):
        super().__init__()
        self.decomp = MovingAvg(moving_avg)
        self.seasonal = nn.Linear(seq_len, pred_len)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x, *args):
        trend = self.decomp(x)
        seasonal = x - trend
        seasonal = self.seasonal(seasonal.permute(0, 2, 1))
        trend = self.trend(trend.permute(0, 2, 1))
        return (seasonal + trend).permute(0, 2, 1)


class ITransformer(nn.Module):
    def __init__(self, seq_len, pred_len, n_vars, d_model=32, d_ff=64, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.proj = nn.Linear(d_model, pred_len)

    def forward(self, x, *args):
        z = x.permute(0, 2, 1)
        z = self.value_embedding(z)
        z = self.encoder(z)
        return self.proj(z).permute(0, 2, 1)


class TimesNetLite(nn.Module):
    def __init__(self, seq_len, pred_len, n_vars, d_model=32, dropout=0.1):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.embed = nn.Conv1d(n_vars, d_model, kernel_size=3, padding=1)
        self.conv2d = nn.Sequential(
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(d_model, d_model, kernel_size=(3, 3), padding=1),
            nn.GELU(),
        )
        self.proj = nn.Linear(seq_len, pred_len)
        self.out = nn.Linear(d_model, n_vars)

    def forward(self, x, *args):
        z = self.embed(x.permute(0, 2, 1))
        side = int(math.ceil(math.sqrt(self.seq_len)))
        pad = side * side - self.seq_len
        if pad > 0:
            z = torch.cat([z, z[..., -1:].repeat(1, 1, pad)], dim=-1)
        z2 = z.reshape(z.shape[0], z.shape[1], side, side)
        z2 = self.conv2d(z2).reshape(z.shape[0], z.shape[1], side * side)[..., : self.seq_len]
        z = self.proj(z2).permute(0, 2, 1)
        return self.out(z)


class AutoformerLite(nn.Module):
    def __init__(self, seq_len, pred_len, n_vars, d_model=32, d_ff=64, dropout=0.1):
        super().__init__()
        self.decomp = MovingAvg(3)
        self.token = nn.Linear(n_vars, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.temporal_proj = nn.Linear(seq_len, pred_len)
        self.out = nn.Linear(d_model, n_vars)
        self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x, *args):
        trend = self.decomp(x)
        seasonal = x - trend
        z = self.encoder(self.token(seasonal))
        z = self.temporal_proj(z.permute(0, 2, 1)).permute(0, 2, 1)
        seasonal_out = self.out(z)
        trend_out = self.trend(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return seasonal_out + trend_out


class GTRCorrPatchNet(PatchTST_GTRPlus.Model):
    pass


class GTRConfig:
    pass


def build_gtr_config(seq_len, pred_len, batch_size, n_vars, d_model=32, d_ff=64, cycle=24):
    cfg = GTRConfig()
    values = {
        "seq_len": seq_len,
        "label_len": seq_len // 2,
        "pred_len": pred_len,
        "freq": "h",
        "batch_size": batch_size,
        "dec_in": n_vars,
        "enc_in": n_vars,
        "c_out": n_vars,
        "d_model": d_model,
        "n_heads": 4,
        "dropout": 0.1,
        "e_layers": 1,
        "d_layers": 1,
        "d_ff": d_ff,
        "factor": 5,
        "activation": "gelu",
        "channel_independence": 0,
        "kernel": 3,
        "features": "M",
        "alpha": 1,
        "beta": 1,
        "top_k": 5,
        "num_kernels": 6,
        "distil": 1,
        "embed": "timeF",
        "output_attention": 0,
        "task_name": "short_term_forecast",
        "moving_avg": seq_len - 1,
        "patch_len": min(8, seq_len),
        "stride": max(1, min(8, seq_len) // 2),
        "use_norm": 1,
        "global_cycle_len": cycle,
        "gtr_kernel": 3,
    }
    for key, value in values.items():
        setattr(cfg, key, value)
    return cfg


def make_model(name, seq_len, pred_len, n_vars, batch_size):
    if name == "DLinear":
        return DLinear(seq_len, pred_len, n_vars)
    if name == "iTransformer":
        return ITransformer(seq_len, pred_len, n_vars)
    if name == "TimesNet":
        return TimesNetLite(seq_len, pred_len, n_vars)
    if name == "Autoformer":
        return AutoformerLite(seq_len, pred_len, n_vars)
    if name == "GTR+CorrPatchNet":
        cfg = build_gtr_config(seq_len, pred_len, batch_size, n_vars)
        return GTRCorrPatchNet(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
    raise ValueError(name)


def train_one(model, train_loader, device, epochs, lr):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for x, y, x_mark, y_mark in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(x, x_mark.to(device), y, y_mark.to(device))
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
    return model


def evaluate(model, test_x, test_y, test_x_mark, test_y_mark, device):
    model.eval()
    with torch.no_grad():
        pred = model(test_x.to(device), test_x_mark.to(device), test_y.to(device), test_y_mark.to(device)).cpu().numpy()
    true = test_y.numpy()
    pred_flat = pred.reshape(-1)
    true_flat = true.reshape(-1)
    mse = mean_squared_error(true_flat, pred_flat)
    return {
        "R2": r2_score(true_flat, pred_flat),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(true_flat, pred_flat),
    }


def run_benchmark(args):
    root = args.data_root
    datasets = [load_solar_al(root, args.max_rows, args.max_channels)]
    for home_id in args.solar_tk_homes:
        datasets.append(load_solar_tk_home(root, home_id, args.max_rows))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for dataset_name, data in datasets:
        train, _, test = split_data(data)
        train_loader, *_ = make_windows(train, args.seq_len, args.pred_len, args.batch_size, shuffle=True)
        _, test_x, test_y, test_x_mark, test_y_mark = make_windows(test, args.seq_len, args.pred_len, args.batch_size, shuffle=False)

        for seed in args.seeds:
            for model_name in args.models:
                set_seed(seed)
                model = make_model(model_name, args.seq_len, args.pred_len, data.shape[1], args.batch_size)
                model = train_one(model, train_loader, device, args.epochs, args.lr)
                metrics = evaluate(model, test_x, test_y, test_x_mark, test_y_mark, device)
                row = {"Dataset": dataset_name, "Model": model_name, "Seed": seed, "Vars": data.shape[1]}
                row.update(metrics)
                rows.append(row)
                print(row)

    results = pd.DataFrame(rows)
    results.to_csv(args.output, index=False, encoding="utf-8")
    summary = results.groupby(["Dataset", "Model"])[["R2", "MSE", "RMSE", "MAE"]].agg(["mean", "std"])
    summary.to_csv(args.output.replace(".csv", "_summary.csv"), encoding="utf-8")
    print("\nSUMMARY")
    print(summary.to_string())
    print(f"\nSaved: {args.output}")
    print(f"Saved: {args.output.replace('.csv', '_summary.csv')}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="public_pv_datasets")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--solar-tk-homes", type=int, nargs="+", default=[1, 10])
    parser.add_argument("--seq-len", type=int, default=24)
    parser.add_argument("--pred-len", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["DLinear", "iTransformer", "TimesNet", "Autoformer", "GTR+CorrPatchNet"],
    )
    parser.add_argument("--output", default="pv_public_benchmark_results.csv")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
