import argparse
import ast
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import PatchTST_GTRPlus


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_solar_al(root, max_rows, max_channels):
    df = pd.read_csv(os.path.join(root, "solar_AL.txt.gz"), header=None).iloc[:max_rows, :max_channels]
    df = df.loc[:, df.std(axis=0) > 1e-8]
    return "SolarAL", df.values.astype("float32")


def load_solar_tk(root, home_id, max_rows):
    df = pd.read_csv(os.path.join(root, "processed", f"Home_{home_id}_X_Y.csv"))
    return f"SolarTK_Home{home_id}", df[["Solar"]].interpolate().bfill().ffill().iloc[:max_rows].values.astype("float32")


def split_scale(data):
    n = len(data)
    train_end = int(n * 0.7)
    test_start = int(n * 0.8)
    scaler = StandardScaler()
    train = scaler.fit_transform(data[:train_end])
    test = scaler.transform(data[test_start:])
    return train, test


def make_loader(data, seq_len, label_len, pred_len, batch_size, shuffle):
    total = seq_len + pred_len
    samples = np.array([data[i : i + total] for i in range(len(data) - total + 1)])
    x = torch.tensor(samples[:, :seq_len]).float()
    y = torch.tensor(np.concatenate([samples[:, seq_len - label_len : seq_len], samples[:, seq_len:]], axis=1)).float()
    x_mark = torch.zeros(x.shape[0], seq_len, 4).float()
    y_mark = torch.zeros(x.shape[0], label_len + pred_len, 4).float()
    return DataLoader(TensorDataset(x, y, x_mark, y_mark), batch_size=batch_size, shuffle=shuffle), x, y, x_mark, y_mark


class Config:
    pass


def make_config(seq_len, label_len, pred_len, n_vars, params):
    cfg = Config()
    values = {
        "task_name": "long_term_forecast",
        "seq_len": seq_len,
        "label_len": label_len,
        "pred_len": pred_len,
        "freq": "h",
        "batch_size": int(params.get("batch_size", 64)),
        "learning_rate": float(params.get("learning_rate", 0.001)),
        "dec_in": n_vars,
        "enc_in": n_vars,
        "c_out": n_vars,
        "d_model": int(params.get("d_model", 64)),
        "n_heads": 8,
        "dropout": float(params.get("dropout", 0.1)),
        "e_layers": int(params.get("e_layers", 1)),
        "d_layers": 1,
        "d_ff": int(params.get("d_ff", 64)),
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
        "moving_avg": seq_len - 1,
        "patch_len": int(params.get("patch_len", 16)),
        "stride": int(params.get("stride", 8)),
        "use_norm": 1,
        "global_cycle_len": int(params.get("global_cycle_len", 96)),
        "gtr_kernel": int(params.get("gtr_kernel", 3)),
    }
    for key, value in values.items():
        setattr(cfg, key, value)
    return cfg


class IdentityBlock(nn.Module):
    def forward(self, x):
        return x


class IdentityEncoder(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x, None


def build_model(cfg, variant):
    model = PatchTST_GTRPlus.Model(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
    if variant == "w/o GTR+":
        model.block = IdentityBlock()
    if variant == "w/o CorrPatchNet":
        model.encoder = IdentityEncoder()
    return model


def model_forward(model, batch_x, batch_y, batch_x_mark, batch_y_mark, cfg):
    dec_zeros = torch.zeros_like(batch_y[:, -cfg.pred_len :, :])
    dec_inp = torch.cat([batch_y[:, : cfg.label_len, :], dec_zeros], dim=1)
    return model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[:, -cfg.pred_len :, :]


def train_eval(cfg, variant, train_loader, test_pack, device, epochs):
    model = build_model(cfg, variant).to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        model.train()
        for x, y, x_mark, y_mark in train_loader:
            x, y, x_mark, y_mark = x.to(device), y.to(device), x_mark.to(device), y_mark.to(device)
            optimizer.zero_grad()
            pred = model_forward(model, x, y, x_mark, y_mark, cfg)
            loss = criterion(pred, y[:, -cfg.pred_len :, :])
            loss.backward()
            optimizer.step()

    _, x, y, x_mark, y_mark = test_pack
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for start in range(0, len(x), cfg.batch_size):
            bx = x[start : start + cfg.batch_size].to(device)
            by = y[start : start + cfg.batch_size].to(device)
            bxm = x_mark[start : start + cfg.batch_size].to(device)
            bym = y_mark[start : start + cfg.batch_size].to(device)
            preds.append(model_forward(model, bx, by, bxm, bym, cfg).cpu())
            trues.append(by[:, -cfg.pred_len :, :].cpu())
    pred = torch.cat(preds).numpy().reshape(-1)
    true = torch.cat(trues).numpy().reshape(-1)
    mse = mean_squared_error(true, pred)
    return {
        "R2": r2_score(true, pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(true, pred),
    }


def best_params_from_full(full_df, dataset, seed):
    row = full_df[(full_df["Dataset"] == dataset) & (full_df["Model"] == "BBO-GTR+CorrPatchNet") & (full_df["Seed"] == seed)]
    if row.empty:
        return {}
    return ast.literal_eval(row.iloc[0]["BestParams"])


def run(args):
    full_df = pd.read_csv(args.full_results)
    datasets = [load_solar_al(args.data_root, args.max_rows, args.max_channels)]
    for home in args.solar_tk_homes:
        datasets.append(load_solar_tk(args.data_root, home, args.max_rows))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []

    # Reuse the already-computed full BBO results.
    full_rows = full_df[full_df["Model"] == "BBO-GTR+CorrPatchNet"].copy()
    full_rows["Variant"] = "Full(BBO)"
    rows.extend(full_rows[["Dataset", "Variant", "Seed", "R2", "MSE", "RMSE", "MAE"]].to_dict("records"))

    fixed_params = {
        "learning_rate": 0.001,
        "d_model": 64,
        "d_ff": 64,
        "dropout": 0.1,
        "e_layers": 1,
        "patch_len": 16,
        "stride": 8,
        "global_cycle_len": 96,
        "gtr_kernel": 3,
        "batch_size": 64,
    }

    for dataset_name, data in datasets:
        train_data, test_data = split_scale(data)
        for seed in args.seeds:
            for variant in ["w/o BBO", "w/o GTR+", "w/o CorrPatchNet"]:
                set_seed(seed)
                params = fixed_params if variant == "w/o BBO" else best_params_from_full(full_df, dataset_name, seed)
                if not params:
                    params = fixed_params
                cfg = make_config(args.seq_len, args.label_len, args.pred_len, data.shape[1], params)
                train_pack = make_loader(train_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, True)
                test_pack = make_loader(test_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
                metrics = train_eval(cfg, variant, train_pack[0], test_pack, device, args.epochs)
                row = {"Dataset": dataset_name, "Variant": variant, "Seed": seed}
                row.update(metrics)
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8")
                print(row)

    results = pd.DataFrame(rows)
    summary = results.groupby(["Dataset", "Variant"])[["R2", "MSE", "RMSE", "MAE"]].agg(["mean", "std"])
    summary.to_csv(args.output.replace(".csv", "_summary.csv"), encoding="utf-8")
    print(summary.to_string())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="public_pv_datasets")
    parser.add_argument("--full-results", default="pv_strict_official_final.csv")
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--solar-tk-homes", type=int, nargs="+", default=[1, 10])
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024, 2025, 2026])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", default="pv_ablation_results.csv")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
