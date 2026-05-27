import argparse
import ast
import importlib
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import PatchTST_GTRPlus as LocalGTR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_official(tslib_root, model_name):
    for key in list(sys.modules.keys()):
        if key == "models" or key.startswith("models.") or key == "layers" or key.startswith("layers."):
            del sys.modules[key]
    sys.path.insert(0, tslib_root)
    return importlib.import_module(f"models.{model_name}").Model


def load_dataset(name, root, max_rows, max_channels):
    if name == "SolarAL":
        df = pd.read_csv(os.path.join(root, "solar_AL.txt.gz"), header=None).iloc[:max_rows, :max_channels]
        df = df.loc[:, df.std(axis=0) > 1e-8]
        return df.values.astype("float32")
    if name.startswith("SolarTK_Home"):
        home = name.replace("SolarTK_Home", "")
        df = pd.read_csv(os.path.join(root, "processed", f"Home_{home}_X_Y.csv"))
        return df[["Solar"]].interpolate().bfill().ffill().iloc[:max_rows].values.astype("float32")
    raise ValueError(name)


def split_scale(data):
    n = len(data)
    train_end = int(n * 0.7)
    test_start = int(n * 0.8)
    scaler = StandardScaler()
    train = scaler.fit_transform(data[:train_end])
    test = scaler.transform(data[test_start:])
    return train, test, scaler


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


def official_config(model_name, seq_len, label_len, pred_len, n_vars):
    cfg = Config()
    cfg.task_name = "long_term_forecast"
    cfg.seq_len = seq_len
    cfg.label_len = label_len
    cfg.pred_len = pred_len
    cfg.enc_in = n_vars
    cfg.dec_in = n_vars
    cfg.c_out = n_vars
    cfg.features = "M"
    cfg.factor = 3
    cfg.dropout = 0.1
    cfg.embed = "timeF"
    cfg.freq = "h"
    cfg.activation = "gelu"
    cfg.output_attention = False
    cfg.moving_avg = 25
    cfg.top_k = 5
    cfg.num_kernels = 6
    cfg.distil = True
    cfg.batch_size = 32
    cfg.learning_rate = 0.0001
    cfg.train_epochs = 10
    cfg.d_layers = 1
    cfg.n_heads = 8
    if model_name == "iTransformer":
        cfg.e_layers = 3
        cfg.d_model = 512
        cfg.d_ff = 512
    elif model_name == "TimesNet":
        cfg.e_layers = 2
        cfg.d_model = 32
        cfg.d_ff = 32
        cfg.learning_rate = 0.001
    elif model_name == "DLinear":
        cfg.e_layers = 2
        cfg.d_model = 512
        cfg.d_ff = 2048
    elif model_name == "Autoformer":
        cfg.e_layers = 2
        cfg.d_model = 512
        cfg.d_ff = 2048
        cfg.train_epochs = 2
    else:
        raise ValueError(model_name)
    return cfg


def gtr_config(seq_len, label_len, pred_len, n_vars, params):
    cfg = Config()
    values = {
        "task_name": "long_term_forecast",
        "seq_len": seq_len,
        "label_len": label_len,
        "pred_len": pred_len,
        "freq": "h",
        "batch_size": int(params["batch_size"]),
        "learning_rate": float(params["learning_rate"]),
        "dec_in": n_vars,
        "enc_in": n_vars,
        "c_out": n_vars,
        "d_model": int(params["d_model"]),
        "n_heads": 8,
        "dropout": float(params["dropout"]),
        "e_layers": int(params["e_layers"]),
        "d_layers": 1,
        "d_ff": int(params["d_ff"]),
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
        "patch_len": int(params["patch_len"]),
        "stride": int(params["stride"]),
        "use_norm": 1,
        "global_cycle_len": int(params["global_cycle_len"]),
        "gtr_kernel": int(params["gtr_kernel"]),
        "train_epochs": 10,
    }
    for k, v in values.items():
        setattr(cfg, k, v)
    return cfg


def forward_model(model, bx, by, bxm, bym, cfg):
    dec_zeros = torch.zeros_like(by[:, -cfg.pred_len :, :])
    dec_inp = torch.cat([by[:, : cfg.label_len, :], dec_zeros], dim=1)
    return model(bx, bxm, dec_inp, bym)[:, -cfg.pred_len :, :]


def train(model, cfg, loader, device):
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    for epoch in range(cfg.train_epochs):
        model.train()
        total = 0.0
        used = 0
        for bx, by, bxm, bym in loader:
            bx, by, bxm, bym = bx.to(device), by.to(device), bxm.to(device), bym.to(device)
            optimizer.zero_grad()
            pred = forward_model(model, bx, by, bxm, bym, cfg)
            loss = criterion(pred, by[:, -cfg.pred_len :, :])
            loss.backward()
            optimizer.step()
            total += loss.item()
            used += 1
        print(f"epoch {epoch + 1}/{cfg.train_epochs}, loss={total / max(1, used):.6f}")


def predict(model, cfg, pack, device):
    _, x, y, xm, ym = pack
    preds, trues = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), cfg.batch_size):
            bx = x[start : start + cfg.batch_size].to(device)
            by = y[start : start + cfg.batch_size].to(device)
            bxm = xm[start : start + cfg.batch_size].to(device)
            bym = ym[start : start + cfg.batch_size].to(device)
            preds.append(forward_model(model, bx, by, bxm, bym, cfg).cpu())
            trues.append(by[:, -cfg.pred_len :, :].cpu())
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def full_best_params(results_path, dataset, seed):
    df = pd.read_csv(results_path)
    row = df[(df["Dataset"] == dataset) & (df["Model"] == "BBO-GTR+CorrPatchNet") & (df["Seed"] == seed)]
    if row.empty:
        raise ValueError(f"No BBO params for {dataset}, seed={seed}")
    return ast.literal_eval(row.iloc[0]["BestParams"])


def flatten_horizon(arr, channel, limit):
    # Use the first future step of consecutive windows for a readable continuous curve.
    values = arr[:, 0, channel]
    return values[:limit]


def run(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = load_dataset(args.dataset, args.data_root, args.max_rows, args.max_channels)
    train_data, test_data, scaler = split_scale(data)
    n_vars = data.shape[1]

    plot_series = []
    true_series = None
    csv_out = {}

    for model_name in args.models:
        set_seed(args.seed)
        if model_name == "BBO-GTR+CorrPatchNet":
            params = full_best_params(args.results, args.dataset, args.seed)
            cfg = gtr_config(args.seq_len, args.label_len, args.pred_len, n_vars, params)
            model = LocalGTR.Model(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
        else:
            cfg = official_config(model_name, args.seq_len, args.label_len, args.pred_len, n_vars)
            model_cls = load_official(args.tslib_root, model_name)
            model = model_cls(cfg)

        train_loader, *_ = make_loader(train_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, True)
        test_pack = make_loader(test_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
        print(f"Training {args.dataset} {model_name} on {device}")
        train(model, cfg, train_loader, device)
        pred, true = predict(model, cfg, test_pack, device)

        pred_line = flatten_horizon(pred, args.channel, args.plot_points)
        true_line = flatten_horizon(true, args.channel, args.plot_points)
        plot_series.append((model_name, pred_line))
        true_series = true_line
        csv_out[f"{model_name}_pred"] = pred_line

    csv_out["true"] = true_series
    curve_df = pd.DataFrame(csv_out)
    csv_path = os.path.join(args.output_dir, f"{args.dataset}_seed{args.seed}_prediction_curve.csv")
    curve_df.to_csv(csv_path, index=False, encoding="utf-8")

    plt.figure(figsize=(12, 4.8))
    plt.plot(true_series, label="True", linewidth=2.2, color="black")
    for name, values in plot_series:
        plt.plot(values, label=name, linewidth=1.6, alpha=0.9)
    plt.title(f"{args.dataset} prediction curve (seed={args.seed}, channel={args.channel})")
    plt.xlabel("Test window index")
    plt.ylabel("Standardized PV power")
    plt.legend(ncol=2)
    plt.tight_layout()
    png_path = os.path.join(args.output_dir, f"{args.dataset}_seed{args.seed}_prediction_curve.png")
    plt.savefig(png_path, dpi=300)
    plt.close()

    print(f"Saved: {csv_path}")
    print(f"Saved: {png_path}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="SolarAL")
    parser.add_argument("--models", nargs="+", default=["BBO-GTR+CorrPatchNet", "iTransformer", "TimesNet"])
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--data-root", default="public_pv_datasets")
    parser.add_argument("--tslib-root", default="official_baselines/tslib_zip/Time-Series-Library-main")
    parser.add_argument("--results", default="pv_strict_official_final.csv")
    parser.add_argument("--max-rows", type=int, default=5000)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--plot-points", type=int, default=240)
    parser.add_argument("--output-dir", default="figures")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
