import argparse
import glob
import importlib
import math
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from models import PatchTST_GTRPlus as LocalGTR


LOCAL_MODELS = LocalGTR


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_official_modules(tslib_root):
    for key in list(sys.modules.keys()):
        if key == "models" or key.startswith("models.") or key == "layers" or key.startswith("layers."):
            del sys.modules[key]
    sys.path.insert(0, tslib_root)
    return {
        "DLinear": importlib.import_module("models.DLinear").Model,
        "iTransformer": importlib.import_module("models.iTransformer").Model,
        "TimesNet": importlib.import_module("models.TimesNet").Model,
        "Autoformer": importlib.import_module("models.Autoformer").Model,
    }


def load_solar_al(root, max_rows, max_channels):
    path = os.path.join(root, "solar_AL.txt.gz")
    df = pd.read_csv(path, header=None).iloc[:max_rows, :max_channels]
    df = df.loc[:, df.std(axis=0) > 1e-8]
    return "SolarAL", df.values.astype("float32")


def load_solar_tk(root, home_id, max_rows):
    path = os.path.join(root, "processed", f"Home_{home_id}_X_Y.csv")
    df = pd.read_csv(path)
    values = df[["Solar"]].interpolate().bfill().ffill().iloc[:max_rows].values.astype("float32")
    return f"SolarTK_Home{home_id}", values


def split_scale(data, train_ratio=0.7, val_ratio=0.1):
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    scaler = StandardScaler()
    train = scaler.fit_transform(data[:train_end])
    val = scaler.transform(data[train_end:val_end])
    test = scaler.transform(data[val_end:])
    return train, val, test


def make_loader(data, seq_len, label_len, pred_len, batch_size, shuffle):
    total = seq_len + pred_len
    samples = np.array([data[i : i + total] for i in range(len(data) - total + 1)])
    x = torch.tensor(samples[:, :seq_len]).float()
    y_future = samples[:, seq_len:]
    y_label = samples[:, seq_len - label_len : seq_len]
    y = torch.tensor(np.concatenate([y_label, y_future], axis=1)).float()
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

    # Official long-term forecasting settings from the corresponding paper/codebase scripts.
    if model_name == "TimesNet":
        cfg.e_layers = 2
        cfg.d_layers = 1
        cfg.d_model = 32
        cfg.d_ff = 32
        cfg.n_heads = 8
        cfg.learning_rate = 0.001
        cfg.train_epochs = 10
        cfg.batch_size = 32
    elif model_name == "iTransformer":
        cfg.e_layers = 3
        cfg.d_layers = 1
        cfg.d_model = 512
        cfg.d_ff = 512
        cfg.n_heads = 8
        cfg.learning_rate = 0.0001
        cfg.train_epochs = 10
        cfg.batch_size = 32
    elif model_name == "Autoformer":
        cfg.e_layers = 2
        cfg.d_layers = 1
        cfg.d_model = 512
        cfg.d_ff = 2048
        cfg.n_heads = 8
        cfg.learning_rate = 0.0001
        cfg.train_epochs = 2
        cfg.batch_size = 32
    elif model_name == "DLinear":
        cfg.e_layers = 2
        cfg.d_layers = 1
        cfg.d_model = 512
        cfg.d_ff = 2048
        cfg.n_heads = 8
        cfg.learning_rate = 0.0001
        cfg.train_epochs = 10
        cfg.batch_size = 32
    else:
        raise ValueError(model_name)
    return cfg


def gtr_config(seq_len, label_len, pred_len, n_vars, params):
    cfg = Config()
    cfg.task_name = "long_term_forecast"
    cfg.seq_len = seq_len
    cfg.label_len = label_len
    cfg.pred_len = pred_len
    cfg.freq = "h"
    cfg.batch_size = int(params["batch_size"])
    cfg.learning_rate = float(params["learning_rate"])
    cfg.dec_in = n_vars
    cfg.enc_in = n_vars
    cfg.c_out = n_vars
    cfg.d_model = int(params["d_model"])
    cfg.n_heads = 8
    cfg.dropout = float(params["dropout"])
    cfg.e_layers = int(params["e_layers"])
    cfg.d_layers = 1
    cfg.d_ff = int(params["d_ff"])
    cfg.factor = 5
    cfg.activation = "gelu"
    cfg.channel_independence = 0
    cfg.kernel = 3
    cfg.features = "M"
    cfg.alpha = 1
    cfg.beta = 1
    cfg.top_k = 5
    cfg.num_kernels = 6
    cfg.distil = 1
    cfg.embed = "timeF"
    cfg.output_attention = 0
    cfg.moving_avg = seq_len - 1
    cfg.patch_len = int(params["patch_len"])
    cfg.stride = int(params["stride"])
    cfg.use_norm = 1
    cfg.global_cycle_len = int(params["global_cycle_len"])
    cfg.gtr_kernel = int(params["gtr_kernel"])
    return cfg


def bbo_search(objective, bounds, pop=4, iters=4):
    names = list(bounds)
    lb = np.array([bounds[n][0] for n in names], dtype=float)
    ub = np.array([bounds[n][1] for n in names], dtype=float)
    population = lb + np.random.rand(pop, len(names)) * (ub - lb)
    fitness = np.array([objective(decode_gtr(population[i], names)) for i in range(pop)])
    best_idx = int(np.argmin(fitness))
    best = population[best_idx].copy()
    best_fit = float(fitness[best_idx])
    for t in range(1, iters + 1):
        phase = math.sin(math.pi * t / (2 * iters))
        order = np.argsort(fitness)
        elite = population[order[: max(1, pop // 4)]]
        new_population = population.copy()
        for i in range(pop):
            if np.random.rand() < phase:
                new_population[i] = population[i] + np.random.rand(len(names)) * (best - population[i])
            else:
                guide = elite[np.random.randint(len(elite))]
                new_population[i] = population[i] + np.random.rand(len(names)) * (guide - population[i])
                new_population[i] += np.random.randn(len(names)) * 0.05 * (ub - lb)
        new_population = np.clip(new_population, lb, ub)
        new_fitness = np.array([objective(decode_gtr(new_population[i], names)) for i in range(pop)])
        improved = new_fitness < fitness
        population[improved] = new_population[improved]
        fitness[improved] = new_fitness[improved]
        best_idx = int(np.argmin(fitness))
        if fitness[best_idx] < best_fit:
            best = population[best_idx].copy()
            best_fit = float(fitness[best_idx])
        print(f"BBO {t}/{iters}: best_val={best_fit:.6f}, params={decode_gtr(best, names)}")
    return decode_gtr(best, names), best_fit


def decode_gtr(vector, names):
    raw = dict(zip(names, vector))
    d_model = int(round(raw["d_model"] / 8) * 8)
    d_ff = int(round(raw["d_ff"] / 8) * 8)
    patch_len = int(round(raw["patch_len"]))
    return {
        "learning_rate": float(raw["learning_rate"]),
        "d_model": max(16, d_model),
        "d_ff": max(16, d_ff),
        "dropout": float(raw["dropout"]),
        "e_layers": int(round(raw["e_layers"])),
        "patch_len": patch_len,
        "stride": max(1, int(round(patch_len / 2))),
        "global_cycle_len": int(round(raw["global_cycle_len"])),
        "gtr_kernel": 3 if raw["gtr_kernel"] < 4 else 5,
        "batch_size": int(round(raw["batch_size"] / 16) * 16),
    }


def model_forward(model, batch_x, batch_y, batch_x_mark, batch_y_mark, cfg):
    dec_zeros = torch.zeros_like(batch_y[:, -cfg.pred_len :, :])
    dec_inp = torch.cat([batch_y[:, : cfg.label_len, :], dec_zeros], dim=1)
    out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
    return out[:, -cfg.pred_len :, :]


def train_model(model, cfg, train_loader, val_pack, device):
    model.to(device)
    opt = optim.Adam(model.parameters(), lr=cfg.learning_rate)
    criterion = nn.MSELoss()
    for _ in range(cfg.train_epochs):
        model.train()
        for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            batch_x_mark = batch_x_mark.to(device)
            batch_y_mark = batch_y_mark.to(device)
            opt.zero_grad()
            out = model_forward(model, batch_x, batch_y, batch_x_mark, batch_y_mark, cfg)
            loss = criterion(out, batch_y[:, -cfg.pred_len :, :])
            loss.backward()
            opt.step()
    return evaluate(model, cfg, val_pack, device, silent=True)["MSE"]


def evaluate(model, cfg, pack, device, silent=False):
    _, x, y, x_mark, y_mark = pack
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for start in range(0, len(x), cfg.batch_size):
            bx = x[start : start + cfg.batch_size].to(device)
            by = y[start : start + cfg.batch_size].to(device)
            bxm = x_mark[start : start + cfg.batch_size].to(device)
            bym = y_mark[start : start + cfg.batch_size].to(device)
            pred = model_forward(model, bx, by, bxm, bym, cfg)
            preds.append(pred.cpu())
            trues.append(by[:, -cfg.pred_len :, :].cpu())
    pred = torch.cat(preds).numpy().reshape(-1)
    true = torch.cat(trues).numpy().reshape(-1)
    mse = mean_squared_error(true, pred)
    metrics = {
        "R2": r2_score(true, pred),
        "MSE": mse,
        "RMSE": math.sqrt(mse),
        "MAE": mean_absolute_error(true, pred),
    }
    if not silent:
        print(metrics)
    return metrics


def predict_arrays(model, cfg, pack, device):
    _, x, y, x_mark, y_mark = pack
    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for start in range(0, len(x), cfg.batch_size):
            bx = x[start : start + cfg.batch_size].to(device)
            by = y[start : start + cfg.batch_size].to(device)
            bxm = x_mark[start : start + cfg.batch_size].to(device)
            bym = y_mark[start : start + cfg.batch_size].to(device)
            pred = model_forward(model, bx, by, bxm, bym, cfg)
            preds.append(pred.cpu())
            trues.append(by[:, -cfg.pred_len :, :].cpu())
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def run(args):
    official = load_official_modules(args.tslib_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = []
    if args.include_solar_al:
        datasets.append(load_solar_al(args.data_root, args.max_rows, args.max_channels))
    for home in args.solar_tk_homes:
        datasets.append(load_solar_tk(args.data_root, home, args.max_rows))

    rows = []
    if args.resume and os.path.exists(args.output):
        old = pd.read_csv(args.output)
        rows = old.to_dict("records")
        done = set(zip(old["Dataset"], old["Model"], old["Seed"]))
    else:
        done = set()
    for dataset_name, data in datasets:
        train_data, val_data, test_data = split_scale(data)
        for seed in args.seeds:
            set_seed(seed)
            for model_name in args.models:
                if model_name == "BBO-GTR+CorrPatchNet":
                    continue
                if (dataset_name, model_name, seed) in done:
                    print(f"Skip cached: {dataset_name} {model_name} seed={seed}")
                    continue
                cfg = official_config(model_name, args.seq_len, args.label_len, args.pred_len, data.shape[1])
                train_pack = make_loader(train_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, True)
                val_pack = make_loader(val_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
                test_pack = make_loader(test_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
                model = official[model_name](cfg)
                train_model(model, cfg, train_pack[0], val_pack, device)
                metrics = evaluate(model, cfg, test_pack, device, silent=True)
                row = {"Dataset": dataset_name, "Model": model_name, "Seed": seed, "Epochs": cfg.train_epochs}
                row.update(metrics)
                rows.append(row)
                pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8")
                print(row)

            if "BBO-GTR+CorrPatchNet" not in args.models:
                continue
            if (dataset_name, "BBO-GTR+CorrPatchNet", seed) in done:
                print(f"Skip cached: {dataset_name} BBO-GTR+CorrPatchNet seed={seed}")
                continue
            bounds = {
                "learning_rate": (1e-4, 3e-3),
                "d_model": (24, 96),
                "d_ff": (32, 160),
                "dropout": (0.05, 0.25),
                "e_layers": (1, 2),
                "patch_len": (8, 24),
                "global_cycle_len": (24, 168),
                "gtr_kernel": (3, 5),
                "batch_size": (32, 64),
            }

            def objective(params):
                cfg = gtr_config(args.seq_len, args.label_len, args.pred_len, data.shape[1], params)
                train_pack = make_loader(train_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, True)
                val_pack = make_loader(val_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
                model = LOCAL_MODELS.Model(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
                cfg.train_epochs = args.gtr_search_epochs
                return train_model(model, cfg, train_pack[0], val_pack, device)

            best_params, best_val = bbo_search(objective, bounds, pop=args.bbo_pop, iters=args.bbo_iters)
            cfg = gtr_config(args.seq_len, args.label_len, args.pred_len, data.shape[1], best_params)
            cfg.train_epochs = args.gtr_final_epochs
            train_pack = make_loader(train_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, True)
            test_pack = make_loader(test_data, cfg.seq_len, cfg.label_len, cfg.pred_len, cfg.batch_size, False)
            model = LOCAL_MODELS.Model(cfg, patch_len=cfg.patch_len, stride=cfg.stride)
            train_model(model, cfg, train_pack[0], test_pack, device)
            metrics = evaluate(model, cfg, test_pack, device, silent=True)
            row = {
                "Dataset": dataset_name,
                "Model": "BBO-GTR+CorrPatchNet",
                "Seed": seed,
                "Epochs": cfg.train_epochs,
                "BestValMSE": best_val,
                "BestParams": str(best_params),
            }
            row.update(metrics)
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output, index=False, encoding="utf-8")
            print(row)

    results = pd.DataFrame(rows)
    results.to_csv(args.output, index=False, encoding="utf-8")
    summary = results.groupby(["Dataset", "Model"])[["R2", "MSE", "RMSE", "MAE"]].agg(["mean", "std"])
    summary.to_csv(args.output.replace(".csv", "_summary.csv"), encoding="utf-8")
    print(summary.to_string())


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tslib-root", default="official_baselines/tslib_zip/Time-Series-Library-main")
    parser.add_argument("--data-root", default="public_pv_datasets")
    parser.add_argument("--max-rows", type=int, default=2000)
    parser.add_argument("--max-channels", type=int, default=8)
    parser.add_argument("--include-solar-al", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--solar-tk-homes", type=int, nargs="+", default=[1])
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--label-len", type=int, default=48)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2024])
    parser.add_argument("--bbo-pop", type=int, default=3)
    parser.add_argument("--bbo-iters", type=int, default=2)
    parser.add_argument("--gtr-search-epochs", type=int, default=2)
    parser.add_argument("--gtr-final-epochs", type=int, default=10)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["DLinear", "iTransformer", "TimesNet", "Autoformer", "BBO-GTR+CorrPatchNet"],
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output", default="pv_strict_official_benchmark.csv")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
