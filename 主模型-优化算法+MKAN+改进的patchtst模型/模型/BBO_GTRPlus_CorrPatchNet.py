import glob
import math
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
from utils.timefeatures import time_features


def set_seed(seed=2026):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_project_data():
    files = glob.glob("data/*.csv")
    data_path = next((path for path in files if "test_data" in path), files[0])
    df = pd.read_csv(data_path, encoding="gbk")

    feature_df = df[df.columns.drop("date")]
    stamp_df = df[["date"]].copy()
    stamp_df["date"] = pd.to_datetime(stamp_df["date"])

    data_stamp = time_features(stamp_df, timeenc=1, freq="D")
    scaler = MinMaxScaler()
    data = scaler.fit_transform(np.array(feature_df))
    return df, data, data_stamp, scaler, feature_df.shape[1], data_path


def make_loader(window, pred_len, batch_size, data, data_mark, shuffle=True):
    sequence_length = window + pred_len
    values = np.array([data[i : i + sequence_length] for i in range(len(data) - sequence_length + 1)])
    marks = np.array([data_mark[i : i + sequence_length] for i in range(len(data) - sequence_length + 1)])

    x = torch.tensor(values[:, :-pred_len]).float()
    y = torch.tensor(values[:, -(pred_len + window // 2) :]).float()
    x_mark = torch.tensor(marks[:, :-pred_len]).float()
    y_mark = torch.tensor(marks[:, -(pred_len + window // 2) :]).float()

    dataset = TensorDataset(x, y, x_mark, y_mark)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle), x, y, x_mark, y_mark


class Config:
    pass


def build_config(
    window,
    pred_len,
    batch_size,
    data_dim,
    learning_rate=1e-3,
    d_ff=64,
    d_model=32,
    global_cycle_len=24,
    gtr_kernel=3,
    num_epochs=1,
):
    cfg = Config()
    cfg.seq_len = window
    cfg.label_len = window // 2
    cfg.pred_len = pred_len
    cfg.freq = "d"
    cfg.batch_size = batch_size
    cfg.num_epochs = num_epochs
    cfg.learning_rate = float(learning_rate)
    cfg.dec_in = data_dim
    cfg.enc_in = data_dim
    cfg.c_out = 1
    cfg.d_model = int(d_model) if int(d_model) % 2 == 0 else int(d_model) + 1
    cfg.n_heads = 8
    cfg.dropout = 0.1
    cfg.e_layers = 1
    cfg.d_layers = 1
    cfg.d_ff = int(d_ff)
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
    cfg.task_name = "short_term_forecast"
    cfg.moving_avg = window - 1
    cfg.patch_len = min(7, window)
    cfg.stride = max(1, cfg.patch_len // 2)
    cfg.use_norm = 1
    cfg.global_cycle_len = int(global_cycle_len)
    cfg.gtr_kernel = int(gtr_kernel)
    return cfg


def train_for_score(model, loader, pred_len, optimizer, criterion, device, epochs=1, max_batches=None):
    last_loss = 0.0
    for _ in range(epochs):
        model.train()
        total = 0.0
        used = 0
        for x, y, x_mark, y_mark in loader:
            x = x.to(device)
            y = y.to(device)
            x_mark = x_mark.to(device)
            y_mark = y_mark.to(device)

            optimizer.zero_grad()
            pred = model(x, x_mark, y, y_mark)
            loss = criterion(pred, y[:, -pred_len:])
            loss.backward()
            optimizer.step()

            total += loss.item()
            used += 1
            if max_batches is not None and used >= max_batches:
                break
        last_loss = total / max(used, 1)
    return last_loss


def evaluate(model, x, y, x_mark, y_mark, pred_len, device):
    model.eval()
    with torch.no_grad():
        pred = model(x.to(device), x_mark.to(device), y.to(device), y_mark.to(device))
    true = y[:, -pred_len:].cpu().numpy().reshape(-1)
    pred_np = pred.cpu().numpy().reshape(-1)
    mse = mean_squared_error(true, pred_np)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(true, pred_np)
    r2 = r2_score(true, pred_np)
    return {"R2": r2, "MSE": mse, "RMSE": rmse, "MAE": mae}, pred.cpu()


def vector_to_params(vector):
    return {
        "learning_rate": float(vector[0]),
        "d_ff": int(round(vector[1] / 8) * 8),
        "d_model": int(round(vector[2] / 2) * 2),
        "global_cycle_len": int(round(vector[3])),
        "gtr_kernel": int(3 if vector[4] < 4 else 5),
    }


def bbo_optimizer(objective_func, bounds, population_size=3, max_iter=2):
    names = list(bounds.keys())
    lb = np.array([bounds[name][0] for name in names], dtype=float)
    ub = np.array([bounds[name][1] for name in names], dtype=float)
    dim = len(names)

    population = lb + np.random.rand(population_size, dim) * (ub - lb)
    fitness = np.array([objective_func(vector_to_params(ind)) for ind in population])
    best_idx = int(np.argmin(fitness))
    best_vector = population[best_idx].copy()
    best_fitness = float(fitness[best_idx])
    curve = [best_fitness]

    for t in range(1, max_iter + 1):
        order = np.argsort(fitness)
        architects = order[: max(1, math.ceil(population_size * 0.25))]
        best = population[order[0]].copy()
        dam_phase = math.sin(math.pi * t / (2 * max_iter))
        new_population = population.copy()

        for i in range(population_size):
            if np.random.rand() < dam_phase:
                r7 = np.random.rand(dim)
                r8 = np.random.rand(dim)
                new_population[i] = population[i] + r7 * (best - population[i]) + r8 * np.random.randn(dim) * 0.05 * (ub - lb)
            elif i in architects:
                peer = int(np.random.choice(architects))
                mask = (np.random.rand(dim) < 0.5).astype(float)
                new_population[i] = population[i] + mask * np.random.rand(dim) * (population[peer] - population[i])
            else:
                architect = int(np.random.choice(architects))
                explore = np.random.randn(dim) * np.cos(math.pi * t / (2 * max_iter)) * 0.1 * (ub - lb)
                mask = (np.random.rand(dim) < 0.5).astype(float)
                new_population[i] = population[i] + mask * np.random.rand(dim) * (population[architect] - population[i]) + explore

        new_population = np.clip(new_population, lb, ub)
        new_fitness = np.array([objective_func(vector_to_params(ind)) for ind in new_population])
        improved = new_fitness < fitness
        population[improved] = new_population[improved]
        fitness[improved] = new_fitness[improved]

        current_idx = int(np.argmin(fitness))
        if fitness[current_idx] < best_fitness:
            best_fitness = float(fitness[current_idx])
            best_vector = population[current_idx].copy()
        curve.append(best_fitness)
        print(f"BBO iter {t}/{max_iter}, best loss={best_fitness:.6f}, params={vector_to_params(best_vector)}")

    return vector_to_params(best_vector), best_fitness, curve


def main():
    set_seed()
    df, data, data_stamp, scaler, data_dim, data_path = load_project_data()

    train_size = int(0.8 * len(data))
    train_data, train_mark = data[:train_size], data_stamp[:train_size]
    test_data, test_mark = data[train_size:], data_stamp[train_size:]

    window = 10
    pred_len = 1
    batch_size = 64
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, *_ = make_loader(window, pred_len, batch_size, train_data, train_mark, shuffle=True)
    test_loader, x_test, y_test, x_test_mark, y_test_mark = make_loader(window, pred_len, batch_size, test_data, test_mark, shuffle=False)

    def objective(params):
        cfg = build_config(window, pred_len, batch_size, data_dim, num_epochs=1, **params)
        model = PatchTST_GTRPlus.Model(cfg, patch_len=cfg.patch_len, stride=cfg.stride).to(device)
        optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)
        criterion = nn.MSELoss()
        return train_for_score(model, train_loader, pred_len, optimizer, criterion, device, epochs=1, max_batches=8)

    search_space = {
        "learning_rate": (1e-4, 3e-3),
        "d_ff": (32, 128),
        "d_model": (32, 96),
        "global_cycle_len": (12, 60),
        "gtr_kernel": (3, 5),
    }

    print(f"Data: {data_path}, shape={data.shape}, variables={data_dim}, device={device}")
    best_params, best_fitness, curve = bbo_optimizer(objective, search_space, population_size=3, max_iter=2)
    print(f"Best BBO params: {best_params}, search loss={best_fitness:.6f}")

    final_cfg = build_config(window, pred_len, batch_size, data_dim, num_epochs=5, **best_params)
    final_model = PatchTST_GTRPlus.Model(final_cfg, patch_len=final_cfg.patch_len, stride=final_cfg.stride).to(device)
    optimizer = optim.Adam(final_model.parameters(), lr=final_cfg.learning_rate)
    criterion = nn.MSELoss()
    final_loss = train_for_score(final_model, train_loader, pred_len, optimizer, criterion, device, epochs=final_cfg.num_epochs)

    metrics, pred = evaluate(final_model, x_test, y_test, x_test_mark, y_test_mark, pred_len, device)
    print(f"Final train loss: {final_loss:.6f}")
    print(pd.DataFrame(metrics, index=["Eval"]))

    result = pd.DataFrame(
        {
            "Predict_scaled": pred[:, -1, -1].numpy().reshape(-1),
            "Real_scaled": y_test[:, -pred_len:, -1].numpy().reshape(-1),
        }
    )
    result.to_csv("BBO_GTRPlus_CorrPatchNet_predictions.csv", index=False, encoding="utf-8")
    pd.DataFrame({"best_fitness": curve}).to_csv("BBO_GTRPlus_CorrPatchNet_curve.csv", index=False, encoding="utf-8")
    print("Saved: BBO_GTRPlus_CorrPatchNet_predictions.csv")
    print("Saved: BBO_GTRPlus_CorrPatchNet_curve.csv")


if __name__ == "__main__":
    main()
