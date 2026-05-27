import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random
import math

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error

import torch
print(torch.__version__)
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

plt.rc('font', family='Arial')
plt.style.use("ggplot")
from models import PatchTST
from utils.timefeatures import time_features

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def tslib_data_loader(window, length_size, batch_size, data, data_mark):
    seq_len = window
    sequence_length = seq_len + length_size
    result = np.array([data[i: i + sequence_length] for i in range(len(data) - sequence_length + 1)])
    result_mark = np.array([data_mark[i: i + sequence_length] for i in range(len(data) - sequence_length + 1)])

    x_temp = result[:, :-length_size]
    y_temp = result[:, -(length_size + int(window / 2)):]

    x_temp_mark = result_mark[:, :-length_size]
    y_temp_mark = result_mark[:, -(length_size + int(window / 2)):]

    x_temp = torch.tensor(x_temp).type(torch.float32)
    x_temp_mark = torch.tensor(x_temp_mark).type(torch.float32)
    y_temp = torch.tensor(y_temp).type(torch.float32)
    y_temp_mark = torch.tensor(y_temp_mark).type(torch.float32)

    ds = TensorDataset(x_temp, y_temp, x_temp_mark, y_temp_mark)
    dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    return dataloader, x_temp, y_temp, x_temp_mark, y_temp_mark


def model_train(net, train_loader, length_size, optimizer, criterion, num_epochs, device, print_train=False):
    train_loss = []
    print_frequency = max(1, num_epochs // 20)

    for epoch in range(num_epochs):
        total_train_loss = 0
        net.train()
        for i, (datapoints, labels, datapoints_mark, labels_mark) in enumerate(train_loader):
            datapoints, labels, datapoints_mark, labels_mark = datapoints.to(device), labels.to(device), datapoints_mark.to(device), labels_mark.to(device)
            optimizer.zero_grad()
            preds = net(datapoints, datapoints_mark, labels, labels_mark, None).squeeze()
            labels = labels[:, -length_size:].squeeze()
            loss = criterion(preds, labels)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item()

        avg_train_loss = total_train_loss / len(train_loader)
        train_loss.append(avg_train_loss)

        if print_train and (epoch + 1) % print_frequency == 0:
            print(f"Epoch: {epoch + 1}, Train Loss: {avg_train_loss:.4f}")

    return net, train_loss, avg_train_loss


def cal_eval(y_real, y_pred):
    y_real, y_pred = np.array(y_real).ravel(), np.array(y_pred).ravel()

    r2 = r2_score(y_real, y_pred)
    mse = mean_squared_error(y_real, y_pred, squared=True)
    rmse = mean_squared_error(y_real, y_pred, squared=False)
    mae = mean_absolute_error(y_real, y_pred)
    mape = mean_absolute_percentage_error(y_real, y_pred) * 100

    df_eval = pd.DataFrame({'R2': r2,
                            'MSE': mse, 'RMSE': rmse,
                            'MAE': mae, 'MAPE': mape},
                           index=['Eval'])

    return df_eval

# ------------------------ CCO 优化器 ------------------------
def CCO(pop, iter, lb, ub, dim, fobj):
    """
    CCO (Chaotic Crow Search Optimization) 算法主函数
    :param pop: 种群大小
    :param iter: 迭代次数
    :param lb: 下界 (标量或数组)
    :param ub: 上界 (标量或数组)
    :param dim: 维度
    :param fobj: 目标函数 (接受向量，返回标量)
    :return: fbest, sbest, fbest_hist, search_hist
    """
    # 确保 lb, ub 是数组
    lb = np.array(lb)
    ub = np.array(ub)
    if len(lb) == 1:
        lb = np.full(dim, lb[0])
    if len(ub) == 1:
        ub = np.full(dim, ub[0])

    # 初始化种群
    x = initialization(pop, dim, ub, lb)
    x_new = np.zeros((pop, dim))

    # 初始化变量
    fbest = np.inf
    sbest = np.zeros(dim)
    fitness = np.zeros(pop)
    fitness_new = np.zeros(pop)
    fbest_hist = np.ones(iter)
    search_hist = np.zeros((pop * iter, dim))

    # 计算初始适应度
    for i in range(pop):
        fitness[i] = fobj(x[i, :])
        if fitness[i] < fbest:
            fbest = fitness[i]
            sbest = x[i, :].copy()

    # 按适应度排序（升序）
    sorted_indices = np.argsort(fitness)
    x = x[sorted_indices, :]

    # 初始化 KP（精英个体索引）
    KP = np.random.permutation(pop)[:pop // 2]  # 选择前 pop/2 个作为精英
    K = 0.5

    for i in range(iter):
        # 计算均值和协方差
        x_mean = np.mean(x, axis=0)
        x_c = x - x_mean
        # 取后一半个体计算协方差（精英部分）
        C = np.cov(x_c[pop // 2:pop, :].T)  #

        # 特征值分解
        D, V = np.linalg.eigh(C)  # D: 特征值 (dim,), V: 特征向量 (dim, dim)
        V = V.T  # 转置后仍是 (dim, dim)

        # PCA 变换
        x_pca = x @ V  # (pop, dim) @ (dim, dim) → (pop, dim)
        # 调试
        #print(f"Debug: x shape: {x.shape}, V shape: {V.shape}, x_pca shape: {x_pca.shape}")
        a1 = 1  # 精英个体改进次数
        a2 = 1  # 非精英个体改进次数

        for j in range(pop):
            # 随机选择两个索引
            t = np.random.permutation(pop)[:2]
            p = np.random.rand()
            # 生成 U 和 r 为一维数组
            U = np.random.rand(dim) > (np.cos(i * np.pi / iter) + 1) / 3 + 0.2
            U = U.astype(int)


            if np.random.rand() < 1:
                r = np.random.rand(dim)
            else:
                r = np.random.randn(dim) * 1

            r1 = (np.cos(i * np.pi / iter) + 1) / 3 + 0.2

            if j in KP:
                idx1 = np.random.randint(j + 1)
                idx2 = np.random.randint(j + 1)
                idx3 = np.random.randint(pop)
                idx4 = np.random.randint(pop)

                x_newpca = U * x_pca[idx1, :] + (1 - U) * (
                        x_pca[j, :] * r1 + x_pca[idx2, :] * (1 - r1) +
                        r * (x_pca[idx3, :] - x_pca[idx4, :]) +
                        (1 - r) * (x_pca[idx3, :] - x_pca[idx4, :])
                )
                x_new[j, :] = x_newpca @ V.T

                # 边界修复
                for k in range(dim):
                    if x_new[j, k] < lb[k]:
                        x_new[j, k] = lb[k] + np.random.rand() * (ub[k] - lb[k])
                    elif x_new[j, k] > ub[k]:
                        x_new[j, k] = lb[k] + np.random.rand() * (ub[k] - lb[k])

                # 计算新适应度
                fitness_new[j] = fobj(x_new[j, :])

                # 如果更好，则更新
                if fitness_new[j] < fitness[j]:
                    x[j, :] = x_new[j, :].copy()
                    fitness[j] = fitness_new[j]
                    a1 += 1
            else:
                # 非精英个体更新 (在原始空间)
                idx1 = np.random.randint(j + 1)
                idx2 = np.random.randint(j + 1)
                idx3 = np.random.randint(pop)
                idx4 = np.random.randint(pop)

                # 生成新解（原始空间）
                x_new[j, :] = U * x[idx1, :] + (1 - U) * (
                    x[j, :] * r1 + x[idx2, :] * (1 - r1) +
                    r * (x[idx3, :] - x[idx4, :]) +
                    (1 - r) * (x[idx3, :] - x[idx4, :])
                )

                # 边界修复
                for k in range(dim):
                    if x_new[j, k] < lb[k]:
                        x_new[j, k] = lb[k] + np.random.rand() * (ub[k] - lb[k])
                    elif x_new[j, k] > ub[k]:
                        x_new[j, k] = lb[k] + np.random.rand() * (ub[k] - lb[k])

                # 计算新适应度
                fitness_new[j] = fobj(x_new[j, :])

                # 如果更好，则更新
                if fitness_new[j] < fitness[j]:
                    x[j, :] = x_new[j, :].copy()
                    fitness[j] = fitness_new[j]
                    a2 += 1

        # 更新 K（精英比例）
        K = a1 / (a1 / K + a2 / (1 - K))
        K = np.clip(K, 0.3, 0.7)  # 限制在 [0.3, 0.7]
        kp = int(round(K * pop))
        KP = np.random.permutation(pop)[:kp]  # 重新选择精英个体

        # 按适应度排序
        sorted_indices = np.argsort(fitness)
        x = x[sorted_indices, :]
        fitness = fitness[sorted_indices]

        # 更新全局最优
        if fitness[0] < fbest:
            fbest = fitness[0]
            sbest = x[0, :].copy()

        fbest_hist[i] = fbest
        search_hist[i * pop:(i + 1) * pop, :] = x
        #print(f"Debug: x.shape = {x.shape}, V.shape = {V.shape}, x_pca.shape = {x_pca.shape}, U.shape = {U.shape}")

    return fbest, sbest, fbest_hist, search_hist

def initialization(SearchAgents_no, dim, ub, lb):
    """
    初始化种群位置
    :param SearchAgents_no: 种群大小
    :param dim: 维度
    :param ub: 上界 (标量或数组)
    :param lb: 下界 (标量或数组)
    :return: 初始化位置矩阵 [SearchAgents_no, dim]
    """
    if len(ub) == 1:
        Positions = np.random.rand(SearchAgents_no, dim) * (ub[0] - lb[0]) + lb[0]
    else:
        Positions = np.zeros((SearchAgents_no, dim))
        for i in range(dim):
            ub_i = ub[i]
            lb_i = lb[i]
            Positions[:, i] = np.random.rand(SearchAgents_no) * (ub_i - lb_i) + lb_i
    return Positions

# ------------------------ CCO 优化器封装为用于参数优化的函数 ------------------------
def cco_optimizer(objective_func, search_space, num_agents, max_iter):
    """
    使用 CCO 优化器优化目标函数
    :param objective_func: 目标函数，接收参数字典
    :param search_space: 参数搜索空间字典 {param_name: (lower, upper)}
    :param num_agents: 种群大小
    :param max_iter: 最大迭代次数
    :return: 最优参数, 最优适应度, 收敛曲线
    """
    params_list = list(search_space.keys())
    num_params = len(params_list)

    # 初始化种群位置
    agents = []
    for _ in range(num_agents):
        agent = {}
        for param in params_list:
            agent[param] = np.random.uniform(search_space[param][0], search_space[param][1])
        agents.append(agent)

    # 计算初始适应度
    fitness = [objective_func(**agent) for agent in agents]
    best_idx = np.argmin(fitness)
    best_agent = agents[best_idx].copy()
    best_fitness = fitness[best_idx]

    # CCO 主循环
    convergence_curve = []
    for t in range(max_iter):
        # 转换为数组形式以便 CCO 算法处理
        x = np.array([[agent[param] for param in params_list] for agent in agents])
        lb = np.array([search_space[param][0] for param in params_list])
        ub = np.array([search_space[param][1] for param in params_list])

        # 定义目标函数适配器（接受数组输入）
        def fobj(x_i):
            agent_dict = dict(zip(params_list, x_i))
            return objective_func(**agent_dict)

        # 执行 CCO 优化一步
        fbest, sbest, fbest_hist, search_hist = CCO(pop=num_agents, iter=1, lb=lb, ub=ub, dim=num_params, fobj=fobj)

        # 更新种群
        for i in range(num_agents):
            agents[i] = dict(zip(params_list, search_hist[i, :]))

        # 更新适应度
        fitness = [objective_func(**agent) for agent in agents]
        best_idx = np.argmin(fitness)
        if fitness[best_idx] < best_fitness:
            best_agent = agents[best_idx].copy()
            best_fitness = fitness[best_idx]

        convergence_curve.append(best_fitness)
        print(f"Iteration {t + 1}/{max_iter}, Best Fitness: {best_fitness:.6f}")

    return best_agent, best_fitness, convergence_curve

# ------------------------ 主流程 ------------------------
if __name__ == "__main__":
    df = pd.read_csv('data\\test_data_多变量.csv', encoding='gbk')
    data_dim = df[df.columns.drop('date')].shape[1]
    data_target = df['Target']
    data = df[df.columns.drop('date')]

    df_stamp = df[['date']]
    df_stamp['date'] = pd.to_datetime(df_stamp.date)
    data_stamp = time_features(df_stamp, timeenc=1, freq='D')

    scaler = MinMaxScaler()
    data_inverse = scaler.fit_transform(np.array(data))

    data_length = len(data_inverse)
    train_set = 0.8

    data_train = data_inverse[:int(train_set * data_length), :]
    data_train_mark = data_stamp[:int(train_set * data_length), :]
    data_test = data_inverse[int(train_set * data_length):, :]
    data_test_mark = data_stamp[int(train_set * data_length):, :]

    n_feature = data_dim

    window = 10
    length_size = 1
    batch_size =64

    train_loader, x_train, y_train, x_train_mark, y_train_mark = tslib_data_loader(window, length_size, batch_size,
                                                                                   data_train, data_train_mark)
    test_loader, x_test, y_test, x_test_mark, y_test_mark = tslib_data_loader(window, length_size, batch_size,
                                                                              data_test, data_test_mark)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


    def objective_function(learning_rate, d_ff, d_model):
        class Config:
            def __init__(self):
                self.seq_len = window
                self.label_len = int(window / 2)
                self.pred_len = length_size
                self.freq = 'd'
                self.batch_size = batch_size
                self.num_epochs = 1
                self.learning_rate = learning_rate
                self.stop_ratio = 0.2
                self.dec_in = data_dim
                self.enc_in = data_dim
                self.c_out =100
                d_model_int = int(d_model)
                self.d_model = d_model_int if d_model_int % 2 == 0 else d_model_int + 1  # 确保是偶数
                self.dropout = 0.1
                self.e_layers = 2
                self.d_layers = 1
                self.d_ff = int(d_ff)
                self.factor = 5
                self.n_heads = 8
                self.activation = 'gelu'
                self.channel_independence = 0
                self.top_k = 5
                self.num_kernels = 6
                self.distil = 1
                self.embed = 'timeF'
                self.output_attention = 0
                self.task_name = 'short_term_forecast'
                self.moving_avg = window - 1
                self.kernel = 6
                self.features = 'M'
                self.alpha = 1
                self.beta = 1
                self.patch_len = 7
                self.use_norm = 1
        config = Config()
        net = PatchTST.Model(config).to(device)
        criterion = nn.MSELoss().to(device)
        optimizer = optim.Adam(net.parameters(), lr=learning_rate)

        _, _, final_loss = model_train(
            net, train_loader, length_size,
            optimizer, criterion, config.num_epochs,
            device, print_train=False
        )

        return final_loss


    search_space = {
        'learning_rate': (0.0001, 0.01),
        'd_ff': (32, 128),
        'd_model': (32, 128)
    }

    print("Starting CCO optimization...")
    best_params, best_fitness, convergence_curve = cco_optimizer(
        objective_function,
        search_space,
        num_agents=6,
        max_iter=30
    )

    print(f"Optimization finished. Best params: {best_params}, Best fitness (loss): {best_fitness:.6f}")


    class FinalConfig:
        def __init__(self):
            self.seq_len = window
            self.label_len = int(window / 2)
            self.pred_len = length_size
            self.freq = 'd'
            self.batch_size = batch_size
            self.num_epochs = 100
            self.learning_rate = best_params['learning_rate']
            print(f'最佳的学习率为：{self.learning_rate}')
            self.stop_ratio = 0.2
            self.dec_in = data_dim
            self.enc_in = data_dim
            self.c_out = 1
            d_model_int = int(best_params['d_model'])
            self.d_model = d_model_int if d_model_int % 2 == 0 else d_model_int + 1  # 确保是偶数
            print(f'最佳的d_model为：{self.d_model}')
            self.n_heads=8
            self.dropout = 0.1
            self.e_layers = 2
            self.d_layers = 1
            self.d_ff = int(best_params['d_ff'])
            print(f'最佳的d_ff为：{self.d_ff}')
            self.factor = 5
            self.activation = 'gelu'
            self.channel_independence = 0
            self.kernel = 3
            self.features = 'M'
            self.alpha = 1
            self.beta = 1
            self.top_k = 5
            self.num_kernels = 6
            self.distil = 1
            self.embed = 'timeF'
            self.output_attention = 0
            self.task_name = 'short_term_forecast'
            self.moving_avg = window - 1
            self.patch_len = 7 #不要超过window
            self.use_norm = 1

    final_config = FinalConfig()
    final_model = PatchTST.Model(final_config).to(device)
    criterion = nn.MSELoss().to(device)
    optimizer = optim.Adam(final_model.parameters(), lr=final_config.learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=int(0.25 * final_config.num_epochs)
                                  )

    print("Training final model with optimized parameters...")
    trained_model, train_loss, _ = model_train(
        final_model, train_loader, length_size,
        optimizer, criterion, final_config.num_epochs,
        device, print_train=True
    )

    trained_model.eval()
    pred = trained_model(x_test.to(device), x_test_mark.to(device), y_test.to(device), y_test_mark.to(device))
    true = y_test[:, -length_size:, -1:].detach().cpu()
    pred = pred.detach().cpu()

    true = true[:, :, -1]
    pred = pred[:, :, -1]

    y_data_test_inverse = scaler.fit_transform(np.array(data_target).reshape(-1, 1))
    pred_uninverse = scaler.inverse_transform(pred[:, -1:])
    true_uninverse = scaler.inverse_transform(true[:, -1:])

    true, pred = true_uninverse, pred_uninverse

    df_eval = cal_eval(true, pred)
    print(df_eval)

    df_pred_true = pd.DataFrame({'Predict': pred.flatten(), 'Real': true.flatten()})
    df_pred_true.plot(figsize=(12, 4))
    plt.title('PatchTST with CCO Optimization Result')
    plt.show()

    result_df = pd.DataFrame({'真实值': true.flatten(), '预测值': pred.flatten()})
    result_df.to_csv('CCO+MKAN+改进PatchTST真实值和预测值.csv', index=False, encoding='utf-8')
    print('真实值和预测值已保存到results.csv文件中。')

    plt.figure(figsize=(10, 6))
    plt.plot(convergence_curve)
    plt.title('CCO Convergence Curve')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.grid(True)
    plt.savefig('迭代曲线图')
    plt.show()
