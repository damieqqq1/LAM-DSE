import torch
import gpytorch
import pandas as pd
import numpy as np
import argparse
import os
from torch import nn
from gpytorch.priors import GammaPrior
from sklearn.preprocessing import StandardScaler, MinMaxScaler
# [新增] 引入 BoTorch 的接口类
from botorch.models.gpytorch import GPyTorchModel
# ==========================
# 1. 数据加载与预处理
# ==========================
def load_data(file_path):
    try:
        # 假设 TXT 格式为: [Vector... CPI IPC Power Area]
        data = pd.read_csv(file_path, header=None, sep=r'\s+|,\s*', engine='python')
    except:
        print("Error: 无法读取数据")
        return None, None
    # 1. 修改特征截取逻辑：明确只取前 26 列
    # 这样无论后面有多少个指标，输入特征永远是那 26 个参数
    X_raw = data.iloc[:, :26].values
    
    # 标签 y (同时取 CPI 和 Power，即倒数第4列和倒数第2列)
    # 注意：论文是 Clock Cycles 和 Power，这里的最后一列是 Area
    y_raw = data.iloc[:, [-4, -2]].values  
    
    # 归一化 X
    scaler_x = MinMaxScaler()
    X_scaled = scaler_x.fit_transform(X_raw)
    
    # 标准化 y (对多列分别标准化)
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y_raw)

    return torch.tensor(X_scaled).float(), torch.tensor(y_scaled).float()

# ==========================
# 2. 定义特征提取器 (Deep Kernel)
# ==========================
class LargeFeatureExtractor(torch.nn.Sequential):
    def __init__(self, data_dim:int, output_dim:int):
        super(LargeFeatureExtractor, self).__init__()
        # self.add_module('linear1', nn.Linear(data_dim, 1000))
        # self.add_module('relu1', nn.ReLU())
        # self.add_module('linear2', nn.Linear(1000, 500))
        # self.add_module('relu2', nn.ReLU())
        # self.add_module('linear3', nn.Linear(500, 50))
        # self.add_module('relu3', nn.ReLU())
        # self.add_module("linear4", nn.Linear(50, output_dim)) #output_dim在BOOM-Explorer中设为6

        self.add_module('linear1', nn.Linear(data_dim, 64))
        self.add_module('relu1', nn.ReLU())
        self.add_module('linear2', nn.Linear(64, 32))
        self.add_module('relu2', nn.ReLU())
        self.add_module("linear3", nn.Linear(32, output_dim)) #output_dim在BOOM-Explorer中设为6
# ==========================
# 3. 多任务 DKL-GP 模型
# ==========================
class MultitaskGPModel(gpytorch.models.ExactGP, GPyTorchModel):
    def __init__(self, train_x, train_y, likelihood, output_dim=8, rank=1):
        super(MultitaskGPModel, self).__init__(train_x, train_y, likelihood)
        
        # [新增]: 显式告诉 BoTorch 这个模型有多少个输出任务 (CPI 和 Power，共2个)
        self._num_outputs = 2 
        
        # 1. 特征提取器
        self.feature_extractor = LargeFeatureExtractor(
            data_dim=train_x.size(-1), 
            output_dim=output_dim
        )
        
        # 2. 均值模块
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.LinearMean(input_size=output_dim), 
            num_tasks=2
        )
        
        # 3. 协方差模块
        base_kernel = gpytorch.kernels.ScaleKernel(
            base_kernel=gpytorch.kernels.MaternKernel(
                nu=2.5, 
                ard_num_dims=output_dim, 
                lengthscale_prior=GammaPrior(3.0, 6.0)
            ),
            outputscale_prior=GammaPrior(2.0, 0.15)
        )
        
        self.covar_module = gpytorch.kernels.MultitaskKernel(
            base_kernel, 
            num_tasks=2, 
            rank=rank
        )

    def forward(self, x):
        projected_x = self.feature_extractor(x)
        mean_x = self.mean_module(projected_x)
        covar_x = self.covar_module(projected_x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)

# ==========================
# 4. 训练流程
# ==========================
def train_model():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="ORt", help="Experiment directory tag")

    args = parser.parse_args()
    
    workload = args.workload
    tag = args.experiment_tag
    DATASET_PATH = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{tag}/{workload}.txt"
    # 模型路径带上 workload 前缀
    MODEL_DIR = f"surrogate_model/{workload}/{tag}"
    os.makedirs(MODEL_DIR, exist_ok=True)
    MODEL_PATH = os.path.join(MODEL_DIR, f"multitask_dkl_gp_linear.pth")

    train_x, train_y = load_data(DATASET_PATH)
    
    if train_x is None or len(train_x) == 0:
        print("❌ 训练数据为空，跳过训练。")
        return

    GP_INPUT_DIM = 6

    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=2,
        noise_prior=gpytorch.priors.GammaPrior(1.1, 0.05)
    )
    
    model = MultitaskGPModel(train_x, train_y, likelihood, output_dim=GP_INPUT_DIM)

    model.train()
    likelihood.train()

    # 原代码
    # optimizer = torch.optim.Adam([{'params': model.parameters()}], lr=0.001)

    # 【修改建议】加入 weight_decay (L2 正则化)
    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
    ], lr=0.001, weight_decay=1e-4) # 推荐值 1e-4 或 1e-3

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    print(f"Start Training Multi-task DKL-GP for [{workload}]...")
    training_iter = 1000
    
    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y)
        loss.backward()
        if (i+1) % 100 == 0:
            print(f'Iter {i+1}/{training_iter} - Loss: {loss.item():.3f}')
        optimizer.step()

    print("Training Complete.")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ 模型已保存: {MODEL_PATH}")

if __name__ == "__main__":
    train_model()