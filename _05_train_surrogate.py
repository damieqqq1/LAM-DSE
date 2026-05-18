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
# 2. 多任务 DKL-GP 模型
# ==========================
class MultitaskGPModel(gpytorch.models.ExactGP, GPyTorchModel):
    def __init__(self, train_x, train_y, likelihood, rank=1):
        super(MultitaskGPModel, self).__init__(train_x, train_y, likelihood)
        
        self._num_outputs = 2 
        
        # 获取输入维度 (例如 26)
        input_dim = train_x.size(-1)
        
        # 1. 均值模块
        # 标准 GP 通常使用 ConstantMean (常数均值) 或 LinearMean (线性均值)
        # 这里使用 ConstantMean 更稳健，依靠核函数拟合非线性
        self.mean_module = gpytorch.means.MultitaskMean(
            gpytorch.means.ConstantMean(), 
            num_tasks=2
        )
        
        # 2. 协方差模块 (Kernel)
        # 直接在原始 input_dim 上应用 Matern Kernel
        # ard_num_dims=input_dim 允许模型为每个输入特征学习不同的权重 (ARD)
        base_kernel = gpytorch.kernels.ScaleKernel(
            base_kernel=gpytorch.kernels.MaternKernel(
                nu=2.5, 
                ard_num_dims=input_dim, 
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
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultitaskMultivariateNormal(mean_x, covar_x)
# ==========================
# 4. 训练流程
# ==========================
def train_model():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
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

    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=2,
        noise_prior=gpytorch.priors.GammaPrior(1.1, 0.05)
    )
    
    model = MultitaskGPModel(train_x, train_y, likelihood)

    model.train()
    likelihood.train()

    optimizer = torch.optim.Adam([
        {'params': model.parameters()},
    ], lr=0.01) 

    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    print(f"Start Training Multi-task DKL-GP for [{workload}]...")
    training_iter = 150
    
    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y)
        loss.backward()
        if (i+1) % 50 == 0:
            print(f'Iter {i+1}/{training_iter} - Loss: {loss.item():.3f}')
        optimizer.step()

    print("Training Complete.")
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"✅ 模型已保存: {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
