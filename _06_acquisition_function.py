import torch
import gpytorch
import pandas as pd
import numpy as np
import time
import argparse
import os
from botorch.acquisition.multi_objective.analytic import ExpectedHypervolumeImprovement
from botorch.utils.multi_objective.box_decompositions.non_dominated import FastNondominatedPartitioning
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# 引用模型定义
from _05_train_surrogate import MultitaskGPModel
# 确保两个文件在同一目录下
import _01_initialize as config_source

# ==========================
# 1. 加载数据与模型
# ==========================
def load_data_and_model(data_path, model_path):
    print(f"Loading data from {data_path}...")
    try:
        data = pd.read_csv(data_path, header=None, sep=r'\s+|,\s*', engine='python')
    except Exception as e:
        print(f"Error: 无法读取数据: {e}")
        return None, None, None, None, None

    # 确保只取前 26 列作为 Design Parameters (与 _04 的逻辑一致)
    design_param_count = 26 
    X_raw = data.iloc[:, :design_param_count].values
    
    # 提取目标值 (Y): CPI 和 Power
    y_raw = data.iloc[:, [-4, -2]].values 
    
    scaler_x = MinMaxScaler()
    X_scaled = scaler_x.fit_transform(X_raw)
    
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y_raw)
    
    train_x = torch.tensor(X_scaled).float()
    train_y = torch.tensor(y_scaled).float()

    likelihood = gpytorch.likelihoods.MultitaskGaussianLikelihood(
        num_tasks=2,
        noise_prior=gpytorch.priors.GammaPrior(1.1, 0.05)
    )
    
    model = MultitaskGPModel(train_x, train_y, likelihood)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        state_dict = torch.load(model_path)
    else:
        state_dict = torch.load(model_path, map_location='cpu')
        
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    likelihood.eval()
    
    print(f"Model loaded on {device}")
    return model, train_x, train_y, (scaler_x, scaler_y), X_raw

# ==========================
# 2. 计算参考点
# ==========================
def get_reference_point(train_y):
    # 目标: Minimize(CPI, Power) -> Maximize(-CPI, -Power)
    # 取 -train_y 的最小值 (即原始 y 最大值的负数) 并略微放宽
    ref_point = -train_y.max(dim=0)[0] 
    ref_point[0] = ref_point[0] - 1.5 
    ref_point[1] = ref_point[1] - 0.5 
    return ref_point

# ==========================
# 3. 核心：EIPV 采集函数 (逻辑修改版)
# ==========================
def select_next_candidates(model, train_x, train_y, candidate_tensor, candidate_df, top_k=15):
    """
    此函数支持基于 cpu-clock 的分层采样，负责计算 EIPV 并返回Top-K个候选点。
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_x = train_x.to(device)
    train_y = train_y.to(device)
    # 强制 candidate_tensor 留在 CPU
    candidate_tensor = candidate_tensor.cpu()
    print(f"开始计算 EIPV (Candidates Pool Size: {len(candidate_tensor)})...")
    
    # 构建非支配分区
    partitioning = FastNondominatedPartitioning(
        ref_point=get_reference_point(train_y),
        Y=-train_y 
    )
    
    acq_func = ExpectedHypervolumeImprovement(
        model=model,
        ref_point=get_reference_point(train_y),
        partitioning=partitioning,
    )
    
    BATCH_SIZE = 4096
    acq_values = []
    
    # 分批计算 EHVI
    t_start = time.time()
    with torch.no_grad():
        num_batches = (len(candidate_tensor) + BATCH_SIZE - 1) // BATCH_SIZE
        
        for i in range(num_batches):
            start_idx = i * BATCH_SIZE
            end_idx = min((i + 1) * BATCH_SIZE, len(candidate_tensor))
            
            # 【关键修正 C】在 CPU 切片，只把这一小块搬运到 GPU
            batch_x_cpu = candidate_tensor[start_idx : end_idx]
            batch_x_gpu = batch_x_cpu.to(device)
            
            # 计算并立即移回 CPU
            val = acq_func(batch_x_gpu.unsqueeze(1))
            acq_values.append(val.cpu())
            
            # 【关键修正 D】主动释放显存
            del batch_x_gpu
            del val
            # 定期清理缓存 (可选，每 50 轮清理一次以防碎片化)
            if i % 50 == 0:
                torch.cuda.empty_cache()
            
            if (i + 1) % 100 == 0: # 减少打印频率
                elapsed = time.time() - t_start
                current_progress = (i + 1) / num_batches
                print(f"      进度: {current_progress*100:.1f}% | 已耗时: {elapsed:.1f}s")

    all_acq_values = torch.cat(acq_values)
    print(f"⏱️ EHVI 计算耗时: {time.time() - t_start:.2f} 秒")

    # 筛选 Top-K
    # =========================================================================
    # [修改开始]：替换原本的全局 topk 逻辑，改为分层采样 (加入轮询防截断机制)
    # =========================================================================
    print(f"✅ [Strategy] 正在进行基于 cpu-clock 的分层采样 (Top-{top_k})...")

    # 1. 准备数据：将分数与 DataFrame 结合以便分组
    scores_np = all_acq_values.cpu().numpy()
    pool_df = candidate_df.copy()
    pool_df['acq_score'] = scores_np
    pool_df['original_idx'] = pool_df.index  # 记录原始索引以便回溯
    
    final_candidates = []
    selected_indices = set()

    # 2. 检查 cpu-clock 列是否存在
    if 'cpu-clock' in pool_df.columns:
        groups = pool_df.groupby('cpu-clock')
        num_groups = len(groups)
        
        # 3. 计算每个组应分配的名额 (均匀分配)
        if num_groups > 0:
            k_per_group = top_k // num_groups  # 基础分配，例如 25 // 5 = 5
            print(f"      检测到 {num_groups} 个时钟分区，每组预分配: {k_per_group} 个")

            temp_groups_items = []
            
            # 4. 遍历每个分组，选取组内 EIPV 最高的点并暂存
            for clock_val, group_data in groups:
                sorted_group = group_data.sort_values(by='acq_score', ascending=False)
                n_pick = min(k_per_group, len(sorted_group))
                picks = sorted_group.head(n_pick)
                
                group_list = []
                for _, row in picks.iterrows():
                    idx = int(row['original_idx'])
                    score = row['acq_score']
                    group_list.append((candidate_df.iloc[idx], score, idx))
                temp_groups_items.append(group_list)
                
            # --- 关键修正：采用 Round-Robin (轮询交替) 方式合并 ---
            # 保证各个组的第 1 名先加入，然后是第 2 名... 防止被外部截断时某个组全军覆没
            max_len = max([len(g) for g in temp_groups_items]) if temp_groups_items else 0
            for i in range(max_len):
                for g in temp_groups_items:
                    if i < len(g):
                        row_data, score, idx = g[i]
                        final_candidates.append((row_data, score))
                        selected_indices.add(idx)
    else:
        print("⚠️ 警告：未找到 'cpu-clock' 列，降级为全局 Top-K 选择。")

    # 5. 填充剩余名额 (Remainder)
    num_needed = top_k - len(final_candidates)
    if num_needed > 0:
        print(f"      正在从全局候选池补充剩余 {num_needed} 个名额...")
        remaining_pool = pool_df[~pool_df['original_idx'].isin(selected_indices)]
        remaining_sorted = remaining_pool.sort_values(by='acq_score', ascending=False)
        fillers = remaining_sorted.head(num_needed)
        
        for _, row in fillers.iterrows():
            idx = int(row['original_idx'])
            score = row['acq_score']
            final_candidates.append((candidate_df.iloc[idx], score))
    
    return final_candidates
# ==========================
# 主流程
# ==========================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=str, required=True)
    args = parser.parse_args()
    
    workload = args.workload
    DATA_PATH = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/Pre/{workload}.txt"
    MODEL_PATH = f"surrogate_model/{workload}_multitask_dkl_gp_linear.pth"
    
    print(f"启动 Acquisition Function ({workload})")
    
    model, train_x, train_y, scalers, X_raw_history = load_data_and_model(DATA_PATH, MODEL_PATH)
    if model is not None:
        scaler_x = scalers[0]
        
        # 2. 调用带缓存功能的生成函数
        print("⚡ [Strategy] 使用全空间进行采样...")
        # 这里会优先读取 design_space_full.parquet，速度极快
        df_readable, df_numeric = config_source.generate_full_design_space_df(workload=workload, use_cache=True)
        
        X_full_numeric = df_numeric.values.astype(float)
        
        # 3. [关键步骤] 剔除已采样点 (Filter Sampled Points)
        print("正在剔除已采样点...")
        
        # 将 numpy 数组转换为 tuple set 方便快速查找
        history_set = set(map(tuple, X_raw_history))
        
        # 找出所有未在 history 中的索引
        unsampled_indices = []
        for idx, row in enumerate(X_full_numeric):
            if tuple(row) not in history_set:
                unsampled_indices.append(idx)
        
        if not unsampled_indices:
            print("❌ 警告：所有可能的组合都已采样完毕，没有新的候选点。")
            exit()
            
        print(f"全空间大小: {len(X_full_numeric)}, 已采样: {len(history_set)}, 剩余候选: {len(unsampled_indices)}")
        
        # 仅保留未采样的数据作为 candidate
        X_candidate_numeric = X_full_numeric[unsampled_indices]
        df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
        
        # 归一化候选点 (使用训练时的 scaler)
        X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
        candidate_tensor = torch.tensor(X_candidate_scaled).float()
        
        # 4. 调用采集函数进行推荐
        top_candidates = select_next_candidates(
            model, train_x, train_y, 
            candidate_tensor,       # 过滤后的 Tensor
            df_candidate_readable,  # 对应的可读 DataFrame
            top_k=15
        )
        
        # 5. 打印结果
        if top_candidates:
            print("\n" + "="*80)
            print(f"🎉 推荐设计点 (按 EHVI 排序)")
            print("="*80)
            
            for rank, (best_config, score) in enumerate(top_candidates):
                print(f"\n🔹 [Rank {rank+1}] EHVI Score: {score:.6f}")
                print("-" * 40)
                
                # --- 生成 se.py 运行命令 ---
                # 处理 pipelineWidth 宏
                width = int(best_config['pipelineWidth'])
                
                # 处理分支预测器名称映射
                bp_map = {0: "BiModeBP", 1: "TournamentBP"}
                # df_readable 里如果是字符串则直接用，如果是索引则映射，这里generate生成的是字符串
                bp_str = best_config['branchPred_type'] 
                
                se_args = {
                    "--cpu-clock": best_config['cpu-clock'],
                    "--fetchWidth": width,
                    "--decodeWidth": width,
                    "--renameWidth": width,
                    "--dispatchWidth": width,
                    "--issueWidth": width,
                    "--wbWidth": width,
                    "--commitWidth": width,
                    "--fetchBufferSize": int(best_config['fetchBufferSize']),
                    "--fetchQueueSize": int(best_config['fetchQueueSize']),
                    "--branchPred_type": bp_str,
                    "--branchPred_globalPredictorSize": int(best_config['branchPred_globalPredictorSize']),
                    "--branchPred_choicePredictorSize": int(best_config['branchPred_choicePredictorSize']),
                    "--branchPred_ras_numEntries": int(best_config['branchPred_ras_numEntries']),
                    "--branchPred_btb_numEntries": int(best_config['branchPred_btb_numEntries']),
                    "--numROBEntries": int(best_config['numROBEntries']),
                    "--numPhysIntRegs": int(best_config['numPhysIntRegs']),
                    "--numPhysFloatRegs": int(best_config['numPhysFloatRegs']),
                    "--numIQEntries": int(best_config['numIQEntries']),
                    "--LQEntries": int(best_config['LQEntries']),
                    "--SQEntries": int(best_config['SQEntries']),
                    "--IntALU": int(best_config['IntALU']),
                    "--IntMultDiv": int(best_config['IntMultDiv']),
                    "--FpALU": int(best_config['FpALU']),
                    "--FpMultDiv": int(best_config['FpMultDiv']),
                    "--cacheline_size": int(best_config['cacheline_size']),
                    "--l1i_size": best_config['l1i_size'],
                    "--l1i_assoc": int(best_config['l1i_assoc']),
                    "--l1d_size": best_config['l1d_size'],
                    "--l1d_assoc": int(best_config['l1d_assoc']),
                    "--l2_size": best_config['l2_size'],
                    "--l2_assoc": int(best_config['l2_assoc']),
                }
                
                cmd_str = " ".join([f"{k}={v}" for k, v in se_args.items()])
                print(f"Command: python se.py ... {cmd_str}")