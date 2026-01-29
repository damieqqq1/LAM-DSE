import argparse
import os
import sys
import torch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import _01_initialize as config_source

# ==========================
# 1. 导入模块
# ==========================
# 导入 gem5 适配器 (请确保文件名为 _00_gem5_adapter.py)
import _00_gem5_adapter as gem5_adapter

# 导入采集函数模块中的核心逻辑
from _06_acquisition_function import (
    load_data_and_model,
    select_next_candidates
) 

# ==========================
# 2. 配置与路径
# ==========================
# 这里的路径需与之前保持一致
DATA_PATH = "/home/zhoushijun/framework_PolyBench/result/BoomExplorer/atax/Pre/atax.txt"
MODEL_PATH = "surrogate_model/multitask_dkl_gp_linear.pth"
OUTPUT_BASE = "/home/zhoushijun/sim/gem5/m5out/poly_sim/atax/Pre"

# ==========================
# 3. 参数转换逻辑
# ==========================
def convert_to_gem5_config(bo_config_series):
    """
    将贝叶斯优化推荐的配置 (pandas Series) 转换为 gem5_adapter 需要的字典格式
    """
    cfg = {}
    
    # 提取 Series 中的数据 (转换为原生 Python 类型)
    params = bo_config_series.to_dict()
    
    # --- 1. 处理 Pipeline Width (展开) ---
    # 假设 BO 输出的是 'pipelineWidth'，需要展开为 7 个具体宽度
    if 'pipelineWidth' in params:
        width = int(params['pipelineWidth'])
        # 如果你的 _01 里 pipelineWidth 的值是数字，这里直接转 int
        # 如果 _01 里 pipelineWidth 的值是索引 (0,1,2)，则需要查表。
        # 注意：BO推荐出来的 params 通常是实际值（如果你在 _06 里做了解码），或者是索引。
        # 假设这里拿到的是实际值 [4, 6, 8] 之一。
        width_keys = ["fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth", 
                      "issueWidth", "wbWidth", "commitWidth"]
        for k in width_keys:
            cfg[k] = width
        
    # --- 2. 动态生成 1:1 映射 ---
    # 获取所有参数名
    design_keys = config_source.get_ordered_keys()
    
    # 自动建立映射，假设大多数参数名在 BO 和 Gem5 中是一致的
    for key in design_keys:
        # 跳过已经处理过的特殊参数
        if key == "pipelineWidth":
            continue
            
        if key in params:
            val = params[key]
            # 确保 numpy 类型转为 python原生类型
            if hasattr(val, "item"): 
                val = val.item()
            
            # 直接使用 key 作为 Gem5 的参数名
            cfg[key] = val
    
    return cfg

# ==========================
# 4. 主流程
# ==========================
def run_recommended_simulations(workload, experiment_tag="Pre", max_workers=8, top_k=15): # 新增 tag 参数
    # 动态路径配置 (修改)
    DATA_PATH = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{experiment_tag}/{workload}.txt"
    # 模型路径需与 _05 中保持一致
    MODEL_PATH = f"surrogate_model/{workload}/{experiment_tag}/multitask_dkl_gp_linear.pth"
    # 输出路径
    OUTPUT_BASE = f"/home/zhoushijun/sim/gem5/m5out/poly_sim/{workload}/{experiment_tag}"
    print("="*60)
    print(f"🚀 Step 1: 加载代理模型并获取推荐点 [{workload}]...")
    print("="*60)
    
    # 1. 加载模型
    model, train_x, train_y, scalers, X_raw_history = load_data_and_model(DATA_PATH, MODEL_PATH)
    if model is None:
        print("❌ 模型加载失败，退出。")
        return

    scaler_x = scalers[0]
    
    # =========================================================
    # ✅ [修正点]：加载 剪枝后的设计空间 (Pruned Space) 作为候选池
    # =========================================================
    print(f"⚡ [Strategy] 正在加载全设计空间for {workload}...")
    # 使用 config_source 调用剪枝生成函数
    df_readable, df_numeric = config_source.generate_full_design_space_df(workload=workload, use_cache=True)
    
    X_full_numeric = df_numeric.values.astype(float)
    print(f"ℹ️  候选池大小 (Pruned): {len(X_full_numeric)}")
    
    # 2. 剔除已采样点
    print("正在剔除已采样点...")
    history_set = set(map(tuple, X_raw_history))
    unsampled_indices = []
    for idx, row in enumerate(X_full_numeric):
        if tuple(row) not in history_set:
            unsampled_indices.append(idx)
    
    if not unsampled_indices:
        print("❌ 警告：所有可能的组合都已采样完毕，没有新的候选点。")
        exit()
        
    print(f"已采样: {len(history_set)}, 剩余候选: {len(unsampled_indices)}")
    
    # 3. 准备 Tensor
    X_candidate_numeric = X_full_numeric[unsampled_indices]
    df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
    
    # 使用 scaler 转换 (注意：scaler 是在全空间/历史数据上训练的，这里转换是安全的，因为索引是对齐的)
    X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
    candidate_tensor = torch.tensor(X_candidate_scaled).float()
    
    # 4. 调用采集函数
    top_candidates = select_next_candidates(
        model, train_x, train_y, 
        candidate_tensor, 
        df_candidate_readable, 
        top_k=top_k 
    )
    
    if not top_candidates:
        print("❌ 未能生成候选点。")
        return

    print(f"\n✅ 已获取 {len(top_candidates)} 个推荐设计点。准备仿真...")
    
    tasks = []
    for rank, (config_series, score) in enumerate(top_candidates):
        gem5_config = convert_to_gem5_config(config_series)
        run_id = f"opt_{rank}" 
        tasks.append((run_id, gem5_config, score))

    print("="*60)
    print(f"🚀 Step 2: 并行运行 Gem5 仿真 (Workers={max_workers})...")
    print("="*60)

    gem5_adapter.set_experiment_tag(experiment_tag)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for run_id_str, cfg, score in tasks:
            futures[executor.submit(gem5_adapter.run_sample_task, run_id_str, cfg, workload)] = (run_id_str, score)

        for future in as_completed(futures):
            run_id_str, score = futures[future]
            try:
                future.result()
                print(f"✅ [Done] {run_id_str} (EHVI Score: {score:.4f})")
            except Exception as e:
                print(f"❌ [Fail] {run_id_str}: {e}")

    print("\n🎉 所有推荐点仿真完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run recommended design points")
    parser.add_argument("--workers", type=int, default=16, help="Parallel workers")
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="Pre", help="Experiment directory tag")
    parser.add_argument("--n_samples", type=int, default=15, help="Number of samples per iteration") 
    args = parser.parse_args()
    
    # ✅ [修正] 传递参数
    run_recommended_simulations(
        workload=args.workload, 
        experiment_tag=args.experiment_tag,
        max_workers=args.workers,
        top_k=args.n_samples
    )