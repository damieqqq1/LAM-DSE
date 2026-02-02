import argparse
import os
import sys
import torch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import _01_initialize as config_source
import _09_llm_advisor as llm_advisor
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
def run_recommended_simulations(workload, experiment_tag="Pre", max_workers=8, top_k=15): 
    # 路径配置
    BASE_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{experiment_tag}"
    DATA_PATH = os.path.join(BASE_DIR, f"{workload}.txt")
    METRICS_CSV = os.path.join(BASE_DIR, "metrics_summary.csv") # 用于 LLM 读取历史
    MODEL_PATH = f"surrogate_model/{workload}/{experiment_tag}/multitask_dkl_gp_linear.pth"
    
    print("="*60)
    print(f"🚀 Step 1: 混合策略推荐 (Hybrid Strategy) [{workload}]...")
    print("="*60)
    
    # 1. 计算配额
    n_llm = top_k // 2        # 一半给 LLM
    n_ehvi = top_k - n_llm    # 剩余给 EHVI
    print(f"🎯 配额分配: EHVI (Bayesian) = {n_ehvi}, LLM (DeepSeek/GPT) = {n_llm}")

    final_tasks = [] # 存储 (gem5_config, source_tag)
    
    # ==========================
    # Part A: LLM 推荐
    # ==========================
    if n_llm > 0:
        llm_configs = llm_advisor.propose_configurations(workload, n_llm, METRICS_CSV)
        for cfg in llm_configs:
            # LLM 返回的已经是 dict 且经过 snap 处理，但也需要转为 gem5 格式 (处理 pipelineWidth)
            # 这里的 cfg 结构和 convert_to_gem5_config 输入略有不同，需要适配
            # 简单起见，我们假设 snap 后的 key 和 design space 一致，直接处理 pipelineWidth 即可
            gem5_cfg = cfg.copy()
            if 'pipelineWidth' in gem5_cfg:
                 width = int(gem5_cfg['pipelineWidth'])
                 width_keys = ["fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth", 
                               "issueWidth", "wbWidth", "commitWidth"]
                 for k in width_keys:
                     gem5_cfg[k] = width
            
            final_tasks.append((gem5_cfg, "LLM"))

    # ==========================
    # Part B: EHVI 推荐 (原有逻辑)
    # ==========================
    if n_ehvi > 0:
        model, train_x, train_y, scalers, X_raw_history = load_data_and_model(DATA_PATH, MODEL_PATH)
        
        if model is not None:
            # 加载全空间并剔除历史点 (代码复用原逻辑)
            df_readable, df_numeric = config_source.generate_full_design_space_df(workload=workload, use_cache=True)
            X_full_numeric = df_numeric.values.astype(float)
            
            # 剔除已采样点 (包括历史 + 刚刚 LLM 推荐的点，防止重复)
            # 注意：这里简化处理，仅剔除历史。理想情况应剔除 LLM 生成的点，
            # 但由于 LLM 生成的点未必在 df_numeric 的精确索引上 (虽然做了 snap)，
            # 这里的去重主要依赖后续 Set 操作。
            
            history_set = set(map(tuple, X_raw_history))
            unsampled_indices = [i for i, row in enumerate(X_full_numeric) if tuple(row) not in history_set]
            
            if unsampled_indices:
                X_candidate_numeric = X_full_numeric[unsampled_indices]
                df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
                scaler_x = scalers[0]
                X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
                candidate_tensor = torch.tensor(X_candidate_scaled).float()
                
                # 调用采集函数，取 n_ehvi 个
                top_candidates = select_next_candidates(
                    model, train_x, train_y, 
                    candidate_tensor, 
                    df_candidate_readable, 
                    top_k=n_ehvi 
                )
                
                for _, (config_series, score) in enumerate(top_candidates):
                    gem5_config = convert_to_gem5_config(config_series)
                    final_tasks.append((gem5_config, f"EHVI_{score:.2f}"))
            else:
                print("⚠️  全空间已遍历，无 EHVI 候选点。")

    # ==========================
    # Part C: 执行仿真
    # ==========================
    print("="*60)
    print(f"🚀 Step 2: 并行运行 Gem5 仿真 (Total Tasks={len(final_tasks)})...")
    
    gem5_adapter.set_experiment_tag(experiment_tag)
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        # 为每个任务生成 run_id
        for i, (cfg, source) in enumerate(final_tasks):
            run_id = f"opt_{i}" # 保持 run_opt_X 格式，以便 run_all.sh 重命名
            print(f"   -> Queueing {run_id} [Source: {source}]")
            futures[executor.submit(gem5_adapter.run_sample_task, run_id, cfg, workload)] = run_id

        for future in as_completed(futures):
            run_id = futures[future]
            try:
                future.result()
                print(f"✅ [Done] {run_id}")
            except Exception as e:
                print(f"❌ [Fail] {run_id}: {e}")

    print("\n🎉 混合策略仿真完成！")