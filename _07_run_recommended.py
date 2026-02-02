# ==========================
# 1. 导入模块
# ==========================
import argparse
import os
import sys
import torch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import _01_initialize as config_source
import _09_llm_advisor as llm_advisor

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

def get_config_signature(cfg_dict):
    """
    将配置字典转换为可哈希的 tuple，用于集合去重。
    忽略 pipelineWidth 宏，只关注底层参数，或者直接使用 26 个核心参数。
    这里简单起见，对所有键值对排序后转 tuple。
    """
    # 过滤掉非设计空间的键 (如 'pipelineWidth' 宏本身, 或其他 metadata)
    # 为了稳健，我们只取 design_space_keys 里的内容
    ordered_keys = config_source.get_ordered_keys()
    sig = []
    for k in ordered_keys:
        # 处理 pipelineWidth 特例：如果 cfg 里只有 fetchWidth 等展开项，
        # 需要确保能对应上。或者我们直接存储展开后的所有值。
        # 最简单的方法：如果有 fetchWidth，就用 fetchWidth 的值作为 pipelineWidth 的代表
        if k == 'pipelineWidth':
            val = cfg.get('fetchWidth', cfg.get('pipelineWidth', 0))
        else:
            val = cfg.get(k, 0)
        sig.append(str(val)) # 转字符串统一格式
    return tuple(sig)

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
    METRICS_CSV = os.path.join(BASE_DIR, "metrics_summary.csv") 
    MODEL_PATH = f"surrogate_model/{workload}/{experiment_tag}/multitask_dkl_gp_linear.pth"
    
    print("="*60)
    print(f"🚀 Step 1: 混合策略推荐 (Hybrid Strategy) [{workload}]...")
    print("="*60)

    # === 1. 构建历史去重集合 (Global History Set) ===
    # 从 metrics_summary.csv 读取所有已完成的 Run
    history_signatures = set()
    if os.path.exists(METRICS_CSV):
        try:
            df_hist = pd.read_csv(METRICS_CSV)
            # 将每一行转为指纹
            for _, row in df_hist.iterrows():
                # row 是 Series，可以直接转 dict
                history_signatures.add(get_config_signature(row.to_dict()))
            print(f"📚 已加载 {len(history_signatures)} 条历史记录用于去重。")
        except Exception as e:
            print(f"⚠️ 读取历史记录失败: {e}")

    # 用于本轮去重 (防止 LLM 和 EHVI 推荐一样的，或 LLM 内部重复)
    current_batch_signatures = set()
    final_tasks = [] 

    # === 2. 计算配额 ===
    n_llm = top_k // 2        
    n_ehvi = top_k - n_llm    
    print(f"🎯 配额分配: EHVI = {n_ehvi}, LLM = {n_llm}")

    # ==========================
    # Part A: LLM 推荐
    # ==========================
    if n_llm > 0:
        # 尝试多请求一点点 (n_llm + 2)，以防被去重删掉
        llm_configs = llm_advisor.propose_configurations(workload, n_llm + 2, METRICS_CSV)
        
        added_count = 0
        for cfg in llm_configs:
            if added_count >= n_llm: break
            
            # 1. 预处理 config (展开 pipelineWidth)
            gem5_cfg = cfg.copy()
            if 'pipelineWidth' in gem5_cfg:
                 width = int(gem5_cfg['pipelineWidth'])
                 width_keys = ["fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth", 
                               "issueWidth", "wbWidth", "commitWidth"]
                 for k in width_keys:
                     gem5_cfg[k] = width
            
            # 2. 去重检查 (Fix Risk 2)
            sig = get_config_signature(gem5_cfg)
            
            if sig in history_signatures:
                print(f"   🚫 [Duplicate-History] LLM 推荐了已探索过的点，跳过。")
                continue
            if sig in current_batch_signatures:
                print(f"   🚫 [Duplicate-Batch] LLM 推荐了重复点，跳过。")
                continue
                
            # 3. 通过检查，加入队列
            final_tasks.append((gem5_cfg, "LLM"))
            current_batch_signatures.add(sig)
            added_count += 1
            
        print(f"   -> 实际采纳 LLM 配置: {added_count} 个")
        
        # 如果 LLM 没填满配额，把名额还给 EHVI
        remaining_slots = n_llm - added_count
        if remaining_slots > 0:
            print(f"   ⚠️ LLM 未填满配额，{remaining_slots} 个名额流转给 EHVI。")
            n_ehvi += remaining_slots

    # ==========================
    # Part B: EHVI 推荐
    # ==========================
    if n_ehvi > 0:
        model, train_x, train_y, scalers, X_raw_history = load_data_and_model(DATA_PATH, MODEL_PATH)
        
        if model is not None:
            df_readable, df_numeric = config_source.generate_full_design_space_df(workload=workload, use_cache=True)
            X_full_numeric = df_numeric.values.astype(float)
            
            # EHVI 的历史去重已经由 acquisition_function 处理了 (剔除 unsampled_indices)
            # 但我们需要处理 "本轮已由 LLM 选出的点"
            
            # 简单做法：先用 EHVI 选出 Top K*2，然后在循环里剔除已在 current_batch_signatures 的
            # 注意：acquisition_function 里的剔除是基于 indices 的，我们这里做二次筛选
            
            # 这里复用之前的剔除逻辑 (剔除 history)
            history_set = set(map(tuple, X_raw_history))
            unsampled_indices = [i for i, row in enumerate(X_full_numeric) if tuple(row) not in history_set]
            
            if unsampled_indices:
                X_candidate_numeric = X_full_numeric[unsampled_indices]
                df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
                scaler_x = scalers[0]
                X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
                candidate_tensor = torch.tensor(X_candidate_scaled).float()
                
                # 请求多一点，防止撞车
                top_candidates = select_next_candidates(
                    model, train_x, train_y, 
                    candidate_tensor, 
                    df_candidate_readable, 
                    top_k=n_ehvi + 5 
                )
                
                ehvi_added = 0
                for _, (config_series, score) in enumerate(top_candidates):
                    if ehvi_added >= n_ehvi: break
                    
                    gem5_config = convert_to_gem5_config(config_series)
                    
                    # 去重检查 (只查本轮 LLM 是否选过，历史的 acquisition_function 已经滤掉了)
                    sig = get_config_signature(gem5_config)
                    if sig in current_batch_signatures:
                        print(f"   🚫 [Duplicate-Batch] EHVI 推荐了 LLM 已选的点，跳过。")
                        continue
                        
                    final_tasks.append((gem5_config, f"EHVI_{score:.2f}"))
                    current_batch_signatures.add(sig)
                    ehvi_added += 1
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
        for i, (cfg, source) in enumerate(final_tasks):
            run_id = f"opt_{i}" 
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
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run recommended design points")
    parser.add_argument("--workers", type=int, default=16, help="Parallel workers")
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="Pre", help="Experiment directory tag")
    parser.add_argument("--n_samples", type=int, default=15, help="Number of samples per iteration") 
    args = parser.parse_args()
    
    run_recommended_simulations(
        workload=args.workload, 
        experiment_tag=args.experiment_tag,
        max_workers=args.workers,
        top_k=args.n_samples
    )