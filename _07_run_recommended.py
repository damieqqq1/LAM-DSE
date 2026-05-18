import argparse
import os
import sys
import torch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

# 引入自定义模块
import _01_initialize as config_source
import _00_gem5_adapter as gem5_adapter
import _09_llm_advisor as llm_advisor # 引入 LLM 顾问
from _06_acquisition_function import (
    load_data_and_model,
    select_next_candidates
) 

# =========================================================
# 辅助函数：生成配置指纹 (Signature) 用于去重
# =========================================================
def get_config_signature(cfg_dict):
    """
    生成配置的唯一指纹。
    将字典按 Key 排序后转为 Tuple，忽略顺序差异，确保唯一性。
    """
    # 获取设计空间的所有 Key，确保只关注设计参数
    ordered_keys = config_source.get_ordered_keys()
    sig = []
    for k in ordered_keys:
        # 处理 pipelineWidth 宏
        # 如果 cfg_dict 里有 fetchWidth (展开后)，则用它代表 pipelineWidth
        # 如果 cfg_dict 里只有 pipelineWidth (未展开)，则用它自己
        if k == 'pipelineWidth':
            val = cfg_dict.get('fetchWidth', cfg_dict.get('pipelineWidth', 0))
        else:
            val = cfg_dict.get(k, 0)
        sig.append(str(val))
    return tuple(sig)

# =========================================================
# 辅助函数：将 BO/LLM 输出转为 Gem5 格式 (处理宏定义)
# =========================================================
def expand_gem5_config(raw_config):
    """
    将包含宏参数 (如 pipelineWidth) 的字典展开为 Gem5 需要的底层参数
    """
    cfg = raw_config.copy()
    
    # 处理 pipelineWidth 宏 -> 展开为 7 个宽度
    if 'pipelineWidth' in cfg:
        width = int(cfg['pipelineWidth'])
        width_keys = ["fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth", 
                      "issueWidth", "wbWidth", "commitWidth"]
        for k in width_keys:
            cfg[k] = width
        # 必须删除宏参数，否则传给 Gem5 会报 "unrecognized argument"
        del cfg['pipelineWidth']
    
    return cfg

def convert_series_to_dict(series):
    """将 pandas Series 转为 dict，并处理 numpy 类型"""
    params = series.to_dict()
    clean_params = {}
    for k, v in params.items():
        if hasattr(v, "item"): 
            v = v.item()
        clean_params[k] = v
    return clean_params

# =========================================================
# 主逻辑：混合推荐与仿真
# =========================================================
def run_recommended_simulations(workload, experiment_tag="Pre", max_workers=8, top_k=15, current_iter=1): 
    # 1. 路径配置
    BASE_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{experiment_tag}"
    DATA_PATH = os.path.join(BASE_DIR, f"{workload}.txt")
    METRICS_CSV = os.path.join(BASE_DIR, "metrics_summary.csv") # 用于读取历史和去重
    MODEL_PATH = f"surrogate_model/{workload}/{experiment_tag}/multitask_dkl_gp_linear.pth"
    
    print("="*60)
    print(f"🚀 Step 1: 混合策略推荐 (Hybrid Strategy) [{workload}]")
    print("="*60)

    # 2. 构建历史去重集合 (Global History Set)
    history_signatures = set()
    if os.path.exists(METRICS_CSV):
        try:
            df_hist = pd.read_csv(METRICS_CSV)
            # 将每一行历史记录转为指纹
            for _, row in df_hist.iterrows():
                row_dict = convert_series_to_dict(row)
                history_signatures.add(get_config_signature(row_dict))
            print(f"📚 已加载 {len(history_signatures)} 条历史记录用于去重。")
        except Exception as e:
            print(f"⚠️ 读取历史记录失败: {e}，将只进行本轮去重。")

    # 本轮任务列表
    final_tasks = [] 
    # 本轮已选指纹 (防止 LLM 和 EHVI 撞车)
    current_batch_signatures = set()

    # 3. 初始配额分配：根据迭代轮数动态决定策略
    if current_iter <= 5:
        n_llm_target = 0
        print(f"🎯 初始配额: 当前为第 {current_iter} 轮 (<=5), 采用纯 EHVI 分组策略: LLM = 0, EHVI = {top_k}")
    else:
        n_llm_target = top_k // 2        
        print(f"🎯 初始配额: 当前为第 {current_iter} 轮 (>5), 采用混合策略: LLM = {n_llm_target}, EHVI = {top_k - n_llm_target}")

    # ==========================
    # Part A: LLM 推荐 (优先执行)
    # ==========================
    llm_actual_count = 0
    
    if n_llm_target > 0:
        # 策略：多请求 2 个点，以防被去重删掉
        request_count = n_llm_target + 2
        
        # 调用 _09_llm_advisor
        llm_configs = llm_advisor.propose_configurations(workload, request_count, METRICS_CSV)
        
        for raw_cfg in llm_configs:
            if llm_actual_count >= n_llm_target: 
                break # 配额已满
            
            # 展开宏参数
            gem5_cfg = expand_gem5_config(raw_cfg)
            sig = get_config_signature(gem5_cfg)
            
            # --- 关键去重逻辑 ---
            if sig in history_signatures:
                print(f"   🚫 [History-Dup] LLM 推荐了已探索过的点，跳过。")
                continue
            if sig in current_batch_signatures:
                print(f"   🚫 [Batch-Dup] LLM 推荐了重复点，跳过。")
                continue
            
            # 通过检查，加入任务
            final_tasks.append((gem5_cfg, "LLM"))
            current_batch_signatures.add(sig)
            llm_actual_count += 1
            
        print(f"   -> LLM 实际贡献: {llm_actual_count} / {n_llm_target}")

    # ==========================
    # Part B: EHVI 推荐 (填补剩余空缺)
    # ==========================
    # 动态计算剩余名额：总目标 - LLM实际贡献
    n_ehvi_target = top_k - llm_actual_count
    print(f"🔄 调整后 EHVI 目标配额: {n_ehvi_target}")

    if n_ehvi_target > 0:
        # 加载模型和数据
        model, train_x, train_y, scalers, X_raw_history = load_data_and_model(DATA_PATH, MODEL_PATH)
        
        if model is not None:
            # 第 6 轮开始维持混合推荐，但将 EHVI 候选池切换到剪枝空间。
            if current_iter > 5:
                print("✂️ EHVI 候选池: 使用剪枝后的设计空间。")
                df_readable, df_numeric = config_source.generate_pruned_design_space_df(
                    workload=workload,
                    use_cache=True,
                )
            else:
                print("🌐 EHVI 候选池: 使用完整设计空间。")
                df_readable, df_numeric = config_source.generate_full_design_space_df(
                    workload=workload,
                    use_cache=True,
                )
            X_full_numeric = df_numeric.values.astype(float)
            
            # 1. EHVI 内部去重 (剔除训练集/历史集)
            history_set_tuples = set(map(tuple, X_raw_history))
            unsampled_indices = [i for i, row in enumerate(X_full_numeric) if tuple(row) not in history_set_tuples]
            
            if unsampled_indices:
                X_candidate_numeric = X_full_numeric[unsampled_indices]
                df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
                
                scaler_x = scalers[0]
                X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
                candidate_tensor = torch.tensor(X_candidate_scaled).float()
                
                # 2. 获取候选点 (请求量 = 目标 + 缓冲)
                top_candidates = select_next_candidates(
                    model, train_x, train_y, 
                    candidate_tensor, 
                    df_candidate_readable, 
                    top_k=n_ehvi_target + 5 # 增加缓冲，防止被去重删掉
                )
                
                ehvi_actual_count = 0
                for _, (config_series, score) in enumerate(top_candidates):
                    if ehvi_actual_count >= n_ehvi_target: 
                        break
                    
                    # 转换格式
                    raw_cfg = convert_series_to_dict(config_series)
                    gem5_cfg = expand_gem5_config(raw_cfg)
                    sig = get_config_signature(gem5_cfg)
                    
                    # --- 关键去重逻辑 ---
                    # 只需要检查 Current Batch
                    if sig in current_batch_signatures:
                        print(f"   🚫 [Batch-Dup] EHVI 撞车本轮 LLM 推荐点，跳过。")
                        continue
                        
                    final_tasks.append((gem5_cfg, f"EHVI_{score:.2f}"))
                    current_batch_signatures.add(sig)
                    ehvi_actual_count += 1
            else:
                print("⚠️ 全设计空间已遍历完毕，无 EHVI 候选点。")

    # ==========================
    # Part C: 执行仿真
    # ==========================
    print("="*60)
    print(f"🚀 Step 2: 并行运行 Gem5 仿真 (Total Tasks={len(final_tasks)})...")
    
    gem5_adapter.set_experiment_tag(experiment_tag)
    
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {}
        for i, (cfg, source) in enumerate(final_tasks):
            # run_opt_X 格式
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

    print("\n🎉 仿真任务分发完成！")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run recommended design points")
    parser.add_argument("--workers", type=int, default=16, help="Parallel workers")
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--experiment_tag", type=str, default="Pre", help="Experiment directory tag")
    parser.add_argument("--n_samples", type=int, default=15, help="Number of samples per iteration") 
    parser.add_argument("--current_iter", type=int, default=1, help="Current iteration number")
    args = parser.parse_args()
    
    run_recommended_simulations(
        workload=args.workload, 
        experiment_tag=args.experiment_tag,
        max_workers=args.workers,
        top_k=args.n_samples,
        current_iter=args.current_iter
    )
