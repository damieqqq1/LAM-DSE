import argparse
import os
import torch
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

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
from _01_initialize import generate_full_design_space_df  # <--- 新增这行！

# ==========================
# 2. 配置与路径
# ==========================
# 这里的路径需与之前保持一致
DATA_PATH = "/home/zhoushijun/framework_PolyBench/result/BoomExplorer/atax/ORt/atax.txt"
MODEL_PATH = "surrogate_model/multitask_dkl_gp_linear.pth"
OUTPUT_BASE = "/home/zhoushijun/sim/gem5/m5out/poly_sim/atax/ORt"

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
    width = int(params.get('pipelineWidth', 8))
    width_keys = ["fetchWidth", "decodeWidth", "renameWidth", "dispatchWidth", 
                  "issueWidth", "wbWidth", "commitWidth"]
    for k in width_keys:
        cfg[k] = width
        
    # --- 2. 处理分支预测器 (映射) ---
    # BO 中可能是 [0, 1]，gem5 需要 ["BiModeBP", "TournamentBP"]
    bp_map = {0: "BiModeBP", 1: "TournamentBP"}
    bp_val = params.get('branchPred_type')
    # 如果是数字则映射，如果是字符串则保留
    if isinstance(bp_val, (int, float, np.integer)):
        cfg['branchPred_type'] = bp_map.get(int(bp_val), "BiModeBP")
    else:
        cfg['branchPred_type'] = bp_val

    # --- 3. 直接映射的参数 (注意键名对应) ---
    # 映射表: BO输出的键名 -> Gem5命令行键名
    # 让 key_mapping 的左侧与 _01 中的 design_space 键名完全一致
    key_mapping = {
        # 格式: "DataFrame中的列名": "Gem5命令行参数名"
        "cpu-clock": "cpu-clock",
        "fetchBufferSize": "fetchBufferSize", 
        "fetchQueueSize": "fetchQueueSize",
        "branchPred_globalPredictorSize": "branchPred_globalPredictorSize",
        "branchPred_choicePredictorSize": "branchPred_choicePredictorSize",
        "branchPred_ras_numEntries": "branchPred_ras_numEntries",
        "branchPred_btb_numEntries": "branchPred_btb_numEntries",
        "numROBEntries": "numROBEntries",
        "numPhysIntRegs": "numPhysIntRegs",
        "numPhysFloatRegs": "numPhysFloatRegs",
        "numIQEntries": "numIQEntries",
        "LQEntries": "LQEntries",
        "SQEntries": "SQEntries",
        "IntALU": "IntALU",
        "IntMultDiv": "IntMultDiv",
        "FpALU": "FpALU",
        "FpMultDiv": "FpMultDiv",
        "cacheline_size": "cacheline_size",
        "l1i_size": "l1i_size",
        "l1i_assoc": "l1i_assoc",
        "l1d_size": "l1d_size",
        "l1d_assoc": "l1d_assoc",
        "l2_size": "l2_size",
        "l2_assoc": "l2_assoc"
    }

    for bo_key, gem5_key in key_mapping.items():
        if bo_key in params:
            val = params[bo_key]
            # 确保整数类型转为 int (去除 numpy 类型影响)
            if hasattr(val, "item"): 
                val = val.item()
            cfg[gem5_key] = val
            
    return cfg

# ==========================
# 4. 主流程
# ==========================
def run_recommended_simulations(workload, experiment_tag="ORt", max_workers=8, top_k=15): # 新增 tag 参数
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
    
    # 1. 加载全设计空间缓存
    print(f"正在加载全设计空间缓存 ({workload})...")
    df_readable, df_numeric = generate_full_design_space_df(workload=workload, use_cache=True)
    X_full_numeric = df_numeric.values.astype(float)
    
    # 2. 剔除已采样点 (Filter)
    print("正在剔除已采样点...")
    history_set = set(map(tuple, X_raw_history))
    unsampled_indices = []
    for idx, row in enumerate(X_full_numeric):
        if tuple(row) not in history_set:
            unsampled_indices.append(idx)
    
    if not unsampled_indices:
        print("❌ 警告：所有可能的组合都已采样完毕，没有新的候选点。")
        exit()
        
    print(f"全空间大小: {len(X_full_numeric)}, 已采样: {len(history_set)}, 剩余候选: {len(unsampled_indices)}")
    # 3. 准备 Tensor
    X_candidate_numeric = X_full_numeric[unsampled_indices]
    df_candidate_readable = df_readable.iloc[unsampled_indices].reset_index(drop=True)
    X_candidate_scaled = scaler_x.transform(X_candidate_numeric)
    candidate_tensor = torch.tensor(X_candidate_scaled).float()
    
    # 4. 调用采集函数 (传入处理好的 candidate_tensor)
    top_candidates = select_next_candidates(
        model, train_x, train_y, 
        candidate_tensor, 
        df_candidate_readable, 
        top_k=top_k  # <--- 使用传入的 top_k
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
            # 关键：这里传递 workload 参数给 adapter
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
    parser.add_argument("--experiment_tag", type=str, default="ORt", help="Experiment directory tag")
    parser.add_argument("--n_samples", type=int, default=15, help="Number of samples per iteration") 
    args = parser.parse_args()
    
    # ✅ [修正] 传递参数
    run_recommended_simulations(
        workload=args.workload, 
        experiment_tag=args.experiment_tag,
        max_workers=args.workers,
        top_k=args.n_samples
    )