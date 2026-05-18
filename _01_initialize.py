import argparse
import itertools
import pandas as pd
import numpy as np
import time
import os
from scipy.stats import qmc
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
import _00_gem5_adapter as gem5_adapter

# ==========================
# 0. 全设计空间定义 & 缓存逻辑
# ==========================
# 定义缓存文件路径 (建议放在同目录下或固定目录)
DESIGN_SPACE_CACHE_FILE = "design_space_full.parquet"  # 使用 Parquet 格式读写更快，体积更小

def get_design_space_config():
    """
    定义完整的设计空间参数范围。
    注意：Key 的顺序和内容必须与 _04_create_dataset.py 中的处理逻辑一致，
    以确保生成的向量与训练数据的特征对齐。
    """
    design_space = {
        "cpu-clock": ["1GHz", "1.5GHz", "2GHz", "2.5GHz", "3GHz"],
        "pipelineWidth": [4, 6, 8],          
        "fetchBufferSize": [16],
        "fetchQueueSize": [32],
        "branchPred_type": ["BiModeBP", "TournamentBP"],
        "branchPred_choicePredictorSize": [2048, 4096, 8192],
        "branchPred_globalPredictorSize": [2048, 4096, 8192],
        "branchPred_ras_numEntries": [32],
        "branchPred_btb_numEntries": [1024, 2048, 4096],
        "numROBEntries": [32, 64, 96, 128, 160],
        "numPhysIntRegs": [256],
        "numPhysFloatRegs": [256],
        "numIQEntries": [32, 48, 64],
        "LQEntries": [20, 36, 52],#
        "SQEntries": [20, 36, 52],#
        "IntALU": [4, 6, 8],
        "IntMultDiv": [1, 2, 4],
        "FpALU": [2, 4],#
        "FpMultDiv": [2, 4],#
        "cacheline_size": [64],
        "l1i_size": ["64kB", "128kB", "256kB"],#
        "l1i_assoc": [4],
        "l1d_size": ["64kB", "128kB", "256kB"],#
        "l1d_assoc": [4],
        "l2_size": ["512kB", "1024kB"],#3->2
        "l2_assoc": [8]
    }
    return design_space

def get_ordered_keys():
    """返回参数名称的有序列表"""
    return list(get_design_space_config().keys())

def generate_full_design_space_df(workload="atax", use_cache=True):
    """
    生成或加载全排列的设计空间。
    :param workload: 负载名称，用于隔离缓存文件
    :param use_cache: 是否尝试使用缓存文件
    """
    # =========================================================================
    # [关键修改] 显式定义列顺序 (必须与 _04_create_dataset.py 完全一致)
    # =========================================================================
    ordered_keys = [
        "cpu-clock", "pipelineWidth", "fetchBufferSize", "fetchQueueSize",
        "branchPred_type", "branchPred_choicePredictorSize", "branchPred_globalPredictorSize",
        "branchPred_ras_numEntries", "branchPred_btb_numEntries", "numROBEntries",
        "numPhysIntRegs", "numPhysFloatRegs", "numIQEntries", "LQEntries", "SQEntries",
        "IntALU", "IntMultDiv", "FpALU", "FpMultDiv", "cacheline_size",
        "l1i_size", "l1i_assoc", "l1d_size", "l1d_assoc", "l2_size", "l2_assoc"
    ]

    # 1. 动态构建缓存路径
    cache_dir = "design_space_full"
    os.makedirs(cache_dir, exist_ok=True)
    # 缓存文件名带上 workload 前缀
    cache_file = os.path.join(cache_dir, f"{workload}_design_space_full.parquet")

    # 2. 尝试读取缓存
    if use_cache and os.path.exists(cache_file):
        print(f"[INFO] 发现设计空间缓存 {cache_file}，正在加载...")
        t0 = time.time()
        try:
            if cache_file.endswith(".parquet"):
                df_readable = pd.read_parquet(cache_file)
            else:
                df_readable = pd.read_csv(cache_file)
            
            # [安全检查] 强制对齐列顺序
            df_readable = df_readable[ordered_keys]
            
            print(f"[INFO] 缓存加载完毕，正在重建索引映射...")
            design_dict = get_design_space_config()
            
            # 重建 Numeric Index (确保顺序一致)
            raw_values = [design_dict[k] for k in ordered_keys]
            index_values = []
            for val_list in raw_values:
                indices = list(range(len(val_list)))
                index_values.append(indices)
                
            rows_indices = list(itertools.product(*index_values))
            df_numeric = pd.DataFrame(rows_indices, columns=ordered_keys)
            
            print(f"[INFO] 设计空间准备就绪，耗时 {time.time()-t0:.2f}s")
            return df_readable, df_numeric
            
        except Exception as e:
            print(f"[WARN] 读取缓存失败 ({e})，将重新生成。")

    # 3. 重新生成
    design_dict = get_design_space_config()
    # 按照 ordered_keys 顺序提取值
    raw_values = [design_dict[k] for k in ordered_keys]
    
    print(f"[INFO] 正在生成全排列组合 (Full Factorial Design Space) for {workload}...")
    t0 = time.time()
    
    # 生成 Readable
    rows_raw = list(itertools.product(*raw_values))
    df_readable = pd.DataFrame(rows_raw, columns=ordered_keys)
    
    # 生成 Numeric
    index_values = []
    for val_list in raw_values:
        indices = list(range(len(val_list)))
        index_values.append(indices)
    rows_indices = list(itertools.product(*index_values))
    df_numeric = pd.DataFrame(rows_indices, columns=ordered_keys)
    
    print(f"[INFO] 生成完毕，总大小: {len(df_readable)}，耗时 {time.time()-t0:.2f}s")
    
    # 4. 保存缓存
    if use_cache:
        print(f"[INFO] 正在保存缓存到 {cache_file}...")
        try:
            if cache_file.endswith(".parquet"):
                df_readable.to_parquet(cache_file)
            else:
                df_readable.to_csv(cache_file, index=False)
            print("[INFO] 缓存保存成功。")
        except Exception as e:
            print(f"[WARN] 缓存保存失败: {e}")
            
    return df_readable, df_numeric

def get_pruned_design_space_config():
    """
    定义剪枝后的设计空间参数范围。
    逻辑：获取全空间 -> 应用用户的剪枝覆盖。
    """
    # 1. 获取全空间作为底板 (确保未修改的参数保持一致)
    full_space = get_design_space_config()
    
    # 2. 定义剪枝覆盖 (用户指定的要求)
    # ⚠️ 注意：这里的值必须严格是 full_space 对应列表的子集
    pruned_overrides = {
        "cpu-clock": ["1GHz", "1.5GHz", "2GHz"],   # 剔除了 2.5G, 3G
        "l1d_size": ["64kB", "128kB"]              # 剔除了 256kB
    }
    
    # 3. 合并配置
    pruned_space = full_space.copy()
    pruned_space.update(pruned_overrides)
    
    return pruned_space

def generate_pruned_design_space_df(workload="atax", use_cache=True):
    """
    生成剪枝后的设计空间 DataFrame。
    关键点：
    1. 使用 get_pruned_design_space_config 获取值。
    2. 索引(Index) 必须基于 get_design_space_config (全集) 计算，
       以保证生成的 Numeric Vector 与代理模型的输入特征对齐。
    """
    # 1. 动态构建缓存路径 (区分文件名)
    cache_dir = "design_space_full" # 复用目录
    os.makedirs(cache_dir, exist_ok=True)
    # 使用 _pruned 后缀
    cache_file = os.path.join(cache_dir, f"{workload}_design_space_pruned.parquet")

    # 2. 尝试读取缓存
    # (ordered_keys 必须从全集获取，保证列顺序一致)
    ordered_keys = get_ordered_keys()
    
    if use_cache and os.path.exists(cache_file):
        print(f"[INFO] 发现剪枝空间缓存 {cache_file}，正在加载...")
        try:
            if cache_file.endswith(".parquet"):
                df_readable = pd.read_parquet(cache_file)
            else:
                df_readable = pd.read_csv(cache_file)
            
            # 强制对齐列顺序
            df_readable = df_readable[ordered_keys]
            
            # --- 重建 Numeric Index (关键步骤) ---
            print(f"[INFO] 正在基于全空间重建索引映射...")
            full_config = get_design_space_config() # 获取全集参考系
            
            index_values_list = []
            for k in ordered_keys:
                # 获取该列在 df_readable 中的所有唯一值
                # 注意：这里直接取该列的唯一值可能丢失顺序，
                # 最稳妥的方法是再次生成一遍 pruned config 逻辑来获取 value list
                current_pruned_values = get_pruned_design_space_config()[k]
                
                # 在全集中查找这些值的索引
                full_ref_list = full_config[k]
                indices = [full_ref_list.index(val) for val in current_pruned_values]
                index_values_list.append(indices)
                
            # 生成 Numeric DataFrame
            rows_indices = list(itertools.product(*index_values_list))
            df_numeric = pd.DataFrame(rows_indices, columns=ordered_keys)
            
            print(f"[INFO] 剪枝空间准备就绪 (Size: {len(df_readable)})")
            return df_readable, df_numeric
            
        except Exception as e:
            print(f"[WARN] 读取剪枝缓存失败 ({e})，将重新生成。")

    # 3. 重新生成
    print(f"[INFO] 正在生成剪枝空间组合 (Pruned Space) for {workload}...")
    t0 = time.time()
    
    pruned_config = get_pruned_design_space_config()
    full_config = get_design_space_config() # 全集 (用于索引对齐)
    
    raw_values_list = []
    indices_list = []
    
    for k in ordered_keys:
        # 1. 取剪枝后的值
        vals = pruned_config[k]
        raw_values_list.append(vals)
        
        # 2. 计算这些值在"全空间"中的索引
        # 这一步保证了: 即使剪枝空间只剩 "2GHz", 它的索引依然是 2 (假设全集是 [1, 1.5, 2...])
        # 而不是变成了 0。这对于模型预测至关重要。
        full_ref_list = full_config[k]
        try:
            idxs = [full_ref_list.index(v) for v in vals]
        except ValueError as e:
            print(f"❌ Error: 剪枝参数 '{v}' 不在全集定义中！请检查 get_pruned_design_space_config")
            raise e
        indices_list.append(idxs)
    
    # 生成 Readable DataFrame
    rows_raw = list(itertools.product(*raw_values_list))
    df_readable = pd.DataFrame(rows_raw, columns=ordered_keys)
    
    # 生成 Numeric DataFrame
    rows_indices = list(itertools.product(*indices_list))
    df_numeric = pd.DataFrame(rows_indices, columns=ordered_keys)
    
    print(f"[INFO] 生成完毕，剪枝后大小: {len(df_readable)} (原全集大小约为 {len(df_readable) / (3/5 * 2/3):.0f} 如果是均匀剪枝)")
    print(f"       耗时 {time.time()-t0:.2f}s")
    
    # 4. 保存缓存 (只保存 readable，numeric 每次动态算比较快且安全)
    if use_cache:
        try:
            if cache_file.endswith(".parquet"):
                df_readable.to_parquet(cache_file)
            else:
                df_readable.to_csv(cache_file, index=False)
        except Exception as e:
            print(f"[WARN] 缓存保存失败: {e}")
            
    return df_readable, df_numeric
# ==========================
# 1. 参数空间定义 (Design Space) - [原有正交逻辑]
# ==========================
# 保持正交设计的原始列表
cpu_clock_list = ["1GHz", "1.5GHz", "2GHz", "2.5GHz", "3GHz"]
pipeline_width_range = [4, 6, 8]  
fetch_buffer_sizes = [16]  
fetch_queue_sizes = [32]  
bp_types = ["BiModeBP", "TournamentBP"]
global_predictor_sizes = [2048, 4096, 8192]
choice_predictor_sizes = [2048, 4096, 8192]
ras_sizes = [32]  
btb_sizes = [1024, 2048, 4096]
rob_sizes = [32, 64, 96, 128, 160] 
int_reg_nums = [256]  
float_reg_nums = [256] 
iq_sizes = [32, 48, 64]
lq_sizes = [20, 36, 52]
sq_sizes = [20, 36, 52]
intALUs = [4, 6, 8]
intMultDivs = [1, 2, 4]
fpALUs = [2, 4]
fpMultDivs = [2, 4]
cacheline_list = [64]  
l1i_size_list = ["64kB", "128kB", "256kB"]
l1i_assoc_list = [4] 
l1d_size_list = ["64kB", "128kB", "256kB"]
l1d_assoc_list = [4]
l2_size_list = ["512kB", "1024kB"]
l2_assoc_list = [8]

# ==========================
# 2. 正交采样逻辑 (Orthogonal Sampling) - [原有逻辑保持不变]
# ==========================

raw_factors = [
    ("cpu-clock", cpu_clock_list),
    ("pipeline_width", pipeline_width_range), # 特殊因子
    ("fetchBufferSize", fetch_buffer_sizes),
    ("fetchQueueSize", fetch_queue_sizes),
    ("branchPred_type", bp_types),
    ("branchPred_globalPredictorSize", global_predictor_sizes),
    ("branchPred_choicePredictorSize", choice_predictor_sizes),
    ("branchPred_ras_numEntries", ras_sizes),
    ("branchPred_btb_numEntries", btb_sizes),
    ("numROBEntries", rob_sizes),
    ("numPhysIntRegs", int_reg_nums),
    ("numPhysFloatRegs", float_reg_nums),
    ("numIQEntries", iq_sizes),
    ("LQEntries", lq_sizes),
    ("SQEntries", sq_sizes),
    ("IntALU", intALUs),
    ("IntMultDiv", intMultDivs),
    ("FpALU", fpALUs),
    ("FpMultDiv", fpMultDivs),
    ("cacheline_size", cacheline_list),
    ("l1i_size", l1i_size_list),
    ("l1i_assoc", l1i_assoc_list),
    ("l1d_size", l1d_size_list),
    ("l1d_assoc", l1d_assoc_list),
    ("l2_size", l2_size_list),
    ("l2_assoc", l2_assoc_list),
]

multipliers = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97]
offsets     = [0, 1, 2, 0, 3, 1, 2, 0, 4, 2, 1, 0, 2, 3, 1, 0, 1, 2, 3, 0, 1, 0, 2, 1, 0, 1]
# ==========================
# Random 采样法 (新增)
# ==========================
def generate_random_config_pool(n_samples):
    """
    使用随机采样生成配置池，替代 LHS
    """
    print(f"[INFO] Generating {n_samples} samples using Random Sampling...")
    pool = []
    
    # 设置随机种子可确保复现性，如果不需要可注释掉
    # np.random.seed(int(time.time())) 

    for _ in range(n_samples):
        cfg = {}
        for key_name, levels in raw_factors:
            # 从每个参数的可选列表中随机选取一个值
            random_idx = np.random.randint(0, len(levels))
            value = levels[random_idx]
            
            # 特殊处理 pipeline_width (展开)
            if key_name == "pipeline_width":
                width_params = ["fetchWidth", "decodeWidth", "renameWidth",
                                "dispatchWidth", "issueWidth", "wbWidth", "commitWidth"]
                for wp in width_params:
                    cfg[wp] = value
            else:
                cfg[key_name] = value
        
        pool.append(cfg)
        
    return pool
# ==========================
# 正交设计采样法
# ==========================
def pick_level(i, levels, mult, offset):
    L = len(levels)
    if L == 1: return levels[0]
    idx = (offset + mult * i) % L
    return levels[idx]

def generate_orthogonal_config(sample_index):
    cfg = {}
    for k, (key_name, levels) in enumerate(raw_factors):
        mult = multipliers[k % len(multipliers)]
        off  = offsets[k % len(offsets)]
        value = pick_level(sample_index, levels, mult, off)
        
        # 展开 Pipeline Width
        if key_name == "pipeline_width":
            width_params = ["fetchWidth", "decodeWidth", "renameWidth",
                            "dispatchWidth", "issueWidth", "wbWidth", "commitWidth"]
            for wp in width_params:
                cfg[wp] = value
        else:
            cfg[key_name] = value
    return cfg

def generate_config_pool(n):
    print(f"[INFO] Generating {n} orthogonal samples...")
    pool = []
    for i in range(n):
        cfg = generate_orthogonal_config(i)
        pool.append(cfg)
    return pool
# ==========================
# LHS采样法
# ==========================
def generate_lhs_config_pool(n_samples):
    print(f"[INFO] Generating {n_samples} unique samples using LHS...")
    
    # 1. 确定有多少个变化的维度 (剔除只有一个选项的固定参数)
    variable_factors = [
        (k, v) for k, v in raw_factors if len(v) > 1
    ]
    n_dim = len(variable_factors)
    
    # 2. 使用 Scipy 生成 LHS 样本 (矩阵大小: n_samples x n_dim)
    sampler = qmc.LatinHypercube(d=n_dim)
    sample_matrix = sampler.random(n=n_samples)
    
    pool = []
    
    # 3. 将 [0, 1) 的连续值映射回离散参数
    for i in range(n_samples):
        cfg = {}
        # 先填入固定参数 (len=1 的那些)
        for k, v in raw_factors:
            if len(v) == 1:
                cfg[k] = v[0]
                
        # 再填入变化参数
        for col_idx, (key_name, levels) in enumerate(variable_factors):
            # 获取 LHS 生成的 0~1 之间的值
            val_0to1 = sample_matrix[i, col_idx]
            
            # 映射到索引: floor(val * len)
            level_idx = int(math.floor(val_0to1 * len(levels)))
            # 边界保护 (防止 val=1.0)
            level_idx = min(level_idx, len(levels) - 1)
            
            value = levels[level_idx]
            
            # 特殊处理 pipeline_width (展开)
            if key_name == "pipeline_width":
                width_params = ["fetchWidth", "decodeWidth", "renameWidth",
                                "dispatchWidth", "issueWidth", "wbWidth", "commitWidth"]
                for wp in width_params:
                    cfg[wp] = value
            else:
                cfg[key_name] = value
        
        pool.append(cfg)
        
    return pool

# ==========================
# 3. 主程序 - [保持原有逻辑]
# ==========================
def main():
    parser = argparse.ArgumentParser(description="Run Orthogonal DSE with Gem5")
    parser.add_argument("--workload", type=str, default="atax", help="Workload name") 
    parser.add_argument("--max_workers", type=int, default=16, help="并行进程数")
    parser.add_argument("--n_samples", type=int, default=16, help="生成的设计点数量")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
    args = parser.parse_args()
    # [新增] 预先生成并缓存全空间
    print("------------------------------------------------")
    print(f"[Init] 检查并初始化全设计空间缓存 ({args.workload})...") # 建议加上打印当前 workload

    # ✅ [修正为] 传递 args.workload
    generate_full_design_space_df(workload=args.workload, use_cache=True)
    
    print("------------------------------------------------")

    # 1. 生成配置
    #config_pool = generate_lhs_config_pool(args.n_samples,seed=42) # 旧 LHS 方法
    #config_pool = generate_random_config_pool(args.n_samples) # 新 Random 方法
    config_pool = generate_config_pool(args.n_samples)
    print(f"[INFO] Config pool generated: {len(config_pool)} configs")

    # ==========================================
    # 先设置 adapter 的 workload
    # ==========================================
    gem5_adapter.set_workload(args.workload)
    gem5_adapter.set_experiment_tag(args.experiment_tag)
    # 2. 获取已完成的任务
    completed_ids = gem5_adapter.get_completed_samples()
    print(f"[INFO] 已检测到 {len([i for i in completed_ids if i < args.n_samples])} 个样本已完成，将跳过。")

    # 3. 并行执行
    with ProcessPoolExecutor(max_workers=args.max_workers) as executor:
        futures = {}
        for i in range(args.n_samples):
            if i not in completed_ids:
                cfg = config_pool[i] # 对应索引的配置
                # 调用 adapter 中的运行函数
                futures[executor.submit(gem5_adapter.run_sample_task, i, cfg, args.workload)] = i

        # 等待完成
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as e:
                print(f"[WARN] Task failed: {e}")

    print("[INFO] 所有 gem5 任务已完成。")
    print("提示: 请继续运行 _02_calc_power.py 和 _03_extract_metrics.py 来获取具体的 PPA 数据。")

if __name__ == "__main__":
    main()
