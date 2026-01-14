import pandas as pd
import argparse
import os

# ==========================
# 参数解析
# ==========================
def parse_args():
    parser = argparse.ArgumentParser(description="Create dataset from CSVs")
    parser.add_argument("--workload", type=str, required=True, help="Workload name (e.g., atax, bicg)")
    parser.add_argument("--experiment_tag", type=str, default="ORt", help="Experiment directory tag")
    return parser.parse_args()

# ==========================
# Step 1: 参数向量化
# ==========================
def generate_vectors(config_csv, vector_csv):
    df = pd.read_csv(config_csv)

    param_space = {
        "cpu-clock": ["1GHz", "1.5GHz", "2GHz", "2.5GHz", "3GHz"],
        "pipelineWidth": [4, 6, 8],
        "fetchBufferSize": [16],
        "fetchQueueSize": [32],
        "branchPred_type": ["BiModeBP", "TournamentBP"],  # 键名改为带下划线的版本
        "branchPred_choicePredictorSize": [2048, 4096, 8192],
        "branchPred_globalPredictorSize": [2048, 4096, 8192],
        "branchPred_ras_numEntries": [32],
        "branchPred_btb_numEntries": [1024, 2048, 4096],
        "numROBEntries": [32, 64, 96, 128, 160],
        "numPhysIntRegs": [256],
        "numPhysFloatRegs": [256],
        "numIQEntries": [32, 48, 64],
        "LQEntries": [20, 36, 52],
        "SQEntries": [20, 36, 52],
        "IntALU": [4, 6, 8],
        "IntMultDiv": [1, 2, 4],
        "FpALU": [2, 4],
        "FpMultDiv": [2, 4],
        "cacheline_size": [64],
        "l1i_size": ["64kB", "128kB", "256kB"],
        "l1i_assoc": [4],
        "l1d_size": ["64kB", "128kB", "256kB"],
        "l1d_assoc": [4],
        "l2_size": ["512kB", "1024kB"],
        "l2_assoc": [8],
    }

    param_order = [
        "cpu-clock", "pipelineWidth", "fetchBufferSize", "fetchQueueSize",
        "branchPred_type", "branchPred_choicePredictorSize", "branchPred_globalPredictorSize",
        "branchPred_ras_numEntries", "branchPred_btb_numEntries", "numROBEntries",
        "numPhysIntRegs", "numPhysFloatRegs", "numIQEntries", "LQEntries", "SQEntries",
        "IntALU", "IntMultDiv", "FpALU", "FpMultDiv", "cacheline_size",
        "l1i_size", "l1i_assoc", "l1d_size", "l1d_assoc", "l2_size", "l2_assoc"
    ]

    def normalize_value(param, value):
        if param == "cpu-clock":
            return param_space["cpu-clock"].index(value)
        elif param == "branchPred_type":
            return param_space["branchPred_type"].index(value)
        elif param in ["l1i_size", "l1d_size", "l2_size"]:
            return param_space[param].index(value)
        else:
            return param_space[param].index(int(value))
    # def normalize_value(param, value):
    #     # 修正：简化逻辑，直接使用 param_space[param] 查找
    #     # 对于数值，确保是整数
    #     if isinstance(value, str):
    #         # 如果是字符串形式的数字，转换为int
    #         if value.isdigit():
    #             value = int(value)
    #         # 如果是以kB/MB结尾的缓存大小，保持字符串
    #         elif value.endswith("kB") or value.endswith("MB"):
    #             pass  # 保持原样
    #     # 在对应的参数列表中查找索引
    #     return param_space[param].index(value)

    vectorized_data = []
    for _, row in df.iterrows():
        vec = []
        for p in param_order:
            if p == "pipelineWidth":
                value = row["fetchWidth"]
            elif p == "cpu-clock":
                value = row["cpu-clock"]
            elif p == "branchPred_type":
                value = row["branchPred_type"]
            else:
                value = row[p]
            vec.append(normalize_value(p, value))
        vectorized_data.append(vec)

    pd.DataFrame(vectorized_data).to_csv(vector_csv, header=False, index=False)
    print(f"✅ 向量化完成，已保存到 {vector_csv}")
    return vectorized_data

# ==========================
# Step 2: 合并指标与向量
# ==========================
def combine_with_metrics(vector_csv, metrics_csv, output_txt):
    configs = pd.read_csv(vector_csv, header=None)
    metrics = pd.read_csv(metrics_csv)
    metrics["run_id"] = metrics["run"].str.extract(r"(\d+)").astype(int)

    with open(output_txt, "w") as f:
        for i, row in configs.iterrows():
            vec_str = ",".join(map(str, row.values))
            cpi = metrics.loc[i, "CPI"]
            ipc = metrics.loc[i, "IPC"]
            power = metrics.loc[i, "Power(W)"]
            area = metrics.loc[i, "Area(mm^2)"]
            cpi = "" if pd.isna(cpi) else str(cpi)
            ipc = "" if pd.isna(ipc) else str(ipc)
            power = "" if pd.isna(power) else str(power)
            area = "" if pd.isna(area) else str(area)
            f.write(f"{vec_str} {cpi} {ipc} {power} {area}\n")
    print(f"✅ 合并完成，已保存到 {output_txt}")

# ==========================
# 主执行流程
# ==========================
if __name__ == "__main__":
    args = parse_args()
    dataset_name = args.workload
    tag = args.experiment_tag
    
    BASE_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{dataset_name}/{tag}"
    CONFIG_CSV = os.path.join(BASE_DIR, "config_summary.csv")
    METRICS_CSV = os.path.join(BASE_DIR, "metrics_summary.csv")
    VECTOR_CSV = os.path.join(BASE_DIR, "vector.csv")
    FINAL_TXT = os.path.join(BASE_DIR, f"{dataset_name}.txt")

    # 检查输入文件是否存在
    if not os.path.exists(CONFIG_CSV) or not os.path.exists(METRICS_CSV):
        print(f"❌ 错误: 找不到输入文件。请检查 {BASE_DIR} 下是否存在 config_summary.csv 和 metrics_summary.csv")
        exit(1)

    generate_vectors(CONFIG_CSV, VECTOR_CSV)
    combine_with_metrics(VECTOR_CSV, METRICS_CSV, FINAL_TXT)
    print(f"🎯 [{dataset_name}] 全流程执行完成")