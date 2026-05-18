import pandas as pd
import argparse
import os
import _01_initialize as config_source
# ==========================
# 参数解析
# ==========================
def parse_args():
    parser = argparse.ArgumentParser(description="Create dataset from CSVs")
    parser.add_argument("--workload", type=str, required=True, help="Workload name (e.g., atax, bicg)")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
    return parser.parse_args()

# ==========================
# Step 1: 参数向量化
# ==========================
def generate_vectors(config_csv, vector_csv):
    df = pd.read_csv(config_csv)

# === [修改] 从 _01 获取单一真值 ===
    param_space = config_source.get_design_space_config()
    param_order = config_source.get_ordered_keys()
    # ===============================

    def normalize_value(param, value):
            # 获取该参数的所有合法选项
            valid_options = param_space[param]
            
            # 类型安全转换：尝试匹配类型
            # 如果 valid_options 里的全是 int，把 value 转为 int 对比
            # 如果 valid_options 里有 str，把 value 转为 str 对比
            target_type = type(valid_options[0])
            try:
                typed_value = target_type(value)
            except:
                typed_value = value # 转换失败则保持原样

            try:
                return valid_options.index(typed_value)
            except ValueError:
                # 容错：如果找不到，尝试不转换类型再找一次
                return valid_options.index(value)

    vectorized_data = []
    for _, row in df.iterrows():
        vec = []
        for p in param_order:
            # 特殊处理 pipelineWidth：
            # 因为 CSV 里存的是 Gem5 真实的 fetchWidth，但参数空间里叫 pipelineWidth
            if p == "pipelineWidth":
                # 尝试从 CSV 读取 fetchWidth 的值
                value = row.get("fetchWidth", row.get("pipelineWidth")) 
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
