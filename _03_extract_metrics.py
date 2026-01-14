import os
import re
import glob
import pandas as pd
import argparse

# ==========================
# 基本路径配置
# ==========================
dataset_name = "atax"

BASE_DIR = f"/home/zhoushijun/sim/gem5/m5out/poly_sim/{dataset_name}"
OUTPUT_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{dataset_name}/ORt"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==========================
# Step 1: 重命名 run_x → run_000x
# ==========================
def rename_runs(base_dir, dry_run=False):
    runs = [d for d in os.listdir(base_dir) if d.startswith("run_")]
    runs_sorted = sorted(runs, key=lambda x: int(x.split("_")[1]))
    for run in runs_sorted:
        num = int(run.split("_")[1])
        new_name = f"run_{num:04d}"
        old_path = os.path.join(base_dir, run)
        new_path = os.path.join(base_dir, new_name)
        if old_path != new_path:
            if dry_run:
                print(f"[DRY RUN] {old_path} -> {new_path}")
            else:
                print(f"Renaming {old_path} -> {new_path}")
                os.rename(old_path, new_path)
    print("✅ 重命名完成")

# ==========================
# Step 2: 提取 config.txt 信息
# ==========================
def extract_configs(base_dir, output_dir):
    records = []
    for i in range(0, 5000):
        run_name = f"run_{i:04d}"
        cfg_path = os.path.join(base_dir, run_name, "config.txt")
        if not os.path.isfile(cfg_path):
            continue
        record = {"run": run_name, "program_id": 600}
        with open(cfg_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                record[k.strip()] = v.strip()
        records.append(record)
    df = pd.DataFrame(records)
    # ------------------ [修改开始] ------------------
    # 定义期望的列顺序
    desired_order = [
        "run", "program_id", "cpu-clock", "fetchWidth", "decodeWidth", "renameWidth", 
        "dispatchWidth", "issueWidth", "wbWidth", "commitWidth", "fetchBufferSize",
        "fetchQueueSize", "branchPred_type", "branchPred_globalPredictorSize", 
        "branchPred_choicePredictorSize", "branchPred_ras_numEntries", 
        "branchPred_btb_numEntries", "numROBEntries", "numPhysIntRegs", 
        "numPhysFloatRegs", "numIQEntries", "LQEntries", "SQEntries", "IntALU", 
        "IntMultDiv", "FpALU", "FpMultDiv", "cacheline_size", "l1i_size", 
        "l1i_assoc", "l1d_size", "l1d_assoc", "l2_size", "l2_assoc"
    ]
    
    # 筛选出 DataFrame 中实际存在的列，按照 desired_order 排序
    # 这样可以防止因某些列缺失导致报错，同时保留不在列表中的额外列（如果有的话）放在最后
    existing_cols = [c for c in desired_order if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in existing_cols]
    
    # 应用新的列顺序
    df = df[existing_cols + remaining_cols]
    # ------------------ [修改结束] ------------------
    out_csv = os.path.join(output_dir, "config_summary.csv")
    df.to_csv(out_csv, index=False)
    print(f"✅ 配置信息保存到 {out_csv}")
    return df

# ==========================
# Step 3: 提取性能与功耗指标
# ==========================
def extract_metrics(base_dir, output_dir):
    run_dirs = glob.glob(os.path.join(base_dir, "run_*"))
    results = []
    for run_dir in run_dirs:
        stats_file = os.path.join(run_dir, "m5out", "stats.txt")
        mcpat_file = os.path.join(run_dir, "m5out", "mcpat-out.xml")
        cpi = ipc = area = power = None

        # stats.txt
        if os.path.exists(stats_file):
            text = open(stats_file).read()
            cpi_match = re.search(r"system\.cpu\.cpi\s+([\d.]+)", text)
            ipc_match = re.search(r"system\.cpu\.ipc\s+([\d.]+)", text)
            if cpi_match: cpi = float(cpi_match.group(1))
            if ipc_match: ipc = float(ipc_match.group(1))

        # mcpat-out.xml
        if os.path.exists(mcpat_file):
            with open(mcpat_file, "r") as f:
                lines = f.readlines()
            inside_processor = False
            sub_leak = gate_leak = runtime = None
            for line in lines:
                if line.strip().startswith("Processor:"):
                    inside_processor = True
                    continue
                if inside_processor:
                    if line.strip().startswith("Total Cores:"):
                        break
                    area_match = re.match(r"\s*Area\s*=\s*([\d.]+)", line)
                    sub_match = re.match(r"\s*Subthreshold Leakage\s*=\s*([\d.]+)", line)
                    gate_match = re.match(r"\s*Gate Leakage\s*=\s*([\d.]+)", line)
                    runtime_match = re.match(r"\s*Runtime Dynamic\s*=\s*([\d.]+)", line)
                    if area_match: area = float(area_match.group(1))
                    if sub_match: sub_leak = float(sub_match.group(1))
                    if gate_match: gate_leak = float(gate_match.group(1))
                    if runtime_match: runtime = float(runtime_match.group(1))
            if sub_leak and gate_leak and runtime:
                power = runtime # 有的是power = runtime + gate_leak + sub_leak

        results.append({
            "run": os.path.basename(run_dir),
            "CPI": cpi,
            "IPC": ipc,
            "Power(W)": power,
            "Area(mm^2)": area,
            
        })

    df = pd.DataFrame(results)
    df.sort_values(by="run", inplace=True)
    out_csv = os.path.join(output_dir, "metrics_summary.csv")
    df.to_csv(out_csv, index=False)
    print(f"✅ 性能功耗结果保存到 {out_csv}")
    return df

# ==========================
# 主执行流程
# ==========================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=str, default="atax")
    parser.add_argument("--experiment_tag", type=str, default="ORt", help="Experiment directory tag")
    args = parser.parse_args()

    dataset_name = args.workload # 使用参数
    tag = args.experiment_tag
    
    BASE_DIR = f"/home/zhoushijun/sim/gem5/m5out/poly_sim/{dataset_name}/{tag}"
    OUTPUT_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{dataset_name}/{tag}"
    if not os.path.exists(OUTPUT_DIR):
        print(f"📁 创建输出目录: {OUTPUT_DIR}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    rename_runs(BASE_DIR, dry_run=False)
    extract_configs(BASE_DIR, OUTPUT_DIR)
    extract_metrics(BASE_DIR, OUTPUT_DIR)
    print("🎯 全流程完成")