import os
import re
import glob
import sys
import pandas as pd
import argparse
import _01_initialize as config_source  # 引入配置源

# ==========================
# [新增] 导入配置源
# ==========================
# 确保当前目录在 python path 中，以便能 import _01_initialize
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

try:
    import _01_initialize
except ImportError:
    print("❌ Error: 无法导入 _01_initialize.py，请确保它在同一目录下。")
    sys.exit(1)
# ==========================
# 基本路径配置
# ==========================
dataset_name = "atax"

BASE_DIR = f"/home/zhoushijun/sim/gem5/m5out/poly_sim/{dataset_name}"
OUTPUT_DIR = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{dataset_name}/Mixed_II"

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
    # 扩大搜索范围，或者动态扫描
    # 扫描目录下所有的 run_xxxx 文件夹
    run_dirs = sorted(glob.glob(os.path.join(base_dir, "run_*")))
    
    print(f"[Info] 正在从 {len(run_dirs)} 个目录中提取配置...")

    for run_path in run_dirs:
        run_name = os.path.basename(run_path)
        # 支持 txt 和 json 两种格式
        cfg_path_txt = os.path.join(run_path, "config.txt")
        cfg_path_json = os.path.join(run_path, "config.json")
        
        record = {"run": run_name, "program_id": 600} # program_id 似乎是固定值
        
        # 读取 config.txt (key: value)
        if os.path.isfile(cfg_path_txt):
            with open(cfg_path_txt, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line or ":" not in line:
                        continue
                    k, v = line.split(":", 1)
                    record[k.strip()] = v.strip()
            records.append(record)
        # 如果只有 JSON (视 adapter 实现而定)，也可以在这里添加 json 读取逻辑
        elif os.path.isfile(cfg_path_json):
            import json
            try:
                with open(cfg_path_json, 'r') as f:
                    data = json.load(f)
                    # 扁平化或者直接合并
                    record.update(data)
                records.append(record)
            except:
                pass

    if not records:
        print("⚠️ Warning: 未提取到任何配置记录。")
        return pd.DataFrame()

    df = pd.DataFrame(records)

    # ------------------ [修改开始: 动态生成列顺序] ------------------
    # 1. 获取 _01 中定义的源参数列表
    design_space_dict = config_source.get_design_space_config()
    source_keys = list(design_space_dict.keys()) # 依赖 Python 3.7+ 的字典有序性

    # 2. 处理特殊展开逻辑
    # Gem5 的 config.txt 里通常不会有 "pipelineWidth"，而是 "fetchWidth" 等具体值。
    # 我们需要确保 CSV 里包含这些具体值，以便 _04 脚本使用。
    pipeline_expansion = ["fetchWidth", "decodeWidth", "renameWidth", 
                          "dispatchWidth", "issueWidth", "wbWidth", "commitWidth"]
    
    final_design_keys = []
    for k in source_keys:
        if k == "pipelineWidth":
            # 如果源配置里有 pipelineWidth，我们在 CSV 表头里展开它
            final_design_keys.extend(pipeline_expansion)
        else:
            final_design_keys.append(k)

    # 3. 构建期望顺序：固定头部 + 动态参数
    desired_order = ["run", "program_id"] + final_design_keys
    
    # 4. 筛选列：只保留 DataFrame 中实际存在的列，同时把未知的列放到最后
    # (这样既保证了已知参数的顺序，又不会丢失额外信息)
    existing_cols = [c for c in desired_order if c in df.columns]
    remaining_cols = [c for c in df.columns if c not in existing_cols]
    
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
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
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
