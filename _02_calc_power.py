import os
import subprocess
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

# -------------------- 配置区域 --------------------
gem5_mcpat_parser = "/home/zhoushijun/sim/Gem5ToMcPAT/Gem5McPATParser.py"
template_xml = "/home/zhoushijun/sim/Gem5ToMcPAT/templates/Xeon.xml"
mcpat_exec = "/home/zhoushijun/sim/mcpat/mcpat"

# CoreMark 输出根目录
coremark_base_dir = "/home/zhoushijun/sim/gem5/m5out/poly_sim/atax/Mixed_II" 

# 最大 run 数量，可以根据实际存在的 run_X 数量调整
# 移除硬编码配置
# MAX_RUNS = 200  <-- 删除或保留为默认值
# MAX_WORKERS = 64 <-- 删除或保留为默认值

# -------------------- 单个 run 的处理 --------------------
# 修改 process_run 函数开头
def process_run(i, base_dir):
    # --- [修复 1] 兼容 0001 和 1 两种格式 ---
    # 检查 run_000i 是否存在
    path_padded = os.path.join(base_dir, f"run_{i:04d}", "m5out")
    path_normal = os.path.join(base_dir, f"run_{i}", "m5out")
    
    if os.path.exists(os.path.join(base_dir, f"run_{i:04d}", "config.txt")) or \
       os.path.exists(os.path.join(path_padded, "config.json")):
        run_dir = path_padded
    else:
        run_dir = path_normal
    # === [新增] 检查输出是否存在，存在则秒退 ===
    mcpat_out_path = os.path.join(run_dir, "mcpat-out.xml")
    if os.path.exists(mcpat_out_path):
        # 检查文件大小，防止空文件
        if os.path.getsize(mcpat_out_path) > 100:
            return f"[Skip] Run {i} already has mcpat output."
    # ========================================
        
    config_path = os.path.join(run_dir, "config.json")
    stats_path = os.path.join(run_dir, "stats.txt")
    mcpat_in_path = os.path.join(run_dir, "mcpat-in.xml")
    mcpat_out_path = os.path.join(run_dir, "mcpat-out.xml")

    # 文件检查
    if not (os.path.isfile(config_path) and os.path.isfile(stats_path)):
        return f"[Skip] Missing files in {run_dir}"

    # -------------------- 解析 gem5 输出 --------------------
    cmd_parser = [
        "python3",
        gem5_mcpat_parser,
        stats_path,
        config_path,
        template_xml,
        "-o",
        mcpat_in_path,
    ]
    try:
        subprocess.run(cmd_parser, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as e:
        return f"[Error] Parsing {run_dir} failed: {e}\nStdout: {e.stdout}\nStderr: {e.stderr}"

    if not os.path.isfile(mcpat_in_path):
        return f"[Skip] Missing McPAT input file: {mcpat_in_path}"

    # -------------------- 运行 McPAT --------------------
    cmd_mcpat = [
        mcpat_exec,
        "-infile", mcpat_in_path,
        "-print_level", "5",
    ]
    try:
        with open(mcpat_out_path, "w") as fout:
            subprocess.run(cmd_mcpat, stdout=fout, stderr=subprocess.PIPE, check=True, text=True)
    except subprocess.CalledProcessError as e:
        return f"[Error] McPAT run failed for {run_dir}: {e}\nStderr: {e.stderr}"

    return f"[Done] McPAT output saved to {mcpat_out_path}"

# -------------------- 主程序 --------------------
def run_mcpat_pipeline(base_dir, max_runs, workers):  # <--- 增加参数
    with ThreadPoolExecutor(max_workers=workers) as executor: # <--- 使用传入的 workers
        # 使用传入的 max_runs
        futures = {executor.submit(process_run, i, base_dir): i for i in range(max_runs)}

        for future in as_completed(futures):
            i = futures[future]
            try:
                result = future.result()
                print(f"[Run {i}] {result}")
            except Exception as e:
                print(f"[Run {i}] Unexpected error: {e}")

if __name__ == "__main__":
    # --- [修复 2] 使用 argparse ---
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=str, default="atax", help="Workload name") # 新增
    parser.add_argument("--max_runs", type=int, default=2000, help="Max run ID to scan")
    parser.add_argument("--workers", type=int, default=64, help="Number of threads")
    parser.add_argument("--experiment_tag", type=str, default="Mixed_II", help="Experiment directory tag")
    args = parser.parse_args()
    
    # 动态构建路径
    coremark_base_dir = f"/home/zhoushijun/sim/gem5/m5out/poly_sim/{args.workload}/{args.experiment_tag}"
    
    print(f"\n=== Processing CoreMark base directory: {coremark_base_dir} ===")
    
    run_mcpat_pipeline(coremark_base_dir, args.max_runs, args.workers)
