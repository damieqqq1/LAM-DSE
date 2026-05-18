import os
import argparse
import subprocess

# ==========================
# 1. 模拟器环境配置 (请根据实际路径确认)
# ==========================
# 路径映射表
BENCHMARK_MAP = {
    "atax": "linear-algebra/kernels/atax/atax",
    "bicg": "linear-algebra/kernels/bicg/bicg",
    "mvt":  "linear-algebra/kernels/mvt/mvt",
    "gesummv": "linear-algebra/blas/gesummv/gesummv",
    "correlation": "datamining/correlation/correlation",
    "deriche": "medley/deriche/deriche",
    "nussinov": "medley/nussinov/nussinov",
    "adi": "stencils/adi/adi",
    # 根据实际情况添加其他负载
}
GEM5_BINARY = "/home/zhoushijun/sim/gem5/build/X86/gem5.opt"

# 请确认这里使用的是你修改过(支持config_parser)的 se.py 路径
# 如果你希望使用当前目录下的 se.py，请修改为: os.path.abspath("se.py")
SCRIPT_PATH = "/home/zhoushijun/sim/gem5/configs/deprecated/example/coremark/se.py"
ROOT_POLY_DIR = "/home/zhoushijun/sim/PolyBenchC-4.2.1-master"
ROOT_OUTPUT_DIR = "/home/zhoushijun/sim/gem5/m5out/poly_sim"

# 默认值 (为了兼容旧代码调用，虽然会被 run_all 覆盖)
CURRENT_WORKLOAD = "atax"
CURRENT_EXP_TAG = "Mixed_II"  # 新增默认值

def set_workload(workload_name):
    """供外部脚本调用以设置全局负载"""
    global CURRENT_WORKLOAD
    CURRENT_WORKLOAD = workload_name

def set_experiment_tag(exp_tag):
    """供外部脚本调用以设置全局实验标签"""
    global CURRENT_EXP_TAG
    CURRENT_EXP_TAG = exp_tag

def get_paths(workload_name):
    if workload_name not in BENCHMARK_MAP:
        raise ValueError(f"Unknown workload: {workload_name}")
        
    rel_path = BENCHMARK_MAP[workload_name]
    bench_path = os.path.join(ROOT_POLY_DIR, rel_path)
    output_base = os.path.join(ROOT_OUTPUT_DIR, workload_name, CURRENT_EXP_TAG)
    return bench_path, output_base

def run_gem5_cmd(config, output_dir):
    """
    根据配置字典 config，组装 gem5 命令并执行
    """
    # [关键修复] 必须先创建目录，否则后续 cwd=output_dir 会报错
    os.makedirs(output_dir, exist_ok=True)
    
    # [关键修复] 定义日志文件路径，否则 args 中引用会报 NameError
    stdout_file = os.path.join(output_dir, "sim.out")
    stderr_file = os.path.join(output_dir, "sim.err")
    
    bench_path, _ = get_paths(CURRENT_WORKLOAD)
    
    # 基础命令
    args = [
        GEM5_BINARY, SCRIPT_PATH,
        f"--cmd={bench_path}", 
        "--cpu-type=DerivO3CPU", "--caches", "--l2cache", "--mem-size=8GB",
        "--maxinsts=500000000",
        f"--benchmark_stdout={stdout_file}",
        f"--benchmark_stderr={stderr_file}",
        # 固定 L2 参数
        "--l2_mshrs=64",
        "--l2_tgts_per_mshr=8",
        "--l2_data_latency=15",
        "--l2_tag_latency=15",
        "--l2_write_buffers=8",
        "--l2_sequential_access=False",
    ]

    # 动态参数拼接
    for k, v in config.items():
        args.append(f"--{k}={v}")

    print(f"[INFO] Running gem5 in {output_dir} ...")
    
    # 执行命令
    # 注意：如果目录未创建，这里设置 cwd 会抛出 FileNotFoundError
    subprocess.run(args, cwd=output_dir, check=True)

def save_config_file(config, filepath):
    """保存配置到文件，用于后续提取"""
    with open(filepath, "w") as f:
        for k, v in config.items():
            f.write(f"{k}: {v}\n")

def run_sample_task(sample_id, config, workload="atax"):
    global CURRENT_WORKLOAD
    CURRENT_WORKLOAD = workload
    
    _, output_base = get_paths(workload)
    output_dir = os.path.join(output_base, f"run_{sample_id}")

    # 检查断点续传
    if os.path.exists(os.path.join(output_dir, "config.txt")):
        print(f"[SKIP] run_{sample_id} already done.")
        return sample_id

    try:
        run_gem5_cmd(config, output_dir)
        save_config_file(config, os.path.join(output_dir, "config.txt"))
        print(f"[INFO] Sample {sample_id} done.")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Gem5 run failed for sample {sample_id}: {e}")
        raise e 
    except Exception as e:
        print(f"[ERROR] Unexpected error in sample {sample_id}: {e}")
        raise e
    
    return sample_id

def get_completed_samples():
    """获取已经完成的样本ID列表"""
    # 动态获取路径
    _, output_base = get_paths(CURRENT_WORKLOAD)
    
    completed = set()
    if not os.path.exists(output_base):
        return completed
        
    for i in range(10000): 
        run_dir = os.path.join(output_base, f"run_{i}")
        if os.path.exists(os.path.join(run_dir, "config.txt")):
            completed.add(i)
        elif i > 500 and not os.path.exists(run_dir):
             pass 
    return completed
