#!/bin/bash

# ========================================================
# DSE 全流程自动化脚本 (支持闭环迭代)
# ========================================================
# ========================================================
# 0. 日志配置 (新增部分)
# ========================================================
# Notes:
# - This script orchestrates a closed-loop DSE pipeline across multiple stages.
# - All stdout/stderr are captured to a per-run log file for traceability.
# - Results are organized by workload + experiment tag (timestamp).
# 获取当前时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

# 定义日志目录 (例如放在 results 下的 logs 文件夹)
LOG_DIR="/home/zhoushijun/framework_PolyBench/result/BoomExplorer/logs/${WORKLOAD}"
mkdir -p "$LOG_DIR"

# 定义日志文件路径
LOG_FILE="${LOG_DIR}/run_${TIMESTAMP}.log"

echo "📝 日志将保存至: $LOG_FILE"

# === 关键：开始重定向 ===
# 将后续所有的 标准输出(1) 和 错误输出(2) 都通过 tee 输出到屏幕和文件
# 这里的 exec > >(...) 是 bash 的进程替换功能
# After this point, every echo/command output is logged.
exec > >(tee -i "$LOG_FILE") 2>&1
# ========================================================
# 使用时间戳作为实验的唯一标识，例如: ORt_20231230_120000
EXP_TAG="Pre_$(date +"%Y%m%d_%H%M%S")"
echo "🆔 本次实验标签: $EXP_TAG"

# ========================================================
# 1. 参数检查
if [ "$#" -lt 5 ]; then
    echo "使用方法: $0 <负载名称> <并行进程数> <初始样本数> <迭代轮数> <每轮样本数>"
    echo "  示例: $0 atax 64 200 5 15"
    echo "  支持负载: atax, bicg, correlation, gesummv, mvt"
    exit 1
fi

# --- 接收位置参数 ---
WORKLOAD=$1          # 新增: 负载名称
WORKERS=$2
INIT_SAMPLES=$3
ITERATIONS=$4
BATCH_SIZE=$5
# Parameter meanings:
# - WORKLOAD: benchmark name (PolyBench workload)
# - WORKERS: parallelism for simulation/processing tasks
# - INIT_SAMPLES: number of initial design points to simulate
# - ITERATIONS: number of closed-loop iterations
# - BATCH_SIZE: number of new points recommended per iteration

# --- 脚本文件名定义 (与上传的文件名保持一致) ---
# These Python scripts implement each pipeline stage.
SCRIPT_INIT="_01_initialize.py"
SCRIPT_POWER="_02_calc_power.py"
SCRIPT_EXTRACT="_03_extract_metrics.py"
SCRIPT_DATASET="_04_create_dataset.py"
SCRIPT_TRAIN="_05_train_surrogate.py"
SCRIPT_RECOMMEND="_07_run_recommended.py"
SCRIPT_PARETO="_08_calc_pareto.py"

# 结果输出目录 (需要与 Python 脚本中的 BASE_DIR 保持一致)
# 这里假设 Python 脚本中硬编码的路径也是这个结构，主要用于 Shell 里的目录检查
RESULT_DIR_BASE="/home/zhoushijun/sim/gem5/m5out/poly_sim/${WORKLOAD}/${EXP_TAG}"

echo "⚙️  配置: 负载=$WORKLOAD, 线程=$WORKERS, 初始=$INIT_SAMPLES, 迭代=$ITERATIONS 轮"

# 错误处理函数
# Any non-zero exit code from a step will terminate the pipeline.
check_error() {
    if [ $? -ne 0 ]; then
        echo "❌ [Error] 步骤 $1 执行失败！脚本终止。"
        exit 1
    fi
}

echo "========================================================"
echo "🚀 开始执行 DSE 全流程 (闭环迭代模式)"
echo "========================================================"

# ========================================================
# 阶段 1: 初始化 (Initialization Phase)
# ========================================================
echo "########################################################"
echo "STAGE 1: 初始化采样与模型训练(自动判断是否跳过)"
echo "########################################################"
# 开始计时
T_START_INIT=$(date +%s)

# Dataset path used to detect whether initialization can be skipped.
DATASET_FILE="/home/zhoushijun/framework_PolyBench/result/BoomExplorer/${WORKLOAD}/${EXP_TAG}/${WORKLOAD}.txt"

if [ -f "$DATASET_FILE" ]; then
    echo "⚠️  检测到数据集 $DATASET_FILE 已存在！"
    echo "⏭️  跳过初始化仿真与提取步骤，直接加载现有数据..."
    
    # 1. 仅运行模型训练（基于已有数据）
    echo "5️⃣  [Surrogate] 基于现有数据训练代理模型..."
    python3 $SCRIPT_TRAIN --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Init Train"

    # 2. 【关键修正】更新 CURRENT_TOTAL 为实际行数
    # wc -l 用于统计行数，awk 提取数字
    EXISTING_COUNT=$(wc -l < "$DATASET_FILE")
    # 去除可能的空格
    CURRENT_TOTAL=$(echo $EXISTING_COUNT | tr -d ' ')
    
    echo "📊  已同步当前样本总数: $CURRENT_TOTAL (原设定初始值: $INIT_SAMPLES)"

else
    # --- 原有的完整初始化流程 ---
    echo "🆕  未检测到数据集，开始完整初始化流程..."
    
    echo "1️⃣  [Simulation] 运行初始 Gem5 仿真..."
    # Generate initial design points and run gem5 simulations.
    python3 $SCRIPT_INIT --max_workers $WORKERS --n_samples $INIT_SAMPLES --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Init Simulation"

    echo "2️⃣  [Power] 运行 McPAT 计算功耗..."
    # Compute power for each simulated run.
    python3 $SCRIPT_POWER --workload $WORKLOAD --max_runs $INIT_SAMPLES --workers $WORKERS --experiment_tag $EXP_TAG
    check_error "Init Power"

    echo "3️⃣  [Extract] 提取指标..."
    # Parse gem5 outputs and extract metrics into structured files.
    python3 $SCRIPT_EXTRACT --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Init Extract"

    echo "4️⃣  [Dataset] 生成初始数据集..."
    # Consolidate extracted metrics into a dataset file.
    python3 $SCRIPT_DATASET --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Init Dataset"

    echo "5️⃣  [Surrogate] 训练初始代理模型..."
    # Train the initial surrogate model from the dataset.
    python3 $SCRIPT_TRAIN --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Init Train"
    
    # 初始化流程走完，总数即为参数设定的初始数
    CURRENT_TOTAL=$INIT_SAMPLES
fi
# 结束计时与统计
T_END_INIT=$(date +%s)
ELAPSED_INIT=$((T_END_INIT - T_START_INIT))

echo "📊 [Statistics] 计算初始化阶段帕累托指标..."
# Record Pareto-front statistics and timing for the init stage.
python3 $SCRIPT_PARETO --workload $WORKLOAD --stage "Init" --elapsed_time $ELAPSED_INIT --experiment_tag $EXP_TAG
# ========================================================
# 阶段 2: 迭代循环
# ========================================================

for (( i=1; i<=$ITERATIONS; i++ ))
do
    echo "🔄 === Iteration $i / $ITERATIONS ($WORKLOAD) ==="
    # 循环开始计时
    T_START_LOOP=$(date +%s)
    # --- Step 6.1: 推荐并运行仿真 ---
    echo "🔹 [Loop-Sim] 获取推荐点并运行仿真..."
    
    # ✅ [修正] 添加 --n_samples 参数
    # Recommend new design points (batch) and run gem5 for them.
    python3 $SCRIPT_RECOMMEND --workers $WORKERS --workload $WORKLOAD --n_samples $BATCH_SIZE --experiment_tag $EXP_TAG
    
    check_error "Loop Recommendation"

    # --- Step 6.2: 目录重命名 ---
    # 目的：将 run_opt_X 重命名为 run_N，以便 _02 和 _03 脚本识别
    # 使用动态的 RESULT_DIR_BASE
    echo "🔹 [Loop-Rename] 正在合并新样本目录..."
    
    # 1. 找到当前最大的 run_ID
    # 查找 result 目录下所有 run_ 数字目录，取最大值
    # 注意：需确保 RESULT_DIR_BASE 路径正确，如果脚本在其他位置运行，可能需要调整 cd 命令
    # 这里我们假设脚本和结果在同一文件系统下，直接操作
    
    cd $RESULT_DIR_BASE || { echo "❌ 无法进入结果目录 $RESULT_DIR_BASE"; exit 1; }
    
    # 获取所有 run_opt_* 目录
    # These directories are produced by the recommendation script.
    OPT_DIRS=(run_opt_*)
    
    if [ ! -e "${OPT_DIRS[0]}" ]; then
        echo "⚠️  [Warning] 未检测到 run_opt_* 目录，可能是推荐脚本未生成新样本。跳过本轮后续步骤。"
        # 切回原目录
        cd - > /dev/null
        continue
    fi

    # 找到当前最大的数字后缀 (例如 run_0200 -> 200)
    # 这里的正则提取 run_ 后面的数字，排序，取最大
    # This ensures new IDs are strictly increasing.
    LAST_ID=$(ls -d run_* 2>/dev/null | grep -E '^run_[0-9]+$' | sed 's/run_//' | sort -rn | head -1)
    # 如果没有找到任何 run_ 数字目录 (极不可能)，设为 -1
    if [ -z "$LAST_ID" ]; then LAST_ID=-1; fi
    
    # 移除前导零 (以防 octal 解析错误)
    LAST_ID=$((10#$LAST_ID))
    
    echo "    当前最大样本 ID: $LAST_ID"
    
    count=0
    for DIR in "${OPT_DIRS[@]}"; do
        # 计算新 ID
        NEXT_ID=$((LAST_ID + 1 + count))
        # 格式化为 run_XXXX (与 _03 脚本的重命名逻辑保持一致，或者直接用数字让 _03 去处理)
        # 这里直接用 run_数字，让 _03_extract_metrics.py 的 rename_runs 去统一格式化
        NEW_NAME="run_${NEXT_ID}"
        
        echo "    Renaming $DIR -> $NEW_NAME"
        mv "$DIR" "$NEW_NAME"
        
        count=$((count + 1))
    done
    
    # 更新总样本数
    CURRENT_TOTAL=$((CURRENT_TOTAL + count))
    echo "    本轮新增样本: $count, 当前总样本数: $CURRENT_TOTAL"
    
    # 切回脚本所在目录
    cd - > /dev/null

    # --- Step 6.3: 运行 McPAT ---
    echo "🔹 [Loop-Power] 计算新样本功耗..."
    # Recalculate power up to CURRENT_TOTAL runs (including new samples).
    python3 $SCRIPT_POWER --workload $WORKLOAD --max_runs $CURRENT_TOTAL --workers $WORKERS --experiment_tag $EXP_TAG
    check_error "Loop Power"

    # --- Step 6.4: 提取与更新数据集 ---
    echo "🔹 [Loop-Extract] 更新数据集..."
    # Extract new metrics and append/update dataset.
    python3 $SCRIPT_EXTRACT --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Loop Extract"
    
    python3 $SCRIPT_DATASET --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Loop Dataset"

    # --- Step 6.5: 重新训练模型 ---
    echo "🔹 [Loop-Train] 微调代理模型..."
    # Incremental training on updated dataset.
    python3 $SCRIPT_TRAIN --workload $WORKLOAD --experiment_tag $EXP_TAG
    check_error "Loop Train"
    # 循环结束计时与统计
    T_END_LOOP=$(date +%s)
    ELAPSED_LOOP=$((T_END_LOOP - T_START_LOOP))
    
    echo "📊 [Statistics] 计算第 $i 轮帕累托指标..."
    python3 $SCRIPT_PARETO --workload $WORKLOAD --stage "Iter_$i" --elapsed_time $ELAPSED_LOOP --experiment_tag $EXP_TAG
done

echo "========================================================"
echo "🎉 全流程迭代结束！最终样本总数: $CURRENT_TOTAL"
echo "📂 最终模型与数据请检查 surrogate_model 目录。"
echo "========================================================"
