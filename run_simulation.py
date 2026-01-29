import gem5_adapter

# ========================================================
# 1. 定义你的手动配置 (Handwritten Config)
# ========================================================
# 注意：gem5_adapter 接收的字典 key 必须直接对应 se.py 的命令行参数
# 因此，像 "pipeline_width" 这种宏观参数需要手动展开为 fetchWidth 等 7 个参数。

my_manual_config = {
    # --- 频率 ---
    "cpu-clock": "3GHz",

    # --- 流水线宽度 (假设 pipeline_width = 8) ---
    # 必须显式写出以下 7 个参数，se.py 才能识别
    "fetchWidth": 8,
    "decodeWidth": 8,
    "renameWidth": 8,
    "dispatchWidth": 8,
    "issueWidth": 8,
    "wbWidth": 8,
    "commitWidth": 8,

    # --- 前端缓冲 ---
    "fetchBufferSize": 16,
    "fetchQueueSize": 32,

    # --- 分支预测 (Branch Predictor) ---
    # 可选: "BiModeBP", "TournamentBP"
    "branchPred_type": "TournamentBP",
    "branchPred_globalPredictorSize": 8192,
    "branchPred_choicePredictorSize": 8192,
    "branchPred_ras_numEntries": 32,
    "branchPred_btb_numEntries": 4096,

    # --- 乱序执行核心资源 (ROB, Regs, Queues) ---
    "numROBEntries": 192,
    "numPhysIntRegs": 256,
    "numPhysFloatRegs": 256,
    "numIQEntries": 64,
    "LQEntries": 32,
    "SQEntries": 32,

    # --- 功能单元数量 (Function Units) ---
    "IntALU": 6,
    "IntMultDiv": 2,
    "FpALU": 4,
    "FpMultDiv": 2,

    # --- 缓存配置 (Cache) ---
    "cacheline_size": 64,
    "l1i_size": "32kB",
    "l1i_assoc": 4,
    "l1d_size": "32kB",
    "l1d_assoc": 4,
    "l2_size": "1MB",
    "l2_assoc": 8
}

# ========================================================
# 2. 调用 Adapter 运行仿真
# ========================================================

def main():
    # 你可以指定一个特定的 ID，结果会生成在 output_dir/run_{custom_id} 目录下
    # 建议使用一个较大的 ID 避免和批量生成的 run_0, run_1... 冲突
    custom_id = 9999 

    print(f"🚀 开始运行手动配置仿真 (ID={custom_id})...")
    
    # 直接调用 adapter 的任务函数
    # 它会自动处理文件夹创建、命令拼接、config.txt 保存等工作
    try:
        gem5_adapter.run_sample_task(custom_id, my_manual_config)
        print(f"✅ 仿真完成！结果保存在 run_{custom_id} 目录中。")
    except Exception as e:
        print(f"❌ 仿真失败: {e}")

    # 提示后续步骤
    print("\n[后续步骤提示]")
    print(f"要获取 PPA 数据，你需要针对 run_{custom_id} 运行 McPAT。")
    print(f"注意：原有的 _02_calc_power.py 默认只扫描 0 到 MAX_RUNS，")
    print(f"你可能需要修改 _02 脚本，或者单独处理这个 run_{custom_id}。")

if __name__ == "__main__":
    main()