import pandas as pd
import argparse
import os
import sys
import time
# 引入你提供的 Function.py 中的函数
from Function import paretoFront, calPHV

def main():
    parser = argparse.ArgumentParser(description="Calculate Pareto Metrics")
    parser.add_argument("--workload", type=str, required=True, help="Workload name")
    parser.add_argument("--stage", type=str, required=True, help="Current stage (e.g., 'Init', 'Iter_1')")
    parser.add_argument("--elapsed_time", type=float, default=0.0, help="Time spent in this stage (seconds)")
    parser.add_argument("--experiment_tag", type=str, default="Pre", help="Experiment directory tag")
    # [新增] 接收新样本的起始 ID，用于区分新旧样本
    parser.add_argument("--new_run_start_id", type=int, default=-1, help="The start ID of the new batch")

    args = parser.parse_args()

    workload = args.workload
    tag = args.experiment_tag
    base_dir = f"/home/zhoushijun/framework_PolyBench/result/BoomExplorer/{workload}/{tag}"
    metrics_csv = os.path.join(base_dir, "metrics_summary.csv")
    log_file = os.path.join(base_dir, "pareto_history.csv")

    if not os.path.exists(metrics_csv):
        print(f"❌ [Pareto Calc] 找不到 {metrics_csv}")
        return

    # 1. 加载数据
    try:
        df = pd.read_csv(metrics_csv)
    except Exception as e:
        print(f"❌ [Pareto Calc] 读取数据失败: {e}")
        return

    # 筛选有效数据
    df = df.dropna(subset=['CPI', 'Power(W)'])
    
    if len(df) == 0:
        print("⚠️ [Pareto Calc] 数据集为空")
        return

    # 2. 准备数据进行帕累托计算
    points = df[['CPI', 'Power(W)']].values.tolist()
    params = df['run'].tolist()

    # 3. 计算帕累托前沿
    # p_params 包含了所有非支配解（帕累托前沿）的 run_id
    p_points, p_params = paretoFront(points, params)
    
    # 转换为集合方便查找
    pareto_set = set(p_params)

    # =========================================================
    # [新增逻辑] 统计 新/旧 配置的 保留/移除 情况
    # =========================================================
    new_start_id = args.new_run_start_id
    
    old_kept = []      # 原有配置 - 被保留 (在 Pareto 前沿上)
    old_removed = []   # 原有配置 - 被移除 (被支配)
    new_kept = []      # 新配置 - 被保留 (进入 Pareto 前沿)
    new_removed = []   # 新配置 - 被移除 (被支配)

    # 只有在提供了有效 start_id 时才进行分类统计
    if new_start_id >= 0:
        for idx, row in df.iterrows():
            run_str = row['run'] # e.g., "run_123"
            
            # 提取数字 ID
            try:
                # 假设格式总是 run_XXXX 或 run_X
                run_id = int(run_str.split('_')[-1])
            except:
                continue # 跳过无法解析的行

            is_new_sample = (run_id >= new_start_id)
            is_pareto = (run_str in pareto_set)

            if is_new_sample:
                if is_pareto:
                    new_kept.append(run_str)
                else:
                    new_removed.append(run_str)
            else:
                # 旧样本
                if is_pareto:
                    old_kept.append(run_str)
                else:
                    old_removed.append(run_str)

    # 4. 计算超体积 (PHV)
    ref_point = (8.0, 4.0)
    phv = calPHV(p_points, ref_point)

    # 5. 输出统计信息
    print("="*60)
    print(f"📊 [{args.stage}] 统计报告")
    print(f"⏱️  本阶段耗时: {args.elapsed_time:.2f} s")
    print(f"📦 超体积 (Hypervolume): {phv:.6f}")
    print("-" * 30)
    print(f"📈 帕累托前沿总数: {len(p_params)}")
    
    if new_start_id >= 0:
        print("\n🔍 [进化分析 - Domination Analysis]")
        print(f"   ✅ [Old Kept] 原有保留: {len(old_kept)} 个")
        print(f"   ❌ [Old Rmv ] 原有淘汰: {len(old_removed)} 个 (被新/旧更优点支配)")
        print(f"   🌟 [New Kept] 新增入选: {len(new_kept)} 个 (成功扩展前沿)")
        print(f"   🗑️ [New Rmv ] 新增淘汰: {len(new_removed)} 个 (无效探索)")
        
        # 可选：打印具体的 ID (如果数量不多)
        if len(new_kept) > 0:
            print(f"       -> 新入选 ID: {', '.join(new_kept[:10])} ...")
    
    print("="*60)

    # 6. 保存历史记录 (增加几列统计信息)
    write_header = not os.path.exists(log_file)
    
    with open(log_file, "a") as f:
        # 修改 Header 以包含新的统计列
        if write_header:
            f.write("stage,timestamp,elapsed_time,total_samples,pareto_count,phv,old_kept,old_rmv,new_kept,new_rmv\n")
        
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        
        # 如果是 Init 阶段或未指定 ID，新旧统计填 0 或 N/A
        n_ok = len(old_kept) if new_start_id >= 0 else 0
        n_or = len(old_removed) if new_start_id >= 0 else 0
        n_nk = len(new_kept) if new_start_id >= 0 else 0
        n_nr = len(new_removed) if new_start_id >= 0 else 0

        f.write(f"{args.stage},{current_time},{args.elapsed_time},{len(df)},{len(p_params)},{phv},{n_ok},{n_or},{n_nk},{n_nr}\n")
    
    print(f"✅ 帕累托统计已追加到 {log_file}")

if __name__ == "__main__":
    main()