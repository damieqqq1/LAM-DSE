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
    parser.add_argument("--experiment_tag", type=str, default="ORt", help="Experiment directory tag")

    args = parser.parse_args()

    workload = args.workload
    tag = args.experiment_tag
    # 路径配置 (需与之前的脚本保持一致)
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

    # 筛选有效数据 (CPI 和 Power 必须非空)
    df = df.dropna(subset=['CPI', 'Power(W)'])
    
    if len(df) == 0:
        print("⚠️ [Pareto Calc] 数据集为空")
        return

    # 2. 准备数据进行帕累托计算
    # 目标：最小化 CPI, 最小化 Power
    points = df[['CPI', 'Power(W)']].values.tolist()
    # 使用 'run' 列作为参数标识 (例如 run_0001)
    params = df['run'].tolist()

    # 3. 计算帕累托前沿 (调用 Function.py)
    # paretoFront 返回 (points, parameters)
    p_points, p_params = paretoFront(points, params)
    
    # 4. 计算超体积 (PHV)
    # ⚠️ 关键：参考点 (Reference Point) 的选择。
    # 为了保证不同迭代间 PHV 的可比性，参考点最好是固定的，或者基于初始样本的最差值。
    # ✅ 修改：硬编码参考点 (CPI=8.0, Power=4.0)
    ref_point = (8.0, 4.0)
    
    phv = calPHV(p_points, ref_point)

    # 5. 输出统计信息
    print("="*60)
    print(f"📊 [{args.stage}] 统计报告")
    print(f"⏱️  本阶段耗时: {args.elapsed_time:.2f} s")
    print(f"📐 参考点 (Ref Point): {ref_point}")
    print(f"📈 帕累托解集数量: {len(p_params)}")
    print(f"📦 超体积 (Hypervolume): {phv:.6f}")
    print("-" * 30)
    print("🏆 当前帕累托最优解 (Top 5):")
    # 简单的排序展示
    sorted_pareto = sorted(zip(p_params, p_points), key=lambda x: x[1][0]) # 按 CPI 排序
    for pid, vals in sorted_pareto[:5]:
        print(f"   - {pid}: CPI={vals[0]:.4f}, Power={vals[1]:.4f}")
    if len(sorted_pareto) > 5:
        print(f"   ... (共 {len(sorted_pareto)} 个)")
    print("="*60)

    # 6. 保存历史记录
    # 如果文件不存在，写入表头
    write_header = not os.path.exists(log_file)
    
    with open(log_file, "a") as f:
        if write_header:
            f.write("stage,timestamp,elapsed_time,total_samples,pareto_count,phv,ref_point_cpi,ref_point_power\n")
        
        current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        f.write(f"{args.stage},{current_time},{args.elapsed_time},{len(df)},{len(p_params)},{phv},{ref_point[0]},{ref_point[1]}\n")
    
    print(f"✅ 帕累托统计已追加到 {log_file}")

if __name__ == "__main__":
    main()