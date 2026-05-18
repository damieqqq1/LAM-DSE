import pandas as pd
import argparse
import os
import sys

# ==========================================
# 核心算法 (源自 tool_pareto_utils.py)
# ==========================================
def dominates(p, q):
    """判断点p是否支配点q (最小化问题)"""
    return all(x <= y for x, y in zip(p, q)) and any(x < y for x, y in zip(p, q))

def get_pareto_front(points, params):
    """
    筛选帕累托前沿
    :param points: 目标值列表 [[cpi, power], ...]
    :param params: 对应的参数/ID列表 [run_0, run_1, ...]
    :return: (pareto_points, pareto_params)
    """
    pareto_points = []
    pareto_params = []
    
    for i, p in enumerate(points):
        # 检查p是否被当前前沿中的任何点支配
        if not any(dominates(existing_p, p) for existing_p in pareto_points):
            # 如果p不被支配，则移除前沿中所有被p支配的点
            # 这种过滤方式确保前沿始终只包含互不支配的点
            combined = [(ex_p, ex_par) for ex_p, ex_par in zip(pareto_points, pareto_params) 
                        if not dominates(p, ex_p)]
            
            # 解包
            if combined:
                pareto_points, pareto_params = zip(*combined)
                pareto_points = list(pareto_points)
                pareto_params = list(pareto_params)
            else:
                pareto_points = []
                pareto_params = []
            
            # 将新点加入
            pareto_points.append(p)
            pareto_params.append(params[i])
            
    return pareto_points, pareto_params

def calculate_phv(pareto_front, reference_point):
    """
    计算超体积 (Hypervolume) - 2D版本
    :param pareto_front: 前沿点集 [[x1, y1], [x2, y2], ...]
    :param reference_point: 参考点 (ref_x, ref_y)
    :return: phv value
    """
    # 1. 过滤掉超过参考点的点 (对于最小化问题，点必须小于参考点)
    valid_points = [p for p in pareto_front 
                    if p[0] <= reference_point[0] and p[1] <= reference_point[1]]
    
    if not valid_points:
        return 0.0
        
    # 2. 按第一维度(CPI)排序
    sorted_points = sorted(valid_points, key=lambda x: x[0])
    
    # 3. 计算阶梯面积
    phv = 0.0
    # 当前的"盖子"高度，初始为参考点的Y
    current_y = reference_point[1]
    
    for p in sorted_points:
        width = reference_point[0] - p[0]
        height = current_y - p[1]
        
        # 只有当构建出的矩形高度为正时才累加
        if height > 0:
            phv += width * height
            # 更新盖子高度为当前点的Y (因为后续点的X更大，Y必须更小才能在Pareto前沿上，但计算面积时是用上一层的高度差)
            # 修正算法逻辑：标准算法是累加 (Ref_X - P_i_X) * (P_i-1_Y - P_i_Y)
            # 这里简化逻辑：
            # 每一块的面积 = (参考点X - 当前点X) * (上一个有效Y - 当前点Y)
            current_y = p[1]
            
    return phv

# ==========================================
# 主逻辑
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Calculate Hypervolume from metrics_summary.csv")
    parser.add_argument("--file", type=str, default="metrics_summary.csv", help="Path to csv file")
    # 默认参考点设为 (8.0, 4.0)
    parser.add_argument("--ref_cpi", type=float, default=8.0, help="Reference point for CPI")
    parser.add_argument("--ref_power", type=float, default=4.0, help="Reference point for Power")
    args = parser.parse_args()

    # 1. 检查文件
    if not os.path.exists(args.file):
        print(f"❌ 错误: 找不到文件 {args.file}")
        sys.exit(1)

    print(f"正在读取 {args.file} ...")
    try:
        df = pd.read_csv(args.file)
    except Exception as e:
        print(f"❌ 读取CSV失败: {e}")
        sys.exit(1)

    # 2. 检查列名
    required_cols = ['run', 'CPI', 'Power(W)']
    for col in required_cols:
        if col not in df.columns:
            print(f"❌ CSV中缺少列: {col}")
            sys.exit(1)

    # 3. 提取有效数据
    # 过滤掉包含空值或inf的行
    df_clean = df.dropna(subset=['CPI', 'Power(W)'])
    
    points = df_clean[['CPI', 'Power(W)']].values.tolist()
    ids = df_clean['run'].tolist()

    print(f"有效样本数: {len(points)}")
    print(f"使用参考点: (CPI={args.ref_cpi}, Power={args.ref_power})")

    # 4. 计算帕累托前沿
    p_points, p_ids = get_pareto_front(points, ids)
    
    # 5. 计算超体积
    ref_point = (args.ref_cpi, args.ref_power)
    phv = calculate_phv(p_points, ref_point)

    # 6. 输出结果
    print("-" * 50)
    print(f"🏆 帕累托前沿点数量: {len(p_points)}")
    print(f"📦 超体积 (Hypervolume): {phv:.6f}")
    print("-" * 50)
    print("前沿点详情 (按CPI排序):")
    
    # 排序展示
    combined_pareto = sorted(zip(p_ids, p_points), key=lambda x: x[1][0])
    for pid, (cpi, power) in combined_pareto:
        print(f"  [{pid}] CPI: {cpi:.4f}, Power: {power:.4f}")

if __name__ == "__main__":
    main()
# 使用默认参考点 (8.0, 4.0)
# python3 tool_calc_hypervolume.py

# # 指定其他 CSV 文件
# python3 tool_calc_hypervolume.py --file /path/to/your/metrics_summary.csv
# python3 tool_calc_hypervolume.py --file /home/zhoushijun/framework_PolyBench/result/BoomExplorer/mvt/Mixed_II_20260318_060823/metrics_summary.csv

# # 指定自定义参考点
# python3 tool_calc_hypervolume.py --ref_cpi 10.0 --ref_power 5.0
