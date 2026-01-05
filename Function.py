def dominates(p, q):
    """
    判断点p是否支配点q
    
    参数:
        p (tuple/list): 第一个点，包含多个目标函数值
        q (tuple/list): 第二个点，包含多个目标函数值
        
    返回:
        bool: 如果p在所有目标上都不差于q，且至少在一个目标上严格优于q，则返回True
        
    解释:
        1. 对于最小化问题，更小的值更好
        2. p支配q意味着p在所有目标上都不比q差(<=)
        3. 且至少在一个目标上比q好(<)
        4. 例如: p=(1,2)支配q=(1,3)，因为第二个目标2<3
    """
    return all(x <= y for x, y in zip(p, q)) and any(x < y for x, y in zip(p, q))


def paretoFront(points, parameter):
    """
    计算Pareto前沿（非支配解集）
    
    参数:
        points (list): 目标函数值列表，每个元素是一个点的多目标值
        parameter (list): 与points对应的参数列表，每个元素是该点的决策变量值
        
    返回:
        tuple: 包含两个列表:
            - Pareto前沿上的目标函数值
            - 对应的决策变量参数
            
    算法步骤:
        1. 遍历所有点
        2. 对每个点检查是否被当前Pareto前沿中的任何点支配
        3. 如果未被支配，则:
           a. 从当前前沿中移除所有被该新点支配的点
           b. 将该新点加入前沿
    """
    pareto_points = []  # 存储Pareto前沿的目标函数值
    pareto_par = []     # 存储对应的决策变量参数
    
    for i in range(len(points)):
        p = points[i]
        # 检查当前点p是否被Pareto前沿中的任何点支配
        is_dominated = any(dominates(q, p) for q in pareto_points)
        
        if not is_dominated:
            # 从当前Pareto前沿中移除所有被p支配的点
            # 同时维护点和参数的对应关系
            filtered = [(q, par) for q, par in zip(pareto_points, pareto_par) if not dominates(p, q)]
            pareto_points = [q for q, par in filtered]
            pareto_par = [par for q, par in filtered]
            
            # 将新点加入Pareto前沿
            pareto_points.append(p)
            pareto_par.append(parameter[i])
    
    return pareto_points, pareto_par


def calPHV(pareto_front, reference_point):
    """
    计算超体积指标(Hypervolume Indicator)
    
    参数:
        pareto_front (list): Pareto前沿点集，每个点是一个(x,y)坐标
        reference_point (tuple): 参考点坐标(reference point)
        
    返回:
        float: Pareto前沿相对于参考点的超体积
        
    算法说明:
        1. 按x坐标对Pareto前沿排序
        2. 从参考点向Pareto前沿点构建矩形
        3. 累加这些矩形的面积和
        
    注意:
        - 假设是二维最小化问题
        - 参考点通常取最差的目标函数值
        - 超体积越大表示解集质量越好
    """
    # 按x坐标升序排序（最小化问题）
    sorted_points = sorted(pareto_front, key=lambda p: p[0])
    
    x_ref, y_ref = reference_point
    hypervolume = 0.0
    
    # 初始化前一个点的y坐标为参考点的y坐标
    prev_y = y_ref
    
    # 遍历排序后的Pareto前沿点
    for point in sorted_points:
        x, y = point
        
        # 计算当前矩形的宽度和高度
        # 宽度 = 参考点x - 当前点x
        # 高度 = 前一个点的y - 当前点y
        width = x_ref - x
        height = prev_y - y
        
        # 累加矩形面积
        hypervolume += width * height
        
        # 更新前一个点的y坐标为当前点的y坐标
        prev_y = y
    
    return hypervolume