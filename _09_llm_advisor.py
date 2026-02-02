import pandas as pd
import json
import os
import random
import numpy as np
from openai import OpenAI  # 需要安装 openai 库: pip install openai
import _01_initialize as config_source
from Function import paretoFront # 复用帕累托计算函数

# ==========================================
# 配置区域 (请根据实际情况修改)
# ==========================================
# 这里使用 OpenAI 兼容接口，可替换为 DeepSeek, Claude, 或本地模型
API_KEY = os.getenv("LLM_API_KEY", "sk-xxxx") 
API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com/v1") 
MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-chat") 

client = OpenAI(api_key=API_KEY, base_url=API_BASE)

def get_design_space_str():
    """获取设计空间的 JSON 字符串描述"""
    ds = config_source.get_design_space_config()
    return json.dumps(ds, indent=2)

def snap_to_design_space(llm_config, design_space):
    """
    核心防御机制：将 LLM 的输出吸附到最近的合法离散值
    """
    valid_config = {}
    for key, valid_options in design_space.items():
        # 如果 LLM 漏了某个参数，随机补一个 (或者取默认值)
        if key not in llm_config:
            valid_config[key] = valid_options[0]
            continue
            
        val = llm_config[key]
        
        # 1. 精确匹配
        if val in valid_options:
            valid_config[key] = val
        else:
            # 2. 数字类型：找数值最接近的
            if isinstance(valid_options[0], (int, float)):
                try:
                    # 类型转换防止字符串数字
                    val_float = float(val)
                    closest = min(valid_options, key=lambda x: abs(float(x) - val_float))
                    valid_config[key] = closest
                except:
                    valid_config[key] = valid_options[0]
            # 3. 字符串类型：非法则取第一个默认值 (可扩展 Levenshtein 距离)
            else:
                valid_config[key] = valid_options[0]
                
    return valid_config

def get_history_context(csv_path, n_examples=5):
    """
    获取历史数据中的 'Good' (Pareto) 和 'Bad' (Recently Removed) 样本
    """
    if not os.path.exists(csv_path):
        return [], []
        
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['CPI', 'Power(W)'])
    if len(df) < 5:
        return [], []

    # 1. 计算当前帕累托前沿 (Good Examples)
    points = df[['CPI', 'Power(W)']].values.tolist()
    params = df.index.tolist()
    _, pareto_indices = paretoFront(points, params)
    
    pareto_df = df.loc[pareto_indices]
    
    # 2. 获取非帕累托点 (Bad Examples)
    # 策略：从最近的 Run ID 中取非帕累托点，代表"最近尝试但失败"的方向
    non_pareto_df = df.drop(pareto_indices)
    # 按 Run ID 倒序，取最近的失败样本
    # 假设 run 列格式为 run_123，提取数字排序
    try:
        non_pareto_df['run_num'] = non_pareto_df['run'].apply(lambda x: int(x.split('_')[-1]))
        non_pareto_df = non_pareto_df.sort_values('run_num', ascending=False)
    except:
        pass # 如果解析失败就随机
        
    # 3. 提取特征列 (前26列) 和目标
    feature_cols = config_source.get_ordered_keys()
    
    def format_examples(subset_df):
        examples = []
        # 随机取样避免每次都一样
        sample_size = min(len(subset_df), n_examples)
        if sample_size == 0: return []
        
        sampled = subset_df.sample(n=sample_size)
        
        for _, row in sampled.iterrows():
            ex = {}
            # 提取参数
            for k in feature_cols:
                if k == 'pipelineWidth': # 特殊处理
                     ex[k] = row.get('fetchWidth', row.get('pipelineWidth', 8))
                elif k in row:
                    ex[k] = row[k]
            # 添加结果
            ex['Result'] = {
                'CPI': round(row['CPI'], 4), 
                'Power': round(row['Power(W)'], 4)
            }
            examples.append(ex)
        return examples

    good_examples = format_examples(pareto_df)
    bad_examples = format_examples(non_pareto_df)
    
    return good_examples, bad_examples

def propose_configurations(workload, n_candidates, csv_path):
    """
    主入口：调用 LLM 生成 n_candidates 个配置
    """
    print(f"🤖 [LLM Advisor] 正在思考 (Target: {n_candidates} samples)...")
    
    design_space = config_source.get_design_space_config()
    good_ex, bad_ex = get_history_context(csv_path)
    
    # 构建 Prompt
    system_prompt = "You are an expert CPU architect optimizing for minimal CPI and Power."
    user_prompt = f"""
    Task: Recommend {n_candidates} new CPU configurations for workload '{workload}'.
    
    [Design Space - STRICT Constraints]
    You must select values ONLY from this list:
    {get_design_space_str()}
    
    [Knowledge Base]
    - Good Configurations (Low CPI/Power): {json.dumps(good_ex)}
    - Bad Configurations (High CPI/Power): {json.dumps(bad_ex)}
    
    [Output Format]
    Return a JSON object containing a list under the key "recommendations".
    Example: {{ "recommendations": [ {{ "cpu-clock": "2GHz", ... }}, ... ] }}
    """
    
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            response_format={ "type": "json_object" }, # 强制 JSON 模式 (如果模型支持)
            temperature=0.8 # 稍微高一点，鼓励探索
        )
        
        content = response.choices[0].message.content
        data = json.loads(content)
        raw_list = data.get("recommendations", [])
        
        # 后处理：吸附到合法空间
        final_list = []
        for raw_cfg in raw_list:
            snapped = snap_to_design_space(raw_cfg, design_space)
            final_list.append(snapped)
            
        print(f"🤖 [LLM Advisor] 成功生成 {len(final_list)} 个配置。")
        return final_list[:n_candidates]
        
    except Exception as e:
        print(f"❌ [LLM Advisor] 调用失败: {e}")
        return []

if __name__ == "__main__":
    # 测试代码
    path = "/home/zhoushijun/framework_PolyBench/result/BoomExplorer/atax/Pre/metrics_summary.csv"
    res = propose_configurations("atax", 2, path)
    print(json.dumps(res, indent=2))