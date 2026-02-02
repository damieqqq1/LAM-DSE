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
MAX_RETRIES = 3  # 最大重试次数

client = OpenAI(api_key=API_KEY, base_url=API_BASE)

def get_design_space_str():
    """获取设计空间的 JSON 字符串描述"""
    ds = config_source.get_design_space_config()
    return json.dumps(ds, indent=2)

def get_design_space_str():
    ds = config_source.get_design_space_config()
    return json.dumps(ds, indent=2)

def snap_to_design_space(llm_config, design_space):
    """
    核心防御机制：将 LLM 的输出吸附到最近的合法离散值
    吸附并记录 Raw vs Snapped
    """
    valid_config = {}
    changes_log = [] # 用于记录被修改的参数

    for key, valid_options in design_space.items():
        # 1. 缺失处理
        if key not in llm_config:
            # 默认取第一个，或者随机
            valid_config[key] = valid_options[0]
            continue
            
        val = llm_config[key]
        snapped_val = val
        
        # 2. 吸附逻辑
        if val in valid_options:
            valid_config[key] = val
        else:
            # 数字类型：找最近
            if isinstance(valid_options[0], (int, float)):
                try:
                    val_float = float(val)
                    closest = min(valid_options, key=lambda x: abs(float(x) - val_float))
                    snapped_val = closest
                except:
                    snapped_val = valid_options[0]
            # 字符串类型：非法则默认
            else:
                snapped_val = valid_options[0]
            
            valid_config[key] = snapped_val
            
            # 记录差异
            if str(val) != str(snapped_val):
                changes_log.append(f"{key}: {val} -> {snapped_val}")

    # 打印日志 (仅当有修改时，或者你可以选择总是打印)
    if changes_log:
        print(f"   ⚠️ [Snap Log] Replaced invalid values:")
        for log in changes_log:
            print(f"      - {log}")
            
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
    print(f"🤖 [LLM Advisor] 正在思考 (Target: {n_candidates} samples)...")
    
    design_space = config_source.get_design_space_config()
    good_ex, bad_ex = get_history_context(csv_path)
    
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
    
    # === 增加重试机制 (Fix Risk 5) ===
    for attempt in range(MAX_RETRIES):
        try:
            print(f"   -> API Call Attempt {attempt + 1}/{MAX_RETRIES}...")
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={ "type": "json_object" },
                temperature=0.8
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            raw_list = data.get("recommendations", [])
            
            if not raw_list:
                print("   ⚠️ LLM 返回了空列表，重试...")
                continue

            final_list = []
            for raw_cfg in raw_list:
                # 调用带日志的吸附函数
                snapped = snap_to_design_space(raw_cfg, design_space)
                final_list.append(snapped)
                
            print(f"🤖 [LLM Advisor] 成功生成 {len(final_list)} 个配置。")
            return final_list[:n_candidates]
            
        except Exception as e:
            print(f"❌ [LLM Advisor] Error (Attempt {attempt+1}): {e}")
            time.sleep(2) # 失败后冷却 2 秒

    print("❌ [LLM Advisor] 达到最大重试次数，放弃本次 LLM 推荐，回退到纯 EHVI。")
    return [] # 返回空，触发降级逻辑

if __name__ == "__main__":
    # 测试代码
    path = "/home/zhoushijun/framework_PolyBench/result/BoomExplorer/atax/Pre/metrics_summary.csv"
    res = propose_configurations("atax", 2, path)
    print(json.dumps(res, indent=2))