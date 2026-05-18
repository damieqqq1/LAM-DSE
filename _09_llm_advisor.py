import pandas as pd
import json
import os
import time
import numpy as np
from datetime import datetime # 新增导入用于时间戳
from openai import OpenAI
import _01_initialize as config_source
from tool_pareto_utils import paretoFront

# ==========================================
# 配置区域
# ==========================================
API_KEY = os.getenv("LLM_API_KEY", "sk-173b81e1d2444d358cc6c44572dc1256") 
API_BASE = os.getenv("LLM_API_BASE", "https://api.deepseek.com") 
MODEL_NAME = os.getenv("LLM_MODEL", "deepseek-reasoner") 
MAX_RETRIES = 3  # API 调用最大重试次数

client = OpenAI(api_key=API_KEY, base_url=API_BASE)

# ==========================================
# 辅助函数：设计空间与吸附
# ==========================================
def get_design_space_str():
    ds = config_source.get_design_space_config()
    return json.dumps(ds, indent=2)

def snap_to_design_space(llm_config, design_space):
    """
    将 LLM 输出吸附到最近的合法值，并记录修改日志
    """
    valid_config = {}
    changes_log = [] 

    for key, valid_options in design_space.items():
        # 1. 缺失处理
        if key not in llm_config:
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
            # 字符串类型：非法则取默认
            else:
                snapped_val = valid_options[0]
            
            valid_config[key] = snapped_val
            
            # 记录差异 (仅当值确实改变时)
            if str(val) != str(snapped_val):
                changes_log.append(f"{key}: {val} -> {snapped_val}")

    if changes_log:
        print(f"   ⚠️ [Snap Log] Replaced invalid values:")
        for log in changes_log:
            print(f"      - {log}")
            
    return valid_config

# ==========================================
# 上下文获取逻辑 A: 进化模式 (Incremental Evolution)
# ==========================================
def get_evolution_context(json_path, n_limit=5):
    """
    读取 _08.py 生成的进化分类数据 (新晋/保留/淘汰)
    n_limit: 每类最多保留的样本数，防止 Token 爆炸
    """
    if not os.path.exists(json_path):
        return None
    
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
            
        details = data.get("details", {})
        
        # 从 JSON 中提取四类数据，并进行截断
        context = {
            "new_kept": details.get("new_kept", [])[:n_limit],    # 最重要：成功的变异
            "old_removed": details.get("old_removed", [])[:n_limit], # 对比组：被淘汰的旧王
            "new_removed": details.get("new_removed", [])[:n_limit], # 避坑组：失败的尝试
            "old_kept": details.get("old_kept", [])[:n_limit]     # 锚点组：稳态解
        }
        
        # 如果没有任何"新晋"样本，说明上一轮进化停滞，可能不需要进化模式
        if not context["new_kept"] and not context["old_kept"]:
            return None
            
        return context
    except Exception as e:
        print(f"⚠️ [LLM Advisor] 读取进化上下文失败: {e}")
        return None

# ==========================================
# 上下文获取逻辑 B: 冷启动/全局模式 (Global History)
# ==========================================
def get_history_context_fallback(csv_path, n_good=5, n_bad=5):
    """
    智能采样回退方案：当没有进化数据时使用 (如 Iter_1)
    """
    if not os.path.exists(csv_path):
        return [], []
    
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['CPI', 'Power(W)'])
    if len(df) < (n_good + n_bad):
        return [], [] # 样本太少，不给上下文

    # 1. Good Examples (Pareto Front - Uniform Sampling)
    points = df[['CPI', 'Power(W)']].values.tolist()
    params = df.index.tolist()
    _, pareto_indices = paretoFront(points, params)
    pareto_df = df.loc[pareto_indices]
    
    good_examples = []
    if not pareto_df.empty:
        pareto_df = pareto_df.sort_values(by='CPI', ascending=True)
        # 均匀采样索引
        indices = np.linspace(0, len(pareto_df) - 1, min(len(pareto_df), n_good), dtype=int)
        good_examples = _format_df_to_list(pareto_df.iloc[indices])

    # 2. Bad Examples (Recent Failures)
    non_pareto_df = df.drop(pareto_indices)
    bad_examples = []
    if not non_pareto_df.empty:
        try:
            # 按 run_id 倒序取最近的失败点
            non_pareto_df['run_num'] = non_pareto_df['run'].apply(
                lambda x: int(x.split('_')[-1]) if '_' in str(x) else 0
            )
            recent_bad = non_pareto_df.sort_values('run_num', ascending=False).head(n_bad)
            bad_examples = _format_df_to_list(recent_bad)
        except:
            bad_examples = _format_df_to_list(non_pareto_df.sample(min(len(non_pareto_df), n_bad)))

    return good_examples, bad_examples

def _format_df_to_list(subset_df):
    examples = []
    feature_cols = config_source.get_ordered_keys()
    for _, row in subset_df.iterrows():
        ex = {}
        for k in feature_cols:
            if k == 'pipelineWidth': 
                 ex[k] = row.get('fetchWidth', row.get('pipelineWidth', 8))
            elif k in row:
                ex[k] = row[k]
        ex['Result'] = {'CPI': round(row['CPI'], 4), 'Power': round(row['Power(W)'], 4)}
        examples.append(ex)
    return examples

# ==========================================
# 主逻辑：生成推荐
# ==========================================
def propose_configurations(workload, n_candidates, csv_path):
    print(f"🤖 [LLM Advisor] 正在思考 (Target: {n_candidates} samples)...")
    
    design_space = config_source.get_design_space_config()
    base_dir = os.path.dirname(csv_path)
    json_path = os.path.join(base_dir, "evolution_context.json")
    
    # 1. 尝试获取进化上下文 (优先)
    evo_context = get_evolution_context(json_path)
    
    prompt_context_section = ""
    mode_name = ""
    
    if evo_context and (len(evo_context['new_kept']) > 0 or len(evo_context['old_kept']) > 0):
        mode_name = "🧬 增量进化 (Incremental Evolution)"
        print(f"   -> 模式: {mode_name}")
        prompt_context_section = f"""
    [Evolutionary Analysis from Last Round]
    Use this data to understand the current optimization gradient:

    1. **SUCCESSFUL MUTATIONS (New Kept)** - These newly generated designs successfully pushed the Pareto front. Analyze WHY they are better:
    {json.dumps(evo_context['new_kept'])}

    2. **OUTDATED DESIGNS (Old Removed)** - These were previous bests but were dominated by Group 1. Compare them with Group 1 to see what changed (e.g., did increasing cache size help?):
    {json.dumps(evo_context['old_removed'])}

    3. **FAILED ATTEMPTS (New Removed)** - These recent designs failed. AVOID these patterns:
    {json.dumps(evo_context['new_removed'])}

    4. **STABLE ANCHORS (Old Kept)** - These remain the best trade-offs found so far. Use them as a baseline for mutation:
    {json.dumps(evo_context['old_kept'])}
        """
    else:
        mode_name = "🌍 全局历史 (Global History / Cold Start)"
        print(f"   -> 模式: {mode_name}")
        good_ex, bad_ex = get_history_context_fallback(csv_path)
        prompt_context_section = f"""
    [Knowledge Base]
    - Best Configurations So Far (Pareto Front): {json.dumps(good_ex)}
    - Failed Configurations to Avoid (Recent Bad): {json.dumps(bad_ex)}
        """

    # 2. 构建完整 Prompt
    system_prompt = "You are an expert CPU architect optimizing for minimal CPI and Power."
    user_prompt = f"""
    Task: Recommend {n_candidates} new CPU configurations for workload '{workload}'.

    [Design Space - STRICT Constraints]
    You must select values ONLY from this list:
    {get_design_space_str()}

    {prompt_context_section}

    [Goal]
    Propose new configurations that can further push the Pareto frontier (lower CPI and/or lower Power).
    - **CRITICAL RULE (APPLIES TO ALL MODES)**: If one specific parameter value (especially `cpu-clock`) is clearly dominant among successful examples, regardless of whether they come from "STABLE ANCHORS (Old Kept)", "SUCCESSFUL MUTATIONS (New Kept)", or "Best Configurations So Far", treat that parameter value as essential for maintaining the Pareto frontier.
    - You may lock and retain **at most one** dominant parameter value in the majority (e.g., 40%+) of your new recommendations. If multiple parameter values are equally dominant under the same evidence strength, prioritize `cpu-clock`.
    - Keep this locked dominant parameter value fixed, and mutate only other micro-architectural parameters (such as cache sizes, issue widths, etc.) to explore further improvements.
    - If no parameter value is clearly dominant, use diversified exploration: vary key micro-architectural parameters across recommendations while still avoiding known failed patterns.
    - If using Evolutionary data: identify the "direction of improvement" from Old Removed -> New Kept.
    - If using Global data: mutate from the best configurations while avoiding failed ones.

    [Output Format]    Return a JSON object with TWO keys: "reasoning" and "recommendations".
    - "reasoning": A string detailing your step-by-step analysis of the provided data and explaining WHY you chose the new parameters.
    - "recommendations": A list of the new configurations.

    Example:
    {{
      "reasoning": "Comparing Old Removed to New Kept, I noticed that doubling the l1d_size significantly lowered CPI with minimal Power increase. Failed attempts showed that increasing cpu-clock to 3GHz caused Power to spike unacceptably. Therefore, my strategy is to...",
      "recommendations": [ 
        {{ "cpu-clock": "1GHz", ... }},
        {{ "cpu-clock": "1.5GHz", ... }}
      ]
    }}
    """

    # 3. 调用 API (带重试)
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
                temperature=0.85 
            )
            
            content = response.choices[0].message.content
            data = json.loads(content)
            
            # --- 核心修改：提取、打印并保存 LLM 的思考过程 ---
            reasoning = data.get("reasoning", "LLM未返回明确的推理过程。")
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # 打印到终端
            print("\n" + "✨"*25)
            print("🧠 [LLM Chain of Thought / 进化策略推理]:")
            print(reasoning)
            print("✨"*25 + "\n")
            
            # 保存到指定的实验结果目录下
            log_file_path = os.path.join(base_dir, "llm_reasoning_log.txt")
            try:
                with open(log_file_path, "a", encoding="utf-8") as log_file:
                    log_file.write("="*60 + "\n")
                    log_file.write(f"🕒 时间: {current_time}\n")
                    log_file.write(f"🔄 模式: {mode_name}\n")
                    log_file.write(f"🎯 目标生成数量: {n_candidates}\n")
                    log_file.write("-" * 60 + "\n")
                    log_file.write("🧠 [推理过程]:\n")
                    log_file.write(reasoning + "\n")
                    log_file.write("="*60 + "\n\n")
                print(f"💾 推理日志已追加保存至: {log_file_path}")
            except Exception as e:
                print(f"⚠️ [警告] 无法保存推理日志到文件: {e}")
            
            raw_list = data.get("recommendations", [])
            
            if not raw_list:
                print("   ⚠️ LLM 返回空列表，重试...")
                continue

            final_list = []
            for raw_cfg in raw_list:
                snapped = snap_to_design_space(raw_cfg, design_space)
                final_list.append(snapped)
                
            print(f"🤖 [LLM Advisor] 成功生成 {len(final_list)} 个配置。")
            return final_list[:n_candidates]
            
        except Exception as e:
            print(f"❌ [LLM Advisor] Error (Attempt {attempt+1}): {e}")
            time.sleep(2)

    print("❌ [LLM Advisor] 达到最大重试次数，降级为纯 EHVI 模式。")
    return []

if __name__ == "__main__":
    test_csv = "/home/zhoushijun/framework_PolyBench/result/BoomExplorer/atax/Pro/metrics_summary.csv"
    res = propose_configurations("atax", 2, test_csv)
    print(json.dumps(res, indent=2))
