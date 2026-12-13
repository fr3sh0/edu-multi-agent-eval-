import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dashscope import Generation
import dashscope

# ================= 配置区域 =================

# 1. API Key
MY_API_KEY = os.getenv("DASHSCOPE_API_KEY", "") # 请通过环境变量 DASHSCOPE_API_KEY 配置
dashscope.api_key = MY_API_KEY or os.getenv("DASHSCOPE_API_KEY")

# 2. 模型选择
FILTER_MODEL = "qwen-plus"

# 3. 目标数量
TARGET_KEEP = 1000

# ===========================================

def get_refined_score(instruction, response):
    """
    多维度打分函数
    返回一个加权总分 (0-10分)
    """
    # 针对教育场景的特化 Prompt
    prompt = f"""
    你是一位专业的教育内容审核员。请评估以下【教学指令】与【回答】的质量。
    
    【指令】: {instruction}
    【回答】: {response}
    
    请从以下三个维度进行打分（0-10分）：
    1. Accuracy (准确性): 事实是否正确？逻辑是否严密？严禁幻觉。(权重 0.4)
    2. Pedagogy (教育价值): 是否循序渐进？解释是否通俗易懂？是否有助于学生理解原理？(权重 0.4)
    3. Clarity (清晰度): 结构是否清晰？排版是否美观？(权重 0.2)
    
    请严格按照 JSON 格式输出，不要包含任何其他废话：
    {{
        "accuracy": 8.5,
        "pedagogy": 7.0,
        "clarity": 9.0,
        "reason": "简短的评价"
    }}
    """
    
    try:
        messages = [{'role': 'user', 'content': prompt}]
        resp = Generation.call(
            model=FILTER_MODEL,
            messages=messages,
            result_format='message',
            enable_thinking=False, # 筛选无需深度思考，Turbo 足够
            temperature=0.2        # 低温，确保 JSON 格式稳定
        )
        
        if resp.status_code == 200:
            content = resp.output.choices[0].message.content
            # 清洗 markdown 标记
            content = content.replace("```json", "").replace("```", "").strip()
            
            try:
                score_data = json.loads(content)
                
                # 计算加权分
                acc = float(score_data.get("accuracy", 0))
                ped = float(score_data.get("pedagogy", 0))
                cla = float(score_data.get("clarity", 0))
                
                # 如果准确性太低（有硬伤），直接给总分 0，一票否决
                if acc < 6.0:
                    final_score = 0.0
                else:
                    final_score = (acc * 0.4) + (ped * 0.4) + (cla * 0.2)
                    
                return final_score, score_data
            except:
                return 5.0, {} # JSON 解析失败，给个中间分
                
        return 0.0, {} # API 调用失败
    except Exception as e:
        return 0.0, {}

def process_scoring(dataset, data_type="sft"):
    scored_data = []
    print(f"⚖️ [精细化评分] 正在评估 {len(dataset)} 条 {data_type} 数据...")
    
    # 进度条
    pbar = tqdm(total=len(dataset), desc=f"Evaluating {data_type}")
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {}
        for item in dataset:
            # 确定要检查的内容
            # 对于 SFT，检查 output
            # 对于 Preference，检查 chosen (我们希望保留高质量的正样本对)
            content_to_check = item['output'] if data_type == 'sft' else item['chosen']
            
            # 规则过滤：太短的直接扔
            if len(content_to_check) < 10:
                pbar.update(1)
                continue
                
            future = executor.submit(get_refined_score, item['instruction'], content_to_check)
            futures[future] = item
            
        for future in as_completed(futures):
            item = futures[future]
            try:
                score, details = future.result()
            except:
                score = 0
                details = {}
            
            # 保存分数和详细维度（方便以后分析）
            item['score'] = score
            item['score_details'] = details
            
            scored_data.append(item)
            pbar.update(1)
            
    pbar.close()
    return scored_data

def main():
    if not dashscope.api_key or "sk-" not in dashscope.api_key:
        print("❌ 请先设置环境变量 DASHSCOPE_API_KEY")
        return

    # 1. 读取数据
    try:
        with open("sft_data.json", "r", encoding="utf-8") as f:
            sft_raw = json.load(f)
        # 如果 preference 数据也生成好了，取消下面的注释
        with open("preference_data.json", "r", encoding="utf-8") as f:
             pref_raw = json.load(f)
    except FileNotFoundError:
        print("❌ 数据文件未找到，请检查路径。")
        return

    # 2. SFT 筛选流程
    if sft_raw:
        sft_scored = process_scoring(sft_raw, "sft")
        
        # 排序：按加权分降序
        sft_scored.sort(key=lambda x: x['score'], reverse=True)
        
        # 截断保留前 TARGET_KEEP 条
        sft_final = sft_scored[:TARGET_KEEP]
        
        # 保存
        with open(f"sft_data_{TARGET_KEEP}.json", "w", encoding="utf-8") as f:
            json.dump(sft_final, f, ensure_ascii=False, indent=2)
        
        # 打印一下平均分，看看质量如何
        avg_score = sum([x['score'] for x in sft_final]) / len(sft_final)
        print(f"\n✅ SFT 筛选完成！保留 {len(sft_final)} 条。Top-1000 平均分: {avg_score:.2f}/10")
        print(f"   样例高分数据评价: {sft_final[0].get('score_details')}")

    # 3. Preference 筛选流程
    if pref_raw:
         pref_scored = process_scoring(pref_raw, "preference")
         pref_scored.sort(key=lambda x: x['score'], reverse=True)
         pref_final = pref_scored[:TARGET_KEEP]
         
         with open(f"preference_data_{TARGET_KEEP}.json", "w", encoding="utf-8") as f:
             json.dump(pref_final, f, ensure_ascii=False, indent=2)
         print(f"\n✅ Preference 筛选完成！保留 {len(pref_final)} 条。")

if __name__ == "__main__":
    main()