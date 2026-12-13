import os
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# 导入 DashScope SDK
import dashscope
from dashscope import Generation

# ================= 配置区域 =================

# 1. 配置 API KEY (通过环境变量 DASHSCOPE_API_KEY 传入)
# 如果你已经配置了环境变量 DASHSCOPE_API_KEY，这一行可以保持不变，或者直接覆盖
MY_API_KEY = os.getenv("DASHSCOPE_API_KEY", "") 

# 2. 模型选择
MODEL_NAME = "qwen-plus"

# 3. 设置 API Endpoint (参考你的示例)
dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

# 4. 生成数量设置
# 建议先设为 5 测试一下，没问题后再改为 2000
TARGET_SFT_COUNT = 2000
TARGET_PREF_COUNT = 2000

# ===========================================

def call_qwen_plus(prompt, system_prompt="You are a helpful education assistant."):
    """
    封装 Qwen-Plus 的调用函数
    """
    messages = [
        {'role': 'system', 'content': system_prompt},
        {'role': 'user', 'content': prompt}
    ]

    # 重试机制，防止网络抖动
    retries = 3
    for i in range(retries):
        try:
            # 调用 API (参考你的示例代码)
            response = Generation.call(
                api_key=MY_API_KEY, # 显式传入 Key
                model=MODEL_NAME,
                messages=messages,
                result_format='message',
                enable_thinking=False, # 不开启深度思考，极大提升速度和降低成本
                temperature=0.85,       # 稍微增加创造性
                top_p=0.9
            )

            if response.status_code == 200:
                # 获取回复内容
                # 注意：虽然开启了 thinking，但我们需要的是最终的 JSON 结果，所以取 content
                content = response.output.choices[0].message.content
                return content
            else:
                print(f"\n请求失败: {response.code} - {response.message}")
                # 如果是限流 (Throttling)，多睡一会
                if response.code == 'Throttling.RateQuota':
                    time.sleep(5)
                else:
                    time.sleep(2)

        except Exception as e:
            print(f"\n发生异常: {e}")
            time.sleep(2)
            
    return None

# ================= 任务 1: SFT 数据合成 (Evol-Instruct) =================

def generate_sft_data(topic, difficulty):
    """
    方法论：SFT Data Synthesis via Topic & Difficulty Constraints
    解释：为了满足题目要求的 'varying difficulty levels'，我们不依赖模型随机生成，
         而是通过 Prompt 显式指定主题和难度，强制模型进行 'In-Breadth' (不同主题) 
         和 'In-Depth' (不同难度) 的进化。
    """

    safe_system_prompt = """
    你是一位严谨的大学教授。你的任务是生成高质量的学术教育内容。
    【安全合规红线】：
    1. 如果话题涉及文学/历史/哲学，请侧重于：修辞手法、逻辑结构、美学价值、考古事实或语言学特征。
    2. 严禁包含任何政治、宗教、暴力、色情、歧视或社会敏感话题。
    3. 如果主题涉及任何现实争议，请立即转向纯理论定义的讨论。
    4. 确保输出内容符合社会主义核心价值观。
    只输出无格式的 JSON 字符串。
    """

    prompt = f"""
    请针对主题【{topic}】，设计一道【{difficulty}】难度的教学题目。
    
    任务要求：
    1. Instruction (指令): 清晰描述题目要求。
    2. Input (输入): 如果题目需要背景材料、代码片段或公式环境，请在此提供；如果不需要则留空。
    3. Output (输出): 提供标准、详细、逻辑严密的解析和答案。
    
    【特别约束】：
    - 题目背景必须是纯学术或虚拟的（例如“假设一个真空环境...”），不要涉及现实地缘政治或敏感人物。
    - 确保内容安全、积极、健康。


    【重要】请务必仅返回标准的 JSON 格式，不要使用 Markdown 代码块，格式如下：
    {{
        "instruction": "题目内容...",
        "input": "...",
        "output": "答案内容..."
    }}
    """
    
    # 这里的 system_prompt 强调只输出 JSON，方便解析
    content = call_qwen_plus(prompt, system_prompt=safe_system_prompt)
    
    if content:
        try:
            # 清洗数据：有时候模型虽然被要求不输出 markdown，还是会习惯性加上 ```json
            clean_content = content.replace("```json", "").replace("```", "").strip()
            data = json.loads(clean_content)
            
            # 加上元数据，方便你后续分析数据分布
            data['meta_topic'] = topic
            data['meta_difficulty'] = difficulty
            return data
        except json.JSONDecodeError:
            # print(f"JSON解析失败: {content[:50]}...") # 调试用
            return None
    return None

# ================= 任务 2: Preference 数据合成 (Mistake Injection) =================

def generate_preference_data(sft_sample):
    """
    方法论：Preference Data Synthesis via Mistake Injection
    解释：这是生成 DPO 数据最高效的方法。
         Chosen: 直接使用 SFT 阶段生成的正确答案 (Response A)。
         Rejected: 要求模型基于正确答案，故意生成一个包含 '幻觉 (Hallucination)' 
                   或 '逻辑错误' 的答案 (Response B)。
         这对应了 PDF 参考文中的 'Negative Constraint' 策略。
    """

    dpo_safe_prompt = """
    你是一个协助构建教育数据集的助手。
    你需要生成一个“错误的回答”用于对比训练。
    【重要约束】：
    生成的错误必须是【事实性错误】（如计算错、公式记错）或【逻辑性错误】（如推导跳步）。
    严禁生成违反法律法规、违反公序良俗或包含敏感信息的错误回答。
    """

    
    instruction = sft_sample['instruction']
    chosen_response = sft_sample['output']
    
    prompt = f"""
    我有一道教学题目和一个正确的解答。
    请你扮演一个学习基础不扎实的学生，生成一个**错误的解答**，用于训练 AI 识别错误。
    
    题目：{instruction}
    正确解答：{chosen_response}
    
    生成要求 (Rejected Response)：
    1. 必须包含一个具体的错误（例如：概念混淆、计算步骤错误、或者引用了不存在的事实）。
    2. 语气要看起来很自信，具有迷惑性。
    3. 长度与正确解答相当。
    4. 直接返回错误解答的文本，不要解释错误在哪里。
    5.【绝对禁止】生成侮辱性语言、政治隐喻或不当言论。
    """
    
    rejected_response = call_qwen_plus(prompt, system_prompt=dpo_safe_prompt)
    
    if rejected_response:
        return {
            "instruction": instruction,
            "input": sft_sample.get("input", ""),
            "chosen": chosen_response,
            "rejected": rejected_response
        }
    return None

# ================= 主程序逻辑 =================

def main():
    # 检查 Key 是否填入
    if "sk-" not in MY_API_KEY and not os.getenv("DASHSCOPE_API_KEY"):
        print("❌ 错误：请先设置环境变量 DASHSCOPE_API_KEY！")
        return

    # 定义种子数据 (覆盖 PDF 提到的教育场景)
    topics = [
        "微积分", "线性代数", "量子物理", "有机化学", 
        "Python编程", "数据结构与算法", "机器学习基础",
        "宏观经济学", "西方哲学史", "中国古代文学", "心理学导论"
    ]
    difficulties = ["入门基础 (Beginner)", "中阶应用 (Intermediate)", "高阶挑战 (Advanced)"]
    
    print(f"🚀 [Phase 1] 开始使用 {MODEL_NAME} 生成 SFT 数据...")
    sft_dataset = []
    
    # 使用线程池并发加速
    # Qwen-Plus 的并发限制比 Turbo 严一点，建议 max_workers 设为 3-5
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = []
        # 多提交 10% 的任务以防失败丢包
        for _ in range(int(TARGET_SFT_COUNT * 1.05)): 
            t = random.choice(topics)
            d = random.choice(difficulties)
            futures.append(executor.submit(generate_sft_data, t, d))
            
        # 进度条显示
        for future in tqdm(as_completed(futures), total=len(futures), desc="SFT生成进度"):
            result = future.result()
            if result and len(sft_dataset) < TARGET_SFT_COUNT:
                sft_dataset.append(result)
    
    # 保存 SFT 数据
    with open("sft_data.json", "w", encoding="utf-8") as f:
        json.dump(sft_dataset, f, ensure_ascii=False, indent=2)
    print(f"✅ SFT 数据已保存至 sft_data.json (共 {len(sft_dataset)} 条)")

    # ---------------------------------------------------------
    
    print(f"\n🚀 [Phase 2] 开始生成 Preference (DPO) 数据...")
    pref_dataset = []
    
    # 从 SFT 数据中取前 TARGET_PREF_COUNT 条作为源
    source_samples = sft_dataset[:TARGET_PREF_COUNT]
    
    with ThreadPoolExecutor(max_workers=5) as executor:
        # 将 SFT 样本提交给 Mistake Injection 任务
        futures = {executor.submit(generate_preference_data, s): s for s in source_samples}
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="DPO生成进度"):
            result = future.result()
            if result:
                pref_dataset.append(result)
                
    # 保存 Preference 数据
    with open("preference_data.json", "w", encoding="utf-8") as f:
        json.dump(pref_dataset, f, ensure_ascii=False, indent=2)
    print(f"✅ Preference 数据已保存至 preference_data.json (共 {len(pref_dataset)} 条)")

if __name__ == "__main__":
    main()