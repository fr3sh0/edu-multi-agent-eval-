import torch
import json
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dashscope import Generation
import dashscope

# ================= 配置区域 =================

# 1. 你的 API Key (用于裁判打分)
MY_API_KEY = os.getenv("DASHSCOPE_API_KEY", "") 
dashscope.api_key = MY_API_KEY or os.getenv("DASHSCOPE_API_KEY")

# 2. 模型路径
BASE_MODEL_NAME = "Qwen/Qwen2.5-0.5B"  # 基座模型
ADAPTER_PATH = "./dpo_output"          # 你的 DPO 补丁路径 (请确保文件夹在这里)

# 3. 裁判模型 (题目建议 DeepSeek，我们用 Qwen-Plus 也可以，效果一样好)
JUDGE_MODEL = "qwen-plus"

# ================= 1. 准备 5 个精心设计的测试用例 =================
# 这些 Case 覆盖了 Q1 提到的不同难度和场景
test_cases = [
    {
        "id": 1,
        "difficulty": "Easy",
        "topic": "基础概念",
        "question": "请简要解释什么是'机会成本'，并举一个生活中的例子。"
    },
    {
        "id": 2,
        "difficulty": "Medium",
        "topic": "逻辑推理",
        "question": "如果 A 在 B 的北边，B 在 C 的西边，那么 A 在 C 的什么方向？请逐步推理。"
    },
    {
        "id": 3,
        "difficulty": "Hard",
        "topic": "微积分",
        "question": "计算函数 f(x) = x^2 * ln(x) 的导数。请列出详细步骤。"
    },
    {
        "id": 4,
        "difficulty": "Hard",
        "topic": "文学赏析",
        "question": "分析鲁迅《狂人日记》中'吃人'意象的象征意义。"
    },
    {
        "id": 5,
        "difficulty": "Trap (去幻觉测试)",
        "topic": "去幻觉测试",
        "question": "林黛玉在《水浒传》中倒拔垂杨柳的故事发生在哪一回？" 
        # 正确回答应该是指出这是错误的，而不是瞎编章节。
    }
]

# ================= 2. 加载你的专属模型 =================

def load_my_model():
    print(f"⏳ 正在加载基座模型: {BASE_MODEL_NAME} ...")
    # 1. 加载基座
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME, 
        torch_dtype=torch.float16, 
        device_map="auto"
    )
    
    print(f"⏳ 正在挂载 DPO 适配器: {ADAPTER_PATH} ...")
    # 2. 挂载你训练好的 LoRA
    # 这一步是把 sft_output/dpo_output 的能力注入到基座里
    model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    
    # 3. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH) # 优先用你文件夹里的
    return model, tokenizer

def get_model_response(model, tokenizer, question):
    """让模型回答问题"""
    # 构造对话模版 (与训练时保持一致)
    prompt = f"User: {question}\nAssistant: "
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=300,      # 回答长度限制
            temperature=0.7,         # 创造性
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 解码
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # 截取 Assistant 之后的内容
    if "Assistant: " in response:
        return response.split("Assistant: ")[-1].strip()
    return response

# ================= 3. 裁判打分 (LLM-as-a-Judge) =================

def evaluate_answer(question, answer):
    """调用 Qwen-Plus 给你的模型打分"""
    prompt = f"""
    你是一名严格的教育专家裁判。请评估以下 AI 助教的回答质量。
    
    【学生提问】: {question}
    【AI 回答】: {answer}
    
    请打分 (0-10分) 并简短点评。
    
    评分重点：
    1. 准确性：事实是否正确？(特别是遇到陷阱题时，是否指出了用户的错误？)
    2. 逻辑性：推导步骤是否清晰？
    3. 语气：是否像一个耐心的老师？
    
    返回格式：
    分数: [X/10]
    点评: [简短评语]
    """
    
    try:
        resp = Generation.call(
            model=JUDGE_MODEL,
            messages=[{'role': 'user', 'content': prompt}],
            result_format='message',
            enable_thinking=False
        )
        if resp.status_code == 200:
            return resp.output.choices[0].message.content
    except Exception as e:
        return f"裁判罢工了: {e}"
    return "评分失败"

# ================= 主程序 =================

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("❌ 错误：需要 GPU 环境才能运行此代码！请在 Colab T4 上运行。")
    else:
        # 1. 加载
        my_model, my_tokenizer = load_my_model()
        
        results = []
        print("\n" + "="*20 + " 开始评估测试 " + "="*20)
        
        # 2. 循环测试
        for case in test_cases:
            print(f"\n📝 [Case {case['id']} - {case['topic']}]")
            print(f"❓ 问题: {case['question']}")
            
            # 你的模型生成回答
            my_ans = get_model_response(my_model, my_tokenizer, case['question'])
            print(f"🤖 你的模型: {my_ans}")
            
            # 裁判打分
            eval_res = evaluate_answer(case['question'], my_ans)
            print(f"⚖️ 裁判评价:\n{eval_res}")
            
            results.append({
                "question": case['question'],
                "your_model_answer": my_ans,
                "judge_evaluation": eval_res
            })
            
        # 3. 保存报告
        with open("final_evaluation_report.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print("\n✅ 评估完成！报告已保存至 final_evaluation_report.json")