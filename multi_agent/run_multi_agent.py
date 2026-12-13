import os
import time
import json
import torch
import random
from termcolor import colored
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dashscope import Generation
import dashscope

# ================= ⚙️ 配置区域 =================

# 1. API Key
MY_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")  
dashscope.api_key = MY_API_KEY or os.getenv("DASHSCOPE_API_KEY")

# 2. 模型路径
BASE_MODEL = "Qwen/Qwen2.5-0.5B"
ADAPTER_PATH = "./dpo_output"

# ================= 🤖 Agent 1: 讲师 (Tutor - 本地微调模型) =================
class TutorAgent:
    def __init__(self):
        print(colored("👨‍🏫 [Tutor] 正在加载微调模型...", "cyan"))
        # 显式加载到 CUDA，避免 auto 分配的开销
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        try:
            # 加载基座
            self.model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL, torch_dtype=torch.float16
            ).to(self.device)
            # 挂载 LoRA
            self.model = PeftModel.from_pretrained(self.model, ADAPTER_PATH)
            
            # 尝试从 Adapter 加载 Tokenizer，失败则从 Base 加载
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
            except:
                print("⚠️ Adapter 中无 Tokenizer，切换回 Base 模型加载...")
                self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
                
            self.model.eval() # 切换到推理模式
            print(colored("✅ 模型加载完毕！", "cyan"))
        except Exception as e:
            print(colored(f"❌ 模型加载失败: {e}", "red"))

    def generate_question(self, topic, difficulty, last_feedback=""):
        instruction = f"请针对主题【{topic}】设计一道【{difficulty}】难度的题目。"
        if last_feedback:
            instruction += f" (注意：学生上一题做错了，建议考察点包含：{last_feedback})"
            
        prompt = f"User: {instruction}\nAssistant: "
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs, 
                max_new_tokens=200,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response.split("Assistant: ")[-1].strip()

# ================= ⚖️ Agent 2: 判卷 (Grader - Qwen-Plus API) =================
class GraderAgent:
    def evaluate(self, question, answer):
        prompt = f"""
        你是一名阅卷老师。
        【题目】：{question}
        【学生回答】：{answer}
        
        请判断对错。必须返回 JSON 格式：
        {{
            "is_correct": true或false,
            "score": 0-100的整数,
            "feedback": "简短评价"
        }}
        """
        try:
            resp = Generation.call(
                model="qwen-plus",
                messages=[{'role': 'user', 'content': prompt}],
                result_format='message',
                enable_thinking=False 
            )
            content = resp.output.choices[0].message.content
            content = content.replace("```json", "").replace("```", "").strip()
            return json.loads(content)
        except:
            return {"is_correct": False, "score": 0, "feedback": "判卷系统故障"}

# ================= 🧭 Agent 3: 规划 (Planner - 逻辑控制) =================
class PlannerAgent:
    def __init__(self):
        self.levels = ["Easy", "Medium", "Hard"]
        self.idx = 0
    
    def adjust(self, is_correct):
        msg = ""
        if is_correct:
            if self.idx < 2:
                self.idx += 1
                msg = "⬆️ 难度升级！"
            else:
                msg = "🏆 已达最高难度，保持挑战！"
        else:
            if self.idx > 0:
                self.idx -= 1
                msg = "⬇️ 难度降级，巩固基础。"
            else:
                msg = "🛡️ 保持基础难度。"
        return self.levels[self.idx], msg

# ================= 🧑‍🎓 Agent 4: 模拟学生 (SimStudent - Qwen-Plus API) =================
class StudentSimAgent:
    def __init__(self, persona="good"):
        self.persona = persona # 'good' (学霸) 或 'bad' (学渣)
        
    def answer(self, question):
        if self.persona == "good":
            sys_prompt = "你是一个天才学生，这道题对你来说很简单。请给出正确、详细的回答。"
        else:
            sys_prompt = "你是一个学习基础很差的学生。请给出一个看似合理但实际上是错误的回答，包含明显的逻辑漏洞。"
            
        try:
            resp = Generation.call(
                model="qwen-plus",
                messages=[
                    {'role': 'system', 'content': sys_prompt},
                    {'role': 'user', 'content': f"老师问：{question}"}
                ],
                result_format='message',
                enable_thinking=False
            )
            return resp.output.choices[0].message.content
        except:
            return "我不知道..."

# ================= 🎮 主系统 =================
class EduSystem:
    def __init__(self):
        self.tutor = TutorAgent()
        self.grader = GraderAgent()
        self.planner = PlannerAgent()
        # 默认初始化两个模拟学生
        self.good_student = StudentSimAgent(persona="good")
        self.bad_student = StudentSimAgent(persona="bad")
        
    def run(self, topic, mode="manual", rounds=3):
        """
        mode: 
          - 'manual': 手动输入答案
          - 'auto_good': 模拟学霸 (一路升级)
          - 'auto_bad': 模拟学渣 (一路降级)
        """
        print(colored(f"\n🚀 启动教学 Session | 模式: {mode} | 主题: {topic}", "green", attrs=["bold"]))
        history = []
        last_feedback = ""
        
        for i in range(rounds):
            curr_diff = self.planner.levels[self.planner.idx]
            print(colored(f"\n======== Round {i+1} (难度: {curr_diff}) ========", "yellow"))
            
            # 1. 出题
            print(colored("🤖 Tutor 正在思考题目...", "cyan"))
            question = self.tutor.generate_question(topic, curr_diff, last_feedback)
            print(f"📝 {question}")
            
            # 2. 作答
            if mode == "manual":
                student_ans = input(colored("🙋 请输入你的回答: ", "white"))
            elif mode == "auto_good":
                print(colored("🧑‍🎓 模拟学霸正在作答...", "blue"))
                time.sleep(1) # 模拟思考时间
                student_ans = self.good_student.answer(question)
                print(f"💬 回答: {student_ans[:100]}...") # 只打印前100字
            elif mode == "auto_bad":
                print(colored("🧑‍🎓 模拟学渣正在作答...", "blue"))
                time.sleep(1)
                student_ans = self.bad_student.answer(question)
                print(f"💬 回答: {student_ans[:100]}...")
            
            # 3. 判卷
            print(colored("⚖️ Grader 正在判卷...", "magenta"))
            result = self.grader.evaluate(question, student_ans)
            print(f"📊 得分: {result['score']} | 评价: {result['feedback']}")
            last_feedback = result['feedback'] if not result['is_correct'] else ""
            
            # 4. 调整
            new_diff, msg = self.planner.adjust(result['is_correct'])
            print(colored(f"🧭 Planner: {msg}", "yellow"))
            
            history.append({
                "round": i+1,
                "question": question,
                "student_answer": student_ans,
                "result": result,
                "planner_msg": msg
            })
            
            time.sleep(2) # 缓冲一下，防API限流
            
        return history

# ================= 🚀 运行入口 =================

if __name__ == "__main__":
    if torch.cuda.is_available():
        system = EduSystem()
        
        # === 场景 1: 自动模拟-成功案例 (Auto Case Study - Success) ===
        # 这里模拟一个学霸，应该能看到难度从 Easy -> Medium -> Hard
        print("\n📺 --- 正在运行自动模拟 (Good Case) ---")
        log_good = system.run(topic="微积分", mode="auto_good", rounds=3)
        
        # === 场景 2: 自动模拟-失败/纠错案例 (Auto Case Study - Failure) ===
        # 这里模拟一个学渣，应该能看到难度降级或者保持 Easy
        # print("\n📺 --- 正在运行自动模拟 (Bad Case) ---")
        # log_bad = system.run(topic="量子力学", mode="auto_bad", rounds=3)
        
        # === 场景 3: 手动模式 (自己玩) ===
        # print("\n🎮 --- 切换到手动模式 ---")
        # system.run(topic="逻辑推理", mode="manual", rounds=3)
        
        # 保存日志
        with open("q3_case_study.json", "w", encoding="utf-8") as f:
            json.dump(log_good, f, ensure_ascii=False, indent=2)
            
    else:
        print("❌ 需要 GPU 运行微调模型！")