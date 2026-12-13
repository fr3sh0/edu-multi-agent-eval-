# Educational Multi-Agent & Failure Evaluation Prototype · 教育场景多智能体与评测原型

> 高级自然语言处理课程个人项目：涵盖 **Qwen-Plus API 数据合成与筛选**、**Qwen2.5-0.5B LoRA / DPO 训练脚本**、**5 例 LLM-as-a-Judge 评测与 Bad Case 归因**，以及 **Tutor–Grader–Planner–StudentSim 四角色多智能体原型**。  
> 个人主页展示：[hangnanchen.me/projects/multi-agent.html](https://hangnanchen.me/projects/multi-agent.html)

## 项目概览

### 1. 数据合成与自动筛选 (`data_pipeline/`)
- `data_synthesis.py`：调用阿里云 DashScope `qwen-plus` API，覆盖 11 个学科与 3 个难度等级合成 SFT 问答，并通过“错误注入（Mistake Injection）”构造包含事实或逻辑错误的 `rejected` 难负样本，内置并发线程池与限流退避重试。
- `data_filtering.py`：用大模型按 `Accuracy (0.4) + Pedagogy (0.4) + Clarity (0.2)` 加权打分（且 `accuracy < 6.0` 一票否决置 0），从 2,000 条中筛选 Top-1,000。

### 2. 后训练脚本与 5 例诊断评测 (`training/`, `eval/`)
- `training/train_lora_dpo.py`：基于 `Qwen/Qwen2.5-0.5B` 与 `trl`/`peft` 配置 SFT 与 DPO 显存受限训练流程。
- `eval/evaluate_judge.py` & `eval/final_evaluation_report.json`：设计覆盖概念理解、空间推理、微积分求导、文学赏析与**去幻觉陷阱题**（“林黛玉在《水浒传》倒拔垂杨柳在第几回？”）的 5 道测试用例，由 `qwen-plus` 自动评分，实测均分 **3.4 / 10**，集中暴露了 0.5B 小模型的概念漂移、推导错误、输出截断与陷阱题幻觉等失效模式。

### 3. 四角色多智能体与自动模拟测试 (`multi_agent/`)
- `TutorAgent`：本地 `Qwen2.5-0.5B` + LoRA 适配器，结合主题、难度与上一轮反馈出题；
- `StudentSimAgent`：通过 `qwen-plus` 模拟“学霸（`good`）”与“学渣（`bad`）”自动作答，也支持 `manual` 手动答题；
- `GraderAgent`：调用 `qwen-plus` 输出结构化 JSON（`is_correct`、`score`、`feedback`）；
- `PlannerAgent`：维护 `Easy / Medium / Hard` 三档状态机，根据判卷结果动态调整难度。

#### 自动模拟实测截图

**正向路径（微积分 · 模拟学霸升级至 Hard，得分 100）：**
![Success Case](assets/case-success.png)

**负向路径（量子力学 · 识别题目方程错误与作答漏洞，得分 20 并保持 Easy）：**
![Failure Case](assets/case-failure.png)

## 目录结构

```text
edu-multi-agent-eval/
├── assets/
│   ├── case-success.png                   # 正向自动模拟实测日志截图
│   └── case-failure.png                   # 负向自动模拟实测日志截图
├── data_pipeline/
│   ├── data_synthesis.py                  # Qwen-Plus SFT & 偏好数据合成
│   └── data_filtering.py                  # 多维度加权打分筛选
├── eval/
│   ├── evaluate_judge.py                  # 5 例 LLM-as-a-Judge 评测脚本
│   └── final_evaluation_report.json       # 实测回答与裁判点评记录
├── multi_agent/
│   ├── run_multi_agent.py                 # 四角色多智能体主程序
│   ├── case_study_success.json            # 正向模拟完整 JSON 日志
│   └── case_study_failure.json            # 负向模拟完整 JSON 日志
├── training/
│   └── train_lora_dpo.py                  # Qwen2.5-0.5B LoRA SFT/DPO 脚本
├── .env.example
├── requirements.txt
└── .gitignore
```

## 运行前配置

所有脚本均已脱敏，运行前需通过环境变量配置你自己的 DashScope API Key：

```bash
pip install -r requirements.txt

# Linux / macOS
export DASHSCOPE_API_KEY="your_dashscope_api_key"

# Windows PowerShell
$env:DASHSCOPE_API_KEY="your_dashscope_api_key"
```

> 本地运行 `eval/evaluate_judge.py` 和 `multi_agent/run_multi_agent.py` 需要 GPU 环境及对应本地 LoRA 适配器目录（`./dpo_output`）。

## 项目范围与局限说明

- 本项目重点验证数据管线、多智能体状态流转与小样本评测诊断流程；`training/train_lora_dpo.py` 中 `run_sft()` 为注释状态、当前入口调用 `run_dpo()`，模型权重与大体积合成数据文件未上传至仓库。
- 5 例 LLM-as-a-Judge 评测（均分 3.4/10）用于定位小模型失效模式，不代表正式基准或可直接上线的教学效果。
