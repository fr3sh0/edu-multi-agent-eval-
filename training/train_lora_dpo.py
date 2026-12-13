import os
import json
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, TaskType, PeftModel
from trl import SFTTrainer, DPOTrainer, SFTConfig, DPOConfig

# ================= 🔧 显存优化黑科技 =================
# 设置环境变量，减少显存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ================= 配置区域 =================
MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SFT_OUTPUT_DIR = "./sft_output"
DPO_OUTPUT_DIR = "./dpo_output"
SFT_DATA_FILE = "sft_data_1000.json"
PREF_DATA_FILE = "preference_data_1000.json"

# ================= 工具函数 (保持不变) =================
def load_local_data(file_path):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"❌ 找不到文件: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"📂 加载数据: {len(data)} 条")
    return Dataset.from_list(data)

def format_sft_prompt(examples):
    output_texts = []
    for i in range(len(examples['instruction'])):
        inst = examples['instruction'][i]
        inp = examples['input'][i]
        out = examples['output'][i]
        text = f"User: {inst}\nContext: {inp}\nAssistant: {out}<|endoftext|>" if inp else f"User: {inst}\nAssistant: {out}<|endoftext|>"
        output_texts.append(text)
    return output_texts

def process_dpo_data(examples):
    return {
        "prompt": [f"User: {inst}\nAssistant: " for inst in examples['instruction']],
        "chosen": [out + "<|endoftext|>" for out in examples['chosen']],
        "rejected": [out + "<|endoftext|>" for out in examples['rejected']],
    }

# ================= Phase 1: SFT (安全版) =================
def run_sft():
    print(f"\n🚀 Phase 1: 开始 SFT 训练...")
    
    # 强制清理显存
    torch.cuda.empty_cache()
    
    dataset = load_local_data(SFT_DATA_FILE)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    
    peft_config = LoraConfig(
        r=8,              # 稍微降一点 rank 也能省显存
        lora_alpha=16, 
        lora_dropout=0.05, 
        bias="none", 
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"] # 只微调核心层，进一步省显存
    )
    
    sft_config = SFTConfig(
        output_dir=SFT_OUTPUT_DIR,
        max_seq_length=512,
        
        # === 👇 关键修改在这里 👇 ===
        per_device_train_batch_size=4,   # 从 8 降到 4
        gradient_accumulation_steps=4,   # 增加累积步数，保持总批次大小不变
        # ===========================
        
        learning_rate=2e-4,
        logging_steps=10,
        num_train_epochs=1,
        fp16=True,
        save_strategy="no",
        report_to="none",
        dataset_text_field="text",
        packing=False
    )
    
    trainer = SFTTrainer(
        model=MODEL_NAME,
        train_dataset=dataset,
        peft_config=peft_config,
        tokenizer=tokenizer,
        args=sft_config,
        formatting_func=format_sft_prompt,
    )
    
    trainer.train()
    trainer.model.save_pretrained(SFT_OUTPUT_DIR)
    tokenizer.save_pretrained(SFT_OUTPUT_DIR)
    print("✅ SFT 完成。")
    del trainer
    torch.cuda.empty_cache()

# ================= Phase 2: DPO (安全版) =================
def run_dpo():
    print(f"\n🚀 Phase 2: 开始 DPO 训练...")
    torch.cuda.empty_cache()
    
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(model, SFT_OUTPUT_DIR, is_trainable=True)
    tokenizer = AutoTokenizer.from_pretrained(SFT_OUTPUT_DIR)
    tokenizer.pad_token = tokenizer.eos_token

    dataset = load_local_data(PREF_DATA_FILE)
    dpo_dataset = dataset.map(process_dpo_data, batched=True)
    
    dpo_args = DPOConfig(
        output_dir=DPO_OUTPUT_DIR,
        
        # === 👇 DPO 更吃显存，必须降到 1 👇 ===
        per_device_train_batch_size=1,   # DPO 必须设为 1，否则 T4 必爆
        gradient_accumulation_steps=16,  # 相应增加累积
        # ===================================
        
        learning_rate=5e-5,
        logging_steps=10,
        num_train_epochs=1,
        beta=0.1,
        fp16=True,
        report_to="none"
    )
    
    trainer = DPOTrainer(
        model=model, ref_model=None, train_dataset=dpo_dataset, tokenizer=tokenizer,
        args=dpo_args, max_length=512, max_prompt_length=256
    )
    
    trainer.train()
    trainer.save_model(DPO_OUTPUT_DIR)
    print("✅ DPO 完成。")

if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("❌ 无 GPU")
    else:
        # run_sft()
        run_dpo()