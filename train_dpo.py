import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig
from trl import DPOTrainer, DPOConfig
from dpo_data.load_dpo_data import load_dpo_dataset
from dotenv import load_dotenv

_=load_dotenv()

# ================= 1. 配置参数 =================
MODEL_PATH = "./qwen-sft-merged-model"  # 你的全量 SFT 融合模型路径
DATA_DIR = "./dpo_data"         # 包含 json 数据的目录
OUTPUT_DIR = "./dpo_output"     # DPO 训练后模型的保存路径

# DPO 超参数
BETA = 0.1                      # DPO 散度惩罚系数 (通常在 0.1 到 0.5 之间)
MAX_LENGTH = 5120               # 最大序列长度 (Prompt + Response)
MAX_PROMPT_LENGTH = 3072        # Prompt 的最大长度
LEARNING_RATE = 5e-6            # DPO 学习率通常比 SFT 更小
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 4

# ================= 2. 加载 Tokenizer =================
print("正在加载 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# 极其重要：DPO 阶段需保持和 SFT 一致的 padding_side
tokenizer.padding_side = 'right'

# ================= 3. 加载与处理数据集 =================
print("正在加载与处理数据集 (自动应用 Chat Template)...")
# 【修正点 1】：直接传入 tokenizer，让底层数据脚本用 apply_chat_template 渲染 Prompt，不用再手动 map 了
raw_dataset = load_dpo_dataset(DATA_DIR, tokenizer)

# 划分训练集和验证集 (95% 训练, 5% 验证)
dataset_split = raw_dataset.train_test_split(test_size=0.05, seed=42)
train_dataset = dataset_split["train"]
eval_dataset = dataset_split["test"]

# ================= 4. 加载模型 (开启 Q4 QLoRA 极致省显存) =================
print("正在加载模型...")

local_rank = int(os.environ.get("LOCAL_RANK", 0))

# 1. 定义 4-bit 量化配置 (核心魔法)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,                              # 开启 4-bit 加载
    bnb_4bit_use_double_quant=True,                 # 开启双重量化，进一步省显存
    bnb_4bit_quant_type="nf4",                      # QLoRA 标准量化类型
    bnb_4bit_compute_dtype=torch.bfloat16           # 计算时依然使用 bf16 保持精度
)

# 2. 携带量化配置加载模型
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    quantization_config=bnb_config,                 # 传入量化配置
    device_map={"": local_rank}, 
    trust_remote_code=True
)

# 配置 LoRA (DPOTrainer 会自动把应用 LoRA 的当 Policy 模型，禁用 LoRA 的当 Reference 模型)
peft_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)

# ================= 5. 设置 DPO 训练参数 =================
training_args = DPOConfig(
    gradient_checkpointing=True,  # 新增：开启梯度检查点
    output_dir=OUTPUT_DIR,
    beta=BETA,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    per_device_eval_batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    lr_scheduler_type="cosine",
    max_length=MAX_LENGTH,
    optim="adamw_torch",
    bf16=True,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="steps",
    save_steps=100,
    num_train_epochs=1,
    report_to="tensorboard",
    remove_unused_columns=False,
    ddp_find_unused_parameters=False # 【修正点 4】：使用 LoRA 进行多卡 DDP 训练时，强烈建议设为 False 防止反向传播报错
)

# ================= 6. 初始化 DPOTrainer 并训练 =================
print("初始化 DPOTrainer...")
trainer = DPOTrainer(
    model=model,
    ref_model=None,             # 设置为 None，利用 peft_config 的特性处理
    args=training_args,
    peft_config=peft_config,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer, # 新版 trl 使用 processing_class 代替 tokenizer 参数名
)

print("🚀 开始 DPO 训练...")
trainer.train()

# ================= 7. 保存模型 =================
print("训练完成，正在保存模型...")
trainer.save_model(os.path.join(OUTPUT_DIR, "final_checkpoint"))
tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_checkpoint"))
print("✅ 所有流程执行完毕！")