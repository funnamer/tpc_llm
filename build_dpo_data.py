import json
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm
from data.load_data import SYS_PROMPT

# ================= 初始化与环境变量 =================
load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
model_id = os.environ.get("MODEL_PATH")
if not model_id:
    raise EnvironmentError("未设置 MODEL_PATH 环境变量！")
# 这里可以根据需要修改 checkpoint 路径
lora_path = os.path.join(current_dir, "qwen-dsl-qlora-output", "checkpoint-25")

# 输入数据集列表
input_datasets = ["easy", "medium", "preference0_base50", "preference1_base50"]
# 输出目录
output_dir = os.path.join(current_dir, "dpo_data")


# ================= 1. 模型加载 =================
def load_model():
    print(f"🚀 正在加载基础模型 (bfloat16): {model_id}")
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        local_files_only=True
    )
    if tokenizer.pad_token is None:
        raise Exception("no pad token")

    print(f"🧩 正在加载 LoRA 权重并与基础模型融合: {lora_path}")
    model = PeftModel.from_pretrained(base_model, lora_path)
    # 融合并卸载lora结构
    model = model.merge_and_unload()

    print("✅ 模型加载与融合完成！\n")
    return tokenizer, model


def build_messages(text):
    """统一组装 System Prompt 和用户输入"""
    return [
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": text}
    ]


def generate_dsl(user_text, tokenizer, model):
    """
    根据自然语言生成对应的 DSL。
    """
    messages = build_messages(user_text)

    text_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    model_inputs = tokenizer([text_input], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=2048,
        do_sample=True,
        temperature=0.6,
        top_k=20,
        repetition_penalty=1.1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    input_length = model_inputs.input_ids.shape[1]
    response_ids = generated_ids[0][input_length:]
    response = tokenizer.decode(response_ids, skip_special_tokens=False)
    return response


# ================= 2. 批量处理函数 =================
def process_dataset(dataset_name, tokenizer, model):
    """
    读取指定数据集，进行推理，并将结果保存到 dpo_data 文件夹。
    """
    input_file = os.path.join(current_dir, "data", dataset_name)
    
    # 检查输入文件/目录是否存在
    if not os.path.exists(input_file):
        print(f"⚠️  输入路径不存在: {input_file}，跳过。")
        return

    print(f"\n📂 正在加载数据集: {dataset_name} ({input_file})")
    
    # 尝试加载数据集，支持 json 文件或包含 json 文件的目录
    try:
        if os.path.isfile(input_file):
            dataset = load_dataset(path="json", data_files=input_file, split="train")
        else:
            # 假设是目录，加载目录下所有 json 文件
            dataset = load_dataset(path="json", data_dir=input_file, split="train")
    except Exception as e:
        print(f"❌ 加载数据集 {dataset_name} 失败: {e}")
        return

    print(f"🚀 开始处理数据集 {dataset_name} (共 {len(dataset)} 条数据)...")
    
    # 创建对应的输出子目录
    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    for item in tqdm(dataset, desc=f"处理 {dataset_name}"):
        uid = item.get("uid")
        nature_language = item.get("nature_language")

        if not nature_language:
            print(f"⚠️  UID {uid} 缺少 nature_language，跳过。")
            continue

        try:
            raw_output = generate_dsl(nature_language, tokenizer, model)
            
            # 构建新的数据项，将 hard_logic_py 改名为 generate_logic
            result_item = dict(item)
            result_item["generate_logic"] = raw_output
            
            # 如果原数据中有 hard_logic_py，可以选择保留或删除，这里选择保留原数据并新增 generate_logic
            
            # 保存为 json 文件
            file_path = os.path.join(dataset_output_dir, f"{uid}.json")
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(result_item, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            print(f"❌ 处理 UID {uid} 时发生错误: {e}")
            continue

    print(f"✅ 数据集 {dataset_name} 处理完成！结果保存在: {dataset_output_dir}")


# ================= 3. 主程序入口 =================
if __name__ == "__main__":
    print("=" * 50)
    print("⚙️ 正在初始化 DPO 数据构建环境...")
    global_tokenizer, global_model = load_model()

    print(f"📋 待处理数据集: {input_datasets}")
    print(f"📁 输出目录: {output_dir}")
    
    for ds_name in input_datasets:
        process_dataset(ds_name, global_tokenizer, global_model)

    print("\n🎉 所有数据集处理完毕！")
