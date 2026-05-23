import json
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_dataset
from dotenv import load_dotenv
from tqdm import tqdm  # 用于显示批量处理的进度条
import re
from data.load_data import SYS_PROMPT

# ================= 初始化与环境变量 =================
load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
model_id = os.environ.get("MODEL_PATH")
if not model_id:
    raise EnvironmentError("未设置 MODEL_PATH 环境变量！")
lora_path = os.path.join(current_dir, "qwen-dsl-qlora-output", "checkpoint-75")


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
    # 融合并卸载lora结构，这么设计是因为，可能有好几个lora用来做不同的任务，方便切换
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
    完全保留模型的原始字符串输出，不做任何截断或 JSON 解析。
    """
    messages = build_messages(user_text)

    text_input = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 交互模式下，如果不希望每次都打印长长的 prompt，可以把这行注释掉或加个参数控制
    # print("原始输入")
    # print(text_input)
    # print("以上是原始输入")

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
    response = tokenizer.decode(response_ids, skip_special_tokens=True)
    return response


# ================= 4. 批量处理函数 =================
def batch_inference(input_file, tokenizer, model):
    """
    读取 JSON 数据集，进行批量推理，并将【原始输入 + 完整输出】保存到文件中。
    """
    print(f"\n📂 正在加载测试集: {input_file}")
    dataset = load_dataset(path="json", data_files=input_file, split="train")

    print(f"🚀 开始批量推理 (共 {len(dataset)} 条数据)...")

    for item in tqdm(dataset, desc="推理进度"):
        uid = item.get("uid")
        start_city = item.get("start_city")
        target_city = item.get('target_city')
        days = item.get("days")
        people_number = item.get("people_number")
        nature_language = item.get("nature_language")

        if not nature_language:
            print(f"⚠️  无效的输入: {nature_language}")
            continue

        raw_output = generate_dsl(nature_language, tokenizer, model)

        result_item = {
            "uid": uid,
            "start_city": start_city,
            "target_city": target_city,
            "days": days,
            "people_number": people_number,
            "nature_language": nature_language,
            "hard_logic_py": raw_output
        }

        res_dir = os.path.join(current_dir, "result/phase2_res")
        os.makedirs(res_dir, exist_ok=True)
        file_path = os.path.join(res_dir, f"{uid}.json")
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(result_item, f, ensure_ascii=False, indent=2)

    print(f"✅ 批量推理完成！")


# ================= 5. 单条交互测试函数 (新增) =================
def interactive_inference(tokenizer, model):
    """
    交互式循环，允许用户手动输入自然语言问题进行单条数据推理。
    """
    print("\n" + "=" * 50)
    print("🗣️ 已进入交互式单条测试模式")
    print("💡 提示：输入 'quit' 或 'exit' 退出交互模式")
    print("=" * 50)

    while True:
        user_input = input("\n👤 请输入自然语言需求: ").strip()

        if user_input.lower() in ['quit', 'exit']:
            print("👋 已退出交互测试模式。")
            break

        if not user_input:
            print("⚠️ 输入不能为空，请重新输入。")
            continue

        print("🤖 模型思考中...")
        try:
            raw_output = generate_dsl(user_input, tokenizer, model)
            print("\n✨ [模型输出结果]:")
            print("-" * 40)
            print(raw_output)
            print("-" * 40)
        except Exception as e:
            print(f"❌ 推理过程中发生错误: {e}")


# ================= 6. 主程序入口 =================
if __name__ == "__main__":
    print("=" * 50)
    print("⚙️ 正在初始化推理环境...")
    global_tokenizer, global_model = load_model()

    # 默认配置
    input_file = os.path.join(current_dir, "data/phase2/*.json")

    while True:
        print("\n" + "=" * 30)
        print("请选择运行模式:")
        print("1. 🗣️ 单条交互测试 (输入问题看结果)")
        print("2. 📂 批量数据推理 (跑完整个测试集)")
        print("q. ❌ 退出程序")
        print("=" * 30)

        choice = input("请输入你的选择 (1 / 2 / q): ").strip().lower()

        if choice == '1':
            interactive_inference(global_tokenizer, global_model)
        elif choice == '2':
            print(f"\n📂 开始批量推理: {input_file}")
            batch_inference(input_file, global_tokenizer, global_model)
        elif choice == 'q':
            print("👋 程序已结束。")
            break
        else:
            print("⚠️ 无效的选项，请重新输入！")