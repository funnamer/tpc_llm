import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from dotenv import load_dotenv
_=load_dotenv()

# ==========================================
# 请填写你的实际路径
# ==========================================
# 1. 你最开始用来做 SFT 的那个原始大模型路径 (比如原始的 Qwen 权重)
base_model_path = os.environ.get("MODEL_PATH")

# 2. 根据你的截图，这是你 SFT 训练出来的 LoRA 文件夹路径
lora_path = "./qwen-dsl-qlora-output/checkpoint-75"

# 3. 融合后要保存的新路径（这个文件夹将作为你下一步 DPO 训练的基础模型）
merged_model_path = "./qwen-sft-merged-model"


def main():
    print("1. 正在加载原始基础模型...")
    # 注意：千万不要加 load_in_4bit=True！
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
    )

    print("2. 正在加载 SFT 的 LoRA 权重...")
    model_to_merge = PeftModel.from_pretrained(base_model, lora_path)

    print("3. 正在将 LoRA 揉进基础模型中 (merge_and_unload)...")
    # 这一步是核心，把补丁的参数和原参数相加
    merged_model = model_to_merge.merge_and_unload()

    print("4. 正在保存融合后的完整 SFT 模型...")
    merged_model.save_pretrained(merged_model_path)

    # 别忘了把 Tokenizer 也存过去
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    tokenizer.save_pretrained(merged_model_path)

    print(f"🎉 融合大功告成！你的新 SFT 全量模型已保存在: {merged_model_path}")


if __name__ == "__main__":
    main()