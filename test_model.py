from peft import PeftModel
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

base_model_name = "/home/ubuntu/MedicalGPT-main/model-base"
adapter_path = "" # 你的保存路径

# 1. 加载基础模型和分词器
tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_model_name, 
    device_map="auto", 
    torch_dtype=torch.float16,
    trust_remote_code=True
)

# 2. 加载 LoRA 权重
# model = PeftModel.from_pretrained(model, adapter_path)
model.eval()

# 3. 测试生成
prompt = "你是谁" # 用你训练数据里的开头试试
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs, 
        max_new_tokens=50, 
        do_sample=True, 
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))