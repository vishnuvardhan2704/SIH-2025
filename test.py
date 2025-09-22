import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Model name
MODEL_NAME = "openai/gpt-oss-20b"

# 8-bit quantization config
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True  # 8-bit instead of 4-bit
)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load model with auto device placement and CPU offloading folder
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",         # auto place layers on GPU/CPU
    offload_folder="offload"   # folder to offload layers if GPU VRAM fills
)

# Sample prompt
prompt = "Describe this satellite image:"

# Tokenize and move to the right device
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# Generate output
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=32,
        do_sample=True,
        temperature=0.7,
        top_p=0.95
    )

# Decode and print
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
