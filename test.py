from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import Mxfp4Config  # Use this new config class
import torch

model_name = "openai/gpt-oss-20b"

# Use Mxfp4Config instead of BitsAndBytesConfig
quantization_config = Mxfp4Config(
    load_in_4bit=True,
    compute_dtype=torch.float16,     # or torch.bfloat16 if supported
    double_quant=True,
    quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=quantization_config,
    device_map="auto"
)

prompt = "Describe a satellite image with a river and a city."
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        temperature=0.7,
        top_p=0.9
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
