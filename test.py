from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

model_name = 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, "lora-weights")

prompt = input("Enter your prompt here: ")

inputs = tokenizer(prompt, return_tensors = 'pt')

outputs = model.generate(
    **inputs,
    max_new_tokens= 80,
)

print(tokenizer.decode(outputs[0]))