import gradio as gr 
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch

# -----------------------------
# 1. Load your fine-tuned model
# -----------------------------

model_name =  "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
lora_weights = "lora-weights"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(model_name)
model = PeftModel.from_pretrained(base_model, lora_weights)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# -----------------------------
# 2. Function to generate response
# -----------------------------

def chat_with_model(prompt, temperature):
    inputs = tokenizer(prompt, return_tensors= 'pt').to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens =100,
        do_sample =True,
        temperature=temperature 
    )
    return tokenizer.decode(outputs[0], skip_special_tokens =True)

# -----------------------------
# 3. Create Gradio interface
# -----------------------------
iface = gr.Interface(
    fn= chat_with_model,
    inputs=[
        gr.Textbox(lines=3, placeholder="Type your instruction here....."),
        gr.Slider(minimum=0.1, maximum=1.0, value=0.7, step=0.1, label="Temprature")
    ],
    outputs=gr.Textbox(lines=10, placeholder="Model output will appear here..."),
    title="Barry's Mini GPT",
    description="Test your fine-tuned LLM interactively using Gradio!"
)
    

# -----------------------------
# 4. Launch the app
# -----------------------------
iface.launch()    