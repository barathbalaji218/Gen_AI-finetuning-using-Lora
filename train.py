from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model
import torch


# ------------------------------
# 1. Load dataset
# ------------------------------
dataset = load_dataset("json", data_files="data.json")

# Convert into text format for training
def format_sample(example):
    return f"Instruction: {example['instruction']}\nResponse :{example['response']}"

dataset = dataset.map(lambda x: {"text": format_sample(x)})


# ------------------------------
# 2. Load tiny LLM
# ------------------------------
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(model_name,
                                             device_map= 'auto' if torch.cuda.is_available() else None
                                             )

# ------------------------------
# 3. Apply LoRA
# ------------------------------
lora_config = LoraConfig(
    r = 8,
    lora_alpha=16,
    lora_dropout= 0.1,
    target_modules=["q_proj", "v_proj"]
)

model = get_peft_model(model, lora_config)


# ------------------------------
# 4. Training Arguments
# ------------------------------
training_args = TrainingArguments(
    output_dir="./lora-output",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    num_train_epochs=3,
    logging_steps=1,
    save_strategy="epoch"
)

# ------------------------------
# 5. Trainer API
# ------------------------------
def tokenize(batch):
    return tokenizer(batch['text'], padding = True, truncation =True)

tokenized = dataset.map(tokenize, batched= True)

trainer = Trainer(
    model = model,
    args=training_args,
    train_dataset=tokenized['train']
)


# ------------------------------
# 6. Train!
# ------------------------------

model.save_pretrained('lora-weights')
print("Training finished! LoRA weights saved.")