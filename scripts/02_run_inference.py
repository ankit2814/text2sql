from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# !!! IMPORTANT: Update this to your new t5-base model name !!!
HUB_MODEL_NAME = "ankithug/t5-base-text-to-sql-tutorial" # <--- CHANGE THIS

# Load the fine-tuned model and tokenizer from the Hub
print(f"Loading model: {HUB_MODEL_NAME}")
tokenizer = AutoTokenizer.from_pretrained(HUB_MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(HUB_MODEL_NAME)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)
print(f"Model loaded on: {device}")

# Let's test with the same question as before
context = "CREATE TABLE head (name VARCHAR, born_in VARCHAR, age INTEGER)"
question = "How many heads are there?"

# Format the input
input_text = f"translate English to SQL: {question} {context}"

# Tokenize the input
inputs = tokenizer(input_text, return_tensors="pt").to(device)

# Generate the SQL query
print("\nGenerating SQL query...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_length=512,
        num_beams=4,
        early_stopping=True
    )

# Decode and print the result
generated_sql = tokenizer.decode(outputs[0], skip_special_tokens=True)

print("-" * 30)
print(f"Question: {question}")
print(f"Generated SQL: {generated_sql}")
print("-" * 30)