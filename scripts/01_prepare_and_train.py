# 01_prepare_and_train.py (Upgraded Version)

import pandas as pd
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer

# --- 1. CONFIGURATION (CHANGED) ---
MODEL_CHECKPOINT = "t5-base"  # Using a more powerful base model
DATASET_NAME = "b-mc2/sql-create-context"
# !!! IMPORTANT: Change this to your Hugging Face username for the new model !!!
HF_HUB_MODEL_NAME = "ankithug/t5-base-text-to-sql-tutorial"

# --- 2. LOAD TOKENIZER ---
print(f"Loading tokenizer for {MODEL_CHECKPOINT}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_CHECKPOINT)

# --- 3. LOAD AND PREPARE DATASET (CHANGED) ---
print("Loading and preparing full dataset...")
dataset = load_dataset(DATASET_NAME, split="train")
# We are now using the entire dataset, so the .select() line is removed.
print(f"Full dataset size: {len(dataset)}")


def prepare_input(batch):
    inputs = []
    for i in range(len(batch["question"])):
        inputs.append(f"translate English to SQL: {batch['question'][i]} {batch['context'][i]}")
    return {"input": inputs}

dataset = dataset.map(prepare_input, batched=True)
dataset_split = dataset.train_test_split(test_size=0.1)

# --- 4. TOKENIZATION ---
print("Tokenizing dataset...")
def tokenize_function(examples):
    model_inputs = tokenizer(examples["input"], max_length=512, truncation=True)
    labels = tokenizer(text_target=examples["answer"], max_length=512, truncation=True)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

tokenized_datasets = dataset_split.map(tokenize_function, batched=True, remove_columns=dataset_split["train"].column_names)

print("\nTraining set size:", len(tokenized_datasets["train"]))
print("Testing set size:", len(tokenized_datasets["test"]))

# --- 5. LOAD PRE-TRAINED MODEL ---
print(f"Loading pre-trained model: {MODEL_CHECKPOINT}...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CHECKPOINT)

# --- 6. DEFINE TRAINING ARGUMENTS ---
print("Defining training arguments...")
training_args = Seq2SeqTrainingArguments(
    output_dir="t5-base-text-to-sql-model", # New output directory
    num_train_epochs=3,
    # If you get a CUDA Out of Memory error, reduce this to 4 or 2
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=5e-5,
    weight_decay=0.01,
    evaluation_strategy="epoch",
    logging_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    predict_with_generate=True,
    push_to_hub=True,
    hub_model_id=HF_HUB_MODEL_NAME,
    report_to="wandb",
    run_name="t5-base-text2sql-full-dataset" # New W&B run name
)

# --- 7. CREATE DATA COLLATOR ---
data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

# --- 8. INSTANTIATE THE TRAINER ---
trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# --- 9. START TRAINING ---
print("\nStarting training with the larger model and full dataset...")
trainer.train()
print("Training complete.")

# --- 10. PUSH FINAL MODEL TO HUB ---
print("Pushing model to Hugging Face Hub...")
trainer.push_to_hub()
print("Model pushed successfully.")