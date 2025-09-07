from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# --- CONFIGURATION ---
# !!! IMPORTANT: Update this to your t5-base model name !!!
HUB_MODEL_NAME = "ankithug/t5-base-text-to-sql-tutorial"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- LOAD MODEL & TOKENIZER (Done once on startup) ---
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(HUB_MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(HUB_MODEL_NAME)
model.to(DEVICE)
print(f"Model ready on device: {DEVICE}")

# --- API DEFINITION ---
app = FastAPI(
    title="Text-to-SQL API",
    description="An API to convert natural language questions to SQL queries using a fine-tuned t5-base model.",
)

class QueryRequest(BaseModel):
    question: str
    context: str # e.g., "CREATE TABLE students (name VARCHAR, gpa REAL)"

@app.post("/generate-sql", summary="Generate SQL from a question")
def generate_sql(request: QueryRequest):
    """
    Takes a natural language question and database schema context,
    returns a generated SQL query.
    """
    input_text = f"translate English to SQL: {request.question} {request.context}"
    inputs = tokenizer(input_text, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model.generate(**inputs, max_length=512, num_beams=4)

    sql_query = tokenizer.decode(outputs[0], skip_special_tokens=True)

    return {"question": request.question, "sql_query": sql_query}
