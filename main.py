from fastapi import FastAPI
from pydantic import BaseModel
from kbooks_semantic_mapper import get_semantic_answer_new

app = FastAPI(title="kBooks Semantic Search API")

# Example stored data (later replace with DB or file)
Premise1 = "All dogs are cats"
Premise2 = "No cats are goats"
stored_data = {
    "Premise 1": Premise1,
    "Premise 2": Premise2,
    "conclusion": "No dogs are goats",
    "what do you mean by middle term": "the term that appears in both premises",
}

class QueryRequest(BaseModel):
    question: str

@app.post("/ask")
def ask(req: QueryRequest):
    answer = get_semantic_answer_new(stored_data, req.question)
    return {"question": req.question, "answer": answer}
