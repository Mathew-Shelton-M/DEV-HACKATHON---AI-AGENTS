# api.py

from fastapi import FastAPI
from pydantic import BaseModel
from main import chain, parser
from vector import retrieve_context

app = FastAPI(
    title="Concept Dependency & Root Cause Agent API",
    version="1.0.0"
)

# -----------------------------
# Request Schema
# -----------------------------
class DiagnosticRequest(BaseModel):
    query: str


# -----------------------------
# Health Check
# -----------------------------
@app.get("/")
def health_check():
    return {"status": "API is running"}


# -----------------------------
# Diagnostic Endpoint
# -----------------------------
@app.post("/diagnose")
async def diagnose(request: DiagnosticRequest):

    # Retrieve RAG context
    context = retrieve_context(request.query)

    # Invoke chain directly
    response = chain.invoke({
        "query": request.query,
        "context": context
    })

    try:
        structured_output = parser.parse(response.content)
        return structured_output

    except Exception as e:
        return {
            "error": str(e),
            "raw_response": response.content
        }