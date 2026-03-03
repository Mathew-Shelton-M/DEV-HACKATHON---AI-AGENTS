from pydantic import BaseModel
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from concept_vector import retrieve_context


class LearningDiagnosticResponse(BaseModel):
    topic: str
    prerequisite_concepts: list[str]
    detected_weak_concepts: list[str]
    root_cause_analysis: str
    recommended_micro_interventions: list[str]


llm = ChatOllama(
    model="llama3",
    temperature=0
)


parser = PydanticOutputParser(
    pydantic_object=LearningDiagnosticResponse
)


prompt = ChatPromptTemplate.from_template(
    """
    You are a Concept Dependency & Root Cause Analysis Agent.
    Use the provided context if helpful.

    Context:
    {context}

    Tasks:
    1. Identify prerequisite concepts.
    2. Detect weak foundational areas.
    3. Perform root cause diagnosis.
    4. Recommend micro-interventions.

    You must return a valid JSON object matching this structure:

    {{
      "topic": "string",
      "prerequisite_concepts": ["string"],
      "detected_weak_concepts": ["string"],
      "root_cause_analysis": "string",
      "recommended_micro_interventions": ["string"]
    }}

    Do NOT include:
    - "properties"
    - "required"
    - explanations
    - markdown backticks
    - schema definitions

    Return ONLY the JSON object.

    User Query:
    {query}
    """
)


chain = prompt | llm | parser   