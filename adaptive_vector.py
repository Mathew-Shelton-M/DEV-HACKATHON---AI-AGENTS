from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import pandas as pd
import os

df = pd.read_csv("learner_history.csv")

embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_adaptive_db"
add_documents = not os.path.exists(db_location)

documents = []
ids = []

if add_documents:
    for i, row in df.iterrows():

        content = (
            f"Concept: {row['Concept']} | "
            f"Performance: {row['Performance']} | "
            f"Error Type: {row['ErrorType']} | "
            f"Attempts: {row['Attempts']}"
        )

        document = Document(
            page_content=content,
            metadata={
                "concept": row["Concept"],
                "performance": row["Performance"]
            },
            id=str(i)
        )

        documents.append(document)
        ids.append(str(i))

vector_store = Chroma(
    collection_name="adaptive_learning",
    persist_directory=db_location,
    embedding_function=embeddings
)

if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)


retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)