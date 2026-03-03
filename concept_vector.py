from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
import os


DB_DIR = "vector_db"
DATA_FILE = "knowledge.txt"


embeddings = OllamaEmbeddings(
    model="llama3"
)


def create_vector_db():
    if not os.path.exists(DB_DIR):
        loader = TextLoader(DATA_FILE)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        docs = splitter.split_documents(documents)

        vectorstore = Chroma.from_documents(
            docs,
            embeddings,
            persist_directory=DB_DIR
        )

        vectorstore.persist()
        print("Vector DB created!")


def retrieve_context(query):
    if not os.path.exists(DB_DIR):
        create_vector_db()

    vectorstore = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings
    )

    docs = vectorstore.similarity_search(query, k=3)

    return "\n\n".join([doc.page_content for doc in docs])