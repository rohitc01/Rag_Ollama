from langchain_ollama import OllamaLLM as Ollama
from langchain.chains import ConversationalRetrievalChain
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.text_splitter import RecursiveCharacterTextSplitter
# from langchain.document_loaders import  PyPDFLoader, UnstructuredURLLoader, Docx2txtLoader
from langchain_community.document_loaders import TextLoader, PyPDFLoader, UnstructuredURLLoader, Docx2txtLoader




from pathlib import Path
import os

MODEL_NAME = "Llama3"
VECTOR_DIR = "vectorstore"
EMBEDDING_MODEL = "nomic-embed-text" 
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
llm = Ollama(model=MODEL_NAME)

def load_documents_from_folders(config_path="config.txt"):
    all_docs = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    with open(config_path, "r") as f:
        folder_paths = [line.strip() for line in f if line.strip()]
    for folder in folder_paths:
        for file_path in Path(folder).rglob("*"):
            if file_path.suffix.lower() == ".pdf":
                docs = PyPDFLoader(str(file_path)).load()
            elif file_path.suffix.lower() == ".txt":
                docs = TextLoader(str(file_path)).load()
            elif file_path.suffix.lower() == ".docx":
                docs = Docx2txtLoader(str(file_path)).load()
            else:
                continue
            all_docs.extend(splitter.split_documents(docs))
    return all_docs

def load_documents_from_urls(url_path="urls.txt"):
    with open(url_path, "r") as f:
        urls = [line.strip() for line in f if line.strip()]
        print("hello")
    if not urls:
        print("NO URL")
        return []
    docs = UnstructuredURLLoader(urls=urls).load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    return splitter.split_documents(docs)

def build_or_load_vectorstore():
    if os.path.exists(VECTOR_DIR):
        print("🔁 Loading existing vectorstore...")
        return FAISS.load_local(VECTOR_DIR, OllamaEmbeddings(model=MODEL_NAME), allow_dangerous_deserialization=True)
    print("📥 Building new vectorstore...")
    all_docs = load_documents_from_folders() + load_documents_from_urls()
    vectorstore = FAISS.from_documents(all_docs, OllamaEmbeddings(model=MODEL_NAME))
    vectorstore.save_local(VECTOR_DIR)
    return vectorstore

def get_rag_chain():
    vectorstore = build_or_load_vectorstore()
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    return ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        verbose=True
    )

if __name__ == "__main__":
    chain = get_rag_chain()
    print("✅ RAG Assistant Ready (Ollama + Memory + Web + Files)")
    print("Type 'exit' to quit.")
    urls = load_documents_from_urls()
    print(urls)
    while True:
        query = input("\nYou: ")
        if query.lower() in ["exit", "quit"]:
            break
        response = chain.invoke(query)
        print(f"\nAssistant: {response}")
