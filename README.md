# RAG Assistant with Ollama

This is a Retrieval-Augmented Generation (RAG) system using a **locally running Ollama model** (e.g., `llama3`, `mistral`) and LangChain.

## ✅ Features

- 🔁 Conversational memory
- 📁 Reads documents from folders (`config.txt`)
- 🌐 Scrapes web content from URLs (`urls.txt`)
- 🧠 FAISS vector store
- 🦙 Local Ollama LLM integration
- 💬 Terminal-based chat interface

## 🚀 Quickstart

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Start Ollama:
   ```bash
   ollama run llama3
   ```

3. Add paths to `config.txt` and URLs to `urls.txt`.

4. Run the assistant:
   ```bash
   python main.py
   ```

## 🗂 Folder Layout

- `docs/`: your documents (PDF, TXT, DOCX)
- `vectorstore/`: saved vector DB
