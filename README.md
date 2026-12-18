# DocMind-AI

A local, offline-first Streamlit PDF and Document AI assistant powered by **Ollama** and Retrieval-Augmented Generation (RAG). Upload PDFs, search across them, get evidence-backed answers, and view source citations.

## Features
- **Local & Private:** Runs completely offline using Ollama (`qwen2.5:3b`, `qwen2.5:1.5b`, and `nomic-embed-text:latest`).
- **PDF Processing & Source Viewer:** Extracts text, chunks documents, and highlights sources.
- **RAG Pipeline:** Vector store, embeddings, evidence ranking, response caching, and conversation memory.
- **Sample Data Included:** Ready-to-test PDFs in the `data/` folder.

## Project Structure
- `app.py` — Main Streamlit application
- `modules/` — Core logic (PDF processor, embedding engine, vector store, RAG engine, LLM engine, conversation memory, answer formatter)
- `data/` — Sample PDFs for testing
- `assets/` — UI styling (`style.css`)
- `requirements.txt` — Python dependencies

## Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com/) installed locally

## Setup & Run (Windows PowerShell)
```powershell
git clone https://github.com/Umama427/DocMind-AI.git
cd DocMind-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

ollama pull qwen2.5:3b
ollama pull qwen2.5:1.5b
ollama pull nomic-embed-text:latest

$env:DOCUMIND_LLM_MODEL="qwen2.5:3b"
$env:DOCUMIND_EMBED_BATCH_SIZE="8"
python -m streamlit run app.py
