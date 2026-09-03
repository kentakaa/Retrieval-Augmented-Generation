# Retrieval-Augmented Generation (RAG)

A hands-on learning project built to understand **Retrieval-Augmented Generation (RAG)** from the ground up using Python and LangChain.

This repository is mainly for learning and experimentation. The goal is to understand each stage of a RAG system instead of treating it as a black box.

## What is being built?

The project follows the standard RAG flow:

```text
Documents
    ↓
Document Loading
    ↓
Text Chunking
    ↓
Embeddings
    ↓
ChromaDB
    ↓
Retrieval
    ↓
Relevant Context
    ↓
LLM
    ↓
Answer
```

## Current Progress

- Document loading
- Document chunking
- Embedding generation
- ChromaDB vector storage
- Ingestion pipeline
- Initial retrieval pipeline
- Similarity search
- Context augmentation
- LLM integration
- Complete end-to-end RAG pipeline

## Tech Stack

- Python
- LangChain
- Google Gemini Embeddings
- ChromaDB
- python-dotenv

## Project Structure

```
.
├── docs/
│   └── *.txt
├── ingestion_pipe.py
├── retrival_pipe.py
├── .gitignore
└── README.md
```

## Ingestion Pipeline

The ingestion pipeline takes text documents, splits them into smaller chunks, generates embeddings for those chunks, and stores them in ChromaDB.

```
.txt files
    ↓
Document Loader
    ↓
Chunking
    ↓
Gemini Embeddings
    ↓
ChromaDB
```

## Retrieval Pipeline

The retrieval stage takes a user's query and searches the vector database for the most relevant document chunks.

```
User Query
    ↓
Query Embedding
    ↓
Similarity Search
    ↓
Relevant Chunks
    ↓
Context

These retrieved chunks will later be provided to an LLM to generate a grounded answer.
```

## Purpose

This repository is being developed to understand:

- How document ingestion works
- How chunking affects retrieval
- How embeddings represent text
- How vector databases store and retrieve information
- How semantic similarity search works
- How retrieved context is passed to an LLM
- How the complete RAG architecture fits together

## Setup

### Create a virtual environment:

```bash
python -m venv venv
```

### Activate it on Windows:

```bash
venv\Scripts\activate
```

### Install dependencies:

```bash
pip install -r requirements.txt
```

### Create a `.env` file:

```
GOOGLE_API_KEY=your_api_key
```

### Run the ingestion pipeline:

```bash
python ingestion_pipe.py
```

## Status

This project is actively being developed as a RAG learning project. New components will be added incrementally as the system evolves.

Built to understand RAG by implementing it step by step.