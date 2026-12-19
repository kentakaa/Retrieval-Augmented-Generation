# Retrieval-Augmented Generation

An end-to-end RAG pipeline in Python, built stage by stage to understand how each part works instead of treating the system as a black box. It ingests text documents, embeds them, stores the vectors in ChromaDB, and answers questions using only the retrieved context.

## How it works

```
Ingestion:   documents → loading → chunking → embeddings → ChromaDB
Retrieval:   question → query embedding → similarity search → relevant chunks
Generation:  question + retrieved chunks → LLM → grounded answer
```

**Ingestion** (`ingestion_pipe.py`) loads `.txt` documents from `docs/`, splits them into chunks, generates embeddings with `all-MiniLM-L6-v2`, and stores them in ChromaDB.

**Retrieval** (`retrieval_pipe.py`) embeds the user's question with the same model, runs similarity search against ChromaDB, and passes the most relevant chunks to the LLM as context, so the answer is grounded in the documents rather than the model's memory.

## Stack

| Part | Choice |
|---|---|
| Language | Python |
| Framework | LangChain |
| Embeddings | Hugging Face `all-MiniLM-L6-v2` (runs locally) |
| Vector store | ChromaDB |
| Config | python-dotenv |

## Project structure

```
.
├── docs/               # source .txt documents
├── ingestion_pipe.py   # load → chunk → embed → store
├── retrieval_pipe.py   # query → search → answer
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Create a `.env` file with your LLM API token if you use a hosted model, then:

```bash
python ingestion_pipe.py     # build the vector store
python retrieval_pipe.py     # ask questions
```

## What I learned building this

- Chunk size directly changes retrieval quality: too large and the context gets noisy, too small and answers lose meaning.
- Embeddings are just coordinates — semantic search works because similar meanings land near each other.
- The LLM is the smallest part of RAG. Ingestion and retrieval decide whether the answer is right.

## Status

Complete end-to-end pipeline: ingestion, retrieval, and LLM generation all working. Next: evaluating answer quality against a fixed question set instead of eyeballing results.
