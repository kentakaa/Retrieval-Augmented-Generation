Retrieval-Augmented Generation (RAG)

A hands-on learning repository for understanding and building Retrieval-Augmented Generation (RAG) systems with Python.

This project is being built step by step to understand how RAG works internally — from collecting documents and creating embeddings to retrieving relevant context for a user query.

Note: This is primarily a learning project. The goal is to understand the architecture and implementation of RAG rather than build a production-ready system.

Current Progress
 Document loading
 Document chunking
 Text embeddings
 Chroma vector database
 Ingestion pipeline
 Retrieval pipeline
 Query + similarity search
 Context augmentation
 LLM response generation
 End-to-end RAG pipeline
Architecture
Documents
   │
   ▼
Document Loader
   │
   ▼
Text Chunking
   │
   ▼
Embedding Model
   │
   ▼
Chroma Vector Database
   │
   │
   │        User Query
   │            │
   │            ▼
   │      Query Embedding
   │            │
   │            ▼
   └──────► Similarity Search
                │
                ▼
         Relevant Chunks
                │
                ▼
              LLM
                │
                ▼
             Response
Tech Stack
Python
LangChain
Google Gemini Embeddings
ChromaDB
python-dotenv
Project Structure
.
├── docs/
│   └── *.txt
├── ingestion_pipe.py
├── retrieval_pipe.py
├── .gitignore
└── README.md
Ingestion Pipeline

The ingestion pipeline takes raw .txt documents and converts them into searchable vector representations.

.txt documents
      ↓
Document Loader
      ↓
Chunking
      ↓
Gemini Embeddings
      ↓
ChromaDB

The generated embeddings are stored in Chroma so that relevant document chunks can later be retrieved using semantic similarity.

Retrieval Pipeline

The next stage of the project focuses on retrieving the most relevant chunks for a given user query.

User Query
    ↓
Query Embedding
    ↓
ChromaDB Similarity Search
    ↓
Relevant Documents
    ↓
Context for LLM
Why This Repository?

This repository is intentionally built incrementally to understand the individual components of RAG instead of hiding everything behind a high-level abstraction.

The main focus is learning:

How document ingestion works
How chunking affects retrieval
How embeddings represent text
How vector databases perform similarity search
How retrieved context is passed to an LLM
How the complete RAG pipeline fits together
Status

This project is actively being developed as a learning project. More components will be added as the RAG pipeline is implemented.

Learning Goal

Build a complete RAG system from the ground up and understand what happens between:

User Question → Retrieval → Context → LLM → Answer
Setup

Create a virtual environment:

python -m venv venv

Activate it:

# Windows
venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt

Create a .env file and add the required API key:

GOOGLE_API_KEY=your_api_key

Then run the ingestion pipeline:

python ingestion_pipe.py

Built while learning RAG, one pipeline component at a time.
