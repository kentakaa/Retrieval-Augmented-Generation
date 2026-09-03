import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()
print("main function")


# loading the file


def load_document(docs_path="docs"):
    print(f"loading document from {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError("directory doesnt exist bruh")

    loader = DirectoryLoader(path=docs_path, glob="*.txt", loader_cls=TextLoader)

    documents = loader.load()

    if len(documents) == 0:
        raise FileNotFoundError("not found .txt in {docs_path}")

    for i, doc in enumerate(documents[:2]):
        print(f"\nDocument {i+1}:")
        print(f"  Source: {doc.metadata['source']}")
        print(f"  Content length: {len(doc.page_content)} characters")
        print(f"  Content preview: {doc.page_content[:100]}...")
        print(f"  metadata: {doc.metadata}")

    return documents


# chunking the files
def cr_chunki(document, chunk_s=1000, chunk_orlp=0):
    print("splitting documents into chunks")

    text_sp = CharacterTextSplitter(chunk_size=chunk_s, chunk_overlap=chunk_orlp)

    chunk = text_sp.split_documents(document)

    if chunk:
        for i, chunk in enumerate(chunk[:5]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {chunk.metadata['source']}")
            print(f"Length: {len(chunk.page_content)} characters")
            print("Content:")
            print(chunk.page_content)
            print("-" * 50)

        if len(chunk) > 5:
            print(f"\n... and {len(chunk) - 5} more chunks")

    return chunk


# creating vector and store it in vector db


def cr_embedding_vcdv(chunk, persist_directory="db.chroma_db"):
    print("creating embeddings and storing it in chroma db")
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma.from_documents(
        documents=chunk,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw": "cosine"},
    )
    print("store created")
    print(f"Vector store created and saved to {persist_directory}")
    return vectorstore


def main():

    print("=== RAG Document Ingestion Pipeline ===\n")

    # Define paths
    docs_path = "docs"
    persistent_directory = "db/chroma_db"

    # Check if vector store already exists
    if os.path.exists(persistent_directory):
        print("✅ Vector store already exists. No need to re-process documents.")

        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001"
        )
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model,
            collection_metadata={"hnsw:space": "cosine"},
        )
        print(
            f"Loaded existing vector store with {vectorstore._collection.count()} documents"
        )
        return vectorstore

    print("Persistent directory does not exist. Initializing vector store...\n")

    # Step 1: Load documents
    documents = load_document(docs_path)

    # Step 2: Split into chunks
    chunks = cr_chunki(documents)

    # # Step 3: Create vector store
    vectorstore = cr_embedding_vcdv(chunks, persistent_directory)

    print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore


if __name__ == "__main__":
    main()
