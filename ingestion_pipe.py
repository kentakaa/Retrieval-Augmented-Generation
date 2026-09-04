import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()
print("main function")


# loading the file


def load_document(docs_path="docs"):
    print(f"loading document from {docs_path}")

    if not os.path.exists(docs_path):
        raise FileNotFoundError("directory doesnt exist bruh")

    loader = DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )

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
        for i, doc in enumerate(chunk[:3]):
            print(f"\n--- Chunk {i+1} ---")
            print(f"Source: {doc.metadata['source']}")
            print(f"Length: {len(doc.page_content)} characters")
            print("Content:")
            print(doc.page_content)
            print("-" * 50)

        if len(chunk) > 5:
            print(f"\n... and {len(chunk) - 5} more chunks")

    return chunk


# creating vector and store it in vector db


def create_embedding_create_vectorDB(chunk, persist_directory="db/chroma_db"):
    embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    if os.path.exists(persist_directory):
        print("db directory exists")
        return Chroma(
            persist_directory=persist_directory,
            embedding_function=embedding_model
        )

    vectorstore = Chroma.from_documents(
        documents=chunk,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw": "cosine"},
    )
    print("store created")
    return vectorstore


def main():
    persist_directory = "db/chroma_db"
    docs_path = "docs"

    documents = load_document(docs_path)

    # Step 2: Split into chunks
    chunks = cr_chunki(documents)

    # # Step 3: Create vector store
    vectorstore = create_embedding_create_vectorDB(chunks,persist_directory)
    print("ready for queries")



if __name__ == "__main__":
    main()
