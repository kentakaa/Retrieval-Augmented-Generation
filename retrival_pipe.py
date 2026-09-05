from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

persist_directory = "db/chroma_db"

model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = Chroma(
    persist_directory=persist_directory,
    embedding_function=model,
    collection_metadata={"hnsw:space": "cosine"},
)
# searching for relevant docs via query. testing
query = "Which company did NVIDIA acquire to enter the mobile processor market?"

retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "k": 5,
        "score_threshold": 0.3,  # only return chunks with cosine similarity ≥ 0.3
    },
)
rel_docs = retriever.invoke(query)
print(f"user query:{query}")
#displaying result
for i, doc in enumerate(rel_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")

results_with_scores = db.similarity_search_with_score(query, k=5)
for i, (doc, score) in enumerate(results_with_scores, 1):
    similarity = 1 - (score / 2)
    print(f"Document {i} (similarity: {similarity}):\n{doc.page_content[:100]}\n")