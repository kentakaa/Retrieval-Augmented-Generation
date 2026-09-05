from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv  
from langchain_core.messages import HumanMessage, SystemMessage
load_dotenv()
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
    
combined_input = f"""Based on the following documents, please answer this question: {query}

Documents:
{chr(10).join([f"- {doc.page_content}" for doc in rel_docs])}

Please provide a clear, helpful answer using only the information from these documents. If you can't find the answer in the documents, say "I don't have enough information to answer that question based on the provided documents."
"""

# model api variable or key
model = ChatGoogleGenerativeAI(model="gemini-3.6-flash")

# Define the messages for the model
messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content=combined_input),
]

# Invoke the model with the combined input
result = model.invoke(messages)

# Display the full result and content only
print("\n--- Generated Response ---")
# print("Full result:")
# print(result)
print("Content only:")
print(result.content)